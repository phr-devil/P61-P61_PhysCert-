"""
Stage 1 Black-Box Baseline & Standard Split Conformal Prediction (src/study.py).

Trains a lightweight MLP 3-axis force estimator on ID_Train using RTX 4080,
calibrates Standard Split Conformal Prediction (1 - alpha = 0.95) on ID_Calib
using L2 residual norm nonconformity scores with exact finite-sample correction,
and persists all artifacts to runs/stage1_baseline/.

Strictly separated from independent audit/verification (src/verify.py).
"""

import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
ALPHA = 0.05
EPOCHS = 50
BATCH_SIZE = 2048
LR = 1e-3
WEIGHT_DECAY = 1e-4


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ForceMLP(nn.Module):
    """Lightweight black-box MLP mapping 44 BioTac channels -> 3-axis force (Fx, Fy, Fz)."""

    def __init__(self, in_dim: int = 44, hidden_dims=(256, 256, 128), out_dim: int = 3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage1_study")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


@torch.no_grad()
def predict_all(model: nn.Module, x_norm: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    preds = np.empty((len(x_norm), 3), dtype=np.float32)
    for start in range(0, len(x_norm), batch_size):
        end = min(start + batch_size, len(x_norm))
        xb = torch.from_numpy(x_norm[start:end]).to(device, non_blocking=True)
        preds[start:end] = model(xb).cpu().numpy()
    return preds


def main() -> None:
    t0 = time.time()
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "processed" / "biotac_slide_dataset.npz"
    run_dir = project_root / "runs" / "stage1_baseline"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "study.log"
    logger = setup_logger(log_path)

    logger.info("=== P61 Stage 1: Black-Box Baseline + Standard Split CP ===")
    set_deterministic(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    logger.info(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | Device: {device} ({gpu_name})")
    logger.info(f"Seed: {SEED} | Alpha: {ALPHA} (target coverage {1.0 - ALPHA:.2%})")

    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}. Run src/prepare_data.py first.")

    data = np.load(data_path, allow_pickle=False)
    X = data["X"].astype(np.float32)
    Y = data["Y"].astype(np.float32)
    group_id = data["group_id"]
    object_id = data["object_id"]
    split = data["split"]
    mu_eff = data["mu_eff"].astype(np.float32)
    ood_high_shear_mask = data["ood_high_shear_mask"].astype(bool)
    ood_alltest_high_shear_mask = data["ood_alltest_high_shear_mask"].astype(bool)
    feature_names = data["feature_names"]

    idx_id_train = np.flatnonzero(split == "ID_Train")
    idx_id_calib = np.flatnonzero(split == "ID_Calib")
    idx_id_test = np.flatnonzero(split == "ID_Test")
    idx_ood_cross_obj = np.flatnonzero(split == "OOD_CrossObj")
    idx_ood_high_shear = np.flatnonzero(ood_high_shear_mask)
    idx_ood_alltest_high_shear = np.flatnonzero(ood_alltest_high_shear_mask)

    logger.info(
        f"Loaded dataset: total={len(X)}, features={X.shape[1]}, "
        f"ID_Train={len(idx_id_train)}, ID_Calib={len(idx_id_calib)}, "
        f"ID_Test={len(idx_id_test)}, OOD_CrossObj={len(idx_ood_cross_obj)}, "
        f"OOD_HighShear={len(idx_ood_high_shear)}"
    )

    # Compute standardization statistics STRICTLY from ID_Train (anti-leakage)
    X_train_raw = X[idx_id_train]
    scaler_mean = X_train_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    scaler_std = X_train_raw.std(axis=0, dtype=np.float64).astype(np.float32)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std).astype(np.float32)

    X_norm = ((X - scaler_mean) / scaler_std).astype(np.float32)

    # Recompute shear threshold strictly from ID_Train
    shear_threshold = float(np.percentile(mu_eff[idx_id_train], 80.0))
    logger.info(f"Train-only scaler fitted on {len(idx_id_train)} ID_Train samples.")
    logger.info(f"Shear threshold (ID_Train 80th percentile of mu_eff): {shear_threshold:.6f}")

    # Build DataLoader strictly on ID_Train (ID_Calib is never touched during training or checkpoint selection)
    train_ds = TensorDataset(
        torch.from_numpy(X_norm[idx_id_train]),
        torch.from_numpy(Y[idx_id_train]),
    )
    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        generator=g,
        pin_memory=(device.type == "cuda"),
    )

    hidden_dims = (256, 256, 128)
    model = ForceMLP(in_dim=X.shape[1], hidden_dims=hidden_dims, out_dim=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Initialized ForceMLP (in={X.shape[1]}, hidden={hidden_dims}, out=3, params={n_params:,})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.MSELoss()

    train_losses = []
    t_train_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            bs = xb.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs
        scheduler.step()
        epoch_mse = running_loss / n_seen
        train_losses.append(epoch_mse)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            logger.info(
                f"Epoch {epoch:02d}/{EPOCHS} | Train MSE: {epoch_mse:.5f} | "
                f"Train RMSE: {np.sqrt(epoch_mse):.5f} N | LR: {scheduler.get_last_lr()[0]:.6f}"
            )

    train_elapsed = time.time() - t_train_start
    logger.info(f"Training completed in {train_elapsed:.2f}s (no validation/calibration peeking).")

    # Full inference across all samples
    y_pred = predict_all(model, X_norm, device=device)
    l2_err = np.linalg.norm(y_pred - Y, axis=1).astype(np.float32)

    # Standard Split Conformal Prediction on ID_Calib (exact finite-sample order statistic)
    calib_scores = np.sort(l2_err[idx_id_calib].astype(np.float64))
    n_calib = len(calib_scores)
    k_order = int(np.ceil((n_calib + 1) * (1.0 - ALPHA)))
    if k_order > n_calib:
        q_hat = float("inf")
    else:
        q_hat = float(calib_scores[k_order - 1])

    logger.info(
        f"Split CP Calibration on ID_Calib: n_calib={n_calib}, k=ceil((n+1)(1-alpha))={k_order}, "
        f"q_hat={q_hat:.6f} N, interval_width=2*q_hat={2.0 * q_hat:.6f} N"
    )
    logger.info(
        f"Calib L2 residual stats: mean={calib_scores.mean():.4f} N, "
        f"median={np.median(calib_scores):.4f} N, p90={np.percentile(calib_scores, 90):.4f} N, "
        f"max={calib_scores[-1]:.4f} N"
    )

    # Persist model weights & scaler
    model_path = run_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": int(X.shape[1]),
            "hidden_dims": list(hidden_dims),
            "out_dim": 3,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "seed": SEED,
        },
        model_path,
    )

    # Persist all predictions and split indices for independent verification
    pred_path = run_dir / "predictions.npz"
    np.savez_compressed(
        pred_path,
        y_true=Y,
        y_pred=y_pred,
        l2_err=l2_err,
        mu_eff=mu_eff,
        group_id=group_id,
        object_id=object_id,
        split=split,
        ood_high_shear_mask=ood_high_shear_mask,
        ood_alltest_high_shear_mask=ood_alltest_high_shear_mask,
        idx_id_train=idx_id_train,
        idx_id_calib=idx_id_calib,
        idx_id_test=idx_id_test,
        idx_ood_cross_obj=idx_ood_cross_obj,
        idx_ood_high_shear=idx_ood_high_shear,
        idx_ood_alltest_high_shear=idx_ood_alltest_high_shear,
    )

    # Persist meta.json
    meta = {
        "stage": "stage1_baseline",
        "method": "Black-Box ForceMLP + Standard Split Conformal Prediction (L2 residual ball)",
        "dataset": "BioTac_slide_20_50 (dexrob/BioTac_slide_20_50)",
        "dataset_path": str(data_path),
        "seed": SEED,
        "device": str(device),
        "gpu_name": gpu_name,
        "model_architecture": {
            "type": "ForceMLP",
            "in_dim": int(X.shape[1]),
            "hidden_dims": list(hidden_dims),
            "out_dim": 3,
            "n_params": int(n_params),
        },
        "training": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "final_train_mse": float(train_losses[-1]),
            "final_train_rmse": float(np.sqrt(train_losses[-1])),
            "train_elapsed_sec": float(train_elapsed),
        },
        "conformal": {
            "alpha": ALPHA,
            "target_coverage": 1.0 - ALPHA,
            "n_calib": int(n_calib),
            "k_order_stat": int(k_order),
            "q_hat": q_hat,
            "interval_width": 2.0 * q_hat,
            "nonconformity_score": "L2_norm(y_pred - y_true)",
        },
        "shear_threshold": shear_threshold,
        "shear_threshold_definition": "80th percentile of mu_eff = sqrt(Fx^2+Fy^2)/max(|Fz|,0.1) on ID_Train",
        "ood_high_shear_definition": "ID_Test samples with mu_eff > shear_threshold",
        "scaler_fit_split": "ID_Train_only",
        "scaler_mean": scaler_mean.tolist(),
        "scaler_std": scaler_std.tolist(),
        "feature_names": feature_names.tolist(),
        "split_sample_counts": {
            "ID_Train": int(len(idx_id_train)),
            "ID_Calib": int(len(idx_id_calib)),
            "ID_Test": int(len(idx_id_test)),
            "OOD_CrossObj": int(len(idx_ood_cross_obj)),
            "OOD_HighShear": int(len(idx_ood_high_shear)),
            "OOD_AllTest_HighShear_Aux": int(len(idx_ood_alltest_high_shear)),
        },
        "total_elapsed_sec": float(time.time() - t0),
    }
    meta_path = run_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved model weights: {model_path}")
    logger.info(f"Saved predictions:   {pred_path}")
    logger.info(f"Saved metadata:      {meta_path}")
    logger.info(f"Total study.py runtime: {time.time() - t0:.2f}s. Run src/verify.py for independent audit.")


if __name__ == "__main__":
    main()
