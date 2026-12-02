"""
Track 2B: BioTac 44-Channel Forward-Consistency Wrapper (CPW-BioTac v1) & Strong Baselines
(src/study_2b.py).

Strictly reuses Stage 1 leakage-free split of BioTac_slide_20_50:
  ID_Train (352,314 / 450 groups), ID_Calib (117,442 / 150 groups),
  ID_Test  (117,450 / 150 groups), OOD_CrossObj (199,335 / 250 groups, mat16..mat20).

All models (Base MLP, 5x Deep Ensembles, Mahalanobis mu/cov, Forward physical model g_fwd)
are fitted STRICTLY on ID_Train. All conformal quantiles and CPW calibration envelopes
(Delta_fwd, gamma_95, tau_95) are computed STRICTLY on ID_Calib.

Engineering speedup: All training tensors stay resident in RTX 4080 VRAM with pure GPU
batch slicing -> <10s per model training time.
"""

import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import jacfwd, vmap


SEED_BASE = 42
ENSEMBLE_SEEDS = [101, 102, 103, 104, 105]
SEED_FWD = 2026
ALPHA_CP = 0.05
EPOCHS_INV = 50
EPOCHS_FWD = 50
BATCH_SIZE = 2048
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPS_NORM = 1e-6
EPS_SVD = 1e-3
MAHA_RIDGE = 1e-4


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage2b_study")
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


class ForceMLP(nn.Module):
    """Inverse force estimator: 44 BioTac channels -> 3-axis force (Fx, Fy, Fz)."""

    def __init__(self, in_dim: int = 44, hidden_dims=(256, 256, 128), out_dim: int = 3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.GELU(),
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.LayerNorm(hidden_dims[2]),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dims[2], out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def forward_with_features(self, x: torch.Tensor) -> tuple:
        h = self.backbone(x)
        return self.head(h), h


class ForwardBioTacNet(nn.Module):
    """Smooth forward physical sensor model g_fwd: (Fx, Fy, Fz) -> 44 standardized BioTac channels."""

    def __init__(
        self,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
        in_dim: int = 3,
        hidden_dims=(128, 256, 256),
        out_dim: int = 44,
    ):
        super().__init__()
        self.register_buffer("y_mean", y_mean.clone())
        self.register_buffer("y_std", y_std.clone())
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.SiLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.SiLU(),
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.LayerNorm(hidden_dims[2]),
            nn.SiLU(),
            nn.Linear(hidden_dims[2], out_dim),
        )

    def forward(self, force_raw: torch.Tensor) -> torch.Tensor:
        # Takes physical force in Newtons, standardizes internally with Train-only stats
        z = (force_raw - self.y_mean) / self.y_std
        return self.net(z)


def train_gpu_resident(
    model: nn.Module,
    X_tr_gpu: torch.Tensor,
    Y_tr_gpu: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> tuple:
    """Pure VRAM-resident training loop with zero per-batch CPU sync + bfloat16 AMP (<10s/model on RTX 4080)."""
    set_deterministic(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.MSELoss()
    use_amp = device.type == "cuda"

    n_tr = X_tr_gpu.shape[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    final_loss_tensor = torch.zeros((), device=device)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        X_shuf = X_tr_gpu[perm]
        Y_shuf = Y_tr_gpu[perm]
        running_loss = torch.zeros((), device=device)
        for start in range(0, n_tr, batch_size):
            end = min(start + batch_size, n_tr)
            xb = X_shuf[start:end]
            yb = Y_shuf[start:end]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.bfloat16):
                pred = model(xb)
                loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * (end - start)
        scheduler.step()
        final_loss_tensor = running_loss / n_tr

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    final_mse = float(final_loss_tensor.item())
    return elapsed, final_mse


@torch.no_grad()
def infer_inv_model(
    model: ForceMLP,
    X_gpu: torch.Tensor,
    batch_size: int = 16384,
    return_features: bool = False,
) -> tuple:
    model.eval()
    n = X_gpu.shape[0]
    preds = np.empty((n, 3), dtype=np.float32)
    feats = np.empty((n, 128), dtype=np.float32) if return_features else None
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        if return_features:
            p, h = model.forward_with_features(X_gpu[s:e])
            preds[s:e] = p.cpu().numpy()
            feats[s:e] = h.cpu().numpy()
        else:
            preds[s:e] = model(X_gpu[s:e]).cpu().numpy()
    return (preds, feats) if return_features else (preds, None)


def compute_split_cp_qhat(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    scores = np.sort(np.linalg.norm(y_pred.astype(np.float64) - y_true.astype(np.float64), axis=1))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(scores[k - 1]) if k <= n else float("inf")


def compute_mahalanobis(
    h_train: np.ndarray,
    h_all: np.ndarray,
    ridge: float = MAHA_RIDGE,
    batch_size: int = 65536,
) -> tuple:
    """Fit mean & regularized inverse covariance strictly on ID_Train features (float64)."""
    ht = h_train.astype(np.float64)
    mu = ht.mean(axis=0)
    centered = ht - mu
    cov = (centered.T @ centered) / max(len(ht) - 1, 1)
    dim = cov.shape[0]
    cov_reg = cov + ridge * np.eye(dim, dtype=np.float64)
    eigvals = np.linalg.eigvalsh(cov_reg)
    cond_cov = float(eigvals[-1] / max(eigvals[0], 1e-12))
    prec = np.linalg.inv(cov_reg)

    dists = np.empty(len(h_all), dtype=np.float32)
    for s in range(0, len(h_all), batch_size):
        e = min(s + batch_size, len(h_all))
        diff = h_all[s:e].astype(np.float64) - mu
        sq = np.einsum("ij,jk,ik->i", diff, prec, diff)
        dists[s:e] = np.sqrt(np.maximum(sq, 0.0)).astype(np.float32)
    return dists, mu, cond_cov


def compute_cpw_biotac_metrics(
    g_fwd: ForwardBioTacNet,
    X_norm_gpu: torch.Tensor,
    x_hat_np: np.ndarray,
    delta_fwd_np: np.ndarray,
    device: torch.device,
    batch_size: int = 8192,
) -> dict:
    """
    Evaluate forward-consistency residuals and exact batched Jacobian SVD
    J = d g_fwd(x) / d x in R^{44 x 3} on RTX 4080.
    """
    g_fwd.eval()
    n = len(x_hat_np)
    delta_t = torch.tensor(delta_fwd_np, dtype=torch.float32, device=device)

    s_fwd_max = np.empty(n, dtype=np.float32)
    s_fwd_l2 = np.empty(n, dtype=np.float32)
    raw_res_l2 = np.empty(n, dtype=np.float32)
    sigma_min = np.empty(n, dtype=np.float32)
    sigma_max = np.empty(n, dtype=np.float32)
    cond_j = np.empty(n, dtype=np.float32)
    r_phys = np.empty(n, dtype=np.float32)
    r_phys_weighted = np.empty(n, dtype=np.float32)

    def fwd_single(force_3: torch.Tensor) -> torch.Tensor:
        return g_fwd(force_3)

    jac_fn = vmap(jacfwd(fwd_single))

    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xh_b = torch.tensor(x_hat_np[s:e], dtype=torch.float32, device=device)
            y_obs_b = X_norm_gpu[s:e]

            y_hat_b = g_fwd(xh_b)
            res_b = y_obs_b - y_hat_b
            abs_res_b = torch.abs(res_b)
            norm_res_b = abs_res_b / (delta_t[None, :] + EPS_NORM)

            s_max_b = torch.max(norm_res_b, dim=1).values
            s_l2_b = torch.sqrt(torch.mean(norm_res_b ** 2, dim=1))
            l2_res_b = torch.linalg.norm(res_b, dim=1)
            l2_wres_b = torch.linalg.norm(norm_res_b, dim=1)

            # Exact Jacobian (B, 44, 3) and exact singular values (B, 3)
            J_b = jac_fn(xh_b)
            sv_b = torch.linalg.svdvals(J_b)  # sorted descending: [s_max, s_mid, s_min]
            smax_b = sv_b[:, 0]
            smin_b = sv_b[:, -1]

            smin_clamped = torch.clamp(smin_b, min=EPS_SVD)
            r_p_b = l2_res_b / smin_clamped
            r_pw_b = l2_wres_b / smin_clamped
            cond_b = smax_b / torch.clamp(smin_b, min=1e-6)

            s_fwd_max[s:e] = s_max_b.cpu().numpy()
            s_fwd_l2[s:e] = s_l2_b.cpu().numpy()
            raw_res_l2[s:e] = l2_res_b.cpu().numpy()
            sigma_min[s:e] = smin_b.cpu().numpy()
            sigma_max[s:e] = smax_b.cpu().numpy()
            cond_j[s:e] = cond_b.cpu().numpy()
            r_phys[s:e] = r_p_b.cpu().numpy()
            r_phys_weighted[s:e] = r_pw_b.cpu().numpy()

    return {
        "s_fwd_max": s_fwd_max,
        "s_fwd_l2": s_fwd_l2,
        "raw_res_l2": raw_res_l2,
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "cond_j": cond_j,
        "r_phys": r_phys,
        "r_phys_weighted": r_phys_weighted,
    }


def main() -> None:
    t_total = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "processed" / "biotac_slide_dataset.npz"
    run_dir = project_root / "runs" / "stage2b_biotac_cpw"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(run_dir / "study_2b.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    logger.info("=== P61 Track 2B: CPW-BioTac v1 + Strong Baselines (GPU-Resident) ===")
    logger.info(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | Device: {device} ({gpu_name})")

    assert data_path.exists(), f"Missing Stage 1 processed dataset: {data_path}"
    data = np.load(data_path, allow_pickle=False)
    X_raw = data["X"].astype(np.float32)
    Y_raw = data["Y"].astype(np.float32)
    group_id = data["group_id"]
    object_id = data["object_id"]
    split = data["split"]
    mu_eff = data["mu_eff"].astype(np.float32)

    idx_train = np.flatnonzero(split == "ID_Train")
    idx_calib = np.flatnonzero(split == "ID_Calib")
    idx_test = np.flatnonzero(split == "ID_Test")
    idx_ood = np.flatnonzero(split == "OOD_CrossObj")
    idx_mat19 = np.flatnonzero((split == "OOD_CrossObj") & (object_id == "mat19"))

    logger.info(
        f"Reused Stage 1 splits: ID_Train={len(idx_train)}, ID_Calib={len(idx_calib)}, "
        f"ID_Test={len(idx_test)}, OOD_CrossObj={len(idx_ood)} (mat19={len(idx_mat19)})"
    )

    # Fit scalers & saturation bounds STRICTLY on ID_Train
    X_mean = X_raw[idx_train].mean(axis=0, dtype=np.float64).astype(np.float32)
    X_std = X_raw[idx_train].std(axis=0, dtype=np.float64).astype(np.float32)
    X_std = np.where(X_std < 1e-6, 1.0, X_std).astype(np.float32)

    Y_mean = Y_raw[idx_train].mean(axis=0, dtype=np.float64).astype(np.float32)
    Y_std = Y_raw[idx_train].std(axis=0, dtype=np.float64).astype(np.float32)
    Y_std = np.where(Y_std < 1e-6, 1.0, Y_std).astype(np.float32)

    y_sat_min = X_raw[idx_train].min(axis=0)
    y_sat_max = X_raw[idx_train].max(axis=0)

    X_norm = ((X_raw - X_mean) / X_std).astype(np.float32)

    # Keep entire dataset resident in RTX 4080 VRAM (~150 MB total)
    X_all_gpu = torch.from_numpy(X_norm).to(device)
    Y_all_gpu = torch.from_numpy(Y_raw).to(device)
    idx_tr_gpu = torch.from_numpy(idx_train).to(device)
    X_tr_gpu = X_all_gpu[idx_tr_gpu]
    Y_tr_gpu = Y_all_gpu[idx_tr_gpu]
    logger.info(
        f"Loaded tensors directly into VRAM: X_all={tuple(X_all_gpu.shape)} "
        f"({X_all_gpu.nelement() * 4 / 1e6:.1f} MB), X_tr={tuple(X_tr_gpu.shape)}"
    )

    # ------------------------------------------------------------------
    # 1. Base ForceMLP (Standard SCP + backbone for Mahalanobis & CPW)
    # ------------------------------------------------------------------
    base_model = ForceMLP(in_dim=44, hidden_dims=(256, 256, 128), out_dim=3).to(device)
    t_base, mse_base = train_gpu_resident(
        base_model, X_tr_gpu, Y_tr_gpu, EPOCHS_INV, BATCH_SIZE, LR, WEIGHT_DECAY, SEED_BASE, device
    )
    logger.info(
        f"[Base ForceMLP / Standard SCP] Trained 50 epochs in {t_base:.2f}s | "
        f"Final Train MSE={mse_base:.5f}, RMSE={np.sqrt(mse_base):.5f} N"
    )
    y_pred_base, h_all = infer_inv_model(base_model, X_all_gpu, return_features=True)
    q_hat_scp = compute_split_cp_qhat(Y_raw[idx_calib], y_pred_base[idx_calib], ALPHA_CP)
    logger.info(f"[Standard SCP] Calibrated on ID_Calib: q_hat_scp={q_hat_scp:.6f} N (width={2*q_hat_scp:.6f} N)")

    # ------------------------------------------------------------------
    # 2. Deep Ensembles (5x independent ForceMLP models)
    # ------------------------------------------------------------------
    ens_preds = np.empty((len(ENSEMBLE_SEEDS), len(X_raw), 3), dtype=np.float32)
    ens_times = []
    for i, sd in enumerate(ENSEMBLE_SEEDS):
        m_ens = ForceMLP(in_dim=44, hidden_dims=(256, 256, 128), out_dim=3).to(device)
        t_m, mse_m = train_gpu_resident(
            m_ens, X_tr_gpu, Y_tr_gpu, EPOCHS_INV, BATCH_SIZE, LR, WEIGHT_DECAY, sd, device
        )
        ens_times.append(t_m)
        p_m, _ = infer_inv_model(m_ens, X_all_gpu, return_features=False)
        ens_preds[i] = p_m
        logger.info(
            f"  [Deep Ensemble {i+1}/5, seed={sd}] Trained 50 epochs in {t_m:.2f}s | "
            f"Final Train RMSE={np.sqrt(mse_m):.5f} N"
        )
    y_pred_ens = ens_preds.mean(axis=0).astype(np.float32)
    # Ensemble uncertainty score: L2 std across 5 members (in Newtons)
    score_ens = np.sqrt(np.sum(np.var(ens_preds, axis=0, ddof=1), axis=1)).astype(np.float32)
    q_hat_ens = compute_split_cp_qhat(Y_raw[idx_calib], y_pred_ens[idx_calib], ALPHA_CP)
    logger.info(
        f"[Deep Ensembles 5x] Mean single-model time={np.mean(ens_times):.2f}s | "
        f"q_hat_ens={q_hat_ens:.6f} N (width={2*q_hat_ens:.6f} N)"
    )

    # ------------------------------------------------------------------
    # 3. Mahalanobis OOD Detector (strictly on ID_Train penultimate features)
    # ------------------------------------------------------------------
    t_maha = time.perf_counter()
    score_maha, _, cond_maha = compute_mahalanobis(h_all[idx_train], h_all, ridge=MAHA_RIDGE)
    logger.info(
        f"[Mahalanobis] Fitted on ID_Train (dim=128, ridge={MAHA_RIDGE}, cond={cond_maha:.2e}) "
        f"and scored all {len(h_all)} samples in {time.perf_counter() - t_maha:.2f}s"
    )

    # ------------------------------------------------------------------
    # 4. CPW-BioTac v1: Forward Physical Model g_fwd + Jacobian Sensitivity
    # ------------------------------------------------------------------
    g_fwd = ForwardBioTacNet(
        y_mean=torch.from_numpy(Y_mean).to(device),
        y_std=torch.from_numpy(Y_std).to(device),
        in_dim=3,
        hidden_dims=(128, 256, 256),
        out_dim=44,
    ).to(device)
    t_fwd, mse_fwd = train_gpu_resident(
        g_fwd, Y_tr_gpu, X_tr_gpu, EPOCHS_FWD, BATCH_SIZE, LR, WEIGHT_DECAY, SEED_FWD, device
    )
    logger.info(
        f"[CPW-BioTac Forward Model g_fwd] Trained 50 epochs in {t_fwd:.2f}s | "
        f"Final Train Standardized MSE={mse_fwd:.5f} (RMSE={np.sqrt(mse_fwd):.5f} sigma)"
    )

    # Calibrate per-channel residual envelope Delta_fwd (95th percentile) STRICTLY on ID_Calib
    g_fwd.eval()
    with torch.no_grad():
        cal_true_pred = np.empty((len(idx_calib), 44), dtype=np.float32)
        for s in range(0, len(idx_calib), 16384):
            e = min(s + 16384, len(idx_calib))
            cal_true_pred[s:e] = g_fwd(Y_all_gpu[idx_calib[s:e]]).cpu().numpy()
    cal_abs_res = np.abs(X_norm[idx_calib] - cal_true_pred)
    delta_fwd = np.percentile(cal_abs_res, 95.0, axis=0).astype(np.float32)
    logger.info(
        f"[CPW-BioTac Calibration] Delta_fwd (P95 on ID_Calib, 44 ch): "
        f"min={delta_fwd.min():.4f}, median={np.median(delta_fwd):.4f}, max={delta_fwd.max():.4f}"
    )

    # Compute CPW scores on Calib + Test + OOD (and Train for completeness on eval subsets)
    t_jac = time.perf_counter()
    cpw_all = compute_cpw_biotac_metrics(g_fwd, X_all_gpu, y_pred_base, delta_fwd, device)
    t_jac_el = time.perf_counter() - t_jac
    logger.info(
        f"[CPW-BioTac Inference & Batched Jacobian SVD] Scored all {len(X_raw)} samples in {t_jac_el:.2f}s"
    )

    # Physical saturation & domain validity flags (based strictly on ID_Train bounds & Fz >= 0)
    sat_violation = np.any((X_raw < y_sat_min[None, :]) | (X_raw > y_sat_max[None, :]), axis=1)
    fz_neg_violation = y_pred_base[:, 2] < 0.0

    # Calibrate reference scales strictly on ID_Calib (95th percentile)
    gamma95_max = float(np.percentile(cpw_all["s_fwd_max"][idx_calib], 95.0))
    gamma95_l2 = float(np.percentile(cpw_all["s_fwd_l2"][idx_calib], 95.0))
    tau95_rphys = float(np.percentile(cpw_all["r_phys"][idx_calib], 95.0))

    # Unified CPW-BioTac v1 scores (monotone: lower = better certified, higher = abstain first)
    # 1) Primary unified score combining L2 forward consistency + Jacobian sensitivity radius
    score_cpw_v1 = np.maximum(
        cpw_all["s_fwd_l2"] / max(gamma95_l2, 1e-6),
        cpw_all["r_phys"] / max(tau95_rphys, 1e-6),
    ).astype(np.float32)
    # 2) Strict max-channel unified score (for ablation)
    score_cpw_v1_max = np.maximum(
        cpw_all["s_fwd_max"] / max(gamma95_max, 1e-6),
        cpw_all["r_phys"] / max(tau95_rphys, 1e-6),
    ).astype(np.float32)

    # Log Jacobian conditioning diagnostics across splits (honest inspection of ill-conditioning)
    for name, idx in [("ID_Calib", idx_calib), ("ID_Test", idx_test), ("OOD_CrossObj", idx_ood), ("mat19", idx_mat19)]:
        smin = cpw_all["sigma_min"][idx]
        cj = cpw_all["cond_j"][idx]
        sv_rate = float(sat_violation[idx].mean())
        logger.info(
            f"  [Jacobian & Physics Diag {name:12s}] sigma_min: p05={np.percentile(smin,5):.4f}, med={np.median(smin):.4f} | "
            f"cond(J): med={np.median(cj):.2f}, p95={np.percentile(cj,95):.2f} | "
            f"sat_oob_rate={sv_rate:.4f}, fz<0_rate={float(fz_neg_violation[idx].mean()):.4f}"
        )

    # Save weights
    torch.save(
        {
            "base_mlp": base_model.state_dict(),
            "g_fwd": g_fwd.state_dict(),
            "X_mean": X_mean,
            "X_std": X_std,
            "Y_mean": Y_mean,
            "Y_std": Y_std,
            "delta_fwd": delta_fwd,
        },
        run_dir / "models_2b.pt",
    )

    # Save all outputs required by independent verify_2b.py
    out_npz = run_dir / "outputs_2b.npz"
    np.savez_compressed(
        out_npz,
        y_true=Y_raw,
        y_pred_base=y_pred_base,
        y_pred_ens=y_pred_ens,
        group_id=group_id,
        object_id=object_id,
        split=split,
        mu_eff=mu_eff,
        idx_id_train=idx_train,
        idx_id_calib=idx_calib,
        idx_id_test=idx_test,
        idx_ood_cross_obj=idx_ood,
        idx_mat19=idx_mat19,
        score_ens=score_ens,
        score_maha=score_maha,
        score_cpw_v1=score_cpw_v1,
        score_cpw_v1_max=score_cpw_v1_max,
        s_fwd_max=cpw_all["s_fwd_max"],
        s_fwd_l2=cpw_all["s_fwd_l2"],
        r_phys=cpw_all["r_phys"],
        r_phys_weighted=cpw_all["r_phys_weighted"],
        sigma_min=cpw_all["sigma_min"],
        sigma_max=cpw_all["sigma_max"],
        cond_j=cpw_all["cond_j"],
        sat_violation=sat_violation,
        fz_neg_violation=fz_neg_violation,
        delta_fwd=delta_fwd,
    )

    meta = {
        "stage": "stage2b_biotac_cpw",
        "device": str(device),
        "gpu_name": gpu_name,
        "training_times_sec": {
            "base_mlp_50ep": float(t_base),
            "ensemble_5x_each_50ep": [float(x) for x in ens_times],
            "ensemble_mean_single_50ep": float(np.mean(ens_times)),
            "g_fwd_50ep": float(t_fwd),
            "jacobian_svd_all_786k": float(t_jac_el),
            "total_script_sec": float(time.perf_counter() - t_total),
        },
        "conformal": {
            "alpha": ALPHA_CP,
            "q_hat_scp": q_hat_scp,
            "interval_width_scp": 2.0 * q_hat_scp,
            "q_hat_ens": q_hat_ens,
            "interval_width_ens": 2.0 * q_hat_ens,
        },
        "cpw_calibration_id_calib": {
            "gamma95_max": gamma95_max,
            "gamma95_l2": gamma95_l2,
            "tau95_rphys": tau95_rphys,
            "eps_svd": EPS_SVD,
            "delta_fwd_median": float(np.median(delta_fwd)),
        },
        "mahalanobis": {
            "feature_dim": 128,
            "ridge": MAHA_RIDGE,
            "cov_cond_number": cond_maha,
        },
    }
    with open(run_dir / "meta_2b.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Saved Track 2B outputs to: {out_npz}")
    logger.info(f"Total study_2b.py runtime: {time.perf_counter() - t_total:.2f}s. Run src/verify_2b.py for audit.")


if __name__ == "__main__":
    main()
