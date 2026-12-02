"""
Track 3A (Strategic Upgrade): BioTac Quasi-Static 20-Channel CPW-Hybrid v2 + 6-Method Comparison
(incl. 2026 PR-CP Baseline & Mahalanobis_OOD) + 2x2 Ablation
(src/study_3a_biotac_v2.py).

Strictly reuses Stage 1 leakage-free splits of BioTac_slide_20_50:
  ID_Train (352,314 / 450 groups), ID_Calib (117,442 / 150 groups),
  ID_Test  (117,450 / 150 groups), OOD_CrossObj (199,335 / 250 groups, mat16..mat20).

All models & statistics fitted STRICTLY on ID_Train (VRAM-resident, bs=4096, fused AdamW, <10s/model).
All conformal quantiles, PR-CP thresholds, and channel envelopes calibrated STRICTLY on ID_Calib.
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


SEED_BASE = 42
ENSEMBLE_SEEDS = [101, 102, 103, 104, 105]
SEED_FWD = 2026
ALPHA_CP = 0.05
EPOCHS = 24
BATCH_SIZE = 4096
LR = 3e-3
WEIGHT_DECAY = 1e-4
GRID_N = 41  # 41 x 41 x 41 = 68,921 3D force grid points
CHUNK_SIZE = 256
EPS_NORM = 1e-6
MAHA_RIDGE = 1e-4
RHO_LIST = (0.0, 0.25, 0.5)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage3a_study")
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
    """Inverse 3-axis force estimator: 44 BioTac channels -> (Fx, Fy, Fz) with penultimate features."""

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


class ForwardSurrogateNet(nn.Module):
    """Forward physical surrogate g_fwd: physical force (Fx, Fy, Fz) -> standardized sensor channels."""

    def __init__(
        self,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
        out_dim: int,
        hidden_dims=(128, 256, 256),
    ):
        super().__init__()
        self.register_buffer("y_mean", y_mean.clone())
        self.register_buffer("y_std", y_std.clone())
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dims[0]),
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
        z = (force_raw - self.y_mean) / self.y_std
        return self.net(z)


def warmup_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        return
    m = nn.Linear(44, 3).to(device)
    x = torch.randn(4096, 44, device=device)
    y = torch.randn(4096, 3, device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
    opt.zero_grad(set_to_none=True)
    ((m(x) - y) ** 2).mean().backward()
    opt.step()
    torch.cuda.synchronize()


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
    """Pure VRAM-resident float32 training with batch_size=4096 + fused AdamW (<10s/model on RTX 4080)."""
    set_deterministic(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    n_tr = X_tr_gpu.shape[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    final_loss_t = torch.zeros((), device=device)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        X_shuf = X_tr_gpu[perm]
        Y_shuf = Y_tr_gpu[perm]
        running = torch.zeros((), device=device)
        for s in range(0, n_tr, batch_size):
            e = min(s + batch_size, n_tr)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X_shuf[s:e]), Y_shuf[s:e])
            loss.backward()
            optimizer.step()
            running += loss.detach() * (e - s)
        scheduler.step()
        final_loss_t = running / n_tr

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return elapsed, float(final_loss_t.item())


@torch.no_grad()
def predict_batched(model: nn.Module, X_gpu: torch.Tensor, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    n = X_gpu.shape[0]
    out_list = []
    for s in range(0, n, batch_size):
        out_list.append(model(X_gpu[s : min(s + batch_size, n)]).cpu().numpy())
    return np.concatenate(out_list, axis=0).astype(np.float32)


@torch.no_grad()
def predict_with_features_batched(model: ForceMLP, X_gpu: torch.Tensor, batch_size: int = 16384) -> tuple:
    model.eval()
    n = X_gpu.shape[0]
    preds = np.empty((n, 3), dtype=np.float32)
    feats = np.empty((n, 128), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        p, h = model.forward_with_features(X_gpu[s:e])
        preds[s:e] = p.cpu().numpy()
        feats[s:e] = h.cpu().numpy()
    return preds, feats


def compute_mahalanobis_strict(
    h_train: np.ndarray,
    h_eval: np.ndarray,
    ridge: float = MAHA_RIDGE,
    batch_size: int = 65536,
) -> tuple:
    """Fit mean & regularized precision strictly on ID_Train penultimate features (float64)."""
    ht = h_train.astype(np.float64)
    mu = ht.mean(axis=0)
    centered = ht - mu
    cov = (centered.T @ centered) / max(len(ht) - 1, 1)
    cov_reg = cov + ridge * np.eye(cov.shape[0], dtype=np.float64)
    eigvals = np.linalg.eigvalsh(cov_reg)
    cond = float(eigvals[-1] / max(eigvals[0], 1e-12))
    prec = np.linalg.inv(cov_reg)

    dists = np.empty(len(h_eval), dtype=np.float32)
    for s in range(0, len(h_eval), batch_size):
        e = min(s + batch_size, len(h_eval))
        diff = h_eval[s:e].astype(np.float64) - mu
        sq = np.einsum("ij,jk,ik->i", diff, prec, diff)
        dists[s:e] = np.sqrt(np.maximum(sq, 0.0)).astype(np.float32)
    return dists, cond


def compute_split_cp_qhat(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    scores = np.sort(np.linalg.norm(y_pred.astype(np.float64) - y_true.astype(np.float64), axis=1))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(scores[k - 1]) if k <= n else float("inf")


def compute_scalar_cp_qhat(scores_1d: np.ndarray, alpha: float) -> float:
    sc = np.sort(scores_1d.astype(np.float64))
    n = len(sc)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(sc[k - 1]) if k <= n else float("inf")


def build_force_grid(Y_train: np.ndarray, n_per_axis: int = GRID_N) -> tuple:
    """Construct 41x41x41 = 68,921 3D candidate force grid covering ID_Train bounds +/-15%, Fz >= 0."""
    y_min = Y_train.min(axis=0).astype(np.float64)
    y_max = Y_train.max(axis=0).astype(np.float64)
    span = y_max - y_min
    lo = y_min - 0.15 * span
    hi = y_max + 0.15 * span
    lo[2] = max(0.0, lo[2])

    g0 = np.linspace(lo[0], hi[0], n_per_axis, dtype=np.float32)
    g1 = np.linspace(lo[1], hi[1], n_per_axis, dtype=np.float32)
    g2 = np.linspace(lo[2], hi[2], n_per_axis, dtype=np.float32)
    mesh = np.meshgrid(g0, g1, g2, indexing="ij")
    C = np.stack([m.ravel() for m in mesh], axis=1).astype(np.float32)
    grid_step = ((hi - lo) / (n_per_axis - 1)).astype(np.float64)
    return C, lo, hi, grid_step


@torch.no_grad()
def retrieve_preimage_3d(
    Y_obs_gpu: torch.Tensor,
    H_C_gpu: torch.Tensor,
    C_gpu: torch.Tensor,
    x_hat_base_gpu: torch.Tensor,
    scale_vec_gpu: torch.Tensor,
    rhos: tuple = (0.0,),
    x_hat_ens_gpu: torch.Tensor = None,
    chunk_size: int = CHUNK_SIZE,
) -> dict:
    """
    GPU-vectorized Theorem 2 3D preimage envelope retrieval via exact fused L_inf cdist.
    d(y, m) = max_c |y_c - H_C[m, c]| / (scale_c + 1e-6).
    """
    n = Y_obs_gpu.shape[0]
    inv_scale = 1.0 / (scale_vec_gpu + EPS_NORM)
    Y_scaled = Y_obs_gpu * inv_scale[None, :]
    H_scaled = H_C_gpu * inv_scale[None, :]

    c0, c1, c2 = C_gpu[:, 0], C_gpu[:, 1], C_gpu[:, 2]
    big_pos = torch.tensor(1e9, dtype=torch.float32, device=C_gpu.device)
    big_neg = torch.tensor(-1e9, dtype=torch.float32, device=C_gpu.device)

    d_min_all = np.empty(n, dtype=np.float32)
    out_by_rho = {}
    for rho in rhos:
        out_by_rho[rho] = {
            "empty": np.empty(n, dtype=bool),
            "r_cert_base": np.empty(n, dtype=np.float32),
            "r_cert_ens": np.empty(n, dtype=np.float32) if x_hat_ens_gpu is not None else None,
        }

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        D = torch.cdist(Y_scaled[s:e], H_scaled, p=float("inf"))
        d_min_all[s:e] = D.min(dim=1).values.cpu().numpy()

        xh_b = x_hat_base_gpu[s:e]
        xh_e = x_hat_ens_gpu[s:e] if x_hat_ens_gpu is not None else None

        for rho in rhos:
            feas = D <= (1.0 + rho)
            empty = feas.sum(dim=1) == 0

            xmin = torch.stack([
                torch.where(feas, c0[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c1[None, :], big_pos).min(dim=1).values,
                torch.where(feas, c2[None, :], big_pos).min(dim=1).values,
            ], dim=1)
            xmax = torch.stack([
                torch.where(feas, c0[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c1[None, :], big_neg).max(dim=1).values,
                torch.where(feas, c2[None, :], big_neg).max(dim=1).values,
            ], dim=1)

            r_base = torch.maximum(torch.abs(xh_b - xmin), torch.abs(xmax - xh_b)).max(dim=1).values
            r_base = torch.where(empty, torch.tensor(float("inf"), device=C_gpu.device), r_base)

            st = out_by_rho[rho]
            st["empty"][s:e] = empty.cpu().numpy()
            st["r_cert_base"][s:e] = r_base.cpu().numpy()

            if xh_e is not None:
                r_ens = torch.maximum(torch.abs(xh_e - xmin), torch.abs(xmax - xh_e)).max(dim=1).values
                r_ens = torch.where(empty, torch.tensor(float("inf"), device=C_gpu.device), r_ens)
                st["r_cert_ens"][s:e] = r_ens.cpu().numpy()

    return {"d_min": d_min_all, "by_rho": out_by_rho}


def make_preimage_score(r_cert: np.ndarray, d_min: np.ndarray, empty: np.ndarray) -> np.ndarray:
    return np.where(empty, 1000.0 + d_min, r_cert).astype(np.float32)


def main() -> None:
    t_total = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "processed" / "biotac_slide_dataset.npz"
    run_dir = project_root / "runs" / "stage3a_biotac_v2"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(run_dir / "study_3a.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    warmup_cuda(device)

    logger.info("=== P61 Track 3A (Upgraded): 6-Method Comparison (incl. PR-CP & Mahalanobis) + 2x2 Ablation ===")
    logger.info(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | Device: {device} ({gpu_name})")

    assert data_path.exists(), f"Missing Stage 1 dataset: {data_path}"
    data = np.load(data_path, allow_pickle=False)
    X_raw = data["X"].astype(np.float32)
    Y_raw = data["Y"].astype(np.float32)
    group_id = data["group_id"]
    object_id = data["object_id"]
    split = data["split"]
    feature_names = [str(f) for f in data["feature_names"].tolist()]

    quasi_idx = [i for i, name in enumerate(feature_names) if name == "pdc" or name.startswith("ele")]
    assert len(quasi_idx) == 20, f"Expected 20 quasi-static channels, got {len(quasi_idx)}"
    quasi_names = [feature_names[i] for i in quasi_idx]
    logger.info(f"Isolated 20 quasi-static channels: {quasi_names}")

    idx_train = np.flatnonzero(split == "ID_Train")
    idx_calib = np.flatnonzero(split == "ID_Calib")
    idx_test = np.flatnonzero(split == "ID_Test")
    idx_ood = np.flatnonzero(split == "OOD_CrossObj")
    idx_mat19 = np.flatnonzero((split == "OOD_CrossObj") & (object_id == "mat19"))

    eval_idx = np.concatenate([idx_calib, idx_test, idx_ood])
    eval_calib_local = np.arange(0, len(idx_calib))
    eval_test_local = np.arange(len(idx_calib), len(idx_calib) + len(idx_test))
    eval_ood_local = np.arange(len(idx_calib) + len(idx_test), len(eval_idx))
    eval_mat19_local = eval_ood_local[object_id[idx_ood] == "mat19"]

    logger.info(
        f"Reused Stage 1 splits: ID_Train={len(idx_train)}, ID_Calib={len(idx_calib)}, "
        f"ID_Test={len(idx_test)}, OOD_CrossObj={len(idx_ood)} (mat19={len(idx_mat19)})"
    )

    # Fit scalers STRICTLY on ID_Train
    X_mean = X_raw[idx_train].mean(axis=0, dtype=np.float64).astype(np.float32)
    X_std = X_raw[idx_train].std(axis=0, dtype=np.float64).astype(np.float32)
    X_std = np.where(X_std < 1e-6, 1.0, X_std).astype(np.float32)

    Y_mean = Y_raw[idx_train].mean(axis=0, dtype=np.float64).astype(np.float32)
    Y_std = Y_raw[idx_train].std(axis=0, dtype=np.float64).astype(np.float32)
    Y_std = np.where(Y_std < 1e-6, 1.0, Y_std).astype(np.float32)

    X_norm = ((X_raw - X_mean) / X_std).astype(np.float32)

    X_tr_44_gpu = torch.from_numpy(X_norm[idx_train]).to(device)
    X_tr_20_gpu = X_tr_44_gpu[:, quasi_idx].contiguous()
    Y_tr_gpu = torch.from_numpy(Y_raw[idx_train]).to(device)

    X_ev_44_gpu = torch.from_numpy(X_norm[eval_idx]).to(device)
    X_ev_20_gpu = X_ev_44_gpu[:, quasi_idx].contiguous()
    Y_ev_gpu = torch.from_numpy(Y_raw[eval_idx]).to(device)

    # ------------------------------------------------------------------
    # 1. Base ForceMLP (Standard_SCP) + Penultimate Features (Mahalanobis_OOD)
    # ------------------------------------------------------------------
    base_mlp = ForceMLP(in_dim=44, hidden_dims=(256, 256, 128), out_dim=3).to(device)
    t_base, mse_base = train_gpu_resident(
        base_mlp, X_tr_44_gpu, Y_tr_gpu, EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, SEED_BASE, device
    )
    logger.info(
        f"[Base ForceMLP / Standard_SCP] {EPOCHS} epochs (bs={BATCH_SIZE}) in {t_base:.2f}s | "
        f"Train RMSE={np.sqrt(mse_base):.5f} N"
    )
    _, h_train = predict_with_features_batched(base_mlp, X_tr_44_gpu)
    y_pred_base_ev, h_ev = predict_with_features_batched(base_mlp, X_ev_44_gpu)
    q_hat_scp = compute_split_cp_qhat(Y_raw[idx_calib], y_pred_base_ev[eval_calib_local], ALPHA_CP)
    logger.info(f"[Standard_SCP] ID_Calib q_hat_scp={q_hat_scp:.6f} N (width={2*q_hat_scp:.6f} N)")

    t_maha = time.perf_counter()
    score_maha_ev, cond_maha = compute_mahalanobis_strict(h_train, h_ev, ridge=MAHA_RIDGE)
    logger.info(
        f"[Mahalanobis_OOD] Fitted strictly on ID_Train (dim=128, ridge={MAHA_RIDGE}, cond={cond_maha:.2e}) "
        f"in {time.perf_counter() - t_maha:.2f}s"
    )

    # ------------------------------------------------------------------
    # 2. Deep_Ensembles_5x
    # ------------------------------------------------------------------
    ens_preds_ev = np.empty((len(ENSEMBLE_SEEDS), len(eval_idx), 3), dtype=np.float32)
    ens_times = []
    for i, sd in enumerate(ENSEMBLE_SEEDS):
        m_ens = ForceMLP(in_dim=44, hidden_dims=(256, 256, 128), out_dim=3).to(device)
        t_m, mse_m = train_gpu_resident(
            m_ens, X_tr_44_gpu, Y_tr_gpu, EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, sd, device
        )
        ens_times.append(t_m)
        ens_preds_ev[i] = predict_batched(m_ens, X_ev_44_gpu)
        logger.info(
            f"  [Deep Ensemble {i+1}/5, seed={sd}] {EPOCHS} epochs in {t_m:.2f}s | Train RMSE={np.sqrt(mse_m):.5f} N"
        )
    y_pred_ens_ev = ens_preds_ev.mean(axis=0).astype(np.float32)
    score_ens_ev = np.sqrt(np.sum(np.var(ens_preds_ev, axis=0, ddof=1), axis=1)).astype(np.float32)
    q_hat_ens = compute_split_cp_qhat(Y_raw[idx_calib], y_pred_ens_ev[eval_calib_local], ALPHA_CP)
    logger.info(
        f"[Deep_Ensembles_5x] Mean time={np.mean(ens_times):.2f}s/model | "
        f"ID_Calib q_hat_ens={q_hat_ens:.6f} N (width={2*q_hat_ens:.6f} N)"
    )

    # ------------------------------------------------------------------
    # 3. Forward Surrogates: g_fwd_quasi (20ch) & g_fwd_44ch (ablation)
    # ------------------------------------------------------------------
    y_mean_t = torch.from_numpy(Y_mean).to(device)
    y_std_t = torch.from_numpy(Y_std).to(device)

    g_fwd_20 = ForwardSurrogateNet(y_mean_t, y_std_t, out_dim=20).to(device)
    t_fwd20, mse_fwd20 = train_gpu_resident(
        g_fwd_20, Y_tr_gpu, X_tr_20_gpu, EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, SEED_FWD, device
    )
    logger.info(
        f"[g_fwd_quasi (20ch)] {EPOCHS} epochs in {t_fwd20:.2f}s | "
        f"Train Std MSE={mse_fwd20:.5f} (RMSE={np.sqrt(mse_fwd20):.5f} sigma)"
    )

    g_fwd_44 = ForwardSurrogateNet(y_mean_t, y_std_t, out_dim=44).to(device)
    t_fwd44, mse_fwd44 = train_gpu_resident(
        g_fwd_44, Y_tr_gpu, X_tr_44_gpu, EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, SEED_FWD, device
    )
    logger.info(
        f"[g_fwd_44ch (ablation)] {EPOCHS} epochs in {t_fwd44:.2f}s | "
        f"Train Std MSE={mse_fwd44:.5f} (RMSE={np.sqrt(mse_fwd44):.5f} sigma)"
    )

    # ------------------------------------------------------------------
    # 4. 2026 Anti-Collision Baseline: Physics_Residual_CP (PR-CP)
    #    s_PR(y, x_hat) = || y_quasi - g_fwd_quasi(x_hat) ||_2
    # ------------------------------------------------------------------
    xh_base_gpu = torch.from_numpy(y_pred_base_ev).to(device)
    xh_ens_gpu = torch.from_numpy(y_pred_ens_ev).to(device)
    g_pred_at_xhat_20 = predict_batched(g_fwd_20, xh_base_gpu)
    y_obs_20_ev = X_norm[eval_idx][:, quasi_idx]
    score_pr_cp_ev = np.linalg.norm(y_obs_20_ev.astype(np.float64) - g_pred_at_xhat_20.astype(np.float64), axis=1).astype(np.float32)
    q_hat_pr_cp = compute_scalar_cp_qhat(score_pr_cp_ev[eval_calib_local], ALPHA_CP)
    logger.info(
        f"[Physics_Residual_CP (PR-CP)] Calibrated on ID_Calib (95%): q_pr_cp={q_hat_pr_cp:.6f} "
        f"(ID_Test reject={(score_pr_cp_ev[eval_test_local] > q_hat_pr_cp).mean():.4f}, "
        f"OOD reject={(score_pr_cp_ev[eval_ood_local] > q_hat_pr_cp).mean():.4f}, "
        f"mat19 reject={(score_pr_cp_ev[eval_mat19_local] > q_hat_pr_cp).mean():.4f})"
    )

    # ------------------------------------------------------------------
    # 5. Calibrate Per-Channel & Unweighted Residual Envelopes STRICTLY on ID_Calib
    # ------------------------------------------------------------------
    cal_pred_20 = predict_batched(g_fwd_20, Y_ev_gpu[eval_calib_local])
    cal_abs_20 = np.abs(X_norm[idx_calib][:, quasi_idx] - cal_pred_20)
    delta_20_p95 = np.percentile(cal_abs_20, 95.0, axis=0).astype(np.float32)
    delta_20_unw_p95 = float(np.percentile(cal_abs_20.max(axis=1), 95.0))

    cal_pred_44 = predict_batched(g_fwd_44, Y_ev_gpu[eval_calib_local])
    cal_abs_44 = np.abs(X_norm[idx_calib] - cal_pred_44)
    delta_44_p95 = np.percentile(cal_abs_44, 95.0, axis=0).astype(np.float32)
    delta_44_unw_p95 = float(np.percentile(cal_abs_44.max(axis=1), 95.0))

    logger.info(
        f"[ID_Calib Envelopes] 20ch P95 med={np.median(delta_20_p95):.4f}, Unw={delta_20_unw_p95:.4f} | "
        f"44ch P95 med={np.median(delta_44_p95):.4f}, Unw={delta_44_unw_p95:.4f}"
    )

    # ------------------------------------------------------------------
    # 6. Theorem 2 3D Preimage Grid Retrieval (41^3 = 68,921 points)
    # ------------------------------------------------------------------
    C_np, grid_lo, grid_hi, grid_step = build_force_grid(Y_raw[idx_train], GRID_N)
    C_gpu = torch.from_numpy(C_np).to(device)
    H_C_20_gpu = torch.from_numpy(predict_batched(g_fwd_20, C_gpu)).to(device)
    H_C_44_gpu = torch.from_numpy(predict_batched(g_fwd_44, C_gpu)).to(device)

    t_r = time.perf_counter()
    res_20_norm = retrieve_preimage_3d(
        X_ev_20_gpu, H_C_20_gpu, C_gpu, xh_base_gpu,
        torch.from_numpy(delta_20_p95).to(device),
        rhos=RHO_LIST, x_hat_ens_gpu=xh_ens_gpu, chunk_size=CHUNK_SIZE,
    )
    t_r20n = time.perf_counter() - t_r
    logger.info(f"[3D Retrieval 20ch_Normalized (3 rhos)] 434,227 samples in {t_r20n:.2f}s")

    t_r = time.perf_counter()
    res_20_unw = retrieve_preimage_3d(
        X_ev_20_gpu, H_C_20_gpu, C_gpu, xh_base_gpu,
        torch.full((20,), delta_20_unw_p95, dtype=torch.float32, device=device),
        rhos=(0.0,), chunk_size=CHUNK_SIZE,
    )
    logger.info(f"[3D Retrieval 20ch_Unweighted] in {time.perf_counter() - t_r:.2f}s")

    t_r = time.perf_counter()
    res_44_norm = retrieve_preimage_3d(
        X_ev_44_gpu, H_C_44_gpu, C_gpu, xh_base_gpu,
        torch.from_numpy(delta_44_p95).to(device),
        rhos=(0.0,), chunk_size=CHUNK_SIZE,
    )
    logger.info(f"[3D Retrieval 44ch_Normalized] in {time.perf_counter() - t_r:.2f}s")

    t_r = time.perf_counter()
    res_44_unw = retrieve_preimage_3d(
        X_ev_44_gpu, H_C_44_gpu, C_gpu, xh_base_gpu,
        torch.full((44,), delta_44_unw_p95, dtype=torch.float32, device=device),
        rhos=(0.0,), chunk_size=CHUNK_SIZE,
    )
    logger.info(f"[3D Retrieval 44ch_Unweighted] in {time.perf_counter() - t_r:.2f}s")

    for rho in RHO_LIST:
        emp = res_20_norm["by_rho"][rho]["empty"]
        rc = res_20_norm["by_rho"][rho]["r_cert_base"]
        parts = []
        for sname, loc in [("ID_Calib", eval_calib_local), ("ID_Test", eval_test_local), ("OOD", eval_ood_local), ("mat19", eval_mat19_local)]:
            fin = rc[loc][~emp[loc]]
            parts.append(f"{sname}:empty={float(emp[loc].mean()):.3f},R_med={float(np.median(fin)) if len(fin)>0 else float('inf'):.2f}N")
        logger.info(f"  [20ch_Norm P95 rho={rho:.2f}] " + " | ".join(parts))

    # ------------------------------------------------------------------
    # 7. Assemble CPW_Preimage_Only & CPW_Hybrid_v2 Scores (ID_Calib Calibrated)
    # ------------------------------------------------------------------
    dmin_20n = res_20_norm["d_min"]
    st_r0 = res_20_norm["by_rho"][0.0]
    st_r25 = res_20_norm["by_rho"][0.25]
    st_r50 = res_20_norm["by_rho"][0.5]

    score_cpw_preimage_r0 = make_preimage_score(st_r0["r_cert_base"], dmin_20n, st_r0["empty"])
    score_cpw_preimage_r25 = make_preimage_score(st_r25["r_cert_base"], dmin_20n, st_r25["empty"])
    score_cpw_preimage_r50 = make_preimage_score(st_r50["r_cert_base"], dmin_20n, st_r50["empty"])

    def build_hybrid(r_ens, dmin, emp):
        fin_cal = r_ens[eval_calib_local][~emp[eval_calib_local]]
        tau_phys = float(np.percentile(fin_cal, 95.0)) if len(fin_cal) > 0 else 1.0
        tau_epi = float(np.percentile(score_ens_ev[eval_calib_local], 95.0))
        d_ref = float(np.percentile(dmin[eval_calib_local], 95.0))
        r_norm = np.where(emp, 0.0, r_ens / max(tau_phys, 1e-6))
        epi_norm = score_ens_ev / max(tau_epi, 1e-6)
        d_norm = dmin / max(d_ref, 1e-6)
        sc = np.where(emp, 1000.0 + d_norm + epi_norm, np.maximum(r_norm, epi_norm)).astype(np.float32)
        return sc, {"tau_phys": tau_phys, "tau_epi": tau_epi, "d_ref": d_ref}

    score_hybrid_v2, hyb_refs = build_hybrid(st_r0["r_cert_ens"], dmin_20n, st_r0["empty"])
    score_hybrid_v2_r25, _ = build_hybrid(st_r25["r_cert_ens"], dmin_20n, st_r25["empty"])

    # 2x2 Ablation scores
    st_20u = res_20_unw["by_rho"][0.0]
    st_44n = res_44_norm["by_rho"][0.0]
    st_44u = res_44_unw["by_rho"][0.0]
    score_abl_20_norm = score_cpw_preimage_r0
    score_abl_20_unw = make_preimage_score(st_20u["r_cert_base"], res_20_unw["d_min"], st_20u["empty"])
    score_abl_44_norm = make_preimage_score(st_44n["r_cert_base"], res_44_norm["d_min"], st_44n["empty"])
    score_abl_44_unw = make_preimage_score(st_44u["r_cert_base"], res_44_unw["d_min"], st_44u["empty"])

    out_npz = run_dir / "outputs_3a.npz"
    np.savez_compressed(
        out_npz,
        all_group_id=group_id,
        all_object_id=object_id,
        all_split=split,
        idx_id_train=idx_train,
        idx_id_calib=idx_calib,
        idx_id_test=idx_test,
        idx_ood_cross_obj=idx_ood,
        idx_mat19=idx_mat19,
        eval_idx=eval_idx,
        eval_calib_local=eval_calib_local,
        eval_test_local=eval_test_local,
        eval_ood_local=eval_ood_local,
        eval_mat19_local=eval_mat19_local,
        y_true_ev=Y_raw[eval_idx],
        y_pred_base_ev=y_pred_base_ev,
        y_pred_ens_ev=y_pred_ens_ev,
        score_ens_ev=score_ens_ev,
        score_maha_ev=score_maha_ev,
        score_pr_cp_ev=score_pr_cp_ev,
        score_cpw_preimage_r0=score_cpw_preimage_r0,
        score_cpw_preimage_r25=score_cpw_preimage_r25,
        score_cpw_preimage_r50=score_cpw_preimage_r50,
        score_hybrid_v2=score_hybrid_v2,
        score_hybrid_v2_r25=score_hybrid_v2_r25,
        dmin_20_norm=dmin_20n,
        empty_20_norm_r0=st_r0["empty"],
        empty_20_norm_r25=st_r25["empty"],
        empty_20_norm_r50=st_r50["empty"],
        r_cert_20_norm_r0=st_r0["r_cert_base"],
        score_abl_20_norm=score_abl_20_norm,
        score_abl_20_unw=score_abl_20_unw,
        score_abl_44_norm=score_abl_44_norm,
        score_abl_44_unw=score_abl_44_unw,
        dmin_20_unw=res_20_unw["d_min"],
        dmin_44_norm=res_44_norm["d_min"],
        dmin_44_unw=res_44_unw["d_min"],
        empty_20_unw=st_20u["empty"],
        empty_44_norm=st_44n["empty"],
        empty_44_unw=st_44u["empty"],
    )

    meta = {
        "stage": "stage3a_biotac_v2_upgraded",
        "device": str(device),
        "gpu_name": gpu_name,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "quasi_channels": quasi_names,
        "grid_points": int(len(C_np)),
        "training_times_sec": {
            "base_mlp": float(t_base),
            "ensemble_each": [float(x) for x in ens_times],
            "ensemble_mean": float(np.mean(ens_times)),
            "g_fwd_quasi_20ch": float(t_fwd20),
            "g_fwd_44ch": float(t_fwd44),
            "preimage_20ch_norm_3rhos": float(t_r20n),
            "total_script": float(time.perf_counter() - t_total),
        },
        "conformal": {
            "alpha": ALPHA_CP,
            "q_hat_scp": q_hat_scp,
            "interval_width_scp": 2.0 * q_hat_scp,
            "q_hat_ens": q_hat_ens,
            "interval_width_ens": 2.0 * q_hat_ens,
            "q_hat_pr_cp": q_hat_pr_cp,
        },
        "mahalanobis": {"dim": 128, "ridge": MAHA_RIDGE, "cov_cond": cond_maha},
        "hybrid_refs_r0": hyb_refs,
    }
    with open(run_dir / "meta_3a.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Saved Track 3A artifacts to: {out_npz} (total {time.perf_counter() - t_total:.2f}s)")


if __name__ == "__main__":
    main()
