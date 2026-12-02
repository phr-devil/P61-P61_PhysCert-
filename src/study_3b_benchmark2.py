"""
Track 3B: Second Independent Sensor Benchmark — Plan A:
3D Half-Space Elasticity (Boussinesq-Cerruti) 4x4 = 16-Channel Tactile Stress Array
with 3 Hidden Physical Fault Regimes (src/study_3b_benchmark2.py).

Physics:
  4x4 taxels at (x_i, y_i) in {-6, -2, +2, +6}^2 mm, depth z0 = 3.0 mm.
  Exact 3D Boussinesq-Cerruti subsurface normal stress:
      sigma_zz(i) = (3 * z0^2) / (2 * pi * R_i^5) * (z0 * F_z + (x_i - u) * F_x + (y_i - v) * F_y)
  y_i = clip_{[-S, S]}(G * K_i * sigma_zz(i)) + eps_i,   S = 10.0 V, eps_i ~ N(0, 0.05^2).

Strict Leakage-Free Group Split:
  25 independent contact patches / indenters (group_00 .. group_24):
    ID_Train: 15 groups (30,000 samples)
    ID_Calib:  5 groups (10,000 samples)
    ID_Test:   5 groups (10,000 samples)
  3 Hidden Physical Fault Suites evaluated strictly on the 5 held-out ID_Test groups:
    - Fault_Delam30:   30% local stiffness degradation (K_i = 0.70 on 4 quadrant taxels)
    - Fault_HighShear: Friction-cone-edge high shear (0.55..0.85) + nonlinear shear-normal crosstalk
    - Fault_Sat1Ch:    Single-channel early hardware saturation rail (S_fault = 3.5 V on peak taxel)

Non-Oracle CPW_Preimage:
  Learned bilinear-clipped forward surrogate g_fwd(F, u, v) fitted STRICTLY on ID_Train,
  calibrated STRICTLY on ID_Calib, followed by GPU-vectorized 3D force preimage envelope retrieval.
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


SEED = 42
ENSEMBLE_SEEDS = [101, 102, 103, 104, 105]
SEED_FWD = 2026
ALPHA_CP = 0.05
EPOCHS = 40
BATCH_SIZE = 2048
LR = 3e-3
WEIGHT_DECAY = 1e-4
GRID_N = 31  # 31^3 = 29,791 3D force grid points
CHUNK_SIZE = 64
EPS_NORM = 1e-6

# Physical array geometry (mm, V, N)
Z0_MM = 3.0
GAIN_G = 80.0
SAT_V = 10.0
NOISE_STD = 0.05
TAXEL_COORDS = np.array(
    [(x, y) for x in (-6.0, -2.0, 2.0, 6.0) for y in (-6.0, -2.0, 2.0, 6.0)],
    dtype=np.float64,
)  # shape (16, 2)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage3b_study")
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


def boussinesq_cerruti_forward(
    F: np.ndarray,
    uv: np.ndarray,
    group_gain: np.ndarray,
    rng: np.random.Generator,
    fault_mode: str = "none",
) -> np.ndarray:
    """
    Exact 3D half-space Boussinesq-Cerruti 16-channel tactile array response.
    F: (N, 3) [Fx, Fy, Fz], uv: (N, 2) [u, v] in mm, group_gain: (N,) indenter stiffness tolerance.
    """
    dx = TAXEL_COORDS[None, :, 0] - uv[:, 0:1]  # (N, 16)
    dy = TAXEL_COORDS[None, :, 1] - uv[:, 1:2]  # (N, 16)
    R2 = dx ** 2 + dy ** 2 + Z0_MM ** 2
    R5 = R2 ** 2.5
    kernel = (3.0 * (Z0_MM ** 2)) / (2.0 * np.pi * R5)

    fx = F[:, 0:1]
    fy = F[:, 1:2]
    fz = F[:, 2:3]
    sigma_zz = kernel * (Z0_MM * fz + dx * fx + dy * fy)  # (N, 16)

    K_taxel = np.ones((1, 16), dtype=np.float64)
    if fault_mode == "Fault_Delam30":
        # 30% local interfacial delamination on right half of the 4x4 array (x_i > 0 -> 8 taxels)
        delam_mask = TAXEL_COORDS[:, 0] > 0.0
        K_taxel[0, delam_mask] = 0.70

    raw_v = GAIN_G * group_gain[:, None] * K_taxel * sigma_zz

    if fault_mode == "Fault_HighShear":
        # Nonlinear elastomeric shear-to-normal crosstalk on inner 4 taxels
        inner_mask = (np.abs(TAXEL_COORDS[:, 0]) <= 2.5) & (np.abs(TAXEL_COORDS[:, 1]) <= 2.5)
        ft_sq = F[:, 0] ** 2 + F[:, 1] ** 2  # (N,)
        raw_v[:, inner_mask] += 0.25 * ft_sq[:, None]

    sat_limit = np.full_like(raw_v, SAT_V)
    if fault_mode == "Fault_Sat1Ch":
        # Single-channel early hardware saturation rail (2.5 V) on the peak-response taxel nearest (u, v)
        nearest_idx = np.argmin(dx ** 2 + dy ** 2, axis=1)
        sat_limit[np.arange(len(F)), nearest_idx] = 2.5

    y_clean = np.clip(raw_v, -sat_limit, sat_limit)
    y_noisy = y_clean + rng.normal(0.0, NOISE_STD, size=y_clean.shape)
    return y_noisy.astype(np.float32)


def generate_group_samples(
    group_ids_list: list,
    group_centers: dict,
    group_gains: dict,
    n_per_group: int,
    rng: np.random.Generator,
    fault_mode: str = "none",
) -> dict:
    ys, uvs, fs, gids = [], [], [], []
    for gid in group_ids_list:
        gg = np.full(n_per_group, group_gains[gid], dtype=np.float64)
        # Each independent indenter/contact group spans the active sensing region [-4.0, 4.0]^2 mm
        u = rng.uniform(-4.0, 4.0, size=n_per_group)
        v = rng.uniform(-4.0, 4.0, size=n_per_group)
        uv = np.stack([u, v], axis=1)

        if fault_mode == "Fault_HighShear":
            fz = rng.uniform(1.5, 4.5, size=n_per_group)
            mu_sample = rng.uniform(0.55, 0.85, size=n_per_group)
            r = mu_sample * fz
        else:
            fz = rng.uniform(1.0, 4.0, size=n_per_group)
            r = 0.50 * fz * np.sqrt(rng.uniform(0.0, 1.0, size=n_per_group))
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n_per_group)
        F = np.stack([r * np.cos(theta), r * np.sin(theta), fz], axis=1)

        y = boussinesq_cerruti_forward(F, uv, gg, rng, fault_mode=fault_mode)
        ys.append(y)
        uvs.append(uv.astype(np.float32))
        fs.append(F.astype(np.float32))
        gids.append(np.full(n_per_group, gid, dtype="U12"))

    return {
        "Y_sensor": np.vstack(ys),
        "UV": np.vstack(uvs),
        "F_true": np.vstack(fs),
        "group_id": np.concatenate(gids),
    }


class InverseMLP18(nn.Module):
    """Inverse estimator: [16 taxels, u, v] -> (Fx, Fy, Fz)."""

    def __init__(self, in_dim: int = 18, hidden=(256, 256, 128)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.LayerNorm(hidden[0]),
            nn.GELU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.LayerNorm(hidden[1]),
            nn.GELU(),
            nn.Linear(hidden[1], hidden[2]),
            nn.LayerNorm(hidden[2]),
            nn.GELU(),
            nn.Linear(hidden[2], 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LearnedBilinearForward16(nn.Module):
    """
    Non-oracle learned forward physical surrogate trained strictly on ID_Train:
        y_hat(F, u, v) = clip_{[-S_obs, S_obs]}(A_theta(u, v) @ F + b_theta(u, v))
    Factorized in F so 3D force grid retrieval over 29,791 candidates runs in <1s on GPU!
    """

    def __init__(self, uv_mean: torch.Tensor, uv_std: torch.Tensor, sat_bound: float):
        super().__init__()
        self.register_buffer("uv_mean", uv_mean.clone())
        self.register_buffer("uv_std", uv_std.clone())
        self.sat_bound = float(sat_bound)
        self.net = nn.Sequential(
            nn.Linear(2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 16 * 4),  # 16x3 matrix A + 16 bias b
        )

    def get_ab(self, uv: torch.Tensor) -> tuple:
        z = (uv - self.uv_mean) / self.uv_std
        out = self.net(z)
        A = out[:, :48].view(-1, 16, 3)
        b = out[:, 48:]
        return A, b

    def forward(self, F: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        A, b = self.get_ab(uv)
        raw = torch.bmm(A, F.unsqueeze(-1)).squeeze(-1) + b
        return torch.clamp(raw, -self.sat_bound, self.sat_bound)


def train_inv_gpu(
    model: nn.Module,
    X_gpu: torch.Tensor,
    F_gpu: torch.Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple:
    set_deterministic(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()
    n = len(X_gpu)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    final_loss = torch.zeros((), device=device)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        Xs, Fs = X_gpu[perm], F_gpu[perm]
        run = torch.zeros((), device=device)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            opt.zero_grad(set_to_none=True)
            l = loss_fn(model(Xs[s:e]), Fs[s:e])
            l.backward()
            opt.step()
            run += l.detach() * (e - s)
        sched.step()
        final_loss = run / n
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0, float(final_loss.item())


def train_fwd_gpu(
    model: LearnedBilinearForward16,
    F_gpu: torch.Tensor,
    UV_gpu: torch.Tensor,
    Y_gpu: torch.Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple:
    set_deterministic(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()
    n = len(F_gpu)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    final_loss = torch.zeros((), device=device)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        Fs, UVs, Ys = F_gpu[perm], UV_gpu[perm], Y_gpu[perm]
        run = torch.zeros((), device=device)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            opt.zero_grad(set_to_none=True)
            l = loss_fn(model(Fs[s:e], UVs[s:e]), Ys[s:e])
            l.backward()
            opt.step()
            run += l.detach() * (e - s)
        sched.step()
        final_loss = run / n
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0, float(final_loss.item())


def compute_split_cp_qhat(f_true: np.ndarray, f_pred: np.ndarray, alpha: float) -> float:
    sc = np.sort(np.linalg.norm(f_pred.astype(np.float64) - f_true.astype(np.float64), axis=1))
    k = int(np.ceil((len(sc) + 1) * (1.0 - alpha)))
    return float(sc[k - 1]) if k <= len(sc) else float("inf")


@torch.no_grad()
def retrieve_preimage_3b(
    g_fwd: LearnedBilinearForward16,
    Y_gpu: torch.Tensor,
    UV_gpu: torch.Tensor,
    f_hat_gpu: torch.Tensor,
    C_gpu: torch.Tensor,
    delta_joint_gpu: torch.Tensor,
    chunk_size: int = CHUNK_SIZE,
) -> dict:
    """
    GPU-vectorized 3D force preimage retrieval for the 16-channel elastic array.
    For each chunk (B=64), computes H_C = clip(A(u,v) @ C^T + b(u,v)) in (B, 16, M),
    normalized L_inf residual d(y, m), empty flag, and exact R_cert.
    """
    g_fwd.eval()
    n = len(Y_gpu)
    CT = C_gpu.T.contiguous()  # (3, M)
    c0, c1, c2 = C_gpu[:, 0], C_gpu[:, 1], C_gpu[:, 2]
    inv_d = 1.0 / (delta_joint_gpu + EPS_NORM)  # (16,)
    big_pos = torch.tensor(1e9, dtype=torch.float32, device=Y_gpu.device)
    big_neg = torch.tensor(-1e9, dtype=torch.float32, device=Y_gpu.device)

    d_min = np.empty(n, dtype=np.float32)
    empty_flag = np.empty(n, dtype=bool)
    r_cert = np.empty(n, dtype=np.float32)
    x_min_all = np.empty((n, 3), dtype=np.float32)
    x_max_all = np.empty((n, 3), dtype=np.float32)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        A_b, b_b = g_fwd.get_ab(UV_gpu[s:e])  # (B, 16, 3), (B, 16)
        # (B, 16, 3) @ (3, M) -> (B, 16, M)
        H_b = torch.clamp(torch.matmul(A_b, CT) + b_b.unsqueeze(-1), -g_fwd.sat_bound, g_fwd.sat_bound)
        # Normalized L_inf distance over 16 channels -> (B, M)
        D_b = (torch.abs(Y_gpu[s:e].unsqueeze(-1) - H_b) * inv_d[None, :, None]).max(dim=1).values
        dm_b = D_b.min(dim=1).values
        feas = D_b <= 1.0
        cnt = feas.sum(dim=1)
        emp = cnt == 0

        xmin0 = torch.where(feas, c0[None, :], big_pos).min(dim=1).values
        xmax0 = torch.where(feas, c0[None, :], big_neg).max(dim=1).values
        xmin1 = torch.where(feas, c1[None, :], big_pos).min(dim=1).values
        xmax1 = torch.where(feas, c1[None, :], big_neg).max(dim=1).values
        xmin2 = torch.where(feas, c2[None, :], big_pos).min(dim=1).values
        xmax2 = torch.where(feas, c2[None, :], big_neg).max(dim=1).values

        xmin = torch.stack([xmin0, xmin1, xmin2], dim=1)
        xmax = torch.stack([xmax0, xmax1, xmax2], dim=1)
        fh = f_hat_gpu[s:e]
        rc = torch.maximum(torch.abs(fh - xmin), torch.abs(xmax - fh)).max(dim=1).values
        rc = torch.where(emp, torch.tensor(float("inf"), device=Y_gpu.device), rc)

        d_min[s:e] = dm_b.cpu().numpy()
        empty_flag[s:e] = emp.cpu().numpy()
        r_cert[s:e] = rc.cpu().numpy()
        x_min_all[s:e] = xmin.cpu().numpy()
        x_max_all[s:e] = xmax.cpu().numpy()

    score = np.where(empty_flag, 1000.0 + d_min, r_cert).astype(np.float32)
    return {
        "d_min": d_min,
        "empty": empty_flag,
        "r_cert": r_cert,
        "score": score,
        "x_min": x_min_all,
        "x_max": x_max_all,
    }


def main() -> None:
    t_total = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "stage3b_benchmark2"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(run_dir / "study_3b.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("=== P61 Track 3B (Plan A): 3D Boussinesq-Cerruti 16-ch Array Benchmark ===")
    logger.info(f"Device: {device} | Taxels: 4x4=16 (z0={Z0_MM}mm, S={SAT_V}V, noise={NOISE_STD}V)")

    rng = np.random.default_rng(SEED)

    # 25 independent indenter/contact-patch groups on a 5x5 spatial grid in [-4.0, 4.0]^2 mm
    grid_vals = np.linspace(-4.0, 4.0, 5)
    all_groups = []
    group_centers = {}
    group_gains = {}
    idx_g = 0
    for gx in grid_vals:
        for gy in grid_vals:
            gid = f"indenter_{idx_g:02d}"
            all_groups.append(gid)
            group_centers[gid] = (float(gx), float(gy))
            # Realistic +/-1.5% per-indenter contact compliance variation
            group_gains[gid] = float(rng.uniform(0.985, 1.015))
            idx_g += 1

    perm_g = rng.permutation(all_groups).tolist()
    train_groups = perm_g[:15]
    calib_groups = perm_g[15:20]
    test_groups = perm_g[20:25]
    assert set(train_groups).isdisjoint(calib_groups)
    assert set(train_groups).isdisjoint(test_groups)
    assert set(calib_groups).isdisjoint(test_groups)

    logger.info(f"Group split (25 indenters): Train={len(train_groups)}, Calib={len(calib_groups)}, Test={len(test_groups)}")

    ds_train = generate_group_samples(train_groups, group_centers, group_gains, 2000, rng, "none")
    ds_calib = generate_group_samples(calib_groups, group_centers, group_gains, 2000, rng, "none")
    ds_test = generate_group_samples(test_groups, group_centers, group_gains, 2000, rng, "none")
    ds_f_delam = generate_group_samples(test_groups, group_centers, group_gains, 2000, rng, "Fault_Delam30")
    ds_f_shear = generate_group_samples(test_groups, group_centers, group_gains, 2000, rng, "Fault_HighShear")
    ds_f_sat1 = generate_group_samples(test_groups, group_centers, group_gains, 2000, rng, "Fault_Sat1Ch")

    # Assemble inverse inputs [Y_sensor (16), UV (2)] and fit scaler STRICTLY on ID_Train
    def make_in(ds):
        return np.hstack([ds["Y_sensor"], ds["UV"]]).astype(np.float32)

    X_tr_raw = make_in(ds_train)
    X_mean = X_tr_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    X_std = np.where(X_tr_raw.std(axis=0, dtype=np.float64) < 1e-6, 1.0, X_tr_raw.std(axis=0, dtype=np.float64)).astype(np.float32)

    def norm_in(ds):
        return ((make_in(ds) - X_mean) / X_std).astype(np.float32)

    X_tr_gpu = torch.from_numpy(norm_in(ds_train)).to(device)
    F_tr_gpu = torch.from_numpy(ds_train["F_true"]).to(device)
    Y_tr_gpu = torch.from_numpy(ds_train["Y_sensor"]).to(device)
    UV_tr_gpu = torch.from_numpy(ds_train["UV"]).to(device)

    # Train Base Inverse MLP (Standard_SCP)
    base_mlp = InverseMLP18().to(device)
    t_b, mse_b = train_inv_gpu(base_mlp, X_tr_gpu, F_tr_gpu, EPOCHS, BATCH_SIZE, SEED, device)
    logger.info(f"[Base InverseMLP18 / Standard_SCP] 60 epochs in {t_b:.2f}s | Train RMSE={np.sqrt(mse_b):.4f} N")

    # Train Deep Ensembles (5x)
    ens_models = []
    ens_times = []
    for i, sd in enumerate(ENSEMBLE_SEEDS):
        m = InverseMLP18().to(device)
        tm, mmse = train_inv_gpu(m, X_tr_gpu, F_tr_gpu, EPOCHS, BATCH_SIZE, sd, device)
        ens_models.append(m)
        ens_times.append(tm)
        logger.info(f"  [Deep Ensemble {i+1}/5, seed={sd}] 60 epochs in {tm:.2f}s | Train RMSE={np.sqrt(mmse):.4f} N")

    # Train Non-Oracle Forward Physical Surrogate g_fwd strictly on ID_Train
    uv_mean = torch.from_numpy(ds_train["UV"].mean(axis=0)).to(device)
    uv_std = torch.from_numpy(np.maximum(ds_train["UV"].std(axis=0), 1e-6)).to(device)
    sat_obs_train = float(np.max(np.abs(ds_train["Y_sensor"])))
    g_fwd = LearnedBilinearForward16(uv_mean, uv_std, sat_bound=sat_obs_train).to(device)
    t_f, mse_f = train_fwd_gpu(g_fwd, F_tr_gpu, UV_tr_gpu, Y_tr_gpu, EPOCHS, BATCH_SIZE, SEED_FWD, device)
    logger.info(
        f"[Non-Oracle g_fwd (16ch)] 60 epochs in {t_f:.2f}s | "
        f"Train Sensor RMSE={np.sqrt(mse_f):.4f} V (true noise={NOISE_STD:.4f} V)"
    )

    # Calibrate Split CP quantiles & CPW joint channel envelope STRICTLY on ID_Calib
    @torch.no_grad()
    def infer_all_models(ds):
        x_g = torch.from_numpy(norm_in(ds)).to(device)
        base_mlp.eval()
        p_base = base_mlp(x_g).cpu().numpy().astype(np.float32)
        ep = []
        for m in ens_models:
            m.eval()
            ep.append(m(x_g).cpu().numpy())
        ep = np.stack(ep, axis=0)
        p_ens = ep.mean(axis=0).astype(np.float32)
        s_ens = np.sqrt(np.sum(np.var(ep, axis=0, ddof=1), axis=1)).astype(np.float32)
        return p_base, p_ens, s_ens

    pb_cal, pe_cal, se_cal = infer_all_models(ds_calib)
    q_scp = compute_split_cp_qhat(ds_calib["F_true"], pb_cal, ALPHA_CP)
    q_ens = compute_split_cp_qhat(ds_calib["F_true"], pe_cal, ALPHA_CP)
    logger.info(f"[ID_Calib Split CP] q_hat_scp={q_scp:.4f} N (w={2*q_scp:.4f}) | q_hat_ens={q_ens:.4f} N (w={2*q_ens:.4f})")

    # Calibrate per-channel delta_95 + joint multiplier gamma_95 strictly on ID_Calib (guarantees ~95% ID feasibility)
    g_fwd.eval()
    with torch.no_grad():
        y_cal_hat = g_fwd(
            torch.from_numpy(ds_calib["F_true"]).to(device),
            torch.from_numpy(ds_calib["UV"]).to(device),
        ).cpu().numpy()
    cal_abs = np.abs(ds_calib["Y_sensor"] - y_cal_hat)
    delta_c95 = np.percentile(cal_abs, 95.0, axis=0).astype(np.float32)
    joint_norm_cal = np.max(cal_abs / (delta_c95[None, :] + EPS_NORM), axis=1)
    # Exact finite-sample 95% joint calibration factor
    k_j = int(np.ceil((len(joint_norm_cal) + 1) * (1.0 - ALPHA_CP)))
    gamma_joint95 = float(np.sort(joint_norm_cal)[k_j - 1])
    delta_joint = (gamma_joint95 * delta_c95).astype(np.float32)
    logger.info(
        f"[ID_Calib CPW Envelope] delta_c95 med={np.median(delta_c95):.4f} V, "
        f"gamma_joint95={gamma_joint95:.4f} -> delta_joint med={np.median(delta_joint):.4f} V"
    )

    # Build 31^3 = 29,791 3D force grid covering ID_Train bounds +/-25%, Fz >= 0
    f_min = ds_train["F_true"].min(axis=0).astype(np.float64)
    f_max = ds_train["F_true"].max(axis=0).astype(np.float64)
    f_span = f_max - f_min
    g_lo = f_min - 0.25 * f_span
    g_hi = f_max + 0.25 * f_span
    g_lo[2] = max(0.0, g_lo[2])
    mesh = np.meshgrid(
        np.linspace(g_lo[0], g_hi[0], GRID_N, dtype=np.float32),
        np.linspace(g_lo[1], g_hi[1], GRID_N, dtype=np.float32),
        np.linspace(g_lo[2], g_hi[2], GRID_N, dtype=np.float32),
        indexing="ij",
    )
    C_np = np.stack([m.ravel() for m in mesh], axis=1).astype(np.float32)
    C_gpu = torch.from_numpy(C_np).to(device)
    delta_joint_gpu = torch.from_numpy(delta_joint).to(device)

    # Evaluate across ID_Calib, ID_Test, and 3 Hidden Fault Regimes
    eval_sets = {
        "ID_Calib": ds_calib,
        "ID_Test": ds_test,
        "Fault_Delam30": ds_f_delam,
        "Fault_HighShear": ds_f_shear,
        "Fault_Sat1Ch": ds_f_sat1,
    }
    npz_payload = {
        "train_group_ids": ds_train["group_id"],
        "calib_group_ids": ds_calib["group_id"],
        "test_group_ids": ds_test["group_id"],
        "delta_joint": delta_joint,
    }

    t_ret0 = time.perf_counter()
    for name, ds in eval_sets.items():
        pb, pe, se = infer_all_models(ds)
        cpw = retrieve_preimage_3b(
            g_fwd,
            torch.from_numpy(ds["Y_sensor"]).to(device),
            torch.from_numpy(ds["UV"]).to(device),
            torch.from_numpy(pb).to(device),
            C_gpu,
            delta_joint_gpu,
            chunk_size=CHUNK_SIZE,
        )
        # Also evaluate CPW_Preimage on Ensemble predictions (for clean hybrid comparison)
        cpw_ens = retrieve_preimage_3b(
            g_fwd,
            torch.from_numpy(ds["Y_sensor"]).to(device),
            torch.from_numpy(ds["UV"]).to(device),
            torch.from_numpy(pe).to(device),
            C_gpu,
            delta_joint_gpu,
            chunk_size=CHUNK_SIZE,
        )
        npz_payload[f"{name}_F_true"] = ds["F_true"]
        npz_payload[f"{name}_group_id"] = ds["group_id"]
        npz_payload[f"{name}_pred_base"] = pb
        npz_payload[f"{name}_pred_ens"] = pe
        npz_payload[f"{name}_score_ens"] = se
        npz_payload[f"{name}_cpw_dmin"] = cpw["d_min"]
        npz_payload[f"{name}_cpw_empty"] = cpw["empty"]
        npz_payload[f"{name}_cpw_rcert"] = cpw["r_cert"]
        npz_payload[f"{name}_cpw_score"] = cpw["score"]
        npz_payload[f"{name}_cpw_ens_score"] = cpw_ens["score"]
        logger.info(
            f"  [{name:15s}] empty_phys_rate={float(cpw['empty'].mean()):.4f}, "
            f"d_min_med={float(np.median(cpw['d_min'])):.3f}, "
            f"ens_std_med={float(np.median(se)):.4f}"
        )
    logger.info(f"[3D Preimage Retrieval] Completed all 50,000 samples in {time.perf_counter() - t_ret0:.2f}s")

    out_npz = run_dir / "outputs_3b.npz"
    np.savez_compressed(out_npz, **npz_payload)

    meta = {
        "stage": "stage3b_benchmark2",
        "benchmark": "3D Half-Space Boussinesq-Cerruti 4x4=16ch Elastic Tactile Array (Plan A)",
        "device": str(device),
        "n_groups": {"ID_Train": 15, "ID_Calib": 5, "ID_Test": 5},
        "train_groups": train_groups,
        "calib_groups": calib_groups,
        "test_groups": test_groups,
        "conformal": {
            "alpha": ALPHA_CP,
            "q_hat_scp": q_scp,
            "interval_width_scp": 2.0 * q_scp,
            "q_hat_ens": q_ens,
            "interval_width_ens": 2.0 * q_ens,
        },
        "cpw_calibration": {
            "grid_points": int(len(C_np)),
            "gamma_joint95": gamma_joint95,
            "delta_joint_median_V": float(np.median(delta_joint)),
        },
        "training_times_sec": {
            "base_mlp": float(t_b),
            "ensemble_mean": float(np.mean(ens_times)),
            "g_fwd": float(t_f),
            "total_script": float(time.perf_counter() - t_total),
        },
    }
    with open(run_dir / "meta_3b.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Saved Track 3B outputs to: {out_npz} (total {time.perf_counter() - t_total:.2f}s)")


if __name__ == "__main__":
    main()
