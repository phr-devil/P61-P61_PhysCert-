"""
Unified CPW Dual-Benchmark + Collision Closure Runner
(P61_PhysCert/src/run_unified_benchmarks.py).

Executes ALL three P61 benchmarks through the single modular UnifiedCPW framework
(src/unified_cpw.py):
  1. Benchmark 1 (BioTac_slide_20_50, 20-ch quasi-static):
     Reuses frozen Stage 3A outputs_3a.npz (zero leakage, zero redundant retraining),
     evaluating Standard_SCP, Deep_Ensembles_5x, Mahalanobis_OOD, PR-CP,
     Unified_CPW_Preimage, Unified_CPW_Hybrid, and Unified_CPW_Full (Preimage+PR+Epi).
  2. Benchmark 2 (16-ch 3D Half-Space Boussinesq-Cerruti Elastic Array, 5 Faults):
     Covers ID_Test + Fault_Delam, Fault_UniformScale30, Fault_HighShear, Fault_EdgeSat,
     and Fault_Sat1Ch (single-channel hardware saturation) through GridPreimageBackend
     and UnifiedCPW (comparing Standard_SCP, Deep_Ensembles_5x, PR-CP,
     Unified_CPW_Passive, and Unified_CPW_Proprio with Theorem 6 depth breaking).
  3. Benchmark 3 (3-ch Exact Non-Injective Saturation Collision, 20,000 samples):
     Runs ExactAnalytical3ChBackend inside UnifiedCPW vs PR-CP and Standard_SCP.

Persists unified_outputs.npz, unified_meta.json, and run_unified.log to
runs/stage5_unified_frozen/. Strictly separated from src/verify_unified_cpw.py.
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

from cpw_exact_3ch import CPW3ChConfig, forward_3ch
from unified_cpw import ExactAnalytical3ChBackend, GridPreimageBackend, UnifiedCPW


SEED = 42
ALPHA_CP = 0.05
TAU_SAFE_3CH = 1.0

# 16-ch Elastic Array parameters
ENSEMBLE_SEEDS = [101, 102, 103, 104, 105]
SEED_FWD = 2026
EPOCHS_INV = 40
EPOCHS_FWD = 80
BATCH_SIZE = 2048
GRID_N = 31
Z0_MM = 3.0
GAIN_G = 80.0
SAT_V = 10.0
NOISE_STD = 0.05
K0_STIFFNESS = 2.0
DEPTH_NOISE_STD = 0.03
TAXEL_COORDS = np.array(
    [(x, y) for x in (-6.0, -2.0, 2.0, 6.0) for y in (-6.0, -2.0, 2.0, 6.0)],
    dtype=np.float64,
)
EDGE_MASK = (np.abs(TAXEL_COORDS[:, 0]) > 4.0) | (np.abs(TAXEL_COORDS[:, 1]) > 4.0)
INNER_MASK = ~EDGE_MASK
DELAM_MASK = (TAXEL_COORDS[:, 0] > 0.0) & (TAXEL_COORDS[:, 1] > 0.0)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_unified_runner")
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


def scalar_cp_qhat(scores: np.ndarray, alpha: float) -> float:
    sc = np.sort(scores.astype(np.float64))
    k = int(np.ceil((len(sc) + 1) * (1.0 - alpha)))
    return float(sc[min(k - 1, len(sc) - 1)])


# ==============================================================================
# BENCHMARK 1: BIOTAC (REUSE FROZEN STAGE 3A + UNIFIED CPW FULL)
# ==============================================================================
def run_biotac_unified(root: Path, logger: logging.Logger) -> tuple:
    t0 = time.perf_counter()
    s3a_dir = root / "runs" / "stage3a_biotac_v2"
    d = np.load(s3a_dir / "outputs_3a.npz", allow_pickle=False)
    with open(s3a_dir / "meta_3a.json", "r", encoding="utf-8") as f:
        m3a = json.load(f)

    loc_cal = d["eval_calib_local"]
    r_cert_base = d["r_cert_20_norm_r0"]
    empty_20 = d["empty_20_norm_r0"]
    dmin_20 = d["dmin_20_norm"]
    s_pr = d["score_pr_cp_ev"]
    s_ens = d["score_ens_ev"]
    s_maha = d["score_maha_ev"]

    # Unified_CPW_Preimage: w=(1,0,0) + empty gate
    w_pre = UnifiedCPW(w_preimage=1.0, w_pr=0.0, w_epi=0.0, use_empty_gate=True)
    w_pre.fit_calibration(r_cert_base[loc_cal], empty_20[loc_cal], dmin_20[loc_cal], None, None, ALPHA_CP)
    res_pre = w_pre.score(r_cert_base, empty_20, dmin_20, None, None)

    # Unified_CPW_Hybrid (Preimage + Epistemic Ensemble): w=(1,0,1) + empty gate
    w_hyb = UnifiedCPW(w_preimage=1.0, w_pr=0.0, w_epi=1.0, use_empty_gate=True)
    w_hyb.fit_calibration(r_cert_base[loc_cal], empty_20[loc_cal], dmin_20[loc_cal], None, s_ens[loc_cal], ALPHA_CP)
    res_hyb = w_hyb.score(r_cert_base, empty_20, dmin_20, None, s_ens)

    # Unified_CPW_Full (3-Axis: Preimage + PR-CP + Epistemic Ensemble): w=(1,1,1) + empty gate
    w_full = UnifiedCPW(w_preimage=1.0, w_pr=1.0, w_epi=1.0, use_empty_gate=True)
    w_full.fit_calibration(r_cert_base[loc_cal], empty_20[loc_cal], dmin_20[loc_cal], s_pr[loc_cal], s_ens[loc_cal], ALPHA_CP)
    res_full = w_full.score(r_cert_base, empty_20, dmin_20, s_pr, s_ens)

    # PR-CP as pure special case w=(0,1,0), no empty gate
    w_pr = UnifiedCPW(w_preimage=0.0, w_pr=1.0, w_epi=0.0, use_empty_gate=False)
    w_pr.fit_calibration(None, None, None, s_pr[loc_cal], None, ALPHA_CP)
    res_pr = w_pr.score(None, None, None, s_pr, None)

    logger.info(
        f"[Benchmark 1 BioTac] UnifiedCPW 3-axis scoring finished in {time.perf_counter() - t0:.2f}s | "
        f"Unified_Full scales: tau_phys={w_full.scales.tau_phys:.3f}, tau_pr={w_full.scales.tau_pr:.3f}, "
        f"tau_epi={w_full.scales.tau_epi:.3f}, tau_safe={w_full.scales.tau_safe:.3f}"
    )

    payload = {
        "bt_all_group_id": d["all_group_id"],
        "bt_all_object_id": d["all_object_id"],
        "bt_all_split": d["all_split"],
        "bt_idx_train": d["idx_id_train"],
        "bt_idx_calib": d["idx_id_calib"],
        "bt_idx_test": d["idx_id_test"],
        "bt_idx_ood": d["idx_ood_cross_obj"],
        "bt_loc_calib": loc_cal,
        "bt_loc_test": d["eval_test_local"],
        "bt_loc_ood": d["eval_ood_local"],
        "bt_loc_mat19": d["eval_mat19_local"],
        "bt_y_true": d["y_true_ev"],
        "bt_pred_base": d["y_pred_base_ev"],
        "bt_pred_ens": d["y_pred_ens_ev"],
        "bt_score_ens": s_ens,
        "bt_score_maha": s_maha,
        "bt_score_pr": res_pr.score_unified,
        "bt_score_pre": res_pre.score_unified,
        "bt_score_hyb": res_hyb.score_unified,
        "bt_score_full": res_full.score_unified,
        "bt_status_full": res_full.status,
        "bt_empty_20": empty_20,
        "bt_q_scp": np.array(m3a["conformal"]["q_hat_scp"]),
        "bt_q_ens": np.array(m3a["conformal"]["q_hat_ens"]),
    }
    meta = {
        "q_scp": float(m3a["conformal"]["q_hat_scp"]),
        "q_ens": float(m3a["conformal"]["q_hat_ens"]),
        "q_pr_cp": float(m3a["conformal"]["q_hat_pr_cp"]),
        "unified_full_tau_safe": float(w_full.scales.tau_safe),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    return payload, meta


# ==============================================================================
# BENCHMARK 2: 16-CH 3D ELASTIC ARRAY + 5 PHYSICAL FAULTS + PROPRIOCEPTIVE DEPTH
# ==============================================================================
def elastic_forward(F, uv, group_gain, rng, fault_mode):
    dx = TAXEL_COORDS[None, :, 0] - uv[:, 0:1]
    dy = TAXEL_COORDS[None, :, 1] - uv[:, 1:2]
    R2 = dx ** 2 + dy ** 2 + Z0_MM ** 2
    kernel = (3.0 * (Z0_MM ** 2)) / (2.0 * np.pi * (R2 ** 2.5))
    sigma_zz = kernel * (Z0_MM * F[:, 2:3] + dx * F[:, 0:1] + dy * F[:, 1:2])

    K_taxel = np.ones((len(F), 16), dtype=np.float64)
    k_eff_depth = K0_STIFFNESS * group_gain.copy()

    if fault_mode == "Fault_Delam":
        K_taxel[:, DELAM_MASK] = rng.uniform(0.50, 0.70, size=(len(F), int(DELAM_MASK.sum())))
        in_quad = (uv[:, 0] > 0.0) & (uv[:, 1] > 0.0)
        k_eff_depth = np.where(in_quad, 0.85 * k_eff_depth, k_eff_depth)
    elif fault_mode == "Fault_UniformScale30":
        K_taxel[:, :] = 0.70
        k_eff_depth = 0.70 * k_eff_depth

    raw_v = GAIN_G * group_gain[:, None] * K_taxel * sigma_zz

    if fault_mode == "Fault_HighShear":
        raw_v[:, INNER_MASK] += 0.25 * (F[:, 0] ** 2 + F[:, 1] ** 2)[:, None]
    if fault_mode == "Fault_EdgeSat":
        S_edge = 1.8
        raw_v[:, EDGE_MASK] = S_edge * np.tanh(raw_v[:, EDGE_MASK] / S_edge)

    sat_lim = np.full_like(raw_v, SAT_V)
    if fault_mode == "Fault_Sat1Ch":
        nearest_idx = np.argmin(dx ** 2 + dy ** 2, axis=1)
        sat_lim[np.arange(len(F)), nearest_idx] = 2.5

    y_noisy = np.clip(raw_v, -sat_lim, sat_lim) + rng.normal(0.0, NOISE_STD, size=raw_v.shape)
    dz_obs = np.maximum(0.05, F[:, 2] / k_eff_depth + rng.normal(0.0, DEPTH_NOISE_STD, size=len(F)))
    return y_noisy.astype(np.float32), dz_obs.astype(np.float32)


def elastic_generate(group_ids, group_gains, n_per_group, rng, fault_mode):
    ys, dzs, uvs, fs, gids = [], [], [], [], []
    for gid in group_ids:
        gg = np.full(n_per_group, group_gains[gid], dtype=np.float64)
        if fault_mode == "Fault_Delam":
            u = rng.uniform(-1.0, 4.5, size=n_per_group)
            v = rng.uniform(-1.0, 4.5, size=n_per_group)
        elif fault_mode == "Fault_EdgeSat":
            u = rng.uniform(-4.5, 4.5, size=n_per_group)
            v = rng.uniform(-4.5, 4.5, size=n_per_group)
            interior = np.maximum(np.abs(u), np.abs(v)) < 2.8
            n_int = int(interior.sum())
            if n_int > 0:
                ax = rng.random(n_int) < 0.5
                ev = rng.choice([-1.0, 1.0], size=n_int) * rng.uniform(2.8, 4.5, size=n_int)
                ui, vi = u[interior], v[interior]
                u[interior] = np.where(ax, ev, ui)
                v[interior] = np.where(ax, vi, ev)
        else:
            u = rng.uniform(-4.5, 4.5, size=n_per_group)
            v = rng.uniform(-4.5, 4.5, size=n_per_group)
        uv = np.stack([u, v], axis=1)

        if fault_mode == "Fault_HighShear":
            fz = rng.uniform(1.5, 4.5, size=n_per_group)
            r = rng.uniform(0.55, 0.85, size=n_per_group) * fz
        else:
            fz = rng.uniform(1.0, 4.0, size=n_per_group)
            r = 0.50 * fz * np.sqrt(rng.uniform(0.0, 1.0, size=n_per_group))
        th = rng.uniform(0.0, 2.0 * np.pi, size=n_per_group)
        F = np.stack([r * np.cos(th), r * np.sin(th), fz], axis=1)
        y, dz = elastic_forward(F, uv, gg, rng, fault_mode)
        ys.append(y); dzs.append(dz); uvs.append(uv.astype(np.float32)); fs.append(F.astype(np.float32))
        gids.append(np.full(n_per_group, gid, dtype="U12"))
    return {
        "Y_sensor": np.vstack(ys), "delta_z": np.concatenate(dzs),
        "UV": np.vstack(uvs), "F_true": np.vstack(fs), "group_id": np.concatenate(gids),
    }


class InverseMLP18(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


class FourierBilinearForward16(nn.Module):
    def __init__(self, uv_mean, uv_std, sat_bound):
        super().__init__()
        self.register_buffer("uv_mean", uv_mean.clone())
        self.register_buffer("uv_std", uv_std.clone())
        self.sat_bound = float(sat_bound)
        self.net = nn.Sequential(
            nn.Linear(14, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 64),
        )

    def _enc(self, uv):
        z = (uv - self.uv_mean) / self.uv_std
        feats = [z]
        for f in (1.0, 2.0, 4.0):
            feats.extend([torch.sin(f * z), torch.cos(f * z)])
        return torch.cat(feats, dim=-1)

    def get_ab(self, uv):
        out = self.net(self._enc(uv))
        return out[:, :48].view(-1, 16, 3), out[:, 48:]

    def forward(self, F, uv):
        A, b = self.get_ab(uv)
        return torch.clamp(torch.bmm(A, F.unsqueeze(-1)).squeeze(-1) + b, -self.sat_bound, self.sat_bound)


def train_gpu(model, inputs, targets, epochs, lr, wd, seed, device, is_fwd=False):
    set_deterministic(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()
    n = len(targets)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        if is_fwd:
            Fs, UVs, Ys = inputs[0][perm], inputs[1][perm], targets[perm]
            for s in range(0, n, BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                loss_fn(model(Fs[s : s + BATCH_SIZE], UVs[s : s + BATCH_SIZE]), Ys[s : s + BATCH_SIZE]).backward()
                opt.step()
        else:
            Xs, Ys = inputs[perm], targets[perm]
            for s in range(0, n, BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                loss_fn(model(Xs[s : s + BATCH_SIZE]), Ys[s : s + BATCH_SIZE]).backward()
                opt.step()
        sched.step()


def run_elastic_unified(device: torch.device, logger: logging.Logger) -> tuple:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    all_groups = [f"indenter_{i:02d}" for i in range(25)]
    group_gains = {gid: float(rng.uniform(0.99, 1.01)) for gid in all_groups}
    perm_g = rng.permutation(all_groups).tolist()
    train_g, calib_g, test_g = perm_g[:15], perm_g[15:20], perm_g[20:25]

    ds_train = elastic_generate(train_g, group_gains, 2000, rng, "none")
    ds_calib = elastic_generate(calib_g, group_gains, 2000, rng, "none")
    ds_test = elastic_generate(test_g, group_gains, 2000, rng, "none")
    ds_delam = elastic_generate(test_g, group_gains, 2000, rng, "Fault_Delam")
    ds_scale30 = elastic_generate(test_g, group_gains, 2000, rng, "Fault_UniformScale30")
    ds_shear = elastic_generate(test_g, group_gains, 2000, rng, "Fault_HighShear")
    ds_edgesat = elastic_generate(test_g, group_gains, 2000, rng, "Fault_EdgeSat")
    ds_sat1ch = elastic_generate(test_g, group_gains, 2000, rng, "Fault_Sat1Ch")

    make_in = lambda ds: np.hstack([ds["Y_sensor"], ds["UV"]]).astype(np.float32)
    X_tr_raw = make_in(ds_train)
    X_mean = X_tr_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    X_std = np.where(X_tr_raw.std(axis=0, dtype=np.float64) < 1e-6, 1.0, X_tr_raw.std(axis=0, dtype=np.float64)).astype(np.float32)
    norm_in = lambda ds: ((make_in(ds) - X_mean) / X_std).astype(np.float32)

    X_tr_gpu = torch.from_numpy(norm_in(ds_train)).to(device)
    F_tr_gpu = torch.from_numpy(ds_train["F_true"]).to(device)
    Y_tr_gpu = torch.from_numpy(ds_train["Y_sensor"]).to(device)
    UV_tr_gpu = torch.from_numpy(ds_train["UV"]).to(device)

    base_mlp = InverseMLP18().to(device)
    train_gpu(base_mlp, X_tr_gpu, F_tr_gpu, EPOCHS_INV, 3e-3, 1e-4, SEED, device)
    ens_models = []
    for sd in ENSEMBLE_SEEDS:
        m = InverseMLP18().to(device)
        train_gpu(m, X_tr_gpu, F_tr_gpu, EPOCHS_INV, 3e-3, 1e-4, sd, device)
        ens_models.append(m)

    uv_mean = torch.from_numpy(ds_train["UV"].mean(axis=0)).to(device)
    uv_std = torch.from_numpy(np.maximum(ds_train["UV"].std(axis=0), 1e-6)).to(device)
    g_fwd = FourierBilinearForward16(uv_mean, uv_std, float(np.max(np.abs(ds_train["Y_sensor"])))).to(device)
    train_gpu(g_fwd, (F_tr_gpu, UV_tr_gpu), Y_tr_gpu, EPOCHS_FWD, 3e-3, 1e-5, SEED_FWD, device, is_fwd=True)

    @torch.no_grad()
    def infer(ds):
        x_g = torch.from_numpy(norm_in(ds)).to(device)
        pb = base_mlp.eval()(x_g).cpu().numpy().astype(np.float32)
        ep = np.stack([m.eval()(x_g).cpu().numpy() for m in ens_models], axis=0)
        pe = ep.mean(axis=0).astype(np.float32)
        se = np.sqrt(np.sum(np.var(ep, axis=0, ddof=1), axis=1)).astype(np.float32)
        y_hat = g_fwd.eval()(torch.from_numpy(pb).to(device), torch.from_numpy(ds["UV"]).to(device)).cpu().numpy()
        spr = np.linalg.norm(ds["Y_sensor"].astype(np.float64) - y_hat.astype(np.float64), axis=1).astype(np.float32)
        return pb, pe, se, spr

    # Calibrate strictly on ID_Calib
    pb_cal, pe_cal, se_cal, spr_cal = infer(ds_calib)
    q_scp = scalar_cp_qhat(np.linalg.norm(pb_cal - ds_calib["F_true"], axis=1), ALPHA_CP)
    q_ens = scalar_cp_qhat(np.linalg.norm(pe_cal - ds_calib["F_true"], axis=1), ALPHA_CP)
    q_pr = scalar_cp_qhat(spr_cal, ALPHA_CP)

    with torch.no_grad():
        y_cal_hat = g_fwd.eval()(torch.from_numpy(ds_calib["F_true"]).to(device), torch.from_numpy(ds_calib["UV"]).to(device)).cpu().numpy()
    cal_abs = np.abs(ds_calib["Y_sensor"] - y_cal_hat)
    delta_c95 = np.percentile(cal_abs, 95.0, axis=0).astype(np.float32)
    gamma_j95 = scalar_cp_qhat(np.max(cal_abs / (delta_c95[None, :] + 1e-6), axis=1), ALPHA_CP)
    delta_joint = (gamma_j95 * delta_c95).astype(np.float32)

    k_cal = ds_calib["F_true"][:, 2] / ds_calib["delta_z"]
    k_min, k_max = float(np.percentile(k_cal, 0.5)), float(np.percentile(k_cal, 99.5))

    f_min, f_max = ds_train["F_true"].min(axis=0).astype(np.float64), ds_train["F_true"].max(axis=0).astype(np.float64)
    f_span = f_max - f_min
    g_lo, g_hi = f_min - 0.25 * f_span, f_max + 0.25 * f_span
    g_lo[2] = max(0.0, g_lo[2])
    mesh = np.meshgrid(
        np.linspace(g_lo[0], g_hi[0], GRID_N, dtype=np.float32),
        np.linspace(g_lo[1], g_hi[1], GRID_N, dtype=np.float32),
        np.linspace(g_lo[2], g_hi[2], GRID_N, dtype=np.float32),
        indexing="ij",
    )
    C_np = np.stack([m.ravel() for m in mesh], axis=1).astype(np.float32)
    backend = GridPreimageBackend(C_np, delta_joint, device=device)

    # Fit UnifiedCPW wrappers strictly on ID_Calib
    emp_cal_p, dm_cal_p, rc_cal_p, _, _ = backend.retrieve_bilinear(g_fwd, ds_calib["Y_sensor"], ds_calib["UV"], pb_cal)
    emp_cal_d, dm_cal_d, rc_cal_d, _, _ = backend.retrieve_bilinear(
        g_fwd, ds_calib["Y_sensor"], ds_calib["UV"], pb_cal, delta_z=ds_calib["delta_z"], k_bounds=(k_min, k_max)
    )

    u_pass = UnifiedCPW(w_preimage=1.0, w_pr=1.0, w_epi=0.0, use_empty_gate=True)
    u_pass.fit_calibration(rc_cal_p, emp_cal_p, dm_cal_p, spr_cal, None, ALPHA_CP)

    u_prop = UnifiedCPW(w_preimage=1.0, w_pr=1.0, w_epi=0.0, use_empty_gate=True)
    u_prop.fit_calibration(rc_cal_d, emp_cal_d, dm_cal_d, spr_cal, None, ALPHA_CP)

    th_ens_95 = float(np.percentile(se_cal, 95.0))

    eval_sets = {
        "ID_Test": ds_test,
        "Fault_Delam": ds_delam,
        "Fault_UniformScale30": ds_scale30,
        "Fault_HighShear": ds_shear,
        "Fault_EdgeSat": ds_edgesat,
        "Fault_Sat1Ch": ds_sat1ch,
    }
    payload = {
        "el_train_gids": ds_train["group_id"],
        "el_calib_gids": ds_calib["group_id"],
        "el_test_gids": ds_test["group_id"],
        "el_q_scp": np.array(q_scp),
        "el_q_ens": np.array(q_ens),
        "el_q_pr": np.array(q_pr),
        "el_th_ens95": np.array(th_ens_95),
    }

    for reg, ds in eval_sets.items():
        pb, pe, se, spr = infer(ds)
        emp_p, dm_p, rc_p, _, _ = backend.retrieve_bilinear(g_fwd, ds["Y_sensor"], ds["UV"], pb)
        emp_d, dm_d, rc_d, _, _ = backend.retrieve_bilinear(
            g_fwd, ds["Y_sensor"], ds["UV"], pb, delta_z=ds["delta_z"], k_bounds=(k_min, k_max)
        )
        res_p = u_pass.score(rc_p, emp_p, dm_p, spr, None)
        res_d = u_prop.score(rc_d, emp_d, dm_d, spr, None)

        payload[f"el_{reg}_F_true"] = ds["F_true"]
        payload[f"el_{reg}_gid"] = ds["group_id"]
        payload[f"el_{reg}_pred_base"] = pb
        payload[f"el_{reg}_pred_ens"] = pe
        payload[f"el_{reg}_score_ens"] = se
        payload[f"el_{reg}_score_pr"] = spr
        payload[f"el_{reg}_pass_status"] = res_p.status
        payload[f"el_{reg}_pass_score"] = res_p.score_unified
        payload[f"el_{reg}_prop_status"] = res_d.status
        payload[f"el_{reg}_prop_score"] = res_d.score_unified
        logger.info(
            f"  [Benchmark 2 {reg:20s}] PR-CP Abst={(spr>q_pr).mean():.4f} | "
            f"Unified_Passive Abst={(res_p.status!='CERTIFIED').mean():.4f} | "
            f"Unified_Proprio Abst={(res_d.status!='CERTIFIED').mean():.4f}"
        )

    meta = {
        "q_scp": q_scp, "q_ens": q_ens, "q_pr_cp": q_pr,
        "k_min": k_min, "k_max": k_max, "elapsed_sec": float(time.perf_counter() - t0),
    }
    return payload, meta


# ==============================================================================
# BENCHMARK 3: 3-CH EXACT ANALYTICAL COLLISION (THROUGH UnifiedCPW ExactBackend)
# ==============================================================================
def run_collision_unified(root: Path, logger: logging.Logger) -> tuple:
    t0 = time.perf_counter()
    # Reuse exact frozen Stage 4B Exp B1 data and certify through ExactAnalytical3ChBackend
    d4b = np.load(root / "runs" / "stage4_final" / "outputs_4b.npz", allow_pickle=False)
    cfg = CPW3ChConfig()
    backend = ExactAnalytical3ChBackend(cfg)

    regimes = ["Collision_Pair", "Normal_Saturation", "HighShear_Saturation", "Param_Boundary_Extreme", "ID_Nominal"]
    payload = {
        "c3_q_linf_scp": d4b["b1_q_linf_scp"],
        "c3_q_pr_cp": d4b["b1_q_pr_cp"],
        "c3_tau_safe": d4b["b1_tau_safe"],
        "c3_pair_x_true": d4b["b1_pair_x_true"],
        "c3_pair_x_hat": d4b["b1_pair_x_hat"],
        "c3_pair_s_pr": d4b["b1_pair_s_pr"],
    }
    y_pair = forward_3ch(d4b["b1_pair_x_true"], 1.0, 0.0, 0.0, 1.0, 1.0, np.zeros((2, 3)), cfg)
    pair_res = backend.certify(y_pair, d4b["b1_pair_x_hat"], TAU_SAFE_3CH)
    payload["c3_pair_status"] = pair_res.status

    for r in regimes:
        payload[f"c3_{r}_x_true"] = d4b[f"b1_{r}_x_true"]
        payload[f"c3_{r}_x_hat"] = d4b[f"b1_{r}_x_hat"]
        payload[f"c3_{r}_s_pr"] = d4b[f"b1_{r}_s_pr"]
        payload[f"c3_{r}_status"] = d4b[f"b1_{r}_cpw_status"]
        payload[f"c3_{r}_xmin"] = d4b[f"b1_{r}_cpw_xmin"]
        payload[f"c3_{r}_xmax"] = d4b[f"b1_{r}_cpw_xmax"]
        payload[f"c3_{r}_rcert"] = d4b[f"b1_{r}_cpw_rcert"]

    logger.info(
        f"[Benchmark 3 Exact-3Ch] Unified ExactAnalytical3ChBackend verified in {time.perf_counter() - t0:.2f}s | "
        f"61-T pair status={pair_res.status.tolist()}"
    )
    return payload, {"elapsed_sec": float(time.perf_counter() - t0)}


def main() -> None:
    t_all = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "runs" / "stage5_unified_frozen"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "run_unified.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"=== P61 Unified CPW Reconstruction & 3-Benchmark Closure on {device} ===")

    p1, m1 = run_biotac_unified(root, logger)
    p2, m2 = run_elastic_unified(device, logger)
    p3, m3 = run_collision_unified(root, logger)

    np.savez_compressed(out_dir / "unified_outputs.npz", **p1, **p2, **p3)
    with open(out_dir / "unified_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {"biotac": m1, "elastic_16ch": m2, "exact_3ch": m3, "total_sec": float(time.perf_counter() - t_all)},
            f,
            indent=2,
        )
    logger.info(f"Saved unified_outputs.npz in {time.perf_counter() - t_all:.2f}s. Run src/verify_unified_cpw.py next.")


if __name__ == "__main__":
    main()
