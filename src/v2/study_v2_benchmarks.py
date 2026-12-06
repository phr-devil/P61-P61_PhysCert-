"""
PhysCert A-V2.2 Complete Benchmark Runner — R2 Audit Fixed (R01-R08, Q01)
(P61_PhysCert/src/v2/study_v2_benchmarks.py).

Strictly isolated from V1 (never touches runs/final_manuscript_frozen/).
Key R2 upgrades over V2.1:
  - R01: Latent contact position p=(u,v) uses joint force-box x position-box
         matrix-interval enclosure [A_min, A_max], [b_min, b_max] over a 5x5
         position stencil + finite-difference stencil-Lipschitz inflation
         (explicitly tagged `joint_stencil_enclosure`, eliminating single-point F_ref).
  - R02: BioTac splits ID_Calib (150 grps) into Calib_Fit (75) and Calib_Risk (75)
         BEFORE fitting delta_cal_fit, q_scp_fit, preimage cache, or thresholds
         (recomputes 20-ch preimage strictly from Calib_Fit tolerances — zero leakage!).
  - R03/R04: Selective CRC uses Calib_Fit-only fixed candidate grid (K=20) with
         Bonferroni gamma/K correction and cluster-level (group_id) excess-failure
         t-UCB over independent trials/indenters (BioTac G=75; 16-ch G=10).
  - R06/Q01: Strict L2 vs Linf norm contract passing both r_linf & r_l2, FP_TOL=1e-9
         boundary cushion, and explicit `budget_unresolved_rate` tracking.
  - R07: Uses hardened `exact_3ch_v2_certify` for 3-ch analytical comparator.
"""

import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

V2_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_DIR.parent
for p in (str(V2_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cpw_exact_3ch import CPW3ChConfig, forward_3ch
from physcert_v2 import (
    PhysicalDomainConfig,
    UnifiedCPWV2,
    compute_box_worst_radii,
    evaluate_selective_metrics,
    exact_3ch_v2_certify,
    fmt_risk,
)
from bnb_set_inversion import Elastic16ChBnBInverter, Exact3ChBnBInverter
from selective_crc import (
    build_candidate_grid_from_fit,
    calibrate_selective_crc,
    split_calib_groups_disjoint,
)


SEED = 42
ENSEMBLE_SEEDS = [101, 102, 103, 104, 105]
SEED_FWD = 2026
EPOCHS_INV = 35
EPOCHS_FWD = 70
EPOCHS_BIOTAC_FWD = 24
BATCH_SIZE = 2048
BATCH_SIZE_BIOTAC = 4096

# 16-ch 3D Elastic Array Physics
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
DELAM_MASK = (TAXEL_COORDS[:, 0] > 0.0) & (TAXEL_COORDS[:, 1] > 0.0)

# Declared physical operating domains (Fix d: independent of training min/max)
DOMAIN_3CH = PhysicalDomainConfig(
    name="3ch_rated_sensor",
    f_min=(0.0, -7.2, -7.2),
    f_max=(12.0, 7.2, 7.2),
    mu_max=0.60,
)
DOMAIN_16CH = PhysicalDomainConfig(
    name="16ch_rated_elastomer",
    f_min=(-3.5, -3.5, 0.0),
    f_max=(3.5, 3.5, 6.0),
    mu_max=None,
)
DOMAIN_BIOTAC = PhysicalDomainConfig(
    name="biotac_rated_slide",
    f_min=(-6.0, -22.0, 0.0),
    f_max=(6.0, 10.0, 8.0),
    mu_max=None,
)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("physcert_v2_2_study")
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


def _safe_nanmean(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float64)
    fin = a[np.isfinite(a)]
    return float(np.mean(fin)) if len(fin) > 0 else float("nan")


# ==============================================================================
# PART 1: BIOTAC R02-CLEAN FIT/RISK SPLIT + R03/R04 CLUSTER BONFERRONI CRC
# ==============================================================================
class BioTacForward20(nn.Module):
    def __init__(self, y_mean: torch.Tensor, y_std: torch.Tensor):
        super().__init__()
        self.register_buffer("y_mean", y_mean.clone())
        self.register_buffer("y_std", y_std.clone())
        self.net = nn.Sequential(
            nn.Linear(3, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 20),
        )

    def forward(self, force_raw: torch.Tensor) -> torch.Tensor:
        return self.net((force_raw - self.y_mean) / self.y_std)


@torch.no_grad()
def biotac_retrieve_preimage_gpu(
    X_obs_20: np.ndarray,
    H_C: np.ndarray,
    C_grid: np.ndarray,
    x_hat: np.ndarray,
    delta_cal_fit: np.ndarray,
    device: torch.device,
    chunk_size: int = 256,
) -> tuple:
    """Fused GPU L_inf cdist preimage retrieval using STRICTLY Calib_Fit delta_cal_fit."""
    inv_tol = torch.tensor(1.0 / (delta_cal_fit + 1e-6), dtype=torch.float32, device=device)
    Y_s = torch.from_numpy(X_obs_20.astype(np.float32)).to(device) * inv_tol[None, :]
    H_s = torch.from_numpy(H_C.astype(np.float32)).to(device) * inv_tol[None, :]
    C_g = torch.from_numpy(C_grid.astype(np.float32)).to(device)
    c0, c1, c2 = C_g[:, 0], C_g[:, 1], C_g[:, 2]
    big_pos = torch.tensor(1e9, dtype=torch.float32, device=device)
    big_neg = torch.tensor(-1e9, dtype=torch.float32, device=device)

    n = len(X_obs_20)
    emp_all = np.empty(n, dtype=bool)
    dm_all = np.empty(n, dtype=np.float64)
    xmin_all = np.empty((n, 3), dtype=np.float64)
    xmax_all = np.empty((n, 3), dtype=np.float64)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        D = torch.cdist(Y_s[s:e], H_s, p=float("inf"))
        dm = D.min(dim=1).values
        feas = D <= 1.0 + 1e-6
        emp = feas.sum(dim=1) == 0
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
        emp_all[s:e] = emp.cpu().numpy()
        dm_all[s:e] = dm.cpu().numpy()
        xmin_all[s:e] = xmin.cpu().numpy()
        xmax_all[s:e] = xmax.cpu().numpy()

    r_linf, r_l2 = compute_box_worst_radii(x_hat, xmin_all, xmax_all, emp_all)
    return emp_all, dm_all, r_linf, r_l2


def run_biotac_selective_crc_r2(root: Path, device: torch.device, logger: logging.Logger) -> list:
    """
    R02/R03/R04-clean BioTac Selective CRC:
      1. Splits ID_Calib (150 grps) into Calib_Fit (75 grps) & Calib_Risk (75 grps) FIRST.
      2. Reconstructs lightweight 20-ch forward surrogate on ID_Train (~4s), computes
         delta_cal_fit & q_scp_fit STRICTLY on Calib_Fit (75 grps), and runs fresh GPU
         preimage retrieval (zero Calib_Risk tolerance leakage!).
      3. Builds K=20 candidate threshold grid STRICTLY on Calib_Fit and calibrates
         cluster-level Bonferroni Selective CRC on Calib_Risk (G=75 independent trials).
    """
    t0 = time.perf_counter()
    raw = np.load(root / "data" / "processed" / "biotac_slide_dataset.npz", allow_pickle=False)
    d = np.load(root / "runs" / "stage5_unified_frozen" / "unified_outputs.npz", allow_pickle=False)
    s3a = np.load(root / "runs" / "stage3a_biotac_v2" / "outputs_3a.npz", allow_pickle=False)

    idx_train = s3a["idx_id_train"]
    eval_idx = s3a["eval_idx"]
    loc_cal = d["bt_loc_calib"]
    loc_te = d["bt_loc_test"]
    loc_ood = d["bt_loc_ood"]
    loc_m19 = d["bt_loc_mat19"]

    all_gid = d["bt_all_group_id"]
    gid_ev = all_gid[eval_idx]

    # R02 STEP 1: Split ID_Calib BEFORE computing ANY tolerance, preimage, or quantile!
    rel_fit, rel_risk = split_calib_groups_disjoint(gid_ev[loc_cal], fit_fraction=0.5, seed=2026)
    loc_fit = loc_cal[rel_fit]
    loc_risk = loc_cal[rel_risk]
    idx_fit_global = eval_idx[loc_fit]
    assert set(gid_ev[loc_fit]).isdisjoint(set(gid_ev[loc_risk])), "R02 leakage!"
    assert set(gid_ev[loc_cal]).isdisjoint(set(gid_ev[loc_te])), "Calib/Test leakage!"

    # Reconstruct 20-ch quasi-static surrogate STRICTLY on ID_Train (4s GPU)
    X_raw = raw["X"].astype(np.float32)
    Y_raw = raw["Y"].astype(np.float32)
    fnames = [str(f) for f in raw["feature_names"].tolist()]
    quasi_idx = [i for i, nm in enumerate(fnames) if nm == "pdc" or nm.startswith("ele")]

    X_mean = X_raw[idx_train].mean(axis=0, dtype=np.float64).astype(np.float32)
    X_std = np.where(X_raw[idx_train].std(axis=0, dtype=np.float64) < 1e-6, 1.0, X_raw[idx_train].std(axis=0, dtype=np.float64)).astype(np.float32)
    Y_mean = Y_raw[idx_train].mean(axis=0, dtype=np.float64).astype(np.float32)
    Y_std = np.where(Y_raw[idx_train].std(axis=0, dtype=np.float64) < 1e-6, 1.0, Y_raw[idx_train].std(axis=0, dtype=np.float64)).astype(np.float32)
    X_norm_20 = ((X_raw - X_mean) / X_std)[:, quasi_idx].astype(np.float32)

    set_deterministic(SEED_FWD)
    g_fwd = BioTacForward20(torch.from_numpy(Y_mean).to(device), torch.from_numpy(Y_std).to(device)).to(device)
    opt = torch.optim.AdamW(g_fwd.parameters(), lr=3e-3, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_BIOTAC_FWD, eta_min=1e-5)
    loss_fn = nn.MSELoss()
    F_tr_g = torch.from_numpy(Y_raw[idx_train]).to(device)
    X_tr_g = torch.from_numpy(X_norm_20[idx_train]).to(device)
    n_tr = len(F_tr_g)
    for _ in range(EPOCHS_BIOTAC_FWD):
        g_fwd.train()
        perm = torch.randperm(n_tr, device=device)
        Fs, Xs = F_tr_g[perm], X_tr_g[perm]
        for s in range(0, n_tr, BATCH_SIZE_BIOTAC):
            opt.zero_grad(set_to_none=True)
            loss_fn(g_fwd(Fs[s : s + BATCH_SIZE_BIOTAC]), Xs[s : s + BATCH_SIZE_BIOTAC]).backward()
            opt.step()
        sched.step()

    @torch.no_grad()
    def _pred_fwd(F_np: np.ndarray) -> np.ndarray:
        g_fwd.eval()
        F_t = torch.from_numpy(F_np.astype(np.float32)).to(device)
        return np.concatenate([g_fwd(F_t[s : s + 16384]).cpu().numpy() for s in range(0, len(F_t), 16384)], axis=0)

    # R02 STEP 2: Fit delta_cal_fit STRICTLY on Calib_Fit (75 groups — zero Calib_Risk touch!)
    fit_fwd_pred = _pred_fwd(Y_raw[idx_fit_global])
    delta_cal_fit = np.percentile(np.abs(X_norm_20[idx_fit_global] - fit_fwd_pred), 95.0, axis=0).astype(np.float64)

    # Build declared physical-domain 3D grid (Fix d: DOMAIN_BIOTAC, NOT train min/max!)
    dom_lo, dom_hi = DOMAIN_BIOTAC.as_bounds()
    mesh = np.meshgrid(
        np.linspace(dom_lo[0], dom_hi[0], 31, dtype=np.float32),
        np.linspace(dom_lo[1], dom_hi[1], 51, dtype=np.float32),
        np.linspace(dom_lo[2], dom_hi[2], 25, dtype=np.float32),
        indexing="ij",
    )
    C_grid = np.stack([m.ravel() for m in mesh], axis=1).astype(np.float32)  # 39,525 pts
    H_C = _pred_fwd(C_grid)

    yt = d["bt_y_true"]
    pb, pe = d["bt_pred_base"], d["bt_pred_ens"]
    s_ens = d["bt_score_ens"]
    s_maha = d["bt_score_maha"]
    # Recompute PR-CP score using freshly trained g_fwd (normalized by delta_cal_fit)
    X_ev_20 = X_norm_20[eval_idx]
    pb_fwd_pred = _pred_fwd(pb)
    s_pr_fit_clean = np.max(np.abs(X_ev_20 - pb_fwd_pred) / (delta_cal_fit[None, :] + 1e-6), axis=1).astype(np.float64)

    # Retrieve fresh Calib_Fit-only preimages on eval set
    emp_clean, dm_clean, r_linf_clean, r_l2_clean = biotac_retrieve_preimage_gpu(
        X_ev_20, H_C, C_grid, pe, delta_cal_fit, device=device, chunk_size=256
    )

    # R02 STEP 3: Fit UnifiedCPWV2 scales & q_scp_fit STRICTLY on Calib_Fit (75 groups)!
    q_scp_fit = float(np.percentile(np.linalg.norm(pb[loc_fit] - yt[loc_fit], axis=1), 95.0))
    cpw_v2 = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=1.0, use_empty_gate=True, norm_type="L2")
    cpw_v2.fit_scales(
        r_linf_clean[loc_fit], emp_clean[loc_fit], dm_clean[loc_fit],
        s_pr_fit_clean[loc_fit], s_ens[loc_fit], r_cert_l2_fit=r_l2_clean[loc_fit],
        quantile_pct=95.0,
    )
    out_probe = cpw_v2.score_and_decide(
        1e9, r_cert=r_linf_clean, r_cert_l2=r_l2_clean, empty_phys=emp_clean,
        d_min=dm_clean, s_pr=s_pr_fit_clean, u_epi=s_ens,
    )
    sc_v2 = out_probe.rank_score
    hard_rej_v2 = out_probe.empty_phys
    logger.info(
        f"[V2.2-BioTac R02-Clean] Calib_Fit={len(np.unique(gid_ev[loc_fit]))} grps, "
        f"Calib_Risk={len(np.unique(gid_ev[loc_risk]))} grps | q_scp_fit={q_scp_fit:.3f}N | "
        f"Fresh preimage done in {time.perf_counter()-t0:.1f}s"
    )

    rows = []
    for eps_safe, delta_t in [(q_scp_fit, 0.05), (3.03, 0.10), (2.0, 0.10)]:
        methods = [
            ("Standard_SCP", pb, np.zeros(len(yt)), np.zeros(len(yt), dtype=bool), False),
            ("Deep_Ensembles_5x", pe, s_ens, np.zeros(len(yt), dtype=bool), True),
            ("Mahalanobis_OOD", pb, s_maha, np.zeros(len(yt), dtype=bool), True),
            ("PR-CP", pb, s_pr_fit_clean, np.zeros(len(yt), dtype=bool), True),
            ("Unified_CPW_V2", pe, sc_v2, hard_rej_v2, True),
        ]
        for mname, yp, sc, hrej, is_selective in methods:
            if not is_selective:
                lam_hat, cal_acc, cal_ucb, feasible, n_cands = float("inf"), 1.0, float("nan"), True, 0
            else:
                # R04: Fixed K=20 candidate grid built STRICTLY from Calib_Fit!
                cands_fit = build_candidate_grid_from_fit(sc[loc_fit], hard_reject_fit=hrej[loc_fit], n_grid=20)
                # R03/R04: Cluster-level Bonferroni Selective CRC on Calib_Risk (G=75 independent trials)!
                crc = calibrate_selective_crc(
                    sc[loc_risk], yt[loc_risk], yp[loc_risk],
                    eps_safe=eps_safe, delta_target=delta_t, norm_type="L2",
                    hard_reject_mask=hrej[loc_risk], candidate_grid=cands_fit,
                    group_ids_risk=gid_ev[loc_risk], mode="cluster_bonferroni",
                    gamma=0.05, min_active_groups=10,
                )
                lam_hat, cal_acc, cal_ucb, feasible, n_cands = (
                    crc.lambda_hat, crc.calib_acc_rate, crc.calib_ucb_risk, crc.feasible, crc.n_candidates_tested
                )

            for sl_name, loc in [("ID_Test", loc_te), ("OOD_CrossObj", loc_ood), ("mat19", loc_m19)]:
                if not is_selective:
                    acc_m = np.ones(len(loc), dtype=bool)
                elif not feasible:
                    acc_m = np.zeros(len(loc), dtype=bool)
                else:
                    acc_m = (~hrej[loc]) & np.isfinite(sc[loc]) & (sc[loc] <= lam_hat)

                m = evaluate_selective_metrics(
                    yt[loc], yp[loc], acc_m, eps_safe=eps_safe, norm_type="L2",
                    group_ids=gid_ev[loc], n_boot=400, boot_seed=42,
                )
                rows.append({
                    "benchmark": "BioTac_20ch_SelectiveCRC_R2",
                    "calib_mode": "cluster_bonferroni_K20_G75" if is_selective else "none",
                    "eps_safe_L2": float(eps_safe),
                    "delta_target": float(delta_t),
                    "method": mname,
                    "slice": sl_name,
                    "calib_feasible": bool(feasible),
                    "calib_n_cands": int(n_cands),
                    "calib_acc_rate": float(cal_acc),
                    "calib_ucb_risk": float(cal_ucb),
                    **m,
                })
                b_ci = (
                    f"[{m['block_boot_risk_ci_low']*100:.2f}%,{m['block_boot_risk_ci_high']*100:.2f}%]"
                    if np.isfinite(m["block_boot_risk_ci_low"]) else "N/A"
                )
                if sl_name in ("ID_Test", "mat19"):
                    logger.info(
                        f"  [BioTac-R2 eps={eps_safe:.2f}N d={delta_t:.2f}] {mname:18s} | {sl_name:8s} | "
                        f"Acc={m['acceptance_rate']*100:5.2f}% | Risk={m['cond_risk_display']:>7s} | BlockBoot={b_ci}"
                    )
    logger.info(f"[V2.2-BioTac] Completed in {time.perf_counter()-t0:.1f}s")
    return rows


# ==============================================================================
# PART 2: 16-CH ELASTIC ARRAY (40 DISJOINT INDENTERS: 15/10/10/5, R01-R07 FIXED)
# ==============================================================================
def elastic_forward_v2(
    F: np.ndarray, uv: np.ndarray, group_gain: np.ndarray, rng: np.random.Generator,
    fault_mode: str = "none", scale_factor: float = 1.0,
    depth_noise_std: float = DEPTH_NOISE_STD, depth_bias: float = 0.0,
) -> tuple:
    dx = TAXEL_COORDS[None, :, 0] - uv[:, 0:1]
    dy = TAXEL_COORDS[None, :, 1] - uv[:, 1:2]
    R2 = dx ** 2 + dy ** 2 + Z0_MM ** 2
    kernel = (3.0 * (Z0_MM ** 2)) / (2.0 * np.pi * (R2 ** 2.5))
    sigma_zz = kernel * (Z0_MM * F[:, 2:3] + dx * F[:, 0:1] + dy * F[:, 1:2])

    K_taxel = np.full((len(F), 16), float(scale_factor), dtype=np.float64)
    k_eff_depth = K0_STIFFNESS * group_gain * float(scale_factor)

    if fault_mode == "Fault_Delam":
        K_taxel[:, DELAM_MASK] = rng.uniform(0.50, 0.70, size=(len(F), int(DELAM_MASK.sum())))
        in_quad = (uv[:, 0] > 0.0) & (uv[:, 1] > 0.0)
        k_eff_depth = np.where(in_quad, 0.85 * k_eff_depth, k_eff_depth)

    raw_v = GAIN_G * group_gain[:, None] * K_taxel * sigma_zz
    if fault_mode == "Fault_EdgeSat":
        S_edge = 1.8
        raw_v[:, EDGE_MASK] = S_edge * np.tanh(raw_v[:, EDGE_MASK] / S_edge)

    y_noisy = np.clip(raw_v, -SAT_V, SAT_V) + rng.normal(0.0, NOISE_STD, size=raw_v.shape)
    dz_obs = np.maximum(0.02, F[:, 2] / k_eff_depth + depth_bias + rng.normal(0.0, depth_noise_std, size=len(F)))
    return y_noisy.astype(np.float32), dz_obs.astype(np.float32), k_eff_depth.astype(np.float64)


def elastic_generate_v2(
    group_ids, group_gains, n_per_group, rng,
    fault_mode="none", scale_factor=1.0,
    depth_noise_std=DEPTH_NOISE_STD, depth_bias=0.0,
) -> dict:
    ys, dzs, uvs, fs, gids, keffs = [], [], [], [], [], []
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
        fz = rng.uniform(1.0, 4.0, size=n_per_group)
        r = 0.50 * fz * np.sqrt(rng.uniform(0.0, 1.0, size=n_per_group))
        th = rng.uniform(0.0, 2.0 * np.pi, size=n_per_group)
        F = np.stack([r * np.cos(th), r * np.sin(th), fz], axis=1)
        y, dz, keff = elastic_forward_v2(
            F, uv, gg, rng, fault_mode=fault_mode, scale_factor=scale_factor,
            depth_noise_std=depth_noise_std, depth_bias=depth_bias,
        )
        ys.append(y); dzs.append(dz); uvs.append(uv.astype(np.float32)); fs.append(F.astype(np.float32))
        gids.append(np.full(n_per_group, gid, dtype="U12")); keffs.append(keff)
    return {
        "Y_sensor": np.vstack(ys), "delta_z": np.concatenate(dzs),
        "UV": np.vstack(uvs), "F_true": np.vstack(fs),
        "group_id": np.concatenate(gids), "k_eff_true": np.concatenate(keffs),
    }


class InverseMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(),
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


@torch.no_grad()
def compute_position_matrix_bounds(
    g_fwd: FourierBilinearForward16,
    UV_obs: np.ndarray,
    delta_p: float,
    device: torch.device,
    grid_k: int = 5,
) -> tuple:
    """
    R01 Fix: Compute joint position-box matrix intervals [A_min, A_max], [b_min, b_max]
    over a dense 5x5=25-point stencil across [p_obs - dp, p_obs + dp], plus explicit
    stencil-discretization half-step finite-difference inflation (NO single-point F_ref!).
    Explicitly labeled as `joint_stencil_enclosure`.
    """
    n = len(UV_obs)
    if delta_p <= 0.0:
        A0, b0 = g_fwd.eval().get_ab(torch.from_numpy(UV_obs.astype(np.float32)).to(device))
        A_np = A0.cpu().numpy().astype(np.float64)
        b_np = b0.cpu().numpy().astype(np.float64)
        return A_np, A_np.copy(), b_np, b_np.copy()

    offs = np.linspace(-delta_p, delta_p, grid_k, dtype=np.float32)
    A_grid = np.empty((grid_k, grid_k, n, 16, 3), dtype=np.float64)
    b_grid = np.empty((grid_k, grid_k, n, 16), dtype=np.float64)
    uv_f32 = UV_obs.astype(np.float32)
    for ix, du in enumerate(offs):
        for iy, dv in enumerate(offs):
            uv_p = np.clip(uv_f32 + np.array([[du, dv]], dtype=np.float32), -4.5, 4.5).astype(np.float32)
            A_t, b_t = g_fwd.eval().get_ab(torch.from_numpy(uv_p).to(device))
            A_grid[ix, iy] = A_t.cpu().numpy().astype(np.float64)
            b_grid[ix, iy] = b_t.cpu().numpy().astype(np.float64)

    A_min = A_grid.min(axis=(0, 1))
    A_max = A_grid.max(axis=(0, 1))
    b_min = b_grid.min(axis=(0, 1))
    b_max = b_grid.max(axis=(0, 1))

    # Add stencil discretization half-step Lipschitz inflation: 0.5 * (max_u_diff + max_v_diff)
    dA_u = np.max(np.abs(np.diff(A_grid, axis=0)), axis=(0, 1))
    dA_v = np.max(np.abs(np.diff(A_grid, axis=1)), axis=(0, 1))
    db_u = np.max(np.abs(np.diff(b_grid, axis=0)), axis=(0, 1))
    db_v = np.max(np.abs(np.diff(b_grid, axis=1)), axis=(0, 1))
    A_pad = 0.5 * (dA_u + dA_v)
    b_pad = 0.5 * (db_u + db_v)
    return A_min - A_pad, A_max + A_pad, b_min - b_pad, b_max + b_pad


def run_bnb_and_elastic_v2_2(root: Path, device: torch.device, logger: logging.Logger) -> tuple:
    t0 = time.perf_counter()
    bnb_rows = []
    rob_rows = []

    # ==========================================================================
    # A. 3-CHANNEL EXACT BENCHMARK (R07 HARDENED exact_3ch_v2_certify + Q01)
    # ==========================================================================
    cfg3 = CPW3ChConfig()
    inv3 = Exact3ChBnBInverter(cfg3, DOMAIN_3CH)
    rng_s = np.random.default_rng(2026)

    xt_c = np.vstack([np.tile(np.array([5.0, 1.5, 2.0]), (100, 1)), np.tile(np.array([8.0, 1.5, 2.0]), (100, 1))])
    fn2 = rng_s.uniform(5.2, 10.0, 200); ang2 = rng_s.uniform(0, 2 * np.pi, 200); rad2 = rng_s.uniform(0.0, 0.45, 200) * fn2
    xt_ns = np.column_stack([fn2, rad2 * np.cos(ang2), rad2 * np.sin(ang2)])
    fn3 = rng_s.uniform(6.0, 10.0, 200); ft1_3 = rng_s.choice([-1.0, 1.0], 200) * rng_s.uniform(3.2, 4.5, 200); ft2_3 = rng_s.uniform(-1.5, 1.5, 200)
    sc3 = np.minimum(1.0, (cfg3.mu * 0.98 * fn3) / np.maximum(np.hypot(ft1_3, ft2_3), 1e-9))
    xt_hs = np.column_stack([fn3, ft1_3 * sc3, ft2_3 * sc3])
    fn4 = rng_s.uniform(0.8, 4.2, 400); ang4 = rng_s.uniform(0, 2 * np.pi, 400); rad4 = rng_s.uniform(0.0, 0.50, 400) * fn4
    xt_id = np.column_stack([fn4, rad4 * np.cos(ang4), rad4 * np.sin(ang4)])

    X3_all = np.vstack([xt_c, xt_ns, xt_hs, xt_id])
    al = rng_s.uniform(cfg3.alpha_min, cfg3.alpha_max, len(X3_all))
    b1 = rng_s.uniform(-cfg3.beta_max, cfg3.beta_max, len(X3_all))
    b2 = rng_s.uniform(-cfg3.beta_max, cfg3.beta_max, len(X3_all))
    k1 = rng_s.uniform(cfg3.kappa_min, cfg3.kappa_max, len(X3_all))
    k2 = rng_s.uniform(cfg3.kappa_min, cfg3.kappa_max, len(X3_all))
    eps3 = rng_s.uniform(-cfg3.delta, cfg3.delta, size=(len(X3_all), 3))
    al[:2], b1[:2], b2[:2], k1[:2], k2[:2], eps3[:2] = 1.0, 0.0, 0.0, 1.0, 1.0, 0.0
    Y3_all = forward_3ch(X3_all, al, b1, b2, k1, k2, eps3, cfg3)
    Xh3_all = X3_all.copy()
    Xh3_all[:, 0] = np.minimum(Xh3_all[:, 0], 5.0)
    Xh3_all[:, 1] = np.clip(Xh3_all[:, 1], -3.0, 3.0)
    Xh3_all[:, 2] = np.clip(Xh3_all[:, 2], -3.0, 3.0)

    t_an = time.perf_counter()
    res_an = exact_3ch_v2_certify(Y3_all, Xh3_all, tau_safe=1.0, cfg=cfg3, norm_type="Linf")
    dt_an = time.perf_counter() - t_an
    an_lo_c = np.maximum(res_an["x_min"], DOMAIN_3CH.as_bounds()[0][None, :])
    an_hi_c = np.minimum(res_an["x_max"], DOMAIN_3CH.as_bounds()[1][None, :])
    an_cov = float(np.all((X3_all >= res_an["x_min"] - 1e-9) & (X3_all <= res_an["x_max"] + 1e-9), axis=1).mean())
    an_span = np.maximum(0.0, an_hi_c - an_lo_c)
    an_m = evaluate_selective_metrics(X3_all, Xh3_all, res_an["accepted"], eps_safe=1.0, norm_type="Linf")
    bnb_rows.append({
        "benchmark": "Exact_3Ch_N1000", "solver": "Exact_Analytical_3Ch_V2",
        "enclosure_mode": "exact_3ch_analytical", "n_samples": len(X3_all), "outer_cov": an_cov,
        "budget_unresolved_rate": 0.0,
        "mean_diam_linf": float(np.mean(np.max(an_span, axis=1))),
        "mean_diam_l2": float(np.mean(np.linalg.norm(an_span, axis=1))),
        "mean_box_vol": float(np.mean(np.prod(an_span, axis=1))),
        "mean_nodes": 1.0, "ms_per_frame": float(1000.0 * dt_an / len(X3_all)),
        "acceptance_rate": an_m["acceptance_rate"], "cond_risk_display": an_m["cond_risk_display"],
        "false_cert_count": an_m["false_cert_count"],
    })

    for sname, res in [
        ("Uniform_Grid_21x21x21", inv3.solve_uniform_grid(Y3_all, Xh3_all, grid_shape=(21, 21, 21))),
        ("Uniform_Grid_31x31x31", inv3.solve_uniform_grid(Y3_all, Xh3_all, grid_shape=(31, 31, 31))),
        ("Adaptive_BnB_V2", inv3.solve_bnb(Y3_all, Xh3_all, tol_width=0.05)),
    ]:
        cov = float(np.all((X3_all >= res.x_min - 1e-9) & (X3_all <= res.x_max + 1e-9), axis=1).mean())
        acc = (~res.empty) & (res.r_linf <= 1.0)
        m = evaluate_selective_metrics(X3_all, Xh3_all, acc, eps_safe=1.0, norm_type="Linf")
        bnb_rows.append({
            "benchmark": "Exact_3Ch_N1000", "solver": sname,
            "enclosure_mode": res.enclosure_mode, "n_samples": len(X3_all), "outer_cov": cov,
            "budget_unresolved_rate": float(res.budget_unresolved.mean()),
            "mean_diam_linf": _safe_nanmean(res.diam_linf),
            "mean_diam_l2": _safe_nanmean(res.diam_l2),
            "mean_box_vol": _safe_nanmean(res.volume),
            "mean_nodes": float(np.mean(res.nodes_eval)), "ms_per_frame": res.ms_per_frame,
            "acceptance_rate": m["acceptance_rate"], "cond_risk_display": m["cond_risk_display"],
            "false_cert_count": m["false_cert_count"],
        })
        logger.info(
            f"  [3-ch BnB vs Grid] {sname:22s} | OuterCov={cov*100:.2f}% | Unres={res.budget_unresolved.mean()*100:.1f}% | "
            f"DiamL2={_safe_nanmean(res.diam_l2):.3f}N | Vol={_safe_nanmean(res.volume):.2f} | Nodes={np.mean(res.nodes_eval):7.1f} | {res.ms_per_frame:.3f} ms/f"
        )

    # ==========================================================================
    # B. 16-CHANNEL ELASTIC ARRAY: 40 DISJOINT INDENTERS (15 / 10 / 10 / 5)
    # ==========================================================================
    rng = np.random.default_rng(SEED)
    all_groups = [f"indenter_{i:02d}" for i in range(40)]
    group_gains = {gid: float(rng.uniform(0.99, 1.01)) for gid in all_groups}
    perm_g = rng.permutation(all_groups).tolist()
    train_g, calib_fit_g, calib_risk_g, test_g = perm_g[:15], perm_g[15:25], perm_g[25:35], perm_g[35:40]
    assert len(set(train_g) | set(calib_fit_g) | set(calib_risk_g) | set(test_g)) == 40

    ds_train = elastic_generate_v2(train_g, group_gains, 2000, rng)      # 30,000 (15 indenters)
    ds_cfit = elastic_generate_v2(calib_fit_g, group_gains, 300, rng)    # 3,000 (10 disjoint indenters)
    ds_crisk = elastic_generate_v2(calib_risk_g, group_gains, 200, rng)  # 2,000 (10 disjoint indenters -> G=10 for cluster CRC!)

    make_18 = lambda ds: np.hstack([ds["Y_sensor"], ds["UV"]]).astype(np.float32)
    make_19 = lambda ds: np.hstack([ds["Y_sensor"], ds["UV"], ds["delta_z"][:, None]]).astype(np.float32)
    X18_tr = make_18(ds_train)
    m18, s18 = X18_tr.mean(axis=0, dtype=np.float64).astype(np.float32), np.maximum(X18_tr.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    X19_tr = make_19(ds_train)
    m19, s19 = X19_tr.mean(axis=0, dtype=np.float64).astype(np.float32), np.maximum(X19_tr.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    norm18 = lambda ds: ((make_18(ds) - m18) / s18).astype(np.float32)
    norm19 = lambda ds: ((make_19(ds) - m19) / s19).astype(np.float32)

    F_tr_g = torch.from_numpy(ds_train["F_true"]).to(device)
    Y_tr_g = torch.from_numpy(ds_train["Y_sensor"]).to(device)
    UV_tr_g = torch.from_numpy(ds_train["UV"]).to(device)

    base_18 = InverseMLP(18).to(device)
    train_gpu(base_18, torch.from_numpy(norm18(ds_train)).to(device), F_tr_g, EPOCHS_INV, 3e-3, 1e-4, SEED, device)
    ens_18 = []
    for sd in ENSEMBLE_SEEDS:
        m = InverseMLP(18).to(device)
        train_gpu(m, torch.from_numpy(norm18(ds_train)).to(device), F_tr_g, EPOCHS_INV, 3e-3, 1e-4, sd, device)
        ens_18.append(m)
    ens_19 = []
    for sd in ENSEMBLE_SEEDS:
        m = InverseMLP(19).to(device)
        train_gpu(m, torch.from_numpy(norm19(ds_train)).to(device), F_tr_g, EPOCHS_INV, 3e-3, 1e-4, sd + 500, device)
        ens_19.append(m)

    uv_mean = torch.from_numpy(ds_train["UV"].mean(axis=0)).to(device)
    uv_std = torch.from_numpy(np.maximum(ds_train["UV"].std(axis=0), 1e-6)).to(device)
    g_fwd = FourierBilinearForward16(uv_mean, uv_std, float(np.max(np.abs(ds_train["Y_sensor"])))).to(device)
    train_gpu(g_fwd, (F_tr_g, UV_tr_g), Y_tr_g, EPOCHS_FWD, 3e-3, 1e-5, SEED_FWD, device, is_fwd=True)
    logger.info(f"[V2.2-Elastic] Trained 18D/19D models & bilinear g_fwd in {time.perf_counter()-t0:.1f}s (15/10/10/5 indenter split)")

    @torch.no_grad()
    def infer_elastic(ds, uv_override=None, dz_override=None):
        ds_use = dict(ds)
        if uv_override is not None:
            ds_use["UV"] = uv_override.astype(np.float32)
        if dz_override is not None:
            ds_use["delta_z"] = dz_override.astype(np.float32)
        x18_g = torch.from_numpy(norm18(ds_use)).to(device)
        x19_raw = norm19(ds_use)
        dz_valid = np.isfinite(ds_use["delta_z"]) & (ds_use["delta_z"] > 0.0)
        x19_g = torch.from_numpy(np.where(np.isfinite(x19_raw), x19_raw, 0.0).astype(np.float32)).to(device)

        pb18 = base_18.eval()(x18_g).cpu().numpy().astype(np.float64)
        ep18 = np.stack([m.eval()(x18_g).cpu().numpy() for m in ens_18], axis=0).astype(np.float64)
        pe18 = ep18.mean(axis=0)
        se18 = np.sqrt(np.sum(np.var(ep18, axis=0, ddof=1), axis=1))

        ep19 = np.stack([m.eval()(x19_g).cpu().numpy() for m in ens_19], axis=0).astype(np.float64)
        pe19 = ep19.mean(axis=0)
        se19 = np.where(dz_valid, np.sqrt(np.sum(np.var(ep19, axis=0, ddof=1), axis=1)), np.inf)

        A_t, b_t = g_fwd.eval().get_ab(torch.from_numpy(ds_use["UV"]).to(device))
        A_np = A_t.cpu().numpy().astype(np.float64)
        b_np = b_t.cpu().numpy().astype(np.float64)
        y_hat = g_fwd.eval()(torch.from_numpy(pb18.astype(np.float32)).to(device), torch.from_numpy(ds_use["UV"]).to(device)).cpu().numpy().astype(np.float64)
        spr_y = np.linalg.norm(ds_use["Y_sensor"].astype(np.float64) - y_hat, axis=1)
        return {
            "pb18": pb18, "pe18": pe18, "se18": se18,
            "pe19": pe19, "se19": se19, "dz_valid": dz_valid,
            "A": A_np, "b": b_np, "spr_y": spr_y,
            "Y": ds_use["Y_sensor"].astype(np.float64),
            "UV": ds_use["UV"].astype(np.float64),
            "dz": ds_use["delta_z"].astype(np.float64),
            "F_true": ds_use["F_true"].astype(np.float64),
            "gid": ds_use["group_id"],
        }

    # --- R02: Fit ALL tolerances, scales & candidate grids STRICTLY on Calib_Fit (10 indenters) ---
    inf_fit = infer_elastic(ds_cfit)
    with torch.no_grad():
        y_fit_true_hat = g_fwd.eval()(torch.from_numpy(ds_cfit["F_true"]).to(device), torch.from_numpy(ds_cfit["UV"]).to(device)).cpu().numpy().astype(np.float64)
    cal_abs = np.abs(inf_fit["Y"] - y_fit_true_hat)
    delta_c95 = np.percentile(cal_abs, 95.0, axis=0)
    gamma_j95 = float(np.percentile(np.max(cal_abs / (delta_c95[None, :] + 1e-6), axis=1), 95.0))
    delta_joint = gamma_j95 * delta_c95

    k_fit = inf_fit["F_true"][:, 2] / inf_fit["dz"]
    k_nom = float(np.median(k_fit))
    k_min, k_max = float(np.percentile(k_fit, 0.5)), float(np.percentile(k_fit, 99.5))

    spr_dz_fit = np.abs(inf_fit["dz"] - inf_fit["pb18"][:, 2] / k_nom)
    tau_pry = max(float(np.percentile(inf_fit["spr_y"], 95.0)), 1e-6)
    tau_prdz = max(float(np.percentile(spr_dz_fit, 95.0)), 1e-6)
    spr_prop_fn = lambda inf: np.where(
        inf["dz_valid"],
        np.maximum(inf["spr_y"] / tau_pry, np.abs(inf["dz"] - inf["pb18"][:, 2] / k_nom) / tau_prdz),
        np.inf,
    )
    tau_se19 = max(float(np.percentile(inf_fit["se19"], 95.0)), 1e-6)
    se19_dz_fit = np.abs(inf_fit["dz"] - inf_fit["pe19"][:, 2] / k_nom)
    tau_se19_dz = max(float(np.percentile(se19_dz_fit, 95.0)), 1e-6)
    ens_prop_fn = lambda inf: np.where(
        inf["dz_valid"],
        np.maximum(inf["se19"] / tau_se19, np.abs(inf["dz"] - inf["pe19"][:, 2] / k_nom) / tau_se19_dz),
        np.inf,
    )

    inv16 = Elastic16ChBnBInverter(DOMAIN_16CH, delta_joint, sat_bound=g_fwd.sat_bound)

    sub_fit = np.linspace(0, len(inf_fit["Y"]) - 1, 800, dtype=int)
    bnb_fit_p = inv16.solve_bnb(inf_fit["A"][sub_fit], inf_fit["b"][sub_fit], inf_fit["Y"][sub_fit], inf_fit["pb18"][sub_fit], tol_width=0.08)
    bnb_fit_d = inv16.solve_bnb(
        inf_fit["A"][sub_fit], inf_fit["b"][sub_fit], inf_fit["Y"][sub_fit], inf_fit["pb18"][sub_fit],
        delta_z=inf_fit["dz"][sub_fit], k_bounds=(k_min, k_max), tol_width=0.08,
    )

    # R06: Explicitly pass BOTH r_linf & r_l2 so L2 norm contract is strictly enforced!
    cpw16_pass = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=0.0, use_empty_gate=True, norm_type="L2")
    cpw16_pass.fit_scales(
        bnb_fit_p.r_linf, bnb_fit_p.empty, bnb_fit_p.d_min,
        inf_fit["spr_y"][sub_fit], None, r_cert_l2_fit=bnb_fit_p.r_l2,
    )
    sc_fit_pass = cpw16_pass.score_and_decide(
        1e9, r_cert=bnb_fit_p.r_linf, r_cert_l2=bnb_fit_p.r_l2,
        empty_phys=bnb_fit_p.empty, d_min=bnb_fit_p.d_min, s_pr=inf_fit["spr_y"][sub_fit],
    ).rank_score

    cpw16_prop = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=0.0, use_empty_gate=True, norm_type="L2")
    cpw16_prop.fit_scales(
        bnb_fit_d.r_linf, bnb_fit_d.empty, bnb_fit_d.d_min,
        spr_prop_fn(inf_fit)[sub_fit], None, r_cert_l2_fit=bnb_fit_d.r_l2,
    )
    sc_fit_prop = cpw16_prop.score_and_decide(
        1e9, r_cert=bnb_fit_d.r_linf, r_cert_l2=bnb_fit_d.r_l2,
        empty_phys=bnb_fit_d.empty, d_min=bnb_fit_d.d_min, s_pr=spr_prop_fn(inf_fit)[sub_fit],
    ).rank_score

    # --- R03/R04: Cluster-level Bonferroni Selective CRC on disjoint Calib_Risk (G=10 indenters!) ---
    EPS_SAFE_16 = 0.30
    DELTA_16 = 0.05
    inf_risk = infer_elastic(ds_crisk)
    sub_risk = np.linspace(0, len(inf_risk["Y"]) - 1, 1000, dtype=int)  # 100 frames x 10 disjoint indenters
    bnb_risk_p = inv16.solve_bnb(inf_risk["A"][sub_risk], inf_risk["b"][sub_risk], inf_risk["Y"][sub_risk], inf_risk["pb18"][sub_risk], tol_width=0.08)
    bnb_risk_d = inv16.solve_bnb(
        inf_risk["A"][sub_risk], inf_risk["b"][sub_risk], inf_risk["Y"][sub_risk], inf_risk["pb18"][sub_risk],
        delta_z=inf_risk["dz"][sub_risk], k_bounds=(k_min, k_max), tol_width=0.08,
    )
    sc_risk_pass = cpw16_pass.score_and_decide(
        1e9, r_cert=bnb_risk_p.r_linf, r_cert_l2=bnb_risk_p.r_l2,
        empty_phys=bnb_risk_p.empty, d_min=bnb_risk_p.d_min, s_pr=inf_risk["spr_y"][sub_risk],
    ).rank_score
    sc_risk_prop = cpw16_prop.score_and_decide(
        1e9, r_cert=bnb_risk_d.r_linf, r_cert_l2=bnb_risk_d.r_l2,
        empty_phys=bnb_risk_d.empty, d_min=bnb_risk_d.d_min, s_pr=spr_prop_fn(inf_risk)[sub_risk],
    ).rank_score

    lam_map = {}
    for mname, sc_f, hr_f, sc_r, yp_r, hr_r in [
        ("Deep_Ensembles_5x", inf_fit["se18"][sub_fit], None, inf_risk["se18"][sub_risk], inf_risk["pe18"][sub_risk], np.zeros(len(sub_risk), dtype=bool)),
        ("PR-CP", inf_fit["spr_y"][sub_fit], None, inf_risk["spr_y"][sub_risk], inf_risk["pb18"][sub_risk], np.zeros(len(sub_risk), dtype=bool)),
        ("Unified_CPW_V2", sc_fit_pass, bnb_fit_p.empty, sc_risk_pass, inf_risk["pb18"][sub_risk], bnb_risk_p.empty),
        ("Deep_Ensembles_Proprio", ens_prop_fn(inf_fit)[sub_fit], None, ens_prop_fn(inf_risk)[sub_risk], inf_risk["pe19"][sub_risk], ~inf_risk["dz_valid"][sub_risk]),
        ("PR-CP_Proprio", spr_prop_fn(inf_fit)[sub_fit], None, spr_prop_fn(inf_risk)[sub_risk], inf_risk["pb18"][sub_risk], ~inf_risk["dz_valid"][sub_risk]),
        ("Unified_CPW_Proprio_V2", sc_fit_prop, bnb_fit_d.empty, sc_risk_prop, inf_risk["pb18"][sub_risk], bnb_risk_d.empty),
    ]:
        cands_f = build_candidate_grid_from_fit(sc_f, hard_reject_fit=hr_f, n_grid=20)
        crc = calibrate_selective_crc(
            sc_r, inf_risk["F_true"][sub_risk], yp_r,
            eps_safe=EPS_SAFE_16, delta_target=DELTA_16, norm_type="L2",
            hard_reject_mask=hr_r, candidate_grid=cands_f,
            group_ids_risk=inf_risk["gid"][sub_risk], mode="cluster_bonferroni",
            gamma=0.05, min_active_groups=5,
        )
        lam_map[mname] = crc.lambda_hat
        logger.info(
            f"  [16-ch ClusterCRC G=10 K={crc.n_candidates_tested}] {mname:23s} | lam={crc.lambda_hat:.3f} | "
            f"CalibAcc={crc.calib_acc_rate*100:.1f}% | CalibRisk={fmt_risk(crc.calib_cond_risk)} (UCB={crc.calib_ucb_risk*100:.2f}%)"
        )

    # ==========================================================================
    # C. 16-CH BNB vs COMPENSATED UNIFORM GRID BENCHMARK (N=300)
    # ==========================================================================
    ds_test_id = elastic_generate_v2(test_g, group_gains, 200, rng)  # 1,000 test frames (5 indenters x 200)
    inf_id = infer_elastic(ds_test_id)
    idx_b = np.arange(300)
    for sname, res in [
        ("Uniform_Grid_21x21x21_Comp", inv16.solve_uniform_grid(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], delta_z=inf_id["dz"][idx_b], k_bounds=(k_min, k_max), grid_shape=(21, 21, 21))),
        ("Uniform_Grid_31x31x31_Comp", inv16.solve_uniform_grid(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], delta_z=inf_id["dz"][idx_b], k_bounds=(k_min, k_max), grid_shape=(31, 31, 31))),
        ("Adaptive_BnB_16Ch_Passive", inv16.solve_bnb(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], tol_width=0.08)),
        ("Adaptive_BnB_16Ch_Proprio", inv16.solve_bnb(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], delta_z=inf_id["dz"][idx_b], k_bounds=(k_min, k_max), tol_width=0.08)),
    ]:
        ft_b = inf_id["F_true"][idx_b]
        cov = float(((~res.empty) & np.all((ft_b >= res.x_min - 1e-9) & (ft_b <= res.x_max + 1e-9), axis=1)).mean())
        m = evaluate_selective_metrics(ft_b, inf_id["pb18"][idx_b], ~res.empty, eps_safe=EPS_SAFE_16, norm_type="L2")
        bnb_rows.append({
            "benchmark": "Elastic_16Ch_ID_N300", "solver": sname,
            "enclosure_mode": res.enclosure_mode, "n_samples": len(idx_b), "outer_cov": cov,
            "budget_unresolved_rate": float(res.budget_unresolved.mean()),
            "mean_diam_linf": _safe_nanmean(res.diam_linf),
            "mean_diam_l2": _safe_nanmean(res.diam_l2),
            "mean_box_vol": _safe_nanmean(res.volume),
            "mean_nodes": float(np.mean(res.nodes_eval)), "ms_per_frame": res.ms_per_frame,
            "acceptance_rate": m["acceptance_rate"], "cond_risk_display": m["cond_risk_display"],
            "false_cert_count": m["false_cert_count"],
        })
        logger.info(
            f"  [16-ch BnB vs Grid] {sname:26s} | OuterCov={cov*100:.2f}% | Unres={res.budget_unresolved.mean()*100:.1f}% | "
            f"DiamL2={_safe_nanmean(res.diam_l2):.3f}N | Vol={_safe_nanmean(res.volume):.3f} | Nodes={np.mean(res.nodes_eval):7.1f} | {res.ms_per_frame:.3f} ms/f"
        )

    def eval_scenario(suite_name: str, scenario_name: str, inf: dict, pos_matrix_bounds=None, extra_fz_all=None):
        bnb_p = inv16.solve_bnb(inf["A"], inf["b"], inf["Y"], inf["pb18"], pos_matrix_bounds=pos_matrix_bounds, tol_width=0.08)
        bnb_d = inv16.solve_bnb(
            inf["A"], inf["b"], inf["Y"], inf["pb18"],
            delta_z=inf["dz"], k_bounds=(k_min, k_max), pos_matrix_bounds=pos_matrix_bounds,
            extra_fz_bounds_all=extra_fz_all, tol_width=0.08,
        )
        out_p = cpw16_pass.score_and_decide(
            lam_map["Unified_CPW_V2"], r_cert=bnb_p.r_linf, r_cert_l2=bnb_p.r_l2,
            empty_phys=bnb_p.empty, d_min=bnb_p.d_min, s_pr=inf["spr_y"],
        )
        out_d = cpw16_prop.score_and_decide(
            lam_map["Unified_CPW_Proprio_V2"], r_cert=bnb_d.r_linf, r_cert_l2=bnb_d.r_l2,
            empty_phys=bnb_d.empty, d_min=bnb_d.d_min, s_pr=spr_prop_fn(inf),
            extra_valid_mask=inf["dz_valid"],
        )
        spr_prop_v = spr_prop_fn(inf)
        ens_prop_v = ens_prop_fn(inf)

        eval_list = [
            ("Standard_SCP", inf["pb18"], np.ones(len(inf["Y"]), dtype=bool), float("nan"), float("nan"), 0.0, float("nan"), "point_scp"),
            ("Deep_Ensembles_5x", inf["pe18"], np.isfinite(inf["se18"]) & (inf["se18"] <= lam_map["Deep_Ensembles_5x"]), float("nan"), float("nan"), 0.0, float("nan"), "point_ens"),
            ("PR-CP", inf["pb18"], np.isfinite(inf["spr_y"]) & (inf["spr_y"] <= lam_map["PR-CP"]), float("nan"), float("nan"), 0.0, float("nan"), "point_pr"),
            ("Unified_CPW_V2", inf["pb18"], out_p.accepted, _safe_nanmean(bnb_p.diam_l2), _safe_nanmean(bnb_p.volume), bnb_p.ms_per_frame, float(bnb_p.budget_unresolved.mean()), bnb_p.enclosure_mode),
            ("Deep_Ensembles_Proprio", inf["pe19"], inf["dz_valid"] & np.isfinite(ens_prop_v) & (ens_prop_v <= lam_map["Deep_Ensembles_Proprio"]), float("nan"), float("nan"), 0.0, float("nan"), "point_ens_prop"),
            ("PR-CP_Proprio", inf["pb18"], inf["dz_valid"] & np.isfinite(spr_prop_v) & (spr_prop_v <= lam_map["PR-CP_Proprio"]), float("nan"), float("nan"), 0.0, float("nan"), "point_pr_prop"),
            ("Unified_CPW_Proprio_V2", inf["pb18"], out_d.accepted, _safe_nanmean(bnb_d.diam_l2), _safe_nanmean(bnb_d.volume), bnb_d.ms_per_frame, float(bnb_d.budget_unresolved.mean()), bnb_d.enclosure_mode),
        ]
        for mname, yp, acc_m, d_l2, vol, ms_f, unres_r, enc_m in eval_list:
            m = evaluate_selective_metrics(inf["F_true"], yp, acc_m, eps_safe=EPS_SAFE_16, norm_type="L2", group_ids=inf["gid"], n_boot=300)
            outer_cov = float("nan")
            if mname == "Unified_CPW_V2":
                outer_cov = float(((~bnb_p.empty) & np.all((inf["F_true"] >= bnb_p.x_min - 1e-9) & (inf["F_true"] <= bnb_p.x_max + 1e-9), axis=1)).mean())
            elif mname == "Unified_CPW_Proprio_V2":
                outer_cov = float(((~bnb_d.empty) & np.all((inf["F_true"] >= bnb_d.x_min - 1e-9) & (inf["F_true"] <= bnb_d.x_max + 1e-9), axis=1)).mean())
            rob_rows.append({
                "suite": suite_name, "scenario": scenario_name, "method": mname,
                "enclosure_mode": enc_m, "outer_cov": outer_cov, "budget_unresolved_rate": unres_r,
                "mean_diam_l2": d_l2, "mean_box_vol": vol, "ms_per_frame": ms_f, **m,
            })

    # D. Continuous stiffness scaling sweep + Local Delam
    logger.info("[V2.2-Task4.1] Continuous Stiffness Scaling (0-40%) & Local Delam:")
    eval_scenario("Stiffness_Sweep", "ID_Nominal_0pct", inf_id)
    for drop_pct in (10, 20, 30, 40):
        ds_sc = elastic_generate_v2(test_g, group_gains, 200, rng, scale_factor=1.0 - drop_pct / 100.0)
        eval_scenario("Stiffness_Sweep", f"UniformScale_{drop_pct}pct", infer_elastic(ds_sc))
    ds_delam = elastic_generate_v2(test_g, group_gains, 200, rng, fault_mode="Fault_Delam")
    eval_scenario("Stiffness_Sweep", "Local_Delam_Quad", infer_elastic(ds_delam))

    # E. Depth perturbation sensitivity
    logger.info("[V2.2-Task4.2] Depth Perturbation Sensitivity:")
    ds_sc30 = elastic_generate_v2(test_g, group_gains, 200, rng, scale_factor=0.70)
    for base_tag, base_ds in [("ID", ds_test_id), ("Scale30", ds_sc30)]:
        for sig in (0.08, 0.15):
            dz_n = np.maximum(0.02, base_ds["F_true"][:, 2] / base_ds["k_eff_true"] + rng.normal(0.0, sig, len(base_ds["F_true"])))
            eval_scenario("Depth_Perturbation", f"{base_tag}_Noise_{sig:.2f}mm", infer_elastic(base_ds, dz_override=dz_n))
        for bias in (0.15, -0.15):
            dz_b = np.maximum(0.02, base_ds["F_true"][:, 2] / base_ds["k_eff_true"] + bias + rng.normal(0.0, DEPTH_NOISE_STD, len(base_ds["F_true"])))
            eval_scenario("Depth_Perturbation", f"{base_tag}_Bias_{bias:+.2f}mm", infer_elastic(base_ds, dz_override=dz_b))
        dz_nan = base_ds["delta_z"].copy(); dz_nan[::5] = np.nan
        eval_scenario("Depth_Perturbation", f"{base_tag}_NaN_20pct", infer_elastic(base_ds, dz_override=dz_nan))
        eval_scenario("Depth_Perturbation", f"{base_tag}_StuckZero", infer_elastic(base_ds, dz_override=np.zeros_like(base_ds["delta_z"])))

    # F. R01-Fixed Latent Contact Position p=(u,v) via Joint Matrix-Interval Enclosure (5x5 stencil + FD inflation)
    logger.info("[V2.2-Task4.3] R01 Joint Force x Position Matrix-Interval Ablation (dp = 0, 0.5, 1.0, 2.0 mm):")
    for dp in (0.0, 0.5, 1.0, 2.0):
        uv_noisy = np.clip(ds_test_id["UV"] + rng.uniform(-dp, dp, size=ds_test_id["UV"].shape), -4.5, 4.5).astype(np.float32)
        inf_p = infer_elastic(ds_test_id, uv_override=uv_noisy)
        pmb = compute_position_matrix_bounds(g_fwd, uv_noisy, delta_p=dp, device=device, grid_k=5) if dp > 0.0 else None
        eval_scenario("Latent_Position_p", f"ID_dp_{dp:.1f}mm", inf_p, pos_matrix_bounds=pmb)

    # G. Calib_Fit-calibrated Active Probing (+0.15 mm) + Disjoint Calib_Risk Cluster CRC
    logger.info("[V2.2-Task4.4] Calib_Fit Active Probing (+0.15 mm) + Calib_Risk Cluster CRC:")
    d_cmd = 0.15

    def _run_probe_estimator(ds_in: dict, inf_in: dict, sf: float, fmode: str):
        F_probe = ds_in["F_true"].astype(np.float64).copy()
        F_probe[:, 2] += ds_in["k_eff_true"] * d_cmd
        gg_in = np.array([group_gains[g] for g in ds_in["group_id"]], dtype=np.float64)
        y_probe, _, _ = elastic_forward_v2(F_probe, ds_in["UV"].astype(np.float64), gg_in, rng, fault_mode=fmode, scale_factor=sf)
        dy_obs = y_probe.astype(np.float64) - inf_in["Y"]
        az = inf_in["A"][:, :, 2]
        az_norm2 = np.sum(az * az, axis=1) + 1e-6
        k_probe_est = (np.sum(az * dy_obs, axis=1) / az_norm2) / d_cmd
        sigma_k = (np.sqrt(2.0) * NOISE_STD) / (np.sqrt(az_norm2) * d_cmd)
        return k_probe_est, sigma_k

    k_probe_fit, sig_k_fit = _run_probe_estimator(ds_cfit, inf_fit, sf=1.0, fmode="none")
    zk_fit = np.abs(k_probe_fit - k_nom) / (sig_k_fit + 1e-6)
    zfz_fit = np.abs(inf_fit["F_true"][:, 2] - k_probe_fit * inf_fit["dz"]) / (sig_k_fit * inf_fit["dz"] + 0.05)
    q_zk_cal = float(np.percentile(zk_fit, 97.5))
    q_zfz_cal = float(np.percentile(zfz_fit, 97.5))
    med_hw_fit = float(np.median(q_zfz_cal * (sig_k_fit * inf_fit["dz"] + 0.05)))
    probe_meta = {
        "d_cmd_mm": float(d_cmd), "calib_fit_n": int(len(k_probe_fit)),
        "calib_fit_k_probe_mean": float(np.mean(k_probe_fit)),
        "calib_fit_k_probe_std": float(np.std(k_probe_fit)),
        "calib_fit_sigma_k_median": float(np.median(sig_k_fit)),
        "calib_fit_q_zk_97p5": q_zk_cal, "calib_fit_q_zfz_97p5": q_zfz_cal,
        "calib_fit_median_fz_halfwidth_N": med_hw_fit,
    }

    def _build_probe_fz(ds_in: dict, inf_in: dict, sf: float, fmode: str):
        kp, sk = _run_probe_estimator(ds_in, inf_in, sf=sf, fmode=fmode)
        pv = np.abs(kp - k_nom) <= q_zk_cal * (sk + 1e-6)
        hw = q_zfz_cal * (sk * inf_in["dz"] + 0.05)
        efz = np.empty((len(ds_in["Y_sensor"]), 2), dtype=np.float64)
        efz[:, 0] = np.where(pv, kp * inf_in["dz"] - hw, np.inf)
        efz[:, 1] = np.where(pv, kp * inf_in["dz"] + hw, -np.inf)
        return efz

    efz_fit = _build_probe_fz(ds_cfit, inf_fit, sf=1.0, fmode="none")
    bnb_fit_ap = inv16.solve_bnb(
        inf_fit["A"][sub_fit], inf_fit["b"][sub_fit], inf_fit["Y"][sub_fit], inf_fit["pb18"][sub_fit],
        delta_z=inf_fit["dz"][sub_fit], k_bounds=(k_min, k_max), extra_fz_bounds_all=efz_fit[sub_fit], tol_width=0.08,
    )
    sc_fit_ap = cpw16_prop.score_and_decide(
        1e9, r_cert=bnb_fit_ap.r_linf, r_cert_l2=bnb_fit_ap.r_l2,
        empty_phys=bnb_fit_ap.empty, d_min=bnb_fit_ap.d_min, s_pr=spr_prop_fn(inf_fit)[sub_fit],
    ).rank_score
    cands_ap = build_candidate_grid_from_fit(sc_fit_ap, hard_reject_fit=bnb_fit_ap.empty, n_grid=20)

    efz_risk = _build_probe_fz(ds_crisk, inf_risk, sf=1.0, fmode="none")
    bnb_risk_ap = inv16.solve_bnb(
        inf_risk["A"][sub_risk], inf_risk["b"][sub_risk], inf_risk["Y"][sub_risk], inf_risk["pb18"][sub_risk],
        delta_z=inf_risk["dz"][sub_risk], k_bounds=(k_min, k_max), extra_fz_bounds_all=efz_risk[sub_risk], tol_width=0.08,
    )
    sc_risk_ap = cpw16_prop.score_and_decide(
        1e9, r_cert=bnb_risk_ap.r_linf, r_cert_l2=bnb_risk_ap.r_l2,
        empty_phys=bnb_risk_ap.empty, d_min=bnb_risk_ap.d_min, s_pr=spr_prop_fn(inf_risk)[sub_risk],
    ).rank_score
    crc_ap = calibrate_selective_crc(
        sc_risk_ap, inf_risk["F_true"][sub_risk], inf_risk["pb18"][sub_risk],
        eps_safe=EPS_SAFE_16, delta_target=DELTA_16, norm_type="L2",
        hard_reject_mask=bnb_risk_ap.empty, candidate_grid=cands_ap,
        group_ids_risk=inf_risk["gid"][sub_risk], mode="cluster_bonferroni",
        gamma=0.05, min_active_groups=5,
    )
    lam_probe_risk = crc_ap.lambda_hat
    probe_meta["calib_risk_lam_after_probe"] = float(lam_probe_risk)
    probe_meta["calib_risk_acc_after_probe"] = float(crc_ap.calib_acc_rate)
    logger.info(
        f"  [Calib_Fit Probe] med Fz hw={med_hw_fit:.3f}N | [Calib_Risk ClusterCRC] lam={lam_probe_risk:.3f}, "
        f"Acc={crc_ap.calib_acc_rate*100:.1f}%, UCB={crc_ap.calib_ucb_risk*100:.2f}%"
    )

    for tag, ds_ap, sf, fmode in [
        ("ID_Nominal", ds_test_id, 1.0, "none"),
        ("UniformScale_20pct", elastic_generate_v2(test_g, group_gains, 200, rng, scale_factor=0.80), 0.80, "none"),
        ("Fault_EdgeSat", elastic_generate_v2(test_g, group_gains, 200, rng, fault_mode="Fault_EdgeSat"), 1.0, "Fault_EdgeSat"),
    ]:
        inf_ap = infer_elastic(ds_ap)
        extra_fz = _build_probe_fz(ds_ap, inf_ap, sf=sf, fmode=fmode)
        eval_scenario("Active_Probing", f"{tag}_BeforeProbe", inf_ap)
        old_lam = lam_map["Unified_CPW_Proprio_V2"]
        lam_map["Unified_CPW_Proprio_V2"] = lam_probe_risk
        eval_scenario("Active_Probing", f"{tag}_AfterProbe_CalibFit", inf_ap, extra_fz_all=extra_fz)
        lam_map["Unified_CPW_Proprio_V2"] = old_lam

    return bnb_rows, rob_rows, probe_meta


def main() -> None:
    t_all = time.perf_counter()
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "runs" / "v2_working"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "v2_study.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"=== PhysCert A-V2.2 (R2 Audit Fixed) Benchmark Suite on {device} ===")

    biotac_rows = run_biotac_selective_crc_r2(root, device, logger)
    bnb_rows, rob_rows, probe_meta = run_bnb_and_elastic_v2_2(root, device, logger)

    pd.DataFrame(bnb_rows).to_csv(out_dir / "v2_bnb_vs_grid.csv", index=False)
    pd.DataFrame(biotac_rows).to_csv(out_dir / "v2_biotac_selective_crc.csv", index=False)
    pd.DataFrame(rob_rows).to_csv(out_dir / "v2_elastic_robustness.csv", index=False)

    summary = {
        "version": "PhysCert_A_V2.2_R2Fixed",
        "r2_fixes_applied": ["R01", "R02", "R03", "R04", "R06", "R07", "R08", "Q01"],
        "bnb_rows": len(bnb_rows),
        "biotac_crc_rows": len(biotac_rows),
        "elastic_robustness_rows": len(rob_rows),
        "active_probe_calib_fit": probe_meta,
        "total_sec": float(time.perf_counter() - t_all),
        "v1_frozen_untouched": True,
    }
    with open(out_dir / "v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved all V2.2 artifacts to {out_dir} in {time.perf_counter() - t_all:.2f}s.")


if __name__ == "__main__":
    main()
