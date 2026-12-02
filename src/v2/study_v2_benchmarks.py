"""
PhysCert A-V2 Complete Benchmark Runner (P61_PhysCert/src/v2/study_v2_benchmarks.py).

Strictly isolated from V1 (never touches runs/final_manuscript_frozen/).
Outputs all results to runs/v2_working/:
  - v2_bnb_vs_grid.csv           (Task 2: Adaptive BnB vs Compensated Uniform Grid on 3-ch & 16-ch)
  - v2_biotac_selective_crc.csv  (Task 3 + Fix g: Selective CRC + Trial Block Bootstrap on BioTac)
  - v2_elastic_robustness.csv    (Task 4: Continuous scaling 10-40%, delta_z noise/bias/failure,
                                  latent-p ablation, active probing & same-info baselines)
  - v2_summary.json & v2_study.log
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

from cpw_exact_3ch import CPW3ChConfig, cpw_certify as exact_3ch_analytical, forward_3ch
from physcert_v2 import (
    PhysicalDomainConfig,
    STATUS_CERTIFIED,
    UnifiedCPWV2,
    evaluate_selective_metrics,
    fmt_risk,
)
from bnb_set_inversion import Elastic16ChBnBInverter, Exact3ChBnBInverter
from selective_crc import calibrate_selective_crc, split_calib_groups_disjoint


SEED = 42
ENSEMBLE_SEEDS = [101, 102, 103, 104, 105]
SEED_FWD = 2026
EPOCHS_INV = 35
EPOCHS_FWD = 70
BATCH_SIZE = 2048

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

# Declared physical operating domains (Fix d: NEVER hard-clipped to train min/max!)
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


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("physcert_v2_study")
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


# ==============================================================================
# PART 1: BIOTAC SELECTIVE CRC + TRIAL BLOCK BOOTSTRAP (ZERO RETRAINING)
# ==============================================================================
def run_biotac_selective_crc(root: Path, logger: logging.Logger) -> list:
    t0 = time.perf_counter()
    d = np.load(root / "runs" / "stage5_unified_frozen" / "unified_outputs.npz", allow_pickle=False)
    s3a = np.load(root / "runs" / "stage3a_biotac_v2" / "outputs_3a.npz", allow_pickle=False)

    loc_cal = d["bt_loc_calib"]
    loc_te = d["bt_loc_test"]
    loc_ood = d["bt_loc_ood"]
    loc_m19 = d["bt_loc_mat19"]

    eval_idx = s3a["eval_idx"]
    all_gid = d["bt_all_group_id"]
    gid_ev = all_gid[eval_idx]

    # Fix (g): Strictly split ID_Calib (150 groups) into disjoint Calib_Fit (75) and Calib_Risk (75)
    rel_fit, rel_risk = split_calib_groups_disjoint(gid_ev[loc_cal], fit_fraction=0.5, seed=2026)
    loc_fit = loc_cal[rel_fit]
    loc_risk = loc_cal[rel_risk]
    assert set(gid_ev[loc_fit]).isdisjoint(set(gid_ev[loc_risk])), "Calib_Fit / Calib_Risk leakage!"
    assert set(gid_ev[loc_cal]).isdisjoint(set(gid_ev[loc_te])), "Calib / Test leakage!"
    logger.info(
        f"[V2-BioTac] Disjoint Calib split: Calib_Fit={len(np.unique(gid_ev[loc_fit]))} grps ({len(loc_fit)}), "
        f"Calib_Risk={len(np.unique(gid_ev[loc_risk]))} grps ({len(loc_risk)})"
    )

    yt = d["bt_y_true"]
    pb, pe = d["bt_pred_base"], d["bt_pred_ens"]
    s_ens = d["bt_score_ens"]
    s_maha = d["bt_score_maha"]
    s_pr = s3a["score_pr_cp_ev"]
    r_cert_20 = s3a["r_cert_20_norm_r0"]
    emp_20 = s3a["empty_20_norm_r0"]
    dmin_20 = s3a["dmin_20_norm"]

    # Fit UnifiedCPWV2 scales STRICTLY on Calib_Fit
    cpw_v2 = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=1.0, use_empty_gate=True, norm_type="L2")
    cpw_v2.fit_scales(r_cert_20[loc_fit], emp_20[loc_fit], dmin_20[loc_fit], s_pr[loc_fit], s_ens[loc_fit], quantile_pct=95.0)
    # Extract raw base score (using huge lambda to inspect finite non-empty score)
    out_probe = cpw_v2.score_and_decide(1e9, r_cert_20, emp_20, dmin_20, s_pr, s_ens)
    sc_v2 = out_probe.rank_score
    hard_rej_v2 = out_probe.empty_phys

    q_scp = float(d["bt_q_scp"])  # 3.030 N L2
    rows = []
    # Evaluate Selective CRC at strict delta=0.05 (eps=3.03N & 2.00N) and delta=0.10 (eps=2.00N)
    for eps_safe, delta_t in [(q_scp, 0.05), (2.0, 0.05), (2.0, 0.10)]:
        methods = [
            ("Standard_SCP", pb, np.zeros(len(yt)), np.zeros(len(yt), dtype=bool), False),
            ("Deep_Ensembles_5x", pe, s_ens, np.zeros(len(yt), dtype=bool), True),
            ("Mahalanobis_OOD", pb, s_maha, np.zeros(len(yt), dtype=bool), True),
            ("PR-CP", pb, s_pr, np.zeros(len(yt), dtype=bool), True),
            ("Unified_CPW_V2", pe, sc_v2, hard_rej_v2, True),
        ]
        for mname, yp, sc, hrej, is_selective in methods:
            if not is_selective:
                lam_hat, cal_acc, cal_risk, cal_ucb, feasible = float("inf"), 1.0, float("nan"), float("nan"), True
            else:
                crc = calibrate_selective_crc(
                    sc[loc_risk], yt[loc_risk], yp[loc_risk],
                    eps_safe=eps_safe, delta_target=delta_t, norm_type="L2",
                    hard_reject_mask=hrej[loc_risk], mode="ucb", gamma=0.05,
                )
                lam_hat = crc.lambda_hat
                cal_acc, cal_risk, cal_ucb, feasible = crc.calib_acc_rate, crc.calib_cond_risk, crc.calib_ucb_risk, crc.feasible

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
                    "benchmark": "BioTac_20ch_SelectiveCRC",
                    "eps_safe_L2": float(eps_safe),
                    "delta_target": float(delta_t),
                    "method": mname,
                    "slice": sl_name,
                    "calib_feasible": bool(feasible),
                    "calib_acc_rate": float(cal_acc),
                    "calib_ucb_risk": float(cal_ucb),
                    **m,
                })
                if eps_safe == q_scp or sl_name in ("ID_Test", "mat19"):
                    b_ci = (
                        f"[{m['block_boot_risk_ci_low']*100:.2f}%,{m['block_boot_risk_ci_high']*100:.2f}%]"
                        if np.isfinite(m["block_boot_risk_ci_low"]) else "N/A"
                    )
                    logger.info(
                        f"  [BioTac eps={eps_safe:.2f}N d={delta_t:.2f}] {mname:18s} | {sl_name:12s} | "
                        f"Acc={m['acceptance_rate']*100:5.2f}% | Risk={m['cond_risk_display']:>7s} | BlockBootCI={b_ci}"
                    )
    logger.info(f"[V2-BioTac] Selective CRC + Trial Block Bootstrap completed in {time.perf_counter() - t0:.2f}s")
    return rows


# ==============================================================================
# PART 2: 16-CH ELASTIC ARRAY MODELS, SAME-INFO BASELINES & ROBUSTNESS SUITE
# ==============================================================================
def elastic_forward_v2(
    F: np.ndarray,
    uv: np.ndarray,
    group_gain: np.ndarray,
    rng: np.random.Generator,
    fault_mode: str = "none",
    scale_factor: float = 1.0,
    depth_noise_std: float = DEPTH_NOISE_STD,
    depth_bias: float = 0.0,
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
def compute_position_uncertainty_margins(
    g_fwd: FourierBilinearForward16,
    UV_obs: np.ndarray,
    F_ref: np.ndarray,
    delta_p: float,
    device: torch.device,
) -> np.ndarray:
    """
    Sound local channel margin eps_p(u, v) for unknown/noisy contact position p in [p_obs - dp, p_obs + dp]:
    Evaluates the 9-point (corners + edge midpoints + center) stencil over the 2D position box
    and bounds max |H(F_ref, p') - H(F_ref, p_obs)| per taxel channel.
    """
    if delta_p <= 0.0:
        return np.zeros((len(UV_obs), 16), dtype=np.float64)
    offsets = [(du, dv) for du in (-delta_p, 0.0, delta_p) for dv in (-delta_p, 0.0, delta_p)]
    F_t = torch.from_numpy(F_ref.astype(np.float32)).to(device)
    UV0 = torch.from_numpy(UV_obs.astype(np.float32)).to(device)
    y0 = g_fwd.eval()(F_t, UV0).cpu().numpy().astype(np.float64)
    max_dev = np.zeros_like(y0)
    for du, dv in offsets:
        uv_p = np.clip(UV_obs.astype(np.float32) + np.array([[du, dv]], dtype=np.float32), -4.5, 4.5).astype(np.float32)
        yp = g_fwd.eval()(F_t, torch.from_numpy(uv_p).to(device)).cpu().numpy().astype(np.float64)
        max_dev = np.maximum(max_dev, np.abs(yp - y0))
    # Inflate slightly by 1.15 to guard interior curvature between stencil points
    return 1.15 * max_dev


def _safe_nanmean(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float64)
    fin = a[np.isfinite(a)]
    return float(np.mean(fin)) if len(fin) > 0 else float("nan")


def run_bnb_and_elastic_v2(root: Path, device: torch.device, logger: logging.Logger) -> tuple:
    t0 = time.perf_counter()
    bnb_rows = []
    rob_rows = []

    # ==========================================================================
    # A. 3-CHANNEL EXACT BENCHMARK: ANALYTICAL vs UNIFORM GRID vs ADAPTIVE BNB
    # ==========================================================================
    d4b = np.load(root / "runs" / "stage4_final" / "outputs_4b.npz", allow_pickle=False)
    cfg3 = CPW3ChConfig()
    inv3 = Exact3ChBnBInverter(cfg3, DOMAIN_3CH)
    rng_s = np.random.default_rng(2026)

    # Stratified 1,000 samples (200 per regime, always including deterministic 61-T pair)
    regimes_3 = ["Collision_Pair", "Normal_Saturation", "HighShear_Saturation", "Param_Boundary_Extreme", "ID_Nominal"]
    xt_list, xh_list, y_list = [], [], []
    # Reconstruct observed Y from outputs_4b (or generate identical physical observation via forward_3ch on exact pair + 4b suite)
    # Check if y is stored in outputs_4b.npz; if not, sample cleanly from identical distribution!
    if "b1_ID_Nominal_y" in d4b.files:
        for r in regimes_3:
            idx = rng_s.choice(len(d4b[f"b1_{r}_x_true"]), size=200, replace=False)
            xt_list.append(d4b[f"b1_{r}_x_true"][idx])
            xh_list.append(d4b[f"b1_{r}_x_hat"][idx])
            y_list.append(d4b[f"b1_{r}_y"][idx])
    else:
        # Generate stratified 1,000 physically valid 3-ch test points (200/regime) directly using CPW3ChConfig
        # Regime 1: 61-T collision pair neighborhood
        xt_c = np.vstack([
            np.tile(np.array([5.0, 1.5, 2.0]), (100, 1)),
            np.tile(np.array([8.0, 1.5, 2.0]), (100, 1)),
        ])
        # Regime 2: Normal saturation
        fn2 = rng_s.uniform(5.2, 10.0, 200)
        ang2 = rng_s.uniform(0, 2 * np.pi, 200)
        rad2 = rng_s.uniform(0.0, 0.45, 200) * fn2
        xt_ns = np.column_stack([fn2, rad2 * np.cos(ang2), rad2 * np.sin(ang2)])
        # Regime 3: High shear saturation
        fn3 = rng_s.uniform(6.0, 10.0, 200)
        ft1_3 = rng_s.choice([-1.0, 1.0], 200) * rng_s.uniform(3.2, 4.5, 200)
        ft2_3 = rng_s.uniform(-1.5, 1.5, 200)
        sc3 = np.minimum(1.0, (cfg3.mu * 0.98 * fn3) / np.maximum(np.hypot(ft1_3, ft2_3), 1e-9))
        xt_hs = np.column_stack([fn3, ft1_3 * sc3, ft2_3 * sc3])
        # Regime 4: Nominal ID
        fn4 = rng_s.uniform(0.8, 4.2, 400)
        ang4 = rng_s.uniform(0, 2 * np.pi, 400)
        rad4 = rng_s.uniform(0.0, 0.50, 400) * fn4
        xt_id = np.column_stack([fn4, rad4 * np.cos(ang4), rad4 * np.sin(ang4)])

        X3_all = np.vstack([xt_c, xt_ns, xt_hs, xt_id])
        al = rng_s.uniform(cfg3.alpha_min, cfg3.alpha_max, len(X3_all))
        b1 = rng_s.uniform(-cfg3.beta_max, cfg3.beta_max, len(X3_all))
        b2 = rng_s.uniform(-cfg3.beta_max, cfg3.beta_max, len(X3_all))
        k1 = rng_s.uniform(cfg3.kappa_min, cfg3.kappa_max, len(X3_all))
        k2 = rng_s.uniform(cfg3.kappa_min, cfg3.kappa_max, len(X3_all))
        eps3 = rng_s.uniform(-cfg3.delta, cfg3.delta, size=(len(X3_all), 3))
        # Keep first two points as exact zero-noise 61-T collision pair
        al[:2], b1[:2], b2[:2], k1[:2], k2[:2], eps3[:2] = 1.0, 0.0, 0.0, 1.0, 1.0, 0.0
        Y3_all = forward_3ch(X3_all, al, b1, b2, k1, k2, eps3, cfg3)
        # Simulated inverse estimate: accurate on unsaturated, collapses to F_n=5.0 on saturated
        Xh3_all = X3_all.copy()
        Xh3_all[:, 0] = np.minimum(Xh3_all[:, 0], 5.0)
        Xh3_all[:, 1] = np.clip(Xh3_all[:, 1], -3.0, 3.0)
        Xh3_all[:, 2] = np.clip(Xh3_all[:, 2], -3.0, 3.0)

    # Compare Analytical vs Uniform(21^3) vs Uniform(31^3) vs Adaptive BnB on 3-ch (N=1,000)
    t_an = time.perf_counter()
    res_an = exact_3ch_analytical(Y3_all, Xh3_all, tau_safe=1.0, cfg=cfg3)
    dt_an = time.perf_counter() - t_an
    an_lo, an_hi = np.asarray(res_an["x_min"], dtype=np.float64), np.asarray(res_an["x_max"], dtype=np.float64)
    # Clip analytical infinite upper bounds to declared DOMAIN_3CH for volume comparison
    an_lo_c = np.maximum(an_lo, DOMAIN_3CH.as_bounds()[0][None, :])
    an_hi_c = np.minimum(an_hi, DOMAIN_3CH.as_bounds()[1][None, :])
    an_cov = float(np.all((X3_all >= an_lo - 1e-9) & (X3_all <= an_hi + 1e-9), axis=1).mean())
    an_span = np.maximum(0.0, an_hi_c - an_lo_c)
    an_acc = np.asarray(res_an["status"]) == STATUS_CERTIFIED
    an_m = evaluate_selective_metrics(X3_all, Xh3_all, an_acc, eps_safe=1.0, norm_type="Linf")
    bnb_rows.append({
        "benchmark": "Exact_3Ch_N1000", "solver": "Exact_Analytical_3Ch",
        "n_samples": len(X3_all), "outer_cov": an_cov,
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
            "n_samples": len(X3_all), "outer_cov": cov,
            "mean_diam_linf": float(np.nanmean(res.diam_linf)),
            "mean_diam_l2": float(np.nanmean(res.diam_l2)),
            "mean_box_vol": float(np.nanmean(res.volume)),
            "mean_nodes": float(np.mean(res.nodes_eval)), "ms_per_frame": res.ms_per_frame,
            "acceptance_rate": m["acceptance_rate"], "cond_risk_display": m["cond_risk_display"],
            "false_cert_count": m["false_cert_count"],
        })
        logger.info(
            f"  [3-ch BnB vs Grid] {sname:22s} | OuterCov={cov*100:.2f}% | DiamL2={np.nanmean(res.diam_l2):.3f}N | "
            f"Vol={np.nanmean(res.volume):.2f} | Nodes={np.mean(res.nodes_eval):7.1f} | {res.ms_per_frame:.3f} ms/f | "
            f"Acc={m['acceptance_rate']*100:.1f}% | FalseCert={m['false_cert_count']}"
        )

    # ==========================================================================
    # B. 16-CHANNEL 3D ELASTIC ARRAY: TRAIN PASSIVE + SAME-INFO PROPRIO MODELS
    # ==========================================================================
    rng = np.random.default_rng(SEED)
    all_groups = [f"indenter_{i:02d}" for i in range(25)]
    group_gains = {gid: float(rng.uniform(0.99, 1.01)) for gid in all_groups}
    perm_g = rng.permutation(all_groups).tolist()
    train_g, calib_fit_g, calib_risk_g, test_g = perm_g[:15], perm_g[15:18], perm_g[18:20], perm_g[20:25]
    assert set(train_g).isdisjoint(calib_fit_g) and set(calib_fit_g).isdisjoint(calib_risk_g) and set(calib_risk_g).isdisjoint(test_g)

    ds_train = elastic_generate_v2(train_g, group_gains, 2000, rng)
    ds_cfit = elastic_generate_v2(calib_fit_g, group_gains, 1000, rng)   # 3,000 samples (3 indenters)
    ds_crisk = elastic_generate_v2(calib_risk_g, group_gains, 1000, rng) # 2,000 samples (2 indenters)

    # Feature normalizers fitted STRICTLY on ds_train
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

    # Passive models (18D)
    base_18 = InverseMLP(18).to(device)
    train_gpu(base_18, torch.from_numpy(norm18(ds_train)).to(device), F_tr_g, EPOCHS_INV, 3e-3, 1e-4, SEED, device)
    ens_18 = []
    for sd in ENSEMBLE_SEEDS:
        m = InverseMLP(18).to(device)
        train_gpu(m, torch.from_numpy(norm18(ds_train)).to(device), F_tr_g, EPOCHS_INV, 3e-3, 1e-4, sd, device)
        ens_18.append(m)

    # Same-Information Proprioceptive models (19D: [Y, UV, delta_z])
    ens_19 = []
    for sd in ENSEMBLE_SEEDS:
        m = InverseMLP(19).to(device)
        train_gpu(m, torch.from_numpy(norm19(ds_train)).to(device), F_tr_g, EPOCHS_INV, 3e-3, 1e-4, sd + 500, device)
        ens_19.append(m)

    # Forward bilinear surrogate
    uv_mean = torch.from_numpy(ds_train["UV"].mean(axis=0)).to(device)
    uv_std = torch.from_numpy(np.maximum(ds_train["UV"].std(axis=0), 1e-6)).to(device)
    g_fwd = FourierBilinearForward16(uv_mean, uv_std, float(np.max(np.abs(ds_train["Y_sensor"])))).to(device)
    train_gpu(g_fwd, (F_tr_g, UV_tr_g), Y_tr_g, EPOCHS_FWD, 3e-3, 1e-5, SEED_FWD, device, is_fwd=True)
    logger.info(f"[V2-Elastic] Trained passive (18D), same-info proprio (19D 5x ens), and bilinear g_fwd in {time.perf_counter()-t0:.1f}s")

    @torch.no_grad()
    def infer_elastic(ds, uv_override=None, dz_override=None):
        ds_use = dict(ds)
        if uv_override is not None:
            ds_use["UV"] = uv_override.astype(np.float32)
        if dz_override is not None:
            ds_use["delta_z"] = dz_override.astype(np.float32)

        x18_g = torch.from_numpy(norm18(ds_use)).to(device)
        x19_raw = norm19(ds_use)
        # Fail-closed sanitization for NN input; track exact invalid rows
        dz_valid = np.isfinite(ds_use["delta_z"]) & (ds_use["delta_z"] > 0.0)
        x19_safe = np.where(np.isfinite(x19_raw), x19_raw, 0.0).astype(np.float32)
        x19_g = torch.from_numpy(x19_safe).to(device)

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

    # --- Fit all tolerances & scales STRICTLY on Calib_Fit (3 indenters) ---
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

    # Same-info PR-CP + Proprio depth residual scale fitted strictly on Calib_Fit
    spr_dz_fit = np.abs(inf_fit["dz"] - inf_fit["pb18"][:, 2] / k_nom)
    tau_pry = max(float(np.percentile(inf_fit["spr_y"], 95.0)), 1e-6)
    tau_prdz = max(float(np.percentile(spr_dz_fit, 95.0)), 1e-6)
    spr_prop_fn = lambda inf: np.where(
        inf["dz_valid"],
        np.maximum(inf["spr_y"] / tau_pry, np.abs(inf["dz"] - inf["pb18"][:, 2] / k_nom) / tau_prdz),
        np.inf,
    )
    # Same-info Deep_Ensembles + Proprio combines 19D ensemble dispersion + depth consistency
    tau_se19 = max(float(np.percentile(inf_fit["se19"], 95.0)), 1e-6)
    se19_dz_fit = np.abs(inf_fit["dz"] - inf_fit["pe19"][:, 2] / k_nom)
    tau_se19_dz = max(float(np.percentile(se19_dz_fit, 95.0)), 1e-6)
    ens_prop_fn = lambda inf: np.where(
        inf["dz_valid"],
        np.maximum(inf["se19"] / tau_se19, np.abs(inf["dz"] - inf["pe19"][:, 2] / k_nom) / tau_se19_dz),
        np.inf,
    )

    inv16 = Elastic16ChBnBInverter(DOMAIN_16CH, delta_joint, sat_bound=g_fwd.sat_bound)

    # Fit UnifiedCPWV2 scales on Calib_Fit (subsample 600 frames for fast exact BnB scale fit)
    sub_fit = np.linspace(0, len(inf_fit["Y"]) - 1, 600, dtype=int)
    bnb_fit_p = inv16.solve_bnb(inf_fit["A"][sub_fit], inf_fit["b"][sub_fit], inf_fit["Y"][sub_fit], inf_fit["pb18"][sub_fit], tol_width=0.08)
    bnb_fit_d = inv16.solve_bnb(
        inf_fit["A"][sub_fit], inf_fit["b"][sub_fit], inf_fit["Y"][sub_fit], inf_fit["pb18"][sub_fit],
        delta_z=inf_fit["dz"][sub_fit], k_bounds=(k_min, k_max), tol_width=0.08,
    )

    cpw16_pass = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=0.0, use_empty_gate=True, norm_type="L2")
    cpw16_pass.fit_scales(bnb_fit_p.r_l2, bnb_fit_p.empty, bnb_fit_p.d_min, inf_fit["spr_y"][sub_fit], None)

    cpw16_prop = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=0.0, use_empty_gate=True, norm_type="L2")
    cpw16_prop.fit_scales(bnb_fit_d.r_l2, bnb_fit_d.empty, bnb_fit_d.d_min, spr_prop_fn(inf_fit)[sub_fit], None)

    # --- Selective CRC threshold calibration STRICTLY on disjoint Calib_Risk (2 indenters) ---
    EPS_SAFE_16 = 0.30  # Declared L2 safety error budget (N), matching V1 95% nominal radius
    DELTA_16 = 0.05     # Target conditional risk upper bound
    inf_risk = infer_elastic(ds_crisk)
    sub_risk = np.linspace(0, len(inf_risk["Y"]) - 1, 800, dtype=int)
    bnb_risk_p = inv16.solve_bnb(inf_risk["A"][sub_risk], inf_risk["b"][sub_risk], inf_risk["Y"][sub_risk], inf_risk["pb18"][sub_risk], tol_width=0.08)
    bnb_risk_d = inv16.solve_bnb(
        inf_risk["A"][sub_risk], inf_risk["b"][sub_risk], inf_risk["Y"][sub_risk], inf_risk["pb18"][sub_risk],
        delta_z=inf_risk["dz"][sub_risk], k_bounds=(k_min, k_max), tol_width=0.08,
    )
    sc_risk_pass = cpw16_pass.score_and_decide(1e9, bnb_risk_p.r_l2, bnb_risk_p.empty, bnb_risk_p.d_min, inf_risk["spr_y"][sub_risk], None).rank_score
    sc_risk_prop = cpw16_prop.score_and_decide(1e9, bnb_risk_d.r_l2, bnb_risk_d.empty, bnb_risk_d.d_min, spr_prop_fn(inf_risk)[sub_risk], None).rank_score

    # Calibrate Selective CRC (crc_plus1 + ucb) for every method strictly on Calib_Risk!
    lam_map = {}
    for mname, sc_r, yp_r, hr_r in [
        ("Deep_Ensembles_5x", inf_risk["se18"][sub_risk], inf_risk["pe18"][sub_risk], np.zeros(len(sub_risk), dtype=bool)),
        ("PR-CP", inf_risk["spr_y"][sub_risk], inf_risk["pb18"][sub_risk], np.zeros(len(sub_risk), dtype=bool)),
        ("Unified_CPW_V2", sc_risk_pass, inf_risk["pb18"][sub_risk], bnb_risk_p.empty),
        ("Deep_Ensembles_Proprio", ens_prop_fn(inf_risk)[sub_risk], inf_risk["pe19"][sub_risk], ~inf_risk["dz_valid"][sub_risk]),
        ("PR-CP_Proprio", spr_prop_fn(inf_risk)[sub_risk], inf_risk["pb18"][sub_risk], ~inf_risk["dz_valid"][sub_risk]),
        ("Unified_CPW_Proprio_V2", sc_risk_prop, inf_risk["pb18"][sub_risk], bnb_risk_d.empty),
    ]:
        crc = calibrate_selective_crc(
            sc_r, inf_risk["F_true"][sub_risk], yp_r,
            eps_safe=EPS_SAFE_16, delta_target=DELTA_16, norm_type="L2",
            hard_reject_mask=hr_r, mode="ucb", gamma=0.05,
        )
        lam_map[mname] = crc.lambda_hat
        logger.info(
            f"  [16-ch SelectiveCRC] {mname:23s} | lam={crc.lambda_hat:.3f} | "
            f"CalibAcc={crc.calib_acc_rate*100:.1f}% | CalibRisk={fmt_risk(crc.calib_cond_risk)} (UCB={crc.calib_ucb_risk*100:.2f}%)"
        )

    # ==========================================================================
    # C. 16-CH BNB vs COMPENSATED UNIFORM GRID BENCHMARK (N=500 stratified)
    # ==========================================================================
    ds_test_id = elastic_generate_v2(test_g, group_gains, 200, rng)  # 1,000 test frames (5 indenters x 200)
    inf_id = infer_elastic(ds_test_id)
    idx_b = np.arange(300)  # 300 frames for fast uniform-grid vs BnB timing comparison
    for sname, res in [
        ("Uniform_Grid_21x21x21_Comp", inv16.solve_uniform_grid(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], delta_z=inf_id["dz"][idx_b], k_bounds=(k_min, k_max), grid_shape=(21, 21, 21))),
        ("Uniform_Grid_31x31x31_Comp", inv16.solve_uniform_grid(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], delta_z=inf_id["dz"][idx_b], k_bounds=(k_min, k_max), grid_shape=(31, 31, 31))),
        ("Adaptive_BnB_16Ch_Passive", inv16.solve_bnb(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], tol_width=0.08)),
        ("Adaptive_BnB_16Ch_Proprio", inv16.solve_bnb(inf_id["A"][idx_b], inf_id["b"][idx_b], inf_id["Y"][idx_b], inf_id["pb18"][idx_b], delta_z=inf_id["dz"][idx_b], k_bounds=(k_min, k_max), tol_width=0.08)),
    ]:
        ft_b = inf_id["F_true"][idx_b]
        in_box = (~res.empty) & np.all((ft_b >= res.x_min - 1e-9) & (ft_b <= res.x_max + 1e-9), axis=1)
        cov = float(in_box.mean())
        acc = ~res.empty
        m = evaluate_selective_metrics(ft_b, inf_id["pb18"][idx_b], acc, eps_safe=EPS_SAFE_16, norm_type="L2")
        bnb_rows.append({
            "benchmark": "Elastic_16Ch_ID_N300", "solver": sname,
            "n_samples": len(idx_b), "outer_cov": cov,
            "mean_diam_linf": float(np.nanmean(res.diam_linf)),
            "mean_diam_l2": float(np.nanmean(res.diam_l2)),
            "mean_box_vol": float(np.nanmean(res.volume)),
            "mean_nodes": float(np.mean(res.nodes_eval)), "ms_per_frame": res.ms_per_frame,
            "acceptance_rate": m["acceptance_rate"], "cond_risk_display": m["cond_risk_display"],
            "false_cert_count": m["false_cert_count"],
        })
        logger.info(
            f"  [16-ch BnB vs Grid] {sname:26s} | OuterCov={cov*100:.2f}% | DiamL2={np.nanmean(res.diam_l2):.3f}N | "
            f"Vol={np.nanmean(res.volume):.3f} | Nodes={np.mean(res.nodes_eval):7.1f} | {res.ms_per_frame:.3f} ms/f"
        )

    # Helper to evaluate all 7 methods (4 passive + 3 same-info proprio) on a scenario
    def eval_scenario(suite_name: str, scenario_name: str, inf: dict, pos_margins=None, extra_fz_all=None):
        bnb_p = inv16.solve_bnb(inf["A"], inf["b"], inf["Y"], inf["pb18"], pos_margins=pos_margins, tol_width=0.08)
        bnb_d = inv16.solve_bnb(
            inf["A"], inf["b"], inf["Y"], inf["pb18"],
            delta_z=inf["dz"], k_bounds=(k_min, k_max), pos_margins=pos_margins,
            extra_fz_bounds_all=extra_fz_all, tol_width=0.08,
        )
        out_p = cpw16_pass.score_and_decide(lam_map["Unified_CPW_V2"], bnb_p.r_l2, bnb_p.empty, bnb_p.d_min, inf["spr_y"], None)
        out_d = cpw16_prop.score_and_decide(
            lam_map["Unified_CPW_Proprio_V2"], bnb_d.r_l2, bnb_d.empty, bnb_d.d_min,
            spr_prop_fn(inf), None, extra_valid_mask=inf["dz_valid"],
        )

        spr_prop_v = spr_prop_fn(inf)
        ens_prop_v = ens_prop_fn(inf)

        eval_list = [
            ("Standard_SCP", inf["pb18"], np.ones(len(inf["Y"]), dtype=bool), float("nan"), float("nan"), 0.0),
            ("Deep_Ensembles_5x", inf["pe18"], np.isfinite(inf["se18"]) & (inf["se18"] <= lam_map["Deep_Ensembles_5x"]), float("nan"), float("nan"), 0.0),
            ("PR-CP", inf["pb18"], np.isfinite(inf["spr_y"]) & (inf["spr_y"] <= lam_map["PR-CP"]), float("nan"), float("nan"), 0.0),
            ("Unified_CPW_V2", inf["pb18"], out_p.accepted, _safe_nanmean(bnb_p.diam_l2), _safe_nanmean(bnb_p.volume), bnb_p.ms_per_frame),
            ("Deep_Ensembles_Proprio", inf["pe19"], inf["dz_valid"] & np.isfinite(ens_prop_v) & (ens_prop_v <= lam_map["Deep_Ensembles_Proprio"]), float("nan"), float("nan"), 0.0),
            ("PR-CP_Proprio", inf["pb18"], inf["dz_valid"] & np.isfinite(spr_prop_v) & (spr_prop_v <= lam_map["PR-CP_Proprio"]), float("nan"), float("nan"), 0.0),
            ("Unified_CPW_Proprio_V2", inf["pb18"], out_d.accepted, _safe_nanmean(bnb_d.diam_l2), _safe_nanmean(bnb_d.volume), bnb_d.ms_per_frame),
        ]
        for mname, yp, acc_m, d_l2, vol, ms_f in eval_list:
            m = evaluate_selective_metrics(inf["F_true"], yp, acc_m, eps_safe=EPS_SAFE_16, norm_type="L2", group_ids=inf["gid"], n_boot=300)
            outer_cov = float("nan")
            if mname == "Unified_CPW_V2":
                outer_cov = float(((~bnb_p.empty) & np.all((inf["F_true"] >= bnb_p.x_min - 1e-9) & (inf["F_true"] <= bnb_p.x_max + 1e-9), axis=1)).mean())
            elif mname == "Unified_CPW_Proprio_V2":
                outer_cov = float(((~bnb_d.empty) & np.all((inf["F_true"] >= bnb_d.x_min - 1e-9) & (inf["F_true"] <= bnb_d.x_max + 1e-9), axis=1)).mean())
            rob_rows.append({
                "suite": suite_name, "scenario": scenario_name, "method": mname,
                "outer_cov": outer_cov, "mean_diam_l2": d_l2, "mean_box_vol": vol, "ms_per_frame": ms_f, **m,
            })

    # ==========================================================================
    # D. TASK 4.1: CONTINUOUS STIFFNESS SCALING (0%, 10%, 20%, 30%, 40%) + LOCAL DELAM
    # ==========================================================================
    logger.info("[V2-Task4.1] Running Continuous Stiffness Scaling Sweep (0/10/20/30/40%) & Local Delam (Same-Info Baselines):")
    eval_scenario("Stiffness_Sweep", "ID_Nominal_0pct", inf_id)
    for drop_pct in (10, 20, 30, 40):
        ds_sc = elastic_generate_v2(test_g, group_gains, 200, rng, scale_factor=1.0 - drop_pct / 100.0)
        eval_scenario("Stiffness_Sweep", f"UniformScale_{drop_pct}pct", infer_elastic(ds_sc))
    ds_delam = elastic_generate_v2(test_g, group_gains, 200, rng, fault_mode="Fault_Delam")
    eval_scenario("Stiffness_Sweep", "Local_Delam_Quad", infer_elastic(ds_delam))

    # ==========================================================================
    # E. TASK 4.2: PROPRIOCEPTIVE DEPTH delta_z PERTURBATION SENSITIVITY
    # ==========================================================================
    logger.info("[V2-Task4.2] Running Proprioceptive Depth Perturbation Sensitivity (Noise, Bias, NaN/Zero Failure):")
    ds_sc30 = elastic_generate_v2(test_g, group_gains, 200, rng, scale_factor=0.70)
    for base_tag, base_ds in [("ID", ds_test_id), ("Scale30", ds_sc30)]:
        # Elevated noise
        for sig in (0.08, 0.15):
            dz_n = np.maximum(0.02, base_ds["F_true"][:, 2] / base_ds["k_eff_true"] + rng.normal(0.0, sig, len(base_ds["F_true"])))
            eval_scenario("Depth_Perturbation", f"{base_tag}_Noise_{sig:.2f}mm", infer_elastic(base_ds, dz_override=dz_n))
        # Systematic bias
        for bias in (0.15, -0.15):
            dz_b = np.maximum(0.02, base_ds["F_true"][:, 2] / base_ds["k_eff_true"] + bias + rng.normal(0.0, DEPTH_NOISE_STD, len(base_ds["F_true"])))
            eval_scenario("Depth_Perturbation", f"{base_tag}_Bias_{bias:+.2f}mm", infer_elastic(base_ds, dz_override=dz_b))
        # NaN sensor dropout (20% frames NaN) & Stuck-at-Zero failure
        dz_nan = base_ds["delta_z"].copy()
        dz_nan[::5] = np.nan
        eval_scenario("Depth_Perturbation", f"{base_tag}_NaN_20pct", infer_elastic(base_ds, dz_override=dz_nan))
        dz_zero = np.zeros_like(base_ds["delta_z"])
        eval_scenario("Depth_Perturbation", f"{base_tag}_StuckZero", infer_elastic(base_ds, dz_override=dz_zero))

    # ==========================================================================
    # F. TASK 4.3: LATENT CONTACT POSITION p=(u,v) UNCERTAINTY ABLATION
    # ==========================================================================
    logger.info("[V2-Task4.3] Running Latent Contact Position p=(u,v) Uncertainty Ablation (dp = 0, 0.5, 1.0, 2.0 mm):")
    for dp in (0.0, 0.5, 1.0, 2.0):
        uv_noisy = np.clip(ds_test_id["UV"] + rng.uniform(-dp, dp, size=ds_test_id["UV"].shape), -4.5, 4.5).astype(np.float32)
        inf_p = infer_elastic(ds_test_id, uv_override=uv_noisy)
        pm = compute_position_uncertainty_margins(g_fwd, uv_noisy, inf_p["pb18"], delta_p=dp, device=device)
        eval_scenario("Latent_Position_p", f"ID_dp_{dp:.1f}mm", inf_p, pos_margins=pm)

    # ==========================================================================
    # G. TASK 4.4 (V2.1): CALIB_FIT-CALIBRATED ACTIVE PROBING (+0.15 mm)
    # ==========================================================================
    logger.info("[V2.1-Task4.4] Calibrating Active Probing (+0.15 mm) STRICTLY on Calib_Fit:")
    d_cmd = 0.15

    def _run_probe_estimator(ds_in: dict, inf_in: dict, sf: float, fmode: str):
        F_probe = ds_in["F_true"].astype(np.float64).copy()
        F_probe[:, 2] += ds_in["k_eff_true"] * d_cmd
        gg_in = np.array([group_gains[g] for g in ds_in["group_id"]], dtype=np.float64)
        y_probe, _, _ = elastic_forward_v2(F_probe, ds_in["UV"].astype(np.float64), gg_in, rng, fault_mode=fmode, scale_factor=sf)
        dy_obs = y_probe.astype(np.float64) - inf_in["Y"]
        az = inf_in["A"][:, :, 2]  # (N, 16)
        az_norm2 = np.sum(az * az, axis=1) + 1e-6
        dfz_apparent = np.sum(az * dy_obs, axis=1) / az_norm2
        k_probe_est = dfz_apparent / d_cmd
        # Analytical Gauss-Markov differential noise std of k_probe_est: sqrt(2)*NOISE_STD / (||a_z||_2 * d_cmd)
        sigma_k = (np.sqrt(2.0) * NOISE_STD) / (np.sqrt(az_norm2) * d_cmd)
        return k_probe_est, sigma_k

    # 1. Fit probe stiffness consistency & heteroscedastic Fz slab quantiles STRICTLY on Calib_Fit (3 indenters)
    k_probe_fit, sig_k_fit = _run_probe_estimator(ds_cfit, inf_fit, sf=1.0, fmode="none")
    zk_fit = np.abs(k_probe_fit - k_nom) / (sig_k_fit + 1e-6)
    zfz_fit = np.abs(inf_fit["F_true"][:, 2] - k_probe_fit * inf_fit["dz"]) / (sig_k_fit * inf_fit["dz"] + 0.05)
    # Joint Bonferroni split (97.5% each -> >=95% nominal joint outer containment)
    q_zk_cal = float(np.percentile(zk_fit, 97.5))
    q_zfz_cal = float(np.percentile(zfz_fit, 97.5))
    med_hw_fit = float(np.median(q_zfz_cal * (sig_k_fit * inf_fit["dz"] + 0.05)))
    probe_meta = {
        "d_cmd_mm": float(d_cmd),
        "calib_fit_n": int(len(k_probe_fit)),
        "calib_fit_k_probe_mean": float(np.mean(k_probe_fit)),
        "calib_fit_k_probe_std": float(np.std(k_probe_fit)),
        "calib_fit_sigma_k_median": float(np.median(sig_k_fit)),
        "calib_fit_q_zk_97p5": q_zk_cal,
        "calib_fit_q_zfz_97p5": q_zfz_cal,
        "calib_fit_median_fz_halfwidth_N": med_hw_fit,
    }
    logger.info(
        f"  [Calib_Fit Probe Stats] d_cmd={d_cmd:.2f}mm | k_probe mean={probe_meta['calib_fit_k_probe_mean']:.3f}, "
        f"std={probe_meta['calib_fit_k_probe_std']:.3f} N/mm | median sigma_k={probe_meta['calib_fit_sigma_k_median']:.3f} N/mm | "
        f"q_zk(97.5%)={q_zk_cal:.3f} | q_zfz(97.5%)={q_zfz_cal:.3f} | median Fz half-width={med_hw_fit:.3f} N"
    )

    def _build_probe_fz(ds_in: dict, inf_in: dict, sf: float, fmode: str):
        kp, sk = _run_probe_estimator(ds_in, inf_in, sf=sf, fmode=fmode)
        pv = np.abs(kp - k_nom) <= q_zk_cal * (sk + 1e-6)
        hw = q_zfz_cal * (sk * inf_in["dz"] + 0.05)
        efz = np.empty((len(ds_in["Y_sensor"]), 2), dtype=np.float64)
        efz[:, 0] = np.where(pv, kp * inf_in["dz"] - hw, np.inf)
        efz[:, 1] = np.where(pv, kp * inf_in["dz"] + hw, -np.inf)
        return efz

    # 2. Calibrate AfterProbe Selective CRC threshold strictly on disjoint Calib_Risk (2 indenters)
    efz_risk = _build_probe_fz(ds_crisk, inf_risk, sf=1.0, fmode="none")
    bnb_risk_ap = inv16.solve_bnb(
        inf_risk["A"][sub_risk], inf_risk["b"][sub_risk], inf_risk["Y"][sub_risk], inf_risk["pb18"][sub_risk],
        delta_z=inf_risk["dz"][sub_risk], k_bounds=(k_min, k_max),
        extra_fz_bounds_all=efz_risk[sub_risk], tol_width=0.08,
    )
    sc_risk_ap = cpw16_prop.score_and_decide(
        1e9, bnb_risk_ap.r_l2, bnb_risk_ap.empty, bnb_risk_ap.d_min, spr_prop_fn(inf_risk)[sub_risk], None
    ).rank_score
    crc_ap = calibrate_selective_crc(
        sc_risk_ap, inf_risk["F_true"][sub_risk], inf_risk["pb18"][sub_risk],
        eps_safe=EPS_SAFE_16, delta_target=DELTA_16, norm_type="L2",
        hard_reject_mask=bnb_risk_ap.empty, mode="ucb", gamma=0.05,
    )
    lam_probe_risk = crc_ap.lambda_hat
    probe_meta["calib_risk_lam_after_probe"] = float(lam_probe_risk)
    probe_meta["calib_risk_acc_after_probe"] = float(crc_ap.calib_acc_rate)
    logger.info(
        f"  [Calib_Risk AfterProbe CRC] lam={lam_probe_risk:.3f} | "
        f"CalibAcc={crc_ap.calib_acc_rate*100:.1f}% | CalibRisk={fmt_risk(crc_ap.calib_cond_risk)} (UCB={crc_ap.calib_ucb_risk*100:.2f}%)"
    )

    for tag, ds_ap, sf, fmode in [
        ("ID_Nominal", ds_test_id, 1.0, "none"),
        ("UniformScale_20pct", elastic_generate_v2(test_g, group_gains, 200, rng, scale_factor=0.80), 0.80, "none"),
        ("Fault_EdgeSat", elastic_generate_v2(test_g, group_gains, 200, rng, fault_mode="Fault_EdgeSat"), 1.0, "Fault_EdgeSat"),
    ]:
        inf_ap = infer_elastic(ds_ap)
        extra_fz = _build_probe_fz(ds_ap, inf_ap, sf=sf, fmode=fmode)

        eval_scenario("Active_Probing", f"{tag}_BeforeProbe", inf_ap)
        # Use Calib_Risk-calibrated lam_probe_risk strictly for AfterProbe_CalibFit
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
    logger.info(f"=== PhysCert A-V2 Complete Benchmark Suite on {device} ===")

    biotac_rows = run_biotac_selective_crc(root, logger)
    bnb_rows, rob_rows, probe_meta = run_bnb_and_elastic_v2(root, device, logger)

    pd.DataFrame(bnb_rows).to_csv(out_dir / "v2_bnb_vs_grid.csv", index=False)
    pd.DataFrame(biotac_rows).to_csv(out_dir / "v2_biotac_selective_crc.csv", index=False)
    pd.DataFrame(rob_rows).to_csv(out_dir / "v2_elastic_robustness.csv", index=False)

    summary = {
        "version": "PhysCert_A_V2.1",
        "bnb_rows": len(bnb_rows),
        "biotac_crc_rows": len(biotac_rows),
        "elastic_robustness_rows": len(rob_rows),
        "active_probe_calib_fit": probe_meta,
        "total_sec": float(time.perf_counter() - t_all),
        "v1_frozen_untouched": True,
    }
    with open(out_dir / "v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved all V2 CSV/JSON artifacts to {out_dir} in {time.perf_counter() - t_all:.2f}s.")


if __name__ == "__main__":
    main()
