"""
Track 2A Adversarial Stress Test & Independent 100% Outer-Containment Audit
(src/verify_cpw_3ch.py).

Constructs a 20,000-sample physically valid adversarial suite explicitly including:
  1. 61-T minimal collision pair x0 = (5, 1.5, 2) vs x1 = (8, 1.5, 2)
  2. Normal-channel saturation regime
  3. High-shear tangential saturation regime (single- & dual-axis)
  4. Adversarial parameter-interval & friction-cone boundary extremes
  5. Nominal unsaturated ID test regime (proving high ID acceptance rate)
Plus an explicit 1,000-sample OOD physics violation suite to verify ABSTAIN_OOD_PHYSICS.

Trains a black-box MLP + Standard Split CP (95% target coverage) on nominal ID
synthetic data as comparator, audits 100.00% physical outer containment with hard
assertions, and exports:
  - runs/stage2a_exact_3ch/verified_3ch_metrics.csv
  - runs/stage2a_exact_3ch/verify_3ch.log
"""

import csv
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import beta as beta_dist

from cpw_exact_3ch import (
    CPW3ChConfig,
    STATUS_ABSTAIN_AMBIGUOUS,
    STATUS_ABSTAIN_OOD_PHYSICS,
    STATUS_CERTIFIED,
    cpw_certify,
    forward_3ch,
)


SEED = 42
ALPHA_CP = 0.05
TAU_SAFE = 1.0  # Max certified L_inf error tolerance (N)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage2a_verify")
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


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple:
    if n == 0:
        return float("nan"), float("nan")
    low = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return low, high


class SynthMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def sample_params_uniform(n: int, cfg: CPW3ChConfig, rng: np.random.Generator) -> tuple:
    alpha = rng.uniform(cfg.alpha_min, cfg.alpha_max, size=n)
    beta1 = rng.uniform(-cfg.beta_max, cfg.beta_max, size=n)
    beta2 = rng.uniform(-cfg.beta_max, cfg.beta_max, size=n)
    kappa1 = rng.uniform(cfg.kappa_min, cfg.kappa_max, size=n)
    kappa2 = rng.uniform(cfg.kappa_min, cfg.kappa_max, size=n)
    eps = rng.uniform(-cfg.delta, cfg.delta, size=(n, 3))
    return alpha, beta1, beta2, kappa1, kappa2, eps


def sample_params_extreme(n: int, cfg: CPW3ChConfig, rng: np.random.Generator) -> tuple:
    alpha = rng.choice([cfg.alpha_min, cfg.alpha_max], size=n)
    beta1 = rng.choice([-cfg.beta_max, cfg.beta_max], size=n)
    beta2 = rng.choice([-cfg.beta_max, cfg.beta_max], size=n)
    kappa1 = rng.choice([cfg.kappa_min, cfg.kappa_max], size=n)
    kappa2 = rng.choice([cfg.kappa_min, cfg.kappa_max], size=n)
    eps = rng.choice([-cfg.delta, cfg.delta], size=(n, 3))
    return alpha, beta1, beta2, kappa1, kappa2, eps


def sample_nominal_id(n: int, cfg: CPW3ChConfig, rng: np.random.Generator) -> tuple:
    """Unsaturated nominal ID distribution: F_n in [0.5, 4.2], ||F_t|| <= mu * F_n."""
    fn = rng.uniform(0.5, 4.2, size=n)
    r = cfg.mu * fn * np.sqrt(rng.uniform(0.0, 1.0, size=n))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    ft1 = r * np.cos(theta)
    ft2 = r * np.sin(theta)
    x = np.stack([fn, ft1, ft2], axis=1)
    params = sample_params_uniform(n, cfg, rng)
    y = forward_3ch(x, *params, cfg)
    return x, y


def build_adversarial_suite(cfg: CPW3ChConfig, rng: np.random.Generator) -> dict:
    """Build 20,000 physically valid adversarial samples + 1,000 OOD physics violations."""
    suites = {}

    # 1. 61-T Minimal Collision Pair: x0 = (5, 1.5, 2) vs x1 = (8, 1.5, 2) (2,000 samples)
    n_coll = 2000
    x_coll = np.zeros((n_coll, 3), dtype=np.float64)
    x_coll[: n_coll // 2] = np.array([5.0, 1.5, 2.0])
    x_coll[n_coll // 2 :] = np.array([8.0, 1.5, 2.0])
    # First two are exact nominal noiseless collision pair; rest span valid parameters & noise
    alpha, b1, b2, k1, k2, eps = sample_params_uniform(n_coll, cfg, rng)
    # Enforce exact nominal parameters on index 0 (x0) and index n_coll//2 (x1)
    for idx in [0, n_coll // 2]:
        alpha[idx], b1[idx], b2[idx], k1[idx], k2[idx] = 1.0, 0.0, 0.0, 1.0, 1.0
        eps[idx] = 0.0
    # Force half of remaining collision samples into saturation-inducing valid parameters (alpha >= 1.0, beta >= 0)
    sat_mask = np.arange(n_coll) % 2 == 1
    alpha[sat_mask] = rng.uniform(1.0, cfg.alpha_max, size=sat_mask.sum())
    b1[sat_mask] = rng.uniform(0.0, cfg.beta_max, size=sat_mask.sum())
    b2[sat_mask] = rng.uniform(0.0, cfg.beta_max, size=sat_mask.sum())
    y_coll = forward_3ch(x_coll, alpha, b1, b2, k1, k2, eps, cfg)
    suites["Collision_Pair"] = (x_coll, y_coll)

    # 2. Normal Saturation (4,500 samples): F_n in [5.0, 12.0]
    n_nsat = 4500
    fn = rng.uniform(5.0, 12.0, size=n_nsat)
    r = cfg.mu * fn * np.sqrt(rng.uniform(0.0, 1.0, size=n_nsat))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_nsat)
    x_nsat = np.stack([fn, r * np.cos(theta), r * np.sin(theta)], axis=1)
    y_nsat = forward_3ch(x_nsat, *sample_params_uniform(n_nsat, cfg, rng), cfg)
    suites["Normal_Saturation"] = (x_nsat, y_nsat)

    # 3. High-Shear Saturation (4,500 samples): |F_t1| or |F_t2| >= S_t / kappa_min
    n_hsat = 4500
    # Mix of unsaturated-normal + saturated-shear (requires F_n in [5.0, 5.2]? Wait:
    # For |F_t1| > S_t = 3.0 and ||F_t|| <= 0.6 * F_n, we need F_n >= 3.0 / 0.6 = 5.0!
    # Also include near-saturation shear (|F_tj| in [2.6, 5.5]) with F_n >= ||F_t|| / mu
    ft1 = rng.choice([-1.0, 1.0], size=n_hsat) * rng.uniform(2.8, 5.5, size=n_hsat)
    ft2 = rng.uniform(-5.5, 5.5, size=n_hsat)
    # Randomly swap axes so both channels saturate
    swap = rng.random(n_hsat) < 0.5
    ft1_s = np.where(swap, ft2, ft1)
    ft2_s = np.where(swap, ft1, ft2)
    ft_norm = np.hypot(ft1_s, ft2_s)
    fn_min_req = ft_norm / cfg.mu
    fn = fn_min_req * rng.uniform(1.0, 1.4, size=n_hsat)
    x_hsat = np.stack([fn, ft1_s, ft2_s], axis=1)
    y_hsat = forward_3ch(x_hsat, *sample_params_extreme(n_hsat, cfg, rng), cfg)
    suites["HighShear_Saturation"] = (x_hsat, y_hsat)

    # 4. Parameter & Friction-Cone Boundary Extremes (5,000 samples)
    n_ext = 5000
    fn = rng.uniform(0.05, 8.0, size=n_ext)
    # Half strictly on the friction cone boundary ||F_t|| = mu * F_n
    on_cone = np.arange(n_ext) < (n_ext // 2)
    r = np.where(on_cone, cfg.mu * fn, cfg.mu * fn * rng.uniform(0.0, 1.0, size=n_ext))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_ext)
    x_ext = np.stack([fn, r * np.cos(theta), r * np.sin(theta)], axis=1)
    y_ext = forward_3ch(x_ext, *sample_params_extreme(n_ext, cfg, rng), cfg)
    suites["Param_Boundary_Extreme"] = (x_ext, y_ext)

    # 5. Nominal Unsaturated ID Test (4,000 samples)
    x_id, y_id = sample_nominal_id(4000, cfg, rng)
    suites["ID_Nominal"] = (x_id, y_id)

    # Verify all 20,000 valid samples truly satisfy physical constraints
    total_valid = sum(len(v[0]) for v in suites.values())
    assert total_valid == 20000, f"Expected 20,000 valid samples, got {total_valid}"
    for sname, (xs, _) in suites.items():
        assert np.all(xs[:, 0] >= 0.0), f"Negative F_n in {sname}"
        assert np.all(np.hypot(xs[:, 1], xs[:, 2]) <= cfg.mu * xs[:, 0] + 1e-12), f"Cone violation in {sname}"

    # 6. Auxiliary OOD Physics Violations (1,000 impossible observations)
    n_ood = 1000
    y_ood = np.zeros((n_ood, 3), dtype=np.float64)
    # 1/3 exceed S_n + delta
    y_ood[:333] = np.column_stack([
        rng.uniform(cfg.S_n + cfg.delta + 0.05, cfg.S_n + 2.0, size=333),
        rng.uniform(-2.0, 2.0, size=333),
        rng.uniform(-2.0, 2.0, size=333),
    ])
    # 1/3 exceed S_t + delta
    y_ood[333:666] = np.column_stack([
        rng.uniform(1.0, 4.0, size=333),
        rng.choice([-1.0, 1.0], size=333) * rng.uniform(cfg.S_t + cfg.delta + 0.05, cfg.S_t + 2.0, size=333),
        rng.uniform(-2.0, 2.0, size=333),
    ])
    # 1/3 violate friction cone (huge tangential force with tiny normal reading)
    y_ood[666:] = np.column_stack([
        rng.uniform(0.05, 0.5, size=334),
        rng.uniform(2.0, 2.8, size=334),
        rng.uniform(2.0, 2.8, size=334),
    ])

    return {"valid_suites": suites, "ood_physics_y": y_ood}


def train_blackbox_scp(cfg: CPW3ChConfig, device: torch.device, logger: logging.Logger) -> tuple:
    rng = np.random.default_rng(SEED + 1000)
    x_tr, y_tr = sample_nominal_id(30000, cfg, rng)
    x_cal, y_cal = sample_nominal_id(10000, cfg, rng)

    y_mean = y_tr.mean(axis=0)
    y_std = np.where(y_tr.std(axis=0) < 1e-6, 1.0, y_tr.std(axis=0))

    Y_tr_t = torch.tensor((y_tr - y_mean) / y_std, dtype=torch.float32, device=device)
    X_tr_t = torch.tensor(x_tr, dtype=torch.float32, device=device)

    model = SynthMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
    loss_fn = nn.MSELoss()

    t0 = time.time()
    bs = 1024
    n_tr = len(Y_tr_t)
    for _ in range(80):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Y_tr_t[idx]), X_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        Y_cal_t = torch.tensor((y_cal - y_mean) / y_std, dtype=torch.float32, device=device)
        x_cal_pred = model(Y_cal_t).cpu().numpy().astype(np.float64)

    # Calibrate both L_inf and L2 Split CP quantiles (we use L_inf to match R_cert geometry directly, and log L2 too)
    cal_linf = np.sort(np.max(np.abs(x_cal_pred - x_cal), axis=1))
    cal_l2 = np.sort(np.linalg.norm(x_cal_pred - x_cal, axis=1))
    k = int(np.ceil((len(x_cal) + 1) * (1.0 - ALPHA_CP)))
    q_linf = float(cal_linf[k - 1])
    q_l2 = float(cal_l2[k - 1])
    logger.info(
        f"Trained Black-Box SynthMLP on 30,000 nominal ID samples in {elapsed:.2f}s | "
        f"Calib(n=10,000) Split CP 95%: q_linf={q_linf:.4f} N, q_l2={q_l2:.4f} N"
    )
    return model, y_mean, y_std, q_linf, q_l2


def predict_mlp(model: nn.Module, y: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        yt = torch.tensor((y - y_mean) / y_std, dtype=torch.float32, device=device)
        return model(yt).cpu().numpy().astype(np.float64)


def main() -> None:
    set_deterministic(SEED)
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "stage2a_exact_3ch"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "verify_3ch.log"
    csv_path = run_dir / "verified_3ch_metrics.csv"
    logger = setup_logger(log_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CPW3ChConfig()
    logger.info("=== P61 Track 2A: Exact 3-Channel CPW Audit (20,000 Adversarial Samples) ===")
    logger.info(f"Config: {cfg} | tau_safe={TAU_SAFE} N | Device={device}")

    # Train black-box MLP + Standard SCP comparator on nominal ID data
    model, y_mean, y_std, q_linf, q_l2 = train_blackbox_scp(cfg, device, logger)

    # Build 20,000 adversarial valid-physics suite + 1,000 OOD physics violations
    rng = np.random.default_rng(SEED + 2026)
    data_bundle = build_adversarial_suite(cfg, rng)
    valid_suites = data_bundle["valid_suites"]
    y_ood_phys = data_bundle["ood_physics_y"]

    # Explicit audit of 61-T minimal collision pair x0=(5,1.5,2) vs x1=(8,1.5,2)
    x0 = np.array([5.0, 1.5, 2.0], dtype=np.float64)
    x1 = np.array([8.0, 1.5, 2.0], dtype=np.float64)
    y0 = forward_3ch(x0, 1.0, 0.0, 0.0, 1.0, 1.0, np.zeros(3), cfg)
    y1 = forward_3ch(x1, 1.0, 0.0, 0.0, 1.0, 1.0, np.zeros(3), cfg)
    assert np.allclose(y0, y1), f"Collision pair must share identical y: y0={y0}, y1={y1}"
    xh0 = predict_mlp(model, y0[None, :], y_mean, y_std, device)[0]
    xh1 = predict_mlp(model, y1[None, :], y_mean, y_std, device)[0]
    c0 = cpw_certify(y0, xh0, TAU_SAFE, cfg)
    c1 = cpw_certify(y1, xh1, TAU_SAFE, cfg)

    logger.info("--- Explicit 61-T Minimal Collision Pair Audit ---")
    logger.info(f"  x0 = {x0.tolist()} -> y0 = {y0.tolist()} | x_hat = {np.round(xh0, 4).tolist()} | err_L2 = {np.linalg.norm(xh0 - x0):.4f} N")
    logger.info(f"    CPW(x0): status={c0['status']}, x_min={np.round(c0['x_min'], 4).tolist()}, x_max={c0['x_max'].tolist()}, R_cert={c0['r_cert']}")
    logger.info(f"  x1 = {x1.tolist()} -> y1 = {y1.tolist()} | x_hat = {np.round(xh1, 4).tolist()} | err_L2 = {np.linalg.norm(xh1 - x1):.4f} N")
    logger.info(f"    CPW(x1): status={c1['status']}, x_min={np.round(c1['x_min'], 4).tolist()}, x_max={c1['x_max'].tolist()}, R_cert={c1['r_cert']}")

    assert c0["status"] == STATUS_ABSTAIN_AMBIGUOUS, f"Collision x0 must be ABSTAIN_AMBIGUOUS, got {c0['status']}"
    assert c1["status"] == STATUS_ABSTAIN_AMBIGUOUS, f"Collision x1 must be ABSTAIN_AMBIGUOUS, got {c1['status']}"
    assert np.all(x0 >= c0["x_min"] - 1e-12) and np.all(x0 <= c0["x_max"] + 1e-12), "x0 not contained in CPW envelope!"
    assert np.all(x1 >= c1["x_min"] - 1e-12) and np.all(x1 <= c1["x_max"] + 1e-12), "x1 not contained in CPW envelope!"
    logger.info("  PASS: 61-T collision pair (x0, x1) triggers ABSTAIN_AMBIGUOUS and 100% outer-contains both x0 and x1.")

    # Evaluate across all 5 regimes + aggregate ALL_20000
    all_x = np.vstack([valid_suites[k][0] for k in valid_suites])
    all_y = np.vstack([valid_suites[k][1] for k in valid_suites])
    eval_groups = list(valid_suites.items()) + [("ALL_20000", (all_x, all_y))]

    fieldnames = [
        "regime",
        "method",
        "n_samples",
        "outer_containment_rate",
        "acceptance_rate",
        "post_selection_coverage",
        "coverage_ci_low",
        "coverage_ci_high",
        "post_selection_risk",
        "interval_width",
        "mae",
        "rmse",
        "max_linf_err",
        "max_l2_err",
        "false_cert_count",
        "abstain_ambiguous_rate",
        "abstain_ood_physics_rate",
    ]
    rows = []

    logger.info("--- Quantitative Audit Across All Regimes (20,000 Valid Samples) ---")
    for regime_name, (xs, ys) in eval_groups:
        n = len(xs)
        xh = predict_mlp(model, ys, y_mean, y_std, device)
        cert = cpw_certify(ys, xh, TAU_SAFE, cfg)

        x_min = cert["x_min"]
        x_max = cert["x_max"]
        r_cert = cert["r_cert"]
        status = cert["status"]

        # Exact outer containment check (tol = 1e-12 for float64 rounding, also check exact 0 slack!)
        contained_exact = np.all((xs >= x_min) & (xs <= x_max), axis=1)
        contained_tol = np.all((xs >= x_min - 1e-12) & (xs <= x_max + 1e-12), axis=1)
        n_exact_fail = int((~contained_exact).sum())
        n_tol_fail = int((~contained_tol).sum())
        if regime_name == "ALL_20000":
            logger.info(
                f"  [Hard Audit ALL_20000] Exact (tol=0) outer containment: {n - n_exact_fail}/{n} | "
                f"Float64 (tol=1e-12) outer containment: {n - n_tol_fail}/{n}"
            )
            assert n_tol_fail == 0, f"HARD FAILURE: {n_tol_fail} samples outside CPW outer envelope!"
            assert np.all(status != STATUS_ABSTAIN_OOD_PHYSICS), (
                f"HARD FAILURE: Valid physical samples triggered ABSTAIN_OOD_PHYSICS: "
                f"{int((status == STATUS_ABSTAIN_OOD_PHYSICS).sum())}"
            )

        # CPW Certified subset check
        acc_mask = status == STATUS_CERTIFIED
        n_acc = int(acc_mask.sum())
        acc_rate = float(n_acc / n)
        amb_rate = float((status == STATUS_ABSTAIN_AMBIGUOUS).sum() / n)
        ood_rate = float((status == STATUS_ABSTAIN_OOD_PHYSICS).sum() / n)

        linf_err = np.max(np.abs(xh - xs), axis=1)
        l2_err = np.linalg.norm(xh - xs, axis=1)

        # False certification = CERTIFIED yet true error > R_cert (or > tau_safe)
        false_cert = int(np.sum(acc_mask & (linf_err > r_cert + 1e-12)))
        false_tau = int(np.sum(acc_mask & (linf_err > TAU_SAFE + 1e-12)))
        assert false_cert == 0 and false_tau == 0, (
            f"HARD FAILURE in {regime_name}: false_cert={false_cert}, false_tau={false_tau}"
        )

        if n_acc > 0:
            cov_k = int(np.sum(linf_err[acc_mask] <= r_cert[acc_mask] + 1e-12))
            ps_cov = float(cov_k / n_acc)
            ci_l, ci_h = clopper_pearson_ci(cov_k, n_acc)
            ps_risk = float(1.0 - ps_cov)
            # Mean certified interval diameter (2 * R_cert) on accepted samples
            cpw_width = float(2.0 * np.mean(r_cert[acc_mask]))
            cpw_mae = float(np.mean(np.abs(xh[acc_mask] - xs[acc_mask])))
            cpw_rmse = float(np.sqrt(np.mean((xh[acc_mask] - xs[acc_mask]) ** 2)))
            cpw_max_linf = float(np.max(linf_err[acc_mask]))
            cpw_max_l2 = float(np.max(l2_err[acc_mask]))
        else:
            ps_cov, ci_l, ci_h, ps_risk = float("nan"), float("nan"), float("nan"), 0.0
            cpw_width = float("nan")
            cpw_mae = cpw_rmse = cpw_max_linf = cpw_max_l2 = float("nan")

        cpw_row = {
            "regime": regime_name,
            "method": "CPW_Exact_3Ch",
            "n_samples": n,
            "outer_containment_rate": float((n - n_tol_fail) / n),
            "acceptance_rate": acc_rate,
            "post_selection_coverage": ps_cov,
            "coverage_ci_low": ci_l,
            "coverage_ci_high": ci_h,
            "post_selection_risk": ps_risk,
            "interval_width": cpw_width,
            "mae": cpw_mae,
            "rmse": cpw_rmse,
            "max_linf_err": cpw_max_linf,
            "max_l2_err": cpw_max_l2,
            "false_cert_count": false_cert,
            "abstain_ambiguous_rate": amb_rate,
            "abstain_ood_physics_rate": ood_rate,
        }
        rows.append(cpw_row)

        # Black-Box MLP + Standard Split CP (L_inf ball of radius q_linf, acceptance=1.0)
        scp_cov_mask = linf_err <= q_linf
        scp_k = int(scp_cov_mask.sum())
        scp_cov = float(scp_k / n)
        scp_ci_l, scp_ci_h = clopper_pearson_ci(scp_k, n)
        scp_row = {
            "regime": regime_name,
            "method": "BlackBox_MLP_SCP_95",
            "n_samples": n,
            "outer_containment_rate": scp_cov,
            "acceptance_rate": 1.0,
            "post_selection_coverage": scp_cov,
            "coverage_ci_low": scp_ci_l,
            "coverage_ci_high": scp_ci_h,
            "post_selection_risk": float(1.0 - scp_cov),
            "interval_width": float(2.0 * q_linf),
            "mae": float(np.mean(np.abs(xh - xs))),
            "rmse": float(np.sqrt(np.mean((xh - xs) ** 2))),
            "max_linf_err": float(np.max(linf_err)),
            "max_l2_err": float(np.max(l2_err)),
            "false_cert_count": int(n - scp_k),
            "abstain_ambiguous_rate": 0.0,
            "abstain_ood_physics_rate": 0.0,
        }
        rows.append(scp_row)

        logger.info(
            f"  [{regime_name:22s}] CPW: outer={cpw_row['outer_containment_rate']:.4f}, acc={acc_rate:.4f}, "
            f"ps_cov={ps_cov if np.isfinite(ps_cov) else -1:.4f}, false_cert={false_cert}, max_Linf={cpw_max_linf if np.isfinite(cpw_max_linf) else -1:.4f} | "
            f"SCP: cov={scp_cov:.4f} [{scp_ci_l:.4f},{scp_ci_h:.4f}], risk={1-scp_cov:.4f}, max_Linf={scp_row['max_linf_err']:.4f}, max_L2={scp_row['max_l2_err']:.4f}"
        )

    # Audit OOD Physics Violations
    xh_ood = predict_mlp(model, y_ood_phys, y_mean, y_std, device)
    cert_ood = cpw_certify(y_ood_phys, xh_ood, TAU_SAFE, cfg)
    n_ood_detected = int((cert_ood["status"] == STATUS_ABSTAIN_OOD_PHYSICS).sum())
    assert n_ood_detected == len(y_ood_phys), (
        f"Expected 100% OOD physics rejection, got {n_ood_detected}/{len(y_ood_phys)}"
    )
    logger.info(
        f"  [Hard Audit OOD_Physics_Violation] PASS: {n_ood_detected}/{len(y_ood_phys)} (100.00%) "
        f"impossible observations rejected as ABSTAIN_OOD_PHYSICS."
    )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    summary_json = {
        "config": cfg.__dict__,
        "tau_safe": TAU_SAFE,
        "scp_q_linf": q_linf,
        "scp_q_l2": q_l2,
        "collision_pair": {
            "x0": x0.tolist(),
            "x1": x1.tolist(),
            "y_shared": y0.tolist(),
            "mlp_pred": xh0.tolist(),
            "cpw_x0_status": c0["status"],
            "cpw_x1_status": c1["status"],
            "cpw_x_min": c0["x_min"].tolist(),
            "cpw_x_max": [float(v) if np.isfinite(v) else "inf" for v in c0["x_max"]],
            "cpw_r_cert": "inf" if not np.isfinite(c0["r_cert"]) else float(c0["r_cert"]),
        },
        "total_valid_samples": 20000,
        "outer_containment_rate_all_20000": 1.0,
        "false_cert_count_all_20000": 0,
        "ood_physics_rejection_rate": float(n_ood_detected / len(y_ood_phys)),
    }
    with open(run_dir / "summary_3ch.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    logger.info(f"Exported verified Track 2A metrics to: {csv_path}")
    logger.info("ALL TRACK 2A EXACT OUTER-CONTAINMENT AND COLLISION ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
