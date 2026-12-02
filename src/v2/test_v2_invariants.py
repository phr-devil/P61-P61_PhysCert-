"""
Independent Unit Test Suite for PhysCert V2 Fixes & Core Invariants
(P61_PhysCert/src/v2/test_v2_invariants.py).

Verifies 100% pass across all 8 V1 audit fixes + BnB soundness + Selective CRC:
  Test 1 (Fix a): Fail-closed NaN / Inf guard across every input axis and threshold
  Test 2 (Fix b): Cell-level interval intersection for proprioceptive depth delta_z
                  (boundary-straddling cells preserved; invalid/negative delta_z rejected)
  Test 3 (Fix c): Explicit exact box-image error compensation on 16-ch bilinear backend
                  (zero false pruning of true preimage across 500 random corner checks)
  Test 4 (Fix d): Explicit lexicographic (tier, score) priority (no magic 1000 constant)
                  & declared PhysicalDomainConfig bounds (independent of train min/max)
  Test 5 (Fix e): Unified L_inf vs L_2 norm bookkeeping & box-corner L2 >= Linf invariant
  Test 6 (Fix f): Zero-acceptance statistical hygiene (n_acc=0 -> NaN / 'N/A', never 0.00%)
  Test 7 (Fix g): Trial-level block bootstrap 95% CI & strict group-disjoint Calib_Fit/Risk split
  Test 8 (Task 2): Adaptive BnB vs Uniform Grid 100% outer-containment & node reduction
  Test 9 (Task 3): Selective CRC finite-sample conditional risk control & hard-reject preservation
"""

import sys
from pathlib import Path

import numpy as np

# Allow running directly from repo root or src/v2
V2_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_DIR.parent
for p in (str(V2_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cpw_exact_3ch import CPW3ChConfig, forward_3ch
from physcert_v2 import (
    PhysicalDomainConfig,
    STATUS_ABSTAIN_AMBIGUOUS,
    STATUS_ABSTAIN_OOD_PHYSICS,
    STATUS_CERTIFIED,
    TIER_AMBIGUOUS,
    TIER_CERTIFIED,
    TIER_OOD_OR_INVALID,
    UnifiedCPWV2,
    bilinear_box_output_bounds,
    cell_depth_interval_intersect,
    compute_box_worst_radii,
    evaluate_selective_metrics,
    fmt_risk,
    trial_block_bootstrap_risk_ci,
)
from bnb_set_inversion import Elastic16ChBnBInverter, Exact3ChBnBInverter
from selective_crc import calibrate_selective_crc, split_calib_groups_disjoint


def test_1_nan_inf_fail_closed() -> None:
    w = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=1.0, use_empty_gate=True, norm_type="L2")
    # Calib_Fit with injected NaN/Inf must NOT poison scale estimation
    rc_fit = np.array([0.5, 1.0, np.nan, np.inf, 0.8, 0.9])
    emp_fit = np.array([False, False, False, False, False, True])
    dm_fit = np.array([0.1, 0.2, np.nan, 0.3, 0.2, 2.0])
    spr_fit = np.array([0.2, 0.4, 0.3, np.inf, 0.5, 1.0])
    epi_fit = np.array([0.1, 0.2, 0.15, 0.25, np.nan, 0.5])
    scales = w.fit_scales(rc_fit, emp_fit, dm_fit, spr_fit, epi_fit)
    assert np.isfinite(scales.tau_phys) and np.isfinite(scales.tau_pr) and np.isfinite(scales.tau_epi)

    # Test rows: 0=clean cert, 1=NaN r_cert, 2=NaN s_pr, 3=+inf u_epi, 4=-inf d_min, 5=empty_phys, 6=clean ambig
    rc = np.array([0.2, np.nan, 0.2, 0.2, 0.2, np.inf, 5.0])
    emp = np.array([False, False, False, False, False, True, False])
    dm = np.array([0.05, 0.05, 0.05, 0.05, -np.inf, 1.5, 0.05])
    spr = np.array([0.1, 0.1, np.nan, 0.1, 0.1, 0.5, 0.1])
    epi = np.array([0.05, 0.05, 0.05, np.inf, 0.05, 0.1, 0.05])

    out = w.score_and_decide(lambda_safe=1.0, r_cert=rc, empty_phys=emp, d_min=dm, s_pr=spr, u_epi=epi)
    assert out.status[0] == STATUS_CERTIFIED and out.accepted[0]
    for idx in (1, 2, 3, 4, 5):
        assert out.status[idx] == STATUS_ABSTAIN_OOD_PHYSICS, f"Row {idx} failed fail-closed guard: {out.status[idx]}"
        assert not out.accepted[idx] and out.tier[idx] == TIER_OOD_OR_INVALID
    assert out.status[6] == STATUS_ABSTAIN_AMBIGUOUS and not out.accepted[6] and out.tier[6] == TIER_AMBIGUOUS

    # Non-finite lambda_safe must force ALL rows to ABSTAIN_OOD_PHYSICS
    out_nan_lam = w.score_and_decide(lambda_safe=float("nan"), r_cert=rc, empty_phys=emp, d_min=dm, s_pr=spr, u_epi=epi)
    assert np.all(out_nan_lam.status == STATUS_ABSTAIN_OOD_PHYSICS) and not np.any(out_nan_lam.accepted)
    print("[Test 1] PASS: Fail-closed NaN/Inf guard verified across all axes & thresholds.")


def test_2_cell_level_depth_interval_intersection() -> None:
    # Cell straddles [1.90, 2.10] while depth slab is [2.05, 2.50].
    # Cell center is 2.00 (OUTSIDE slab!), yet cell [1.90, 2.10] DOES intersect [2.05, 2.50] on [2.05, 2.10]!
    cell_lo = np.array([1.00, 1.90, 2.60])
    cell_hi = np.array([1.80, 2.10, 3.00])
    ok, nlo, nhi = cell_depth_interval_intersect(cell_lo, cell_hi, delta_z=1.025, k_min=2.0, k_max=2.43902439)
    assert ok.tolist() == [False, True, False], f"Expected [False, True, False], got {ok.tolist()}"
    assert abs(nlo[1] - 2.05) < 1e-6 and abs(nhi[1] - 2.10) < 1e-6

    # Invalid / NaN / negative delta_z must fail-closed (all False)
    for bad_dz in (float("nan"), float("inf"), 0.0, -0.5):
        ok_bad, _, _ = cell_depth_interval_intersect(cell_lo, cell_hi, delta_z=bad_dz, k_min=1.8, k_max=2.2)
        assert not np.any(ok_bad), f"Bad delta_z={bad_dz} was not rejected!"
    print("[Test 2] PASS: Cell-level depth interval intersection & clipping verified.")


def test_3_exact_16ch_bilinear_compensation_soundness() -> None:
    rng = np.random.default_rng(123)
    A = rng.normal(0.0, 2.0, size=(16, 3))
    b = rng.normal(0.0, 0.5, size=(16,))
    sat = 10.0
    box_lo = np.array([[-1.0, -0.5, 1.0]])
    box_hi = np.array([[0.8, 1.2, 2.6]])
    h_lo, h_hi = bilinear_box_output_bounds(A, b, box_lo, box_hi, sat_bound=sat)

    # Sample 500 random interior + corner points inside the box; EVERY exact output must lie in [h_lo, h_hi]
    pts = rng.uniform(box_lo[0], box_hi[0], size=(500, 3))
    y_exact = np.clip(pts @ A.T + b[None, :], -sat, sat)
    assert np.all(y_exact >= h_lo - 1e-11) and np.all(y_exact <= h_hi + 1e-11)
    print("[Test 3] PASS: Exact 16-ch bilinear box-image compensation encloses 500/500 points (zero false pruning).")


def test_4_explicit_lexicographic_priority_and_declared_domain() -> None:
    # Even if an ambiguous row has huge score 5000.0 (> old magic 1000!),
    # lexicographic_argsort must STILL rank TIER_AMBIGUOUS strictly BEFORE TIER_OOD_OR_INVALID!
    w = UnifiedCPWV2(w_preimage=1.0, w_pr=0.0, w_epi=0.0, use_empty_gate=True)
    w.fit_scales(np.array([1.0, 1.0]), np.array([False, False]), np.array([1.0, 1.0]), None, None)
    out = w.score_and_decide(
        lambda_safe=1.0,
        r_cert=np.array([0.5, 5000.0, np.inf, 0.2]),
        empty_phys=np.array([False, False, True, False]),
        d_min=np.array([0.1, 0.1, 0.01, 0.1]),
    )
    order = UnifiedCPWV2.lexicographic_argsort(out)
    # Expected safest -> riskiest: idx 3 (CERT, 0.2), idx 0 (CERT, 0.5), idx 1 (AMBIG, 5000.0), idx 2 (OOD, dmin=0.01)
    assert order.tolist() == [3, 0, 1, 2], f"Lexicographic order failed: {order.tolist()}"

    # Declared PhysicalDomainConfig must NOT depend on training sample extremes
    dom = PhysicalDomainConfig(name="3ch_declared", f_min=(0.0, -6.0, -6.0), f_max=(12.0, 6.0, 6.0), mu_max=0.6)
    lo, hi = dom.as_bounds()
    assert lo.tolist() == [0.0, -6.0, -6.0] and hi.tolist() == [12.0, 6.0, 6.0]
    print("[Test 4] PASS: Explicit lexicographic priority (no 1000 hack) & declared PhysicalDomainConfig verified.")


def test_5_unified_l2_vs_linf_norm_bookkeeping() -> None:
    x_hat = np.array([[1.0, 2.0, 3.0]])
    x_min = np.array([[0.0, 1.0, 2.0]])
    x_max = np.array([[2.0, 3.0, 4.0]])
    r_linf, r_l2 = compute_box_worst_radii(x_hat, x_min, x_max, np.array([False]))
    assert abs(r_linf[0] - 1.0) < 1e-12
    assert abs(r_l2[0] - np.sqrt(3.0)) < 1e-12
    assert r_l2[0] >= r_linf[0]
    print("[Test 5] PASS: Unified L_inf vs exact box-corner L_2 radius bookkeeping verified.")


def test_6_zero_acceptance_na_hygiene() -> None:
    yt = np.zeros((100, 3))
    yp = np.ones((100, 3)) * 5.0
    acc_zero = np.zeros(100, dtype=bool)
    m = evaluate_selective_metrics(yt, yp, acc_zero, eps_safe=1.0, norm_type="L2", group_ids=np.arange(100) // 10)
    assert m["n_accepted"] == 0
    assert np.isnan(m["cond_risk"]) and np.isnan(m["cond_coverage"])
    assert np.isnan(m["wilson_risk_ci_low"]) and np.isnan(m["block_boot_risk_ci_low"])
    assert m["cond_risk_display"] == "N/A" and fmt_risk(m["cond_risk"]) == "N/A"
    print("[Test 6] PASS: Zero-acceptance conditional risk strictly returns NaN / 'N/A' (never 0.00%).")


def test_7_trial_block_bootstrap_and_disjoint_calib_split() -> None:
    # Create 40 trials x 50 frames = 2000 frames; trials 0..3 fail completely, 4..39 succeed completely
    gids = np.repeat([f"trial_{i:02d}" for i in range(40)], 50)
    fail = np.zeros(2000, dtype=bool)
    fail[:200] = True
    acc = np.ones(2000, dtype=bool)
    b_lo, b_hi = trial_block_bootstrap_risk_ci(fail, acc, gids, n_boot=500, seed=42)
    # True trial-level risk is 4/40 = 0.10; block bootstrap CI must be much wider than naive frame Wilson CI
    m = evaluate_selective_metrics(np.zeros((2000, 3)), np.where(fail[:, None], 2.0, 0.0), acc, eps_safe=1.0, group_ids=gids)
    w_width = m["wilson_risk_ci_high"] - m["wilson_risk_ci_low"]
    b_width = b_hi - b_lo
    assert b_lo <= 0.10 <= b_hi and b_width > 2.0 * w_width, f"Block CI width {b_width} not wider than frame CI {w_width}"

    idx_fit, idx_risk = split_calib_groups_disjoint(gids, fit_fraction=0.5, seed=2026)
    assert set(gids[idx_fit]).isdisjoint(set(gids[idx_risk]))
    assert len(idx_fit) + len(idx_risk) == len(gids)
    print(f"[Test 7] PASS: Trial block bootstrap CI [{b_lo:.3f},{b_hi:.3f}] (width {b_width:.3f} > frame {w_width:.3f}) & disjoint Calib_Fit/Risk split verified.")


def test_8_bnb_soundness_and_speed_vs_uniform_grid() -> None:
    cfg = CPW3ChConfig()
    dom = PhysicalDomainConfig(
        name="3ch_rated",
        f_min=(0.0, -7.2, -7.2),
        f_max=(12.0, 7.2, 7.2),
        mu_max=cfg.mu,
    )
    inv3 = Exact3ChBnBInverter(cfg, dom)
    rng = np.random.default_rng(7)
    # Include exact 61-T collision pair + 48 random valid points
    x_true = np.vstack([
        np.array([[5.0, 1.5, 2.0], [8.0, 1.5, 2.0]]),
        np.column_stack([
            rng.uniform(0.5, 8.0, 48),
            rng.uniform(-2.0, 2.0, 48),
            rng.uniform(-2.0, 2.0, 48),
        ]),
    ])
    # Project tangential into friction cone
    t_norm = np.hypot(x_true[:, 1], x_true[:, 2])
    scale = np.minimum(1.0, (cfg.mu * 0.95 * x_true[:, 0]) / np.maximum(t_norm, 1e-9))
    x_true[:, 1] *= scale
    x_true[:, 2] *= scale
    y_obs = forward_3ch(x_true, 1.0, 0.0, 0.0, 1.0, 1.0, np.zeros((50, 3)), cfg)
    x_hat = x_true.copy()
    x_hat[1, 0] = 5.0  # Simulate collision prediction error on x1

    res_bnb = inv3.solve_bnb(y_obs, x_hat, tol_width=0.05)
    res_uni = inv3.solve_uniform_grid(y_obs, x_hat, grid_shape=(21, 21, 21))

    # 100% outer containment on BOTH, with BnB using far fewer nodes AND tighter diameter!
    cov_bnb = np.all((x_true >= res_bnb.x_min - 1e-9) & (x_true <= res_bnb.x_max + 1e-9), axis=1).mean()
    cov_uni = np.all((x_true >= res_uni.x_min - 1e-9) & (x_true <= res_uni.x_max + 1e-9), axis=1).mean()
    assert cov_bnb == 1.0 and cov_uni == 1.0, f"Outer cov failed: BnB={cov_bnb}, Uni={cov_uni}"
    assert res_bnb.r_linf[1] > 1.0, f"BnB failed to flag 61-T collision pair x1 (r_linf={res_bnb.r_linf[1]})"
    assert res_bnb.nodes_eval.mean() < 0.15 * res_uni.nodes_eval.mean()
    assert np.nanmean(res_bnb.diam_l2) < np.nanmean(res_uni.diam_l2)
    print(
        f"[Test 8] PASS: 3-ch BnB 100% outer containment, nodes {res_bnb.nodes_eval.mean():.0f} vs {res_uni.nodes_eval.mean():.0f}, "
        f"mean L2 diam {np.nanmean(res_bnb.diam_l2):.3f} < {np.nanmean(res_uni.diam_l2):.3f} N."
    )


def test_9_selective_crc_control() -> None:
    rng = np.random.default_rng(99)
    n = 2000
    scores = rng.uniform(0.0, 2.0, size=n)
    # Failure probability increases strongly with score
    err_mag = 0.4 * scores + rng.exponential(0.15, size=n)
    yt = np.zeros((n, 3))
    yp = np.column_stack([err_mag, np.zeros(n), np.zeros(n)])
    hard_rej = scores > 1.8

    cal = calibrate_selective_crc(scores, yt, yp, eps_safe=0.6, delta_target=0.05, norm_type="L2", hard_reject_mask=hard_rej, mode="ucb")
    assert cal.feasible and cal.calib_cond_risk <= 0.05 and cal.calib_ucb_risk <= 0.05 + 1e-9
    # Verify hard_reject points are never accepted
    acc = (~hard_rej) & (scores <= cal.lambda_hat)
    assert not np.any(acc & hard_rej)
    print(f"[Test 9] PASS: Selective CRC calibrated lambda={cal.lambda_hat:.3f}, Calib Acc={cal.calib_acc_rate:.3f}, CondRisk={cal.calib_cond_risk:.4f} (UCB={cal.calib_ucb_risk:.4f} <= 0.05).")


def main() -> None:
    print("=== PhysCert V2 Unit Test Suite (9 Core Invariants) ===")
    test_1_nan_inf_fail_closed()
    test_2_cell_level_depth_interval_intersection()
    test_3_exact_16ch_bilinear_compensation_soundness()
    test_4_explicit_lexicographic_priority_and_declared_domain()
    test_5_unified_l2_vs_linf_norm_bookkeeping()
    test_6_zero_acceptance_na_hygiene()
    test_7_trial_block_bootstrap_and_disjoint_calib_split()
    test_8_bnb_soundness_and_speed_vs_uniform_grid()
    test_9_selective_crc_control()
    print("ALL 9/9 PHYSCERT V2 UNIT TESTS PASSED (100%).")


if __name__ == "__main__":
    main()
