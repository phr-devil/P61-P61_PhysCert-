"""
Independent Unit Test Suite for PhysCert V2.2 (V2 + R2 Audit Fixes R01-R08, Q01)
(P61_PhysCert/src/v2/test_v2_invariants.py).

Verifies 100% pass across 14 core invariant & R2 bug-fix tests:
  Test 1  (Fix a): Fail-closed NaN / Inf guard across every input axis and threshold
  Test 2  (Fix b): Cell-level interval intersection for proprioceptive depth delta_z
  Test 3  (Fix c): Exact 16-ch bilinear box-image compensation (zero false pruning)
  Test 4  (Fix d): Explicit lexicographic (tier, score) priority & PhysicalDomainConfig
  Test 5  (Fix e): Unified L_inf vs exact box-corner L_2 radius bookkeeping
  Test 6  (Fix f): Zero-acceptance statistical hygiene (n_acc=0 -> NaN / 'N/A')
  Test 7  (Fix g): Trial block bootstrap 95% CI & disjoint Calib_Fit/Risk split
  Test 8  (Task 2): 3-ch Adaptive BnB 100% outer containment & node reduction
  Test 9  (R01):   Joint force-box x position-box matrix-interval enclosure (vs single-point fallacy)
  Test 10 (R06):   r_cert_l2 NaN/Inf fail-closed guard & strict L2 vs Linf norm scoring contract
  Test 11 (Q01):   Explicit BnB status differentiation (PROVABLY_EMPTY / RESOLVED_FEASIBLE / BUDGET_UNRESOLVED)
  Test 12 (R03/04):Cluster-level Bonferroni Selective CRC on correlated trials & Fit-only candidate grid
  Test 13 (R07):   Hardened exact_3ch_v2_certify rejects NaN / Inf / negative tau_safe (never default CERTIFIED)
  Test 14 (R08):   Strict V1 baseline guard FAILS when any required file is missing (never passes with 0 verified)
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

V2_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_DIR.parent
REPO_ROOT = SRC_DIR.parent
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
    TIER_OOD_OR_INVALID,
    UnifiedCPWV2,
    bilinear_box_output_bounds,
    bilinear_joint_box_output_bounds,
    cell_depth_interval_intersect,
    compute_box_worst_radii,
    evaluate_selective_metrics,
    exact_3ch_v2_certify,
    fmt_risk,
    trial_block_bootstrap_risk_ci,
    verify_v1_baseline_strict,
)
from bnb_set_inversion import (
    Elastic16ChBnBInverter,
    Exact3ChBnBInverter,
    INV_BUDGET_UNRESOLVED,
    INV_PROVABLY_EMPTY,
    INV_RESOLVED_FEASIBLE,
)
from selective_crc import (
    build_candidate_grid_from_fit,
    calibrate_selective_crc,
    split_calib_groups_disjoint,
)


def test_1_nan_inf_fail_closed() -> None:
    w = UnifiedCPWV2(w_preimage=1.0, w_pr=1.0, w_epi=1.0, use_empty_gate=True, norm_type="L2")
    rc_fit = np.array([0.5, 1.0, np.nan, np.inf, 0.8, 0.9])
    emp_fit = np.array([False, False, False, False, False, True])
    dm_fit = np.array([0.1, 0.2, np.nan, 0.3, 0.2, 2.0])
    spr_fit = np.array([0.2, 0.4, 0.3, np.inf, 0.5, 1.0])
    epi_fit = np.array([0.1, 0.2, 0.15, 0.25, np.nan, 0.5])
    scales = w.fit_scales(rc_fit, emp_fit, dm_fit, spr_fit, epi_fit)
    assert np.isfinite(scales.tau_phys) and np.isfinite(scales.tau_pr) and np.isfinite(scales.tau_epi)

    rc = np.array([0.2, np.nan, 0.2, 0.2, 0.2, np.inf, 5.0])
    emp = np.array([False, False, False, False, False, True, False])
    dm = np.array([0.05, 0.05, 0.05, 0.05, -np.inf, 1.5, 0.05])
    spr = np.array([0.1, 0.1, np.nan, 0.1, 0.1, 0.5, 0.1])
    epi = np.array([0.05, 0.05, 0.05, np.inf, 0.05, 0.1, 0.05])

    out = w.score_and_decide(lambda_safe=1.0, r_cert=rc, empty_phys=emp, d_min=dm, s_pr=spr, u_epi=epi)
    assert out.status[0] == STATUS_CERTIFIED and out.accepted[0]
    for idx in (1, 2, 3, 4, 5):
        assert out.status[idx] == STATUS_ABSTAIN_OOD_PHYSICS and not out.accepted[idx] and out.tier[idx] == TIER_OOD_OR_INVALID
    assert out.status[6] == STATUS_ABSTAIN_AMBIGUOUS and out.tier[6] == TIER_AMBIGUOUS

    for bad_lam in (float("nan"), float("inf"), -0.1):
        out_bad = w.score_and_decide(lambda_safe=bad_lam, r_cert=rc, empty_phys=emp, d_min=dm, s_pr=spr, u_epi=epi)
        assert np.all(out_bad.status == STATUS_ABSTAIN_OOD_PHYSICS) and not np.any(out_bad.accepted)
    print("[Test 1] PASS: Fail-closed NaN/Inf/negative-lambda guard verified.")


def test_2_cell_level_depth_interval_intersection() -> None:
    cell_lo = np.array([1.00, 1.90, 2.60])
    cell_hi = np.array([1.80, 2.10, 3.00])
    ok, nlo, nhi = cell_depth_interval_intersect(cell_lo, cell_hi, delta_z=1.025, k_min=2.0, k_max=2.43902439)
    assert ok.tolist() == [False, True, False]
    assert abs(nlo[1] - 2.05) < 1e-6 and abs(nhi[1] - 2.10) < 1e-6
    for bad_dz in (float("nan"), float("inf"), 0.0, -0.5):
        ok_bad, _, _ = cell_depth_interval_intersect(cell_lo, cell_hi, delta_z=bad_dz, k_min=1.8, k_max=2.2)
        assert not np.any(ok_bad)
    print("[Test 2] PASS: Cell-level depth interval intersection & clipping verified.")


def test_3_exact_16ch_bilinear_compensation_soundness() -> None:
    rng = np.random.default_rng(123)
    A = rng.normal(0.0, 2.0, size=(16, 3))
    b = rng.normal(0.0, 0.5, size=(16,))
    sat = 10.0
    box_lo = np.array([[-1.0, -0.5, 1.0]])
    box_hi = np.array([[0.8, 1.2, 2.6]])
    h_lo, h_hi = bilinear_box_output_bounds(A, b, box_lo, box_hi, sat_bound=sat)
    pts = rng.uniform(box_lo[0], box_hi[0], size=(500, 3))
    y_exact = np.clip(pts @ A.T + b[None, :], -sat, sat)
    assert np.all(y_exact >= h_lo - 1e-11) and np.all(y_exact <= h_hi + 1e-11)
    print("[Test 3] PASS: Exact 16-ch bilinear box-image compensation encloses 500/500 points.")


def test_4_explicit_lexicographic_priority_and_declared_domain() -> None:
    w = UnifiedCPWV2(w_preimage=1.0, w_pr=0.0, w_epi=0.0, use_empty_gate=True, norm_type="Linf")
    w.fit_scales(np.array([1.0, 1.0]), np.array([False, False]), np.array([1.0, 1.0]), None, None)
    out = w.score_and_decide(
        lambda_safe=1.0,
        r_cert=np.array([0.5, 5000.0, np.inf, 0.2]),
        empty_phys=np.array([False, False, True, False]),
        d_min=np.array([0.1, 0.1, 0.01, 0.1]),
    )
    order = UnifiedCPWV2.lexicographic_argsort(out)
    assert order.tolist() == [3, 0, 1, 2]
    dom = PhysicalDomainConfig(name="3ch_declared", f_min=(0.0, -6.0, -6.0), f_max=(12.0, 6.0, 6.0), mu_max=0.6)
    lo, hi = dom.as_bounds()
    assert lo.tolist() == [0.0, -6.0, -6.0] and hi.tolist() == [12.0, 6.0, 6.0]
    print("[Test 4] PASS: Explicit lexicographic priority & declared PhysicalDomainConfig verified.")


def test_5_unified_l2_vs_linf_norm_bookkeeping() -> None:
    x_hat = np.array([[1.0, 2.0, 3.0]])
    x_min = np.array([[0.0, 1.0, 2.0]])
    x_max = np.array([[2.0, 3.0, 4.0]])
    r_linf, r_l2 = compute_box_worst_radii(x_hat, x_min, x_max, np.array([False]))
    assert abs(r_linf[0] - 1.0) < 1e-12 and abs(r_l2[0] - np.sqrt(3.0)) < 1e-12
    print("[Test 5] PASS: Unified L_inf vs exact box-corner L_2 radius bookkeeping verified.")


def test_6_zero_acceptance_na_hygiene() -> None:
    yt = np.zeros((100, 3))
    yp = np.ones((100, 3)) * 5.0
    acc_zero = np.zeros(100, dtype=bool)
    m = evaluate_selective_metrics(yt, yp, acc_zero, eps_safe=1.0, norm_type="L2", group_ids=np.arange(100) // 10)
    assert m["n_accepted"] == 0 and np.isnan(m["cond_risk"]) and m["cond_risk_display"] == "N/A" and fmt_risk(m["cond_risk"]) == "N/A"
    print("[Test 6] PASS: Zero-acceptance conditional risk strictly returns NaN / 'N/A'.")


def test_7_trial_block_bootstrap_and_disjoint_calib_split() -> None:
    gids = np.repeat([f"trial_{i:02d}" for i in range(40)], 50)
    fail = np.zeros(2000, dtype=bool)
    fail[:200] = True
    acc = np.ones(2000, dtype=bool)
    b_lo, b_hi = trial_block_bootstrap_risk_ci(fail, acc, gids, n_boot=500, seed=42)
    m = evaluate_selective_metrics(np.zeros((2000, 3)), np.where(fail[:, None], 2.0, 0.0), acc, eps_safe=1.0, group_ids=gids)
    assert b_lo <= 0.10 <= b_hi and (b_hi - b_lo) > 2.0 * (m["wilson_risk_ci_high"] - m["wilson_risk_ci_low"])
    idx_fit, idx_risk = split_calib_groups_disjoint(gids, fit_fraction=0.5, seed=2026)
    assert set(gids[idx_fit]).isdisjoint(set(gids[idx_risk]))
    print("[Test 7] PASS: Trial block bootstrap CI & disjoint Calib_Fit/Risk split verified.")


def test_8_bnb_soundness_and_speed_vs_uniform_grid() -> None:
    cfg = CPW3ChConfig()
    dom = PhysicalDomainConfig(name="3ch_rated", f_min=(0.0, -7.2, -7.2), f_max=(12.0, 7.2, 7.2), mu_max=cfg.mu)
    inv3 = Exact3ChBnBInverter(cfg, dom)
    rng = np.random.default_rng(7)
    x_true = np.vstack([
        np.array([[5.0, 1.5, 2.0], [8.0, 1.5, 2.0]]),
        np.column_stack([rng.uniform(0.5, 8.0, 48), rng.uniform(-2.0, 2.0, 48), rng.uniform(-2.0, 2.0, 48)]),
    ])
    t_norm = np.hypot(x_true[:, 1], x_true[:, 2])
    scale = np.minimum(1.0, (cfg.mu * 0.95 * x_true[:, 0]) / np.maximum(t_norm, 1e-9))
    x_true[:, 1] *= scale; x_true[:, 2] *= scale
    y_obs = forward_3ch(x_true, 1.0, 0.0, 0.0, 1.0, 1.0, np.zeros((50, 3)), cfg)
    x_hat = x_true.copy(); x_hat[1, 0] = 5.0
    res_bnb = inv3.solve_bnb(y_obs, x_hat, tol_width=0.05)
    res_uni = inv3.solve_uniform_grid(y_obs, x_hat, grid_shape=(21, 21, 21))
    assert np.all((x_true >= res_bnb.x_min - 1e-9) & (x_true <= res_bnb.x_max + 1e-9))
    assert res_bnb.r_linf[1] > 1.0 and res_bnb.nodes_eval.mean() < 0.15 * res_uni.nodes_eval.mean()
    print("[Test 8] PASS: 3-ch BnB 100% outer containment & >6.5x node reduction verified.")


def test_9_r01_joint_force_position_matrix_interval() -> None:
    """R01: Joint matrix-interval [A_min, A_max] * [box_lo, box_hi] + [b_min, b_max] encloses ALL (A, b, x)."""
    rng = np.random.default_rng(321)
    A0 = rng.normal(0.0, 1.5, size=(16, 3))
    dA = rng.uniform(0.1, 0.5, size=(16, 3))
    b0 = rng.normal(0.0, 0.3, size=(16,))
    db = rng.uniform(0.05, 0.2, size=(16,))
    A_min, A_max = A0 - dA, A0 + dA
    b_min, b_max = b0 - db, b0 + db
    box_lo = np.array([[-1.5, -1.0, 0.5]])
    box_hi = np.array([[1.2, 1.5, 4.0]])
    h_lo, h_hi = bilinear_joint_box_output_bounds(A_min, A_max, b_min, b_max, box_lo, box_hi, sat_bound=10.0)

    # Sample 500 random triples (A, b, x) simultaneously across BOTH position matrix box & force box
    for _ in range(500):
        A_s = rng.uniform(A_min, A_max)
        b_s = rng.uniform(b_min, b_max)
        x_s = rng.uniform(box_lo[0], box_hi[0])
        y_s = np.clip(A_s @ x_s + b_s, -10.0, 10.0)
        assert np.all(y_s >= h_lo[0] - 1e-11) and np.all(y_s <= h_hi[0] + 1e-11)
    print("[Test 9] PASS (R01): Joint force-box x position-box matrix-interval encloses 500/500 joint draws.")


def test_10_r06_rcert_l2_nan_guard_and_norm_contract() -> None:
    """R06: Non-finite r_cert_l2 must trigger ABSTAIN_OOD_PHYSICS; L2 vs Linf must score different norms."""
    # Check 1: finite r_cert (Linf) but NaN / Inf in r_cert_l2 MUST fail closed!
    w_l2 = UnifiedCPWV2(w_preimage=1.0, w_pr=0.0, w_epi=0.0, use_empty_gate=True, norm_type="L2")
    w_l2.fit_scales(
        r_cert_fit=np.array([1.0, 1.0]), empty_fit=np.array([False, False]),
        d_min_fit=np.array([0.1, 0.1]), s_pr_fit=None, u_epi_fit=None,
        r_cert_l2_fit=np.array([2.0, 2.0]),
    )
    assert abs(w_l2.scales.tau_phys - 2.0) < 1e-9, f"L2 fit_scales did not use r_cert_l2: {w_l2.scales.tau_phys}"

    out = w_l2.score_and_decide(
        lambda_safe=1.0,
        r_cert=np.array([0.5, 0.5, 0.5, 0.5]),
        r_cert_l2=np.array([1.5, np.nan, np.inf, 2.5]),
        empty_phys=np.array([False, False, False, False]),
        d_min=np.array([0.1, 0.1, 0.1, 0.1]),
    )
    assert out.status[0] == STATUS_CERTIFIED and abs(out.active_radius[0] - 1.5) < 1e-9
    assert out.status[1] == STATUS_ABSTAIN_OOD_PHYSICS and out.invalid_input[1]
    assert out.status[2] == STATUS_ABSTAIN_OOD_PHYSICS and out.invalid_input[2]
    assert out.status[3] == STATUS_ABSTAIN_AMBIGUOUS  # 2.5 / 2.0 = 1.25 > 1.0 even though r_cert(Linf)=0.5!
    print("[Test 10] PASS (R06): r_cert_l2 NaN/Inf fail-closed guard & strict L2/Linf norm contract verified.")


def test_11_q01_bnb_resolution_status_differentiation() -> None:
    """Q01: BnB explicitly distinguishes PROVABLY_EMPTY, RESOLVED_FEASIBLE, and BUDGET_UNRESOLVED."""
    dom = PhysicalDomainConfig(name="16ch", f_min=(-3.5, -3.5, 0.0), f_max=(3.5, 3.5, 6.0))
    inv = Elastic16ChBnBInverter(dom, delta_cal=np.full(16, 0.2), sat_bound=10.0)
    rng = np.random.default_rng(11)
    A = rng.normal(0.0, 1.0, size=(3, 16, 3))
    b = np.zeros((3, 16))
    x_valid = np.array([0.5, -0.5, 2.0])
    y_feas = np.clip(A[0] @ x_valid, -10.0, 10.0)
    y_ood = np.full(16, 50.0)  # Provably impossible (> sat_bound + delta_cal)
    Y = np.vstack([y_feas, y_ood, y_feas])
    Xh = np.tile(x_valid, (3, 1))

    # Tight budget (max_depth=2) forces BUDGET_UNRESOLVED on feasible rows while still proving OOD empty
    res_tight = inv.solve_bnb(A, b, Y, Xh, max_depth=2, tol_width=0.05)
    assert res_tight.inv_status[0] == INV_BUDGET_UNRESOLVED and res_tight.budget_unresolved[0]
    assert res_tight.inv_status[1] == INV_PROVABLY_EMPTY and res_tight.empty[1]
    # Generous budget resolves feasible row cleanly
    res_full = inv.solve_bnb(A[:1], b[:1], Y[:1], Xh[:1], max_depth=22, tol_width=0.1, max_active=512)
    assert res_full.inv_status[0] == INV_RESOLVED_FEASIBLE and not res_full.budget_unresolved[0]
    print("[Test 11] PASS (Q01): Explicit PROVABLY_EMPTY / RESOLVED_FEASIBLE / BUDGET_UNRESOLVED states verified.")


def test_12_r03_r04_cluster_bonferroni_selective_crc() -> None:
    """R03/R04: Cluster-level Bonferroni Selective CRC accounts for intra-trial correlation & Fit-only grid."""
    rng = np.random.default_rng(77)
    # 30 independent trials x 40 correlated frames = 1,200 frames (Fit: 15 trials, Risk: 15 trials)
    gids = np.repeat([f"g_{i:02d}" for i in range(30)], 40)
    scores = rng.uniform(0.0, 2.0, size=len(gids))
    # Trial-level failure correlated within trial
    err_mag = 0.35 * scores + rng.exponential(0.08, size=len(gids))
    yt = np.zeros((len(gids), 3))
    yp = np.column_stack([err_mag, np.zeros(len(gids)), np.zeros(len(gids))])

    idx_fit, idx_risk = split_calib_groups_disjoint(gids, fit_fraction=0.5, seed=42)
    cands = build_candidate_grid_from_fit(scores[idx_fit], n_grid=15)
    cal = calibrate_selective_crc(
        scores[idx_risk], yt[idx_risk], yp[idx_risk],
        eps_safe=0.60, delta_target=0.05, norm_type="L2",
        candidate_grid=cands, group_ids_risk=gids[idx_risk],
        mode="cluster_bonferroni", gamma=0.05, min_active_groups=5,
    )
    assert cal.feasible and cal.n_candidates_tested == len(cands)
    assert abs(cal.gamma_adj - (0.05 / len(cands))) < 1e-12
    assert cal.calib_cond_risk <= 0.05 and cal.calib_ucb_risk <= 0.05 + 1e-9
    print(f"[Test 12] PASS (R03/R04): Cluster Bonferroni CRC (G={cal.calib_n_groups}, K={cal.n_candidates_tested}, gamma_adj={cal.gamma_adj:.4f}) verified.")


def test_13_r07_exact_3ch_v2_nonfinite_tau_fail_closed() -> None:
    """R07: Hardened exact_3ch_v2_certify must reject NaN/Inf/negative tau_safe and NaN inputs."""
    cfg = CPW3ChConfig()
    x_nom = np.array([[2.0, 0.3, -0.2], [8.0, 1.5, 2.0]])
    y_nom = forward_3ch(x_nom, 1.0, 0.0, 0.0, 1.0, 1.0, np.zeros((2, 3)), cfg)
    xh = np.array([[2.0, 0.3, -0.2], [5.0, 1.5, 2.0]])

    # Nominal finite tau_safe=1.0 certifies nominal x0 and flags saturated collision x1 as ABSTAIN_AMBIGUOUS
    res_ok = exact_3ch_v2_certify(y_nom, xh, tau_safe=1.0, cfg=cfg, norm_type="Linf")
    assert res_ok["status"][0] == STATUS_CERTIFIED and res_ok["status"][1] == STATUS_ABSTAIN_AMBIGUOUS

    # Non-finite or negative tau_safe MUST force 100% ABSTAIN_OOD_PHYSICS (never default CERTIFIED!)
    for bad_tau in (float("nan"), float("inf"), float("-inf"), -1.0):
        res_bad = exact_3ch_v2_certify(y_nom, xh, tau_safe=bad_tau, cfg=cfg)
        assert np.all(res_bad["status"] == STATUS_ABSTAIN_OOD_PHYSICS) and not np.any(res_bad["accepted"])

    # Non-finite y or x_hat row must fail closed
    y_nan = y_nom.copy(); y_nan[0, 0] = np.nan
    res_yn = exact_3ch_v2_certify(y_nan, xh, tau_safe=1.0, cfg=cfg)
    assert res_yn["status"][0] == STATUS_ABSTAIN_OOD_PHYSICS and not res_yn["accepted"][0]
    print("[Test 13] PASS (R07): exact_3ch_v2_certify fail-closed on NaN/Inf/negative tau_safe & NaN obs verified.")


def test_14_r08_v1_guard_fails_on_missing_required_file() -> None:
    """R08: verify_v1_baseline_strict MUST pass on intact repo and FAIL loudly if required V1 file is missing."""
    n_ok, _ = verify_v1_baseline_strict(REPO_ROOT)
    assert n_ok >= 9

    # Simulate broken directory with ONLY SHA256SUMS.txt and NO required CSVs/scripts -> MUST raise FileNotFoundError!
    with tempfile.TemporaryDirectory() as td:
        fake_root = Path(td)
        fake_dir = fake_root / "runs" / "final_manuscript_frozen"
        fake_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "runs" / "final_manuscript_frozen" / "SHA256SUMS.txt", fake_dir / "SHA256SUMS.txt")
        raised = False
        try:
            verify_v1_baseline_strict(fake_root)
        except (FileNotFoundError, AssertionError):
            raised = True
        assert raised, "R08 FAIL: verify_v1_baseline_strict passed with 0 files present!"
    print(f"[Test 14] PASS (R08): Strict V1 guard verified {n_ok} files and fails loudly when required files are missing.")


def main() -> None:
    print("=== PhysCert V2.2 Unit Test Suite (14 Core & R2 Audit Invariants) ===")
    test_1_nan_inf_fail_closed()
    test_2_cell_level_depth_interval_intersection()
    test_3_exact_16ch_bilinear_compensation_soundness()
    test_4_explicit_lexicographic_priority_and_declared_domain()
    test_5_unified_l2_vs_linf_norm_bookkeeping()
    test_6_zero_acceptance_na_hygiene()
    test_7_trial_block_bootstrap_and_disjoint_calib_split()
    test_8_bnb_soundness_and_speed_vs_uniform_grid()
    test_9_r01_joint_force_position_matrix_interval()
    test_10_r06_rcert_l2_nan_guard_and_norm_contract()
    test_11_q01_bnb_resolution_status_differentiation()
    test_12_r03_r04_cluster_bonferroni_selective_crc()
    test_13_r07_exact_3ch_v2_nonfinite_tau_fail_closed()
    test_14_r08_v1_guard_fails_on_missing_required_file()
    print("ALL 14/14 PHYSCERT V2.2 UNIT TESTS PASSED (100%).")


if __name__ == "__main__":
    main()
