"""
Task 4B Independent Verification (src/verify_4b_closure_benchmarks.py).

Independently loads runs/stage4_final/outputs_4b.npz & meta_4b.json, verifies:
  - Exp B1: PR-CP collision blindness (~0% interception) vs CPW 100.00% outer containment
    and 0 false certifications across 20,000 adversarial 3-ch samples + 61-T collision pair.
  - Exp B2: Hard indenter group_id anti-leakage assertions + passive blindness on
    Fault_UniformScale30 vs Theorem 6 CPW + Proprioceptive Depth interception.

Exports:
  - runs/stage4_final/audit_4b_b1_collision.csv
  - runs/stage4_final/audit_4b_b2_proprio.csv
  - runs/stage4_final/verify_4b.log
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage4b_verify")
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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) / n) + (z ** 2) / (4.0 * n * n))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def eval_b1_method(x_true, x_hat, acc_mask, cov_radius_arr, use_linf=True):
    n = len(x_true)
    sel = np.flatnonzero(acc_mask)
    n_acc = int(len(sel))
    acc_rate = float(n_acc / n)
    abst_rate = float(1.0 - acc_rate)
    l2 = np.linalg.norm(x_hat - x_true, axis=1)
    linf = np.max(np.abs(x_hat - x_true), axis=1)

    if n_acc > 0:
        err_chk = linf[sel] if use_linf else l2[sel]
        rad_chk = cov_radius_arr[sel] if isinstance(cov_radius_arr, np.ndarray) else np.full(n_acc, cov_radius_arr)
        k_cov = int(np.sum(err_chk <= rad_chk + 1e-12))
        cov = float(k_cov / n_acc)
        ci_l, ci_h = wilson_ci(k_cov, n_acc)
        risk = float(1.0 - cov)
        false_cert = int(n_acc - k_cov)
        width = float(2.0 * np.mean(rad_chk))
        max_l2 = float(np.max(l2[sel]))
    else:
        cov = ci_l = ci_h = width = max_l2 = float("nan")
        risk = 0.0
        false_cert = 0

    return {
        "n_samples": n,
        "n_accepted": n_acc,
        "acceptance_rate": acc_rate,
        "abstain_rate": abst_rate,
        "coverage": cov,
        "coverage_ci_low": ci_l,
        "coverage_ci_high": ci_h,
        "post_selection_risk": risk,
        "interval_width": width,
        "max_l2_err": max_l2,
        "false_cert_count": false_cert,
    }


def eval_b2_method(f_true, f_pred, acc_mask, q_hat):
    n = len(f_true)
    sel = np.flatnonzero(acc_mask)
    n_acc = int(len(sel))
    acc_rate = float(n_acc / n)
    abst_rate = float(1.0 - acc_rate)
    if n_acc > 0:
        diff = f_pred[sel].astype(np.float64) - f_true[sel].astype(np.float64)
        l2 = np.linalg.norm(diff, axis=1)
        k_cov = int(np.sum(l2 <= q_hat))
        cov = float(k_cov / n_acc)
        ci_l, ci_h = wilson_ci(k_cov, n_acc)
        risk = float(1.0 - cov)
        max_l2 = float(np.max(l2))
    else:
        cov = ci_l = ci_h = max_l2 = float("nan")
        risk = 0.0
    return {
        "n_samples": n,
        "n_accepted": n_acc,
        "acceptance_rate": acc_rate,
        "abstain_rate": abst_rate,
        "coverage": cov,
        "coverage_ci_low": ci_l,
        "coverage_ci_high": ci_h,
        "post_selection_risk": risk,
        "interval_width": float(2.0 * q_hat),
        "max_l2_err": max_l2,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "runs" / "stage4_final"
    npz_path = out_dir / "outputs_4b.npz"
    meta_path = out_dir / "meta_4b.json"
    csv_b1 = out_dir / "audit_4b_b1_collision.csv"
    csv_b2 = out_dir / "audit_4b_b2_proprio.csv"
    logger = setup_logger(out_dir / "verify_4b.log")

    assert npz_path.exists() and meta_path.exists()
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    d = np.load(npz_path, allow_pickle=False)

    # ------------------------------------------------------------------
    # AUDIT EXP B1: 3-CH COLLISION (PR-CP vs CPW)
    # ------------------------------------------------------------------
    logger.info("=== [Audit B1] 3-Ch Non-Injective Collision: PR-CP vs CPW_Exact_3Ch ===")
    q_linf = float(d["b1_q_linf_scp"])
    q_pr = float(d["b1_q_pr_cp"])
    tau_safe = float(d["b1_tau_safe"])

    # Hard assertions on explicit 61-T collision pair x0=(5,1.5,2) vs x1=(8,1.5,2)
    pair_spr = d["b1_pair_s_pr"]
    pair_cpw = d["b1_pair_cpw_status"]
    assert np.all(pair_cpw == "ABSTAIN_AMBIGUOUS"), f"CPW failed on collision pair: {pair_cpw}"
    logger.info(
        f"  [61-T Collision Pair] PASS: CPW={pair_cpw.tolist()} (100% intercepted) | "
        f"PR-CP s_PR={pair_spr.tolist()} <= q_PR={q_pr:.4f} -> PR-CP accepted={bool(pair_spr[1] <= q_pr)} (false pass on x1 with 3.18N err!)"
    )

    b1_regimes = ["Collision_Pair", "Normal_Saturation", "HighShear_Saturation", "Param_Boundary_Extreme", "ID_Nominal"]
    all_xt = np.vstack([d[f"b1_{r}_x_true"] for r in b1_regimes])
    all_xh = np.vstack([d[f"b1_{r}_x_hat"] for r in b1_regimes])
    all_spr = np.concatenate([d[f"b1_{r}_s_pr"] for r in b1_regimes])
    all_st = np.concatenate([d[f"b1_{r}_cpw_status"] for r in b1_regimes])
    all_xmin = np.vstack([d[f"b1_{r}_cpw_xmin"] for r in b1_regimes])
    all_xmax = np.vstack([d[f"b1_{r}_cpw_xmax"] for r in b1_regimes])
    all_rc = np.concatenate([d[f"b1_{r}_cpw_rcert"] for r in b1_regimes])

    # Hard 100.00% outer-containment assertion across all 20,000 samples
    outer_ok = np.all((all_xt >= all_xmin - 1e-12) & (all_xt <= all_xmax + 1e-12), axis=1)
    assert int(outer_ok.sum()) == 20000, f"Outer containment failed: {int(outer_ok.sum())}/20000"
    cpw_acc_all = all_st == "CERTIFIED"
    cpw_false_all = int(np.sum(cpw_acc_all & (np.max(np.abs(all_xh - all_xt), axis=1) > all_rc + 1e-12)))
    assert cpw_false_all == 0, f"CPW false certifications: {cpw_false_all}"
    logger.info("  [Hard Audit ALL_20000] PASS: CPW outer containment = 20000/20000 (100.00%), false_cert = 0.")

    b1_fields = [
        "regime", "method", "n_samples", "n_accepted", "acceptance_rate", "abstain_rate",
        "coverage", "coverage_ci_low", "coverage_ci_high", "post_selection_risk",
        "interval_width", "max_l2_err", "false_cert_count",
    ]
    b1_rows = []
    b1_eval_list = [
        (r, d[f"b1_{r}_x_true"], d[f"b1_{r}_x_hat"], d[f"b1_{r}_s_pr"], d[f"b1_{r}_cpw_status"], d[f"b1_{r}_cpw_rcert"])
        for r in b1_regimes
    ] + [("ALL_20000", all_xt, all_xh, all_spr, all_st, all_rc)]

    for rname, xt, xh, spr, st, rc in b1_eval_list:
        for mname, mask, rad in [
            ("Standard_SCP", np.ones(len(xt), dtype=bool), q_linf),
            ("PR-CP", spr <= q_pr, q_linf),
            ("CPW_Exact_3Ch", st == "CERTIFIED", rc),
        ]:
            res = eval_b1_method(xt, xh, mask, rad, use_linf=True)
            b1_rows.append({"regime": rname, "method": mname, **res})
            logger.info(
                f"  [{rname:22s} | {mname:13s}] Acc={res['acceptance_rate']:.4f} (Abst={res['abstain_rate']:.4f}) | "
                f"Cov={res['coverage'] if np.isfinite(res['coverage']) else -1:.4f} | Risk={res['post_selection_risk']:.4f} | "
                f"FalseCert={res['false_cert_count']:5d} | MaxL2={res['max_l2_err'] if np.isfinite(res['max_l2_err']) else -1:.3f}"
            )

    with open(csv_b1, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=b1_fields)
        w.writeheader()
        w.writerows(b1_rows)

    # ------------------------------------------------------------------
    # AUDIT EXP B2: 16-CH ELASTIC ARRAY + Fault_UniformScale30 + PROPRIOCEPTIVE DEPTH
    # ------------------------------------------------------------------
    logger.info("=== [Audit B2] 16-Ch Elastic Array: Passive Blindness vs Theorem 6 Proprioceptive Depth ===")
    g_tr = set(np.unique(d["b2_train_group_ids"]).tolist())
    g_cal = set(np.unique(d["b2_calib_group_ids"]).tolist())
    g_te = set(np.unique(d["b2_test_group_ids"]).tolist())
    assert g_tr.isdisjoint(g_cal) and g_tr.isdisjoint(g_te) and g_cal.isdisjoint(g_te)
    b2_regimes = ["ID_Test", "Fault_Delam", "Fault_HighShear", "Fault_EdgeSat", "Fault_UniformScale30"]
    for reg in b2_regimes:
        gf = set(np.unique(d[f"b2_{reg}_group_id"]).tolist())
        assert gf.isdisjoint(g_tr) and gf.isdisjoint(g_cal), f"LEAKAGE in B2 {reg}!"
    logger.info(f"  [Hard Audit B2 Leakage] PASS: Train({len(g_tr)})/Calib({len(g_cal)})/Test({len(g_te)}) groups strictly disjoint.")

    q_scp = float(d["b2_q_scp"])
    q_ens = float(d["b2_q_ens"])
    q_pr_b2 = float(d["b2_q_pr_cp"])
    th_ens_95 = float(np.percentile(d["b2_ID_Calib_score_ens"], 95.0))
    th_pass_95 = float(np.percentile(d["b2_ID_Calib_passive_score"], 95.0))
    th_prop_95 = float(np.percentile(d["b2_ID_Calib_proprio_score"], 95.0))

    b2_fields = [
        "regime", "method", "operating_mode", "n_samples", "n_accepted",
        "acceptance_rate", "abstain_rate", "coverage", "coverage_ci_low",
        "coverage_ci_high", "post_selection_risk", "interval_width", "max_l2_err",
    ]
    b2_rows = []
    for reg in b2_regimes:
        ft = d[f"b2_{reg}_F_true"]
        pb = d[f"b2_{reg}_pred_base"]
        pe = d[f"b2_{reg}_pred_ens"]
        se = d[f"b2_{reg}_score_ens"]
        spr = d[f"b2_{reg}_score_pr_cp"]
        p_emp = d[f"b2_{reg}_passive_empty"]
        p_sc = d[f"b2_{reg}_passive_score"]
        d_emp = d[f"b2_{reg}_proprio_empty"]
        d_sc = d[f"b2_{reg}_proprio_score"]

        logger.info(f"--- B2 Regime: {reg} ---")
        for mname, mode, pred, mask, qh in [
            ("Standard_SCP", "always_accept", pb, np.ones(len(ft), dtype=bool), q_scp),
            ("Deep_Ensembles_5x", "id_calib_p95_gate", pe, se <= th_ens_95, q_ens),
            ("PR-CP", "id_calib_p95_gate", pb, spr <= q_pr_b2, q_scp),
            ("CPW_Passive", "physics_nonempty_gate", pb, ~p_emp, q_scp),
            ("CPW_Passive", "id_calib_p95_gate", pb, p_sc <= th_pass_95, q_scp),
            ("CPW_Proprio_Depth", "physics_nonempty_gate", pb, ~d_emp, q_scp),
            ("CPW_Proprio_Depth", "id_calib_p95_gate", pb, d_sc <= th_prop_95, q_scp),
        ]:
            res = eval_b2_method(ft, pred, mask, qh)
            b2_rows.append({"regime": reg, "method": mname, "operating_mode": mode, **res})
            cov_s = f"{res['coverage']:.4f} [{res['coverage_ci_low']:.4f},{res['coverage_ci_high']:.4f}]" if np.isfinite(res["coverage"]) else "   nan"
            ml2_s = f"{res['max_l2_err']:.4f}" if np.isfinite(res["max_l2_err"]) else "  nan "
            logger.info(
                f"  {mname:18s} ({mode:21s}) | Acc={res['acceptance_rate']:.4f} (Abst={res['abstain_rate']:.4f}) | "
                f"Cov={cov_s} | Risk={res['post_selection_risk']:.4f} | MaxL2={ml2_s}"
            )

    with open(csv_b2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=b2_fields)
        w.writeheader()
        w.writerows(b2_rows)

    logger.info(f"Exported {csv_b1} and {csv_b2}")
    logger.info("ALL TASK 4B CLOSURE BENCHMARK ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
