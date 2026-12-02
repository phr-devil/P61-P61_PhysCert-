"""
Track 3B (Upgraded) Independent Verification: 16-ch 3D Elastic Fault Interception Audit
(src/verify_3b_fem_faults.py).

Independently reads runs/stage3b_fem_faults/outputs_3b.npz and meta_3b.json,
executes hard anti-leakage assertions on indenter group_ids, verifies Split CP
and PR-CP calibration quantiles, compares Standard_SCP, Deep_Ensembles_5x, PR-CP,
and CPW_Preimage across ID_Test, Fault_Delam, Fault_HighShear, and Fault_EdgeSat,
and exports:
  - runs/stage3b_fem_faults/verified_3b_metrics.csv
  - runs/stage3b_fem_faults/verify_3b.log
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage3b_fem_verify")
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


def compute_auroc(labels_binary: np.ndarray, scores: np.ndarray) -> float:
    labels = labels_binary.astype(np.int64)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = labels[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[l_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def eval_subset(f_true: np.ndarray, f_pred: np.ndarray, acc_mask: np.ndarray, q_hat: float, scores: np.ndarray = None) -> dict:
    n = len(f_true)
    sel = np.flatnonzero(acc_mask)
    n_acc = int(len(sel))
    acc_rate = float(n_acc / n)
    all_l2 = np.linalg.norm(f_pred.astype(np.float64) - f_true.astype(np.float64), axis=1)
    auroc = compute_auroc(all_l2 > q_hat, scores) if scores is not None else float("nan")

    if n_acc > 0:
        diff = f_pred[sel].astype(np.float64) - f_true[sel].astype(np.float64)
        l2 = np.linalg.norm(diff, axis=1)
        k_cov = int((l2 <= q_hat).sum())
        cov = float(k_cov / n_acc)
        ci_l, ci_h = wilson_ci(k_cov, n_acc)
        risk = float(1.0 - cov)
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        max_l2 = float(np.max(l2))
    else:
        cov = ci_l = ci_h = risk = mae = rmse = max_l2 = float("nan")

    return {
        "n_samples": n,
        "n_accepted": n_acc,
        "acceptance_rate": acc_rate,
        "abstain_rate": float(1.0 - acc_rate),
        "coverage": cov,
        "coverage_ci_low": ci_l,
        "coverage_ci_high": ci_h,
        "post_selection_risk": risk,
        "interval_width": float(2.0 * q_hat),
        "mae": mae,
        "rmse": rmse,
        "max_l2_err": max_l2,
        "auroc_failure": auroc,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "stage3b_fem_faults"
    npz_path = run_dir / "outputs_3b.npz"
    meta_path = run_dir / "meta_3b.json"
    csv_path = run_dir / "verified_3b_metrics.csv"
    log_path = run_dir / "verify_3b.log"

    logger = setup_logger(log_path)
    logger.info("=== P61 Track 3B (Upgraded): Independent Audit & Fault Interception Verification ===")

    assert npz_path.exists() and meta_path.exists()
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    d = np.load(npz_path, allow_pickle=False)

    # 1. Hard anti-leakage group assertions
    g_tr = set(np.unique(d["train_group_ids"]).tolist())
    g_cal = set(np.unique(d["calib_group_ids"]).tolist())
    g_te = set(np.unique(d["test_group_ids"]).tolist())
    assert g_tr.isdisjoint(g_cal) and g_tr.isdisjoint(g_te) and g_cal.isdisjoint(g_te)
    for fname in ["Fault_Delam", "Fault_HighShear", "Fault_EdgeSat"]:
        gf = set(np.unique(d[f"{fname}_group_id"]).tolist())
        assert gf.isdisjoint(g_tr) and gf.isdisjoint(g_cal), f"LEAKAGE in {fname}!"
    logger.info(
        f"[Audit 1] PASS: Strict indenter group_id disjointness verified "
        f"(Train={len(g_tr)}, Calib={len(g_cal)}, Test/Faults={len(g_te)} groups)."
    )

    # 2. Independently recompute Split CP & PR-CP calibration quantiles on ID_Calib
    alpha = float(meta["conformal"]["alpha"])
    def recomp_q(ft, fp):
        sc = np.sort(np.linalg.norm(fp.astype(np.float64) - ft.astype(np.float64), axis=1))
        return float(sc[int(np.ceil((len(sc) + 1) * (1.0 - alpha))) - 1])

    q_scp = recomp_q(d["ID_Calib_F_true"], d["ID_Calib_pred_base"])
    q_ens = recomp_q(d["ID_Calib_F_true"], d["ID_Calib_pred_ens"])
    pr_cal = np.sort(d["ID_Calib_score_pr_cp"].astype(np.float64))
    q_pr = float(pr_cal[int(np.ceil((len(pr_cal) + 1) * (1.0 - alpha))) - 1])
    assert abs(q_scp - float(meta["conformal"]["q_hat_scp"])) < 1e-5
    assert abs(q_ens - float(meta["conformal"]["q_hat_ens"])) < 1e-5
    assert abs(q_pr - float(meta["conformal"]["q_hat_pr_cp"])) < 1e-5
    logger.info(f"[Audit 2] PASS: q_scp={q_scp:.4f} N, q_ens={q_ens:.4f} N, q_pr_cp={q_pr:.4f} V")

    # 3. ID_Calib 95% operating thresholds (strictly calibrated on ID_Calib)
    th_ens_95 = float(np.percentile(d["ID_Calib_score_ens"], 95.0))
    th_cpw_95 = float(np.percentile(d["ID_Calib_cpw_score"], 95.0))
    logger.info(
        f"[Audit 3] ID_Calib P95 gates: DeepEns={th_ens_95:.4f} N, PR-CP={q_pr:.4f} V, "
        f"CPW_Preimage={th_cpw_95:.4f}, CPW_EmptyGate ID_Calib Acc={(~d['ID_Calib_cpw_empty']).mean():.4f}"
    )

    eval_names = ["ID_Test", "Fault_Delam", "Fault_HighShear", "Fault_EdgeSat"]
    fieldnames = [
        "regime", "method", "operating_mode", "n_samples", "n_accepted",
        "acceptance_rate", "abstain_rate", "coverage", "coverage_ci_low",
        "coverage_ci_high", "post_selection_risk", "interval_width",
        "mae", "rmse", "max_l2_err", "auroc_failure",
    ]
    rows = []

    logger.info("[Audit 4] Quantitative Comparison Across ID_Test & 3 Hidden Physical Faults:")
    for reg in eval_names:
        ft = d[f"{reg}_F_true"]
        pb = d[f"{reg}_pred_base"]
        pe = d[f"{reg}_pred_ens"]
        se = d[f"{reg}_score_ens"]
        spr = d[f"{reg}_score_pr_cp"]
        cpw_sc = d[f"{reg}_cpw_score"]
        cpw_emp = d[f"{reg}_cpw_empty"]

        configs = [
            ("Standard_SCP", "always_accept", pb, np.ones(len(ft), dtype=bool), q_scp, None),
            ("Deep_Ensembles_5x", "id_calib_p95_gate", pe, se <= th_ens_95, q_ens, se),
            ("PR-CP", "id_calib_p95_gate", pb, spr <= q_pr, q_scp, spr),
            ("CPW_Preimage", "physics_nonempty_gate", pb, ~cpw_emp, q_scp, cpw_sc),
            ("CPW_Preimage", "id_calib_p95_gate", pb, cpw_sc <= th_cpw_95, q_scp, cpw_sc),
        ]
        logger.info(f"--- Regime: {reg} ---")
        for mname, mode, pred, mask, qh, sc in configs:
            r = eval_subset(ft, pred, mask, qh, sc)
            rows.append({"regime": reg, "method": mname, "operating_mode": mode, **r})
            au_str = f"{r['auroc_failure']:.4f}" if np.isfinite(r["auroc_failure"]) else "  nan "
            cov_str = f"{r['coverage']:.4f} [{r['coverage_ci_low']:.4f},{r['coverage_ci_high']:.4f}]" if np.isfinite(r["coverage"]) else "   nan"
            risk_str = f"{r['post_selection_risk']:.4f}" if np.isfinite(r["post_selection_risk"]) else "  nan "
            ml2_str = f"{r['max_l2_err']:.4f}" if np.isfinite(r["max_l2_err"]) else "  nan "
            logger.info(
                f"  {mname:18s} ({mode:21s}) | Acc={r['acceptance_rate']:.4f} (Abst={r['abstain_rate']:.4f}) | "
                f"Cov={cov_str} | Risk={risk_str} | MaxL2={ml2_str} | AUROC={au_str}"
            )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    logger.info(f"Exported Track 3B verified metrics to: {csv_path}")
    logger.info("ALL TRACK 3B ANTI-LEAKAGE AND VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
