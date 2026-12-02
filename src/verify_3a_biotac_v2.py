"""
Track 3A (Upgraded) Independent Verification: 6-Method Comparison + 2x2 Ablation
(src/verify_3a_biotac_v2.py).

Independently loads runs/stage3a_biotac_v2/outputs_3a.npz and meta_3a.json,
executes hard 4-way anti-leakage assertions on group_id & object_id, verifies
Split CP & PR-CP calibration quantiles, and exports:
  - runs/stage3a_biotac_v2/verified_3a_curves.csv  (6 methods x 5 acceptance anchors)
  - runs/stage3a_biotac_v2/ablation_2x2.csv        (2x2 factorial ablation)
  - runs/stage3a_biotac_v2/verify_3a.log
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np


ACCEPTANCE_ANCHORS = [1.00, 0.90, 0.80, 0.70, 0.50]


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage3a_verify")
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


def eval_at_acceptance(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray, q_hat: float, target_acc: float) -> dict:
    n = len(y_true)
    m = max(1, int(round(target_acc * n)))
    if m >= n:
        sel = np.arange(n)
        thresh = float("inf")
    else:
        order = np.argsort(scores, kind="mergesort")
        sel = order[:m]
        thresh = float(scores[order[m - 1]])

    diff = y_pred[sel].astype(np.float64) - y_true[sel].astype(np.float64)
    l2_err = np.linalg.norm(diff, axis=1)
    k_cov = int((l2_err <= q_hat).sum())
    cov = float(k_cov / len(sel))
    ci_l, ci_h = wilson_ci(k_cov, len(sel))
    return {
        "n_total": int(n),
        "n_accepted": int(len(sel)),
        "target_acceptance": float(target_acc),
        "actual_acceptance_rate": float(len(sel) / n),
        "score_threshold": thresh,
        "coverage": cov,
        "coverage_ci_low": ci_l,
        "coverage_ci_high": ci_h,
        "post_selection_risk": float(1.0 - cov),
        "interval_width": float(2.0 * q_hat),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "max_l2_err": float(np.max(l2_err)),
    }


def eval_deploy_fixed(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray, q_hat: float, thresh: float) -> dict:
    sel = np.flatnonzero(scores <= thresh)
    n = len(y_true)
    if len(sel) == 0:
        return {"acc": 0.0, "cov": float("nan"), "risk": float("nan"), "max_l2": float("nan")}
    l2 = np.linalg.norm(y_pred[sel].astype(np.float64) - y_true[sel].astype(np.float64), axis=1)
    cov = float(np.mean(l2 <= q_hat))
    return {"acc": float(len(sel) / n), "cov": cov, "risk": float(1.0 - cov), "max_l2": float(np.max(l2))}


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "stage3a_biotac_v2"
    npz_path = run_dir / "outputs_3a.npz"
    meta_path = run_dir / "meta_3a.json"
    curves_csv = run_dir / "verified_3a_curves.csv"
    ablation_csv = run_dir / "ablation_2x2.csv"
    log_path = run_dir / "verify_3a.log"

    logger = setup_logger(log_path)
    logger.info("=== P61 Track 3A (Upgraded): Independent 6-Method & 2x2 Ablation Audit ===")

    assert npz_path.exists() and meta_path.exists()
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    d = np.load(npz_path, allow_pickle=False)

    # 1. Hard 4-way anti-leakage assertions
    all_gid = d["all_group_id"]
    all_oid = d["all_object_id"]
    all_split = d["all_split"]
    split_indices = {
        "ID_Train": d["idx_id_train"],
        "ID_Calib": d["idx_id_calib"],
        "ID_Test": d["idx_id_test"],
        "OOD_CrossObj": d["idx_ood_cross_obj"],
    }
    gsets = {}
    for sname, idx in split_indices.items():
        assert len(idx) > 0 and np.all(all_split[idx] == sname)
        gsets[sname] = set(np.unique(all_gid[idx]).tolist())

    names = ["ID_Train", "ID_Calib", "ID_Test", "OOD_CrossObj"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = names[i], names[j]
            assert len(gsets[s1].intersection(gsets[s2])) == 0, f"LEAKAGE between {s1} and {s2}"
            logger.info(f"  PASS: |group_id({s1}) n group_id({s2})| == 0 ({len(gsets[s1])} vs {len(gsets[s2])})")
    id_objs = set(np.unique(all_oid[np.concatenate([split_indices["ID_Train"], split_indices["ID_Calib"], split_indices["ID_Test"]])]).tolist())
    ood_objs = set(np.unique(all_oid[split_indices["OOD_CrossObj"]]).tolist())
    assert id_objs.isdisjoint(ood_objs)
    logger.info("  PASS: |object_id(ID_*) n object_id(OOD_CrossObj)| == 0")

    # 2. Verify conformal quantiles
    y_true_ev = d["y_true_ev"]
    y_pred_base_ev = d["y_pred_base_ev"]
    y_pred_ens_ev = d["y_pred_ens_ev"]
    loc_calib = d["eval_calib_local"]
    loc_test = d["eval_test_local"]
    loc_ood = d["eval_ood_local"]
    loc_mat19 = d["eval_mat19_local"]

    alpha = float(meta["conformal"]["alpha"])
    def recomp_q(yt, yp):
        sc = np.sort(np.linalg.norm(yp.astype(np.float64) - yt.astype(np.float64), axis=1))
        k = int(np.ceil((len(sc) + 1) * (1.0 - alpha)))
        return float(sc[k - 1])

    q_scp = recomp_q(y_true_ev[loc_calib], y_pred_base_ev[loc_calib])
    q_ens = recomp_q(y_true_ev[loc_calib], y_pred_ens_ev[loc_calib])
    pr_cal = np.sort(d["score_pr_cp_ev"][loc_calib].astype(np.float64))
    q_pr = float(pr_cal[int(np.ceil((len(pr_cal) + 1) * (1.0 - alpha))) - 1])
    assert abs(q_scp - float(meta["conformal"]["q_hat_scp"])) < 1e-5
    assert abs(q_ens - float(meta["conformal"]["q_hat_ens"])) < 1e-5
    assert abs(q_pr - float(meta["conformal"]["q_hat_pr_cp"])) < 1e-5
    logger.info(f"[Audit 2] PASS: q_scp={q_scp:.4f} N, q_ens={q_ens:.4f} N, q_pr_cp={q_pr:.4f}")

    # 3. 6-Method Risk-Acceptance Curves
    methods_6 = [
        ("Standard_SCP", y_pred_base_ev, None, q_scp),
        ("Deep_Ensembles_5x", y_pred_ens_ev, d["score_ens_ev"], q_ens),
        ("Mahalanobis_OOD", y_pred_base_ev, d["score_maha_ev"], q_scp),
        ("Physics_Residual_CP", y_pred_base_ev, d["score_pr_cp_ev"], q_scp),
        ("CPW_Preimage_Only", y_pred_base_ev, d["score_cpw_preimage_r0"], q_scp),
        ("CPW_Hybrid_v2", y_pred_ens_ev, d["score_hybrid_v2"], q_ens),
    ]
    slices = [("ID_Test", loc_test), ("OOD_CrossObj", loc_ood), ("mat19", loc_mat19)]

    curve_fields = [
        "slice", "method", "n_total", "n_accepted", "target_acceptance",
        "actual_acceptance_rate", "score_threshold", "coverage",
        "coverage_ci_low", "coverage_ci_high", "post_selection_risk",
        "interval_width", "mae", "rmse", "max_l2_err",
    ]
    curve_rows = []
    logger.info("[Audit 3] 6-Method Comparison (Anchors: 100%, 90%, 80%, 70%, 50%) & Failure AUROC:")
    for sl_name, loc in slices:
        yt = y_true_ev[loc]
        logger.info(f"--- Slice: {sl_name} (n={len(loc)}) ---")
        for m_name, yp_ev, sc_ev, qh in methods_6:
            yp = yp_ev[loc]
            if sc_ev is None:
                res = eval_at_acceptance(yt, yp, np.zeros(len(loc)), qh, 1.00)
                curve_rows.append({"slice": sl_name, "method": m_name, **res})
                logger.info(
                    f"  {m_name:22s} | Acc=100% | Cov={res['coverage']:.4f} [{res['coverage_ci_low']:.4f},{res['coverage_ci_high']:.4f}] | "
                    f"Risk={res['post_selection_risk']:.4f} | MaxL2={res['max_l2_err']:.2f}"
                )
            else:
                sc = sc_ev[loc]
                fail_bin = np.linalg.norm(yp.astype(np.float64) - yt.astype(np.float64), axis=1) > qh
                auroc = compute_auroc(fail_bin, sc)
                parts = []
                for acc in ACCEPTANCE_ANCHORS:
                    res = eval_at_acceptance(yt, yp, sc, qh, acc)
                    curve_rows.append({"slice": sl_name, "method": m_name, **res})
                    if acc in (0.90, 0.70, 0.50):
                        parts.append(f"{int(acc*100)}%:Risk={res['post_selection_risk']:.4f}(MaxL2={res['max_l2_err']:.2f})")
                logger.info(f"  {m_name:22s} | AUROC={auroc:.4f} | " + " | ".join(parts))

    with open(curves_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=curve_fields)
        w.writeheader()
        w.writerows(curve_rows)

    # 4. 2x2 Factorial Ablation
    abl_methods = [
        ("CPW_44ch_Unweighted", "44ch", "Unweighted", d["score_abl_44_unw"], d["dmin_44_unw"], d["empty_44_unw"]),
        ("CPW_20ch_Unweighted", "20ch_Quasi", "Unweighted", d["score_abl_20_unw"], d["dmin_20_unw"], d["empty_20_unw"]),
        ("CPW_44ch_Normalized", "44ch", "Channel_Normalized", d["score_abl_44_norm"], d["dmin_44_norm"], d["empty_44_norm"]),
        ("CPW_20ch_Normalized", "20ch_Quasi", "Channel_Normalized", d["score_abl_20_norm"], d["dmin_20_norm"], d["empty_20_norm_r0"]),
    ]
    abl_fields = [
        "slice", "config", "channels", "weighting", "empty_rate",
        "auroc_preimage", "auroc_dmin", "risk_at_70", "cov_at_70",
        "max_l2_at_70", "risk_at_50", "cov_at_50", "max_l2_at_50",
    ]
    abl_rows = []
    logger.info("[Audit 4] 2x2 Factorial Ablation:")
    for sl_name, loc in slices:
        yt = y_true_ev[loc]
        yp = y_pred_base_ev[loc]
        fail_bin = np.linalg.norm(yp.astype(np.float64) - yt.astype(np.float64), axis=1) > q_scp
        logger.info(f"--- 2x2 Ablation Slice: {sl_name} ---")
        for cfg_name, ch_tag, w_tag, sc_full, dmin_full, emp_full in abl_methods:
            sc = sc_full[loc]
            dm = dmin_full[loc]
            emp_rate = float(emp_full[loc].mean())
            au_pre = compute_auroc(fail_bin, sc)
            au_dm = compute_auroc(fail_bin, dm)
            r70 = eval_at_acceptance(yt, yp, sc, q_scp, 0.70)
            r50 = eval_at_acceptance(yt, yp, sc, q_scp, 0.50)
            abl_rows.append({
                "slice": sl_name, "config": cfg_name, "channels": ch_tag, "weighting": w_tag,
                "empty_rate": emp_rate, "auroc_preimage": au_pre, "auroc_dmin": au_dm,
                "risk_at_70": r70["post_selection_risk"], "cov_at_70": r70["coverage"], "max_l2_at_70": r70["max_l2_err"],
                "risk_at_50": r50["post_selection_risk"], "cov_at_50": r50["coverage"], "max_l2_at_50": r50["max_l2_err"],
            })
            logger.info(
                f"  {cfg_name:22s} | empty={emp_rate:.3f} | AUROC(pre)={au_pre:.4f}, AUROC(dmin)={au_dm:.4f} | "
                f"Risk@70={r70['post_selection_risk']:.4f} | Risk@50={r50['post_selection_risk']:.4f}"
            )

    with open(ablation_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=abl_fields)
        w.writeheader()
        w.writerows(abl_rows)

    # 5. Deploy-Time Audit at Fixed ID_Calib 95% Threshold (standard 95% CP operating point)
    logger.info("[Audit 5] Deploy-Time Audit (threshold fixed strictly at ID_Calib 95th percentile):")
    for m_name, yp_ev, sc_ev, qh in methods_6[1:]:
        th95 = float(np.percentile(sc_ev[loc_calib], 95.0))
        parts = []
        for sl_name, loc in slices:
            rr = eval_deploy_fixed(y_true_ev[loc], yp_ev[loc], sc_ev[loc], qh, th95)
            parts.append(f"{sl_name}:Acc={rr['acc']:.3f},Risk={rr['risk']:.4f}")
        logger.info(f"  {m_name:22s} (th95={th95:.3f}) | " + " | ".join(parts))

    logger.info(f"Exported {curves_csv} and {ablation_csv}")
    logger.info("ALL TRACK 3A UPGRADED ANTI-LEAKAGE AND VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
