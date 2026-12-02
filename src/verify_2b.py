"""
Track 2B Independent Audit & Risk-Acceptance Curve Verification (src/verify_2b.py).

Independently reads runs/stage2b_biotac_cpw/outputs_2b.npz and meta_2b.json
(never imports study_2b.py), executes hard anti-leakage assertions on group_id
and object_id, scans acceptance rates from 100% down to 10% across ID_Test,
OOD_CrossObj, and mat19, and exports:
  - runs/stage2b_biotac_cpw/risk_acceptance_curves.csv
  - runs/stage2b_biotac_cpw/verify_2b.log
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np


ACCEPTANCE_GRID = [1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage2b_verify")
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
    """Exact 95% Wilson score confidence interval for binomial proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) / n) + (z ** 2) / (4.0 * n * n))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def compute_auroc(labels_binary: np.ndarray, scores: np.ndarray) -> float:
    """Fast rank-based AUROC for binary failure indicator (1 = miscovered/failure)."""
    labels = labels_binary.astype(np.int64)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    # Handle ties with average ranks
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[sorted_labels == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def eval_at_acceptance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    q_hat: float,
    target_acc: float,
) -> dict:
    """Select the lowest-score target_acc fraction and compute post-selection metrics."""
    n = len(y_true)
    m = max(1, int(round(target_acc * n)))
    if m >= n:
        sel = np.arange(n)
        thresh = float("inf")
    else:
        # Partition indices so lowest m scores are selected deterministically
        order = np.argsort(scores, kind="mergesort")
        sel = order[:m]
        thresh = float(scores[order[m - 1]])

    diff = y_pred[sel].astype(np.float64) - y_true[sel].astype(np.float64)
    l2_err = np.linalg.norm(diff, axis=1)
    covered = l2_err <= q_hat
    k_cov = int(covered.sum())
    cov = float(k_cov / len(sel))
    ci_l, ci_h = wilson_ci(k_cov, len(sel))
    return {
        "n_total": int(n),
        "n_accepted": int(len(sel)),
        "target_acceptance": float(target_acc),
        "actual_acceptance_rate": float(len(sel) / n),
        "score_threshold": thresh,
        "post_selection_coverage": cov,
        "coverage_ci_low": ci_l,
        "coverage_ci_high": ci_h,
        "post_selection_risk": float(1.0 - cov),
        "interval_width": float(2.0 * q_hat),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "max_l2_err": float(np.max(l2_err)),
    }


def eval_at_fixed_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    q_hat: float,
    threshold: float,
) -> dict:
    sel = np.flatnonzero(scores <= threshold)
    n = len(y_true)
    if len(sel) == 0:
        return {
            "acceptance_rate": 0.0,
            "post_selection_coverage": float("nan"),
            "post_selection_risk": float("nan"),
            "max_l2_err": float("nan"),
        }
    diff = y_pred[sel].astype(np.float64) - y_true[sel].astype(np.float64)
    l2_err = np.linalg.norm(diff, axis=1)
    cov = float(np.mean(l2_err <= q_hat))
    return {
        "acceptance_rate": float(len(sel) / n),
        "post_selection_coverage": cov,
        "post_selection_risk": float(1.0 - cov),
        "max_l2_err": float(np.max(l2_err)),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "stage2b_biotac_cpw"
    npz_path = run_dir / "outputs_2b.npz"
    meta_path = run_dir / "meta_2b.json"
    csv_path = run_dir / "risk_acceptance_curves.csv"
    log_path = run_dir / "verify_2b.log"

    logger = setup_logger(log_path)
    logger.info("=== P61 Track 2B: Independent Anti-Leakage Audit & Risk-Acceptance Evaluation ===")

    assert npz_path.exists(), f"Missing {npz_path}"
    assert meta_path.exists(), f"Missing {meta_path}"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    d = np.load(npz_path, allow_pickle=False)

    y_true = d["y_true"]
    y_pred_base = d["y_pred_base"]
    y_pred_ens = d["y_pred_ens"]
    group_id = d["group_id"]
    object_id = d["object_id"]
    split = d["split"]

    idx_train = d["idx_id_train"]
    idx_calib = d["idx_id_calib"]
    idx_test = d["idx_id_test"]
    idx_ood = d["idx_ood_cross_obj"]
    idx_mat19 = d["idx_mat19"]

    # ------------------------------------------------------------------
    # 1. HARD ANTI-LEAKAGE ASSERTIONS
    # ------------------------------------------------------------------
    logger.info("[Audit 1] Executing hard pairwise group_id & object_id disjointness assertions...")
    split_idx = {
        "ID_Train": idx_train,
        "ID_Calib": idx_calib,
        "ID_Test": idx_test,
        "OOD_CrossObj": idx_ood,
    }
    gsets = {}
    for name, idx in split_idx.items():
        assert len(idx) > 0, f"Empty split {name}"
        assert np.all(split[idx] == name), f"Split label mismatch in {name}"
        gsets[name] = set(np.unique(group_id[idx]).tolist())

    names = ["ID_Train", "ID_Calib", "ID_Test", "OOD_CrossObj"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = names[i], names[j]
            inter = gsets[s1].intersection(gsets[s2])
            assert len(inter) == 0, f"HARD LEAKAGE between {s1} and {s2}: {len(inter)} overlapping groups"
            logger.info(f"  PASS: |group_id({s1}) n group_id({s2})| == 0 ({len(gsets[s1])} vs {len(gsets[s2])})")

    id_objs = set(np.unique(object_id[np.concatenate([idx_train, idx_calib, idx_test])]).tolist())
    ood_objs = set(np.unique(object_id[idx_ood]).tolist())
    assert id_objs.isdisjoint(ood_objs), f"Object leakage into OOD_CrossObj: {id_objs & ood_objs}"
    assert np.all(object_id[idx_mat19] == "mat19") and np.all(split[idx_mat19] == "OOD_CrossObj")
    logger.info(f"  PASS: |object_id(ID_*) n object_id(OOD_CrossObj)| == 0 | mat19 verified ({len(idx_mat19)} samples)")

    # ------------------------------------------------------------------
    # 2. INDEPENDENTLY RECOMPUTE q_hat FOR BASE SCP AND DEEP ENSEMBLES
    # ------------------------------------------------------------------
    alpha = float(meta["conformal"]["alpha"])
    def recomp_q(yt, yp):
        sc = np.sort(np.linalg.norm(yp.astype(np.float64) - yt.astype(np.float64), axis=1))
        k = int(np.ceil((len(sc) + 1) * (1.0 - alpha)))
        return float(sc[k - 1])

    q_scp = recomp_q(y_true[idx_calib], y_pred_base[idx_calib])
    q_ens = recomp_q(y_true[idx_calib], y_pred_ens[idx_calib])
    assert abs(q_scp - float(meta["conformal"]["q_hat_scp"])) < 1e-5
    assert abs(q_ens - float(meta["conformal"]["q_hat_ens"])) < 1e-5
    logger.info(f"[Audit 2] PASS: q_hat_scp={q_scp:.6f} N (width={2*q_scp:.4f}), q_hat_ens={q_ens:.6f} N (width={2*q_ens:.4f})")

    # ------------------------------------------------------------------
    # 3. RISK-ACCEPTANCE CURVE SCAN ACROSS ID_Test, OOD_CrossObj, mat19
    # ------------------------------------------------------------------
    methods = [
        ("Standard_SCP", y_pred_base, None, q_scp),
        ("Deep_Ensembles_5x", y_pred_ens, d["score_ens"], q_ens),
        ("Mahalanobis", y_pred_base, d["score_maha"], q_scp),
        ("CPW_BioTac_v1", y_pred_base, d["score_cpw_v1"], q_scp),
        ("CPW_Ablation_s_fwd_max", y_pred_base, d["s_fwd_max"], q_scp),
        ("CPW_Ablation_s_fwd_l2", y_pred_base, d["s_fwd_l2"], q_scp),
        ("CPW_Ablation_R_phys", y_pred_base, d["r_phys"], q_scp),
    ]

    slices = [
        ("ID_Test", idx_test),
        ("OOD_CrossObj", idx_ood),
        ("mat19", idx_mat19),
    ]

    fieldnames = [
        "slice",
        "method",
        "n_total",
        "n_accepted",
        "target_acceptance",
        "actual_acceptance_rate",
        "score_threshold",
        "post_selection_coverage",
        "coverage_ci_low",
        "coverage_ci_high",
        "post_selection_risk",
        "interval_width",
        "mae",
        "rmse",
        "max_l2_err",
    ]

    all_rows = []
    logger.info("[Audit 3] Risk-Acceptance Curve Highlights (Anchors: 100%, 90%, 70%, 50%) & Failure-Detection AUROC:")

    for sl_name, sl_idx in slices:
        yt_s = y_true[sl_idx]
        logger.info(f"--- Slice: {sl_name} (n={len(sl_idx)}, groups={len(np.unique(group_id[sl_idx]))}) ---")
        for m_name, yp_full, sc_full, qh in methods:
            yp_s = yp_full[sl_idx]
            if sc_full is None:
                # Standard SCP has no abstention mechanism -> only 100% acceptance anchor
                res = eval_at_acceptance(yt_s, yp_s, np.zeros(len(sl_idx)), qh, 1.00)
                row = {"slice": sl_name, "method": m_name, **res}
                all_rows.append(row)
                logger.info(
                    f"  {m_name:24s} | Acc=100% | Risk={res['post_selection_risk']:.4f} | "
                    f"Cov={res['post_selection_coverage']:.4f} [{res['coverage_ci_low']:.4f},{res['coverage_ci_high']:.4f}] | "
                    f"Width={res['interval_width']:.4f} | MAE={res['mae']:.4f} | MaxL2={res['max_l2_err']:.4f}"
                )
            else:
                sc_s = sc_full[sl_idx]
                fail_binary = np.linalg.norm(yp_s.astype(np.float64) - yt_s.astype(np.float64), axis=1) > qh
                auroc = compute_auroc(fail_binary, sc_s)
                anchor_summary = []
                for acc in ACCEPTANCE_GRID:
                    res = eval_at_acceptance(yt_s, yp_s, sc_s, qh, acc)
                    row = {"slice": sl_name, "method": m_name, **res}
                    all_rows.append(row)
                    if acc in (1.00, 0.90, 0.70, 0.50):
                        anchor_summary.append(
                            f"{int(acc*100)}%:Risk={res['post_selection_risk']:.4f}(MaxL2={res['max_l2_err']:.2f})"
                        )
                logger.info(f"  {m_name:24s} | AUROC={auroc:.4f} | " + " | ".join(anchor_summary))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    # ------------------------------------------------------------------
    # 4. DEPLOY-TIME AUDIT: FIX THRESHOLD STRICTLY ON ID_Calib (90% ID ACC)
    # ------------------------------------------------------------------
    logger.info("[Audit 4] Deploy-Time Threshold Audit (threshold fixed at ID_Calib 90th percentile -> 90% ID acceptance):")
    for m_name, yp_full, sc_full, qh in methods:
        if sc_full is None:
            continue
        thresh_id90 = float(np.percentile(sc_full[idx_calib], 90.0))
        parts = []
        for sl_name, sl_idx in slices:
            r = eval_at_fixed_threshold(y_true[sl_idx], yp_full[sl_idx], sc_full[sl_idx], qh, thresh_id90)
            parts.append(f"{sl_name}:Acc={r['acceptance_rate']:.3f},Risk={r['post_selection_risk']:.4f}")
        logger.info(f"  {m_name:24s} (th_id90={thresh_id90:.4f}) | " + " | ".join(parts))

    # ------------------------------------------------------------------
    # 5. PER-OBJECT DIAGNOSTIC FOR OOD_CrossObj (mat16..mat20) AT 70% ACC
    # ------------------------------------------------------------------
    logger.info("[Audit 5] Per-Object OOD Diagnostic (AUROC & Risk@70% acceptance per unseen object):")
    for obj in sorted(ood_objs):
        idx_o = idx_ood[object_id[idx_ood] == obj]
        yt_o = y_true[idx_o]
        line_parts = []
        for m_name, yp_full, sc_full, qh in methods[1:4]:  # Deep Ensembles, Mahalanobis, CPW_BioTac_v1
            yp_o = yp_full[idx_o]
            sc_o = sc_full[idx_o]
            fail_o = np.linalg.norm(yp_o.astype(np.float64) - yt_o.astype(np.float64), axis=1) > qh
            au = compute_auroc(fail_o, sc_o)
            r70 = eval_at_acceptance(yt_o, yp_o, sc_o, qh, 0.70)
            line_parts.append(f"{m_name}:AUROC={au:.3f},R70={r70['post_selection_risk']:.3f}")
        logger.info(f"  {obj}: " + " | ".join(line_parts))

    logger.info(f"Exported Risk-Acceptance curves to: {csv_path}")
    logger.info("ALL TRACK 2B ANTI-LEAKAGE AND VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
