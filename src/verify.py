"""
Stage 1 Independent Audit & Pain Point Diagnosis Script (src/verify.py).

Independently loads artifacts from runs/stage1_baseline/ (never imports study.py),
executes hard anti-leakage assertions on group_id and object_id sets, independently
verifies Split CP quantile q_hat and shear threshold, computes honest multi-dimensional
metrics with exact 95% Clopper-Pearson confidence intervals, and exports:
  - runs/stage1_baseline/verified_metrics.csv
  - runs/stage1_baseline/verify.log
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage1_verify")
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
    """Exact 100*(1-alpha)% Clopper-Pearson binomial confidence interval."""
    assert 0 <= k <= n and n > 0
    low = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return low, high


def evaluate_split(
    split_name: str,
    indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_id: np.ndarray,
    q_hat: float,
) -> dict:
    yt = y_true[indices].astype(np.float64)
    yp = y_pred[indices].astype(np.float64)
    gids = group_id[indices]

    diff = yp - yt
    l2_err = np.linalg.norm(diff, axis=1)
    covered = l2_err <= q_hat

    n_samples = int(len(indices))
    n_groups = int(len(np.unique(gids)))
    k_cov = int(covered.sum())
    coverage = float(k_cov / n_samples)
    ci_low, ci_high = clopper_pearson_ci(k_cov, n_samples, alpha=0.05)

    interval_width = float(2.0 * q_hat)
    acceptance_rate = 1.0
    post_selection_risk = float(1.0 - coverage)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_l2_err = float(np.max(l2_err))

    # Auxiliary group-level coverage summary (to inspect cluster variance honestly)
    uniq_g = np.unique(gids)
    group_covs = np.array([covered[gids == g].mean() for g in uniq_g], dtype=np.float64)

    return {
        "row": {
            "split": split_name,
            "n_samples": n_samples,
            "n_groups": n_groups,
            "coverage": coverage,
            "coverage_ci_low": ci_low,
            "coverage_ci_high": ci_high,
            "interval_width": interval_width,
            "acceptance_rate": acceptance_rate,
            "post_selection_risk": post_selection_risk,
            "mae": mae,
            "rmse": rmse,
            "max_l2_err": max_l2_err,
        },
        "aux": {
            "mean_l2_err": float(l2_err.mean()),
            "median_l2_err": float(np.median(l2_err)),
            "p95_l2_err": float(np.percentile(l2_err, 95)),
            "group_cov_mean": float(group_covs.mean()),
            "group_cov_std": float(group_covs.std(ddof=1)) if len(group_covs) > 1 else 0.0,
            "group_cov_min": float(group_covs.min()),
            "group_cov_max": float(group_covs.max()),
        },
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "runs" / "stage1_baseline"
    meta_path = run_dir / "meta.json"
    pred_path = run_dir / "predictions.npz"
    csv_path = run_dir / "verified_metrics.csv"
    log_path = run_dir / "verify.log"

    logger = setup_logger(log_path)
    logger.info("=== P61 Stage 1: Independent Verification & Leakage Audit ===")

    assert meta_path.exists(), f"Missing meta.json at {meta_path}"
    assert pred_path.exists(), f"Missing predictions.npz at {pred_path}"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    preds = np.load(pred_path, allow_pickle=False)

    y_true = preds["y_true"]
    y_pred = preds["y_pred"]
    group_id = preds["group_id"]
    object_id = preds["object_id"]
    split = preds["split"]

    idx_id_train = preds["idx_id_train"]
    idx_id_calib = preds["idx_id_calib"]
    idx_id_test = preds["idx_id_test"]
    idx_ood_cross_obj = preds["idx_ood_cross_obj"]
    idx_ood_high_shear = preds["idx_ood_high_shear"]
    idx_ood_alltest_high_shear = preds["idx_ood_alltest_high_shear"]

    # ------------------------------------------------------------------
    # 1. HARD ANTI-LEAKAGE ASSERTIONS
    # ------------------------------------------------------------------
    logger.info("[Audit 1] Running hard pairwise group_id disjointness assertions...")

    split_idx_map = {
        "ID_Train": idx_id_train,
        "ID_Calib": idx_id_calib,
        "ID_Test": idx_id_test,
        "OOD_CrossObj": idx_ood_cross_obj,
    }
    for name, idx in split_idx_map.items():
        assert len(idx) > 0, f"Split {name} is empty!"
        assert np.all(split[idx] == name), f"Index/split label mismatch in {name}!"

    group_sets = {name: set(np.unique(group_id[idx]).tolist()) for name, idx in split_idx_map.items()}
    names_4 = ["ID_Train", "ID_Calib", "ID_Test", "OOD_CrossObj"]
    for i in range(len(names_4)):
        for j in range(i + 1, len(names_4)):
            s1, s2 = names_4[i], names_4[j]
            overlap = group_sets[s1].intersection(group_sets[s2])
            assert len(overlap) == 0, (
                f"HARD LEAKAGE DETECTED: {s1} and {s2} share {len(overlap)} group_ids: {sorted(overlap)[:5]}"
            )
            logger.info(
                f"  PASS: |group_id({s1}) n group_id({s2})| == 0 "
                f"({len(group_sets[s1])} vs {len(group_sets[s2])} groups)"
            )

    # Verify strict object_id disjointness for OOD_CrossObj
    id_obj_set = set(np.unique(object_id[np.concatenate([idx_id_train, idx_id_calib, idx_id_test])]).tolist())
    ood_obj_set = set(np.unique(object_id[idx_ood_cross_obj]).tolist())
    obj_overlap = id_obj_set.intersection(ood_obj_set)
    assert len(obj_overlap) == 0, f"OBJECT LEAKAGE into OOD_CrossObj: {obj_overlap}"
    logger.info(
        f"  PASS: |object_id(ID_*) n object_id(OOD_CrossObj)| == 0 "
        f"(ID objects={sorted(id_obj_set)}, OOD_CrossObj objects={sorted(ood_obj_set)})"
    )

    # Verify OOD_HighShear has zero group_id overlap with ID_Train and ID_Calib
    hs_groups = set(np.unique(group_id[idx_ood_high_shear]).tolist())
    assert len(hs_groups.intersection(group_sets["ID_Train"])) == 0, "LEAKAGE: OOD_HighShear overlaps ID_Train!"
    assert len(hs_groups.intersection(group_sets["ID_Calib"])) == 0, "LEAKAGE: OOD_HighShear overlaps ID_Calib!"
    logger.info(
        f"  PASS: OOD_HighShear ({len(idx_ood_high_shear)} samples, {len(hs_groups)} groups) "
        f"has 0 group overlap with ID_Train and ID_Calib."
    )

    # ------------------------------------------------------------------
    # 2. INDEPENDENT RECOMPUTATION OF SHEAR THRESHOLD & SPLIT CP q_hat
    # ------------------------------------------------------------------
    logger.info("[Audit 2] Independently verifying mu_eff, shear_threshold, and Split CP q_hat...")
    assert np.isfinite(y_true).all() and np.isfinite(y_pred).all(), "Non-finite values in predictions!"

    mu_recomp = np.sqrt(y_true[:, 0] ** 2 + y_true[:, 1] ** 2) / np.maximum(np.abs(y_true[:, 2]), 0.1)
    shear_thresh_recomp = float(np.percentile(mu_recomp[idx_id_train], 80.0))
    shear_thresh_meta = float(meta["shear_threshold"])
    assert abs(shear_thresh_recomp - shear_thresh_meta) < 1e-4, (
        f"Shear threshold mismatch: recomputed={shear_thresh_recomp}, meta={shear_thresh_meta}"
    )
    assert np.all(mu_recomp[idx_ood_high_shear] > shear_thresh_recomp - 1e-6), (
        "OOD_HighShear contains samples below ID_Train 80th percentile shear threshold!"
    )
    logger.info(f"  PASS: shear_threshold verified = {shear_thresh_recomp:.6f} (meta={shear_thresh_meta:.6f})")

    alpha = float(meta["conformal"]["alpha"])
    calib_l2 = np.sort(np.linalg.norm(y_pred[idx_id_calib].astype(np.float64) - y_true[idx_id_calib].astype(np.float64), axis=1))
    n_calib = len(calib_l2)
    k_order = int(np.ceil((n_calib + 1) * (1.0 - alpha)))
    q_hat_recomp = float(calib_l2[k_order - 1])
    q_hat_meta = float(meta["conformal"]["q_hat"])
    assert abs(q_hat_recomp - q_hat_meta) < 1e-5, (
        f"Split CP q_hat mismatch: recomputed={q_hat_recomp}, meta={q_hat_meta}"
    )
    logger.info(
        f"  PASS: Split CP q_hat verified = {q_hat_recomp:.6f} N "
        f"(n_calib={n_calib}, k={k_order}, target={1.0 - alpha:.2%}, width={2.0 * q_hat_recomp:.6f} N)"
    )

    # ------------------------------------------------------------------
    # 3. EVALUATE REQUIRED SPLITS & EXPORT verified_metrics.csv
    # ------------------------------------------------------------------
    logger.info("[Audit 3] Computing multi-dimensional metrics across evaluation splits...")
    eval_targets = [
        ("ID_Test", idx_id_test),
        ("OOD_CrossObj", idx_ood_cross_obj),
        ("OOD_HighShear", idx_ood_high_shear),
    ]

    fieldnames = [
        "split",
        "n_samples",
        "n_groups",
        "coverage",
        "coverage_ci_low",
        "coverage_ci_high",
        "interval_width",
        "acceptance_rate",
        "post_selection_risk",
        "mae",
        "rmse",
        "max_l2_err",
    ]

    csv_rows = []
    for name, idx in eval_targets:
        res = evaluate_split(name, idx, y_true, y_pred, group_id, q_hat_recomp)
        row = res["row"]
        aux = res["aux"]
        csv_rows.append(row)
        logger.info(
            f"  {name:14s} | n={row['n_samples']:6d}, g={row['n_groups']:3d} | "
            f"Cov={row['coverage']:.4f} [{row['coverage_ci_low']:.4f}, {row['coverage_ci_high']:.4f}] | "
            f"Width={row['interval_width']:.4f} | Acc={row['acceptance_rate']:.2f} | "
            f"Risk={row['post_selection_risk']:.4f} | MAE={row['mae']:.4f} | "
            f"RMSE={row['rmse']:.4f} | MaxL2={row['max_l2_err']:.4f}"
        )
        logger.info(
            f"    [Aux {name}] mean_L2={aux['mean_l2_err']:.4f}, p95_L2={aux['p95_l2_err']:.4f}, "
            f"group_cov={aux['group_cov_mean']:.4f} +/- {aux['group_cov_std']:.4f} "
            f"(min={aux['group_cov_min']:.4f}, max={aux['group_cov_max']:.4f})"
        )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in csv_rows:
            writer.writerow(r)

    # ------------------------------------------------------------------
    # 4. AUXILIARY DIAGNOSTICS (logged only; keeps verified_metrics.csv clean)
    # ------------------------------------------------------------------
    logger.info("[Audit 4] Auxiliary diagnostics (combined high-shear & per-OOD-object breakdown):")
    res_all_hs = evaluate_split(
        "OOD_AllTest_HighShear", idx_ood_alltest_high_shear, y_true, y_pred, group_id, q_hat_recomp
    )
    r_ahs = res_all_hs["row"]
    logger.info(
        f"  OOD_AllTest_HighShear (ID_Test U OOD_CrossObj, mu>P80) | n={r_ahs['n_samples']:6d}, g={r_ahs['n_groups']:3d} | "
        f"Cov={r_ahs['coverage']:.4f} [{r_ahs['coverage_ci_low']:.4f}, {r_ahs['coverage_ci_high']:.4f}] | "
        f"Risk={r_ahs['post_selection_risk']:.4f} | MAE={r_ahs['mae']:.4f} | RMSE={r_ahs['rmse']:.4f} | MaxL2={r_ahs['max_l2_err']:.4f}"
    )

    for obj in sorted(ood_obj_set):
        idx_obj = idx_ood_cross_obj[object_id[idx_ood_cross_obj] == obj]
        res_o = evaluate_split(f"OOD_{obj}", idx_obj, y_true, y_pred, group_id, q_hat_recomp)["row"]
        logger.info(
            f"  Per-object {obj:5s} | n={res_o['n_samples']:6d}, g={res_o['n_groups']:2d} | "
            f"Cov={res_o['coverage']:.4f} [{res_o['coverage_ci_low']:.4f}, {res_o['coverage_ci_high']:.4f}] | "
            f"MAE={res_o['mae']:.4f} | RMSE={res_o['rmse']:.4f} | MaxL2={res_o['max_l2_err']:.4f}"
        )

    logger.info(f"Exported verified metrics to: {csv_path}")
    logger.info("ALL ANTI-LEAKAGE AND INTEGRITY ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
