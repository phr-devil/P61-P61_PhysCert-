"""
Task 4A Independent Verification: BioTac Theorem 2 Lipschitz Grid Compensation Audit
(src/verify_4a_biotac_closure.py).

Independently loads runs/stage4_final/outputs_4a.npz & meta_4a.json, verifies
outer containment coverage (+ 95% Wilson CI), empty-set abstention rate,
post-selection risk, mean envelope width, and Max L2 Error before vs after
Lipschitz grid compensation, and exports:
  - runs/stage4_final/audit_4a_lipschitz.csv
  - runs/stage4_final/verify_4a.log
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_stage4a_verify")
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


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "runs" / "stage4_final"
    npz_path = out_dir / "outputs_4a.npz"
    meta_path = out_dir / "meta_4a.json"
    csv_path = out_dir / "audit_4a_lipschitz.csv"
    log_path = out_dir / "verify_4a.log"

    logger = setup_logger(log_path)
    logger.info("=== P61 Task 4A: Independent Lipschitz Grid Compensation Audit ===")
    assert npz_path.exists() and meta_path.exists()

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    d = np.load(npz_path, allow_pickle=False)

    # Verify monotonicity of grid compensation: compensated empty rate <= uncompensated empty rate
    assert np.all(d["comp_p99_empty"].astype(int) <= d["uncomp_empty"].astype(int)), "Monotonicity violation (p99)!"
    assert np.all(d["comp_max_empty"].astype(int) <= d["comp_p99_empty"].astype(int)), "Monotonicity violation (max)!"
    logger.info("[Audit 1] PASS: Strict monotonicity verified (empty_max <= empty_p99 <= empty_uncomp).")

    y_true = d["y_true_to"].astype(np.float64)
    y_pred = d["y_pred_to"].astype(np.float64)
    q_scp = float(meta["q_hat_scp_stage3a"])

    slices = [
        ("ID_Test", d["to_test_idx"]),
        ("OOD_CrossObj", d["to_ood_idx"]),
        ("mat19", d["to_mat19_idx"]),
    ]
    modes = [
        ("Uncompensated", "uncomp", 0.0, 0.0),
        ("Compensated_Lp99_rgrid", "comp_p99", float(meta["eps_grid_over_delta_p99_median"]), float(meta["r_grid"])),
        ("Compensated_Lmax_rgrid", "comp_max", float(meta["eps_grid_over_delta_max_median"]), float(meta["r_grid"])),
    ]

    fieldnames = [
        "slice",
        "compensation_mode",
        "eps_grid_over_delta_med",
        "r_grid_N",
        "n_samples",
        "n_accepted",
        "acceptance_rate",
        "empty_abstain_rate",
        "outer_cov_on_accepted",
        "outer_cov_ci_low",
        "outer_cov_ci_high",
        "outer_post_selection_risk",
        "outer_cov_overall",
        "scp_cov_on_accepted",
        "scp_post_selection_risk",
        "mean_box_width_N",
        "mean_2rcert_width_N",
        "max_l2_err_accepted_N",
    ]
    rows = []

    for sl_name, idx in slices:
        yt = y_true[idx]
        yp = y_pred[idx]
        l2 = np.linalg.norm(yp - yt, axis=1)
        logger.info(f"--- Slice: {sl_name} (n={len(idx)}) ---")
        for m_label, pref, eps_med, rg in modes:
            emp = d[f"{pref}_empty"][idx]
            xmin = d[f"{pref}_xmin"][idx].astype(np.float64)
            xmax = d[f"{pref}_xmax"][idx].astype(np.float64)
            rc = d[f"{pref}_rcert"][idx].astype(np.float64)

            acc_mask = ~emp
            n_tot = len(idx)
            n_acc = int(acc_mask.sum())
            acc_rate = float(n_acc / n_tot)
            abst_rate = float(1.0 - acc_rate)

            in_box = acc_mask & np.all((yt >= xmin - 1e-9) & (yt <= xmax + 1e-9), axis=1)
            k_in = int(in_box.sum())
            outer_overall = float(k_in / n_tot)

            if n_acc > 0:
                outer_acc = float(k_in / n_acc)
                ci_l, ci_h = wilson_ci(k_in, n_acc)
                outer_risk = float(1.0 - outer_acc)
                scp_acc = float(np.mean(l2[acc_mask] <= q_scp))
                scp_risk = float(1.0 - scp_acc)
                mean_box_w = float(np.mean(xmax[acc_mask] - xmin[acc_mask]))
                mean_2rc = float(2.0 * np.mean(rc[acc_mask]))
                max_l2_acc = float(np.max(l2[acc_mask]))
            else:
                outer_acc = ci_l = ci_h = outer_risk = scp_acc = scp_risk = mean_box_w = mean_2rc = max_l2_acc = float("nan")

            row = {
                "slice": sl_name,
                "compensation_mode": m_label,
                "eps_grid_over_delta_med": eps_med,
                "r_grid_N": rg,
                "n_samples": n_tot,
                "n_accepted": n_acc,
                "acceptance_rate": acc_rate,
                "empty_abstain_rate": abst_rate,
                "outer_cov_on_accepted": outer_acc,
                "outer_cov_ci_low": ci_l,
                "outer_cov_ci_high": ci_h,
                "outer_post_selection_risk": outer_risk,
                "outer_cov_overall": outer_overall,
                "scp_cov_on_accepted": scp_acc,
                "scp_post_selection_risk": scp_risk,
                "mean_box_width_N": mean_box_w,
                "mean_2rcert_width_N": mean_2rc,
                "max_l2_err_accepted_N": max_l2_acc,
            }
            rows.append(row)
            logger.info(
                f"  {m_label:24s} | Acc={acc_rate:.4f} (Empty={abst_rate:.4f}) | "
                f"OuterCov(Acc)={outer_acc:.4f} [{ci_l:.4f},{ci_h:.4f}] (Overall={outer_overall:.4f}) | "
                f"BoxW={mean_box_w:.2f}N | 2Rcert={mean_2rc:.2f}N | SCP_Risk={scp_risk:.4f} | MaxL2={max_l2_acc:.2f}N"
            )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    logger.info(f"Exported Task 4A audit table to: {csv_path}")
    logger.info("TASK 4A INDEPENDENT VERIFICATION PASSED.")


if __name__ == "__main__":
    main()
