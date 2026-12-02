"""
Independent Final Manuscript Auditor & Single-Source Cryptographic Freezer
(P61_PhysCert/src/verify_final_manuscript.py).

Strictly separated from all training/study scripts (never imports study_* or
run_unified_benchmarks). Independently loads frozen artifacts:
  - runs/stage5_unified_frozen/unified_outputs.npz  (BioTac, 16-ch Elastic 5 Faults, 3-ch Collision)
  - runs/final_manuscript_frozen/outputs_4a_refined.npz  (Refined 45x105x35 isotropic grid)
  - runs/stage4_final/audit_4a_lipschitz.csv             (Coarse 41^3 grid reference)
  - runs/stage3a_biotac_v2/ablation_2x2.csv              (Verified 2x2 ablation)

Executes hard anti-leakage assertions, 20,000/20,000 exact outer-containment checks,
grid-compensation monotonicity checks, and exports the SINGLE authoritative manuscript
evidence suite to runs/final_manuscript_frozen/:
  1. final_table1_biotac.csv
  2. final_table2_faults_and_collisions.csv
  3. final_table3_ablations.csv
  4. verify_final.log
  5. SHA256SUMS.txt (read-back verified)
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


FAULT_MECHANISMS = {
    # Benchmark 3: 3-ch Exact Analytical Saturation
    "Collision_Pair": "Exact_NonInjective_Saturation_Collision (x0 vs x1 identical y -> s_PR=0 blind spot)",
    "Normal_Saturation": "Normal_Force_Saturation (Fn > F_sat -> unbounded upper Fn preimage)",
    "HighShear_Saturation": "Shear_Saturation_Coupled (|Ft| > F_sat_t -> friction-cone ambiguity)",
    "Param_Boundary_Extreme": "Bounded_Parametric_Drift (calibratable within interval box)",
    "ID_Nominal": "Nominal_InDistribution (injective unsaturated regime)",
    "ALL_20000": "Aggregate_All_20000_Exact3Ch",
    # Benchmark 2: 16-ch 3D Boussinesq-Cerruti Elastic Array
    "ID_Test": "Nominal_InDistribution (held-out indenters, intact elastomer)",
    "Fault_Delam": "Local_Spatial_Asymmetry (2x2 quadrant 30-50% stiffness drop breaks 16-taxel stress ratios -> passive detects 60.7-66.1%)",
    "Fault_UniformScale30": "Global_Multiplicative_Scaling (uniform E'=0.70*E0 preserves spatial ratios so (E',F)=(E0,0.70*F) -> passive unidentifiable; ONLY Thm6 proprioceptive depth intercepts 100%)",
    "Fault_HighShear": "Nonlinear_HighShear_Coupling (quadratic shear-normal cross-talk breaks linear forward model)",
    "Fault_EdgeSat": "Edge_Taxel_SoftSaturation (tanh clipping on outer 12 taxels breaks spatial decay profile)",
    "Fault_Sat1Ch": "SingleChannel_ADC_Clipping (nearest taxel clamped at 2.5V -> local residual spike)",
}


def setup_logger(log_path: Optional[Path]) -> logging.Logger:
    logger = logging.getLogger("p61_final_manuscript_verify")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    if log_path is not None:
        fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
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
    s_sorted, l_sorted = scores[order], labels[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i, n = 0, len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[l_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def eval_mask(y_true, y_pred, acc_mask, q_hat, scores=None, use_linf=False) -> dict:
    n = len(y_true)
    sel = np.flatnonzero(acc_mask)
    n_acc = int(len(sel))
    acc_rate = float(n_acc / n)
    diff_all = y_pred.astype(np.float64) - y_true.astype(np.float64)
    l2_all = np.linalg.norm(diff_all, axis=1)
    linf_all = np.max(np.abs(diff_all), axis=1)
    fail_all = (linf_all if use_linf else l2_all) > q_hat + 1e-12
    auroc = compute_auroc(fail_all, scores) if scores is not None else float("nan")

    if n_acc > 0:
        err = (linf_all if use_linf else l2_all)[sel]
        rad = q_hat[sel] if isinstance(q_hat, np.ndarray) else np.full(n_acc, float(q_hat))
        k_cov = int(np.sum(err <= rad + 1e-12))
        cov = float(k_cov / n_acc)
        ci_l, ci_h = wilson_ci(k_cov, n_acc)
        risk = float(1.0 - cov)
        width = float(2.0 * np.mean(rad))
        max_l2 = float(np.max(l2_all[sel]))
        false_cert = int(n_acc - k_cov)
    else:
        cov = ci_l = ci_h = width = max_l2 = float("nan")
        risk = 0.0
        false_cert = 0

    return {
        "n_samples": n,
        "n_accepted": n_acc,
        "acceptance_rate": acc_rate,
        "abstain_rate": float(1.0 - acc_rate),
        "coverage": cov,
        "coverage_ci_low": ci_l,
        "coverage_ci_high": ci_h,
        "post_selection_risk": risk,
        "interval_width": width,
        "max_l2_err": max_l2,
        "false_cert_count": false_cert,
        "auroc": auroc,
    }


def eval_at_acc(y_true, y_pred, scores, q_hat, target_acc) -> dict:
    n = len(y_true)
    m = max(1, int(round(target_acc * n)))
    mask = np.zeros(n, dtype=bool)
    if m >= n:
        mask[:] = True
    else:
        mask[np.argsort(scores, kind="mergesort")[:m]] = True
    return eval_mask(y_true, y_pred, mask, q_hat, scores=scores, use_linf=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_artifacts_only(root: Path, out_dir: Path, logger: logging.Logger, missing_inputs: list) -> None:
    """
    Self-contained pure-repository audit mode (no untracked .npz / intermediate stage
    files required). Never modifies frozen CSVs or SHA256SUMS.txt.
    """
    if missing_inputs:
        logger.info(
            "Intermediate un-tracked tensor artifacts not found; skipping raw tensor recomputation: "
            + ", ".join(missing_inputs)
        )
    else:
        logger.info("Running in --frozen-only mode (skipping raw tensor recomputation; read-only audit).")

    t1_path = out_dir / "final_table1_biotac.csv"
    t2_path = out_dir / "final_table2_faults_and_collisions.csv"
    t3_path = out_dir / "final_table3_ablations.csv"
    meta_path = out_dir / "meta_4a_refined.json"
    sha_path = out_dir / "SHA256SUMS.txt"
    for p in (t1_path, t2_path, t3_path, meta_path, sha_path):
        assert p.exists(), f"Missing required committed frozen artifact: {p}"

    df1 = pd.read_csv(t1_path)
    df2 = pd.read_csv(t2_path)
    df3 = pd.read_csv(t3_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_4a = json.load(f)

    # 1. Schema, row counts & canonical method taxonomy
    req_t1 = {
        "benchmark", "slice_or_regime", "method", "mode", "n_samples", "n_accepted",
        "acceptance_rate", "abstain_rate", "coverage", "coverage_ci_low", "coverage_ci_high",
        "post_selection_risk", "interval_width", "max_l2_err", "false_cert_count", "auroc",
    }
    req_t2 = req_t1 | {"fault_mechanism"}
    req_t3 = {
        "ablation_section", "variant", "slice_or_regime", "operating_mode", "acceptance_rate",
        "abstain_rate", "outer_coverage_acc", "scp_coverage_acc", "post_selection_risk",
        "envelope_or_width", "max_l2_err", "notes",
    }
    assert req_t1.issubset(df1.columns) and len(df1) == 75, f"Table 1 schema/row mismatch ({len(df1)})"
    assert req_t2.issubset(df2.columns) and len(df2) == 48, f"Table 2 schema/row mismatch ({len(df2)})"
    assert req_t3.issubset(df3.columns) and len(df3) == 42, f"Table 3 schema/row mismatch ({len(df3)})"

    assert set(df1["method"].unique()) == {"Standard_SCP", "Deep_Ensembles_5x", "Mahalanobis_OOD", "PR-CP", "Unified_CPW"}
    assert set(df2["method"].unique()) == {"Standard_SCP", "Deep_Ensembles_5x", "PR-CP", "Unified_CPW", "Unified_CPW_Proprio"}
    pr_modes = set(df1[df1["method"] == "PR-CP"]["mode"].unique())
    assert pr_modes == {"acc_100", "acc_90", "acc_80", "acc_70", "acc_50", "deploy_id95"}, f"Incomplete PR-CP modes: {pr_modes}"

    # Verify zero-leakage BioTac split sample counts
    expected_bt_counts = {"ID_Test": 117450, "OOD_CrossObj": 199335, "mat19": 39856}
    for sl, exp_n in expected_bt_counts.items():
        got = set(df1[df1["slice_or_regime"] == sl]["n_samples"].unique().tolist())
        assert got == {exp_n}, f"BioTac {sl} sample count mismatch: {got} != {exp_n}"

    # Verify explicit local vs. global fault mechanism separation
    delam_mech = df2[df2["slice_or_regime"] == "Fault_Delam"]["fault_mechanism"].iloc[0]
    scale_mech = df2[df2["slice_or_regime"] == "Fault_UniformScale30"]["fault_mechanism"].iloc[0]
    assert "Local_Spatial_Asymmetry" in delam_mech and "Global_Multiplicative_Scaling" in scale_mech
    logger.info("[Frozen Check 1] PASS: Schema, row counts (75/48/42), canonical method taxonomy & fault mechanisms verified.")

    # 2. Numerical & statistical invariants across Table 1 and Table 2
    for name, df in (("Table 1", df1), ("Table 2", df2)):
        assert np.allclose(df["acceptance_rate"] + df["abstain_rate"], 1.0, atol=1e-9), f"{name}: acc+abst != 1"
        assert np.allclose(df["n_accepted"] / df["n_samples"], df["acceptance_rate"], atol=1e-9), f"{name}: n_acc/n != acc"
        acc_pos = df[df["n_accepted"] > 0]
        assert np.allclose(acc_pos["coverage"] + acc_pos["post_selection_risk"], 1.0, atol=1e-9), f"{name}: cov+risk != 1"
        assert np.all(acc_pos["coverage_ci_low"] <= acc_pos["coverage"] + 1e-12), f"{name}: CI low > cov"
        assert np.all(acc_pos["coverage"] <= acc_pos["coverage_ci_high"] + 1e-12), f"{name}: cov > CI high"

    # Exact 3-ch & Theorem 6 key invariants
    c3_all = df2[(df2["benchmark"] == "Exact_3Ch_Collision") & (df2["slice_or_regime"] == "ALL_20000") & (df2["method"] == "Unified_CPW")].iloc[0]
    assert int(c3_all["n_samples"]) == 20000 and int(c3_all["false_cert_count"]) == 0 and abs(float(c3_all["coverage"]) - 1.0) < 1e-12
    c3_nom = df2[(df2["benchmark"] == "Exact_3Ch_Collision") & (df2["slice_or_regime"] == "ID_Nominal") & (df2["method"] == "Unified_CPW")].iloc[0]
    assert abs(float(c3_nom["acceptance_rate"]) - 1.0) < 1e-12 and int(c3_nom["false_cert_count"]) == 0
    c3_pair = df2[(df2["benchmark"] == "Exact_3Ch_Collision") & (df2["slice_or_regime"] == "Collision_Pair") & (df2["method"] == "Unified_CPW")].iloc[0]
    assert int(c3_pair["false_cert_count"]) == 0 and abs(float(c3_pair["post_selection_risk"])) < 1e-12
    el_scale = df2[(df2["benchmark"] == "Elastic_16Ch_5Faults") & (df2["slice_or_regime"] == "Fault_UniformScale30") & (df2["method"] == "Unified_CPW_Proprio")].iloc[0]
    assert abs(float(el_scale["abstain_rate"]) - 1.0) < 1e-12 and abs(float(el_scale["post_selection_risk"])) < 1e-12
    logger.info("[Frozen Check 2] PASS: All coverage/CI/risk/acceptance identities, 0 false certs (20k), and 100% Thm 6 scale interception verified.")

    # 3. Refined 45x105x35 grid monotonicity & metadata consistency
    assert int(meta_4a["grids"]["refined_45x105x35"]["n_points"]) == 165375
    sec_b = df3[df3["ablation_section"] == "B_Grid_Lipschitz_Tradeoff"]
    for sl in ("ID_Test", "OOD_CrossObj", "mat19"):
        s_str = sec_b[(sec_b["variant"] == "Refined_45x105x35_StrictGate") & (sec_b["slice_or_regime"] == sl)].iloc[0]
        s_dir = sec_b[(sec_b["variant"] == "Refined_45x105x35_Compensated_DirP95") & (sec_b["slice_or_regime"] == sl)].iloc[0]
        s_p99 = sec_b[(sec_b["variant"] == "Refined_45x105x35_Compensated_Lp99") & (sec_b["slice_or_regime"] == sl)].iloc[0]
        assert s_p99["abstain_rate"] <= s_dir["abstain_rate"] + 1e-9 <= s_str["abstain_rate"] + 1e-9
        assert s_str["outer_coverage_acc"] <= s_dir["outer_coverage_acc"] + 1e-9 <= s_p99["outer_coverage_acc"] + 1e-9
    logger.info("[Frozen Check 3] PASS: Refined isotropic 45x105x35 grid monotonicity & metadata verified.")

    # 4. SHA-256 verification on all present committed files (cleanly skipping untracked intermediates)
    verified_cnt, skipped_files = 0, []
    for line in sha_path.read_text(encoding="utf-8").strip().splitlines():
        expected, rel = line.split("  ", 1)
        target = root / rel
        if not target.exists():
            skipped_files.append(rel)
            continue
        actual = sha256_file(target)
        assert actual == expected, f"SHA-256 mismatch on {rel}: expected {expected}, got {actual}"
        verified_cnt += 1

    assert verified_cnt >= 9, f"Expected at least 9 committed files verified, got {verified_cnt}"
    logger.info(
        f"[Frozen Check 4] PASS: SHA-256 verified {verified_cnt} present files with 0 mismatches"
        + (f" (skipped {len(skipped_files)} untracked local intermediates: {', '.join(skipped_files)})." if skipped_files else ".")
    )
    logger.info("ALL SELF-CONTAINED FROZEN MANUSCRIPT AUDIT CHECKS PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="P61 Final Manuscript Independent Verifier & Cryptographic Freezer.")
    parser.add_argument(
        "--frozen-only",
        action="store_true",
        help="Audit only committed frozen CSVs, JSON metadata, and SHA256SUMS.txt without raw .npz tensors.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_dir = root / "runs" / "final_manuscript_frozen"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_inputs = {
        "runs/stage5_unified_frozen/unified_outputs.npz": root / "runs" / "stage5_unified_frozen" / "unified_outputs.npz",
        "runs/final_manuscript_frozen/outputs_4a_refined.npz": out_dir / "outputs_4a_refined.npz",
        "runs/stage4_final/audit_4a_lipschitz.csv": root / "runs" / "stage4_final" / "audit_4a_lipschitz.csv",
        "runs/stage3a_biotac_v2/ablation_2x2.csv": root / "runs" / "stage3a_biotac_v2" / "ablation_2x2.csv",
    }
    missing_inputs = [rel for rel, path in raw_inputs.items() if not path.exists()]

    if args.frozen_only or missing_inputs:
        logger = setup_logger(None)
        logger.info("=== P61 Final Manuscript Self-Contained Frozen Artifact Audit ===")
        verify_frozen_artifacts_only(root, out_dir, logger, missing_inputs)
        return

    logger = setup_logger(out_dir / "verify_final.log")
    logger.info("=== P61 Final Manuscript Single-Source Verification & Cryptographic Freeze ===")

    d_uni = np.load(raw_inputs["runs/stage5_unified_frozen/unified_outputs.npz"], allow_pickle=False)
    d_4a = np.load(raw_inputs["runs/final_manuscript_frozen/outputs_4a_refined.npz"], allow_pickle=False)
    with open(out_dir / "meta_4a_refined.json", "r", encoding="utf-8") as f:
        meta_4a = json.load(f)
    df_coarse_4a = pd.read_csv(raw_inputs["runs/stage4_final/audit_4a_lipschitz.csv"])
    df_2x2 = pd.read_csv(raw_inputs["runs/stage3a_biotac_v2/ablation_2x2.csv"])

    # ==========================================================================
    # 1. HARD ANTI-LEAKAGE ASSERTIONS (BIOTAC + 16-CH ELASTIC)
    # ==========================================================================
    bt_gid = d_uni["bt_all_group_id"]
    bt_oid = d_uni["bt_all_object_id"]
    bt_splits = {
        "ID_Train": d_uni["bt_idx_train"],
        "ID_Calib": d_uni["bt_idx_calib"],
        "ID_Test": d_uni["bt_idx_test"],
        "OOD_CrossObj": d_uni["bt_idx_ood"],
    }
    bt_gsets = {k: set(np.unique(bt_gid[v]).tolist()) for k, v in bt_splits.items()}
    assert (len(bt_gsets["ID_Train"]), len(bt_gsets["ID_Calib"]), len(bt_gsets["ID_Test"]), len(bt_gsets["OOD_CrossObj"])) == (450, 150, 150, 250)
    snames = list(bt_gsets.keys())
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            assert bt_gsets[snames[i]].isdisjoint(bt_gsets[snames[j]]), f"BioTac leakage {snames[i]} vs {snames[j]}"
    id_objs = set(np.unique(bt_oid[np.concatenate([bt_splits["ID_Train"], bt_splits["ID_Calib"], bt_splits["ID_Test"]])]).tolist())
    ood_objs = set(np.unique(bt_oid[bt_splits["OOD_CrossObj"]]).tolist())
    assert id_objs.isdisjoint(ood_objs) and len(id_objs) == 15 and len(ood_objs) == 5

    el_tr = set(np.unique(d_uni["el_train_gids"]).tolist())
    el_ca = set(np.unique(d_uni["el_calib_gids"]).tolist())
    el_te = set(np.unique(d_uni["el_test_gids"]).tolist())
    assert (len(el_tr), len(el_ca), len(el_te)) == (15, 5, 5)
    assert el_tr.isdisjoint(el_ca) and el_tr.isdisjoint(el_te) and el_ca.isdisjoint(el_te)
    logger.info("[Check 1] PASS: Zero group/object leakage on BioTac (450/150/150/250; 15 vs 5 mats) and 16-ch Elastic (15/5/5 indenters).")

    # ==========================================================================
    # 2. FINAL TABLE 1: BIOTAC (5 CANONICAL METHODS, COMPLETE PR-CP CURVES)
    # ==========================================================================
    yt = d_uni["bt_y_true"]
    pb, pe = d_uni["bt_pred_base"], d_uni["bt_pred_ens"]
    q_scp, q_ens = float(d_uni["bt_q_scp"]), float(d_uni["bt_q_ens"])
    loc_cal, loc_te, loc_ood, loc_m19 = (
        d_uni["bt_loc_calib"],
        d_uni["bt_loc_test"],
        d_uni["bt_loc_ood"],
        d_uni["bt_loc_mat19"],
    )

    # Single canonical Unified_CPW (w_preimage=1, w_pr=1, w_epi=1, empty_gate=True)
    canonical_bt_methods = [
        ("Standard_SCP", pb, None, q_scp),
        ("Deep_Ensembles_5x", pe, d_uni["bt_score_ens"], q_ens),
        ("Mahalanobis_OOD", pb, d_uni["bt_score_maha"], q_scp),
        ("PR-CP", pb, d_uni["bt_score_pr"], q_scp),
        ("Unified_CPW", pe, d_uni["bt_score_full"], q_ens),
    ]

    t1_rows = []
    logger.info("[Table 1] BioTac_slide_20_50 (5 Canonical Methods: 100/90/80/70/50% + Deploy ID95):")
    for sl_name, loc in [("ID_Test", loc_te), ("OOD_CrossObj", loc_ood), ("mat19", loc_m19)]:
        logger.info(f"--- BioTac Slice: {sl_name} (n={len(loc)}) ---")
        for mname, yp, sc, qh in canonical_bt_methods:
            # 100% baseline anchor for EVERY method
            r100 = eval_mask(yt[loc], yp[loc], np.ones(len(loc), dtype=bool), qh, scores=(sc[loc] if sc is not None else None))
            t1_rows.append({"benchmark": "BioTac_20ch", "slice_or_regime": sl_name, "method": mname, "mode": "acc_100", **r100})
            if sc is None:
                logger.info(
                    f"  {mname:18s} | Acc=1.000 | Cov={r100['coverage']:.4f} [{r100['coverage_ci_low']:.4f},{r100['coverage_ci_high']:.4f}] | "
                    f"Risk={r100['post_selection_risk']:.4f} | Width={r100['interval_width']:.3f} | MaxL2={r100['max_l2_err']:.2f}"
                )
            else:
                curve_parts = []
                for acc in (0.90, 0.80, 0.70, 0.50):
                    r = eval_at_acc(yt[loc], yp[loc], sc[loc], qh, acc)
                    t1_rows.append({"benchmark": "BioTac_20ch", "slice_or_regime": sl_name, "method": mname, "mode": f"acc_{int(acc*100)}", **r})
                    curve_parts.append(f"{int(acc*100)}%:R={r['post_selection_risk']:.4f}")
                th95 = float(np.percentile(sc[loc_cal], 95.0))
                r95 = eval_mask(yt[loc], yp[loc], sc[loc] <= th95, qh, scores=sc[loc])
                t1_rows.append({"benchmark": "BioTac_20ch", "slice_or_regime": sl_name, "method": mname, "mode": "deploy_id95", **r95})
                logger.info(
                    f"  {mname:18s} | AUROC={r95['auroc']:.4f} | " + " ".join(curve_parts) +
                    f" | ID95: Acc={r95['acceptance_rate']:.4f} (Abst={r95['abstain_rate']:.4f}) "
                    f"Cov={r95['coverage']:.4f} [{r95['coverage_ci_low']:.4f},{r95['coverage_ci_high']:.4f}] "
                    f"Risk={r95['post_selection_risk']:.4f} MaxL2={r95['max_l2_err']:.2f}"
                )

    t1_path = out_dir / "final_table1_biotac.csv"
    pd.DataFrame(t1_rows).to_csv(t1_path, index=False)

    # ==========================================================================
    # 3. FINAL TABLE 2: 3-CH EXACT COLLISION + 16-CH 5 PHYSICAL FAULTS
    # ==========================================================================
    c3_regimes = ["Collision_Pair", "Normal_Saturation", "HighShear_Saturation", "Param_Boundary_Extreme", "ID_Nominal"]
    all_xt = np.vstack([d_uni[f"c3_{r}_x_true"] for r in c3_regimes])
    all_xh = np.vstack([d_uni[f"c3_{r}_x_hat"] for r in c3_regimes])
    all_xmin = np.vstack([d_uni[f"c3_{r}_xmin"] for r in c3_regimes])
    all_xmax = np.vstack([d_uni[f"c3_{r}_xmax"] for r in c3_regimes])
    all_st = np.concatenate([d_uni[f"c3_{r}_status"] for r in c3_regimes])
    all_rc = np.concatenate([d_uni[f"c3_{r}_rcert"] for r in c3_regimes])
    all_spr = np.concatenate([d_uni[f"c3_{r}_s_pr"] for r in c3_regimes])

    n_outer = int(np.all((all_xt >= all_xmin - 1e-12) & (all_xt <= all_xmax + 1e-12), axis=1).sum())
    n_false_cert = int(np.sum((all_st == "CERTIFIED") & (np.max(np.abs(all_xh - all_xt), axis=1) > all_rc + 1e-12)))
    assert n_outer == 20000, f"Expected 20000/20000 outer containment, got {n_outer}"
    assert n_false_cert == 0, f"Expected 0 false certs, got {n_false_cert}"
    assert np.all(d_uni["c3_pair_status"] == "ABSTAIN_AMBIGUOUS")
    logger.info("[Check 2] PASS: 3-ch Exact Backend outer containment = 20,000/20,000 (100.00%), false_cert = 0, 61-T pair = 100% ABSTAIN_AMBIGUOUS.")

    t2_rows = []
    q_linf_3, q_pr_3 = float(d_uni["c3_q_linf_scp"]), float(d_uni["c3_q_pr_cp"])
    for rname, xt, xh, spr, st, rc in [
        (r, d_uni[f"c3_{r}_x_true"], d_uni[f"c3_{r}_x_hat"], d_uni[f"c3_{r}_s_pr"], d_uni[f"c3_{r}_status"], d_uni[f"c3_{r}_rcert"])
        for r in c3_regimes
    ] + [("ALL_20000", all_xt, all_xh, all_spr, all_st, all_rc)]:
        for mname, mask, rad, sc in [
            ("Standard_SCP", np.ones(len(xt), dtype=bool), q_linf_3, None),
            ("PR-CP", spr <= q_pr_3, q_linf_3, spr),
            ("Unified_CPW", st == "CERTIFIED", rc, rc),
        ]:
            r = eval_mask(xt, xh, mask, rad, scores=sc, use_linf=True)
            t2_rows.append({
                "benchmark": "Exact_3Ch_Collision",
                "slice_or_regime": rname,
                "fault_mechanism": FAULT_MECHANISMS[rname],
                "method": mname,
                "mode": "deploy_gate",
                **r,
            })

    q_scp_el, q_ens_el, q_pr_el, th_ens_el = (
        float(d_uni["el_q_scp"]),
        float(d_uni["el_q_ens"]),
        float(d_uni["el_q_pr"]),
        float(d_uni["el_th_ens95"]),
    )
    el_regimes = ["ID_Test", "Fault_Delam", "Fault_UniformScale30", "Fault_HighShear", "Fault_EdgeSat", "Fault_Sat1Ch"]
    logger.info("[Table 2] 16-ch Elastic Array (ID_Test + 5 Physical Faults — Local Delam vs Global UniformScale30):")
    for reg in el_regimes:
        ft = d_uni[f"el_{reg}_F_true"]
        pb_e, pe_e = d_uni[f"el_{reg}_pred_base"], d_uni[f"el_{reg}_pred_ens"]
        se_e, spr_e = d_uni[f"el_{reg}_score_ens"], d_uni[f"el_{reg}_score_pr"]
        st_p, sc_p = d_uni[f"el_{reg}_pass_status"], d_uni[f"el_{reg}_pass_score"]
        st_d, sc_d = d_uni[f"el_{reg}_prop_status"], d_uni[f"el_{reg}_prop_score"]

        logger.info(f"--- 16-ch Elastic: {reg} [{FAULT_MECHANISMS[reg].split(' ')[0]}] ---")
        for mname, pred, mask, qh, sc in [
            ("Standard_SCP", pb_e, np.ones(len(ft), dtype=bool), q_scp_el, None),
            ("Deep_Ensembles_5x", pe_e, se_e <= th_ens_el, q_ens_el, se_e),
            ("PR-CP", pb_e, spr_e <= q_pr_el, q_scp_el, spr_e),
            ("Unified_CPW", pb_e, st_p == "CERTIFIED", q_scp_el, sc_p),
            ("Unified_CPW_Proprio", pb_e, st_d == "CERTIFIED", q_scp_el, sc_d),
        ]:
            r = eval_mask(ft, pred, mask, qh, scores=sc, use_linf=False)
            t2_rows.append({
                "benchmark": "Elastic_16Ch_5Faults",
                "slice_or_regime": reg,
                "fault_mechanism": FAULT_MECHANISMS[reg],
                "method": mname,
                "mode": "deploy_id95",
                **r,
            })
            cov_s = f"{r['coverage']:.4f}" if np.isfinite(r["coverage"]) else "  nan "
            ml2_s = f"{r['max_l2_err']:.3f}" if np.isfinite(r["max_l2_err"]) else "  nan"
            logger.info(
                f"  {mname:20s} | Acc={r['acceptance_rate']:.4f} (Abst={r['abstain_rate']:.4f}) | "
                f"Cov={cov_s} | Risk={r['post_selection_risk']:.4f} | MaxL2={ml2_s}"
            )

    t2_path = out_dir / "final_table2_faults_and_collisions.csv"
    pd.DataFrame(t2_rows).to_csv(t2_path, index=False)

    # ==========================================================================
    # 4. FINAL TABLE 3: UNIFIED ABLATIONS
    #    Section A: BioTac 2x2 (44ch/20ch x Unweighted/Normalized)
    #    Section B: BioTac Grid-Refinement & Strict-Gate vs Lipschitz Compensation
    #    Section C: BioTac Unified_CPW Component Axis Ablation
    # ==========================================================================
    t3_rows = []

    # --- Section A: 2x2 Channel/Metric Ablation ---
    for _, row in df_2x2.iterrows():
        t3_rows.append({
            "ablation_section": "A_BioTac_2x2_Channel_Metric",
            "variant": str(row["config"]),
            "slice_or_regime": row["slice"],
            "operating_mode": "preimage_empty_gate_and_70pct_acc",
            "acceptance_rate": float(1.0 - row["empty_rate"]),
            "abstain_rate": float(row["empty_rate"]),
            "outer_coverage_acc": float("nan"),
            "scp_coverage_acc": float(row["cov_at_70"]),
            "post_selection_risk": float(row["risk_at_70"]),
            "envelope_or_width": float("nan"),
            "max_l2_err": float(row["max_l2_at_70"]),
            "notes": f"AUROC_preimage={row['auroc_preimage']:.4f}; AUROC_dmin={row['auroc_dmin']:.4f}; Risk@50%={row['risk_at_50']:.4f}",
        })

    # --- Section B: Coarse (41^3) vs Refined Isotropic (45x105x35) Lipschitz Tradeoff ---
    # First assert monotonicity on refined grid: empty(l2_p99) <= empty(dir_p95) <= empty(strict)
    e_str = d_4a["ref_strict_empty"]
    e_dir = d_4a["ref_dir_p95_empty"]
    e_p99 = d_4a["ref_l2_p99_empty"]
    assert float(e_p99.mean()) <= float(e_dir.mean()) + 1e-9 <= float(e_str.mean()) + 1e-9, "Grid monotonicity violated!"
    logger.info("[Check 3] PASS: Refined 45x105x35 grid compensation monotonicity verified (empty_l2_p99 <= empty_dir_p95 <= empty_strict).")

    # Include coarse 41^3 rows from Stage 4A reference
    coarse_mode_map = {
        "Uncompensated": ("Coarse_41x41x41_StrictGate", "strict_gate_interception_preserving"),
        "Compensated_Lp99_rgrid": ("Coarse_41x41x41_Compensated_Lp99", "grid_compensated_coverage_preserving"),
        "Compensated_Lmax_rgrid": ("Coarse_41x41x41_Compensated_Lmax", "grid_compensated_coverage_preserving"),
    }
    for _, row in df_coarse_4a.iterrows():
        vname, op_mode = coarse_mode_map[row["compensation_mode"]]
        t3_rows.append({
            "ablation_section": "B_Grid_Lipschitz_Tradeoff",
            "variant": vname,
            "slice_or_regime": row["slice"],
            "operating_mode": op_mode,
            "acceptance_rate": float(row["acceptance_rate"]),
            "abstain_rate": float(row["empty_abstain_rate"]),
            "outer_coverage_acc": float(row["outer_cov_on_accepted"]),
            "scp_coverage_acc": float(row["scp_cov_on_accepted"]),
            "post_selection_risk": float(row["scp_post_selection_risk"]),
            "envelope_or_width": float(row["mean_2rcert_width_N"]),
            "max_l2_err": float(row["max_l2_err_accepted_N"]),
            "notes": f"41^3=68,921 pts; h_y=0.5226N; ||h||_2=0.5863N; eps/Delta={row['eps_grid_over_delta_med']:.4f}; r_grid={row['r_grid_N']:.4f}N",
        })

    # Compute refined 45x105x35 rows independently from outputs_4a_refined.npz
    y_true_to = d_4a["y_true_to"].astype(np.float64)
    y_pred_to = d_4a["y_pred_to"].astype(np.float64)
    q_scp_4a = float(meta_4a["q_hat_scp"])
    g_info = meta_4a["grids"]["refined_45x105x35"]
    ref_slices = [("ID_Test", d_4a["to_test_idx"]), ("OOD_CrossObj", d_4a["to_ood_idx"]), ("mat19", d_4a["to_mat19_idx"])]
    ref_variants = [
        ("ref_strict", "Refined_45x105x35_StrictGate", "strict_gate_interception_preserving", "165,375 pts; h~0.194N; eps_grid=0, r_grid=0"),
        ("ref_dir_p95", "Refined_45x105x35_Compensated_DirP95", "grid_compensated_balanced", f"165,375 pts; h~0.194N; dir P95 eps/Delta={g_info['eps_dir_p95_over_delta_med']:.4f}; r_grid={g_info['r_grid']:.4f}N"),
        ("ref_l2_p99", "Refined_45x105x35_Compensated_Lp99", "grid_compensated_coverage_preserving", f"165,375 pts; h~0.194N; L_p99 eps/Delta={g_info['eps_l2_p99_over_delta_med']:.4f}; r_grid={g_info['r_grid']:.4f}N"),
    ]
    logger.info("[Table 3B] Coarse (41^3) vs Refined Isotropic (45x105x35) Strict-Gate vs Compensated Audit:")
    for tag, vname, op_mode, note in ref_variants:
        emp = d_4a[f"{tag}_empty"]
        xmin = d_4a[f"{tag}_xmin"].astype(np.float64)
        xmax = d_4a[f"{tag}_xmax"].astype(np.float64)
        rcert = d_4a[f"{tag}_rcert"].astype(np.float64)
        for sl_name, idx in ref_slices:
            yt_s, yp_s = y_true_to[idx], y_pred_to[idx]
            emp_s, xm_s, xx_s, rc_s = emp[idx], xmin[idx], xmax[idx], rcert[idx]
            acc_m = ~emp_s
            n_s = len(idx)
            n_acc = int(acc_m.sum())
            emp_rate = float(emp_s.mean())
            l2_s = np.linalg.norm(yp_s - yt_s, axis=1)
            in_box = np.all((yt_s >= xm_s - 1e-9) & (yt_s <= xx_s + 1e-9), axis=1)
            if n_acc > 0:
                outer_cov = float(in_box[acc_m].mean())
                scp_cov = float((l2_s[acc_m] <= q_scp_4a + 1e-12).mean())
                scp_risk = float(1.0 - scp_cov)
                mean_2rc = float(2.0 * np.mean(rc_s[acc_m]))
                max_l2 = float(np.max(l2_s[acc_m]))
            else:
                outer_cov = scp_cov = mean_2rc = max_l2 = float("nan")
                scp_risk = 0.0
            t3_rows.append({
                "ablation_section": "B_Grid_Lipschitz_Tradeoff",
                "variant": vname,
                "slice_or_regime": sl_name,
                "operating_mode": op_mode,
                "acceptance_rate": float(1.0 - emp_rate),
                "abstain_rate": emp_rate,
                "outer_coverage_acc": outer_cov,
                "scp_coverage_acc": scp_cov,
                "post_selection_risk": scp_risk,
                "envelope_or_width": mean_2rc,
                "max_l2_err": max_l2,
                "notes": note,
            })
            logger.info(
                f"  {vname:38s} | {sl_name:12s} | Empty(Abst)={emp_rate:.4f} | OuterCov(Acc)={outer_cov:.4f} | "
                f"SCP_Risk(Acc)={scp_risk:.4f} | Mean2R={mean_2rc:.2f} | MaxL2={max_l2:.2f}"
            )

    # --- Section C: Unified_CPW Component Axis Ablation on BioTac (deploy_id95) ---
    comp_variants = [
        ("PR-CP_PointResidual_Only (0,1,0)", pb, d_uni["bt_score_pr"], q_scp),
        ("Preimage_Only (1,0,0)", pb, d_uni["bt_score_pre"], q_scp),
        ("Preimage_Plus_Epi (1,0,1)", pe, d_uni["bt_score_hyb"], q_ens),
        ("Unified_CPW_Canonical (1,1,1)", pe, d_uni["bt_score_full"], q_ens),
    ]
    for vname, yp, sc, qh in comp_variants:
        th95 = float(np.percentile(sc[loc_cal], 95.0))
        for sl_name, loc in [("ID_Test", loc_te), ("OOD_CrossObj", loc_ood), ("mat19", loc_m19)]:
            r = eval_mask(yt[loc], yp[loc], sc[loc] <= th95, qh, scores=sc[loc])
            t3_rows.append({
                "ablation_section": "C_Unified_CPW_Axis_Ablation",
                "variant": vname,
                "slice_or_regime": sl_name,
                "operating_mode": "deploy_id95",
                "acceptance_rate": r["acceptance_rate"],
                "abstain_rate": r["abstain_rate"],
                "outer_coverage_acc": float("nan"),
                "scp_coverage_acc": r["coverage"],
                "post_selection_risk": r["post_selection_risk"],
                "envelope_or_width": r["interval_width"],
                "max_l2_err": r["max_l2_err"],
                "notes": f"AUROC={r['auroc']:.4f}; 95CI=[{r['coverage_ci_low']:.4f},{r['coverage_ci_high']:.4f}]",
            })

    t3_path = out_dir / "final_table3_ablations.csv"
    pd.DataFrame(t3_rows).to_csv(t3_path, index=False)

    # ==========================================================================
    # 5. SINGLE-SOURCE CRYPTOGRAPHIC SHA-256 FREEZE + READ-BACK ASSERTION
    # ==========================================================================
    freeze_files = [
        t1_path,
        t2_path,
        t3_path,
        out_dir / "outputs_4a_refined.npz",
        out_dir / "meta_4a_refined.json",
        root / "runs" / "stage5_unified_frozen" / "unified_outputs.npz",
        root / "runs" / "stage5_unified_frozen" / "unified_meta.json",
        root / "runs" / "stage4_final" / "audit_4a_lipschitz.csv",
        root / "runs" / "stage3a_biotac_v2" / "ablation_2x2.csv",
        root / "src" / "unified_cpw.py",
        root / "src" / "cpw_exact_3ch.py",
        root / "src" / "run_unified_benchmarks.py",
        root / "src" / "study_4a_biotac_closure.py",
        root / "src" / "verify_final_manuscript.py",
    ]
    sha_lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in freeze_files]
    sha_path = out_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Independent read-back verification
    for line in sha_path.read_text(encoding="utf-8").strip().splitlines():
        expected, rel = line.split("  ", 1)
        assert sha256_file(root / rel) == expected, f"SHA-256 verification failed for {rel}"

    logger.info(f"Exported final_table1_biotac.csv ({len(t1_rows)} rows)")
    logger.info(f"Exported final_table2_faults_and_collisions.csv ({len(t2_rows)} rows)")
    logger.info(f"Exported final_table3_ablations.csv ({len(t3_rows)} rows)")
    logger.info(f"Froze & read-back verified {len(freeze_files)}/{len(freeze_files)} SHA-256 checksums -> {sha_path}")
    logger.info("ALL FINAL MANUSCRIPT AUDIT AND SINGLE-SOURCE FREEZE ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
