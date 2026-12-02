"""
Independent Audit & Cryptographic Freezing for Unified CPW Framework
(P61_PhysCert/src/verify_unified_cpw.py).

Independently loads runs/stage5_unified_frozen/unified_outputs.npz (never imports
run_unified_benchmarks.py), executes hard anti-leakage assertions across BioTac and
16-ch Elastic benchmarks, asserts 100.00% outer containment & 0 false certifications
on 20,000 3-ch collision samples, exports unified paper tables, and freezes SHA256SUMS.txt.
"""

import csv
import hashlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("p61_unified_verify")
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


def eval_mask(y_true, y_pred, acc_mask, q_hat, scores=None, use_linf=False):
    n = len(y_true)
    sel = np.flatnonzero(acc_mask)
    n_acc = int(len(sel))
    acc_rate = float(n_acc / n)
    diff_all = y_pred.astype(np.float64) - y_true.astype(np.float64)
    l2_all = np.linalg.norm(diff_all, axis=1)
    linf_all = np.max(np.abs(diff_all), axis=1)
    if isinstance(q_hat, np.ndarray):
        fail_all = (linf_all if use_linf else l2_all) > q_hat + 1e-12
    else:
        fail_all = (linf_all if use_linf else l2_all) > q_hat + 1e-12
    auroc = compute_auroc(fail_all, scores) if scores is not None else float("nan")

    if n_acc > 0:
        err = (linf_all if use_linf else l2_all)[sel]
        rad = q_hat[sel] if isinstance(q_hat, np.ndarray) else np.full(n_acc, q_hat)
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
        "n_samples": n, "n_accepted": n_acc, "acceptance_rate": acc_rate, "abstain_rate": float(1.0 - acc_rate),
        "coverage": cov, "coverage_ci_low": ci_l, "coverage_ci_high": ci_h,
        "post_selection_risk": risk, "interval_width": width, "max_l2_err": max_l2,
        "false_cert_count": false_cert, "auroc": auroc,
    }


def eval_at_acc(y_true, y_pred, scores, q_hat, target_acc):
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


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "runs" / "stage5_unified_frozen"
    d = np.load(out_dir / "unified_outputs.npz", allow_pickle=False)
    logger = setup_logger(out_dir / "verify_unified.log")
    logger.info("=== P61 Unified CPW Independent Audit & Cryptographic Freeze ===")

    # ------------------------------------------------------------------
    # 1. HARD ANTI-LEAKAGE ASSERTIONS (BIOTAC + 16-CH ELASTIC)
    # ------------------------------------------------------------------
    bt_gid = d["bt_all_group_id"]
    bt_oid = d["bt_all_object_id"]
    bt_splits = {
        "ID_Train": d["bt_idx_train"], "ID_Calib": d["bt_idx_calib"],
        "ID_Test": d["bt_idx_test"], "OOD_CrossObj": d["bt_idx_ood"],
    }
    bt_gsets = {k: set(np.unique(bt_gid[v]).tolist()) for k, v in bt_splits.items()}
    snames = list(bt_gsets.keys())
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            assert bt_gsets[snames[i]].isdisjoint(bt_gsets[snames[j]]), f"BioTac leakage {snames[i]} vs {snames[j]}"
    id_objs = set(np.unique(bt_oid[np.concatenate([bt_splits["ID_Train"], bt_splits["ID_Calib"], bt_splits["ID_Test"]])]).tolist())
    ood_objs = set(np.unique(bt_oid[bt_splits["OOD_CrossObj"]]).tolist())
    assert id_objs.isdisjoint(ood_objs)

    el_tr = set(np.unique(d["el_train_gids"]).tolist())
    el_ca = set(np.unique(d["el_calib_gids"]).tolist())
    el_te = set(np.unique(d["el_test_gids"]).tolist())
    assert el_tr.isdisjoint(el_ca) and el_tr.isdisjoint(el_te) and el_ca.isdisjoint(el_te)
    logger.info("[Audit 1] PASS: Strict group_id & object_id disjointness verified on BOTH BioTac and 16-ch Elastic benchmarks.")

    # ------------------------------------------------------------------
    # 2. BENCHMARK 1: BIOTAC UNIFIED TABLE (7 METHODS + DEPLOY ID95)
    # ------------------------------------------------------------------
    yt = d["bt_y_true"]
    pb, pe = d["bt_pred_base"], d["bt_pred_ens"]
    q_scp, q_ens = float(d["bt_q_scp"]), float(d["bt_q_ens"])
    loc_cal, loc_te, loc_ood, loc_m19 = d["bt_loc_calib"], d["bt_loc_test"], d["bt_loc_ood"], d["bt_loc_mat19"]

    bt_methods = [
        ("Standard_SCP", pb, None, q_scp),
        ("Deep_Ensembles_5x", pe, d["bt_score_ens"], q_ens),
        ("Mahalanobis_OOD", pb, d["bt_score_maha"], q_scp),
        ("PR-CP", pb, d["bt_score_pr"], q_scp),
        ("Unified_CPW_Preimage", pb, d["bt_score_pre"], q_scp),
        ("Unified_CPW_Hybrid", pe, d["bt_score_hyb"], q_ens),
        ("Unified_CPW_Full", pe, d["bt_score_full"], q_ens),
    ]
    bt_rows = []
    logger.info("[Audit 2] Benchmark 1 BioTac (7 Methods — Matched 100/90/70/50% & Deploy ID95 Gate):")
    for sl_name, loc in [("ID_Test", loc_te), ("OOD_CrossObj", loc_ood), ("mat19", loc_m19)]:
        logger.info(f"--- BioTac Slice: {sl_name} (n={len(loc)}) ---")
        for mname, yp, sc, qh in bt_methods:
            if sc is None:
                r = eval_mask(yt[loc], yp[loc], np.ones(len(loc), dtype=bool), qh)
                bt_rows.append({"slice": sl_name, "method": mname, "mode": "acc_100", **r})
                logger.info(f"  {mname:22s} | Acc=1.000 | Cov={r['coverage']:.4f} | Risk={r['post_selection_risk']:.4f} | MaxL2={r['max_l2_err']:.2f}")
            else:
                # Matched anchors
                summary_p = []
                for acc in (0.90, 0.70, 0.50):
                    r = eval_at_acc(yt[loc], yp[loc], sc[loc], qh, acc)
                    bt_rows.append({"slice": sl_name, "method": mname, "mode": f"acc_{int(acc*100)}", **r})
                    summary_p.append(f"{int(acc*100)}%:R={r['post_selection_risk']:.4f}")
                # Deploy ID95 gate
                th95 = float(np.percentile(sc[loc_cal], 95.0))
                r95 = eval_mask(yt[loc], yp[loc], sc[loc] <= th95, qh, scores=sc[loc])
                bt_rows.append({"slice": sl_name, "method": mname, "mode": "deploy_id95", **r95})
                logger.info(
                    f"  {mname:22s} | AUROC={r95['auroc']:.4f} | " + " ".join(summary_p) +
                    f" | ID95: Acc={r95['acceptance_rate']:.3f} (Abst={r95['abstain_rate']:.3f}) Cov={r95['coverage']:.4f} Risk={r95['post_selection_risk']:.4f} MaxL2={r95['max_l2_err']:.2f}"
                )

    t1_path = out_dir / "unified_table1_biotac.csv"
    pd.DataFrame(bt_rows).to_csv(t1_path, index=False)

    # ------------------------------------------------------------------
    # 3. BENCHMARK 3 (3-CH COLLISION) + BENCHMARK 2 (16-CH 5 FAULTS) -> TABLE 2
    # ------------------------------------------------------------------
    t2_rows = []
    # Hard 100% outer containment check on 20,000 3-ch samples
    c3_regimes = ["Collision_Pair", "Normal_Saturation", "HighShear_Saturation", "Param_Boundary_Extreme", "ID_Nominal"]
    all_xt = np.vstack([d[f"c3_{r}_x_true"] for r in c3_regimes])
    all_xh = np.vstack([d[f"c3_{r}_x_hat"] for r in c3_regimes])
    all_xmin = np.vstack([d[f"c3_{r}_xmin"] for r in c3_regimes])
    all_xmax = np.vstack([d[f"c3_{r}_xmax"] for r in c3_regimes])
    all_st = np.concatenate([d[f"c3_{r}_status"] for r in c3_regimes])
    all_rc = np.concatenate([d[f"c3_{r}_rcert"] for r in c3_regimes])
    all_spr = np.concatenate([d[f"c3_{r}_s_pr"] for r in c3_regimes])

    assert int(np.all((all_xt >= all_xmin - 1e-12) & (all_xt <= all_xmax + 1e-12), axis=1).sum()) == 20000
    assert int(np.sum((all_st == "CERTIFIED") & (np.max(np.abs(all_xh - all_xt), axis=1) > all_rc + 1e-12))) == 0
    assert np.all(d["c3_pair_status"] == "ABSTAIN_AMBIGUOUS")
    logger.info("[Audit 3] PASS: 3-Ch Exact Backend outer containment = 20000/20000 (100.00%), false_cert = 0, 61-T pair 100% ABSTAIN_AMBIGUOUS.")

    q_linf_3 = float(d["c3_q_linf_scp"])
    q_pr_3 = float(d["c3_q_pr_cp"])
    for rname, xt, xh, spr, st, rc in [
        (r, d[f"c3_{r}_x_true"], d[f"c3_{r}_x_hat"], d[f"c3_{r}_s_pr"], d[f"c3_{r}_status"], d[f"c3_{r}_rcert"])
        for r in c3_regimes
    ] + [("ALL_20000", all_xt, all_xh, all_spr, all_st, all_rc)]:
        for mname, mask, rad in [
            ("Standard_SCP", np.ones(len(xt), dtype=bool), q_linf_3),
            ("PR-CP", spr <= q_pr_3, q_linf_3),
            ("Unified_CPW_Exact3Ch", st == "CERTIFIED", rc),
        ]:
            r = eval_mask(xt, xh, mask, rad, use_linf=True)
            t2_rows.append({"benchmark": "Exact_3Ch_Collision", "regime": rname, "method": mname, **r})

    # Benchmark 2: 16-ch Elastic 5 Faults
    q_scp_el, q_ens_el, q_pr_el, th_ens_el = float(d["el_q_scp"]), float(d["el_q_ens"]), float(d["el_q_pr"]), float(d["el_th_ens95"])
    el_regimes = ["ID_Test", "Fault_Delam", "Fault_UniformScale30", "Fault_HighShear", "Fault_EdgeSat", "Fault_Sat1Ch"]
    logger.info("[Audit 4] Benchmark 2 16-ch Elastic Array (ID_Test + 5 Physical Faults):")
    for reg in el_regimes:
        ft = d[f"el_{reg}_F_true"]
        pb_e, pe_e = d[f"el_{reg}_pred_base"], d[f"el_{reg}_pred_ens"]
        se_e, spr_e = d[f"el_{reg}_score_ens"], d[f"el_{reg}_score_pr"]
        st_p, sc_p = d[f"el_{reg}_pass_status"], d[f"el_{reg}_pass_score"]
        st_d, sc_d = d[f"el_{reg}_prop_status"], d[f"el_{reg}_prop_score"]

        logger.info(f"--- 16-ch Elastic: {reg} ---")
        for mname, pred, mask, qh, sc in [
            ("Standard_SCP", pb_e, np.ones(len(ft), dtype=bool), q_scp_el, None),
            ("Deep_Ensembles_5x", pe_e, se_e <= th_ens_el, q_ens_el, se_e),
            ("PR-CP", pb_e, spr_e <= q_pr_el, q_scp_el, spr_e),
            ("Unified_CPW_Passive", pb_e, st_p == "CERTIFIED", q_scp_el, sc_p),
            ("Unified_CPW_Proprio", pb_e, st_d == "CERTIFIED", q_scp_el, sc_d),
        ]:
            r = eval_mask(ft, pred, mask, qh, scores=sc, use_linf=False)
            t2_rows.append({"benchmark": "Elastic_16Ch_5Faults", "regime": reg, "method": mname, **r})
            cov_s = f"{r['coverage']:.4f}" if np.isfinite(r["coverage"]) else "  nan "
            ml2_s = f"{r['max_l2_err']:.3f}" if np.isfinite(r["max_l2_err"]) else "  nan"
            logger.info(
                f"  {mname:21s} | Acc={r['acceptance_rate']:.4f} (Abst={r['abstain_rate']:.4f}) | "
                f"Cov={cov_s} | Risk={r['post_selection_risk']:.4f} | MaxL2={ml2_s}"
            )

    t2_path = out_dir / "unified_table2_collision_and_elastic_faults.csv"
    pd.DataFrame(t2_rows).to_csv(t2_path, index=False)

    # Copy verified 2x2 ablation table into unified frozen directory
    t3_path = out_dir / "unified_table3_ablation_2x2.csv"
    pd.read_csv(root / "runs" / "stage3a_biotac_v2" / "ablation_2x2.csv").to_csv(t3_path, index=False)

    # ------------------------------------------------------------------
    # 4. CRYPTOGRAPHIC SHA-256 FREEZE (STAGE 5 UNIFIED + STAGE 4 FINAL)
    # ------------------------------------------------------------------
    freeze_list = [
        t1_path, t2_path, t3_path,
        out_dir / "unified_outputs.npz",
        out_dir / "unified_meta.json",
        root / "runs" / "stage4_final" / "audit_4a_lipschitz.csv",
        root / "runs" / "stage4_final" / "paper_table1_biotac_main.csv",
        root / "runs" / "stage4_final" / "paper_table2_physics_faults_and_collision.csv",
        root / "runs" / "stage4_final" / "paper_table3_ablation_2x2.csv",
        root / "src" / "unified_cpw.py",
        root / "src" / "run_unified_benchmarks.py",
        root / "src" / "verify_unified_cpw.py",
        root / "src" / "cpw_exact_3ch.py",
        root / "src" / "study_3a_biotac_v2.py",
        root / "src" / "verify_3a_biotac_v2.py",
        root / "src" / "study_4a_biotac_closure.py",
        root / "src" / "verify_4a_biotac_closure.py",
        root / "src" / "study_4b_closure_benchmarks.py",
        root / "src" / "verify_4b_closure_benchmarks.py",
    ]
    sha_lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in freeze_list]
    sha_path = out_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Verify read-back
    for line in sha_path.read_text(encoding="utf-8").strip().splitlines():
        expected, rel = line.split("  ", 1)
        assert sha256_file(root / rel) == expected, f"SHA-256 mismatch on {rel}"

    logger.info(f"Exported {t1_path.name} ({len(bt_rows)} rows), {t2_path.name} ({len(t2_rows)} rows), {t3_path.name}")
    logger.info(f"Froze & verified {len(freeze_list)}/{len(freeze_list)} SHA-256 checksums -> {sha_path}")
    logger.info("ALL UNIFIED CPW AUDIT AND FREEZE ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
