"""
PhysCert A-V2.2 Consolidated Master Summary Exporter & R08 Strict V1 Guard
(P61_PhysCert/src/v2/export_v2_master_summary.py).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_DIR.parent
for p in (str(V2_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from physcert_v2 import sha256_file, verify_v1_baseline_strict


def read_csv_preserving_na_display(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=True, na_values=[""])
    raw = pd.read_csv(path, dtype={"cond_risk_display": str}, keep_default_na=False)
    df["cond_risk_display"] = raw["cond_risk_display"]
    return df


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    v2_dir = root / "runs" / "v2_working"

    v1_checked, v1_skipped = verify_v1_baseline_strict(root)

    df_bnb = read_csv_preserving_na_display(v2_dir / "v2_bnb_vs_grid.csv")
    df_bt = read_csv_preserving_na_display(v2_dir / "v2_biotac_selective_crc.csv")
    df_el = read_csv_preserving_na_display(v2_dir / "v2_elastic_robustness.csv")
    with open(v2_dir / "v2_summary.json", "r", encoding="utf-8") as f:
        s_meta = json.load(f)

    for name, df in (("v2_biotac_selective_crc.csv", df_bt), ("v2_elastic_robustness.csv", df_el)):
        z = df[df["n_accepted"] == 0]
        assert np.all(pd.isna(z["cond_risk"])) and np.all(z["cond_risk_display"] == "N/A"), f"Zero-acc failed in {name}"

    master_rows = []

    for _, r in df_bnb.iterrows():
        cr_str = str(r["cond_risk_display"])
        cr_val = float("nan") if cr_str == "N/A" else float(cr_str.rstrip("%")) / 100.0
        master_rows.append({
            "section": "1_BnB_vs_UniformGrid",
            "benchmark": r["benchmark"],
            "method": r["solver"],
            "slice_or_scenario": "All_5Regimes" if "3Ch" in str(r["benchmark"]) else "ID_Test_N300",
            "enclosure_or_calib_mode": str(r["enclosure_mode"]),
            "norm_and_budget": "Linf<=1.00N" if "3Ch" in str(r["benchmark"]) else "L2<=0.30N",
            "acceptance_rate": float(r["acceptance_rate"]),
            "cond_risk": cr_val,
            "cond_risk_display": cr_str,
            "block_boot_ci_95": "N/A",
            "outer_cov": float(r["outer_cov"]),
            "budget_unresolved_rate": float(r["budget_unresolved_rate"]),
            "mean_diam_l2_N": float(r["mean_diam_l2"]),
            "mean_box_vol_N3": float(r["mean_box_vol"]),
            "mean_nodes": float(r["mean_nodes"]),
            "ms_per_frame": float(r["ms_per_frame"]),
        })

    for _, r in df_bt.iterrows():
        bci = (
            f"[{float(r['block_boot_risk_ci_low'])*100:.2f}%,{float(r['block_boot_risk_ci_high'])*100:.2f}%]"
            if pd.notna(r["block_boot_risk_ci_low"]) else "N/A"
        )
        master_rows.append({
            "section": "2_BioTac_SelectiveCRC_R2",
            "benchmark": "BioTac_20ch_R2",
            "method": r["method"],
            "slice_or_scenario": f"{r['slice']} (eps={float(r['eps_safe_L2']):.2f}N,d={float(r['delta_target']):.2f})",
            "enclosure_or_calib_mode": str(r["calib_mode"]),
            "norm_and_budget": f"L2<={float(r['eps_safe_L2']):.2f}N,d={float(r['delta_target']):.2f}",
            "acceptance_rate": float(r["acceptance_rate"]),
            "cond_risk": float(r["cond_risk"]) if pd.notna(r["cond_risk"]) else float("nan"),
            "cond_risk_display": str(r["cond_risk_display"]),
            "block_boot_ci_95": bci,
            "outer_cov": float("nan"),
            "budget_unresolved_rate": float("nan"),
            "mean_diam_l2_N": float("nan"),
            "mean_box_vol_N3": float("nan"),
            "mean_nodes": float("nan"),
            "ms_per_frame": float("nan"),
        })

    sec_map = {
        "Stiffness_Sweep": "3_Elastic_StiffnessSweep_SameInfo",
        "Depth_Perturbation": "4_Elastic_DepthPerturb",
        "Latent_Position_p": "5_Elastic_LatentPosition_p_R01",
        "Active_Probing": "6_Elastic_ActiveProbing_CalibFit",
    }
    for suite, sec in sec_map.items():
        sub = df_el[df_el["suite"] == suite]
        if suite == "Depth_Perturbation":
            sub = sub[sub["method"].str.contains("Proprio")]
        elif suite == "Latent_Position_p":
            sub = sub[sub["method"].isin(["PR-CP_Proprio", "Unified_CPW_V2", "Unified_CPW_Proprio_V2"])]
        elif suite == "Active_Probing":
            sub = sub[sub["method"] == "Unified_CPW_Proprio_V2"]

        for _, r in sub.iterrows():
            bci = (
                f"[{float(r['block_boot_risk_ci_low'])*100:.2f}%,{float(r['block_boot_risk_ci_high'])*100:.2f}%]"
                if pd.notna(r["block_boot_risk_ci_low"]) else "N/A"
            )
            master_rows.append({
                "section": sec,
                "benchmark": "Elastic_16Ch_V2.2",
                "method": r["method"],
                "slice_or_scenario": r["scenario"],
                "enclosure_or_calib_mode": str(r["enclosure_mode"]),
                "norm_and_budget": "L2<=0.30N,d=0.05",
                "acceptance_rate": float(r["acceptance_rate"]),
                "cond_risk": float(r["cond_risk"]) if pd.notna(r["cond_risk"]) else float("nan"),
                "cond_risk_display": str(r["cond_risk_display"]),
                "block_boot_ci_95": bci,
                "outer_cov": float(r["outer_cov"]) if pd.notna(r["outer_cov"]) else float("nan"),
                "budget_unresolved_rate": float(r["budget_unresolved_rate"]) if pd.notna(r["budget_unresolved_rate"]) else float("nan"),
                "mean_diam_l2_N": float(r["mean_diam_l2"]) if pd.notna(r["mean_diam_l2"]) else float("nan"),
                "mean_box_vol_N3": float(r["mean_box_vol"]) if pd.notna(r["mean_box_vol"]) else float("nan"),
                "mean_nodes": float("nan"),
                "ms_per_frame": float(r["ms_per_frame"]) if pd.notna(r["ms_per_frame"]) and float(r["ms_per_frame"]) > 0 else float("nan"),
            })

    df_master = pd.DataFrame(master_rows)
    master_csv = v2_dir / "v2_master_summary.csv"
    df_master.to_csv(master_csv, index=False)

    ap_sub = df_el[(df_el["suite"] == "Active_Probing") & (df_el["method"] == "Unified_CPW_Proprio_V2")]
    ap_records = []
    for _, r in ap_sub.iterrows():
        ap_records.append({
            "scenario": str(r["scenario"]),
            "acceptance_rate": float(r["acceptance_rate"]),
            "cond_risk": None if pd.isna(r["cond_risk"]) else float(r["cond_risk"]),
            "cond_risk_display": str(r["cond_risk_display"]),
            "outer_cov": None if pd.isna(r["outer_cov"]) else float(r["outer_cov"]),
            "budget_unresolved_rate": None if pd.isna(r["budget_unresolved_rate"]) else float(r["budget_unresolved_rate"]),
            "mean_diam_l2_N": None if pd.isna(r["mean_diam_l2"]) else float(r["mean_diam_l2"]),
            "mean_box_vol_N3": None if pd.isna(r["mean_box_vol"]) else float(r["mean_box_vol"]),
            "ms_per_frame": float(r["ms_per_frame"]),
        })

    master_json_obj = {
        "version": "PhysCert_A_V2.2_R2Fixed",
        "r2_fixes_applied": s_meta.get("r2_fixes_applied", []),
        "v1_baseline_guard": {
            "directory": "runs/final_manuscript_frozen/",
            "untouched": True,
            "sha256_files_verified": v1_checked,
            "optional_untracked_skipped": len(v1_skipped),
        },
        "v2_working_artifacts": {
            "v2_master_summary.csv": {"rows": int(len(df_master)), "sha256": sha256_file(master_csv)},
            "v2_bnb_vs_grid.csv": {"rows": int(len(df_bnb)), "sha256": sha256_file(v2_dir / "v2_bnb_vs_grid.csv")},
            "v2_biotac_selective_crc.csv": {"rows": int(len(df_bt)), "sha256": sha256_file(v2_dir / "v2_biotac_selective_crc.csv")},
            "v2_elastic_robustness.csv": {"rows": int(len(df_el)), "sha256": sha256_file(v2_dir / "v2_elastic_robustness.csv")},
        },
        "active_probe_calib_fit": s_meta.get("active_probe_calib_fit", {}),
        "active_probe_results": ap_records,
        "study_runtime_sec": s_meta.get("total_sec"),
    }
    master_json = v2_dir / "v2_master_summary.json"
    with open(master_json, "w", encoding="utf-8") as f:
        json.dump(master_json_obj, f, indent=2)

    print(f"[V2.2 Master Export] V1 baseline 100% untouched ({v1_checked} SHA-256 verified).")
    print(f"[V2.2 Master Export] Saved {master_csv.name} ({len(df_master)} rows) & {master_json.name}.")


if __name__ == "__main__":
    main()
