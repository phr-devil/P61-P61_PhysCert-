"""
Independent Auditor for PhysCert A-V2.2 (R2 Fixed) & Strict V1 Guard
(P61_PhysCert/src/v2/verify_v2_benchmarks.py).

R08 Fix: Uses `verify_v1_baseline_strict` so ANY missing or modified required V1
file immediately fails loudly (never passes with 0 verified files!).
"""

import hashlib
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

from physcert_v2 import verify_v1_baseline_strict


def check_zero_acc_hygiene(df: pd.DataFrame, name: str) -> None:
    z = df[df["n_accepted"] == 0]
    for _, row in z.iterrows():
        assert pd.isna(row["cond_risk"]), f"{name}: n_accepted=0 has non-NaN cond_risk={row['cond_risk']}"
        assert str(row["cond_risk_display"]) == "N/A", f"{name}: n_accepted=0 display={row['cond_risk_display']}"
    nz = df[df["n_accepted"] > 0]
    assert np.all(np.isfinite(nz["cond_risk"])), f"{name}: n_accepted>0 has non-finite cond_risk"
    print(f"[Zero-Acc Hygiene] PASS on {name}: {len(z)} zero-acceptance rows strictly marked N/A.")


def audit_master_summary(v2_dir: Path) -> None:
    master_csv = v2_dir / "v2_master_summary.csv"
    master_json = v2_dir / "v2_master_summary.json"
    assert master_csv.exists() and master_json.exists(), "Missing committed v2_master_summary.{csv,json}"

    with open(master_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    m_info = meta["v2_working_artifacts"]["v2_master_summary.csv"]
    expected_sha = m_info["sha256"]
    actual_sha = hashlib.sha256(master_csv.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f"Master CSV SHA-256 mismatch: {actual_sha} != {expected_sha}"

    df_m = pd.read_csv(master_csv, keep_default_na=True, na_values=[""])
    df_m_str = pd.read_csv(master_csv, dtype=str, keep_default_na=False)
    assert len(df_m) == int(m_info["rows"]), f"Row count mismatch: {len(df_m)} != {m_info['rows']}"

    z_mask = df_m["acceptance_rate"].notna() & (df_m["acceptance_rate"] == 0.0)
    for idx in df_m[z_mask].index:
        assert df_m_str.loc[idx, "cond_risk_display"] == "N/A", (
            f"Master row {idx} has acceptance_rate=0 but cond_risk_display={df_m_str.loc[idx, 'cond_risk_display']}"
        )
    print(
        f"[Master Summary] PASS: {len(df_m)} rows, SHA-256 verified, "
        f"{int(z_mask.sum())} zero-acceptance rows strictly marked N/A."
    )


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    v2_dir = root / "runs" / "v2_working"

    n_ok, skipped = verify_v1_baseline_strict(root)
    print(f"[V1 Guard R08] PASS: V1 historical baseline 100% untouched ({n_ok} SHA-256 verified, {len(skipped)} optional skipped).")

    audit_master_summary(v2_dir)

    raw_paths = [
        v2_dir / "v2_bnb_vs_grid.csv",
        v2_dir / "v2_biotac_selective_crc.csv",
        v2_dir / "v2_elastic_robustness.csv",
        v2_dir / "v2_summary.json",
    ]
    if not all(p.exists() for p in raw_paths):
        print("[Raw Tables] Skipped (gitignored local outputs not present in clean checkout; master summary verified).")
        print("ALL PHYSCERT A-V2.2 CLEAN-CHECKOUT AUDIT CHECKS PASSED.")
        return

    df_bnb = pd.read_csv(v2_dir / "v2_bnb_vs_grid.csv", keep_default_na=False)
    df_bt = pd.read_csv(v2_dir / "v2_biotac_selective_crc.csv", keep_default_na=True, na_values=[""])
    df_el = pd.read_csv(v2_dir / "v2_elastic_robustness.csv", keep_default_na=True, na_values=[""])
    with open(v2_dir / "v2_summary.json", "r", encoding="utf-8") as f:
        summ = json.load(f)

    df_bt["cond_risk_display"] = pd.read_csv(v2_dir / "v2_biotac_selective_crc.csv", dtype={"cond_risk_display": str}, keep_default_na=False)["cond_risk_display"]
    df_el["cond_risk_display"] = pd.read_csv(v2_dir / "v2_elastic_robustness.csv", dtype={"cond_risk_display": str}, keep_default_na=False)["cond_risk_display"]

    check_zero_acc_hygiene(df_bt, "v2_biotac_selective_crc.csv")
    check_zero_acc_hygiene(df_el, "v2_elastic_robustness.csv")

    c3_bnb = df_bnb[(df_bnb["benchmark"] == "Exact_3Ch_N1000") & (df_bnb["solver"] == "Adaptive_BnB_V2")].iloc[0]
    c3_g31 = df_bnb[(df_bnb["benchmark"] == "Exact_3Ch_N1000") & (df_bnb["solver"] == "Uniform_Grid_31x31x31")].iloc[0]
    assert abs(float(c3_bnb["outer_cov"]) - 1.0) < 1e-12
    assert int(c3_bnb["false_cert_count"]) == 0
    assert float(c3_bnb["mean_nodes"]) < 0.1 * float(c3_g31["mean_nodes"])
    print(
        f"[Task 2 BnB] PASS: 3-ch BnB OuterCov=100.00%, FalseCert=0, Nodes={float(c3_bnb['mean_nodes']):.0f} "
        f"vs Grid31={float(c3_g31['mean_nodes']):.0f} ({float(c3_g31['mean_nodes'])/float(c3_bnb['mean_nodes']):.1f}x reduction)."
    )

    sz = df_el[(df_el["suite"] == "Depth_Perturbation") & (df_el["scenario"].str.endswith("StuckZero")) & (df_el["method"].str.contains("Proprio"))]
    assert np.all(sz["n_accepted"] == 0) and np.all(sz["cond_risk_display"] == "N/A")
    print(f"[Task 4 Fail-Closed] PASS: All {len(sz)} proprioceptive StuckZero evaluations rejected 100% with Risk=N/A.")

    # Verify R01 joint_stencil_enclosure mode tag on dp > 0
    lp = df_el[(df_el["suite"] == "Latent_Position_p") & (df_el["scenario"] == "ID_dp_0.5mm") & (df_el["method"] == "Unified_CPW_Proprio_V2")].iloc[0]
    assert str(lp["enclosure_mode"]) == "joint_stencil_enclosure"
    print(f"[R01 Enclosure Mode] PASS: Latent position dp=0.5mm tagged '{lp['enclosure_mode']}' with OuterCov={float(lp['outer_cov'])*100:.2f}%.")
    print(f"ALL PHYSCERT A-V2.2 INDEPENDENT AUDIT CHECKS PASSED (study runtime: {summ['total_sec']:.2f}s).")


if __name__ == "__main__":
    main()
