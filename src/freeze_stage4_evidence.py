"""
Task 4C: Publication-Ready Paper Tables Export & SHA-256 Evidence Freezing
(src/freeze_stage4_evidence.py).

Consolidates independently verified CSV outputs from Stages 2–4 into:
  1. runs/stage4_final/paper_table1_biotac_main.csv
  2. runs/stage4_final/paper_table2_physics_faults_and_collision.csv
  3. runs/stage4_final/paper_table3_ablation_2x2.csv
  4. runs/stage4_final/SHA256SUMS.txt
and verifies every SHA-256 checksum after writing.
"""

import hashlib
from pathlib import Path

import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    s3a_dir = root / "runs" / "stage3a_biotac_v2"
    s4_dir = root / "runs" / "stage4_final"
    s4_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. paper_table1_biotac_main.csv (6 methods @ 100/90/70/50% + Task 4A Lipschitz rows)
    # ------------------------------------------------------------------
    df_3a = pd.read_csv(s3a_dir / "verified_3a_curves.csv")
    df_3a_main = df_3a[df_3a["target_acceptance"].isin([1.0, 0.9, 0.7, 0.5])].copy()
    df_3a_main.insert(0, "section", "BioTac_6Method_RiskAcceptance")
    df_3a_main["abstain_rate"] = 1.0 - df_3a_main["actual_acceptance_rate"]

    df_4a = pd.read_csv(s4_dir / "audit_4a_lipschitz.csv")
    df_4a_fmt = pd.DataFrame({
        "section": "BioTac_4A_Lipschitz_Grid_Audit",
        "slice": df_4a["slice"],
        "method": "CPW_20ch_" + df_4a["compensation_mode"],
        "n_total": df_4a["n_samples"],
        "n_accepted": df_4a["n_accepted"],
        "target_acceptance": df_4a["acceptance_rate"],
        "actual_acceptance_rate": df_4a["acceptance_rate"],
        "abstain_rate": df_4a["empty_abstain_rate"],
        "score_threshold": df_4a["eps_grid_over_delta_med"],
        "coverage": df_4a["outer_cov_on_accepted"],
        "coverage_ci_low": df_4a["outer_cov_ci_low"],
        "coverage_ci_high": df_4a["outer_cov_ci_high"],
        "post_selection_risk": df_4a["outer_post_selection_risk"],
        "interval_width": df_4a["mean_box_width_N"],
        "mae": float("nan"),
        "rmse": float("nan"),
        "max_l2_err": df_4a["max_l2_err_accepted_N"],
    })
    cols_t1 = [
        "section", "slice", "method", "n_total", "n_accepted",
        "target_acceptance", "actual_acceptance_rate", "abstain_rate",
        "coverage", "coverage_ci_low", "coverage_ci_high",
        "post_selection_risk", "interval_width", "mae", "rmse", "max_l2_err",
    ]
    t1 = pd.concat([df_3a_main[cols_t1], df_4a_fmt[cols_t1]], ignore_index=True)
    t1_path = s4_dir / "paper_table1_biotac_main.csv"
    t1.to_csv(t1_path, index=False)

    # ------------------------------------------------------------------
    # 2. paper_table2_physics_faults_and_collision.csv (Exp B1 3ch + Exp B2 16ch)
    # ------------------------------------------------------------------
    df_b1 = pd.read_csv(s4_dir / "audit_4b_b1_collision.csv")
    df_b1_fmt = df_b1.copy()
    df_b1_fmt.insert(0, "benchmark", "ExpB1_3Ch_Collision")
    df_b1_fmt.insert(3, "operating_mode", "calibrated_gate")

    df_b2 = pd.read_csv(s4_dir / "audit_4b_b2_proprio.csv")
    df_b2_fmt = df_b2.copy()
    df_b2_fmt.insert(0, "benchmark", "ExpB2_16Ch_Elastic_Proprio")
    df_b2_fmt["false_cert_count"] = (df_b2_fmt["n_accepted"] * df_b2_fmt["post_selection_risk"]).round().astype("Int64")

    cols_t2 = [
        "benchmark", "regime", "method", "operating_mode", "n_samples", "n_accepted",
        "acceptance_rate", "abstain_rate", "coverage", "coverage_ci_low",
        "coverage_ci_high", "post_selection_risk", "interval_width", "max_l2_err", "false_cert_count",
    ]
    t2 = pd.concat([df_b1_fmt[cols_t2], df_b2_fmt[cols_t2]], ignore_index=True)
    t2_path = s4_dir / "paper_table2_physics_faults_and_collision.csv"
    t2.to_csv(t2_path, index=False)

    # ------------------------------------------------------------------
    # 3. paper_table3_ablation_2x2.csv
    # ------------------------------------------------------------------
    df_abl = pd.read_csv(s3a_dir / "ablation_2x2.csv")
    t3_path = s4_dir / "paper_table3_ablation_2x2.csv"
    df_abl.to_csv(t3_path, index=False)

    # ------------------------------------------------------------------
    # 4. Compute SHA-256 checksums & freeze SHA256SUMS.txt
    # ------------------------------------------------------------------
    freeze_files = [
        # Paper tables & Stage 4 audits
        s4_dir / "paper_table1_biotac_main.csv",
        s4_dir / "paper_table2_physics_faults_and_collision.csv",
        s4_dir / "paper_table3_ablation_2x2.csv",
        s4_dir / "audit_4a_lipschitz.csv",
        s4_dir / "audit_4b_b1_collision.csv",
        s4_dir / "audit_4b_b2_proprio.csv",
        s4_dir / "outputs_4a.npz",
        s4_dir / "outputs_4b.npz",
        s4_dir / "meta_4a.json",
        s4_dir / "meta_4b.json",
        # Stage 1-3 verified tables & core artifacts
        root / "runs" / "stage1_baseline" / "verified_metrics.csv",
        root / "runs" / "stage2a_exact_3ch" / "verified_3ch_metrics.csv",
        root / "runs" / "stage2b_biotac_cpw" / "risk_acceptance_curves.csv",
        root / "runs" / "stage3a_biotac_v2" / "verified_3a_curves.csv",
        root / "runs" / "stage3a_biotac_v2" / "ablation_2x2.csv",
        root / "runs" / "stage3a_biotac_v2" / "outputs_3a.npz",
        root / "runs" / "stage3b_fem_faults" / "verified_3b_metrics.csv",
        root / "runs" / "stage3b_fem_faults" / "outputs_3b.npz",
        # Core reproducible scripts
        root / "src" / "prepare_data.py",
        root / "src" / "study.py",
        root / "src" / "verify.py",
        root / "src" / "cpw_exact_3ch.py",
        root / "src" / "verify_cpw_3ch.py",
        root / "src" / "study_2b.py",
        root / "src" / "verify_2b.py",
        root / "src" / "study_3a_biotac_v2.py",
        root / "src" / "verify_3a_biotac_v2.py",
        root / "src" / "study_3b_fem_faults.py",
        root / "src" / "verify_3b_fem_faults.py",
        root / "src" / "study_4a_biotac_closure.py",
        root / "src" / "verify_4a_biotac_closure.py",
        root / "src" / "study_4b_closure_benchmarks.py",
        root / "src" / "verify_4b_closure_benchmarks.py",
        root / "src" / "freeze_stage4_evidence.py",
    ]

    lines = []
    for p in freeze_files:
        assert p.exists(), f"Missing frozen artifact: {p}"
        digest = sha256_file(p)
        rel = p.relative_to(root).as_posix()
        lines.append(f"{digest}  {rel}")

    sha_path = s4_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Independent read-back verification of SHA256SUMS.txt
    verified = 0
    for line in sha_path.read_text(encoding="utf-8").strip().splitlines():
        expected_hash, rel_path = line.split("  ", 1)
        actual_hash = sha256_file(root / rel_path)
        assert actual_hash == expected_hash, f"SHA-256 mismatch on {rel_path}!"
        verified += 1

    print(f"Exported Paper Table 1: {t1_path} ({len(t1)} rows)")
    print(f"Exported Paper Table 2: {t2_path} ({len(t2)} rows)")
    print(f"Exported Paper Table 3: {t3_path} ({len(df_abl)} rows)")
    print(f"Froze & verified {verified}/{len(freeze_files)} SHA-256 checksums -> {sha_path}")


if __name__ == "__main__":
    main()
