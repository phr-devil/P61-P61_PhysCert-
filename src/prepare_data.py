"""
Stage 1 Data Preparation Script for P61_PhysCert.

Dataset: BioTac_slide_20_50 (dexrob/BioTac_slide_20_50, R. Gao et al., IROS 2020)
- Real BioTac tactile sensor (44 channels: tdc, tac, pdc, pac1..pac22, ele1..ele19)
- Real 3-axis Cartesian force ground truth (fx, fy, fz in Newtons) from robot wrench (_cw.csv)
- 20 distinct physical materials (mat1..mat20), 50 independent sliding trials per material

Strict Leakage-Free Group Splitting Policy:
- group_id = f"{mat_id}_trial{trial_idx:02d}" (entire independent sliding trajectory)
- Regular ID material pool: mat1..mat15 (15 materials, 750 independent trials)
  - ID_Train: 30 trials / material = 450 groups (60%)
  - ID_Calib: 10 trials / material = 150 groups (20%)
  - ID_Test:  10 trials / material = 150 groups (20%)
- Unseen Cross-Object OOD pool: mat16..mat20 (5 unseen bulk materials: Wood hard,
  Styrofoam, Sponge soft, Foam, Metal; 250 independent trials) -> OOD_CrossObj
- High-Shear OOD slice (OOD_HighShear): held-out ID_Test samples with
  mu_eff = sqrt(Fx^2 + Fy^2) / max(|Fz|, 0.1) > P80(mu_eff on ID_Train).
  (We also record combined test high-shear indices for full diagnostic transparency.)
"""

import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
ID_MATERIALS = [f"mat{i}" for i in range(1, 16)]
OOD_MATERIALS = [f"mat{i}" for i in range(16, 21)]

MATERIAL_NAMES = {
    "mat1": "Carpet net (CP, thin)",
    "mat2": "Cotton (CT, thin)",
    "mat3": "Bath towel (BT, thin)",
    "mat4": "Leather fake (LF, thin)",
    "mat5": "Polypropileno (PP, thin)",
    "mat6": "Felt (FL, thin)",
    "mat7": "Soft material 2 (S2, thin)",
    "mat8": "Paper 2 (P2, thin)",
    "mat9": "Polypropileno smooth (PS, thin)",
    "mat10": "Polypropylene thin (PT, thin)",
    "mat11": "Soft material 1 (S1, thin)",
    "mat12": "Cork (CK, thin)",
    "mat13": "Eva (EV, thin)",
    "mat14": "Paper 1 (P1, thin)",
    "mat15": "Fiber board (FB, thick)",
    "mat16": "Wood hard (WH, thick)",
    "mat17": "Styrofoam (SF, thick)",
    "mat18": "Sponge soft (SS, thick)",
    "mat19": "Foam (FM, thick)",
    "mat20": "Metal (MT, thick)",
}


def compute_mu_eff(forces: np.ndarray) -> np.ndarray:
    """Compute effective shear-to-normal force ratio: sqrt(Fx^2 + Fy^2) / max(|Fz|, 0.1)."""
    fx = forces[:, 0]
    fy = forces[:, 1]
    fz = forces[:, 2]
    return np.sqrt(fx ** 2 + fy ** 2) / np.maximum(np.abs(fz), 0.1)


def parse_trial_num(filename: str) -> int:
    m = re.search(r"mat\d+_(\d+)_bio\.csv$", filename)
    if not m:
        raise ValueError(f"Unexpected bio filename format: {filename}")
    return int(m.group(1))


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_root = project_root / "data" / "raw" / "BioTac_slide_20_50" / "raw_data"
    out_dir = project_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")

    rng = np.random.default_rng(SEED)

    # Determine trial-level group assignment strictly before reading feature arrays
    group_to_split = {}
    for mat in ID_MATERIALS:
        trial_nums = np.arange(1, 51)
        perm = rng.permutation(trial_nums)
        train_trials = set(perm[:30].tolist())
        calib_trials = set(perm[30:40].tolist())
        test_trials = set(perm[40:50].tolist())
        assert len(train_trials) == 30 and len(calib_trials) == 10 and len(test_trials) == 10
        assert train_trials.isdisjoint(calib_trials)
        assert train_trials.isdisjoint(test_trials)
        assert calib_trials.isdisjoint(test_trials)
        for t in train_trials:
            group_to_split[f"{mat}_trial{t:02d}"] = "ID_Train"
        for t in calib_trials:
            group_to_split[f"{mat}_trial{t:02d}"] = "ID_Calib"
        for t in test_trials:
            group_to_split[f"{mat}_trial{t:02d}"] = "ID_Test"

    for mat in OOD_MATERIALS:
        for t in range(1, 51):
            group_to_split[f"{mat}_trial{t:02d}"] = "OOD_CrossObj"

    all_X = []
    all_Y = []
    all_groups = []
    all_objects = []
    all_splits = []
    all_timestamps = []
    feature_names = None

    all_materials = ID_MATERIALS + OOD_MATERIALS
    for mat in all_materials:
        mat_dir = raw_root / mat
        bio_files = sorted(glob.glob(str(mat_dir / "*_bio.csv")), key=lambda p: parse_trial_num(os.path.basename(p)))
        if len(bio_files) != 50:
            raise RuntimeError(f"Expected 50 bio files for {mat}, found {len(bio_files)}")

        for bio_path in bio_files:
            t_num = parse_trial_num(os.path.basename(bio_path))
            cw_path = bio_path.replace("_bio.csv", "_cw.csv")
            if not os.path.exists(cw_path):
                raise FileNotFoundError(f"Missing wrench file: {cw_path}")

            dfb = pd.read_csv(bio_path, index_col=False)
            dfc = pd.read_csv(cw_path)

            if feature_names is None:
                feature_names = list(dfb.columns[1:45])
                assert len(feature_names) == 44, f"Expected 44 features, got {len(feature_names)}"

            tb = dfb["timestamp"].to_numpy(dtype=np.float64)
            tc = dfc["timestamp"].to_numpy(dtype=np.float64)

            # Strict overlap alignment (no extrapolation beyond wrench timestamps)
            mask = (tb >= tc[0]) & (tb <= tc[-1])
            n_keep = int(mask.sum())
            if n_keep == 0:
                raise RuntimeError(f"Zero overlapping frames in {bio_path}")

            tb_m = tb[mask]
            x = dfb.iloc[:, 1:45].to_numpy(dtype=np.float32)[mask]
            fx = np.interp(tb_m, tc, dfc["fx"].to_numpy(dtype=np.float64))
            fy = np.interp(tb_m, tc, dfc["fy"].to_numpy(dtype=np.float64))
            fz = np.interp(tb_m, tc, dfc["fz"].to_numpy(dtype=np.float64))
            y = np.column_stack([fx, fy, fz]).astype(np.float32)

            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"Non-finite values found in {bio_path}")

            gid = f"{mat}_trial{t_num:02d}"
            split_name = group_to_split[gid]

            all_X.append(x)
            all_Y.append(y)
            all_groups.append(np.full(n_keep, gid, dtype="U16"))
            all_objects.append(np.full(n_keep, mat, dtype="U8"))
            all_splits.append(np.full(n_keep, split_name, dtype="U16"))
            all_timestamps.append(tb_m)

    X = np.vstack(all_X)
    Y = np.vstack(all_Y)
    group_ids = np.concatenate(all_groups)
    object_ids = np.concatenate(all_objects)
    splits = np.concatenate(all_splits)
    timestamps = np.concatenate(all_timestamps)
    mu_eff = compute_mu_eff(Y).astype(np.float32)

    # Hard anti-leakage assertions on group_id and object_id
    split_names = ["ID_Train", "ID_Calib", "ID_Test", "OOD_CrossObj"]
    split_groups = {s: set(np.unique(group_ids[splits == s]).tolist()) for s in split_names}
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1:]:
            inter = split_groups[s1].intersection(split_groups[s2])
            assert len(inter) == 0, f"DATA LEAKAGE between {s1} and {s2}: {len(inter)} overlapping groups"

    id_objects = set(np.unique(object_ids[splits != "OOD_CrossObj"]).tolist())
    ood_objects = set(np.unique(object_ids[splits == "OOD_CrossObj"]).tolist())
    assert id_objects.isdisjoint(ood_objects), f"Object leakage into OOD_CrossObj: {id_objects & ood_objects}"

    # Compute high-shear threshold strictly from ID_Train (80th percentile)
    train_mask = splits == "ID_Train"
    shear_threshold = float(np.percentile(mu_eff[train_mask], 80.0))

    # OOD_HighShear: held-out ID_Test samples strictly above ID_Train P80 shear threshold
    # (isolates pure high-shear physical regime shift on unseen trials without confounding cross-object shift)
    ood_high_shear_mask = (splits == "ID_Test") & (mu_eff > shear_threshold)
    # Also record combined held-out test high-shear (ID_Test U OOD_CrossObj) for auxiliary audit
    ood_alltest_high_shear_mask = np.isin(splits, ["ID_Test", "OOD_CrossObj"]) & (mu_eff > shear_threshold)

    npz_path = out_dir / "biotac_slide_dataset.npz"
    np.savez_compressed(
        npz_path,
        X=X,
        Y=Y,
        group_id=group_ids,
        object_id=object_ids,
        split=splits,
        timestamp=timestamps,
        mu_eff=mu_eff,
        ood_high_shear_mask=ood_high_shear_mask,
        ood_alltest_high_shear_mask=ood_alltest_high_shear_mask,
        feature_names=np.array(feature_names, dtype="U16"),
        shear_threshold=np.array(shear_threshold, dtype=np.float64),
    )

    summary = {
        "dataset": "BioTac_slide_20_50 (dexrob/BioTac_slide_20_50, R. Gao et al., IROS 2020)",
        "license": "No explicit LICENSE file in repository (academic supplementary dataset; cite Gao et al., IROS 2020)",
        "seed": SEED,
        "total_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
        "target_names": ["fx", "fy", "fz"],
        "target_unit": "N",
        "group_unit": "independent sliding trial (mat{m}_trial{t:02d})",
        "id_materials": ID_MATERIALS,
        "ood_cross_obj_materials": OOD_MATERIALS,
        "material_descriptions": MATERIAL_NAMES,
        "shear_threshold_p80_id_train": shear_threshold,
        "splits": {},
    }
    for s in split_names:
        m = splits == s
        summary["splits"][s] = {
            "n_samples": int(m.sum()),
            "n_groups": int(len(np.unique(group_ids[m]))),
            "n_objects": int(len(np.unique(object_ids[m]))),
            "mu_eff_mean": float(mu_eff[m].mean()),
            "mu_eff_median": float(np.median(mu_eff[m])),
            "mu_eff_p90": float(np.percentile(mu_eff[m], 90)),
        }
    summary["splits"]["OOD_HighShear"] = {
        "definition": "ID_Test samples with mu_eff > P80(ID_Train)",
        "n_samples": int(ood_high_shear_mask.sum()),
        "n_groups": int(len(np.unique(group_ids[ood_high_shear_mask]))),
        "n_objects": int(len(np.unique(object_ids[ood_high_shear_mask]))),
        "mu_eff_mean": float(mu_eff[ood_high_shear_mask].mean()),
        "mu_eff_median": float(np.median(mu_eff[ood_high_shear_mask])),
        "mu_eff_p90": float(np.percentile(mu_eff[ood_high_shear_mask], 90)),
    }
    summary["splits"]["OOD_AllTest_HighShear_Aux"] = {
        "definition": "(ID_Test U OOD_CrossObj) samples with mu_eff > P80(ID_Train)",
        "n_samples": int(ood_alltest_high_shear_mask.sum()),
        "n_groups": int(len(np.unique(group_ids[ood_alltest_high_shear_mask]))),
        "n_objects": int(len(np.unique(object_ids[ood_alltest_high_shear_mask]))),
        "mu_eff_mean": float(mu_eff[ood_alltest_high_shear_mask].mean()),
        "mu_eff_median": float(np.median(mu_eff[ood_alltest_high_shear_mask])),
        "mu_eff_p90": float(np.percentile(mu_eff[ood_alltest_high_shear_mask], 90)),
    }

    summary_path = out_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved processed dataset to: {npz_path}")
    print(f"Saved dataset summary to:   {summary_path}")
    print(f"Shear threshold (ID_Train P80): {shear_threshold:.6f}")
    for k, v in summary["splits"].items():
        print(
            f"  {k:26s}: samples={v['n_samples']:7d}, groups={v['n_groups']:3d}, "
            f"objects={v['n_objects']:2d}, mu_med={v['mu_eff_median']:.3f}"
        )


if __name__ == "__main__":
    main()
