# P61 FINAL MANUSCRIPT EVIDENCE FROZEN — Scientific & Engineering Knowledge Log

> **STATUS: `P61 FINAL MANUSCRIPT EVIDENCE FROZEN`** — Single authoritative frozen evidence directory: **`P61_PhysCert/runs/final_manuscript_frozen/`** (`SHA256SUMS.txt`: `14/14` read-back verified; supersedes earlier intermediate `stage4_final/` and `stage5_unified_frozen/`).

## 1. Canonical Method Taxonomy (All Main Tables Aligned)
- **Main Benchmark Methods**: `Standard_SCP`, `Deep_Ensembles_5x`, `Mahalanobis_OOD` (BioTac), `PR-CP` (2026 physics-residual baseline), **`Unified_CPW`** (single canonical wrapper), and **`Unified_CPW_Proprio`** (canonical `Unified_CPW` + Theorem 6 proprioceptive depth slab on 16-ch Elastic).
- **Component Ablations (`final_table3_ablations.csv`, Section C)**: Decompose `Unified_CPW` into `PR-CP_PointResidual_Only (0,1,0)`, `Preimage_Only (1,0,0)`, `Preimage_Plus_Epi (1,0,1)`, and `Unified_CPW_Canonical (1,1,1)`.

## 2. Four Key Verified Findings

1. **Exact Non-Injective Saturation Collision (`Exact_3Ch_Collision`, 20,000 samples)**:
   - On 61-T collision pair `x0=(5,1.5,2)` vs `x1=(8,1.5,2)`, `PR-CP` (`s_PR = 0.0093 <= q_PR = 0.0369`) suffers **0% interception** (`2.85 N` silent error), committing `750` false certs on `Collision_Pair` (`Risk=58.32%`) and `1,631` on `Normal_Saturation` (`Risk=91.89%`).
   - `Unified_CPW` achieves **20,000/20,000 (100.00%) outer containment**, **0 false certifications**, **100.00% `ID_Nominal` acceptance**, and **100.00% 61-T pair interception (`ABSTAIN_AMBIGUOUS`)**.

2. **Local Spatial Asymmetry vs. Global Multiplicative Scaling (`Elastic_16Ch_5Faults`)**:
   - **`Fault_Delam` (Local Spatial Asymmetry)**: 30%–50% stiffness drop on a single `2×2` taxel quadrant breaks the 16-taxel Boussinesq-Cerruti spatial stress ratios, so passive physics methods already intercept `66.08%` (`PR-CP`) / `60.70%` (`Unified_CPW`), while `Unified_CPW_Proprio` raises interception to **`92.31%`** (`Risk 54.23%`, `MaxL2 1.005 N` vs `2.080 N`).
   - **`Fault_UniformScale30` (Global Multiplicative Scaling, $E'=0.70E_0$)**: Preserves all 16-taxel spatial ratios identically so $(E', F)$ produces the exact sensor signature of $(E_0, 0.70F)$. Consequently, **ALL passive methods fail silently** (`Standard_SCP 0%`, `Deep_Ensembles 1.99%`, `Unified_CPW 2.41%`, `PR-CP 5.12%`, `Risk 97.19%–98.10%`). **ONLY `Unified_CPW_Proprio` (Theorem 6 depth $\delta_z$)** breaks scale invariance with **`100.00%` interception (`Risk=0.00%`)** while keeping `ID_Test` `Acc=95.29%, Cov=95.78%, Risk=4.22%`.
   - **`Fault_Sat1Ch / HighShear / EdgeSat`**: `Unified_CPW_Proprio` leads every fault slice (`79.17% / 98.87% / 69.68%` interception), restoring `Fault_Sat1Ch` post-selection coverage to **`95.44%` (`Risk=4.56%`, `MaxL2=0.682 N`)** vs `PR-CP` (`Cov=90.85%, Risk=9.15%`).

3. **Real Commercial BioTac (`BioTac_slide_20_50`, 20-ch quasi-static, zero leakage `450/150/150/250`)**:
   - At deploy-time `ID_Calib P95` gate (`~94.6%` ID acc), `Unified_CPW` achieves the **highest `mat19` worst-material interception (`71.85%`)** vs `PR-CP` (`63.96%`), `Deep_Ensembles_5x` (`59.91%`), and `Mahalanobis_OOD` (`33.87%`), and leads `OOD_CrossObj` over `PR-CP` (`AUROC 0.6437 vs 0.5933`; `Abst 22.21% vs 17.57%`; `Risk 39.80% vs 40.68%`).
   - Honest multi-material limitation: due to `0.786 sigma` cross-material aleatoric spread across 15 training materials, `Deep_Ensembles_5x` (`AUROC 0.7571 / 0.6792`) and `Mahalanobis_OOD` (`0.7145 / 0.6790`) lead matched-acceptance AUROC on `ID_Test` and `OOD_CrossObj`.

4. **Refined Isotropic `45×105×35` Grid & Strict-Gate vs. Lipschitz Compensation Tradeoff (`final_table3_ablations.csv`, Section B)**:
   - On coarse `41^3` (`68,921` pts, `h_y=0.5226 N`, `||h||_2=0.5863 N`, `r_grid=0.2613 N`), worst-case Euclidean `L_p99 / L_max` inflation (`eps/Delta = 0.628 / 1.741`) over-widened the tolerance band and dragged `mat19` empty-set rejection down from `69.36%` to `34.43% / 13.76%`.
   - Refining to an isotropic `45×105×35` grid (`165,375` pts, `h=[0.1938, 0.2010, 0.1869] N`, cutting `||h||_2` by 43% to `0.3360 N` and `r_grid` by 62% to `0.1005 N`) with exact directional cellwise P95 error (`eps_dir_p95/Delta = 0.1676`, 3.7× tighter than coarse `L_p99`) achieves **`ID_Test` `OuterCov(Acc) = 96.10%`** (`ID_Empty = 2.22%`, `Mean2R = 22.52 N`) while recovering **`mat19` empty rejection to `46.44%`** (+12.01 pp over coarse `L_p99`, +32.68 pp over coarse `L_max`). Both strict-gate (interception-preserving: `mat19 Empty = 62.27%–69.36%`) and compensated (coverage-preserving: `ID OuterCov = 96.10%–97.30%`) modes are reported side-by-side.
