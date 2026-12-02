# P61 FINAL MANUSCRIPT EVIDENCE FROZEN — Single-Source Engineering Handoff

> **STATUS: `P61 FINAL MANUSCRIPT EVIDENCE FROZEN (COMPLETED)`** — All four alignment fixes (single canonical `Unified_CPW` API & naming, refined isotropic `45×105×35` Lipschitz grid-compensation tradeoff, local `Fault_Delam` vs. global `Fault_UniformScale30` physical separation, and single-source directory freeze) are independently audited and cryptographically frozen under **`P61_PhysCert/runs/final_manuscript_frozen/`** (`SHA256SUMS.txt`: `14/14` read-back verified).
>
> **Single Authoritative Directory**: `P61_PhysCert/runs/final_manuscript_frozen/` (supersedes intermediate `runs/stage4_final/` and `runs/stage5_unified_frozen/` for manuscript table citation).

## 1. Canonical Certification Algorithm (`src/unified_cpw.py`)

All three benchmarks execute through ONE canonical certification wrapper **`Unified_CPW`** (`UnifiedCPW.canonical()`), with unified 3-state output `{CERTIFIED, ABSTAIN_AMBIGUOUS, ABSTAIN_OOD_PHYSICS}`:
1. **Empty-Set Physical Gate (`ABSTAIN_OOD_PHYSICS`)**: Compute calibrated physical preimage $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$ via `ExactAnalytical3ChBackend` (3-ch closed-form float64 interval arithmetic) or `GridPreimageBackend` (GPU-vectorized Theorem 2 3D preimage + optional Theorem 6 proprioceptive depth slab $k_{\min}\delta_z \le F_z \le k_{\max}\delta_z$). If $\mathcal{F}_{\text{phys}} = \emptyset$, abstain immediately with lexicographic score $S_{\text{CPW}} = 1000 + d_{\min}/\tau_d + 0.1(s_{\text{PR}}/\tau_{\text{PR}}) + 0.1(U_{\text{epi}}/\tau_{\text{epi}})$.
2. **Unified 3-Axis Ambiguity Score (`ABSTAIN_AMBIGUOUS` vs `CERTIFIED`)**: When $\mathcal{F}_{\text{phys}} \neq \emptyset$, compute
   $$S_{\text{CPW}}(y, \hat{x}) = \max\!\left(\frac{R_{\text{cert}}(y, \hat{x})}{\tau_{\text{phys}}},\; \frac{s_{\text{PR}}(y, \hat{x})}{\tau_{\text{PR}}},\; \frac{U_{\text{epi}}(y)}{\tau_{\text{epi}}}\right)$$
   (omitting $U_{\text{epi}}$ in single-model deterministic benchmarks), where all scales and $\tau_{\text{safe}}$ are fitted strictly on `ID_Calib`. Emit `ABSTAIN_AMBIGUOUS` iff $S_{\text{CPW}} > \tau_{\text{safe}}$, else `CERTIFIED`.
3. **Theorem 6 Proprioceptive Extension (`Unified_CPW_Proprio`)**: Same canonical `Unified_CPW` with auxiliary proprioceptive depth constraint $\mathcal{C}_{\text{aux}}(\delta_z)$ enabled in `GridPreimageBackend` (Benchmark 2).

## 2. Single Authoritative Frozen Artifacts (`runs/final_manuscript_frozen/`)

- `final_table1_biotac.csv` (`75` rows): 5 canonical methods (`Standard_SCP`, `Deep_Ensembles_5x`, `Mahalanobis_OOD`, `PR-CP`, `Unified_CPW`) on `ID_Test`, `OOD_CrossObj`, and `mat19` across `acc_100/90/80/70/50` and `deploy_id95` with 95% Wilson CIs.
- `final_table2_faults_and_collisions.csv` (`48` rows): 3-ch Exact Collision (`20,000` samples, `20,000/20,000` outer containment, `0` false certs) + 16-ch Elastic Array (`ID_Test` + 5 physical faults with explicit `fault_mechanism` tags separating local `Fault_Delam` from global `Fault_UniformScale30`).
- `final_table3_ablations.csv` (`42` rows):
  - Section A: BioTac 2×2 channel/metric ablation (`44ch/20ch × Unweighted/Normalized`)
  - Section B: BioTac Coarse `41^3` vs. Refined Isotropic `45×105×35` (`165,375` pts, `h ≈ 0.194 N`) Strict-Gate vs. Directional/Euclidean Lipschitz Compensation tradeoff
  - Section C: `Unified_CPW` component axis ablation (`PR-CP` / `Preimage_Only` / `Preimage_Plus_Epi` / `Unified_CPW_Canonical`).
- `outputs_4a_refined.npz`, `meta_4a_refined.json`, `study_4a_refined.log`, `verify_final.log`, and `SHA256SUMS.txt` (`14/14` verified).

## 3. Reproducibility Commands

```powershell
$PY = "C:\Users\user\AppData\Local\Programs\Python\Python39\python.exe"
& $PY P61_PhysCert/src/study_4a_biotac_closure.py
& $PY P61_PhysCert/src/verify_final_manuscript.py
```
