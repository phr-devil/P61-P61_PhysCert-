# P61_PhysCert: Conformal-Physical Safety Certification for Tactile Force Decoding

**P61_PhysCert** is an experimental and verification codebase for studying physical adversarial vulnerabilities, non-injective blind spots, and set-valued safety certification boundaries of learned tactile force decoders.

Rather than relying solely on black-box prediction intervals or point-wise forward residuals, this repository implements **Unified_CPW**—a modular conformal-physical certification wrapper that computes calibrated **physical preimage outer envelopes** over feasible force states and issues three explicit operational states: `CERTIFIED`, `ABSTAIN_AMBIGUOUS`, and `ABSTAIN_OOD_PHYSICS`.

---

## 1. Overview & Core Motivation

Neural tactile inverse models $\hat{x} = f_\theta(y)$ (mapping raw taxel readings $y$ to 3D contact force $x = (F_x, F_y, F_z)$) often exhibit **silent failure** when deployed outside nominal laboratory conditions:

1. **Non-Injective Saturation Collisions**: Under channel saturation or friction-cone coupling, distinct true forces $x_0 \neq x_1$ map to identical sensor readings $y$. Standard Split Conformal Prediction (`Standard_SCP`) and point-wise forward residual methods (`PR-CP`) check only $s_{\text{PR}} = \|y - g(\hat{x})\|$: whenever $\hat{x} \approx x_0$, the forward residual vanishes even if the true state is $x_1$, causing high-confidence false certifications.
2. **Cross-Material Domain Shift**: On commercial multi-channel tactile sensors (e.g., BioTac sliding across unseen compliant materials), unseen contact mechanics violate the learned inverse map while standard conformal intervals collapse well below their nominal 95% target.
3. **Scale-Invariant Global Stiffness Degradation**: When elastomer stiffness degrades uniformly ($E' = \alpha E_0$), spatial stress ratios across a passive taxel array remain invariant so $(E', F)$ produces the exact signature of nominal $(E_0, \alpha F)$. Passive residual and ensemble monitors fail almost completely unless paired with an auxiliary physical observable.

**Core Idea**: Instead of checking consistency at a single point estimate $\hat{x}$, `Unified_CPW` evaluates the calibrated **set-valued physical preimage** $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$—either analytically in closed form (`ExactAnalytical3ChBackend`) or via GPU-vectorized 3D grid search with discrete Lipschitz compensation (`GridPreimageBackend`)—and abstains whenever the preimage is empty (`ABSTAIN_OOD_PHYSICS`) or its worst-case ambiguity radius exceeds the calibrated safety budget (`ABSTAIN_AMBIGUOUS`).

---

## 2. Key Contributions & Highlights

1. **Non-Injective Collision Immunity & Unified 3-State Certification (`src/unified_cpw.py`, `src/cpw_exact_3ch.py`)**
   - Unifies three orthogonal risk signals—set-valued preimage radius $R_{\text{cert}}$, point forward residual $s_{\text{PR}}$, and optional epistemic dispersion $U_{\text{epi}}$—under one calibrated wrapper (`Unified_CPW`) with lexicographic priority for empty physical preimages:
     - `ABSTAIN_OOD_PHYSICS` if $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}}) = \emptyset$;
     - `ABSTAIN_AMBIGUOUS` if $\mathcal{F}_{\text{phys}} \neq \emptyset$ and $S_{\text{CPW}} = \max(R_{\text{cert}}/\tau_{\text{phys}},\, s_{\text{PR}}/\tau_{\text{PR}},\, U_{\text{epi}}/\tau_{\text{epi}}) > \tau_{\text{safe}}$;
     - `CERTIFIED` otherwise.
   - Across **20,000** exact 3-channel adversarial and nominal test points, `Unified_CPW` achieves **20,000/20,000 (100.00%)** physical outer containment and **0 false certifications**, whereas `PR-CP` suffers **0% interception** on the minimal collision pair (`s_PR = 0.0093 <= q_PR = 0.0369`, `2.85 N` silent error) and commits `750` (`Collision_Pair`) and `1,631` (`Normal_Saturation`) false certifications.

2. **Separating Local vs. Global Stiffness Faults & Proprioceptive Depth Breaking (`Unified_CPW_Proprio`)**
   - On a 16-channel 3D half-space Boussinesq–Cerruti elastic array (25 indenter groups split strictly `15/5/5`), we cleanly separate:
     - **`Fault_Delam` (Local Spatial Asymmetry)**: localized 30%–50% stiffness drop on a `2×2` quadrant breaks spatial taxel ratios, allowing passive physics monitors to intercept `60.7%–66.1%` (and `Unified_CPW_Proprio` `92.31%`).
     - **`Fault_UniformScale30` (Global Multiplicative Scaling, $E' = 0.70 E_0$)**: preserves spatial ratios identically; all passive baselines (`Standard_SCP`, `Deep_Ensembles_5x`, `PR-CP`, passive `Unified_CPW`) fail silently (`0%–5.12%` abstention, `97.2%–98.1%` risk). Intersecting the preimage with a calibrated proprioceptive indentation-depth slab $k_{\min}\delta_z \le F_z \le k_{\max}\delta_z$ (`Unified_CPW_Proprio`) breaks scale invariance with **100.00% interception (`0.00%` risk)** while retaining `95.29%` ID acceptance (`95.78%` coverage).

3. **Leakage-Free Verification & SHA-256 Frozen Manuscript Artifacts (`runs/final_manuscript_frozen/`)**
   - Training/calibration/evaluation splits strictly follow disjoint `group_id` / `object_id` partitions (never random frame shuffling), with all scalers and quantiles fitted exclusively on `ID_Train` / `ID_Calib`.
   - Study runners and independent audit scripts (`verify_*.py`) are strictly decoupled. All final manuscript tables are archived under `runs/final_manuscript_frozen/` with cryptographic integrity verified via `SHA256SUMS.txt`.

---

## 3. Repository Structure & Script Guide

```text
P61_PhysCert/
├── README.md                              # Project overview, benchmarks & reproducibility guide
├── requirements.txt                       # Minimal runtime dependencies (4 packages)
├── .gitignore                             # Blocks data/, *.npz/*.npy/*.pt/*.log, and runs/stage*/
├── .gitattributes                         # Preserves exact bytes for cross-OS SHA-256 verification
├── runs/
│   └── final_manuscript_frozen/           # Single authoritative frozen evidence directory
│       ├── final_table1_biotac.csv        # Table 1: BioTac 20-ch (5 canonical methods, 95% Wilson CIs)
│       ├── final_table2_faults_and_collisions.csv  # Table 2: Exact 3-ch (20k) + 16-ch Elastic (5 faults)
│       ├── final_table3_ablations.csv     # Table 3: 2x2 channel/metric, grid-Lipschitz & axis ablations
│       ├── meta_4a_refined.json           # Isotropic 45x105x35 grid parameters & Lipschitz ratios
│       └── SHA256SUMS.txt                 # SHA-256 manifest for frozen tables & core scripts
└── src/
    ├── [Core Mainline Certification & Verification]
    │   ├── unified_cpw.py                 # Canonical UnifiedCPW wrapper + Exact3Ch & GridPreimage backends
    │   ├── cpw_exact_3ch.py               # Closed-form float64 3-channel exact interval preimage engine
    │   ├── run_unified_benchmarks.py      # Unified 3-benchmark runner (BioTac + 16-ch Elastic + 3-ch Exact)
    │   ├── study_4a_biotac_closure.py     # Refined isotropic 45x105x35 grid & directional Lipschitz audit
    │   ├── verify_cpw_3ch.py              # Self-contained 20,000-sample exact 3-ch outer-containment audit
    │   └── verify_final_manuscript.py     # Independent final auditor & SHA-256 verifier (supports frozen-only mode)
    │
    └── [Stage-by-Stage / Historical Development Scripts]
        ├── prepare_data.py                # BioTac_slide_20_50 ingestion & leakage-free group_id split builder
        ├── study.py / verify.py           # Stage 1: Black-box MLP & Standard_SCP baseline failure reproduction
        ├── study_2b.py / verify_2b.py     # Stage 2B: Initial 44-channel BioTac prototype & ensembles
        ├── study_3a_biotac_v2.py / verify_3a_biotac_v2.py   # Stage 3A: 20-ch quasi-static surrogate & 2x2 ablation
        ├── study_3b_benchmark2.py / verify_3b_benchmark2.py # Stage 3B (v1): Early synthetic elastic array draft
        ├── study_3b_fem_faults.py / verify_3b_fem_faults.py # Stage 3B (v2): 16-ch Boussinesq-Cerruti fault suite
        ├── study_4b_closure_benchmarks.py / verify_4b_closure_benchmarks.py # Stage 4B: PR-CP blind spot & Thm 6 depth
        ├── verify_4a_biotac_closure.py    # Stage 4A: Coarse 41^3 grid Lipschitz audit verifier
        ├── freeze_stage4_evidence.py      # Stage 4: Pre-unification freeze helper (superseded)
        └── verify_unified_cpw.py          # Stage 5: Pre-alignment unified verifier (superseded)
```

> **Note on Large Artifacts**: Raw datasets (`data/`), intermediate `.npz` prediction caches, model weights, and transient `.log` files are intentionally excluded via `.gitignore` to keep this repository lightweight (`~0.4 MB`).

---

## 4. Quickstart & Reproducibility

### 4.1 Environment Setup

Tested with Python 3.9, PyTorch 2.0.1 (`cu117`, RTX 4080) and CPU fallback:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4.2 Self-Contained Verification (Zero External Dataset Required)

You can immediately verify the frozen manuscript tables, statistical consistency, and cryptographic checksums on a clean clone without downloading external data:

```bash
# 1. Audit committed final tables (final_table1~3.csv) and verify SHA-256 hashes
python src/verify_final_manuscript.py --frozen-only

# 2. Run self-contained 20,000-sample exact 3-channel collision outer-containment audit
python src/verify_cpw_3ch.py

# 3. Run self-contained 3-ch PR-CP blind-spot + 16-ch elastic 5-fault & proprioceptive depth study
python src/study_4b_closure_benchmarks.py
python src/verify_4b_closure_benchmarks.py
```

### 4.3 Full BioTac Pipeline (Optional External Dataset)

To regenerate the real-sensor BioTac experiments from scratch, clone the public `BioTac_slide_20_50` dataset into the expected directory layout:

```text
P61_PhysCert/
└── data/
    └── raw/
        └── BioTac_slide_20_50/    # https://github.com/dexrob/BioTac_slide_20_50
```

Then run the full leakage-free pipeline in dependency order:

```bash
python src/prepare_data.py                 # Builds data/processed/biotac_slide_dataset.npz (786,541 frames)
python src/study_3a_biotac_v2.py           # Trains BioTac 20-ch quasi-static surrogate, 5x ensemble & baselines
python src/verify_3a_biotac_v2.py          # Generates verified 2x2 channel/metric ablation (ablation_2x2.csv)
python src/study_4b_closure_benchmarks.py  # Generates exact 3-ch 20k collision outputs (outputs_4b.npz)
python src/run_unified_benchmarks.py       # Executes UnifiedCPW across all 3 benchmarks (unified_outputs.npz)
python src/study_4a_biotac_closure.py      # Runs refined isotropic 45x105x35 grid Lipschitz audit
python src/verify_final_manuscript.py      # Full audit & SHA-256 verification (auto-falls back to --frozen-only if coarse 41^3 ref is absent)
```

> **Note**: In `final_table3_ablations.csv` (Section B), the historical coarse `41×41×41` reference rows (`runs/stage4_final/audit_4a_lipschitz.csv`) are preserved alongside the refined `45×105×35` rows for transparency; on a clean checkout without intermediate stage caches, `python src/verify_final_manuscript.py` automatically runs in read-only `--frozen-only` mode and verifies all committed CSVs, metadata, and SHA-256 checksums.

---

## 5. Frozen Benchmark Summary & Honest Limitations

All figures below are independently verified in `runs/final_manuscript_frozen/`.

### 5.1 Exact 3-Channel Saturation Collision (`final_table2_faults_and_collisions.csv`, $N = 20{,}000$)

| Regime | Method | Acceptance Rate | Abstain Rate | Coverage (on Acc) | Post-Selection Risk | False Certs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Collision_Pair` ($n=2{,}000$) | `Standard_SCP` | 100.00% | 0.00% | 43.85% | 56.15% | 1,123 |
| `Collision_Pair` ($n=2{,}000$) | `PR-CP` | 64.30% | 35.70% | 41.68% | 58.32% | 750 |
| `Collision_Pair` ($n=2{,}000$) | **`Unified_CPW`** | 10.35% | **89.65%** | **100.00%** | **0.00%** | **0** |
| `Normal_Saturation` ($n=4{,}500$) | `PR-CP` | 39.44% | 60.56% | 8.11% | 91.89% | 1,631 |
| `Normal_Saturation` ($n=4{,}500$) | **`Unified_CPW`** | 0.82% | **99.18%** | **100.00%** | **0.00%** | **0** |
| `ID_Nominal` ($n=4{,}000$) | `PR-CP` | 95.03% | 4.98% | 95.69% | 4.31% | 164 |
| `ID_Nominal` ($n=4{,}000$) | **`Unified_CPW`** | **100.00%** | **0.00%** | **100.00%** | **0.00%** | **0** |
| `ALL_20000` ($N=20{,}000$) | `PR-CP` | 45.15% | 54.86% | 67.76% | 32.24% | 2,911 |
| `ALL_20000` ($N=20{,}000$) | **`Unified_CPW`** | 36.95% | 63.05% | **100.00%** | **0.00%** | **0** |

### 5.2 16-Channel 3D Elastic Array: Local vs. Global Stiffness Faults (`final_table2_faults_and_collisions.csv`, Deploy `ID95` Gate)

| Regime (Physical Mechanism) | Method | Abstain Rate | Coverage (on Acc) | Post-Selection Risk | Max L2 Err (N) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ID_Test` (Nominal) | `Unified_CPW` / `Unified_CPW_Proprio` | 5.07% / 4.71% | 96.49% / 95.78% | 3.51% / 4.22% | 0.564 / 0.565 |
| `Fault_Delam` (Local 2×2 Quadrant Drop) | `Deep_Ensembles_5x` / `PR-CP` | 10.28% / 66.08% | 9.07% / 16.69% | 90.93% / 83.31% | 2.037 / 2.080 |
| `Fault_Delam` (Local 2×2 Quadrant Drop) | `Unified_CPW` / **`Unified_CPW_Proprio`** | 60.70% / **92.31%** | 15.52% / **45.77%** | 84.48% / **54.23%** | 2.080 / **1.005** |
| `Fault_UniformScale30` (Global $E'=0.70 E_0$) | `Standard_SCP` / `Deep_Ensembles_5x` | 0.00% / 1.99% | 2.81% / 2.04% | 97.19% / 97.96% | 1.591 / 1.586 |
| `Fault_UniformScale30` (Global $E'=0.70 E_0$) | `PR-CP` / `Unified_CPW` (passive) | 5.12% / 2.41% | 1.90% / 2.30% | 98.10% / 97.70% | 1.567 / 1.567 |
| `Fault_UniformScale30` (Global $E'=0.70 E_0$) | **`Unified_CPW_Proprio`** (Depth $\delta_z$) | **100.00%** | — | **0.00%** | — |
| `Fault_Sat1Ch` (Single-Channel Clipping) | `PR-CP` / **`Unified_CPW_Proprio`** | 77.06% / **79.17%** | 90.85% / **95.44%** | 9.15% / **4.56%** | 0.759 / **0.682** |
| `Fault_HighShear` / `Fault_EdgeSat` | **`Unified_CPW_Proprio`** | **98.87%** / **69.68%** | 10.62% / **75.66%** | 89.38% / **24.34%** | **0.742** / **0.920** |

### 5.3 Real BioTac 20-Channel Quasi-Static Benchmark (`final_table1_biotac.csv`, Deploy `ID95` Gate)

| Slice ($n$) | Method | Abstain Rate | Coverage [95% Wilson CI] | Risk | AUROC |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `ID_Test` ($117{,}450$) | `Standard_SCP` | 0.00% | 94.57% [94.44%, 94.69%] | 5.43% | — |
| `ID_Test` ($117{,}450$) | `Deep_Ensembles_5x` / `Mahalanobis_OOD` | 5.07% / 5.06% | 95.46% / 95.26% | 4.54% / 4.74% | **0.7571** / 0.7145 |
| `ID_Test` ($117{,}450$) | `PR-CP` / `Unified_CPW` | 5.48% / 5.37% | 94.37% / 94.52% [94.39%, 94.65%] | 5.63% / 5.48% | 0.4754 / 0.5506 |
| `OOD_CrossObj` ($199{,}335$) | `Deep_Ensembles_5x` / `Mahalanobis_OOD` | 29.96% / 17.06% | 61.68% / 59.78% | 38.32% / 40.22% | **0.6792** / 0.6790 |
| `OOD_CrossObj` ($199{,}335$) | `PR-CP` / `Unified_CPW` | 17.57% / 22.21% | 59.32% / 60.20% [59.96%, 60.44%] | 40.68% / 39.80% | 0.5933 / 0.6437 |
| `mat19` Foam ($39{,}856$) | `Deep_Ensembles_5x` / `Mahalanobis_OOD` | 59.91% / 33.87% | 30.47% / 28.51% | 69.53% / 71.49% | 0.6046 / **0.6548** |
| `mat19` Foam ($39{,}856$) | `PR-CP` / **`Unified_CPW`** | 63.96% / **71.85%** | 30.09% / 28.72% [27.89%, 29.57%] | 69.91% / 71.28% | 0.6284 / 0.5722 |

### 5.4 Grid Resolution & Lipschitz Compensation Tradeoff (`final_table3_ablations.csv`, Section B)

| Grid & Operating Mode | $\varepsilon_{\text{grid}} / \Delta_{\text{cal}}$ (med) | `ID_Test` Empty | `ID_Test` Outer Cov (Acc) | `mat19` Empty (Abst) | Mean $2 R_{\text{cert}}$ (ID) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Coarse `41×41×41` StrictGate ($r_{\text{grid}}=0$) | 0.0000 | 3.38% | 93.19% | **69.36%** | 20.96 N |
| Coarse `41×41×41` Compensated `L_p99` ($r_{\text{grid}}=0.261\text{ N}$) | 0.6277 | 0.62% | 98.91% | 34.43% | 24.69 N |
| Coarse `41×41×41` Compensated `L_max` ($r_{\text{grid}}=0.261\text{ N}$) | 1.7409 | 0.25% | 99.64% | 13.76% | 27.65 N |
| Refined `45×105×35` StrictGate ($r_{\text{grid}}=0$) | 0.0000 | 3.45% | 93.62% | 62.27% | 21.32 N |
| **Refined `45×105×35` Compensated `DirP95`** ($r_{\text{grid}}=0.101\text{ N}$) | **0.1676** | **2.22%** | **96.10%** | **46.44%** | **22.52 N** |
| Refined `45×105×35` Compensated `L_p99` ($r_{\text{grid}}=0.101\text{ N}$) | 0.3529 | 1.36% | 97.30% | 33.86% | 23.47 N |

### 5.5 Honest Limitations & Scope Boundaries

- **Multi-Material Aleatoric Spread on BioTac**: Across 15 heterogeneous training materials without material conditioning, the 20-channel quasi-static forward surrogate retains `0.786 sigma` training RMSE. This broadens non-empty preimage envelopes (mean $2R_{\text{cert}} \approx 21.3\text{–}23.5\text{ N}$) and limits pure preimage ranking AUROC on `ID_Test` (`0.438`), where epistemic methods (`Deep_Ensembles_5x`, `Mahalanobis_OOD`) remain stronger for within-distribution error ranking. `Unified_CPW` offers its strongest advantage on deploy-time severe OOD interception (`mat19`: `71.85%`) and non-injective physical collisions rather than replacing epistemic ranking on well-behaved ID data.
- **Discrete Grid Coverage–Rejection Pareto Tradeoff**: Even after refining BioTac's 3D force grid to isotropic `45×105×35` (`h ≈ 0.194 N`) and tightening Euclidean bounds to directional cellwise `DirP95` (recovering `+12.01 pp` `mat19` empty rejection over coarse `L_p99` while exceeding 95% ID outer coverage at `96.10%`), an inherent tradeoff persists between strict uncompensated gating (higher OOD empty rejection, slightly sub-95% ID outer coverage) and Lipschitz-compensated gating (guaranteed ID outer coverage, softer OOD empty rejection). Both modes are reported transparently in `final_table3_ablations.csv`.
- **Offline & Analytical/Simulation Validation Scope**: The exact 3-channel collision audit and 16-channel Boussinesq–Cerruti fault/proprioception benchmark are conducted in controlled analytical and physics-simulation environments, and BioTac evaluation is performed offline on recorded sliding trials (`BioTac_slide_20_50`). Real-time closed-loop robot manipulation latency, viscoelastic hysteresis under rapid impact transients, and multi-contact ambiguity remain important directions for future hardware-in-the-loop validation.
