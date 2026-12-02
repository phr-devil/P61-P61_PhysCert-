# P61_PhysCert: Conformal-Physical Safety Certification for Tactile Force Decoding

**P61_PhysCert** is a reproducible experimental and verification codebase for studying physical adversarial vulnerabilities, non-injective blind spots, and set-valued safety certification boundaries of learned tactile force decoders.

The repository cleanly separates two tracked tracks:
- **V1 Frozen Baseline** (`src/` + `runs/final_manuscript_frozen/`): Immutable V1 benchmark tables and SHA-256 manifest (`14/14` verified locally; `9/9` tracked files verified on clean clone).
- **V2 / V2.1 Upgrades** (`src/v2/` + `runs/v2_working/v2_master_summary.{csv,json}`): Hardened fail-closed certification logic (8 V1 audit fixes + 9/9 unit tests), adaptive **Branch-and-Bound set inversion**, **Selective Conformal Risk Control (Selective CRC)** with trial-level block bootstrap CIs, **same-information proprioceptive baselines**, depth/position perturbation robustness, and `Calib_Fit`-calibrated active probing.

---

## 1. Overview & Core Motivation

Learned tactile inverse models $\hat{x} = f_\theta(y)$ mapping multi-channel taxel readings $y$ to 3D contact force $x = (F_x, F_y, F_z)$ suffer **silent failure** under three physical regimes:

1. **Non-Injective Saturation Collisions**: Distinct true forces $x_0 \neq x_1$ map to identical observations $y$. Standard Split Conformal Prediction (`Standard_SCP`) and point-wise forward residual monitors (`PR-CP`) evaluate only $s_{\text{PR}} = \|y - g(\hat{x})\|$, which vanishes whenever $\hat{x} \approx x_0$, causing high-confidence false certifications.
2. **Cross-Material Domain Shift**: On commercial multi-channel sensors (BioTac sliding across unseen compliant materials such as `mat19` foam), unmodeled contact mechanics collapse nominal 95% SCP coverage to `22.18%`.
3. **Scale-Invariant Global Stiffness Degradation**: Uniform elastomer degradation ($E' = \alpha E_0$) preserves spatial stress ratios across passive taxel arrays so $(E', F)$ mimics nominal $(E_0, \alpha F)$. Purely passive monitors fail silently unless augmented with an auxiliary physical observable such as proprioceptive indentation depth $\delta_z$.

**Core Certification Idea (`Unified_CPW` / `Unified_CPW_Proprio`)**: Compute the calibrated **set-valued physical preimage** $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$—via closed-form interval arithmetic (`ExactAnalytical3ChBackend`) or sound hyperrectangle Branch-and-Bound (`src/v2/bnb_set_inversion.py`)—and issue one of three fail-closed operational states: `CERTIFIED`, `ABSTAIN_AMBIGUOUS`, or `ABSTAIN_OOD_PHYSICS`.

---

## 2. Key Highlights: V1 Frozen Baseline & V2.1 Upgrades

1. **Non-Injective Collision Immunity (V1 + V2 BnB)**
   - On 20,000 exact 3-channel adversarial and nominal samples (`runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv`), `Unified_CPW` achieves **20,000/20,000 (100.00%)** outer containment and **0 false certifications**, whereas `PR-CP` suffers `0%` interception on the 61-T collision pair (`s_PR = 0.0093 <= q_PR = 0.0369`) and commits `750` (`Collision_Pair`) and `1,631` (`Normal_Saturation`) false certifications.
   - In V2, adaptive Branch-and-Bound (`src/v2/bnb_set_inversion.py`) replaces fixed uniform grids (`31^3 = 29,791` cells): on 3-ch ($N=1{,}000$) it preserves `100.00%` outer containment and `0` false certs with **33.1× fewer nodes** (`901` vs `29,791`) and `25.5%` smaller volume; on 16-ch ($N=300$) it cuts nodes by **30.2×–52.5×**, speeds up per-frame solve time **10.6×–13.1×** (`1.67–2.05 ms/f` vs `21.86 ms/f`), and shrinks box volume up to **59.8%** (`0.213` vs `0.530 N^3`).

2. **Local vs. Global Stiffness Separation, Same-Info Baselines & Robustness (V1 + V2.1)**
   - Separates localized quadrant delamination (`Fault_Delam`, breaking spatial stress ratios so passive physics intercepts `60.7%–66.1%`) from global uniform stiffness scaling (`Fault_UniformScale30`, $E'=0.70 E_0$, where all passive methods fail silently at `0%–5.12%` abstention and `97.2%–98.1%` risk).
   - In V2.1 (`runs/v2_working/v2_master_summary.csv`), we evaluate **same-information proprioceptive baselines** (`PR-CP_Proprio`, `Deep_Ensembles_Proprio`) across continuous stiffness scaling (`10%–40%`), depth perturbations (noise `0.08–0.15 mm`, bias `±0.15 mm`, `NaN` dropout, stuck-at-zero), latent contact position error ($\Delta_p \in \{0, 0.5, 1.0, 2.0\}\text{ mm}$), and `Calib_Fit`-calibrated `+0.15 mm` active probing. While same-info baselines match clean `20%–40%` scaling interception (`100%`), `Unified_CPW_Proprio_V2` demonstrates lower conditional risk under depth noise/bias (`3.86%–8.12%` vs `33.9%–37.8%` for `Deep_Ensembles_Proprio`) and prevents `62.6%–77.0%` silent failures under unknown contact localization error ($\Delta_p \ge 0.5\text{ mm}$).

3. **Hardened V2 Invariants & Statistical Hygiene (`src/v2/test_v2_invariants.py`)**
   - Fail-closed `NaN`/`Inf` guards (default state `ABSTAIN_OOD_PHYSICS`), cell-level depth interval intersection, exact bilinear box-image compensation, explicit lexicographic `(tier, score)` ranking (no magic constants), explicit `L2` vs `Linf` bookkeeping, strict **`N/A`** reporting whenever `n_accepted == 0` (never `0.00%`), disjoint `Calib_Fit` / `Calib_Risk` Selective CRC splits, and trial-level block bootstrap 95% CIs.

---

## 3. Repository Structure & Script Guide

```text
P61_PhysCert/
├── README.md                                        # Overview, V1/V2 guide & honest limitations
├── requirements.txt                                 # Core V1 + V2 runtime & test dependencies
├── .gitignore                                       # Blocks data/, *.npz/*.npy/*.pt/*.log, runs/stage*/
├── .gitattributes                                   # Exact-byte preservation for SHA-256 verification
├── runs/
│   ├── final_manuscript_frozen/                     # [V1 Frozen Baseline — Immutable]
│   │   ├── final_table1_biotac.csv                  # BioTac 20-ch (5 methods, 95% Wilson CIs)
│   │   ├── final_table2_faults_and_collisions.csv   # Exact 3-ch (20k) + 16-ch Elastic (5 faults)
│   │   ├── final_table3_ablations.csv               # 2x2 channel/metric, grid-Lipschitz & axis ablations
│   │   ├── meta_4a_refined.json                     # Isotropic 45x105x35 grid parameters
│   │   └── SHA256SUMS.txt                           # V1 cryptographic manifest (14/14 verified)
│   └── v2_working/                                  # [V2.1 Consolidated Summary Artifacts]
│       ├── v2_master_summary.csv                    # Unified 134-row V2.1 benchmark table (all 6 suites)
│       └── v2_master_summary.json                   # V2.1 metadata, Calib_Fit probe stats & V1 SHA guard
└── src/
    ├── [V1 Core Mainline Certification & Verification]
    │   ├── unified_cpw.py                           # V1 UnifiedCPW wrapper + Exact3Ch & GridPreimage backends
    │   ├── cpw_exact_3ch.py                         # Closed-form float64 3-ch interval preimage engine
    │   ├── run_unified_benchmarks.py                # V1 3-benchmark unified runner
    │   ├── study_4a_biotac_closure.py               # V1 refined isotropic 45x105x35 grid Lipschitz audit
    │   ├── verify_cpw_3ch.py                        # Self-contained 20,000-sample 3-ch outer-containment audit
    │   └── verify_final_manuscript.py               # V1 independent auditor & SHA-256 verifier (--frozen-only safe)
    │
    ├── [V2 / V2.1 Upgraded Core, BnB, Selective CRC & Tests]
    │   └── v2/
    │       ├── physcert_v2.py                       # Hardened V2 core (fail-closed NaN guard, cell-level depth, N/A hygiene, block bootstrap)
    │       ├── bnb_set_inversion.py                 # Sound adaptive Branch-and-Bound set inversion (3-ch & 16-ch)
    │       ├── selective_crc.py                     # Disjoint Calib_Fit/Risk Selective CRC calibrator
    │       ├── test_v2_invariants.py                # 9/9 independent unit tests for all V2 fixes & invariants
    │       ├── study_v2_benchmarks.py               # Full V2.1 benchmark runner (BnB, BioTac CRC, 16-ch robustness, Calib_Fit active probe)
    │       ├── verify_v2_benchmarks.py              # Independent V2 auditor + V1 SHA-256 protection check
    │       └── export_v2_master_summary.py          # Consolidated V2.1 master CSV/JSON exporter
    │
    └── [V1 Stage-by-Stage / Historical Development Scripts]
        ├── prepare_data.py                          # BioTac_slide_20_50 ingestion & leakage-free group_id splits
        ├── study.py / verify.py                     # Stage 1 baseline failure reproduction
        ├── study_2b.py / verify_2b.py               # Stage 2B initial 44-ch BioTac prototype
        ├── study_3a_biotac_v2.py / verify_3a_biotac_v2.py
        ├── study_3b_benchmark2.py / verify_3b_benchmark2.py
        ├── study_3b_fem_faults.py / verify_3b_fem_faults.py
        ├── study_4b_closure_benchmarks.py / verify_4b_closure_benchmarks.py
        ├── verify_4a_biotac_closure.py
        ├── freeze_stage4_evidence.py
        └── verify_unified_cpw.py
```

---

## 4. Quickstart & Verification Commands

### 4.1 Install Dependencies

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4.2 Self-Contained Checks (Zero External Dataset Required)

```bash
# 1. Verify V1 frozen tables, statistical identities & SHA-256 manifest (read-only on clean clone)
python src/verify_final_manuscript.py --frozen-only

# 2. Run all 9/9 V2 invariant & bug-fix unit tests (fail-closed NaN, cell depth, BnB soundness, Selective CRC)
python src/v2/test_v2_invariants.py
# (or: pytest src/v2/test_v2_invariants.py)

# 3. Run self-contained 20,000-sample 3-ch exact collision outer-containment audit
python src/verify_cpw_3ch.py
```

### 4.3 Full Regeneration (Requires External `BioTac_slide_20_50`)

Place `https://github.com/dexrob/BioTac_slide_20_50` under `data/raw/BioTac_slide_20_50/`, then run:

```bash
# V1 pipeline
python src/prepare_data.py
python src/study_3a_biotac_v2.py
python src/verify_3a_biotac_v2.py
python src/study_4b_closure_benchmarks.py
python src/run_unified_benchmarks.py
python src/study_4a_biotac_closure.py
python src/verify_final_manuscript.py

# V2.1 upgraded benchmark suite (isolated in runs/v2_working/; never touches V1 frozen dir)
python src/v2/study_v2_benchmarks.py
python src/v2/verify_v2_benchmarks.py
python src/v2/export_v2_master_summary.py
```

---

## 5. Frozen Summary & Honest Limitations

### 5.1 Key Quantitative Snapshot (V1 Frozen + V2.1 Master Summary)

| Track & Benchmark | Key Method | Slice / Regime | Acceptance | Cond. Risk (0-Acc = `N/A`) | Tightness / Speed |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **V1 Exact 3-ch** ($N=20\text{k}$) | `Unified_CPW` vs `PR-CP` | `ALL_20000` | 36.95% vs 45.15% | **0.00%** (0 FC) vs 32.24% (2,911 FC) | OuterCov `100.00%` |
| **V2 BnB vs Grid** (16-ch, $N=300$) | `Adaptive_BnB_Proprio` vs `Grid31^3` | `ID_Test` | 97.33% vs 98.00% | 6.51% vs 6.80% (OuterCov 95.0% vs 96.0%) | **Vol `0.213` vs `0.530 N^3`**, **`2.05` vs `21.86 ms/f`**, `988` vs `29,791` nodes |
| **V2.1 Same-Info Scaling** (16-ch) | `Unified_CPW_Proprio_V2` | `ID / 10% / 20–40%` | 88.0% / 6.1% / 0.0% | `3.98% / 3.28% / N/A` | Passive fails (`50.4%–100.0%` risk) |
| **V2.1 Depth Bias `±0.15 mm`** | `Unified_CPW_Proprio_V2` vs `DeepEns_Proprio` | `ID_Bias_±0.15mm` | 18.8–19.7% vs 17.1–17.2% | **`6.91%–8.12%`** vs `33.92%–37.79%` | `PR-CP_Proprio`: `7.74%–12.82%` |
| **V2.1 Latent Position `dp=0.5 mm`** | `Unified_CPW_Proprio_V2` vs `PR-CP_Proprio` | `ID_dp_0.5mm` | 0.0% vs 48.9% | **`N/A`** (OuterCov `98.6%`) vs `62.58%` | Vol inflates `39×` (`0.22 -> 8.58 N^3`) |
| **V2.1 Active Probe (`+0.15 mm`)** | `Unified_CPW_Proprio_V2` (`Calib_Fit`) | `ID` / `EdgeSat` | 87.8% / 32.5% | `3.99%` / `21.85%` (OuterCov `92.4%` / `21.9%`) | ID Vol `-8.5%`; EdgeSat `-1.3%` (SNR-limited) |
| **V1 BioTac Deploy `ID95`** | `Unified_CPW` vs `PR-CP` / `DeepEns` | `mat19` ($39{,}856$) | 28.15% (Abst **71.85%**) | 71.28% (vs PR-CP Abst 63.96%, Ens 59.91%) | Refined `45×105×35 DirP95`: ID OuterCov `96.10%`, `mat19` Empty `46.44%` |
| **V2 BioTac Selective CRC** ($\delta=0.05$) | `Deep_Ensembles_5x` vs `Unified_CPW_V2` / `PR-CP` | `ID_Test` ($\epsilon=3.03\text{ N}$) | **96.83%** vs 0.58% / 0.00% | `4.47%` [3.50, 5.56] vs `0.15%` / `N/A` | Trial Block Bootstrap CI ~10× wider than frame Wilson CI |

### 5.2 Honest Limitations & Residual Boundaries

- **BioTac Multi-Material Spread & Strict Selective CRC Collapse**: Without material conditioning across 15 heterogeneous training materials, the 20-channel quasi-static forward surrogate retains `0.786 sigma` aleatoric spread (mean $2R_{\text{cert}} \approx 21.3\text{–}23.5\text{ N}$). Consequently, epistemic methods (`Deep_Ensembles_5x`, `Mahalanobis_OOD`) strongly outperform physical preimage scores for within-ID ranking and strict `UCB <= 5%` Selective CRC acceptance (`96.83% / 91.30%` vs `0.58%` for `Unified_CPW_V2` and `0.00%` for `PR-CP`). Physical preimage certification should be positioned as complementary to epistemic uncertainty rather than a universal replacement.
- **Same-Info Baseline Parity & Perturbation Sensitivity**: Once `PR-CP_Proprio` and `Deep_Ensembles_Proprio` receive the same $\delta_z$ observable, they match `Unified_CPW_Proprio_V2` on clean `20%–40%` global stiffness scaling (`100%` interception). `Unified_CPW_Proprio_V2` differentiates under depth noise/bias perturbations and unknown contact position $p$, at the cost of aggressive abstention under uncalibrated `±0.15 mm` depth bias (`Acc = 18.8%–19.7%`) and rapid box-volume inflation under `≥0.5 mm` position uncertainty (`0%` acceptance).
- **Micro-Indentation Active Probing SNR Ceiling**: Honest `Calib_Fit` calibration of a single-step `+0.15 mm` probe fixes V2.0's coverage collapse (`50.1% -> 92.4%` on ID), but differential noise amplification (`sqrt(2)*0.05V / 0.15mm`) plus near-`10 V` clipping widens the calibrated $F_z$ half-width to `3.462 N`, leaving `EdgeSat` risk unchanged (`21.85%`). Larger strokes or multi-step averaging are needed for high-SNR active probing.
- **Offline & Analytical/Simulation Scope**: Exact 3-ch collision and 16-ch elastic fault/proprioception benchmarks are evaluated in analytical/simulation settings, and BioTac is evaluated offline on recorded sliding trials (`BioTac_slide_20_50`). Real-time closed-loop robot manipulation latency, impact hysteresis, and multi-contact ambiguity remain future hardware-in-the-loop work; low-dim 3-ch Python BnB (`2.39 ms/f`) also requires C++/CUDA batching to beat vectorized NumPy grid latency (`1.15 ms/f`).
