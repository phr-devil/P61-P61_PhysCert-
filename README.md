# P61_PhysCert: Conformal-Physical Safety Certification for Tactile Force Decoding

> **自包含接收说明（给合作者与 AI 助手）**  
> 收到本项目 URL 后，先读 README、manifest 和 AGENTS，再按索引阅读核心理论、代码、原始结果及接续材料，固定实际 Git 版本。报告研究问题、理论与边界、算法、真实成果及证据、失败与未完成事项、复现条件和后续建议。注明来源及不可读内容；无需额外 Prompt 或 Skill。默认只读，除非用户要求继续开发。

### 快速导航（Fixed Entrypoints & Core Docs）
- **结构化索引与主张-证据映射**：[`manifest.json`](manifest.json)
- **接收规程与防越界铁律**：[`AGENTS.md`](AGENTS.md)
- **完整科研概览、LaTeX 理论与定理审计**：[`docs/THEORY_AND_AUDIT.md`](docs/THEORY_AND_AUDIT.md)
- **算法伪代码、代码映射、严谨性审计与复现溯源**：[`docs/ALGORITHM_AND_REPLICATION.md`](docs/ALGORITHM_AND_REPLICATION.md)
- **合作者精炼交接四件套**：
  - [`docs/01_THEORY_AND_CLAIMS.md`](docs/01_THEORY_AND_CLAIMS.md)（理论主张与红线）
  - [`docs/02_ALGORITHM_AND_DATA_HANDOFF.md`](docs/02_ALGORITHM_AND_DATA_HANDOFF.md)（双轨数据源与 R2 修复核验清单）
  - [`docs/03_PAPER_BLUEPRINT_AND_FIGURES.md`](docs/03_PAPER_BLUEPRINT_AND_FIGURES.md)（期刊大纲、图表规划与审稿防御 Q&A）
  - [`docs/04_COAUTHOR_AI_PROMPT.md`](docs/04_COAUTHOR_AI_PROMPT.md)（四阶段论文写作启动指令）

---

**P61_PhysCert** is a self-contained, reproducible experimental and verification repository studying physical adversarial vulnerabilities, non-injective blind spots, and set-valued safety certification boundaries of learned tactile force decoders.

The repository strictly separates two tracked tracks:
- **V1 Frozen Baseline** (`src/` + `runs/final_manuscript_frozen/`): Immutable historical V1 benchmark tables and SHA-256 manifest (`14/14` verified locally; `9/9` committed tracked files verified on clean clone).
- **V2.2 Current Release — R2 Audit Fixed (`PhysCert_A_V2.2_R2Fixed`)** (`src/v2/` + `runs/v2_working/v2_master_summary.{csv,json}`): Incorporates all V2 upgrades and R2 source-audit fixes (`R01–R09`, `Q01`) verified by **14/14** independent unit tests (`src/v2/test_v2_invariants.py`), including:
  - Joint force-box × position-box matrix-interval stencil enclosure (`joint_stencil_enclosure`, eliminating single-point `F_ref` margin fallacy, R01);
  - Strictly leakage-free `Calib_Fit` / `Calib_Risk` group splits BEFORE tolerance/preimage/grid computation on both BioTac (`75/75` trials) and 16-ch Elastic (`15/10/10/5` indenters) (R02);
  - Cluster-level Student-$t$ Bonferroni Selective CRC (`cluster_bonferroni`, `K=20` Fit-only candidate grid, independent trial/indenter statistical units) + trial block bootstrap 95% CIs (R03/R04);
  - Strict `r_cert_l2` `NaN`/`Inf` fail-closed guard, `L2` vs `Linf` norm contract, `FP_TOL=1e-9` boundary cushion, and explicit `PROVABLY_EMPTY / RESOLVED_FEASIBLE / BUDGET_UNRESOLVED / INVALID_INPUT` BnB status tracking (R06/Q01);
  - Hardened V2 3-ch analytical wrapper `exact_3ch_v2_certify` rejecting non-finite/negative `tau_safe` (R07, preserving frozen V1 `src/cpw_exact_3ch.py` untouched) and strict missing-file V1 SHA-256 guard (R08).

---

## 1. Overview & Core Motivation

Learned tactile inverse models $\hat{x} = f_\theta(y)$ suffer **silent failure** under three physical regimes:
1. **Non-Injective Saturation Collisions**: Distinct true forces $x_0 \neq x_1$ map to identical observations $y$; point-wise forward residual monitors (`PR-CP`) vanish whenever $\hat{x} \approx x_0$, causing high-confidence false certifications.
2. **Cross-Material Domain Shift**: Unseen compliant materials (e.g., BioTac `mat19` foam) collapse nominal 95% SCP coverage to `22.18%`.
3. **Scale-Invariant Global Stiffness Degradation**: Uniform degradation $E' = \alpha E_0$ preserves spatial stress ratios across passive taxel arrays so $(E', F)$ mimics $(E_0, \alpha F)$; purely passive monitors fail silently without an auxiliary observable such as proprioceptive indentation depth $\delta_z$.

**Core Certification Idea (`Unified_CPW` / `Unified_CPW_Proprio`)**: Compute the calibrated **set-valued physical preimage** $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$—via closed-form interval arithmetic (`exact_3ch_v2_certify`) or sound hyperrectangle Branch-and-Bound (`src/v2/bnb_set_inversion.py`)—and issue one of three fail-closed operational states: `CERTIFIED`, `ABSTAIN_AMBIGUOUS`, or `ABSTAIN_OOD_PHYSICS`. See [`docs/THEORY_AND_AUDIT.md`](docs/THEORY_AND_AUDIT.md) for complete LaTeX proofs, SIVIA/CRC/PR-CP comparisons, and explicitly separated missing-proof recommendations.

---

## 2. Repository Structure & Script Guide

```text
P61_PhysCert/
├── README.md                                        # Root overview, receiving guide & frozen summary
├── AGENTS.md                                        # Self-contained agent/coauthor operating rules
├── manifest.json                                    # Machine-readable project & claim-evidence index
├── requirements.txt                                 # Core V1 + V2.2 runtime & test dependencies
├── .gitignore                                       # Blocks data/, *.npz/*.npy/*.pt/*.log, runs/stage*/
├── .gitattributes                                   # Exact-byte preservation for SHA-256 verification
├── docs/                                            # Complete theory, audit, replication & handoff docs
│   ├── THEORY_AND_AUDIT.md                          # Overview, LaTeX math, proofs, gaps & audit report
│   ├── ALGORITHM_AND_REPLICATION.md                 # Pseudocode, code map, rigor & replication guide
│   ├── 01_THEORY_AND_CLAIMS.md                      # Concise mathematical contract & claim guardrails
│   ├── 02_ALGORITHM_AND_DATA_HANDOFF.md             # Dual-track tables & R01-R08/Q01 fix checklist
│   ├── 03_PAPER_BLUEPRINT_AND_FIGURES.md            # Target journal outline, figure/table CSV map & Q&A
│   └── 04_COAUTHOR_AI_PROMPT.md                     # 4-stage coauthor manuscript kickoff prompt
├── runs/
│   ├── final_manuscript_frozen/                     # [V1 Frozen Baseline — Immutable]
│   │   ├── final_table1_biotac.csv                  # BioTac 20-ch (5 methods, 95% Wilson CIs, 75 rows)
│   │   ├── final_table2_faults_and_collisions.csv   # Exact 3-ch (20k) + 16-ch Elastic (5 faults, 48 rows)
│   │   ├── final_table3_ablations.csv               # 2x2 channel/metric, grid-Lipschitz & axis ablations (42 rows)
│   │   ├── meta_4a_refined.json                     # Isotropic 45x105x35 grid parameters
│   │   └── SHA256SUMS.txt                           # V1 cryptographic manifest (14 local / 9 committed)
│   └── v2_working/                                  # [V2.2 R2-Fixed Master Summary Artifacts]
│       ├── v2_master_summary.csv                    # Unified 149-row V2.2 table (all 6 suites)
│       └── v2_master_summary.json                   # V2.2 metadata, R2 fix tags, probe stats & V1 guard
└── src/
    ├── [V1 Frozen Baseline Scripts (SHA-256 Locked)]
    │   ├── unified_cpw.py / cpw_exact_3ch.py        # V1 wrappers (preserved untouched for V1 SHA-256)
    │   ├── run_unified_benchmarks.py / study_4a_biotac_closure.py
    │   └── verify_cpw_3ch.py / verify_final_manuscript.py
    ├── [V2.2 Hardened Core, BnB, Cluster CRC & Tests]
    │   └── v2/
    │       ├── physcert_v2.py                       # Fail-closed core, exact_3ch_v2_certify, R01/R06/R08 fixes
    │       ├── bnb_set_inversion.py                 # Adaptive BnB with Q01 resolution status & R01 joint bounds
    │       ├── selective_crc.py                     # R03/R04 cluster-level Bonferroni Selective CRC
    │       ├── test_v2_invariants.py                # 14/14 independent unit tests covering V2 + R01-R08/Q01
    │       ├── study_v2_benchmarks.py               # Full V2.2 benchmark runner
    │       ├── verify_v2_benchmarks.py              # Independent V2.2 auditor + strict R08 V1 guard
    │       └── export_v2_master_summary.py          # Consolidated V2.2 master CSV/JSON exporter
    └── [V1 Stage-by-Stage Development Scripts]
        └── prepare_data.py, study*.py, verify*.py, freeze_stage4_evidence.py
```

---

## 3. Quickstart & Verification Commands

### Zero-External-Data Verification (Works Immediately on a Fresh Clone)

```bash
python -m venv .venv
pip install -r requirements.txt

# 1. Verify V1 frozen tables & SHA-256 manifest
python src/verify_final_manuscript.py --frozen-only

# 2. Run all 14/14 V2.2 invariant & R2 bug-fix unit tests
python src/v2/test_v2_invariants.py

# 3. Verify V2.2 master summary SHA-256, zero-acceptance N/A hygiene & R08 strict V1 guard
python src/v2/verify_v2_benchmarks.py

# 4. Run self-contained 20,000-sample exact 3-ch collision outer-containment audit
python src/verify_cpw_3ch.py
```

### Full End-to-End Regeneration (Requires External `BioTac_slide_20_50` Raw Dataset)

See [`docs/ALGORITHM_AND_REPLICATION.md`](docs/ALGORITHM_AND_REPLICATION.md) §3 for exact external dataset placement (`dexrob/BioTac_slide_20_50`, Gao et al., IROS 2020) and the full upstream pipeline (`prepare_data.py` -> `study_3a_biotac_v2.py` -> `run_unified_benchmarks.py` -> `study_v2_benchmarks.py` -> `verify_v2_benchmarks.py` -> `export_v2_master_summary.py`).

---

## 4. Frozen Summary (`V1` + `V2.2 R2-Fixed`) & Honest Limitations

All V2.2 figures below match `runs/v2_working/v2_master_summary.csv` (`149` rows) and `v2_master_summary.json` verbatim.

| Track & Suite | Method | Slice / Scenario | Acceptance | Cond. Risk (`0-Acc = N/A`) | Tightness / Speed / Unresolved |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **V1 Exact 3-ch** ($N=20\text{k}$) | `Unified_CPW` vs `PR-CP` | `ALL_20000` | 36.95% vs 45.15% | **0.00%** (0 FC) vs 32.24% (2,911 FC) | OuterCov `100.00%` |
| **V2.2 BnB vs Grid** (3-ch, $N=1\text{k}$) | `Adaptive_BnB_V2` vs `Grid31^3` | `All_5Regimes` | 44.30% vs 41.60% | **0.00%** vs 0.00% (OuterCov `100%`) | `901` vs `29,791` nodes (`33.1×`), Vol `5.01` vs `6.72 N^3`, `2.15` vs `0.94 ms/f`, Unres `100%` |
| **V2.2 BnB vs Grid** (16-ch, $N=300$) | `BnB_Passive` / `BnB_Proprio` vs `Grid31^3` | `ID_Test` | 98.0% / 97.3% vs 98.0% | `6.46%` / `6.51%` (OuterCov `98.0% / 97.3%`) | **`1.62` / `1.93` vs `14.27 ms/f`** (`7.4–8.8×`), Vol `0.437 / 0.253` vs `0.590 N^3`, Unres `100% / 71%` |
| **V2.2 BioTac Cluster CRC** (`G=75, K=20`) | All 4 selective methods | `ID_Test` (`2.80N, d=0.05` & `2.00N, d=0.10`) | **0.00%** | **`N/A`** | Proves frame-level i.i.d. calibration is anti-conservative under trial correlation |
| **V2.2 BioTac Cluster CRC** (`G=75, K=20`) | `Unified_CPW_V2` vs `DeepEns` / `PR-CP` | `ID` / `mat19` (`3.03N, d=0.10`) | ID `96.47%` / `mat19` **`32.46%`** (Abst **67.54%**) vs `87.96%` / `100%` | ID `5.40%` [4.21,6.86] / `mat19` `70.86%` vs `74.58%` / `77.82%` | Empty-set physical gate intercepts `67.54%` of `mat19` even under generous CRC threshold |
| **V2.2 16-ch Cluster CRC** (`G=10, K=20`) | `Unified_CPW_Proprio_V2` | `ID / 10% / 20–40% / Delam` | `88.5% / 8.8% / 0.0% / 10.0%` | `3.73% / 5.68% / N/A / 57.00%` | Passive `Unified_CPW_V2` fails (`49.1%–98.4%` risk); `PR-CP_Proprio` matches `20–40%` (`0% / N/A`) |
| **V2.2 Depth Noise / Bias** (16-ch) | `Unified_CPW_Proprio_V2` vs `DeepEns_Proprio` | `Noise 0.15` / `Bias +0.15` / `Bias -0.15` | `50.9% / 27.4% / 24.3%` vs `33.1% / 13.6% / 11.3%` | **`4.32% / 5.47% / 3.29%`** vs `11.48% / 32.35% / 45.13%` | `PR-CP_Proprio`: `5.09% / 5.20% / 9.36%`; `StuckZero`: `0.0% / N/A` (fail-closed) |
| **V2.2 Latent Position R01** (`joint_stencil_enclosure`) | `Unified_CPW_Proprio_V2` vs `PR-CP_Proprio` | `ID_dp_0.5mm` / `1.0mm` | `0.0%` vs `48.0% / 23.8%` | **`N/A`** (OuterCov **`98.8%`**) vs `67.29% / 84.03%` | Joint matrix-interval box Vol `20.33 / 23.61 N^3` (vs `0.26 N^3` at `dp=0`) |
| **V2.2 Active Probe** (`+0.15 mm`, `Calib_Fit`) | `Unified_CPW_Proprio_V2` | `ID` / `EdgeSat` (`Before -> After`) | `88.5%->84.0%` / `34.5%->32.3%` | `3.73%->2.86%` / `26.67%->25.39%` | ID OuterCov `96.8%->94.0%`, Vol `-8.0%`; EdgeSat Vol `-0.5%` (SNR ceiling: `med hw=3.458 N`) |

### Honest Limitations & Residual Boundaries
- **Cluster-Level Selective CRC Conservatism & Student-$t$ Scope**: Under `cluster_bonferroni` calibration (`G=75` BioTac trials, `K=20`), NO selective method—including `Deep_Ensembles_5x` and `Unified_CPW_V2`—can certify `<= 5%` risk at `eps = 2.80 N` (`Acc = 0.00%, Risk = N/A`), and on 16-ch (`G=10` indenters) passive `Deep_Ensembles_5x` is likewise infeasible (`0.00%`). Furthermore, `cluster_risk_upper_bound` uses a one-sided cluster Student-$t$ test (asymptotic/Gaussian cluster-mean approximation rather than an exact distribution-free finite-sample inequality).
- **BnB Budget-Unresolved Rate (`Q01`)**: With `max_active = 256` and fine target widths (`0.05–0.08 N`), `71.0%–100.0%` of feasible samples terminate as `BUDGET_UNRESOLVED` (the unpruned box union remains a valid outer enclosure with `97.3%–100.0%` coverage, but faces are not uniformly refined to `tol_width`).
- **Position Stencil Enclosure & Volume Growth (`R01`)**: The `5×5` stencil + finite-difference inflation over `p=(u,v)` provides a sound `joint_stencil_enclosure` over all forces $x \in B$ (not a global analytical neural-net verifier over continuous `uv`), and `dp = 0.5 mm` expands box volume `78×` (`0.26 -> 20.33 N^3`), forcing `0%` acceptance.
- **Active Probing SNR Ceiling & Offline/Simulation Scope**: Single-step `+0.15 mm` probing calibrated strictly on `Calib_Fit` yields `median Fz half-width = 3.458 N`, giving only marginal improvement on `EdgeSat` (`26.67% -> 25.39%`, Vol `-0.5%`). All benchmarks remain analytical/simulation or offline BioTac datasets; closed-loop robot HIL latency, LaTeX manuscript drafting/plotting, and C++/CUDA batched BnB for 3-ch remain future work.
