# P61 算法规范、实验证据审计与复现接续手册（Algorithm, Rigor & Replication Guide）

> **文档定位**：融合 **算法工程规范**、`research-rigor` **科研证据与完成状态核查**、以及 `create-replication-package` **数据/代码/结果溯源与复现指引**。所有路径均采用仓库相对路径，所有数值均与冻结表 `runs/final_manuscript_frozen/`（V1）和 `runs/v2_working/v2_master_summary.{csv,json}`（V2.2）逐字对齐。

---

## 1. 算法规范与代码映射（Algorithm Specification）

### 1.1 系统输入、输出与版本对照
- **现行推荐实现（V2.2 — `PhysCert_A_V2.2_R2Fixed`）**：位于 `src/v2/`。
- **V1 历史冻结基线（只读，SHA-256 锁定）**：位于 `src/` 与 `runs/final_manuscript_frozen/`，保持原样供复核历史对比，不得改动。

| 维度 | 输入 | 核心输出 |
| :--- | :--- | :--- |
| **认证请求** | 观测 $y \in \mathbb{R}^m$、逆模型预测 $\hat{x} \in \mathbb{R}^3$、可选接触位置 $p_{\text{obs}} \in \mathbb{R}^2$（及不确定半宽 $\Delta_p$）、可选本体深度 $\delta_z$（及裕量 $\Delta_z$）、可选主动探测上下界 $[F_{z,\text{probe}}^{\min}, F_{z,\text{probe}}^{\max}]$、多轴不确定度 $(s_{\text{PR}}, U_{\text{epi}})$、校准阈值 $\hat{\lambda}$ | `status` $\in \{\texttt{CERTIFIED}, \texttt{ABSTAIN\_AMBIGUOUS}, \texttt{ABSTAIN\_OOD\_PHYSICS}\}$、`tier` $\in \{0,1,2\}$、`accepted` (bool)、`inv_status` $\in \{\texttt{PROVABLY\_EMPTY}, \texttt{RESOLVED\_FEASIBLE}, \texttt{BUDGET\_UNRESOLVED}, \texttt{INVALID\_INPUT}\}$、外包络 $[x_{\min}, x_{\max}]$、双范数半径 $(R_{\text{cert},\infty}, R_{\text{cert},2})$、`rank_score` |

### 1.2 核心伪代码 1 — Fail-Closed 三态认证门控（`UnifiedCPWV2.score_and_decide`）

```text
Algorithm 1: Fail-Closed Three-State Certification Gate (UnifiedCPWV2)
Input:  r_cert_linf, r_cert_l2, empty_phys, d_min, s_pr, u_epi, lambda_safe,
        scales (tau_phys, tau_pr, tau_epi, tau_dmin), norm_type in {L2, Linf}
Output: status in {CERTIFIED, ABSTAIN_AMBIGUOUS, ABSTAIN_OOD_PHYSICS}, tier in {0,1,2}

1. Initialize status <- ABSTAIN_OOD_PHYSICS, tier <- 2  // Fail-closed default
2. invalid <- (not finite(lambda_safe)) or (lambda_safe < 0) or (not extra_valid_mask)
3. Check finiteness of EVERY active input:
     - If w_preimage > 0: invalid |= (~empty_phys) & (~finite(r_cert_linf) | ~finite(r_cert_l2))  [R06]
     - If d_min given   : invalid |= (~empty_phys) & (~finite(d_min))
     - If w_pr > 0      : invalid |= ~finite(s_pr)
     - If w_epi > 0     : invalid |= ~finite(u_epi)
4. Select norm-matched radius: r_active <- r_cert_l2 if norm_type == "L2" else r_cert_linf      [R06]
5. Compute multi-axis normalized score:
     S_base <- max( w_preimage * r_active / tau_phys,
                    w_pr       * s_pr     / tau_pr,
                    w_epi      * u_epi    / tau_epi )
   invalid |= (~empty_phys) & (~finite(S_base))
6. Apply explicit lexicographic decision (NO 1000+ magic constant):
     - If invalid or (use_empty_gate and empty_phys):
         status <- ABSTAIN_OOD_PHYSICS; tier <- 2; rank_score <- d_min / tau_dmin (+inf if invalid)
     - Else if S_base > lambda_safe:
         status <- ABSTAIN_AMBIGUOUS;   tier <- 1; rank_score <- S_base
     - Else:
         status <- CERTIFIED;           tier <- 0; rank_score <- S_base
```

### 1.3 核心伪代码 2 — 自适应分支定界集合反演与四态终止（`Elastic16ChBnBInverter.solve_bnb`）

```text
Algorithm 2: Adaptive Branch-and-Bound Set Inversion with Four-State Status (Q01 + R01)
Input:  y_i, domain B_0 = [dom_lo, dom_hi], delta_cal, sat_bound,
        (A_i, b_i) or pos_matrix_bounds (A_min, A_max, b_min, b_max),
        optional (delta_z, k_min, k_max, depth_margin), optional extra_fz_bounds,
        budget (max_depth=20, tol_width=0.08, max_active=256), FP_TOL=1e-9
Output: inv_status in {PROVABLY_EMPTY, RESOLVED_FEASIBLE, BUDGET_UNRESOLVED, INVALID_INPUT},
        outer box [x_min, x_max], nodes_eval, d_min

1. If any input non-finite or (delta_z is not None and delta_z <= 0):
     return INVALID_INPUT (empty=True)
2. Active box list B <- {B_0}, converged <- False
3. For depth = 1 .. max_depth:
     a. For each box b = [lo, hi] in B:
          - If proprioceptive depth active: intersect [lo_z, hi_z] with
            [k_min * max(0, delta_z - depth_margin), k_max * (delta_z + depth_margin)] (+ FP_TOL)
          - If extra_fz_bounds active: intersect [lo_z, hi_z] with [e_lo, e_hi] (+ FP_TOL)
          - Compute sound channel enclosure [h_lo, h_hi]:
              * If pos_matrix_bounds given: bilinear_joint_box_output_bounds(...)   [R01]
              * Else                      : bilinear_box_output_bounds(...)         [Exact]
          - Channel violation viol(b) <- max_c max(0, h_lo_c - delta_cal_c - y_c,
                                                      y_c - h_hi_c - delta_cal_c) / (delta_cal_c + FP_TOL)
          - Keep b iff depth_ok and viol(b) <= FP_TOL
     b. If B is empty: converged <- True; break
     c. Select outer-envelope boundary boxes (or all boxes if |B| <= 24) with max_span > tol_width
     d. If no box needs splitting: converged <- True; break
     e. Bisect selected boxes along longest axis -> B_split
     f. If |B_keep| + |B_split| > max_active:
          prune B_split once; merge with B_keep;
          if empty -> converged <- True; break
          if |B| > max_active -> converged <- False; break
4. If B is empty:
     return PROVABLY_EMPTY (empty=True)
5. Outer enclosure: x_min <- min_{b in B} b.lo, x_max <- max_{b in B} b.hi
   Check if any boundary box still has max_span > tol_width -> still_wide
   inv_status <- RESOLVED_FEASIBLE if (converged and not still_wide) else BUDGET_UNRESOLVED
   return inv_status (empty=False; unpruned union guarantees valid outer enclosure!)
```

### 1.4 模块入口与公式-代码精确映射表

| 模块路径 | 版本 | 核心类/函数与行号 | 对应数学公式 / 算法职责 |
| :--- | :--- | :--- | :--- |
| `src/cpw_exact_3ch.py` | V1 冻结 | `CPW3ChConfig` (L28), `forward_3ch` (L47), `_exact_tangential_bounds` (L75), `cpw_certify` (L105) | 3-ch 精确解析饱和与摩擦锥 Cauchy–Schwarz 反演（SHA-256 锁定，保留 V1 原样） |
| `src/unified_cpw.py` | V1 冻结 | `ExactAnalytical3ChBackend` (L74), `GridPreimageBackend` (L100), `UnifiedCPW` (L256) | V1 三态认证框架与 GPU 融合 `L_inf` `torch.cdist` 原像检索 |
| `src/v2/physcert_v2.py` | **V2.2 现行** | `FP_TOL=1e-9` (L40), `PhysicalDomainConfig` (L57), `verify_v1_baseline_strict` (L104), `exact_3ch_v2_certify` (L149), `compute_box_worst_radii` (L237), `cell_depth_interval_intersect` (L266), `bilinear_box_output_bounds` (L305), `bilinear_joint_box_output_bounds` (L327), `UnifiedCPWV2` (L365), `trial_block_bootstrap_risk_ci` (L556), `evaluate_selective_metrics` (L589) | R01 联合矩阵区间、R06 范数契约与 `r_cert_l2` 卫兵、R07 硬化 3-ch 入口、R08 严格 V1 守卫、零放行 `N/A` 与试次 Block Bootstrap |
| `src/v2/bnb_set_inversion.py` | **V2.2 现行** | `Exact3ChBnBInverter` (L122), `Elastic16ChBnBInverter` (L282), `SetInversionResult` (L37) | 3-ch 与 16-ch 自适应 BnB / 均匀网格求解器，Q01 四态 `inv_status` 与 `budget_unresolved_rate` |
| `src/v2/selective_crc.py` | **V2.2 现行** | `split_calib_groups_disjoint` (L50), `build_candidate_grid_from_fit` (L67), `cluster_risk_upper_bound` (L88), `calibrate_selective_crc` (L130) | R02 按组互斥拆分、R04 固定 $K=20$ Fit-only 候选网格与 Bonferroni $\gamma/K$、R03 群组超额失效 Student-$t$ 检验 |
| `src/v2/study_v2_benchmarks.py` | **V2.2 现行** | `run_biotac_selective_crc_r2` (L198), `compute_position_matrix_bounds` (L524), `run_bnb_and_elastic_v2_2` (L570) | 全部 6 大 V2.2 基准运行入口 |
| `src/v2/test_v2_invariants.py` | **V2.2 现行** | `test_1`..`test_14` | 14 项独立单测覆盖全部 V2 + R01–R08/Q01 不变量 |
| `src/v2/verify_v2_benchmarks.py` | **V2.2 现行** | `audit_master_summary`, `check_zero_acc_hygiene`, `main` | 独立 V2.2 审计（支持纯净 clone 验证 `v2_master_summary` + 严格 V1 R08 守卫） |
| `src/v2/export_v2_master_summary.py` | **V2.2 现行** | `main` | 汇总导出 `runs/v2_working/v2_master_summary.{csv,json}`（149 行） |
| `src/verify_final_manuscript.py` | V1 冻结 | `--frozen-only` | V1 冻结表结构、统计恒等式、网格单调性与 SHA-256 核验 |

### 1.5 离散化、近似与关键超参数
- **浮点容差**：`FP_TOL = 1e-9`（区间剪枝、深度相交、边界退化中点折叠、失败阈值判定）。
- **BnB 求解器预算**：
  - 3-ch：`max_depth=24`, `tol_width=0.05 N`, `max_active=256`, `full_split_until_boxes=24`，额定域 `DOMAIN_3CH = [0,12] x [-7.2,7.2]^2`, $\mu_{\max}=0.60$。
  - 16-ch：`max_depth=20`, `tol_width=0.08 N`, `max_active=256`, `full_split_until_boxes=24`，额定域 `DOMAIN_16CH = [-3.5,3.5]^2 x [0,6.0]`。
  - 位置模板参数（R01）：`grid_k = 5`（$5 \times 5 = 25$ 点模板）+ 邻近差分半步膨胀 `0.5 * (max|d_u| + max|d_v|)`。
- **BioTac 3D 网格参数**：
  - V1 精修主表（`meta_4a_refined.json`）：`45 x 105 x 35 = 165,375` 网格点，各向同性步长 `h = [0.194, 0.201, 0.187] N`，`r_grid = 0.1005 N`，`q_hat_scp = 3.0300 N`。
  - V2.2 R02-Clean 重算网格（`study_v2_benchmarks.py:272-279`）：在额定域 `DOMAIN_BIOTAC = [-6,6] x [-22,10] x [0,8]` 上取 `31 x 51 x 25 = 39,525` 点，通道容差 `delta_cal_fit` 严格按 `Calib_Fit` 95% 分位拟合。

---

## 2. 实验协议、科研严谨性审计与正负结果（`research-rigor`）

### 2.1 实验基准、随机种子与防泄漏组级划分

| 基准 | 数据来源与性质 | 随机种子 | 组级划分（零组重叠断言） | 模型与校准协议 |
| :--- | :--- | :--- | :--- | :--- |
| **Benchmark 1: Exact 3-Ch** | 解析精确非线性饱和+摩擦锥物理模型（无外部数据） | V1: 固定 20k 基准；V2.2: `rng_s=2026`（$N=1{,}000$，含碰撞对/法向饱和/高切向饱和/标称 ID） | 独立生成样本 | 解析 `exact_3ch_v2_certify` vs `Uniform_Grid_21/31` vs `Adaptive_BnB_V2`，`eps_safe = 1.0 N (Linf)` |
| **Benchmark 2: 16-Ch Elastic Array** | 合成 4×4 Boussinesq–Cerruti 弹性触觉阵列（无外部数据） | `SEED=42`, `ENSEMBLE_SEEDS=[101..105]`, `SEED_FWD=2026`（19D 同信息集成用 `sd+500`） | **40 个独立压头**（`group_gain ~ U[0.99, 1.01]`）：`Train=15` (30,000)、`Calib_Fit=10` (3,000)、`Calib_Risk=10` (2,000, $G=10$)、`Test=5` (每场景 1,000) | 18D（被动）与 19D（同信息本体）5-MLP 集成 + `FourierBilinearForward16`；`cluster_bonferroni`（$G=10, K=20, \gamma=0.05$），`eps_safe=0.30 N (L2), delta=0.05` |
| **Benchmark 3: BioTac 20-Ch** | 真实商用 BioTac 离线滑移数据集 `BioTac_slide_20_50`（20 材质 × 50 试次 = 1,000 试次，**786,541 帧**） | 数据划分 `SEED=42`；R02 Fit/Risk 拆分 `seed=2026`；Block Bootstrap `boot_seed=42` (`n_boot=400/500`) | ID 池 `mat1..mat15`（750 试次）：`ID_Train=450` (352,314 帧)、`ID_Calib=150` (117,442 帧 → R02 拆为 `Calib_Fit=75` / `Calib_Risk=75`)、`ID_Test=150` (117,450 帧)；未见跨材质 `OOD_CrossObj`: `mat16..mat20`（250 试次，199,335 帧，含 `mat19` 泡沫） | 20 准静态通道（`pdc` + `ele1..19`）；V1 `deploy_id95` + 网格消融；V2.2 仅在 `Calib_Fit` 重拟合 `delta_cal_fit`、`q_scp_fit=2.804 N`、原像与 $K=20$ 网格，在 `Calib_Risk` 做 `cluster_bonferroni` ($G=75, K=20$) |

### 2.2 统计口径与关键区分（防误读红线）
1. **零放行条件风险严格为 `N/A`**：当 `n_accepted == 0`（`acceptance_rate == 0.0%`）时，$\Pr(\text{fail} \mid A=1)$ 无定义，V2.2 代码与汇总表中 `cond_risk` 为 `NaN`、`cond_risk_display` 严格为 `"N/A"`（`v2_master_summary.csv` 中全部 62 条零放行记录已验证）。
   - **V1 历史遗留说明**：不可改动的 V1 冻结表 `runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv` 中有 2 行零放行记录（`HighShear_Saturation / PR-CP` 与 `Fault_UniformScale30 / Unified_CPW_Proprio`）将 `coverage` 存为 `NaN`、但将 `post_selection_risk` 历史遗留存为 `0.000000`。在论文中引用该表时必须将其展示为 `N/A` 并加表注说明，切勿误写成 `0.00%` 风险。
2. **物理非空率 vs 认证放行率**：`non_empty_rate = 1 - mean(empty_phys)` 衡量物理一致性门控通过比例（Tier 0 + Tier 1）；`acceptance_rate = mean(status == CERTIFIED)` 衡量最终放行比例（仅 Tier 0）。例如 `ID_dp_0.5mm` 下 `Unified_CPW_Proprio_V2` 外含覆盖 `98.80%`（非空），但因原像体积膨胀至 `20.33 N^3` 被 Tier 1 拦截，故 `acceptance_rate = 0.0%`。
3. **置信区间口径**：V1 表报告帧级 95% Wilson CI；V2.2 BioTac 额外并列试次级 **Trial Block Bootstrap 95% CI**（按独立 `group_id` 重抽样，宽度约比帧级 Wilson CI 宽 ~10×，真实反映时间序列相关性）。

### 2.3 认知状态分层（严格区分已证、已测、已实证与规划）

| 类别 | 具体项目 | 状态与权威证据位置 |
| :--- | :--- | :--- |
| **已严格证明（数学）** | Theorem 1 碰撞下界；3-ch 解析区间与 Cauchy–Schwarz 推导；Theorem 2 固定位置双线性精确盒像；Theorem 6 线性刚度尺度不变性 | `docs/THEORY_AND_AUDIT.md` §3.2–3.4, §3.7 |
| **带附加前提/近似构造** | R01 `joint_stencil_enclosure`（5×5 模板+差分膨胀）；R03/R04 群组 Student-$t$ Bonferroni CRC（渐近/高斯群组均值前提）；BioTac 经验分位网格补偿 | `docs/THEORY_AND_AUDIT.md` §3.4–3.6 |
| **已实现并通过独立单测** | V2.2 全部核心修复 `R01–R08` & `Q01`（含 fail-closed 卫兵、四态 BnB、零放行 `N/A`、严格 V1 守卫） | `src/v2/test_v2_invariants.py`（**14/14 PASS**） |
| **已冻结实证结果** | V1 冻结 3 表（75/48/42 行）+ V2.2 冻结主表（149 行，覆盖 6 大板块含正负结果与失败案例） | `runs/final_manuscript_frozen/*.csv`, `runs/v2_working/v2_master_summary.{csv,json}` |
| **尚未完成 / 规划阶段** | 论文 `.tex` 撰写与投稿图表绘制（Fig. 1–4, Tables 1–3）；真实机械臂在线闭环 HIL 验证；3-ch C++/CUDA 批处理 BnB；无分布群组经验 Bernstein 界与 IBP 位置解析界 | `docs/03_PAPER_BLUEPRINT_AND_FIGURES.md`, `docs/THEORY_AND_AUDIT.md` §4 |

### 2.4 失败案例与诚实负面发现摘要（不可隐瞒）
1. **BioTac 严格群组 CRC 全零退化**：在 `(eps=2.80 N, d=0.05)` 与 `(eps=2.00 N, d=0.10)` 下（$G=75, K=20$），全部 4 种选择性方法（含 `Deep_Ensembles_5x` 与 `Unified_CPW_V2`）均不可行（`Acc=0.00%, Risk=N/A`）；16-ch（$G=10, K=20$）下被动 `Deep_Ensembles_5x` 同样全切片 `0.00%`。
2. **同信息基线在干净缩放下打平**：`UniformScale_20/30/40pct` 下，`PR-CP_Proprio` 与 `Unified_CPW_Proprio_V2` 均实现 `Acc=0.0%, Risk=N/A`——干净缩放破缺归功于物理观测量 $\delta_z$；集合原像优势主要体现在深度偏置（`±0.15 mm`）与未知位置（`dp=0.5 mm`）。
3. **接触位置不确定性导致的体积暴涨**：`dp=0.5 mm` 使 `Unified_CPW_Proprio_V2` 原像盒体积暴涨 `78×`（`0.262 -> 20.33 N^3`），虽保住 `98.80%` 外含覆盖并避免 `PR-CP_Proprio` 的 `67.29%` 静默失效，但代价是放行率归零（揭示亚毫米级定位工程红线）。
4. **`+0.15 mm` 主动探测差分信噪比天花板**：严格在 `Calib_Fit` 上标定后中位 $F_z$ 半宽达 `3.458 N`，在 ID 上虽将体积缩减 `-8.0%`（`0.262 -> 0.241 N^3`）、风险从 `3.73%` 降至 `2.86%`（外含 `96.8% -> 94.0%`），但在 `EdgeSat` 上几乎无增益（风险 `26.67% -> 25.39%`、体积 `-0.5%`）。
5. **BnB 预算未决率与低维耗时**：在 `max_active=256` 预算下，3-ch（`100%`）与 16-ch（`69.2%–100%`）可行样本多以 `BUDGET_UNRESOLVED` 终止（外含覆盖不受损，但包络略宽）；纯 Python 逐帧循环导致 3-ch BnB 耗时（`2.153 ms/f`）慢于向量化 `31^3` 网格（`0.939 ms/f`），尽管节点减少 `33.1×`。

---

## 3. 成果清单、数据溯源与复现指引（`create-replication-package`）

### 3.1 数据来源、许可与未入库依赖边界
为保持 Git 仓库轻量（`< 1 MB`），`.gitignore` 屏蔽了 `data/`、`*.npz`、`*.npy`、`*.pt`、`*.log` 与 `runs/stage*/`。外部依赖关系如下：

| 依赖项 | 来源 / 许可 | 是否需要才可运行？ | 影响范围 |
| :--- | :--- | :--- | :--- |
| **无外部数据即可运行的核验** | 仓库自带冻结 CSV/JSON 与代码 | **否（零外部依赖）** | `verify_final_manuscript.py --frozen-only`、`src/v2/test_v2_invariants.py`、`src/v2/verify_v2_benchmarks.py`、`src/verify_cpw_3ch.py` 均可直接在一份干净 clone 上 100% 通过 |
| **`BioTac_slide_20_50` 原始数据集** | `dexrob/BioTac_slide_20_50`（R. Gao et al., IROS 2020；源仓库无显式 `LICENSE` 文件，属学术公开附带数据集，使用时须引用 Gao et al., IROS 2020） | **仅在从零重跑 BioTac 实验时需要** | 放置于 `data/raw/BioTac_slide_20_50/raw_data/mat1..mat20/*_{bio,cw}.csv` 后运行 `src/prepare_data.py` 生成 `data/processed/biotac_slide_dataset.npz`（786,541 帧） |
| **V1 上游阶段中间 NPZ** | 由本仓库 V1 脚本离线生成（未入库） | **仅在重跑 `study_v2_benchmarks.py` 的 BioTac 部分时需要** | `src/v2/study_v2_benchmarks.py::run_biotac_selective_crc_r2`（L209–L211）读取 `data/processed/biotac_slide_dataset.npz`、`runs/stage3a_biotac_v2/outputs_3a.npz` 与 `runs/stage5_unified_frozen/unified_outputs.npz`；若需从零端到端重算，须依次执行下方“完整重算链” |

### 3.2 软件与硬件环境（`requirements.txt`）
- **参考测试环境**：Windows 11, Python `3.9`, `PyTorch 2.0.1+cu117` (NVIDIA RTX 4080 GPU)，CPU 模式亦支持。
- **核心依赖**：`numpy>=1.24.0`, `scipy>=1.9.0`, `pandas>=1.5.0`, `torch>=2.0.0`, `pytest>=7.0.0`（可选）。

### 3.3 校验命令（零外部数据，纯净 Clone 即跑即通）

```powershell
# 建议先建立虚拟环境并安装核心依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. V1 历史冻结表、统计恒等式、精修网格单调性与 SHA-256 核验
python src/verify_final_manuscript.py --frozen-only

# 2. V2.2 全部 14 项核心与 R2 审计修复单测（覆盖 R01-R08 / Q01）
python src/v2/test_v2_invariants.py

# 3. V2.2 主表 SHA-256、零放行 N/A 与 R08 严格 V1 守卫核验
python src/v2/verify_v2_benchmarks.py

# 4. 3-ch 20,000 样本精确非单射碰撞外含覆盖独立核验
python src/verify_cpw_3ch.py
```

### 3.4 端到端完整重算链（需获取外部 `BioTac_slide_20_50` 原始数据）

```powershell
# Step 1: 解析原始 BioTac CSV -> data/processed/biotac_slide_dataset.npz
python src/prepare_data.py

# Step 2: 生成 V1 Stage 3A 与 Stage 5 中间输出（供 V2.2 BioTac 读取划分与基线预测）
python src/study_3a_biotac_v2.py
python src/run_unified_benchmarks.py

# Step 3: 运行 V2.2 完整基准（RTX 4080 实测约 142 秒）、审计与导出主表
python src/v2/study_v2_benchmarks.py
python src/v2/verify_v2_benchmarks.py
python src/v2/export_v2_master_summary.py
```
*(提示：若只重算 16-ch 合成弹性阵列与 3-ch BnB，该部分不依赖任何外部数据，对应 `src/v2/study_v2_benchmarks.py::run_bnb_and_elastic_v2_2`。)*

---

## 4. 关键技术决策日志（R2 审计修复）与接续建议

### 4.1 关键技术决策（R01–R09 & Q01–Q05）
- **保留 V1 冻结目录绝对不动**：为保证与历史冻结证据可追溯对比，宁可在 `src/v2/physcert_v2.py` 新建 `exact_3ch_v2_certify` 修复 R07，也不修改 SHA-256 锁定的 `src/cpw_exact_3ch.py`。
- **绝不静默掩饰负面结果**：在发现 R02–R04 修复使 BioTac 严格档全部退化为 `0.00% / N/A`、16-ch 被动 `Deep_Ensembles` 不可行、以及主动探测受限信噪比天花板后，全部按真实数值冻结入 `v2_master_summary.csv`，并补充可行工作点 `(3.03 N, delta=0.10)` 以诚实对比各方法在 `mat19` 上的拦截能力。
- **单源对齐（R09）**：`v2_master_summary.csv`（149 行）、`v2_master_summary.json`、`README.md` 与 `docs/` 全部逐数对齐，避免多版本数字混杂。

### 4.2 合作者下一步写作与工程接续建议
1. **立即可执行的只读论文推进（无需重跑任何实验）**：直接阅读 `docs/03_PAPER_BLUEPRINT_AND_FIGURES.md` 与 `docs/04_COAUTHOR_AI_PROMPT.md`，编写只读绘图脚本读取 `runs/final_manuscript_frozen/*.csv` 与 `runs/v2_working/v2_master_summary.csv` 生成 Fig. 2–4 与 LaTeX Tables 1–3，再按四阶段完成投稿手稿。
2. **可选理论加固（如目标投递 *T-RO* 等强理论期刊）**：优先补强 `docs/THEORY_AND_AUDIT.md` §4 中的第 1 项（群组无分布经验 Bernstein 界）与第 2 项（位置编码 IBP 包络）。
3. **可选后续工程扩展（如审稿要求真机闭环）**：将 3-ch/16-ch BnB 移植为 C++/CUDA 批处理以消除低维 Python 循环开销，并在真实多轴力控平台开展含冲击粘滞与通讯延迟的在线 HIL 验证。

---

## 5. 重要文献引用与复用来源（References & Attribution）

1. **BioTac 真实滑移数据集**：R. Gao, Z. Taunyazov, Z. Lin, and Y. Wu, *"Supervised Autoencoder Joint Learning on Heterogeneous Tactile Sensory Data: Improving Material Classification Performance,"* Proc. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2020.（数据源：`dexrob/BioTac_slide_20_50`）
2. **经典区间集合反演（SIVIA）**：L. Jaulin and E. Walter, *"Set inversion via interval analysis for nonlinear bounded-error estimation,"* Automatica, vol. 29, no. 4, pp. 1053–1064, 1993.
3. **选择性分类与保形风险控制**：
   - Y. Geifman and R. El-Yaniv, *"Selective Classification for Deep Neural Networks,"* NeurIPS, 2017.
   - A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, *"Conformal Risk Control,"* ICLR, 2024 (arXiv:2208.02814).
   - V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005.
4. **深度集成与马氏距离 OOD 基线**：
   - B. Lakshminarayanan, A. Pritzel, and C. Blundell, *"Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles,"* NeurIPS, 2017.
   - K. Lee, K. Lee, H. Lee, and J. Shin, *"A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks,"* NeurIPS, 2018.
5. **物理残差保形预测基线（`PR-CP`）**：2026 点前向物理一致性残差保形预测基线思想（本仓库中以标定单点前向残差 $s_{\text{PR}} = \max_c |y_c - g_c(\hat{x})|/\Delta_{\text{cal},c}$ 复现对照，并作为 `Unified_CPW` Axis 2 纳入统一框架）。
6. **弹性接触物理模型**：J. Boussinesq (1885) / V. Cerruti (1882) 半空间点载荷弹性应力核（用于 16-ch 3D 合成阵列可控单因子退化基准）。
