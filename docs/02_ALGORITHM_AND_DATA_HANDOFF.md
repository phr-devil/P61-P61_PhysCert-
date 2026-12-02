# P61 算法与实验冻结成果交接文档（Algorithm & Frozen Data Handoff）

> **文档状态**：`FROZEN FOR MANUSCRIPT WRITING`（基于本地 RTX 4080 全量运行 + 独立核验脚本校验）  
> **唯一权威结果目录**：`runs/final_manuscript_frozen/`（14/14 项全量 SHA-256 校验通过；纯仓库轻量克隆下 9/9 在库追踪文件 SHA-256 校验通过，历史中间目录 `runs/stage4_final/` 与 `runs/stage5_unified_frozen/` 已弃用，论文正文与图表**严禁混用旧目录数值**）

---

## 1. 唯一权威冻结产物清单与字段说明

所有论文表格与数值均严格出自 `runs/final_manuscript_frozen/` 下的以下 5 个已入库文件：

| 文件名 | 行数/规模 | 用途说明 | SHA-256（已冻结） |
| :--- | :--- | :--- | :--- |
| `final_table1_biotac.csv` | 75 行（含表头共 76 行） | **表 1**：真实商用 BioTac 20 通道准静态基准（5 个规范方法 × 3 切片 × `acc_100/90/80/70/50` + `deploy_id95`） | `75b9781a8bfbaf509696924229e3a69bd8ad659de4aed797611403aced77a125` |
| `final_table2_faults_and_collisions.csv` | 48 行（含表头共 49 行） | **表 2**：3 通道精确非单射碰撞（20,000 样本）+ 16 通道 3D 弹性阵列 5 类隐性物理故障（含 `fault_mechanism` 机制标签） | `2b10b25e1a213aabcdffd3dd1874610b3d43fd0085010f4d47c43e1218535ece` |
| `final_table3_ablations.csv` | 42 行（含表头共 43 行） | **表 3**：三部分消融（Sec A：2×2 通道/度量；Sec B：粗 `41^3` vs 加密 `45×105×35` 网格补偿权衡；Sec C：`Unified_CPW` 三轴分解） | `a14f7dbdd6a7cd419cbbe6672bc9d4b9173f993746b3dce988e85edea0a22783` |
| `meta_4a_refined.json` | 18 行 | 加密各向同性网格 `45×105×35`（165,375 点）步长、覆盖半径与 Lipschitz 比值元数据 | `7712d4330a7851d90a58183cd150cb48e282753cd8fe6e57470b50b6c980e88e` |
| `SHA256SUMS.txt` | 14 条哈希 | 全量 14 个核心表、脚本与本地张量的加密校验清单（其中 9 个轻量文本/CSV/脚本已入 Git 仓库） | — |

### 1.1 核心 CSV 字段定义

- **`final_table1_biotac.csv`（16 列）**：
  `benchmark, slice_or_regime, method, mode, n_samples, n_accepted, acceptance_rate, abstain_rate, coverage, coverage_ci_low, coverage_ci_high, post_selection_risk, interval_width, max_l2_err, false_cert_count, auroc`
  - 全部覆盖率均附带 **95% Wilson 置信区间**（`coverage_ci_low`, `coverage_ci_high`），满足 `acceptance_rate + abstain_rate == 1.0` 及 `coverage + post_selection_risk == 1.0`（当 `n_accepted > 0`）。
  - BioTac 严格防泄漏分组划分（按 `group_id = mat{m}_trial{t:02d}` 与材质 `object_id` 隔离，绝无帧级随机打乱）：`ID_Train`（450 组 / 352,314 帧，`mat1..15`）、`ID_Calib`（150 组 / 117,442 帧，`mat1..15`）、`ID_Test`（150 组 / 117,450 帧，`mat1..15`）、`OOD_CrossObj`（250 组 / 199,335 帧，`mat16..20`，其中最差软质泡沫 `mat19` 为 50 组 / 39,856 帧）。

- **`final_table2_faults_and_collisions.csv`（17 列）**：
  在表 1 全部 16 列基础上增加 **`fault_mechanism`** 字段，显式区分非单射碰撞、局部空间非对称退化与全局均匀刚度缩放机制。
  - 16 通道弹性阵列严格按压头分组（25 个 `indenter_00..24` 按 `15 / 5 / 5` 切分，每工况 `10,000` 样本）。

- **`final_table3_ablations.csv`（12 列）**：
  `ablation_section, variant, slice_or_regime, operating_mode, acceptance_rate, abstain_rate, outer_coverage_acc, scp_coverage_acc, post_selection_risk, envelope_or_width, max_l2_err, notes`
  - 包含三个子表：`A_BioTac_2x2_Channel_Metric`（12 行）、`B_Grid_Lipschitz_Tradeoff`（18 行）、`C_Unified_CPW_Axis_Ablation`（12 行）。

- **`meta_4a_refined.json` 核心参数**：
  - `q_hat_scp = 3.0300 N`（BioTac `ID_Calib` 95% SCP 半径，`interval_width = 6.0600 N`）
  - `refined_45x105x35`：`n_points = 165,375`，`h_vec = [0.1938, 0.2010, 0.1869] N`，`h_l2 = 0.3360 N`（较粗 `41^3` 的 `0.5863 N` 压缩 **43%**），`r_grid = 0.1005 N`（较粗 `41^3` 的 `0.2613 N` 压缩 **62%**），`eps_dir_p95_over_delta_med = 0.1676`，`eps_l2_p99_over_delta_med = 0.3529`。

---

## 2. 统一认证框架与主线代码架构

### 2.1 主线代码入口（合作者与审稿人优先阅读）

| 文件路径 | 角色定位 | 核心职责 |
| :--- | :--- | :--- |
| `src/unified_cpw.py` | **核心认证框架** | 定义唯一规范封装类 `UnifiedCPW`（`UnifiedCPW.canonical()`）及双后端：`ExactAnalytical3ChBackend`（闭式区间算术）与 `GridPreimageBackend`（GPU 向量化 Theorem 2 原像搜索 + Theorem 6 本体深度约束） |
| `src/cpw_exact_3ch.py` | **3 通道精确后端** | float64 闭式物理区间逆映射、摩擦锥 Cauchy-Schwarz 收紧与 NaN/Inf 硬防护 |
| `src/run_unified_benchmarks.py` | **三基准统一运行器** | 通过同一套 `UnifiedCPW` 串行执行 BioTac 20ch、16 通道弹性阵列 5 故障与 3 通道 20k 碰撞基准 |
| `src/study_4a_biotac_closure.py` | **网格加密与 Lipschitz 审计** | 在 BioTac 20ch 上执行各向同性 `45×105×35` 网格构建、自动微分逐通道 Jacobian 方向误差估计与三模式对照 |
| `src/verify_final_manuscript.py` | **独立核验与加密冻结器** | 严格独立（不导入任何训练脚本）；支持全量校验及 `--frozen-only` / 纯仓库自动降级只读校验 |

> **历史探索脚本提示**：`src/study.py`、`src/study_2b.py`、`src/study_3a_biotac_v2.py`、`src/study_3b_*.py`、`src/study_4b_*.py` 及对应 `verify_*.py` 为分阶段演进与基线复现记录，论文正文方法描述统一以 **`Unified_CPW` / `Unified_CPW_Proprio`** 为准，避免使用早期草稿中的 `CPW_Hybrid_v2`、`Unified_CPW_Full`、`CPW_Passive` 等分散命名。

### 2.2 统一三态判定逻辑（`Unified_CPW` 与 `Unified_CPW_Proprio`）

所有基准共用同一套三态决策与归一化打分框架（全部尺度 $\tau_{\text{phys}}, \tau_{\text{PR}}, \tau_{\text{epi}}, \tau_{d}$ 与安全阈值 $\tau_{\text{safe}}$ 严格拟合于 `ID_Calib`）：

1. **状态 1：`ABSTAIN_OOD_PHYSICS`（物理空集硬门控，最高字典序优先级）**  
   计算标定物理原像集合 $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$。若 $\mathcal{F}_{\text{phys}} = \emptyset$（当前传感器读数在合法物理域与误差包络内无可行解），直接输出 `ABSTAIN_OOD_PHYSICS`，其排序风险分设为：
   $$S_{\text{CPW}} = 1000 + \frac{d_{\min}}{\tau_d} + 0.1\frac{s_{\text{PR}}}{\tau_{\text{PR}}} + 0.1\frac{U_{\text{epi}}}{\tau_{\text{epi}}}$$
2. **状态 2：`ABSTAIN_AMBIGUOUS`（非空但物理/认知歧义超限）**  
   当 $\mathcal{F}_{\text{phys}} \neq \emptyset$ 时，统一聚合可用风险轴：
   $$S_{\text{CPW}}(y, \hat{x}) = \max\!\left(\frac{R_{\text{cert}}(y, \hat{x})}{\tau_{\text{phys}}},\; \frac{s_{\text{PR}}(y, \hat{x})}{\tau_{\text{PR}}},\; \frac{U_{\text{epi}}(y)}{\tau_{\text{epi}}}\right)$$
   - 在单模型确定性基准（3 通道精确后端、16 通道弹性阵列）中，未传入集成方差 $U_{\text{epi}}$，公式退化为纯物理双轴（集合半径 $R_{\text{cert}}$ + 点前向残差 $s_{\text{PR}}$），与 `Standard_SCP`、`PR-CP` 共享同一基础预测器保证公平对比；
   - 在 BioTac 基准中，同时启用三轴（`w=(1,1,1)`）；
   - 若 $S_{\text{CPW}} > \tau_{\text{safe}}$（或 3 通道精确后端 $R_{\text{cert}} > \tau_{\text{safe}}$），输出 `ABSTAIN_AMBIGUOUS`。
3. **状态 3：`CERTIFIED`（通过安全认证）**  
   物理原像非空且综合风险分不超阈值，放行并输出认证区间/半径。
4. **Theorem 6 扩展：`Unified_CPW_Proprio`**  
   保持 `Unified_CPW` 评分与三态逻辑完全不变，仅在 `GridPreimageBackend` 的物理可行集 $\mathcal{F}_{\text{phys}}$ 中交并由 `ID_Calib` 标定的本体感觉压入深度约束板 $k_{\min}\delta_z \le F_z \le k_{\max}\delta_z$（$\mathcal{C}_{\text{aux}}(\delta_z)$），用于破缺全局刚度缩放的尺度不变性。

---

## 3. 核心实验对比指标汇总（全部取自冻结 CSV）

### 3.1 基准一（Table 2 上半）：3 通道精确非单射碰撞（$N = 20{,}000$，证明 `PR-CP` 盲区）

- **关键发现**：在 61-T 最小碰撞对 $x_0=(5,1.5,2)$ vs $x_1=(8,1.5,2)$ 上，正向残差基线 `PR-CP` 测得 $s_{\text{PR}} = 0.0093 \le q_{\text{PR}} = 0.0369$，**拦截率为 0%**（在 $x_1$ 上产生 `2.85 N` 静默误认证）；而 `Unified_CPW` 精确检出 `ABSTAIN_AMBIGUOUS`。

| 工况（样本量） | 方法 | 接受率 | 拒识率 | 接受集覆盖率 | 选后风险 | 误认证数 | Max L2 (N) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Collision_Pair` ($2{,}000$) | `Standard_SCP` | 100.00% | 0.00% | 43.85% | 56.15% | 1,123 | 2.919 |
| `Collision_Pair` ($2{,}000$) | `PR-CP` | 64.30% | 35.70% | 41.68% | 58.32% | 750 | 2.901 |
| `Collision_Pair` ($2{,}000$) | **`Unified_CPW`** | 10.35% | **89.65%** | **100.00%** | **0.00%** | **0** | **0.402** |
| `Normal_Saturation` ($4{,}500$) | `PR-CP` | 39.44% | 60.56% | 8.11% | 91.89% | 1,631 | 7.784 |
| `Normal_Saturation` ($4{,}500$) | **`Unified_CPW`** | 0.82% | **99.18%** | **100.00%** | **0.00%** | **0** | **0.396** |
| `ID_Nominal` ($4{,}000$) | `PR-CP` | 95.03% | 4.98% | 95.69% | 4.31% | 164 | 0.375 |
| `ID_Nominal` ($4{,}000$) | **`Unified_CPW`** | **100.00%** | **0.00%** | **100.00%** | **0.00%** | **0** | 0.396 |
| `ALL_20000` ($20{,}000$) | `Standard_SCP` | 100.00% | 0.00% | 37.13% | 62.88% | 12,575 | 12.746 |
| `ALL_20000` ($20{,}000$) | `PR-CP` | 45.15% | 54.86% | 67.76% | 32.24% | 2,911 | 7.784 |
| `ALL_20000` ($20{,}000$) | **`Unified_CPW`** | 36.95% | 63.05% | **100.00%** | **0.00%** | **0** | **0.747** |

> 补充：在 `ALL_20000` 全量 20,000 样本上，`Unified_CPW` 物理原像外含率为 **20,000 / 20,000 (100.00%)**。`Collision_Pair` 批次中 `Unified_CPW` 接受的 `207/2000`（`10.35%`）系加噪后落回未饱和可辨识区的样本，其上覆盖率仍为 `100.00%`（0 误认证）。

---

### 3.2 基准二（Table 2 下半）：16 通道 3D 弹性阵列 5 类物理故障（局部脱层 vs 全局缩放解耦）

**核心物理解释（写作务必严格区分）**：
- **`Fault_Delam`（局部空间非对称退化）**：单象限 `2×2` 阵列发生 30%–50% 局部刚度衰减，**破坏了 16 通道 Boussinesq–Cerruti 空间应力分布比例**，因此纯被动物理模型已可检出大部分异常（`PR-CP` 拒识 `66.08%`，被动 `Unified_CPW` 拒识 `60.70%`）；叠加本体感觉深度后，`Unified_CPW_Proprio` 将拒识率进一步推升至 **`92.31%`**，并将接受集最坏误差从 `2.080 N` 压低至 **`1.005 N`**。
- **`Fault_UniformScale30`（全局均匀刚度缩放 $E' = 0.70 E_0$）**：所有 16 个敏感单元同比例衰减，**空间应力比例保持严格不变**，致使真实状态 $(E', F)$ 在传感器端与正常刚度下的 $(E_0, 0.70 F)$ **完全观测不可区分**。因此**所有纯被动方法集体近乎全盲**（拒识率仅 `0%–5.12%`，选后风险高达 `97.19%–98.10%`）。**唯独 `Unified_CPW_Proprio` 通过本体感觉压入深度 $\delta_z$ 打破尺度不变性，实现 `100.00%` 拦截（选后风险 `0.00%`）**，且在 `ID_Test` 上保持 `95.29%` 高接受率与 `95.78%` 覆盖率。

| 工况（`deploy_id95`，每工况 $n=10{,}000$） | 方法 | 接受率 | 拒识率 | 接受集覆盖率 | 选后风险 | Max L2 (N) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `ID_Test`（正常态） | `Standard_SCP` | 100.00% | 0.00% | 94.78% | 5.22% | 0.600 |
| `ID_Test`（正常态） | `Deep_Ensembles_5x` | 94.63% | 5.37% | 95.82% | 4.18% | 0.643 |
| `ID_Test`（正常态） | `PR-CP` | 95.16% | 4.84% | 96.40% | 3.60% | 0.584 |
| `ID_Test`（正常态） | `Unified_CPW` | 94.93% | 5.07% | 96.49% | 3.51% | 0.564 |
| `ID_Test`（正常态） | **`Unified_CPW_Proprio`** | **95.29%** | 4.71% | **95.78%** | 4.22% | 0.565 |
| `Fault_Delam`（局部脱层） | `Deep_Ensembles_5x` | 89.72% | 10.28% | 9.07% | 90.93% | 2.037 |
| `Fault_Delam`（局部脱层） | `PR-CP` / `Unified_CPW` | 33.92% / 39.30% | 66.08% / 60.70% | 16.69% / 15.52% | 83.31% / 84.48% | 2.080 / 2.080 |
| `Fault_Delam`（局部脱层） | **`Unified_CPW_Proprio`** | 7.69% | **92.31%** | **45.77%** | **54.23%** | **1.005** |
| `Fault_UniformScale30`（全局缩放） | `Standard_SCP` | 100.00% | 0.00% | 2.81% | 97.19% | 1.591 |
| `Fault_UniformScale30`（全局缩放） | `Deep_Ensembles_5x` | 98.01% | 1.99% | 2.04% | 97.96% | 1.586 |
| `Fault_UniformScale30`（全局缩放） | `PR-CP` / `Unified_CPW` | 94.88% / 97.59% | 5.12% / 2.41% | 1.90% / 2.30% | 98.10% / 97.70% | 1.567 / 1.567 |
| `Fault_UniformScale30`（全局缩放） | **`Unified_CPW_Proprio`** | **0.00%** | **100.00%** | — | **0.00%** | — |
| `Fault_HighShear`（高剪切非线性） | `PR-CP` / `Unified_CPW` / **`Proprio`** | 3.31% / 4.26% / 1.13% | 96.69% / 95.74% / **98.87%** | 4.53% / 3.76% / **10.62%** | 95.47% / 96.24% / **89.38%** | 1.481 / 1.481 / **0.742** |
| `Fault_EdgeSat`（边缘软饱和） | `PR-CP` / `Unified_CPW` / **`Proprio`** | 41.99% / 43.21% / 30.32% | 58.01% / 56.79% / **69.68%** | 60.75% / 62.95% / **75.66%** | 39.25% / 37.05% / **24.34%** | 2.600 / 2.600 / **0.920** |
| `Fault_Sat1Ch`（单通道限幅） | `PR-CP` / `Unified_CPW` / **`Proprio`** | 22.94% / 24.65% / 20.83% | 77.06% / 75.35% / **79.17%** | 90.85% / 90.71% / **95.44%** | 9.15% / 9.29% / **4.56%** | 0.759 / 0.738 / **0.682** |

---

### 3.3 基准三（Table 1）：真实商用 BioTac 20 通道准静态基准（`deploy_id95` + 匹配接受率曲线）

| 切片（样本量） | 方法 | Deploy 拒识率 | Deploy 覆盖率 [95% Wilson CI] | Deploy 风险 | 匹配 70% Risk | 匹配 50% Risk | AUROC |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `ID_Test` ($117{,}450$) | `Standard_SCP` | 0.00% | 94.57% [94.44%, 94.69%] | 5.43% | — | — | — |
| `ID_Test` ($117{,}450$) | `Deep_Ensembles_5x` | 5.07% | 95.46% [95.33%, 95.58%] | 4.54% | 2.81% | **2.02%** | **0.7571** |
| `ID_Test` ($117{,}450$) | `Mahalanobis_OOD` | 5.06% | 95.26% [95.13%, 95.38%] | 4.74% | 3.08% | 2.48% | 0.7145 |
| `ID_Test` ($117{,}450$) | `PR-CP` | 5.48% | 94.37% [94.23%, 94.50%] | 5.63% | 5.94% | 5.85% | 0.4754 |
| `ID_Test` ($117{,}450$) | `Unified_CPW` | 5.37% | 94.52% [94.39%, 94.65%] | 5.48% | 5.08% | 5.05% | 0.5506 |
| `OOD_CrossObj` ($199{,}335$) | `Standard_SCP` | 0.00% | 54.33% [54.11%, 54.55%] | 45.67% | — | — | — |
| `OOD_CrossObj` ($199{,}335$) | `Deep_Ensembles_5x` | 29.96% | 61.68% [61.42%, 61.93%] | 38.32% | 38.32% | 34.09% | **0.6792** |
| `OOD_CrossObj` ($199{,}335$) | `Mahalanobis_OOD` | 17.06% | 59.78% [59.54%, 60.02%] | 40.22% | **36.73%** | **31.71%** | 0.6790 |
| `OOD_CrossObj` ($199{,}335$) | `PR-CP` | 17.57% | 59.32% [59.08%, 59.56%] | 40.68% | 40.16% | 39.74% | 0.5933 |
| `OOD_CrossObj` ($199{,}335$) | `Unified_CPW` | 22.21% | 60.20% [59.96%, 60.44%] | 39.80% | 38.24% | 37.08% | 0.6437 |
| `mat19` ($39{,}856$) | `Standard_SCP` | 0.00% | 22.18% [21.77%, 22.59%] | 77.82% | — | — | — |
| `mat19` ($39{,}856$) | `Deep_Ensembles_5x` | 59.91% | 30.47% [29.76%, 31.19%] | 69.53% | 74.47% | 70.72% | 0.6046 |
| `mat19` ($39{,}856$) | `Mahalanobis_OOD` | 33.87% | 28.51% [27.97%, 29.06%] | 71.49% | **72.34%** | **68.40%** | **0.6548** |
| `mat19` ($39{,}856$) | `PR-CP` | 63.96% | 30.09% [29.34%, 30.84%] | 69.91% | 73.08% | 71.26% | 0.6284 |
| `mat19` ($39{,}856$) | **`Unified_CPW`** | **71.85%** | 28.72% [27.89%, 29.57%] | 71.28% | 75.52% | 74.20% | 0.5722 |

---

### 3.4 消融实验（Table 3B）：粗网格 `41^3` vs 加密各向同性 `45×105×35` 与双模式对比口径

**写作口径要求**：必须并行报告**保拦截模式（`StrictGate`）**与**保覆盖模式（`Compensated_DirP95` / `Compensated_Lp99`）**，说明网格加密与方向误差估计如何显著缓和粗网格过度保守问题：

| 网格规格与模式 | $\varepsilon_{\text{grid}}/\Delta_{\text{cal}}$ | $r_{\text{grid}}$ (N) | `ID_Test` 空集率 | `ID_Test` 外含覆盖(Acc) | `mat19` 空集拒识率 | `ID_Test` 均宽 $2R_{\text{cert}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse `41×41×41` `StrictGate` | 0.0000 | 0.0000 | 3.38% | 93.19% | **69.36%** | 20.96 N |
| Coarse `41×41×41` `Compensated_Lp99` | 0.6277 | 0.2613 | 0.62% | 98.91% | 34.43% | 24.69 N |
| Coarse `41×41×41` `Compensated_Lmax` | 1.7409 | 0.2613 | 0.25% | 99.64% | 13.76% | 27.65 N |
| Refined `45×105×35` `StrictGate` | 0.0000 | 0.0000 | 3.45% | 93.62% | **62.27%** | 21.32 N |
| **Refined `45×105×35` `Compensated_DirP95`** | **0.1676** | **0.1005** | **2.22%** | **96.10%** | **46.44%** | **22.52 N** |
| Refined `45×105×35` `Compensated_Lp99` | 0.3529 | 0.1005 | 1.36% | 97.30% | 33.86% | 23.47 N |

- **原因与改善**：原 `41^3` 网格在 $F_y$ 轴步长过大（`h_y = 0.5226 N` 占 `||h||_2^2` 近 80%），叠加欧氏梯度最坏界导致 `eps/Delta` 高达 `0.628–1.741`，使 `mat19` 拒识率从 `69.36%` 跌至 `34.43% / 13.76%`。加密为各向同性 `45×105×35`（`h ≈ 0.194 N`）并采用逐方向单元 P95 误差 `DirP95`（`eps/Delta = 0.1676`，收紧 3.7×）后，在保持 `ID_Test` 外含覆盖 **`96.10%`（超过 95% 标定目标）**的前提下，将 `mat19` 拒识率拉回至 **`46.44%`**（较粗 `L_p99` 提升 **+12.01 pp**，较粗 `L_max` 提升 **+32.68 pp**）。

---

## 4. 必须诚实保留的负结果与局限性（严禁隐瞒或粉饰）

1. **BioTac 跨多材质残差展宽与 ID 排序短板**：
   - 在无材质标签条件下跨越 15 种异质训练材质拟合 20 通道准静态正向代理 `g_fwd_20ch`，训练集仍存在 **`0.786 sigma`** 跨材质随机展宽（aleatoric spread）。
   - 该展宽导致非空物理原像平均区间较宽（`ID_Test` 均宽 $2R_{\text{cert}} \approx 21.3\text{–}23.5\text{ N}$），且在 `ID_Test` 与 `OOD_CrossObj` 匹配接受率排序曲线上，纯物理原像（`ID AUROC = 0.4382`）与 `Unified_CPW`（`0.5506 / 0.6437`）均**弱于认知不确定度基线** `Deep_Ensembles_5x`（`0.7571 / 0.6792`）与 `Mahalanobis_OOD`（`0.7145 / 0.6790`）。论文中应诚实定位于：**物理原像认证与认知不确定度互补**——前者主导不可辨识碰撞与部署态极端 OOD 拦截（`mat19` `71.85%`），后者主导分布内误差排序。
2. **网格补偿的覆盖率–拒识率固有权衡（Pareto Tradeoff）**：
   - 即便加密至 `45×105×35` 并引入方向误差 `DirP95`，`Compensated` 模式（保 `ID` 外含覆盖 `96.10%–97.30%`，但 `mat19` 空集率 `46.44% / 33.86%`）与 `StrictGate` 模式（保 `mat19` 空集率 `62.27%–69.36%`，但 `ID` 外含覆盖略低于 95% 为 `93.19%–93.62%`）之间仍存在不可消除的松弛权衡，需按安全场景优先级显式选型。
3. **全局刚度缩放下被动认证的理论边界**：
   - 在 `Fault_UniformScale30` 上，被动 `Unified_CPW` 与 `PR-CP`、`Deep_Ensembles_5x` 一样失效（拒识仅 `2.41%`，风险 `97.70%`），实证了被动触觉反演无法克服全局尺度不可辨识性，必须依赖额外物理可观测量（如本体压入深度 $\delta_z$）。
4. **离线与仿真验证适用边界**：
   - 3 通道精确碰撞与 16 通道 Boussinesq–Cerruti 故障/本体深度实验均在解析模型与物理仿真环境下完成；BioTac 实验为离线滑移数据集（`BioTac_slide_20_50`）评估。尚未开展真实机械臂闭环力控实时延迟、高速碰撞粘弹迟滞以及多点接触歧义下的硬件在环（HIL）验证。
