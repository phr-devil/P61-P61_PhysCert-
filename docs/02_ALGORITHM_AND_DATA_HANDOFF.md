# 02 — P61 双轨权威数据源与 R2 修复成果交接文档（V1 Frozen + V2.2 R2-Fixed）

> **仓库内路径**：`docs/02_ALGORITHM_AND_DATA_HANDOFF.md`（算法伪代码、代码映射与完整复现溯源见 `docs/ALGORITHM_AND_REPLICATION.md`）。  
> **代码仓库**：`https://github.com/phr-devil/P61-P61_PhysCert-` | **V1 冻结目录保护**：`runs/final_manuscript_frozen/` 100% 未修改（本地 `14/14`、纯净导出 `9/9` SHA-256 通过）。

---

## 1. 双轨权威数据源字典（R09 严格对齐，零未披露数值失配）

| 轨道 | 仓库相对路径 | 规模与状态 | SHA-256 |
| :--- | :--- | :--- | :--- |
| **V1 历史冻结基线（不可动）** | `runs/final_manuscript_frozen/final_table1_biotac.csv` | 75 行（BioTac 5 方法 × 3 切片 × 曲线 + `deploy_id95`） | `75b9781a...ed77a125` |
| **V1 历史冻结基线（不可动）** | `runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv` | 48 行（Exact 3-ch 20k + 16-ch 5 故障） | `2b10b25e...8535ece` |
| **V1 历史冻结基线（不可动）** | `runs/final_manuscript_frozen/final_table3_ablations.csv` | 42 行（2×2 + 粗 `41^3` vs 加密 `45×105×35` + 三轴消融） | `a14f7dbd...a22783` |
| **V1 历史冻结基线（不可动）** | `runs/final_manuscript_frozen/meta_4a_refined.json` | 加密网格 `45×105×35` 元数据与 `q_hat_scp=3.0300 N` | `7712d433...50b6c980e88e` |
| **V2.2 R2 修复主表** | `runs/v2_working/v2_master_summary.csv` | **149 行**（覆盖全部 6 大 V2.2 板块，含 `enclosure_or_calib_mode` 与 `budget_unresolved_rate`） | `3943a596...88d95ba` |
| **V2.2 R2 修复元数据** | `runs/v2_working/v2_master_summary.json` | 118 行（含 R2 修复项列表、V1 14/14 校验记录、主动探测 `Calib_Fit` 统计量） | — |

---

## 2. R01–R08 & Q01 代码与校准缺陷修复核验清单（14/14 单测通过）

| 缺陷编号 | 根因诊断 | R2 修复实现（`src/v2/`） | 独立核验 |
| :--- | :--- | :--- | :--- |
| **R01** | 位置误差用单点 `F_ref` + 9 点 × `1.15` 冒充严格上界 | `src/v2/physcert_v2.py::bilinear_joint_box_output_bounds` + `src/v2/study_v2_benchmarks.py::compute_position_matrix_bounds`（$5\times 5$ 模板 + 有限差分膨胀，联合力盒 × 位置矩阵区间传播，显式标注 `joint_stencil_enclosure`） | `test_9_r01` PASS（500/500 联合抽样全包覆） |
| **R02** | BioTac 复用全量 150 组校准的 `r_cert`/`q_scp` 导致 `Calib_Risk` 泄漏 | 先按 `group_id` 切分 `Calib_Fit (75)` / `Calib_Risk (75)`，仅用 `Calib_Fit` 拟合 `delta_cal_fit`、`q_scp_fit`（`2.804 N`）、重算 GPU 原像并生成候选网格 | `src/v2/study_v2_benchmarks.py` 断言零组重叠 |
| **R03/R04** | 帧级 i.i.d. 二项 UCB 低估组内相关方差 + 全切点扫描未做多重检验校正 | `src/v2/selective_crc.py::calibrate_selective_crc(..., mode="cluster_bonferroni")`：固定 $K=20$ Fit-only 候选网格 + Bonferroni $\gamma/K$ + 独立组 $d_g = k_g - \delta n_g$ 单侧群组 t-UCB（BioTac `G=75`；16-ch 扩为 `15/10/10/5` 压头使 `G=10`） | `test_12_r03_r04` PASS |
| **R06** | 零容差边界误剪；`r_cert_l2` 未做 `NaN`/`Inf` 拒识且 `L2` 模式误用 `Linf` 半径 | 统一 `FP_TOL=1e-9` 浮点安全垫；`UnifiedCPWV2` 校验 `r_cert_linf` 与 `r_cert_l2` 有限性并严格按 `norm_type` 绑定计分轴 | `test_10_r06` PASS |
| **Q01** | BnB 达节点/深度预算停止时未与收敛可行解区分 | `src/v2/bnb_set_inversion.py` 增加显式 `inv_status`（`PROVABLY_EMPTY` / `RESOLVED_FEASIBLE` / `BUDGET_UNRESOLVED` / `INVALID_INPUT`）并统计 `budget_unresolved_rate` | `test_11_q01` PASS |
| **R07** | 遗留 `src/cpw_exact_3ch.py` 遇 `tau_safe=NaN` 默认放行 `CERTIFIED` | 保留冻结 `src/cpw_exact_3ch.py` 不动（保 V1 SHA-256），在 `src/v2/physcert_v2.py` 新增 `exact_3ch_v2_certify` 强制非有限/负 `tau_safe` 与 `NaN` 观测返回 `ABSTAIN_OOD_PHYSICS` | `test_13_r07` PASS |
| **R08** | V2 验证器的 V1 守卫在文件全缺时跳过检查并报 `0 verified PASS` | `src/v2/physcert_v2.py::verify_v1_baseline_strict` 强制检查全部 9 个必选在库 V1 文件存在且哈希一致，缺失即报错失败 | `test_14_r08` PASS |

---

## 3. V2.2 重算核心指标汇总（与 `runs/v2_working/v2_master_summary.csv` / `README.md` 100% 一致）

### 3.1 自适应 BnB vs 补偿均匀网格（`section == 1_BnB_vs_UniformGrid`）
| 基准 | 求解器 | 外含覆盖 | 预算未决率 | $L_2$ 直径 (N) | 盒体积 ($\text{N}^3$) | 节点数 | 耗时 | 放行率 | 条件风险 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Exact_3Ch_N1000` | `Exact_Analytical_3Ch_V2` | 100.00% | 0.0% | 4.646 | 1.464 | 1.0 | 0.0003 ms | 44.30% | 0.00% |
| `Exact_3Ch_N1000` | `Uniform_Grid_31x31x31` | 100.00% | 0.0% | 5.224 | 6.724 | 29,791.0 | 0.939 ms | 41.60% | 0.00% |
| `Exact_3Ch_N1000` | **`Adaptive_BnB_V2`** | **100.00%** | 100.0% | **4.839** | **5.010** (-25.5%) | **900.9** (**33.1× 少**) | 2.153 ms | **44.30%** | **0.00%** |
| `Elastic_16Ch_ID_N300` | `Uniform_Grid_31x31x31_Comp` | 97.33% | 0.0% | 1.700 | 0.590 | 29,791.0 | 14.270 ms | 98.00% | 6.80% |
| `Elastic_16Ch_ID_N300` | **`Adaptive_BnB_16Ch_Passive`** | **98.00%** | 100.0% | **1.388** | **0.437** (-25.9%) | **602.9** (**49.4× 少**) | **1.619 ms** (**8.8× 快**) | 98.00% | 6.46% |
| `Elastic_16Ch_ID_N300` | **`Adaptive_BnB_16Ch_Proprio`** | **97.33%** | 71.0% | **1.218** | **0.253** (-57.1%) | **1,052.9** (**28.3× 少**) | **1.930 ms** (**7.4× 快**) | 97.33% | 6.51% |

### 3.2 BioTac R02-Clean 群组 Bonferroni Selective CRC（`G=75, K=20`, `section == 2_BioTac_SelectiveCRC_R2`）
- **严格预算（`eps=2.80 N, d=0.05` 及 `eps=2.00 N, d=0.10`）**：`Standard_SCP` `ID` 风险 `6.61% [5.34%, 8.11%]` / `14.46% [12.58%, 16.65%]`；**全部 4 种选择性方法（含 `Deep_Ensembles_5x`、`Mahalanobis_OOD`、`PR-CP`、`Unified_CPW_V2`）均无法通过群组 Bonferroni 上界检验（`Acc = 0.00%, Risk = N/A`）**，实证帧级 i.i.d. 校准在时间相关滑移试次上偏乐观。
- **可行预算（`eps=3.03 N, d=0.10`）**：
  - `Deep_Ensembles_5x`：`ID` `Acc=99.95%, Risk=5.27% [4.12%, 6.68%]` | `mat19` `Acc=87.96%`（仅拦截 `12.04%`），`Risk=74.58%`；
  - `Mahalanobis_OOD`：`ID` `Acc=100.00%, Risk=5.43%` | `mat19` `Acc=99.99%`（拦截 `0.01%`），`Risk=77.82%`；
  - `PR-CP`：`ID` `Acc=100.00%, Risk=5.43%` | `mat19` `Acc=100.00%`（拦截 `0.00%`），`Risk=77.82%`；
  - **`Unified_CPW_V2`**：`ID` **`Acc=96.47%, Risk=5.40% [4.21%, 6.86%]`** | `mat19` **`Acc=32.46%`（空集硬门控自动拦截 `67.54%`）**，`Risk=70.86% [68.77%, 72.66%]`！

### 3.3 16-ch 连续缩放、同信息基线、深度扰动、R01 联合位置区间与主动探测（`sections 3–6`, `G=10, K=20`, `eps=0.30 N L2, d=0.05`）
| 维度 | 场景 | `PR-CP` (被动) | `Unified_CPW_V2` (被动) | `Deep_Ensembles_Proprio` | `PR-CP_Proprio` | **`Unified_CPW_Proprio_V2`** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **正常态** | `ID_Nominal_0pct` | 90.7% / R 3.64% | 88.9% / R 3.37% | 66.5% / R 5.41% | 90.6% / R 3.97% | **88.5% / R 3.73%** (Outer 96.8%, Unres 69.2%) |
| **连续缩放** | `UniformScale_10pct` | 89.4% / R 50.78% | 90.8% / R 49.12% | 6.8% / R 10.29% | 6.6% / R 6.06% | **8.8% / R 5.68%** |
| **连续缩放** | `UniformScale_20/30/40%` | 89–90% / R 90–100% | 94–96% / R 90–100% | 0.1–0.0% / 100%–N/A | **0.0% / N/A** | **0.0% / N/A** (`0.10–0.29 ms/f`) |
| **局部脱层** | `Local_Delam_Quad` | 22.8% / R 79.39% | 32.3% / R 82.66% | 5.8% / R 48.28% | 6.4% / R 45.31% | 10.0% / R 57.00% |
| **深度噪声** | `ID_Noise_0.15mm` | — | — | 33.1% / R 11.48% | 49.1% / R 5.09% | **50.9% / R 4.32%** |
| **深度偏置** | `ID_Bias_+0.15 / -0.15mm` | — | — | 13.6% / 32.35% ; 11.3% / **45.13%** | 17.3% / 5.20% ; 17.1% / 9.36% | **27.4% / 5.47% ; 24.3% / 3.29%** |
| **深度失效** | `ID_NaN_20pct` / `StuckZero` | — | — | 54.0% (5.93%) / 0% (N/A) | 73.0% (3.97%) / 0% (N/A) | **71.0% (3.66%) / 0.0% (N/A)** |
| **位置 R01** | `ID_dp_0.5mm` / `1.0mm` | — | 0.0% / N/A (Outer 100%) | — | 48.0% / **67.29%** ; 23.8% / **84.03%** | **0.0% / N/A** (Outer **98.8%**, Vol 20.33 / 23.61 $\text{N}^3$) |
| **主动探测** | `ID` / `EdgeSat` (`Before->After`) | — | — | — | — | ID `88.5%->84.0%`, R `3.73%->2.86%`, Outer `96.8%->94.0%`, Vol `-8.0%`; EdgeSat R `26.67%->25.39%`, Vol `-0.5%` |

*(注：在 `G=10, K=20` 群组 Bonferroni CRC 下，被动 `Deep_Ensembles_5x` 无法在 `Calib_Risk` 通过 `UCB <= 5%` 检验，故全切片呈现 `Acc = 0.00%, Risk = N/A`；此现象如实保留。)*
