# 03 — 目标期刊蓝图、双轨图表映射与审稿防御清单（Paper Blueprint & Figures）

> **仓库内路径**：`docs/03_PAPER_BLUEPRINT_AND_FIGURES.md`  
> **目标期刊定位**：*IEEE Robotics and Automation Letters (RA-L)* / *IEEE Transactions on Robotics (T-RO)*（侧重触觉感知安全认证与机器人本体融合）或 *IEEE Transactions on Instrumentation and Measurement (TIM)*（侧重传感器非单射物理不确定度边界与认证计量）。  
> **双轨数据源**：严格取自 `runs/final_manuscript_frozen/`（**V1 冻结基线**）与 `runs/v2_working/v2_master_summary.{csv,json}`（**V2.2 R2 审计修复版，149 行，版本 `PhysCert_A_V2.2_R2Fixed`**）。  
> **完成状态说明**：本文档中的章节、图表与审稿答辩属于**论文撰写规划（Planned Manuscript Blueprint）**；所有底层实验数值均已存在于上述冻结 CSV/JSON，但论文正文 `.tex` 与投稿图表 PDF 尚未绘制/撰写。

---

## 1. 论文推荐章节大纲（适配 *IEEE RA-L / T-RO / TIM*）

1. **Abstract & I. Introduction**
   - 切入痛点：学习型触觉力解码器在非单射饱和碰撞、跨材质域偏移与全局刚度退化下的“静默失效”。
   - 理论与方法定位：揭示点残差物理保形基线（`PR-CP`）在非单射区的结构性漏报下界（$\ge \frac{1}{2}\operatorname{diam}(\mathcal{F})$）及纯被动阵列在全局刚度缩放下的不可辨识性；提出 fail-closed 三态集合原像认证框架 **`Unified_CPW` / `Unified_CPW_Proprio`**，融合自适应分支定界集合反演与按独立组拆分并做多重检验控制的群组级选择性保形风险控制（Cluster Bonferroni Selective CRC）。
   - 克制贡献清单：突出碰撞零误认证、16-ch BnB `7.4×–8.8×` 提速 / `28.3×–49.4×` 节点压缩与 `57.1%` 体积紧缩、同信息基线下的深度噪声/偏置与位置鲁棒性差异化优势，以及 BioTac 群组级 CRC 下揭露帧级 i.i.d. 乐观偏差与可行点（`3.03 N, delta=0.10`）`mat19` `67.54%` 物理拦截，并预先诚实界定适用边界与残余局限。
2. **II. Related Work**
   - Learned Tactile Force Decoding & Cross-Material Shift
   - Set Inversion via Interval Analysis (SIVIA) & Verified Numerical Enclosures
   - Selective Prediction, Conformal Risk Control & Cluster-Aware Calibration (`Standard_SCP`, `Deep Ensembles`, `Mahalanobis`, Cluster Bonferroni Selective CRC)
   - Physics-Consistency Monitors (`PR-CP`, 2026) — 强调“单点前向残差”与“集合级原像外包络”的本质代差。
3. **III. Physical Vulnerability & Impossibility Boundaries**
   - III-A 正向传感器模型、额定物理域 $\mathcal{X}_{\text{phys}}$ 与群组级选择性风险目标 $\Pr(\|\hat{x}-X\|>\epsilon_{\text{safe}} \mid A=1)\le\delta$（含零放行 `N/A` 规范与 `L2` vs `Linf` 范数契约）。
   - III-B **Theorem 1**：不可辨识原像直径下界 $\sup_{x\in\mathcal{F}}\|\hat{x}-x\|\ge\frac{1}{2}\operatorname{diam}(\mathcal{F})$ 与 `PR-CP` 单点残差漏报盲区。
   - III-C **Theorem 6**：局部象限退化（空间比破缺）与全局刚度缩放（空间比不变）的物理分离，及本体感觉深度 $\delta_z$（含扰动 $\Delta_z$）与接触位置误差 $\Delta_p$ 的破缺与放大条件。
4. **IV. PhysCert: Adaptive Branch-and-Bound & Cluster Selective CRC**
   - IV-A Fail-closed 三态门控（对 `r_cert_l2`/风险分/残差/尺度全路径 `NaN`/`Inf` 强制拒识，显式 `(tier, score)` 字典序，统一 `L2`/`Linf` 范数契约，3-ch V2 硬化入口 `exact_3ch_v2_certify` 阻断非有限/负阈值放行）。
   - IV-B 精确解析后端与 **Theorem 2 单元级连续外包络** $\varepsilon_i(B)=\frac{1}{2}\sum_d h_d \sup_{u\in B}|\partial_{x_d}g_i(u)|$、双线性精确盒像区间 $[Ac+b\pm |A|r]$、力盒×位置盒联合矩阵区间包络（`joint_stencil_enclosure`，R01）、浮点保守裕量 `FP_TOL=1e-9`（R06）、自适应分支定界显式四态输出（`PROVABLY_EMPTY` / `RESOLVED_FEASIBLE` / `BUDGET_UNRESOLVED` / `INVALID_INPUT`，Q01）及单元级深度区间相交。
   - IV-C 严格按独立 `group_id` 先拆 `Calib_Fit` / `Calib_Risk`（零复用全量校准容差与原像缓存，R02）、基于 `Calib_Fit` 固定 `K=20` 候选阈值网格的 Cluster Bonferroni CRC（R03/R04）及试次级 Block Bootstrap 评估纪律。
5. **V. Experimental Results（双轨 V1 + V2.2 交叉印证）**
   - V-A 基准一：3-ch 精确非单射饱和碰撞与 `PR-CP` 盲区，以及 BnB vs 均匀网格效率与 `budget_unresolved_rate` 诚实报告（**Fig. 1–2** + **Table I**）。
   - V-B 基准二：16-ch 40 组独立压头拆分（`15/10/10/5`，`G=10`）下的自适应 BnB 加速比、连续刚度缩放（0–40%）+ 同信息基线 + 深度噪声/偏置/失效 + 联合矩阵区间接触位置误差 $\Delta_p$ + `Calib_Fit` 主动探测（**Fig. 3** + **Table II**）。
   - V-C 基准三：真实商用 BioTac 20-ch 跨材质基准（部署态 `ID95` 拦截 + `45×105×35 DirP95` 网格 Pareto + R02 零泄漏 Cluster Bonferroni CRC 在严格档与可行档 `(3.03 N, delta=0.10)` 对比及 Trial Block Bootstrap 诚实分析，**Fig. 4** + **Table III**）。
6. **VI. Limitations, Failure Analysis & Conclusion**
   - 集中诚实讨论 5 大残余边界（BioTac `0.786 sigma` 展宽与 `G=75, K=20` 群组级 CRC 严格档全零塌缩；16-ch `G=10, K=20` 下被动 `Deep_Ensembles` 不可行、群组 Student-$t$ 近似边界与同信息基线在干净缩放下打平；位置误差 `dp=0.5 mm` 联合包络致体积膨胀 `78×` 与 0% 放行，且 `joint_stencil_enclosure` 仍以有限离散模板为准；微压入 `+0.15 mm` 差分信噪比天花板；BnB `budget_unresolved_rate` 报告及离线/仿真向在线 HIL 迁移路径）。

---

## 2. 四主图（Figures 1–4）与三主表（Tables 1–3）精确双轨映射（规划表）

| 编号 | 图/表主题与核心叙事 | 精确双轨 CSV 数据源与筛选条件 | 当前状态 |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | **框架总览 + 非单射碰撞与本体破缺机理图**：左侧对比 `PR-CP` 单点残差在 61-T 碰撞对的盲区与 `Unified_CPW` 集合原像外包络；右侧展示 fail-closed 三态门控、BnB 单元级深度相交、`joint_stencil_enclosure` 力×位置联合包络及四态反演输出 | 概念/算法图（引用 V1 `runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv` 61-T 碰撞对数值及 V2.2 `src/v2/physcert_v2.py` / `src/v2/bnb_set_inversion.py` 状态机） | 规划（待绘） |
| **Fig. 2** | **精确碰撞免疫与自适应分支定界效率对比（2 子图）**：(a) V1 3-ch 20k 各工况误认证数（`PR-CP` `2,911` vs `Unified_CPW` `0`）；(b) V2.2 16-ch & 3-ch 均匀网格 `31^3` vs `Adaptive_BnB` 的节点数（降 `28.3–49.4×`）、体积（降 `25.5–57.1%`）与耗时（16-ch 降 `7.4–8.8×`，`1.619–1.930 ms/f`）帕累托对比，附注 `budget_unresolved_rate` | **(a)** `runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv` (`benchmark=="Exact_3Ch_Collision"`)<br>**(b)** `runs/v2_working/v2_master_summary.csv` (`section=="1_BnB_vs_UniformGrid"`) | 数据冻结，待绘 |
| **Fig. 3** | **16 通道连续刚度缩放、同信息基线与扰动鲁棒性（3 子图）**：(a) 0–40% 连续缩放 + `Local_Delam` 下被动法 vs 同信息本体基线条件风险曲线（标注 `N/A` 100% 拦截区）；(b) 深度噪声/偏置/失效下 `DeepEns_Proprio`（`32.35–45.13%`）vs `PR-CP_Proprio`（`5.20–9.36%`）vs `Unified_CPW_Proprio_V2`（`3.29–5.47%`）；(c) 接触位置误差 `dp=0–2 mm` 下 `PR-CP_Proprio` 静默失效（`67.29–84.03%`）vs `Unified_CPW_Proprio_V2`（`joint_stencil_enclosure`，外含 `98.80%`、体积膨胀 `78×` 并安全拒识 `N/A`） | `runs/v2_working/v2_master_summary.csv`<br>筛选：`section in {"3_Elastic_StiffnessSweep_SameInfo", "4_Elastic_DepthPerturb", "5_Elastic_LatentPosition_p_R01"}`（补充子面板附 `6_Elastic_ActiveProbing_CalibFit`） | 数据冻结，待绘 |
| **Fig. 4** | **真实 BioTac 跨材质表现、Cluster CRC 与网格 Pareto 前沿（2 子图）**：(a) `ID_Test / OOD / mat19` Risk-Acceptance 曲线 + V1 `deploy_id95` 工作点 + V2.2 零泄漏 Cluster Bonferroni CRC 在 `(3.03 N, delta=0.10)` 下对比（`Unified_CPW_V2` 在 `mat19` 拦截 `67.54%` vs `Deep_Ensembles_5x` `12.04%` / `PR-CP` `0.00%`，附严格档全零不可行结论与 Trial Block Bootstrap 95% CI）；(b) 粗 `41^3` vs 加密 `45×105×35` `StrictGate / DirP95 / Lp99` 覆盖-拒识 Pareto 前沿 | **(a)** `runs/final_manuscript_frozen/final_table1_biotac.csv` + `runs/v2_working/v2_master_summary.csv` (`section=="2_BioTac_SelectiveCRC_R2"`)<br>**(b)** `runs/final_manuscript_frozen/final_table3_ablations.csv` (`ablation_section=="B_Grid_Lipschitz_Tradeoff"`) | 数据冻结，待绘 |
| **Table 1** | **Exact 3-Ch 碰撞（20k）+ BnB vs 均匀网格效率汇总表**（含 `budget_unresolved_rate`） | `runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv` 上半 + `runs/v2_working/v2_master_summary.csv` (`section=="1_BnB_vs_UniformGrid"`) | 数据冻结，待排版 |
| **Table 2** | **16-Ch 局部脱层 vs 连续全局缩放、同信息基线、深度/位置扰动（`joint_stencil_enclosure`）与 `Calib_Fit` 主动探测汇总表**（全部零放行风险严格写 `N/A`） | `runs/final_manuscript_frozen/final_table2_faults_and_collisions.csv` 下半（5 故障基准）+ `runs/v2_working/v2_master_summary.csv` (`sections 3–6`) | 数据冻结，待排版 |
| **Table 3** | **BioTac 20-Ch 主对照（Deploy `ID95` + V2.2 R02-Clean Cluster Bonferroni CRC 严格档/可行档 & Trial Block Bootstrap CI + 网格消融 `41^3` vs `45×105×35`）** | `runs/final_manuscript_frozen/final_table1_biotac.csv` & `final_table3_ablations.csv` + `runs/v2_working/v2_master_summary.csv` (`section=="2_BioTac_SelectiveCRC_R2"`) | 数据冻结，待排版 |

---

## 3. 审稿人高频质疑防御清单（6 大核心 Q&A）

1. **Q1（BioTac 严格 Cluster Bonferroni CRC 全零不可行与可行档对比）**：为什么在 BioTac 严格 `(eps=2.80 N, delta=0.05)` 与 `(eps=2.00 N, delta=0.10)` 下，全部 4 种选择性方法（连同 `Deep_Ensembles_5x`）放行率都跌至 `0.00%`（`N/A`）？
   - **防御口径**：这正是本项目在统计严谨性上的关键方法学发现。早期将 BioTac 同试次时间序列帧当作 i.i.d. 样本做 Clopper–Pearson 校准会产生严重乐观偏差（真实独立试次仅 `G=75` 且 `K=20` 网格搜索需 Bonferroni 校正 `gamma/20=0.0025`）。切换为零泄漏的试次级 Cluster Bonferroni CRC 后，`G=75` 个试次的有限样本集中度天然无法在 `delta=0.05` 下同时压住多重比较上界；而放宽至统计可行的 `(eps=3.03 N, delta=0.10)` 工作点后，`Deep_Ensembles_5x`（ID `99.95%` 放行）在极端异质材质 `mat19` 上仅拦截 `12.04%`（`PR-CP` `0.00%`、`Mahalanobis` `0.01%`），而 **`Unified_CPW_V2` 在保持 ID `96.47%` 放行与 `5.40%` 条件风险的同时，靠物理空集门控在 `mat19` 上截断了 `67.54%` 样本**。同时我们坦诚注明群组 Student-$t$ 检验属于渐近/高斯近似界（非精确无分布有限样本界），并在未来工作列出群组经验 Bernstein 替换项。
2. **Q2（同信息基线在干净缩放下打平，且被动 `Deep_Ensembles` 在 16-ch 不可行）**：一旦给 `PR-CP` 和 `Deep_Ensembles` 同样输入 $\delta_z$，它们在干净 `20–40%` 全局缩放下也能 100% 拦截，那么 `Unified_CPW_Proprio_V2` 的额外价值是什么？
   - **防御口径**：引入同信息基线是为了严格剥离“信息增益”与“算法增益”。实验表明：① 干净全局缩放破缺本质归功于本体观测量 $\delta_z$（验证了 Theorem 6 边界）；② `Unified_CPW_Proprio_V2` 的核心算法优势体现在**非理想传感鲁棒性与结构化几何包络**：在 `±0.15 mm` 深度偏置下，`Deep_Ensembles_Proprio`（19D 端到端强依赖 $\delta_z$）条件风险崩塌至 `32.35%–45.13%`，`PR-CP_Proprio` 为 `5.20%–9.36%`（放行 `17.1–17.3%`），而 `Unified_CPW_Proprio_V2` 放行更高（`24.3–27.4%`）且条件风险更低（`3.29%–5.47%`）；在 `dp=0.5 mm` 位置误差下，`PR-CP_Proprio` 发生 `67.29%` 静默失效，而 `Unified_CPW_Proprio_V2` 保持 `98.80%` 外含覆盖并安全拒识（`N/A`）。同时我们也诚实报告了 16-ch `Calib_Risk` 仅 `G=10` 组时被动 `Deep_Ensembles_5x` 因跨组误差方差大而在严格 `G=10, K=20` 群组界下不可行（`0.00%`）。
3. **Q3（接触位置不确定性 `joint_stencil_enclosure` 的数学范围与 78× 体积膨胀）**：`dp=0.5 mm` 就使原像体积膨胀 `78×`（`0.262 -> 20.33 N^3`）且放行归零，且位置界是严格解析上界还是离散模板包络？
   - **防御口径**：我们采用**联合力盒×位置盒矩阵区间包络**（`joint_stencil_enclosure`，R01），先在位置邻域 `5×5` 模板上构造每个矩阵元素 $A_{ij}$ 的区间 `[A_min, A_max]` 并叠加离散网格差分残差膨胀，再与任意力子盒 $[F_{\min}, F_{\max}]$ 做精确区间矩阵乘积（彻底消除了单点 `F_ref` 近似），在 `dp=0.5/1.0/2.0 mm` 下分别实现 `98.80% / 98.80% / 95.30%` 外含覆盖，而非静默漏报（`PR-CP_Proprio` 风险 `67.29%–84.03%`）。同时我们明确在字段与正文中将其标注为**模板化联合区间近似包络**（而非连续域闭式 Lipschitz 绝对上界）；`78×` 体积增长揭示的是 Boussinesq–Cerruti 弹性场对接触点定位高度敏感的物理本质，定量给出工程设计红线：要维持高放行安全认证，接触点定位须控制在亚毫米级（`< 0.5 mm`）或将 `(u, v)` 纳入联合 5D 状态估计/视触融合。
4. **Q4（BnB `budget_unresolved_rate` 较高意味着什么？）**：为何 3-ch（`100%`）与 16-ch（`69.2%–100%`）的 BnB `budget_unresolved_rate` 这么高，这是否意味着反演失败？
   - **防御口径**：绝非失败，而是**保守外包络的工程预算透明度**（Q01）。当活跃盒数触及 `max_active_boxes=256` 停止继续细分时，当前所有未被剪枝的活跃盒并集依然是精确可行原像 $\mathcal{F}$ 的**合法保守外包络**（因此 3-ch 外含覆盖仍为 `100.00%`、误认证 `0`；16-ch 仍达 `96.8%–98.2%`），只是其包络直径/体积比无限细分略宽一些。V2.2 显式引入四态码（`PROVABLY_EMPTY` / `RESOLVED_FEASIBLE` / `BUDGET_UNRESOLVED` / `INVALID_INPUT`）并报告 `budget_unresolved_rate`，确保下游控制器能严格区分“已证无解（硬物理拒识）”与“有可行解但受算力预算止步（保守放行或增算力复核）”。
5. **Q5（`+0.15 mm` 微压入主动探测收益有限）**：经 `Calib_Fit` 标定后，主动探测在 `EdgeSat` 上风险仅从 `26.67%` 微降至 `25.39%`、体积仅降 `0.5%`，为何保留？
   - **防御口径**：这是高价值的诚实阴性边界对照。纳入 `Calib_Fit` 保形标定后（中位 `Fz` 半宽 `3.458 N`），在保持 `ID` 外含覆盖 `94.0%`、体积温和压缩 `-8.0%`（`0.262 -> 0.241 N^3`）且 ID 风险从 `3.73%` 降至 `2.86%` 的同时，定量揭示了单步微行程（`+0.15 mm`）在 `0.05 V` 噪声差分放大（`sqrt(2)*0.05/0.15`）与近 `10 V` 限幅下的物理信噪比天花板，为后续大行程/多步平均主动探测提供明确工程阈值。
6. **Q6（离线/仿真验证与 3-ch Python BnB 耗时边界）**：如何回应尚未做真机闭环 HIL 实验以及 3-ch Python BnB（`2.153 ms/f`）慢于向量化 NumPy 网格（`0.939 ms/f`）？
   - **防御口径**：① 实验采用“解析精确真值 + 可控单因子弹性仿真 + 真实 BioTac 786,541 帧离线滑移”三层互补设计，坦诚将真机闭环力控延迟、冲击粘弹迟滞列为后续 HIL 阶段目标；② 3-ch BnB 节点数已较 `31^3` 减少 `33.1×`（`900.9` vs `29,791`），纯 Python 逐帧循环开销导致低维 3-ch 绝对耗时偏高，而在通道数更高的 16-ch 上纯 Python BnB 已反超 **`7.4×–8.8×`**（`1.619–1.930 ms/f`，已达 `~500–600 Hz` 级触觉频宽），未来改写为 C++/CUDA 批处理可在全维度释放计算红利。
