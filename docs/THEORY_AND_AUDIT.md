# P61 科研概览、数学理论体系与定理-主张审计报告（Theory & Claim Audit）

> **文档定位**：面向陌生合作者及其 AI 的完整科研概览与数学理论权威说明，严格遵循 `theorem-and-claim-audit` 审计原则——区分**已严格证明的定理/代数推导**、**依赖附加假设或近似的构造**、**启发式/模板包络**与**缺失证明/新推导建议**，绝不将数值估计或近似界冒充为无分布/解析绝对证明。  
> **版本基准**：覆盖 **V1 历史冻结基线**（`runs/final_manuscript_frozen/`）与 **V2.2 现行修复版**（`PhysCert_A_V2.2_R2Fixed`，`src/v2/` + `runs/v2_working/v2_master_summary.{csv,json}`）。

---

## 1. 科研概览（Research Overview）

### 1.1 研究问题与动机
学习型触觉力解码器 $\hat{x} = f_\theta(y)$（将多通道触觉信号 $y \in \mathbb{R}^m$ 映射为三维接触力 $x = (F_x, F_y, F_z) \in \mathbb{R}^3$）在机器人抓握与灵巧操作中面临三类**静默失效（silent failure）**：
1. **非单射饱和碰撞（Non-Injective Saturation Collisions）**：当传感器进入法向/切向限幅饱和区或存在通道串扰与参数不确定性时，截然不同的真实外力 $x_0 \neq x_1$ 可产生完全相同的观测 $y$。基于单点前向一致性残差的监控器（如 `PR-CP`）在预测落于任一原像分支（$\hat{x} \approx x_0$）时残差接近于零，从而高置信度误放行。
2. **跨材质域偏移（Cross-Material Domain Shift）**：在未见柔顺/多孔材质（如 BioTac `mat19` 泡沫）上，常规顺应性保形预测（`Standard_SCP`）名义 95% 覆盖率会崩塌至 `22.18%`。
3. **尺度不变全局刚度退化（Scale-Invariant Global Stiffness Degradation）**：若弹性体整体刚度均匀退化 $E' = \alpha E_0$（$\alpha \in (0,1)$），被动多阵列应力场满足 $g(x; \alpha E_0) = g(\alpha x; E_0)$，纯被动阵列与解码器在数学上无法区分真实力 $x$ 与缩放力 $\alpha x$，必须引入辅助物理观测量（如本体感觉压入深度 $\delta_z$）方能打破对称性。

### 1.2 技术路线与核心创新
本项目提出 fail-closed 三态集合原像认证框架 **`Unified_CPW` / `Unified_CPW_Proprio`**（V2.2 硬化实现 `Unified_CPW_V2` / `Unified_CPW_Proprio_V2`）：
- **从“单点残差”升级为“集合级物理原像外包络”**：不再只检查预测点 $\hat{x}$ 是否解释观测 $y$，而是反演标定可行物理原像集 $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$，利用其最坏认证半径 $R_{\text{cert}}(\hat{x}, \mathcal{F})$ 直接量化非单射歧义度，并用空集硬门控（$\mathcal{F}_{\text{phys}} = \emptyset$）拦截不可解释的物理违例。
- **高效自适应集合反演（V2.2）**：针对 3-ch 非线性饱和模型提供精确解析区间后端与自适应分支定界（BnB）后端；针对 16-ch 双线性弹性阵列提供单元级深度区间相交、固定位置精确双线性盒像包络、以及位置不确定下的力盒×位置盒联合矩阵区间模板包络（`joint_stencil_enclosure`），并引入显式四态终止码（`PROVABLY_EMPTY` / `RESOLVED_FEASIBLE` / `BUDGET_UNRESOLVED` / `INVALID_INPUT`）。
- **零泄漏群组级选择性风险控制（R02–R04）**：按独立试次/压头（`group_id`）先拆分 `Calib_Fit` 与 `Calib_Risk`，所有容差、原像缓存、归一化尺度与固定 $K=20$ 候选阈值网格仅在 `Calib_Fit` 上拟合，并在 `Calib_Risk` 上执行群组 Bonferroni Selective CRC 与试次级 Block Bootstrap 95% CI 评估。

### 1.3 与近邻工作的本质区别
| 近邻研究方向 | 代表方法 | 核心机制 | 与 P61 (`PhysCert`) 的本质区别 |
| :--- | :--- | :--- | :--- |
| **经典区间集合反演（SIVIA）** | Jaulin & Walter (1993) *Set Inversion Via Interval Analysis* | 递归二分搜索盒，输出内集 $\mathbb{S}_{\text{in}}$ 与外集 $\mathbb{S}_{\text{out}}$ | P61 并非纯几何集合刻画，而是将**标定统计容差 $\Delta_{\text{cal}}$**、**本体感觉物理约束 $\mathcal{C}_{\text{aux}}$**、**最坏外包络半径 $R_{\text{cert}}$** 与**多轴选择性风险校准**统一为三态 fail-closed 认证门控；针对只需包围盒极值而非全内集的需求，BnB 仅优先细分外边界活跃盒并显式输出 `BUDGET_UNRESOLVED` 状态以保外含覆盖。 |
| **单点物理残差监控（PR-CP）** | Physics-Residual Conformal Prediction (2026 概念基线) | 计算预测点前向残差 $s_{\text{PR}} = \|y - g(\hat{x})\|$ 并做保形阈值判断 | `PR-CP` 只检测“预测是否与观测一致”（单点），在非单射碰撞区存在 $\ge \frac{1}{2}\operatorname{diam}(\mathcal{F})$ 的结构性漏报盲区；P61 的 Axis 1 计算**整个可行原像集**的最坏误差半径，并将 `PR-CP` 作为 Axis 2 严格包含在框架内。 |
| **选择性预测与保形风险控制** | Geifman & El-Yaniv (2017); Angelopoulos et al. (2022/2024) *Conformal Risk Control* | 在 i.i.d. 校准集上调控风险期望或选择性风险 | 传统方法依赖认知不确定度（如 Deep Ensembles）或 i.i.d. 帧假设；P61 结合**物理空集硬否决**与**按独立试次/压头分组的 Cluster Bonferroni 校准**，并在 BioTac 上实证揭露帧级 i.i.d. 校准在时间相关滑移轨迹上的严重乐观偏差。 |

### 1.4 实际可防御贡献（经审计缩窄后的最强结论）
1. **碰撞零误认证**：在 3-ch 饱和解析基准（$N=20{,}000$ 与 $N=1{,}000$）上，`Unified_CPW` 与 `Adaptive_BnB_V2` 实现 `100.00%` 外含覆盖与 `0` 误认证（对比 `PR-CP` 2,911 误认证）。
2. **高维通道 BnB 工程提速与紧缩**：在 16-ch 弹性阵列上，自适应 BnB 相比 $31^3$ 补偿均匀网格减少 `28.3×–49.4×` 节点评估、提速 `7.4×–8.8×`（`1.619–1.930 ms/f`）、并将外包络盒体积缩减 `25.9%–57.1%`（同时诚实披露 `budget_unresolved_rate`）。
3. **极端跨材质物理硬拦截**：在 BioTac R02 零泄漏群组 Bonferroni CRC 可行点 `(3.03 N, delta=0.10)` 下，`Unified_CPW_V2` 在保持 ID `96.47%` 放行与 `5.40%` 条件风险的同时，靠物理空集门控在 `mat19` 上拦截 `67.54%`（对比 `Deep_Ensembles_5x` `12.04%`、`Mahalanobis` `0.01%`、`PR-CP` `0.00%`）；同时诚实指出认知集成在 ID 内部排序占优、双方定位互补。
4. **同信息基线下的非理想传感安全优势**：在 16-ch 干净全局缩放（20–40%）上，所有接入 $\delta_z$ 的同信息基线均达成 `100%` 拦截（验证 Theorem 6 归因于物理观测量 $\delta_z$）；而 `Unified_CPW_Proprio_V2` 在深度偏置（`±0.15 mm` 风险 `3.29%–5.47%` vs `DeepEns_Proprio` `32.35%–45.13%`）与未知接触位置（`dp=0.5 mm` 保持 `98.80%` 外含覆盖并拒识 `N/A`，避免 `PR-CP_Proprio` `67.29%` 静默失效）上展现出显著结构化鲁棒优势。

---

## 2. 完整符号表与物理单位（Notation & Units）

| 符号 | 维度/域 | 物理单位 | 定义与代码对应 |
| :--- | :--- | :--- | :--- |
| $x = (F_x, F_y, F_z)$ 或 $(F_n, F_{t1}, F_{t2})$ | $\mathcal{X}_{\text{phys}} \subset \mathbb{R}^3$ | $\text{N}$ | 真实三维接触力；额定物理域由 `PhysicalDomainConfig` 显式声明（3-ch: $[0,12]\times[-7.2,7.2]^2$；16-ch: $[-3.5,3.5]^2\times[0,6]$；BioTac: $[-6,6]\times[-22,10]\times[0,8]$） |
| $y$ | $\mathbb{R}^m$ | 3-ch: 无量纲/N 等效；16-ch: $\text{V}$；BioTac: 标准化无量纲 | 触觉观测向量（$m \in \{3, 16, 20\}$；BioTac 原始 44 通道中取 20 准静态通道 `pdc` + `ele1..ele19`） |
| $\hat{x} = f_\theta(y)$ | $\mathbb{R}^3$ | $\text{N}$ | 学习型逆解码器点预测 |
| $p = (u, v)$ | $[-4.5, 4.5]^2$ | $\text{mm}$ | 16-ch 阵列表面接触位置，位置不确定半宽为 $\Delta_p$（$\text{mm}$） |
| $\delta_z, \Delta_z$ | $\mathbb{R}_{>0}, \mathbb{R}_{\ge 0}$ | $\text{mm}$ | 本体感觉压入深度观测及其扰动/噪声/偏置裕量 |
| $k_{\min}, k_{\max}$ | $\mathbb{R}_{>0}$ | $\text{N/mm}$ | 在 `Calib_Fit` 上标定的有效法向刚度带（$F_z / \delta_z \in [k_{\min}, k_{\max}]$，16-ch 标称 $k_0 = 2.0\text{ N/mm}$） |
| $\Delta_{\text{cal}} \in \mathbb{R}_{\ge 0}^m$ | $\mathbb{R}^m$ | 同 $y$ | 在 `Calib_Fit` 上拟合的逐通道物理残差容差（如 95% 分位） |
| $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$ | $\subseteq \mathcal{X}_{\text{phys}}$ | $\text{N}$ | 标定可行物理原像集 |
| $R_{\text{cert}, p}$ | $[0, +\infty]$ | $\text{N}$ | 预测 $\hat{x}$ 到可行原像外包络盒 $[x_{\min}, x_{\max}]$ 的最坏 $L_p$ 距离（$p \in \{2, \infty\}$） |
| $\epsilon_{\text{safe}}, \delta, \gamma$ | $\mathbb{R}_{>0}, (0,1), (0,1)$ | $\text{N}$, 无量纲 | 安全误差预算、目标条件风险上限、校准置信显著性水平（默认 $\gamma=0.05$） |
| $A \in \{0, 1\}$ | $\{0, 1\}$ | 无量纲 | 选择性认证放行指示（$A=1 \iff \text{status} = \texttt{CERTIFIED}$） |
| $\texttt{FP\_TOL}$ | $10^{-9}$ | 对应量纲 | 浮点保守安全垫，防止区间边界因浮点舍入发生误剪枝（`physcert_v2.py:40`） |

---

## 3. 核心定义、定理、证明与逐条审计（`theorem-and-claim-audit`）

### 3.1 Definition 1 — 可行物理原像集与最坏认证半径
给定正向物理模型/代理 $g(x; p, \psi)$、逐通道容差 $\Delta_{\text{cal}}$ 及辅助物理约束集合 $\mathcal{C}_{\text{aux}}$（例如本体深度带或摩擦锥约束），定义标定可行物理原像集：
$$\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}}) \triangleq \left\{ x \in \mathcal{X}_{\text{phys}} \cap \mathcal{C}_{\text{aux}} \;\middle|\; \exists\, (p, \psi) \in \mathcal{U}(p_{\text{obs}}, \psi_0),\;\; |y_c - g_c(x; p, \psi)| \le \Delta_{\text{cal}, c},\;\forall c=1,\dots,m \right\}.$$
对包含 $\mathcal{F}_{\text{phys}}$ 的轴对齐外包络盒 $B_{\text{env}} = [x_{\min}, x_{\max}] \supseteq \mathcal{F}_{\text{phys}}$，定义最坏认证半径：
$$d_j = \max\!\big(|\hat{x}_j - x_{\min, j}|,\, |x_{\max, j} - \hat{x}_j|\big),\quad j \in \{1,2,3\},$$
$$R_{\text{cert},\infty}(\hat{x}, B_{\text{env}}) = \max_{j \in \{1,2,3\}} d_j, \qquad R_{\text{cert},2}(\hat{x}, B_{\text{env}}) = \sqrt{\sum_{j=1}^3 d_j^2}.$$

> **审计注记**：由于盒的 $L_p$ 极值必在顶点处取得，对任意 $x \in B_{\text{env}}$ 恒有 $\|\hat{x} - x\|_\infty \le R_{\text{cert},\infty}$ 且 $\|\hat{x} - x\|_2 \le R_{\text{cert},2}$（`physcert_v2.py::compute_box_worst_radii`, L237–L263）。若 $B_{\text{env}}$ 并非紧原像而是外包络盒，该半径为**保守上界**。

---

### 3.2 Theorem 1 — 非单射原像不可辨识误差下界与 `PR-CP` 盲区

- **目标主张**：对任意可测观测 $y$ 及其非空真实可行原像集 $\mathcal{F} = \mathcal{F}_{\text{phys}}(y)$，**任意**仅以 $y$ 为输入的点解码器 $\hat{x} = f_\theta(y)$ 均满足：
  $$\sup_{x \in \mathcal{F}} \|\hat{x} - x\| \;\ge\; \frac{1}{2}\operatorname{diam}(\mathcal{F}) \triangleq \frac{1}{2}\sup_{x_0, x_1 \in \mathcal{F}} \|x_0 - x_1\|.$$
  特别地，若存在碰撞对 $x_0, x_1 \in \mathcal{F}$ 满足 $\|x_0 - x_1\| > 2\epsilon_{\text{safe}}$ 且 $g(x_0) = g(x_1) = y$，则当解码器输出 $\hat{x} = x_0$ 时，点前向残差监控器 `PR-CP` 的残差 $s_{\text{PR}} = \|y - g(\hat{x})\| = 0 \le q_{\text{PR}}$ 必然误放行，而真实状态若为 $x_1$ 则 $\|\hat{x} - x_1\| > 2\epsilon_{\text{safe}} > \epsilon_{\text{safe}}$ 构成静默失效。

- **显式假设**：$\|\cdot\|$ 为 $\mathbb{R}^3$ 上任意范数；$\mathcal{F}$ 非空；解码器无法区分产生相同观测分布的同原像状态 $x_0, x_1 \in \mathcal{F}$。
- **隐含假设**：碰撞下界针对**最坏情况（adversarial/minimax）**误差而非分布平均误差；在随机环境中，若先验分布几乎将全部质量集中在 $x_0$ 附近，则平均风险可能较低，但最坏安全认证无法成立。
- **证明核查（逐行有效）**：
  1. 对任意 $x_0, x_1 \in \mathcal{F}$，由范数三角不等式与对称性：
     $$\|x_0 - x_1\| \le \|x_0 - \hat{x}\| + \|\hat{x} - x_1\| \le 2 \sup_{x \in \mathcal{F}} \|\hat{x} - x\|.$$ *(Valid — 仅需范数公理)*
  2. 对左侧关于 $x_0, x_1 \in \mathcal{F}$ 取上确界，即得 $\operatorname{diam}(\mathcal{F}) \le 2\sup_{x \in \mathcal{F}}\|\hat{x} - x\|$。 *(Valid)*
  3. 对 `PR-CP` 盲区：令 $\hat{x}=x_0$ 且 $g(x_0)=g(x_1)=y$，则 $s_{\text{PR}} = \|y - g(x_0)\| = 0$；对任意阈值 $q_{\text{PR}} \ge 0$，`PR-CP` 均判为物理一致并放行。 *(Valid)*
- **反例/边界**：若传感器在 $\mathcal{X}_{\text{phys}}$ 上全局单射且噪声 $\delta \to 0$，则 $\operatorname{diam}(\mathcal{F}) \to 0$，盲区消失。
- **审计结论**：**Accept as stated**（严格成立，且由 V1 20k 碰撞基准中 `PR-CP` 2,911 误认证 vs `Unified_CPW` 0 误认证实证支撑）。

---

### 3.3 Exact 3-Channel 解析区间包络与摩擦锥 Cauchy–Schwarz 收紧（`src/cpw_exact_3ch.py` + `exact_3ch_v2_certify`）

- **正向模型与假设**：
  $$y_1 = \min(S_n,\, \alpha F_n + \beta_1 F_{t1} + \beta_2 F_{t2}) + \varepsilon_1, \qquad y_{1+j} = \operatorname{clip}_{[-S_t, S_t]}(\kappa_j F_{tj}) + \varepsilon_{1+j}\;\;(j=1,2),$$
  假设 $F_n \ge 0$、库仑摩擦锥 $\sqrt{F_{t1}^2 + F_{t2}^2} \le \mu F_n$、有界观测噪声 $\|\varepsilon\|_\infty \le \delta$、有界标定参数 $\alpha \in [\alpha_{\min},\alpha_{\max}]$（$\alpha_{\min}>0$）、$|\beta_j|\le \beta_{\max}$、$\kappa_j \in [\kappa_{\min},\kappa_{\max}]$（$\kappa_{\min}>0$）。默认基准参数：$S_n=5.0, S_t=3.0, \alpha \in [0.95,1.05], \beta_{\max}=0.08, \kappa \in [0.95,1.05], \mu=0.60, \delta=0.05$。
- **逐行推导与审计**：
  1. **切向分段精确反演**（`cpw_exact_3ch.py:75-102`）：记 $z_j = \operatorname{clip}_{[-S_t,S_t]}(\kappa_j F_{tj}) \in [y_{1+j}-\delta, y_{1+j}+\delta]$。当 $y_{1+j}-\delta \le -S_t$ 时下界不可辨识为 $-\infty$，当 $y_{1+j}+\delta \ge S_t$ 时上界不可辨识为 $+\infty$。因 $\kappa_j \in [\kappa_{\min},\kappa_{\max}] \subset \mathbb{R}_{>0}$，按符号分段除以 $\kappa_{\min}$ 或 $\kappa_{\max}$ 得到精确区间 $[F_{tj,\min}, F_{tj,\max}]$ 及最小/最大幅值 $m_{tj}, M_{tj}$。 *(Valid)*
  2. **法向力下界**（L162–L171）：由摩擦锥得 $F_n \ge L_{\text{fric}} = \sqrt{m_{t1}^2 + m_{t2}^2}/\mu$。由串扰与 Cauchy–Schwarz 不等式：
     $$|\beta_1 F_{t1} + \beta_2 F_{t2}| \le \beta_{\max}(|F_{t1}| + |F_{t2}|) \le \beta_{\max}\sqrt{2}\sqrt{F_{t1}^2 + F_{t2}^2} \le \sqrt{2}\beta_{\max}\mu F_n.$$
     无论法向通道是否饱和，恒有 $y_1 - \delta \le \min(S_n, \alpha F_n + \beta_1 F_{t1} + \beta_2 F_{t2}) \le \alpha F_n + \beta_1 F_{t1} + \beta_2 F_{t2}$，从而：
     - 当 $M_{t1}, M_{t2}$ 均有限时：$F_n \ge L_{\text{box,fin}} = (y_1 - \delta - \beta_{\max}(M_{t1}+M_{t2}))/\alpha_{\max}$；
     - 一般情形（含切向饱和）：$y_1 - \delta \le (\alpha_{\max} + \sqrt{2}\beta_{\max}\mu)F_n \implies F_n \ge L_{\text{box,cone}} = (y_1 - \delta)/(\alpha_{\max} + \sqrt{2}\beta_{\max}\mu)$。
     取 $F_{n,\min} = \max(0, L_{\text{fric}}, L_{\text{box}})$。 *(Valid)*
  3. **法向力上界与饱和判定**（L173–L184）：若 $y_1 + \delta \ge S_n$，饱和状态可能发生，故 $F_{n,\max} = +\infty$。若 $y_1 + \delta < S_n$，则必然未饱和，$y_1 + \delta \ge \alpha F_n + \beta_1 F_{t1} + \beta_2 F_{t2} \ge (\alpha_{\min} - \sqrt{2}\beta_{\max}\mu)F_n$；只要 $\alpha_{\min} > \sqrt{2}\beta_{\max}\mu$（默认 $0.95 > 0.0679$），即得 $F_n \le \min(U_{\text{box}}, U_{\text{cone}})$，其中 $U_{\text{cone}} = (y_1+\delta)/(\alpha_{\min}-\sqrt{2}\beta_{\max}\mu)$。再回代摩擦锥 $[-\mu F_{n,\max}, +\mu F_{n,\max}]$ 收紧切向区间。 *(Valid)*
- **已知缺陷与版本区分（R07 审计）**：
  - V1 冻结文件 `src/cpw_exact_3ch.py:225` 在 `tau_safe = NaN` 时因 `r_cert > NaN` 为 `False` 而默认放行（保留原样仅以维护 V1 SHA-256）。
  - V2.2 现行入口 `src/v2/physcert_v2.py::exact_3ch_v2_certify`（L149–L234）彻底修复该缺陷：默认全拒识，对非有限/负 `tau_safe` 与非有限观测强制 `ABSTAIN_OOD_PHYSICS`，并引入 `FP_TOL=1e-9` 防止边界浮点误剪。
- **域边界区分**：解析入口 `exact_3ch_v2_certify` 工作于无界物理锥 $\mathbb{R}_{\ge 0}\times\mathbb{R}^2$（饱和轴上界为 $+\infty$）；BnB 入口 `Exact3ChBnBInverter` 工作于额定载荷盒 `DOMAIN_3CH`（$[0,12]\times[-7.2,7.2]^2$）。
- **审计结论**：**Accept as stated**（对满足有界噪声与参数盒假设的 3-ch 模型严格成立，测试 100% 覆盖、0 误认证）。

---

### 3.4 Theorem 2 — 单元级连续外包络、双线性精确盒像与 BnB 声音剪枝

#### (A) 一般 $C^1$/Lipschitz 正向映射的单元级补偿
- **目标主张**：对任意离散超矩形单元 $B = [l, u] \subset \mathcal{X}_{\text{phys}}$（中心 $c = \frac{l+u}{2}$，边长 $h = u - l$），若通道函数 $g_i$ 在 $B$ 上连续可微，则对任意 $x \in B$：
  $$|g_i(x) - g_i(c)| \;\le\; \varepsilon_i(B) \triangleq \frac{1}{2} \sum_{d=1}^3 h_d \sup_{\xi \in B} \left|\frac{\partial g_i(\xi)}{\partial x_d}\right|.$$
  因而若 $|y_i - g_i(c)| > \Delta_{\text{cal}, i} + \varepsilon_i(B)$ 对任一通道 $i$ 成立，则 $B$ 内不存在任何满足 $|y_i - g_i(x)| \le \Delta_{\text{cal}, i}$ 的点，剪枝 $B$ 不丢失任何可行解。
- **证明核查**：由多元中值定理，$g_i(x) - g_i(c) = \nabla g_i(\xi)^\top (x - c)$（$\xi$ 位于 $c$ 与 $x$ 连线段上，因 $B$ 凸故 $\xi \in B$）。由 $|x_d - c_d| \le h_d/2$ 及三角不等式直接得证。 *(Valid)*
- **关键审计边界（BioTac 神经网络代理 vs 解析模型）**：
  - 在 V1 BioTac 45×105×35 网格实验中（`study_4a_biotac_closure.py`、`meta_4a_refined.json`），$\sup_{\xi \in B}|\partial_{x_d} g_i(\xi)|$ 并非全局闭式上界，而是通过网格点梯度经验分位数（`Compensated_DirP95` / `Compensated_Lp99`）估计。因此 BioTac 网格补偿属于**经验分位估计的近似外包络**，而非确定性全局 Lipschitz 绝对证明（对应 V1 Table 3 消融中 `DirP95` / `Lp99` 覆盖-拒识权衡）。

#### (B) 16-ch 固定位置双线性代理的精确盒像包络（`bilinear_box_output_bounds`）
- **目标主张**：对固定接触位置 $p=(u,v)$ 的裁剪仿射代理 $H(x) = \operatorname{clip}(A x + b, -S, S)$ 与任意力子盒 $B = [l, u]$（中心 $c=\frac{l+u}{2}$，半宽 $r=\frac{u-l}{2} \ge 0$），逐通道精确极值区间为：
  $$h_{\text{lo}} = \operatorname{clip}\!\big(A c + b - |A| r,\; -S,\; S\big), \qquad h_{\text{hi}} = \operatorname{clip}\!\big(A c + b + |A| r,\; -S,\; S\big),$$
  其中 $|A|$ 为逐元素绝对值。
- **证明核查**：对第 $i$ 通道，令 $x = c + \eta$（$|\eta_d| \le r_d$），则 $(Ax+b)_i = (Ac+b)_i + \sum_d A_{id}\eta_d$ 在 $\eta_d = \pm\operatorname{sign}(A_{id})r_d$ 处严格取得最大/最小值 $(Ac+b)_i \pm \sum_d |A_{id}|r_d$。由于 $\operatorname{clip}(\cdot, -S, S)$ 单调不减，复合后上下界严格等于各通道的精确像区间。 *(Valid — 对代理 $H(x)$ 本身无近似误差)*
- **隐含假设**：外含真实力 $x^*$ 的统计保证前提是真实观测满足 $\|y - H(x^*; p^*)\|_\infty \le \Delta_{\text{cal}}$（在 `Calib_Fit` 上按 95% 分位拟合，故 16-ch ID 实测外含覆盖为 `96.8%–98.2%` 而非确定性 100%）。
- **审计结论**：**Accept with added assumptions**（对固定位置代理严格成立；对真实传感器输出受限于代理校准误差覆盖概率）。

---

### 3.5 R01 — 联合力盒 × 位置盒矩阵区间模板包络（`joint_stencil_enclosure`）

- **目标主张**：当接触位置存在有界不确定性 $p \in P = [p_{\text{obs}}-\Delta_p, p_{\text{obs}}+\Delta_p]$ 时，若对所有 $p \in P$ 均有 $A(p) \in [A_{\min}, A_{\max}]$ 且 $b(p) \in [b_{\min}, b_{\max}]$（逐元素），则对所有 $x \in B = [l, u]$ 与 $p \in P$，有：
  $$H_i(x, p) = \operatorname{clip}\!\left(\sum_{d=1}^3 A_{id}(p) x_d + b_i(p),\, -S,\, S\right) \in [h_{\text{lo}, i}, h_{\text{hi}, i}],$$
  其中 $h_{\text{lo}, i} = \operatorname{clip}\!\big(\sum_d \min\{l_d A_{\min,id}, l_d A_{\max,id}, u_d A_{\min,id}, u_d A_{\max,id}\} + b_{\min, i}, -S, S\big)$，$h_{\text{hi}, i}$ 对应取 $\max$ 与 $b_{\max,i}$（`physcert_v2.py::bilinear_joint_box_output_bounds`, L327–L362）。
- **逐行审计**：
  1. **给定 $[A_{\min}, A_{\max}], [b_{\min}, b_{\max}]$ 后的区间矩阵乘积**：区间乘法 $[a_{\text{lo}}, a_{\text{hi}}] \cdot [x_{\text{lo}}, x_{\text{hi}}]$ 的四端点最小/最大值给出精确单变量乘积包络，逐项求和与单调裁剪保持严格包含。 *(Valid — 彻底消除了 V2.1 单点 `F_ref` 误差谬误)*
  2. **如何构造 $[A_{\min}, A_{\max}], [b_{\min}, b_{\max}]$**（`study_v2_benchmarks.py::compute_position_matrix_bounds`, L524–L567）：在 $P$ 上取 $5 \times 5 = 25$ 个均匀模板点，取模板极值后再加半步最大有限差分膨胀 $A_{\text{pad}} = \frac{1}{2}(\max|\Delta_u A| + \max|\Delta_v A|)$。 *(Heuristic / Numerical Stencil Enclosure — 并非神经网络 $p \mapsto (A(p), b(p))$ 在连续域 $P$ 上的全局解析 Lipschitz 认证上界，若网络在模板点之间出现高于邻近差分的高频振荡，理论上可越界)*
- **审计结论**：**Accept as `joint_stencil_enclosure` (Downgrade from strict analytical bound)**。代码与文档已显式标记为 `joint_stencil_enclosure`，并实证达到 `dp=0.5/1.0 mm` 下 `98.80%` 外含覆盖（500/500 联合抽样单测 PASS）。

---

### 3.6 R02–R04 — 群组级 Bonferroni 选择性保形风险控制（Cluster Bonferroni Selective CRC）

- **目标主张**：将校准集按独立群组（`group_id`，即 BioTac 独立滑移试次或 16-ch 独立压头）严格拆分为互斥的 `Calib_Fit` 与 `Calib_Risk`（$G$ 个独立组）。仅用 `Calib_Fit` 拟合容差 $\Delta_{\text{cal}}$、尺度 $\tau$ 与固定大小为 $K=20$ 的候选阈值网格 $\Lambda = \{\lambda_1, \dots, \lambda_K\}$。对每个 $\lambda \in \Lambda$ 与每个独立组 $g \in \{1,\dots,G\}$，记放行样本数 $n_g(\lambda) = \sum_{i \in g} \mathbb{I}(A_i(\lambda)=1)$、放行且失效数 $k_g(\lambda) = \sum_{i \in g} \mathbb{I}(A_i(\lambda)=1 \land \|\hat{x}_i - x_i\| > \epsilon_{\text{safe}})$，定义组级超额失效量：
  $$d_g(\lambda) \triangleq k_g(\lambda) - \delta \cdot n_g(\lambda).$$
  注意条件风险约束 $\Pr(\text{fail} \mid A=1) \le \delta$ 等价于 $\mathbb{E}[k_g(\lambda)] / \mathbb{E}[n_g(\lambda)] \le \delta \iff \mathbb{E}[d_g(\lambda)] \le 0$（当 $\mathbb{E}[n_g(\lambda)] > 0$）。对所有 $K$ 个候选阈值施加 Bonferroni 校正 $\gamma_{\text{adj}} = \gamma / K$，通过单侧群组 Student-$t$ 上界检验：
  $$\bar{d}(\lambda) + t_{G-1,\, 1-\gamma/K} \cdot \frac{s_d(\lambda)}{\sqrt{G}} \;\le\; 0,$$
  并选取满足检验的最大阈值 $\hat{\lambda}$（若均不满足则 $\hat{\lambda}=-\infty$，全拒识，`cond_risk = N/A`）。

- **显式假设**：① 群组间独立同分布（不同 trial / indenter 独立）；② `Calib_Fit` 与 `Calib_Risk` 零组重叠（R02 断言保证）；③ 候选网格 $\Lambda$ 仅依赖 `Calib_Fit`，不偷看 `Calib_Risk`（R04）。
- **隐含假设（关键审计发现！）**：
  - `selective_crc.py::cluster_risk_upper_bound`（L117–L126）使用的是**单侧 Student-$t$ 上界**。Student-$t$ 在有限样本 $G$ 下精确成立的充分条件是 $d_g(\lambda)$ 服从正态分布；当 $G$ 较小（例如 16-ch 中 $G=10$、`df=9`，且失效事件稀疏偏斜）时，Student-$t$ 属于**渐近正态/参数近似检验**，而**不是无分布有限样本集中不等式**（如带已知组容量上界 $n_{\max}$ 的群组 Hoeffding 或经验 Bernstein 界）。
  - 此外，当活跃组数 $G_{\text{active}} < \texttt{min\_active\_groups}$（BioTac 为 10，16-ch 为 5）时拒绝通过以防退化分母。
- **反例/压力测试**：在极度偏态（9 组零失败、1 组全失败）且 $G=10$ 时，单侧 $t$ 界可能略微偏乐观或偏保守；在 BioTac 严格档 `(2.80 N, delta=0.05)` 下（$G=75, K=20, \gamma_{\text{adj}}=0.0025$），所有 4 种选择性方法均无解（`Acc = 0.00%, Risk = N/A`），反向实证了此前帧级 i.i.d. 校准的严重乐观偏差。
- **审计结论**：**Accept with added assumptions** — 论文中必须将其准确表述为**群组级 Student-$t$ Bonferroni Selective CRC（含渐近/高斯群组均值近似前提）**，绝不可宣称为“无分布有限样本精确保证”。

---

### 3.7 Theorem 6 — 局部脱层与全局刚度缩放的物理分离及本体感觉深度破缺

- **物理模型**（16-ch 3D Boussinesq–Cerruti 弹性阵列，`study_v2_benchmarks.py:384-410`）：
  $$\sigma_{zz, i}(x, p) = \frac{3 z_0^2}{2\pi \big((x_i-u)^2 + (y_i-v)^2 + z_0^2\big)^{5/2}}\Big(z_0 F_z + (x_i-u)F_x + (y_i-v)F_y\Big),$$
  $$y_i = \operatorname{clip}\!\big(G \cdot g_{\text{ind}} \cdot K_i \cdot \sigma_{zz,i}(x, p),\, -S,\, S\big) + \varepsilon_i, \qquad \delta_z = \max\!\left(0.02,\; \frac{F_z}{k_0 g_{\text{ind}} \alpha} + b_z + \eta_z\right).$$
- **目标主张**：
  1. **全局均匀缩放不可辨识性**：当全体通道发生均匀刚度缩放 $K_i \equiv \alpha \in (0, 1)$（未饱和、无噪声极限）时，$y(x; \alpha E_0) = y(\alpha x; E_0)$。因此对任意未违背额定力域的 $\alpha x \in \mathcal{X}_{\text{phys}}$，任何纯被动触觉观测（不含 $\delta_z$）无法区分 $(E_0, \alpha x)$ 与 $(\alpha E_0, x)$，导致物理原像非空且围绕错误缩放力 $\alpha x$ 聚集。
  2. **局部象限脱层可部分检出**：当仅第一象限 4 阵元（`DELAM_MASK`: $x_i>0, y_i>0$）衰减 $K_i \in [0.5, 0.7]$ 而其余 12 阵元保持 $K_i=1$ 时，通道间线性比例关系被破坏，在 16 维空间中观测脱离 3 维标称力像流形，纯被动方法可借空间残差/空集检出（但当接触远离故障象限时残差仍弱，故检出非 100%）。
  3. **本体感觉深度破缺条件**：加入单元级深度区间相交约束
     $$[l_z, u_z] \cap \big[k_{\min}\max(0, \delta_z - \Delta_z),\; k_{\max}(\delta_z + \Delta_z)\big] \neq \emptyset$$
     后，真实法向力满足 $F_z \approx \alpha k_0 \delta_z$，而被动像对应的伪力满足 $\tilde{F}_z = \alpha F_z \approx \alpha^2 k_0 \delta_z$；当缩放比满足 $\alpha^2 k_0 < k_{\min}$ 且深度扰动 $\Delta_z$ 足够小时，两区间不相交，原像立即证空（`PROVABLY_EMPTY`）。
- **证明核查**：
  1. 线性齐次性 $\sigma_{zz,i}(\alpha x, p) = \alpha \sigma_{zz,i}(x, p)$ 在未限幅区严格成立。 *(Valid)*
  2. 深度区间破缺条件依赖于真实系统满足单调近似线性法向刚度 $F_z \approx k_{\text{eff}}\delta_z$ 且 $\delta_z$ 偏置/噪声不抵消 $(1-\alpha^2)k_0\delta_z$ 的分离量。 *(Valid under explicit linear-stiffness & bounded-$\Delta_z$ assumptions)*
- **边界/失效案例**：在 `UniformScale_10pct`（$\alpha = 0.90$, $\alpha^2 = 0.81$）接近校准刚度带下沿时拦截率为 `91.2%`（而非 `100%`）；在深度偏置 `Bias ±0.15 mm` 下引入误拒识代价（ID 放行率降至 `24.3%–27.4%`）；若深度传感器发生 `StuckZero`（$\delta_z \le 0$）或 `NaN`，`cell_depth_interval_intersect` 强制 fail-closed 拒识。
- **审计结论**：**Accept with added assumptions**（对线性弹性刚度与有界深度误差成立，已在 0–40% 连续缩放与深度噪声/偏置/失效基准上充分实证）。

---

## 4. 缺失证明与新推导建议（未证明内容显式隔离）

以下内容**当前尚未具备严格数学证明**，论文中绝不可冒充已证明定理，可作为未来理论工作或论文 Limitations / Discussion 明确列出：

1. **无分布有限样本群组 Selective CRC 集中不等式（替代 Student-$t$）**：
   - *现状*：现行 `cluster_risk_upper_bound` 基于单侧 Student-$t$ 上界（渐近/高斯群组均值近似）。
   - *建议推导*：在已知单组最大样本数 $n_{\max}$ 条件下，对有界独立随机变量 $d_g \in [-\delta n_{\max}, (1-\delta) n_{\max}]$ 应用群组经验 Bernstein / Waudby-Smith–Ramdas 鞅界或群组 Clopper–Pearson 混合界，并配合 `Calib_Fit` 固定网格 $K$ 给出真正无分布的有限样本概率保证。
2. **神经网络正向代理的连续位置全局 Lipschitz / IBP 认证（替代 `joint_stencil_enclosure`）**：
   - *现状*：`compute_position_matrix_bounds` 使用 $5\times 5$ 模板加半步差分膨胀。
   - *建议推导*：对 `FourierBilinearForward16` 的 Fourier 位置编码与 SiLU MLP 层施加 Interval Bound Propagation（IBP）或 CROWN 线性松弛，直接从连续位置盒 $[p_{\text{obs}}-\Delta_p, p_{\text{obs}}+\Delta_p]$ 推导出 $[A_{\min}, A_{\max}], [b_{\min}, b_{\max}]$ 的解析严密包络。
3. **BioTac 非线性 MLP 代理的精确网格 Lipschitz 界**：
   - *现状*：V1 `45×105×35` 网格使用经验梯度分位数（`DirP95` / `Lp99`）补偿离散误差。
   - *建议推导*：结合谱范数约束训练（Spectral-Normalized Forward Surrogate）或局部 IBP，将经验补偿升级为确定性单元外包络，并分析其与 `0.786 sigma` 跨材质固有展宽的紧致度下界。
4. **动力学/粘弹性接触下的时变 Theorem 6 扩展**：
   - *现状*：Theorem 6 仅在准静态线性法向刚度 $F_z = k_{\text{eff}}\delta_z$ 下建立。
   - *建议推导*：纳入 Kelvin–Voigt 阻尼项 $F_z = k\delta_z + c\dot{\delta}_z$ 与冲击迟滞时的时间区间相交条件。
