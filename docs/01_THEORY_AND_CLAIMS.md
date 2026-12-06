# 01 — P61 理论框架、R2 审校固化要点与论证边界（Theory & Claim Boundaries）

> **仓库内路径**：`docs/01_THEORY_AND_CLAIMS.md`（完整 LaTeX 推导、证明核查与假设审计见 `docs/THEORY_AND_AUDIT.md`）。  
> **适用版本**：整合 **V1 历史冻结基线**（`runs/final_manuscript_frozen/`，不可修改）与 **V2.2 R2 审校修复版**（`runs/v2_working/v2_master_summary.{csv,json}`，`R01–R08` & `Q01` 全部修复，14/14 单测通过）。

---

## 1. 统一数学符号与范数契约（R06 对齐）

| 符号 | 含义 | R2 审校硬契约 |
| :--- | :--- | :--- |
| $x = (F_x, F_y, F_z) \in \mathcal{X}_{\text{phys}} \subset \mathbb{R}^3$ | 真实 3D 接触力（单位：$\text{N}$） | $\mathcal{X}_{\text{phys}}$ 为显式声明的额定物理域（`PhysicalDomainConfig`），严禁仅用训练集极值截断 |
| $y \in \mathbb{R}^m$ | 多通道触觉观测 | 3-ch 饱和解析模型 / 16-ch 3D 弹性阵列（$\text{V}$）/ 20-ch BioTac 准静态通道（标准化无量纲） |
| $\hat{x} = f_\theta(y)$ | 触觉力解码器预测（单位：$\text{N}$） | 显式区分 $L_2$ 与 $L_\infty$；`UnifiedCPWV2(norm_type)` 强制 Axis 1 使用与 `norm_type` 匹配的半径（`L2` 用 `r_cert_l2`，`Linf` 用 `r_cert_linf`），且两者出现任意 `NaN`/`Inf` 均强制拒识（**R06**） |
| $g(x; p, \psi)$ | 正向物理映射/代理 | 含接触位置 $p=(u,v)$（单位：$\text{mm}$，不确定半宽 $\Delta_p$）与物理参数/刚度 $\psi$ |
| $\mathcal{F}_{\text{phys}}(y; \mathcal{C}_{\text{aux}})$ | 标定可行物理原像集 | 16-ch 位置不确定场景采用**联合力盒 × 位置矩阵区间** $[A_{\min},A_{\max}]\cdot[l,u]+[b_{\min},b_{\max}]$（基于 $5\times 5$ 模板与有限差分膨胀，显式标注为 `joint_stencil_enclosure`，消除单点 `F_ref` 谬误，**R01**） |
| $\operatorname{diam}(\mathcal{F})$ / $R_{\text{cert}}$ | 原像直径 / 最坏认证半径（单位：$\text{N}$） | $\sup_{x\in\mathcal{F}}\|\hat{x}-x\| \ge \frac{1}{2}\operatorname{diam}(\mathcal{F})$；全区间剪枝加 `FP_TOL=1e-9` 浮点安全垫防边界误剪（**R06**） |
| $\delta_z, \Delta_z, [k_{\min}, k_{\max}]$ | 本体深度（$\text{mm}$）、扰动（$\text{mm}$）与刚度带（$\text{N/mm}$） | 单元级集合区间相交：$[l_z, u_z] \cap [k_{\min}\max(0,\delta_z-\Delta_z),\, k_{\max}(\delta_z+\Delta_z)] \neq \emptyset$ |
| $\epsilon_{\text{safe}}, \delta, A \in \{0,1\}$ | 安全误差预算（$\text{N}$）、风险上限、放行指示 | 目标 $\Pr(\|\hat{x}-X\|>\epsilon_{\text{safe}} \mid A=1)\le\delta$；放行数为 `0` 时条件风险严格记为 **`N/A`** |

---

## 2. Fail-Closed 三态门控与 BnB 四态终止语义（R07 + Q01）

1. **三态认证门控（默认拒识，显式 `(tier, rank_score)` 字典序，无 `1000+` 魔数）**：
   - **Tier 2 — `ABSTAIN_OOD_PHYSICS`**（默认态）：任何输入观测、预测、深度 $\delta_z \le 0$、残差、`r_cert_linf` / `r_cert_l2` 或阈值 $\hat{\lambda}$ / $\tau_{\text{safe}}$ 为非有限值或负数（含 R07 修复后的 `exact_3ch_v2_certify`），或原像被声音剪枝证空（`PROVABLY_EMPTY`）时强制落入本态。
   - **Tier 1 — `ABSTAIN_AMBIGUOUS`**：原像非空且多轴归一化得分 $S_{\text{CPW}} = \max(R_{\text{cert}}/\tau_{\text{phys}},\, s_{\text{PR}}/\tau_{\text{PR}},\, U_{\text{epi}}/\tau_{\text{epi}}) > \hat{\lambda}$ 时拒识。
   - **Tier 0 — `CERTIFIED`（$A=1$）**：全部输入有限、原像非空且 $S_{\text{CPW}} \le \hat{\lambda}$ 时显式放行。
2. **BnB 显式反演终止状态（Q01）**：
   - `PROVABLY_EMPTY`：所有节点均由声音区间上界剪空，数学保证在给定模型与容差下 $\mathcal{F}_{\text{phys}}=\emptyset$；
   - `RESOLVED_FEASIBLE`：所有外边界活跃盒收敛至边长 $\le \text{tol\_width}$；
   - `BUDGET_UNRESOLVED`：达到 `max_depth` 或 `max_active` 预算时仍有外边界盒边长 $> \text{tol\_width}$ —— **保留全部未剪枝盒并集以确保外含覆盖率不破坏**，同时显式统计并诚实披露 `budget_unresolved_rate`；
   - `INVALID_INPUT`：非有限输入直接 fail-closed 拦截。

---

## 3. 四大理论支柱（R2 审校强化版，详见 `docs/THEORY_AND_AUDIT.md`）

1. **Theorem 1（非单射碰撞下界与 `PR-CP` 盲区）**：$\sup_{x\in\mathcal{F}_{\text{phys}}(y)}\|\hat{x}-x\| \ge \frac{1}{2}\operatorname{diam}(\mathcal{F}_{\text{phys}}(y))$。点前向残差基线 `PR-CP` 在非单射饱和碰撞区漏报（V1 20k 误认证 `2,911`），集合原像 `Unified_CPW` 严格 `0` 误认证、外含 `100.00%`。
2. **Theorem 2（单元级连续外包络与 BnB 声音剪枝）**：对离散超矩形 $B=[l,u]$（步长 $h=u-l$），通道局部误差补偿为 $\varepsilon_i(B) = \frac{1}{2}\sum_d h_d \sup_{u\in B}|\partial_{x_d}g_i(u)|$；对 16-ch 双线性代理给出精确盒像区间 $[Ac+b \pm |A|r]$（固定位置）及 `joint_stencil_enclosure` 联合力-位置矩阵区间（位置不确定，R01）。
3. **Selective CRC（R02 零泄漏拆分 + R03/R04 群组 Bonferroni 校准）**：
   - **先按独立组拆分 `Calib_Fit` 与 `Calib_Risk`**，只用 `Calib_Fit` 拟合容差 $\Delta_{\text{cal}}$、原像缓存、归一化尺度与固定 $K=20$ 候选阈值网格 $\Lambda$（彻底消除 R02 全量校准泄漏）；
   - 在互斥 `Calib_Risk` 上以**独立试次/压头（`group_id`）为统计单位**检验超额失效 $d_g(\lambda) = k_g(\lambda) - \delta n_g(\lambda)$，采用单侧群组 Student-$t$ 上界并对 $K=20$ 候选阈值施加 Bonferroni 校正 $\gamma_{\text{adj}} = \gamma / K$（消除 R03 帧相关方差低估与 R04 多阈值检验膨胀；其高斯/渐近近似边界详见 `docs/THEORY_AND_AUDIT.md`）。
4. **Theorem 6（局部脱层 vs 全局缩放与本体深度破缺）**：局部 2×2 脱层（`Fault_Delam`）破坏空间应力比，被动可部分检出；全局均匀刚度缩放（$E'=\alpha E_0$）保持空间比严格不变，纯被动方法集体失效；叠加本体深度 $\delta_z$（单元级区间相交）可打破尺度不变性（$\ge 20\%$ 缩放 100% 拦截，`10%` 缩放 `91.2%` 拦截），但需如实评估噪声/偏置 $\Delta_z$ 下的风险与误拒识权衡。

---

## 4. 严格写作红线（R2 审校更新）

- **可有力宣称**：① 非单射碰撞 `0` 误认证与 `PR-CP` 盲区免疫；② 16-ch 自适应 BnB 提速 `7.4×–8.8×`、节点降 `28.3×–49.4×`、体积紧缩 `26%–57%`；③ BioTac 在 R02-Clean 群组 Bonferroni CRC（`3.03 N, d=0.10`）下，因物理空集硬门控 `Unified_CPW_V2` 自动拦截 `67.54%` 的 `mat19`（同时维持 `96.47%` ID 放行），远超 `Deep_Ensembles_5x`（拦截 `12.04%`）、`Mahalanobis`（`0.01%`）与 `PR-CP`（`0.00%`）；④ 同信息基线对照下，`Unified_CPW_Proprio_V2` 在深度噪声/偏置（`Bias ±0.15 mm` 风险 `3.29%–5.47%` vs `DeepEns_Proprio` `32.35%–45.13%`）与未知接触位置（`dp=0.5 mm` 避免 `PR-CP_Proprio` `67.29%` 静默失效）具有显著鲁棒安全优势。
- **绝对禁止越界**：① 不得隐瞒在严格群组 Bonferroni CRC（`2.80 N, d=0.05` & `2.00 N, d=0.10`）下 BioTac **所有方法均不可行（`Acc=0.00%, Risk=N/A`）**（证明帧级 i.i.d. 校准严重偏乐观），也不得隐瞒 16-ch 下被动 `Deep_Ensembles_5x` 不可行；② 不得将 `joint_stencil_enclosure` 夸大为连续神经网络全局解析验证器，也不得将群组 Student-$t$ 上界夸大为无分布有限样本精确不等式；③ 必须披露 BnB `budget_unresolved_rate`（`max_active=256` 下 `71%–100%`）；④ 必须如实报告 `+0.15 mm` 主动探测的信噪比天花板（`EdgeSat` 风险仅 `26.67% -> 25.39%`）与离线/仿真适用边界；⑤ 零放行条件风险一律写作 **`N/A`**（注意 V1 冻结表 `final_table2` 中历史遗留 `0.000000` 须在文中按 `N/A` 口径注释说明）。
