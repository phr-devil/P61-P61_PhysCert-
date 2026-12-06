# AGENTS.md — Self-Contained Receiving Guide & Strict Operating Rules (`P61_PhysCert`)

## 1. 自包含接收说明（Receiving Instruction）

> 收到本项目 URL 后，先读 README、manifest 和 AGENTS，再按索引阅读核心理论、代码、原始结果及接续材料，固定实际 Git 版本。报告研究问题、理论与边界、算法、真实成果及证据、失败与未完成事项、复现条件和后续建议。注明来源及不可读内容；无需额外 Prompt 或 Skill。默认只读，除非用户要求继续开发。

---

## 2. 推荐阅读顺序（仅凭仓库即可完整理解）

1. **固定版本与总览**：先确认当前 `git rev-parse HEAD`（或远程固定 commit URL），通读 `README.md`、`manifest.json` 与本文件 `AGENTS.md`。
2. **科研理论与定理审计**：阅读 `docs/THEORY_AND_AUDIT.md`（完整 LaTeX 公式、假设、证明核查、与 SIVIA/CRC/PR-CP 区别及缺失证明列表）与 `docs/01_THEORY_AND_CLAIMS.md`（精炼主张红线）。
3. **算法规范、实验证据与复现**：阅读 `docs/ALGORITHM_AND_REPLICATION.md`（伪代码、公式-代码映射、实验协议、正负结果与复现链）与 `docs/02_ALGORITHM_AND_DATA_HANDOFF.md`（R01–R08/Q01 核验清单与 V2.2 核心表）。
4. **原始权威数据与源码核对**：
   - V1 冻结基线（只读）：`runs/final_manuscript_frozen/final_table{1,2,3}_*.csv`、`meta_4a_refined.json`、`SHA256SUMS.txt`；源码 `src/unified_cpw.py`、`src/cpw_exact_3ch.py`。
   - V2.2 现行修复版：`runs/v2_working/v2_master_summary.{csv,json}`；源码 `src/v2/physcert_v2.py`、`src/v2/bnb_set_inversion.py`、`src/v2/selective_crc.py`、`src/v2/study_v2_benchmarks.py`。
5. **后续论文撰写蓝图（如用户要求写作/绘图）**：阅读 `docs/03_PAPER_BLUEPRINT_AND_FIGURES.md` 与 `docs/04_COAUTHOR_AI_PROMPT.md`。

---

## 3. 不可违背的项目红线（Hard Guardrails）

1. **严禁混合 V1 与 V2.2 版本**：
   - `runs/final_manuscript_frozen/` 与 V1 `SHA256SUMS.txt` 锁定的 `src/*.py` 属于**不可修改的历史 V1 冻结基线**。
   - `src/v2/` 与 `runs/v2_working/v2_master_summary.{csv,json}` 属于**现行 V2.2 R2 审校修复版（`PhysCert_A_V2.2_R2Fixed`）**。
   - 任何报告或稿件中必须明确标注指标所属轨道（V1 还是 V2.2），绝不可混用已作废的 V2.0/V2.1 旧数字或引用未入库的 `runs/stage*` 路径。
2. **零放行统计硬规范**：
   - 凡 `acceptance_rate == 0.0%`（`n_accepted == 0`）的场景，条件风险与条件覆盖率必须严格记为 **`N/A`**，严禁写作 `0.00%`。
   - 注意：不可修改的 V1 历史冻结表 `final_table2_faults_and_collisions.csv` 中有 2 行零放行记录原样存为 `post_selection_risk = 0.000000`，展示或引用时必须注明并按 `N/A` 呈现。
3. **严格区分认知状态（Epistemic Discipline）**：
   - 必须明确区分：① 数学严格证明（Theorem 1、3-ch 解析推导、固定位置双线性精确盒像、线性刚度 Theorem 6）；② 带近似/附加前提构造（R01 `joint_stencil_enclosure` 5×5 模板包络、R03/R04 群组 Student-$t$ 近似检验、BioTac 经验分位网格补偿）；③ 单元测试通过（`14/14`）；④ 实证支持（解析/仿真 vs 真实 BioTac 离线数据）；⑤ 尚未完成的规划（论文 `.tex`/图表绘制、真机 HIL、无分布群组 Bernstein 界、IBP 位置验证器）。
   - 严禁将仿真当实测、严禁将数值模板包络或渐近 $t$ 界当解析/无分布绝对证明、严禁编造或插值未在冻结 CSV 中出现的数字。
4. **仓库卫生与默认只读**：
   - 默认只读分析与报告，除非用户明确指示继续开发、绘图或修改文档。
   - 若继续开发：严禁修改 `runs/final_manuscript_frozen/` 或 V1 SHA-256 锁定的 `src/*.py`；严禁将 `data/`、`*.npz`、`*.npy`、`*.pt`、`*.pth`、`*.log` 提交到 Git；任何修改后必须运行全部 3 条校验脚本确认通过：
     - `python src/verify_final_manuscript.py --frozen-only`
     - `python src/v2/test_v2_invariants.py`
     - `python src/v2/verify_v2_benchmarks.py`
