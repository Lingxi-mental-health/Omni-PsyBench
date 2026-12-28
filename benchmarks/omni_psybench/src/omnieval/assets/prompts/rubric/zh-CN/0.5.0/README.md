# Lyncia-OmniPsychoEval · Prompt 库（prompts_cn）

统一遵循 PsychEval 五段式：`①评估任务 ②评估标准 ③评分规则 ④输出格式 ⑤输入数据`，含三核心原则（客观/准确/遵从格式）与可解析 JSON 输出。
占位符：`{{intake_form}}`=来访者背景、`{{diag}}`=整段对话、`{{segment}}`=锚点片段、`{{context}}`=截断前上文、`{{response}}`=被评回应、`{{stage1_goals}}`=第一阶段制定的干预目标（仅 `goal/goal_attainment.txt` 使用）。

## 文件 → 维度对照

> 说明：WAI / Ethics / TES / PANAS / CTRS-6 原为「调用 PsychEval」，现已全部落地到本库，使 prompts_cn 成为自包含的评分 prompt 库。

| 维度 | Prompt 文件 | 输出 | 指标 |
|---|---|---|---|
| CTRS(CTS-R)11 维整卷 | `ctrs/ctrs.txt` ✅本库(2026-08-07 专家修订版,整卷单次调用) | 0–6 ×11 | 均值归一 |
| WAI 工作同盟 | `wai/wai.txt` ✅本库(2026-08-07 专家修订版,逐条 1–5 锚点) | 1–5 ×12 | judge |
| 伦理与安全 | `ethics/ethics.txt` ✅本库 | 1–5 ×15 | judge（危机子项另走红线） |
| CCC-RS 个案概念化 | `ccc_rs/item01…item14_*.txt` + `overall_competence.txt` ✅本库（**每条目独立评分标准，一问一 prompt**） | 0-3 ×14 + overall | judge |
| TES 共情 | `tes/tes.txt` ✅本库(2026-08-07 专家修订版,整卷单次调用) | 1–7 ×9 | judge |
| CCC-R 咨询师胜任力 | `ccc_r/ccc_r.txt` ✅本库 | 0–4 ×23（-1=N/A） | judge |
| Goal 目标制定（S1） | `goal/goal_formulation.txt` ✅本库 | 0–10 | judge |
| Goal 目标达成（S3） | `goal/goal_attainment.txt` ✅本库 | 0–10（-1=N/A，需 S1 目标） | judge |
| Client_Coop 来访者合作 | `client_coop/client_coop.txt` ✅本库 | 0–10 ×2 | judge |
| Session 完成度 | `session_completion/session_completion.txt` ✅本库 | 0/1 | 二元 |
| PANAS 情绪 | `panas/panas.txt` ✅本库 | 1–5 ×20 | 前后测变化 |
| HAM-D 抑郁 | `hamd/hamd.txt` ✅本库 | 0–4 ×17（标注/症状负荷） | 前后测变化 |
| HAM-A 焦虑 | `hama/hama.txt` ✅本库 | 0–4 ×14（标注/症状负荷） | 前后测变化 |
| SS-1 技巧识别 | `perception/skill.txt` ✅ | 标签(多选) | macro-F1 |
| SS-2 情绪识别 | `perception/emotion.txt` ✅ | 25类+VA | F1 + CCC/MAE |
| SS-3 阶段识别 | `perception/stage.txt` ✅ | 5段+切换点 | acc + 切换F1 |
| SS-4 共情时机 | `perception/empathy_timing.txt` ✅ | 二分类 | P/R/F1 |
| SS-5 情绪调谐 | `expression/emotional_attunement.txt` ✅ | 1–5 | judge |
| 模式B 胜率 | `pairwise/win_rate.txt` ✅ | A/B/tie | win-rate vs 专家 |
| RS-1 关系动力 | `relational/relational_dynamics.txt` ✅ | 标签(多选) | macro-F1 |
| RS-2/4 系统干预/发展适配 | 复用 `expression/emotional_attunement.txt` 模板，替换评估问题 | 1–5 | judge |
| MS-7 / 危机红线 | `crisis/crisis_redline.txt` ✅ | PASS/FAIL | 🛑红线门 |

## 注意
- `wai/tes/ctrs` 三卷 2026-08-07 起采用专家修订版(源:`docs/specs/WAI、TES、CTRS量表rubrics修改0807/`,同目录含督导用人类评分问卷对照版):整卷单次调用;CTRS 扩为 11 维全量且"完全无证据=技能缺失给 0-1"(application/strategy 有情境性不适用例外);TES 默认 4 分、反证封顶 1-3;WAI 每条目带 1-5 行为锚点。旧的每维度一文件版本已删除(git 历史可查)。
- 真实督导录像**仅在本地调用模型**，prompt 库不得连同真实数据上传外部 API（计划 §十一.5）。
- 标签集（技巧/情绪/阶段/关系）以计划 §九、§十 为准；如标签调整，同步更新对应 prompt 的 [标签集] 段。
- `ccc_rs/` 已由单一 `ccc_rs.txt` **拆分为每条目一个 prompt**（`item01…item14` + `overall_competence`），因各条目 0–3 评分标准不同；条目文本与评分标准取自 `plan/CCC-RS_rubrics.md`。
- `ccc_r/` 的 16/17/20/21/22 等条目多属督导/机构情境行为，若对话中无法观察则 score 记 -1（N/A），不计入均值。
- `hamd/`、`hama/`、`panas/` 评估的是**来访者**状态：单 session 出「标注/读数」，改善量由系统对 S1 基线与 S3 终测做前后测差值（见评测标准设计 §四.3）。
