# omnieval — Lyncia-OmniPsychoEval 文本评测流水线

按 `plan/OmniPsyEval_多模态咨询师_Agent_评测标准设计.md` 的三阶段框架，用 `prompts_cn/`
的 LLM judge prompt 对 `dataset/` 的匿名咨询转录逐 session 打分。

## 依赖

`openai`、`tenacity`、`pyyaml` 必需；`aiolimiter` 可选（仅在设 `rps` 限速时用到）。

```bash
pip install openai tenacity pyyaml   # 可选：aiolimiter
```

## 运行

```bash
# 连通性自检
PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval --check \
  --api-model "${EVAL_MODEL}"

# 本地 vLLM（真实数据默认，隐私安全）——先跑 1 位来访者冒烟
PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval \
  --api-model "${EVAL_MODEL}" \
  --output-root Lyncia-OmniPsychoEval/outputs --visitor-limit 1

# 全量（默认读 dataset/ 全部来访者）
PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval \
  --api-model "${EVAL_MODEL}"

# OpenRouter（仅限脱敏/合成、可外发数据）
OPENROUTER_API_KEY=sk-... PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval \
  --api-model "deepseek/deepseek-chat"
```

可用 `--config Lyncia-OmniPsychoEval/configs/evaluation/eval_default.yaml` 从 YAML 读默认，CLI 参数覆盖之。
常用开关：`--metrics WAI,Ethics,Crisis`（白名单）、`--visitor-limit/--session-limit`、
`--resume/--no-resume`、`--overwrite`、`--metric-concurrency/--api-concurrency`。

## 模型 spec

- 本地 vLLM：`MODEL_NAME@host:port` → `http://host:port/v1`，`api_key=EMPTY`，
  自动注入 `enable_thinking=false`（Qwen3 关思考）。
- OpenRouter/通用：`vendor/model`，`base_url` 取 `--api-base-url`/环境变量/OpenRouter 默认，
  `api_key` 取 `OPENROUTER_API_KEY`/`CHAT_API_KEY`，自动注入 `reasoning={"exclude"}`。

## 流程与输出

发现来访者/会话 → **角色归一化**（不信任转录里的咨询师/来访者标签，用开场脚本启发式 +
LLM 兜底重判）→ LLM 生成 `intake_form` → 逐 session LLM 判阶段（S1/S2/S3）→ 抽取 S1 目标 →
按阶段跑指标（+ 全程 crisis）→ 归一化 + 阶段综合分 → 跨会话纵向改善报告。

```
outputs/<visitor>/
  intake_form.txt, stage1_goals.txt
  session_<NN>/_diag_numbered.txt # 带 [msg_id: N] 编号的对话（人工溯源用）
  session_<NN>/<Metric>.json      # 原始条目 + 归一化 + 证据 + raw model output
  session_<NN>.json               # 阶段、阶段分、各维度分、crisis
  report.json                     # 阶段均分 + PANAS/HAM 改善 + 完成度 + 安全
outputs/evaluation_summary.json
```

## 评分溯源（msg_id 证据）

对话每一轮以 `[msg_id: N]` 编号（见 `_diag_numbered.txt`）。评分时会追加指令要求模型给出
支撑该分数的轮次编号，随后按编号把原文回填进结果：
- 每个 judge 指标的 `items[i].evidence_msg_ids`（模型给出的编号）与 `items[i].evidence_quotes`
  （回填的 `{msg_id, role, text}`）；
- crisis 在 `detail.evidence_msg_ids` / `detail.evidence_quotes`。

即：分数 → 证据编号 → 对话原文，全程可追溯。默认分（如无证据的 WAI=3）通常 `evidence_msg_ids=[]`。

## 指标（= 设计文档所列）

WAI / Ethics / TES / CCC-R / CCC-RS / CTRS / Goal（制定·达成）/ PANAS / HAM-D / HAM-A /
Client_Coop / Session_Completion / Crisis 红线。归一化与阶段聚合见 `normalize.py`、`aggregate.py`。
注：CCC-R 单独打分展示但**不计入**阶段综合分（遵设计文档 §四.2）。

## 音频

本期文本优先；`chat_client.user_message(text, audio_path=...)` 已预留 OpenAI `input_audio`
接口，但 `prompts_cn` 尚无音频专用 prompt，故本期不启用。

## 测试

```bash
PYTHONPATH=Lyncia-OmniPsychoEval python Lyncia-OmniPsychoEval/tests/test_offline.py
```
覆盖：模型 spec 解析、角色归一化（含标签颠倒恢复）、阶段均分归一化（设计文档示例 8.24）。
