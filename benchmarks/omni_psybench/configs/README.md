# 评测配置

配置按用途分层存放，但不做继承：没有 `extends`、YAML anchor 或 merge。一个 benchmark 入口直接引用协议、模型、服务、判官四份配置；被引用的配置不能再引用另一套 benchmark。执行器将选中模型展开为一份原生 YAML，写入运行目录并记录全部来源哈希。

| 目录 / 文件 | 使用范围 | 修改内容 |
|---|---|---|
| `benchmarks/multisession_v1.yaml` | 正式五画像评测 | 画像选择、输入哈希、2 seed、45 轮/场、12 场上限、输出目录 |
| `benchmarks/smoke_v1.yaml` | 单画像链路验证，不能当 benchmark 分数 | 6 轮/场、2 场上限、独立输出目录 |
| `protocols/cbt_multisession.yaml` | 两个入口共用的会谈协议 | 来访者、阶段门控、跨会谈记忆、固定音色；各保留一份 |
| `models/counselors.yaml` | 咨询师模型清单 | provider、模型 ID、能力差异、输入采样率；不复制画像和协议 |
| `services/server15_api.yaml` | 当前 server15 四卡模型部署与 Mac 连接 | SSH 身份、GPU、模型路径、端口、副本、API 语音、实测并发与调度配额 |
| `services/mac_gateway_runtime.yaml` | Mac 网关网络预算 | 长历史上传写入超时180秒，上限300秒；不改变模型、提示或评分 |
| `services/qwen_server15_stages.yaml` | Qwen 推理服务专用 | Thinker/Talker/Code2Wav 阶段配置，不属于评测评分协议 |
| `evaluation/judges_v1.yaml` | 独立判官 | v1.0 release、模型、API、凭证变量名、重复次数与限速 |
| `evaluation/text.yaml` / `audio_text.yaml` | 判官原生输入参数 | 文本输入 / 真实音频与文本输入 |
| `dynamic/`、`evaluation/eval_default.yaml` | 原生独立入口示例及历史协议复现 | 不作为上述正式入口的配置来源，详见 `dynamic/README.md` |

## 地址与凭证

当前语音入口使用 `services/server15_api.yaml` 的 `speech`：Breeze 地址 `https://api.breeze.blue`，OpenRouter ASR 地址 `https://openrouter.ai/api/v1/audio/transcriptions`，模型 `qwen/qwen3-asr-1.7b`。`.env` 仅引用 `BREEZE_API_KEY`、`OPENROUTER_API_KEY` 等凭证，不管理地址。

Breeze 按画像设计并保存一个 voice_id；五画像在所有 seed、模型和会谈之间共用固定音色与参考音频，不增加逐轮情绪指令。当前账号只允许一个生成请求，因此 `tts_max_concurrency: 1` 由共享缓存中的跨进程锁执行；不会把全部疗程串行化。远端模型别名不被当作不可变权重哈希。

server15 的 GPU 0–3 分配给 Qwen，GPU 4–7 分配给 MiniCPM 四副本。服务只监听回环地址，Mac 经 SSH 4979 转发。Qwen 使用 55001，MiniCPM 使用 56001–56004；原 BLB 映射保留为部署信息，不意味着各副本公开暴露。`client.max_history_turns: 0` 表示网关不静默裁剪历史；模型自身上下文容量仍需验收并明确报错。

`capacity` 记录实测并发、负载上下文和证据；`scheduling` 管理全局及各模型的并行疗程数。调度单元是画像 × seed：各单元独立写入 `courses/`，同一疗程内顺序推进。`fullcourse/<model>-seed<N>` 只链接这些隔离产物以沿用原生评分和表格格式；未完成/失败课程不会被发布成成功。

`services/server15.yaml` 仅保留旧本地 TTS/ASR 尝试的配置，不再被当前 benchmark 引用。旧尝试及旧音频保留；API 语音新运行根为 `exp/runs/2026-11-11_formal-voice-benchmark-api`，不混合两种语音服务的成绩。

## 三条评分路径

| `--route` | 生成 | 判官 |
|---|---|---|
| `text_text` | 文本模型，例如 `--target openai-text` | 千帆文本判官 |
| `voice_text` | 所选语音模型 | 千帆评语音会谈转录 |
| `voice_audio` | 所选语音模型 | Gemini 接收真实音频与转录 |
| `voice_both` | 所选语音模型，同一批会谈 | 上述两种独立评分，分行展示 |

不指定 route 时：文本模型选 `text_text`，语音模型选 `voice_both`。配置中的 `targets` 是本次语音矩阵；显式选择模型清单里的 `openai-text` 可走文本路径。未知模型、错误模态、继承配置和超出用途的会谈限制都会拒绝。

```bash
# 离线检查：不调用服务，但会保存展开的有效配置到忽略的运行目录
.venv/bin/python scripts/run_evaluation.py check --config configs/benchmarks/multisession_v1.yaml --target openai-realtime
.venv/bin/python scripts/run_evaluation.py check --config configs/benchmarks/smoke_v1.yaml --target openai-text --route text_text

# 完整矩阵：容量验收后并行画像/seed，判官暂存与评分串行
.venv/bin/python exp/2026-11-12_v2pro-voice-benchmark/run_matrix.py

# 单模型顺序入口；all 包含预检、生成、所选判官与结果表
.venv/bin/python scripts/run_evaluation.py all --config configs/benchmarks/multisession_v1.yaml --target openai-realtime --route voice_both

# 对已完成生成独立补评，不重新生成
.venv/bin/python scripts/run_evaluation.py judge-text --config configs/benchmarks/multisession_v1.yaml --target openai-realtime --route voice_text
.venv/bin/python scripts/run_evaluation.py judge-audio --config configs/benchmarks/multisession_v1.yaml --target openai-realtime --route voice_audio
```

所有这里的判官入口显式使用 v1.0 candidate；仓库全局默认仍是 v0.5。配置与服务验证不代表完整疗程完成。失败/缺失分数不补零；新服务器使用独立运行目录，旧尝试保留。

正式配置按 OPE-VB-12 保持 2 个生成 seed，文本和音频判官各 3 次独立评分；评分输入/指标不改变。配置身份不允许在续跑时被覆盖，评分前会再次核验来源哈希。

恢复记录：MiniCPM 任务启动器已集成严格的末尾 EOS/TTS hidden-state 对齐修复，部署必须包含 `tts_terminal_alignment.py`；原模型/上下文配置不变。Gemini 转录选项候选未通过真实验收，仅保留在实验目录，不属于当前可用正式配置。
