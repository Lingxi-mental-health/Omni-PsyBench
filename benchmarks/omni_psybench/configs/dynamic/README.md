# 原生动态配置示例

本目录供 `python -m omnieval.dynamic --config ...` 的独立调用和历史协议复现。正式批量评测从 `configs/benchmarks/` 进入；执行器不继承本目录示例。

- `dynamic_default` / `dynamic_smoke` / `dynamic_cbt_demo`：默认参数、离线冒烟、CBT 演示。
- `dynamic_realtime` / `dynamic_qwen_omni` / `dynamic_moss_live`：单一 provider 的接入示例，需要各自服务与凭证。
- `dynamic_mom_*`：旧妈妈画像的文本、语音、单/多场实验预设；轮数、来访者和结束协议不同，不与正式成绩合并。
- `voice_benchmark_text` / `voice_benchmark_voice`：原生课程协议的直接调用示例；当前正式协议的配置所有者是 `configs/protocols/cbt_multisession.yaml`。

这些示例内的历史地址和模型不代表当前部署。使用 server15 的五画像评测请选 `configs/benchmarks/multisession_v1.yaml`，单画像链路验证选 `configs/benchmarks/smoke_v1.yaml`。
