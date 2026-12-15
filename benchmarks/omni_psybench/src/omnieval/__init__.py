"""Lyncia-OmniPsychoEval — 多模态咨询师 Agent 文本评测流水线。

按 plan/OmniPsyEval_多模态咨询师_Agent_评测标准设计.md 的三阶段框架，用 prompts_cn 的
LLM judge prompt 对 dataset/ 的匿名咨询转录逐 session 打分。

- 模型后端：OpenRouter 或本地 vLLM（模型 spec 形如 MODEL_NAME@host:port）。
- 模态：text=转录（默认）；audio=挂 record.mp3（input_audio 预留接口）。
- 支持单/多 session、增量追加（往已有目录补评新 session）；每次任务有 run_id + task_id 可追溯。

编程入口：
    from omnieval import evaluate, add_session
    evaluate(model="Qwen3.5-35B-A3B@host:port", visitors=["美慧"], sessions=[1], metrics=["WAI"])
    add_session(model=..., visitor="美慧", session=4, run_dir="outputs/eval_..._ab12cd34")
"""

from .api import add_session, evaluate, evaluate_config  # noqa: E402
from .config import EvalConfig, load_config  # noqa: E402

__version__ = "0.1.3"
__all__ = ["evaluate", "add_session", "evaluate_config", "EvalConfig", "load_config"]
