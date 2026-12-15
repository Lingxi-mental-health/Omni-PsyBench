"""高层封装：把「模型 / 模态 / 单·多 session / 增量」收敛为两个同步函数。

- ``evaluate(...)``：通用入口，等价于组装 EvalConfig 后跑一次编排，返回含 run_id/task_id 的 summary。
- ``add_session(...)``：增量便捷封装——往已有运行目录追加一个新 session（沿用其 run_id，分得新 task_id）。

真实咨询数据默认走本地 vLLM（隐私）；OpenRouter 仅限已授权的脱敏/对照实验。
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Union

from .config import EvalConfig, load_config
from omnieval.evaluation.orchestrator import run_eval


def evaluate(
    *,
    model: Optional[str] = None,
    mode: Optional[str] = None,
    visitors: Optional[List[str]] = None,
    sessions: Optional[List[int]] = None,
    metrics: Optional[List[str]] = None,
    data_root: Optional[str] = None,
    output_root: Optional[str] = None,
    run_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    run_id: Optional[str] = None,
    task_id: Optional[str] = None,
    resume: bool = True,
    overwrite: bool = False,
    config: Optional[str] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """跑一次评测并返回 summary（含 run_id / task_id / scored）。

    model=None 时用配置默认模型；visitors/sessions=None 时评全部（多 session 批量）。
    额外 EvalConfig 字段可经 **overrides 传入（如 share_context=False、rps=12）。
    """
    opts: Dict[str, Any] = {
        "api_model": model,
        "mode": mode,
        "visitor_select": visitors,
        "session_select": sessions,
        "metrics": metrics,
        "data_root": data_root,
        "output_root": output_root,
        "run_dir": run_dir,
        "run_name": run_name,
        "run_id": run_id,
        "task_id": task_id,
        "resume": resume,
        "overwrite": overwrite,
        **overrides,
    }
    cfg = load_config(config, {k: v for k, v in opts.items() if v is not None})
    return asyncio.run(run_eval(cfg))


def add_session(
    *,
    visitor: str,
    session: Union[int, List[int]],
    run_dir: str,
    model: Optional[str] = None,
    mode: Optional[str] = None,
    metrics: Optional[List[str]] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """增量：往已有运行目录 run_dir 追加一位来访者的新 session（前序结果复用）。

    只对给定 session 打分，前序 session 仅作上下文并参与报告聚合；沿用该目录 run_id、分得新 task_id。
    """
    sessions = [session] if isinstance(session, int) else list(session)
    return evaluate(
        model=model, mode=mode, visitors=[visitor], sessions=sessions,
        metrics=metrics, run_dir=run_dir, resume=True, **overrides,
    )


def evaluate_config(cfg: EvalConfig) -> Dict[str, Any]:
    """已有 EvalConfig 时的同步入口。"""
    return asyncio.run(run_eval(cfg))
