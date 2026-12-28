"""会话阶段判定：用 LLM 把每个 session 归类到 S1 / S2 / S3。

注意：prompts_cn/perception/stage.txt 是 session 内 5 段微阶段识别，与此处的三段
治疗阶段（评估与个案概念化 / 核心干预 / 巩固与复发预防）不同，故单独使用
prompts_cn/stage_router/session_stage.txt。
"""

from __future__ import annotations

from typing import Any, Tuple

from omnieval.jsonutil import call_json
from omnieval.prompt_loader import load_and_render

VALID_STAGES = ("S1", "S2", "S3")
STAGE_PROMPT = "stage_router/session_stage.txt"


def _fallback_stage(session_index: int, total_sessions: int) -> str:
    """位置兜底：首次=S1，末次=S3，其余=S2。"""
    if total_sessions <= 1 or session_index <= 1:
        return "S1"
    if session_index >= total_sessions:
        return "S3"
    return "S2"


async def classify_stage(
    client: Any,
    prompts_root: str,
    diag: str,
    session_index: int,
    total_sessions: int,
    prompt_file: str = STAGE_PROMPT,
) -> Tuple[str, str]:
    """返回 (stage, reason)。解析失败或非法值时用位置兜底。"""
    prompt = load_and_render(
        prompts_root,
        prompt_file,
        diag=diag,
        session_index=session_index,
        total_sessions=total_sessions,
    )
    try:
        obj, _ = await call_json(client, [{"role": "user", "content": prompt}])
        stage = str(obj.get("stage", "")).strip().upper()
        reason = str(obj.get("reason", "")).strip()
        if stage not in VALID_STAGES:
            stage = _fallback_stage(session_index, total_sessions)
            reason = f"(模型返回非法阶段，按位置兜底) {reason}".strip()
        return stage, reason
    except Exception as exc:  # noqa: BLE001
        return _fallback_stage(session_index, total_sessions), f"(阶段判定失败，按位置兜底: {exc})"
