"""JSON 抽取/解析与"调用即解析（含一次修复重试）"辅助。

统一封装 prompts_cn 各 judge prompt 的严格 JSON 输出解析，等价于 psycheval
``core/base.py::chat_api`` 的两段式（首次尝试 + JSON 修复）逻辑。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

_REPAIR_SYSTEM = "你是一个严格的 JSON 修复器。只返回合法 JSON 对象文本，不要任何解释或 Markdown。"


def extract_json_object(text: str) -> str:
    """截取首个 ``{`` 到末个 ``}`` 之间的子串。"""
    candidate = (text or "").strip()
    left = candidate.find("{")
    right = candidate.rfind("}")
    if left != -1 and right != -1 and left < right:
        return candidate[left : right + 1].strip()
    return candidate


def loads_object(text: str) -> Dict[str, Any]:
    obj = json.loads(extract_json_object(text))
    if not isinstance(obj, dict):
        raise ValueError("顶层 JSON 必须是对象")
    return obj


async def call_json(
    client: Any,
    messages: List[Dict[str, Any]],
    *,
    temperature: float = 0.0,
    response_format: Optional[Dict[str, Any]] = None,
    max_repair: int = 1,
) -> Tuple[Dict[str, Any], List[str]]:
    """调用模型并解析为 JSON 对象；失败则用修复 prompt 再试。返回 (对象, 原始输出列表)。"""
    raws: List[str] = []
    last_err: Optional[Exception] = None
    current = messages
    for _ in range(max_repair + 1):
        raw = await client.chat_text(current, response_format=response_format, temperature=temperature)
        raws.append(raw)
        try:
            return loads_object(raw), raws
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            current = [
                {"role": "system", "content": _REPAIR_SYSTEM},
                {"role": "user", "content": extract_json_object(raw)},
            ]
    raise ValueError(f"模型输出非合法 JSON（已修复重试）: {last_err}")
