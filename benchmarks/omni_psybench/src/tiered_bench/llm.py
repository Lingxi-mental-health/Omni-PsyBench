"""LLM 封装:model spec 字符串 → complete_fn(system, user) -> text。

复用 omnieval.config.parse_model_spec(本仓内部复用,允许);
所有业务模块只依赖 complete_fn 可调用协议,便于测试注入。
parse_llm_json:LLM JSON 响应的容错解析(全包公用;2026-08-13 自 rewrite/engine 迁入)。
注意:omnieval 侧另有 jsonutil.extract_json_object(LLM 修复重试)与 aux_llm.parse_json_loose
(失败返 None),三者失败语义不同、不可互换——新代码请先复用这三个之一,勿再造第四个。
with_retry:各阶段统一的重试样板(返回 (result|None, last_err),失败处置留给调用点)。
"""
from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable, Optional, Tuple

CompleteFn = Callable[[str, str], Awaitable[str]]

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_llm_json(text: str) -> dict:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    try:
        # 字符串里裸换行/裸控制字符 → strict=False 容忍(合法 JSON 不受影响)
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        # 非法反斜杠转义(如 \囧)→ 转成字面反斜杠后重试
        repaired = re.sub(r'\\(?![\\/"bfnrtu])', r"\\\\", cleaned)
        return json.loads(repaired, strict=False)


async def with_retry(
    factory: Callable[[int], Awaitable[Any]], attempts: int = 2,
) -> Tuple[Any, Optional[Exception]]:
    """执行 factory(attempt_index),异常时重试;返回 (结果或 None, 最后一次异常)。

    attempt_index 从 0 起,供调用方做逐次扰动(如 grounding 的 seed+attempt*1000)。
    """
    err: Optional[Exception] = None
    for a in range(attempts):
        try:
            return await factory(a), None
        except Exception as exc:  # noqa: BLE001 - 重试语义即捕获一切
            err = exc
    return None, err


def make_complete_fn(model: str, temperature: float = 0.3) -> CompleteFn:
    import openai

    from omnieval.config import parse_model_spec

    spec = parse_model_spec(model)
    client = openai.AsyncOpenAI(api_key=spec.api_key or "EMPTY", base_url=spec.base_url)

    async def complete(system: str, user: str) -> str:
        resp = await client.chat.completions.create(
            model=spec.model, temperature=temperature,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""

    return complete
