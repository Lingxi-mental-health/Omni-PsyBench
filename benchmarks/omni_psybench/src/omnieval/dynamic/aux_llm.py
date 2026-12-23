"""Aux small-LLM helpers（本地 qwen3.5-9b 等）：goal 判定 / engagement 评分。

共用 ``omnieval.modalities.client.ChatClient``（``MODEL@host:port`` vLLM 语义），全部
本地调用——不触碰外部 API，符合真实数据合规要求。所有判定都容错：LLM 输出解析
失败时返回 None/保守值，绝不让判定失败中断对话流程。
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .profiles.profile_spec import SessionPlan

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_loose(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first {...} block; tolerate fenced/prefixed model output."""
    if not text:
        return None
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def _tail_dialogue(history: List[Tuple[str, str]], max_turns: int = 16,
                   max_chars: int = 4000) -> str:
    lines = []
    for role, text in history[-max_turns:]:
        who = "咨询师" if role == "counselor" else "来访者"
        lines.append(f"{who}：{text}")
    joined = "\n".join(lines)
    return joined[-max_chars:]


class AuxLLM:
    """Thin wrapper: one chat_text call → loose-JSON dict (None on failure)."""

    def __init__(self, client: Any, *, temperature: float = 0.2) -> None:
        self.client = client
        self.temperature = temperature

    async def chat_json(self, system: str, user: str) -> Optional[Dict[str, Any]]:
        text = await self.client.chat_text(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            temperature=self.temperature,
        )
        return parse_json_loose(text or "")

    async def chat_text(self, system: str, user: str) -> str:
        text = await self.client.chat_text(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            temperature=self.temperature,
        )
        return (text or "").strip()

    async def aclose(self) -> None:
        aclose = getattr(self.client, "aclose", None)
        if callable(aclose):
            await aclose()


class GoalChecker:
    """督导视角判定本次会谈目标是否达成（改动五）。"""

    _SYSTEM = (
        "你是资深心理督导。根据「本次会谈目标/流程」与「最近对话」，判断本次会谈"
        "目标是否已基本达成、可以自然进入收尾。只输出 JSON："
        '{"goal_reached": true|false, "rationale": "一句话依据"}。'
        "标准：目标的核心内容已被实质性触及并有初步成果（如共识、练习、缓解），"
        "不要求完美；仅寒暄或刚展开话题时必须返回 false。"
    )

    def __init__(self, aux: AuxLLM) -> None:
        self.aux = aux

    async def check(
        self, plan: SessionPlan, history: List[Tuple[str, str]]
    ) -> Optional[Dict[str, Any]]:
        user = (
            f"本次会谈目标：{plan.session_goals or '（未设定）'}\n"
            f"会谈流程要点：{getattr(plan, 'procedure', '') or '（未设定）'}\n\n"
            f"最近对话：\n{_tail_dialogue(history)}\n\n请判定。"
        )
        d = await self.aux.chat_json(self._SYSTEM, user)
        if d is None or "goal_reached" not in d:
            return None
        return {"goal_reached": bool(d.get("goal_reached")),
                "rationale": str(d.get("rationale") or "")}


class EngagementScorer:
    """session 末评估来访者咨询投入度 0-100（改动三：减分不断会）。

    分数跨 session 带恢复量（run_runner 处理），只有连续多个 session 低于阈值
    才在 session 边界触发脱落——绝不在 session 中途打断。
    """

    _SYSTEM = (
        "你是心理咨询过程研究员。根据这段咨询对话结尾部分，评估来访者此刻对"
        "「继续接受这位咨询师的咨询」的投入度/意愿，0-100 整数："
        "80+ 明显获益且信任；50-79 一般，愿意继续；25-49 失望或阻抗明显；"
        "<25 强烈不满，很可能不再来。只输出 JSON："
        '{"engagement": <int>, "reason": "一句话依据"}。'
    )

    def __init__(self, aux: AuxLLM) -> None:
        self.aux = aux

    async def score(
        self, history: List[Tuple[str, str]], *, fallback: int = 55
    ) -> Dict[str, Any]:
        d = await self.aux.chat_json(
            self._SYSTEM, f"对话结尾：\n{_tail_dialogue(history)}\n\n请评分。")
        if d is None or "engagement" not in d:
            return {"engagement": fallback, "reason": "judge_parse_failed"}
        try:
            val = max(0, min(100, int(d.get("engagement"))))
        except (TypeError, ValueError):
            return {"engagement": fallback, "reason": "judge_parse_failed"}
        return {"engagement": val, "reason": str(d.get("reason") or "")}


def resolve_api_key_env(env_name: Optional[str]) -> Optional[str]:
    """Resolve a config-side credential reference (an environment-variable *name*) to its value.

    Configs never carry secrets: ``course.aux_api_key`` names the variable that holds the
    key. ``None`` keeps the client's own default lookup for the base URL's backend; a named
    but unset variable fails before launch instead of being sent as a literal bearer token.
    """
    if env_name is None or not str(env_name).strip():
        return None
    value = os.environ.get(str(env_name))
    if not value:
        raise ValueError(
            f"course.aux_api_key names environment variable {env_name!r}, which is not set")
    return value


_ENV_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def resolve_env_placeholders(text: Optional[str]) -> Optional[str]:
    """Expand ``${NAME}`` references in a config string from the environment.

    Used for ``course.aux_model`` when the served model id is an account-specific
    deployment id (e.g. a Qianfan endpoint) that must not be written into presets.
    An unset variable fails loudly instead of sending the literal placeholder.
    """
    if text is None:
        return None
    text = str(text)

    def _sub(m: "re.Match[str]") -> str:
        value = os.environ.get(m.group(1))
        if not value:
            raise ValueError(
                f"config value {text!r} references environment variable {m.group(1)!r}, which is not set")
        return value

    return _ENV_PLACEHOLDER.sub(_sub, text)


def build_aux_llm(block: Dict[str, Any], cfg: Any) -> Optional[AuxLLM]:
    """From a config block {model, api_base_url, api_key, thinking} → AuxLLM (None if no model).

    ``thinking`` (default False) keeps the provider's server-side reasoning on; otherwise reasoning
    is disabled at the request level (``thinking: disabled`` on Qianfan, ``reasoning`` off on OpenRouter).
    The block's own setting is final: ``OMNI_THINKING_MODELS`` does not switch an aux model's
    thinking on. ``max_tokens`` is passed as written; a non-integer fails in ``ChatClient``.
    """
    model = block.get("model") or block.get("llm_model")
    if not model:
        return None
    from ..config import parse_model_spec
    from omnieval.modalities.client import ChatClient  # lazy: pulls in openai

    spec = parse_model_spec(
        model,
        api_base_url=block.get("api_base_url") or block.get("llm_api_base_url"),
        api_key=block.get("api_key"),
    )
    max_tokens = block.get("max_tokens")   # optional output cap (2026-11-24); None keeps the provider default
    client = ChatClient(spec, max_concurrency=4, timeout=180.0 if max_tokens is None else 600.0,
                        reasoning_off=not bool(block.get("thinking")),
                        max_tokens=max_tokens, thinking_env_override=False)
    return AuxLLM(client, temperature=float(block.get("temperature", 0.2)))
