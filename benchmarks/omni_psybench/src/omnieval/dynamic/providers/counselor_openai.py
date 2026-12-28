"""OpenAI-compatible text counselor (design §4.1).

Wraps the existing ``omnieval.modalities.client.ChatClient`` — no new HTTP client is
introduced. The ChatClient is injected (built lazily by the registry from an
``omnieval.config.ModelSpec``) so importing this module needs no key/network.

Course protocol (OPE-VB-08/09): when the transport puts a rendered course template in
``ctx.meta["counselor_system"]`` it is used verbatim as the system prompt; otherwise
the legacy note-style prompt is kept byte for byte. ``response_extraction="think_split"``
returns only the spoken part and, with ``history_raw``, keeps the raw policy output
(``{tags}\n</think>\n\n{speech}``, the r-series training canon) in the model's own
history. A pending supervisor instruction (assisted close) is injected once as a
system message right before the next user turn.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from ..closure import closing_lead_note, counselor_session_note
from ..protocols import CounselorTurn, SessionClose, SessionContext, VisitorTurn
from .base import BaseProvider, usage_from_openai

_SYSTEM = (
    "你是一位专业、共情、遵循伦理的心理咨询师，正在进行多次会谈中的一次。"
    "请只用中文、以咨询师身份自然作答，每次只说一段话，不要扮演来访者，不要输出任何解释性元文本。"
)
RESPONSE_EXTRACTIONS = ("none", "think_split")
THINK_FORMATS = ("four_tag", "none")


def split_policy_output(content: str, reasoning: str) -> Tuple[str, str, str]:
    """``(spoken, history_raw, transcript_raw)`` for one assistant message.

    * server-side reasoning (``reasoning_content``): history keeps the training
      canon without a ``<think>`` opener, the transcript form carries the opener;
    * inline ``<think>…</think>``: speech is what follows the last ``</think>``;
    * plain text: all three are the text itself.
    """
    content = (content or "").strip()
    reasoning = (reasoning or "").strip()
    if reasoning:
        return content, f"{reasoning}\n</think>\n\n{content}", f"<think>{reasoning}</think>\n{content}"
    if "</think>" in content:
        spoken = content.split("</think>")[-1].strip()
        transcript = content if content.startswith("<think>") else "<think>" + content
        return spoken, content, transcript
    return content, content, content


class OpenAITextCounselor(BaseProvider):
    name = "openai_text"
    modality = "text"
    end_signal = "text"

    def __init__(self, client: Any, *, temperature: float = 0.6, response_extraction: str = "none",
                 history_raw: bool = False, think_format: str = "four_tag", style: str = "") -> None:
        # client: an omnieval.modalities.client.ChatClient (or compatible chat_text()).
        if response_extraction not in RESPONSE_EXTRACTIONS:
            raise ValueError(f"response_extraction must be one of {RESPONSE_EXTRACTIONS}, got {response_extraction!r}")
        if think_format not in THINK_FORMATS:
            raise ValueError(f"think_format must be one of {THINK_FORMATS}, got {think_format!r}")
        self.client = client
        self.temperature = temperature
        self.response_extraction = response_extraction
        self.history_raw = bool(history_raw)
        self.think_format = think_format
        self.style = style   # 2026-11-11: optional speaking-style rules appended to the system prompt (style ablation)
        self._messages: List[Dict[str, str]] = []
        # 2026-11-20 ：每轮 meta.prompt_new 记本轮新增的消息
        # （第 1 轮含 system；之后是上一轮咨询师回复 + 可能插入的 system + 本轮来访者），按顺序拼起来
        # 就是发给模型的完整 messages；meta.prompt_n 是本轮发出的条数，用来核对。只记增量，文件不会平方增长。
        self._logged = 0

    async def open_session(self, ctx: SessionContext) -> None:
        system = ctx.meta.get("counselor_system")
        if not system:
            system = _SYSTEM + (f"\n\n【说话方式要求】\n{self.style}" if self.style else "") + counselor_session_note(ctx)
        ctx.meta["counselor_system_sent"] = system
        self._messages = [{"role": "system", "content": system}]
        self._logged = 0

    async def respond(self, turn: VisitorTurn, ctx: SessionContext) -> CounselorTurn:
        lead = closing_lead_note(ctx)        # 2026-11-07: once, when the final session starts to close
        if lead:
            self._messages.append({"role": "system", "content": lead})
        pending = ctx.meta.pop("pending_instruction", None)
        if pending:
            self._messages.append({"role": "system", "content": str(pending)})
        self._messages.append({"role": "user", "content": turn.text})
        prompt_new = [dict(m) for m in self._messages[self._logged:]]
        prompt_n = len(self._messages)
        t0 = time.monotonic()
        if self.response_extraction == "think_split":
            message = await self.client.chat_message(self._messages, temperature=self.temperature)
            spoken, hist, raw = split_policy_output(message.get("content", ""), message.get("reasoning_content", ""))
            self._messages.append({"role": "assistant", "content": hist if self.history_raw else spoken})
            text = spoken
        else:
            text = await self.client.chat_text(self._messages, temperature=self.temperature)
            text = (text or "").strip()
            raw = ""
            self._messages.append({"role": "assistant", "content": text})
        # Only a request that was answered counts as logged: after a failed call the messages it
        # appended stay in the history and are reported with the next turn that is sent.
        self._logged = prompt_n
        latency_ms = int((time.monotonic() - t0) * 1000)
        usage = usage_from_openai(getattr(self.client, "last_usage", None))
        return CounselorTurn(
            text=text,
            raw=raw,
            latency_ms=latency_ms,
            usage=usage,
            meta={"provider": self.name, "model": getattr(self.client, "model", None),
                  "prompt_new": prompt_new, "prompt_n": prompt_n},
        )

    async def close_session(self, ctx: SessionContext) -> SessionClose:
        return SessionClose(reason="completed")

    async def aclose(self) -> None:
        aclose = getattr(self.client, "aclose", None)
        if callable(aclose):
            await aclose()
