"""Offline deterministic counselor provider (design §9).

Emits fixed, seed-stable counselor turns keyed to the session stage/skills — no
network, zero cost. Responds to each visitor turn with a canned, plausible
counselor utterance so the generated transcript parses and role-normalizes
unambiguously.
"""

from __future__ import annotations

from typing import List

from ..events import Usage
from ..protocols import CounselorTurn, SessionClose, SessionContext, VisitorTurn
from .base import BaseProvider

# Canned counselor turns cycled per session; the opening turn carries the
# unambiguous "咨询师" self-introduction marker the scorer's heuristic keys on.
_OPENERS = [
    "你好，我是这里的咨询师，我们的谈话会为你保密。你愿意先说说最近的情况吗？",
    "谢谢你上次的坦诚。这周你有没有注意到自己的想法有什么变化？",
    "很高兴看到你的进步。今天我们来一起回顾并巩固这些改变，好吗？",
]

_FOLLOWUPS = [
    "我能感受到你现在的不容易。可以多讲讲当时的感受吗？",
    "你提到的这个想法，我们一起来看看它是否总是成立，好吗？",
    "听起来你已经能用更平衡的角度看待它了，这很难得。",
    "今天我们就聊到这里，下次继续。记得照顾好自己。",
]


class ReplayCounselor(BaseProvider):
    name = "replay"
    modality = "text"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._opened = False
        self._followup_idx = 0

    async def open_session(self, ctx: SessionContext) -> None:
        self._opened = True
        self._followup_idx = 0

    async def respond(self, turn: VisitorTurn, ctx: SessionContext) -> CounselorTurn:
        # First counselor turn of the session → opener keyed to session position.
        if ctx.turn_count == 0:
            idx = min(max(ctx.session_index - 1, 0), len(_OPENERS) - 1)
            text = _OPENERS[idx]
        else:
            text = _FOLLOWUPS[self._followup_idx % len(_FOLLOWUPS)]
            self._followup_idx += 1
        # Zero cost, deterministic; report explicit zero usage.
        return CounselorTurn(text=text, latency_ms=0, usage=Usage(0, 0, 0.0))

    async def close_session(self, ctx: SessionContext) -> SessionClose:
        return SessionClose(reason="replay_complete")
