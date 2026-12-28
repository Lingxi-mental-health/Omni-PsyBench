"""Offline deterministic visitor provider (design §9).

Emits fixed, seed-stable client turns derived from the ProfileSpec — no network,
zero cost. Turns are canned per session so the generated transcript is identical
run-to-run given the same seed and profile.
"""

from __future__ import annotations

from typing import List

from ..profiles.profile_spec import ProfileSpec, SessionPlan
from ..protocols import CounselorTurn, EndDecision, SessionContext, VisitorTurn
from .base import BaseProvider


def _canned_client_turns(profile: ProfileSpec, plan: SessionPlan) -> List[str]:
    """Deterministic client utterances seeded from the profile/plan.

    Kept short and stable; content is derived (not random) so smoke output is
    byte-stable. The opening turn states the main problem; a follow-up references
    a core belief; a closing turn acknowledges the session goal.
    """
    info = profile.client_info or {}
    main_problem = str(info.get("main_problem") or "我最近有些困扰。")
    beliefs = info.get("core_beliefs") or []
    belief = str(beliefs[0]) if beliefs else "我担心自己做得不够好。"
    goal = plan.session_goals or "希望能有所改善。"
    return [
        f"你好，老师。{main_problem}",
        f"我总是会想：{belief}",
        f"关于本次的目标（{goal}），我愿意试试看。",
        "好的，谢谢老师，我明白了。",
    ]


class ReplayVisitor(BaseProvider):
    name = "replay"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._turns: List[str] = []
        self._idx = 0

    async def prepare_session(self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext) -> None:
        """Counselor-first sessions: seed the canned turns without speaking."""
        self._turns = _canned_client_turns(profile, plan)
        self._idx = 0

    async def open_session(
        self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext
    ) -> VisitorTurn:
        self._turns = _canned_client_turns(profile, plan)
        self._idx = 0
        text = self._turns[self._idx]
        self._idx += 1
        return VisitorTurn(text=text)

    async def reply(self, counselor: CounselorTurn, ctx: SessionContext) -> VisitorTurn:
        if self._idx < len(self._turns):
            text = self._turns[self._idx]
            self._idx += 1
            end = self._idx >= len(self._turns)
            return VisitorTurn(text=text, end=end)
        # Exhausted canned turns → end.
        return VisitorTurn(text="（来访者示意本次会谈可以结束了。）", end=True)

    def should_end(self, ctx: SessionContext) -> EndDecision:
        if self._idx >= len(self._turns):
            return EndDecision(end=True, reason="replay_exhausted")
        return EndDecision(end=False)
