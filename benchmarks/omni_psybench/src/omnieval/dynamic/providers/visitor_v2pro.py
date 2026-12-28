"""v2_pro 来访者（2026-11-10）。

Frozen copy of the upstream v2-pro visitor implementation.
（third_party/v2pro_visitor，来源见 SOURCE.txt）。一个 provider 实例对应一位来访者的
整段疗程：PatientCourse 跨会谈保留关系/阻抗残留、历次摘要、作业和慢变量。

每次会谈：begin_session → reset()（来访者先开口）→ step(咨询师的话)…；
会谈后由 run_runner 调 end_course_session(review) 写入摘要、作业和慢变量增量。
来访者模型是本地 vLLM 上的 Qwen3.5-9B（与上游生成配方相同）。
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..protocols import CounselorTurn, EndDecision, SessionContext, VisitorTurn
from ..profiles.profile_spec import ProfileSpec, SessionPlan
from .base import BaseProvider, ProviderError

_TP = Path(__file__).resolve().parents[4] / "third_party" / "v2pro_visitor"
FALLBACK_TEXT = "嗯……我说不太清。"
# The fallback line stands in for one unusable client answer. This many in a row means the
# client simulator is not working; the session is then a provider failure, not a counseling session.
MAX_CONSECUTIVE_FALLBACKS = 3


def _import_v2pro():
    if str(_TP) not in sys.path:
        sys.path.insert(0, str(_TP))
    import pool  # noqa: E402
    from user.patient_env.v2_pro.course import PatientCourse, Recap  # noqa: E402
    return pool, PatientCourse, Recap


def _recording(create, log: list):
    """Wrap the model request so the caller can tell a failed request from an invalid answer."""
    def call(*args: Any, **kwargs: Any) -> Any:
        try:
            result = create(*args, **kwargs)
        except Exception as exc:
            log.append(type(exc).__name__)
            raise
        log.append(None)
        return result
    return call


class V2ProVisitor(BaseProvider):
    name = "v2pro"
    modality = "text"

    def __init__(self, block: Dict[str, Any]) -> None:
        self.base_url = str(block.get("base_url") or "http://127.0.0.1:30011/v1")
        self.model = str(block.get("model") or "qwen3.5-9b")
        self.temperature = float(block.get("temperature", 0.8))
        self.max_turns = int(block.get("max_turns") or 40)
        self.cards_file = Path(str(block["cards_file"]))
        self.course = None
        self.trajectory: list = []
        self._pending_end = False
        self._fallback_streak = 0

    def _card(self, profile: ProfileSpec) -> Dict[str, Any]:
        pid = profile.profile_id.split("/", 1)[-1].replace("-", "_")
        cards = json.loads(self.cards_file.read_text(encoding="utf-8"))
        cards = cards.get("personas", cards) if isinstance(cards, dict) else cards
        for c in cards:
            if c.get("profile_id") == pid:
                return c
        raise KeyError(f"v2pro: card {pid} not in {self.cards_file}")

    def _ensure_course(self, profile: ProfileSpec) -> None:
        if self.course is not None:
            return
        pool, PatientCourse, _ = _import_v2pro()
        card = self._card(profile)
        raw = {k: v for k, v in card.items() if k in pool.POOL_KEYS}
        why = pool.v2_pro_ineligible(raw)
        if why:
            raise ValueError(f"v2pro: {card.get('profile_id')} ineligible: {why}")
        persona = pool.pool_persona_v2_pro(raw)
        self.course = PatientCourse(persona, client=None, model=self.model,
                                    temperature=self.temperature, max_turns=self.max_turns)

    async def _call(self, spoken: Optional[str]) -> VisitorTurn:
        from openai import OpenAI
        import httpx

        env = self.course.env

        api_calls: list = []     # per model request: None when it returned, else the exception name

        def invoke():
            with OpenAI(base_url=self.base_url, api_key="EMPTY", max_retries=0,
                        http_client=httpx.Client(trust_env=False, timeout=180)) as client:
                client.chat.completions.create = _recording(client.chat.completions.create, api_calls)
                env.client = client
                env._extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
                before = copy.deepcopy(env.state.outcome_dict())
                reply = env.reset() if spoken is None else env.step(spoken)
                return reply, before, env.state.outcome_dict()

        t0 = time.monotonic()
        try:
            reply, before, after = await asyncio.to_thread(invoke)
        except Exception as exc:  # 上游兜底：患者 JSON 三次都坏时给一句含混应答
            if type(exc).__name__ != "PatientResponseError":
                # The patient model service failed (connection, timeout, HTTP error). Report it as
                # a provider failure so the course stops on this session and can be resumed.
                raise ProviderError(f"v2pro patient model call failed: {type(exc).__name__}") from exc
            # The frozen client code retries failed model requests inside the same loop as invalid
            # answers and reports both as PatientResponseError. When the last request itself failed,
            # the patient model service is unavailable: that is a provider failure, never a client line.
            if api_calls and api_calls[-1] is not None:
                failed = sorted({name for name in api_calls if name})
                raise ProviderError("v2pro patient model call failed: " + ", ".join(failed)) from exc
            self._fallback_streak += 1
            if self._fallback_streak >= MAX_CONSECUTIVE_FALLBACKS:
                raise ProviderError(f"v2pro patient gave no valid answer {self._fallback_streak} turns in a row") from exc
            return VisitorTurn(text=FALLBACK_TEXT, meta={"provider": self.name, "fallback": str(exc)[:200],
                                                        "fallback_streak": self._fallback_streak})
        self._fallback_streak = 0
        return VisitorTurn(
            text=reply.patient_utterance, end=bool(reply.should_end_session),
            latency_ms=int((time.monotonic() - t0) * 1000),
            meta={"provider": self.name, "model": self.model, "state_before": before,
                  "state_after": after, "should_end_session": bool(reply.should_end_session)},
        )

    async def open_session(self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext) -> VisitorTurn:
        self._ensure_course(profile)
        self.course.begin_session()
        self._pending_end = False
        self._fallback_streak = 0
        return await self._call(None)

    async def prepare_session(self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext) -> None:
        """Counselor-first session: start the client's session without an opening line; its
        first utterance is the answer to the counselor's first turn."""
        self._ensure_course(profile)
        self.course.begin_session()
        self._pending_end = False
        self._fallback_streak = 0

    async def reply(self, counselor: CounselorTurn, ctx: SessionContext) -> VisitorTurn:
        if getattr(ctx, "hold_end", False):
            ctx.hold_end = False
        if self.course.env.turn >= self.course.env.max_turns:
            return VisitorTurn(text="", end=True, meta={"provider": self.name, "max_turns": True})
        return await self._call(counselor.text)

    def should_end(self, ctx: SessionContext) -> EndDecision:
        return EndDecision(end=False)

    def end_course_session(self, number: int, review: Dict[str, Any]) -> Dict[str, Any]:
        """会谈后：摘要/作业/慢变量增量喂回疗程（增量由 PatientCourse 自己截断）。"""
        _, _, Recap = _import_v2pro()
        if self.course is None or self.course.env is None:
            return {}
        rec = Recap(session_index=number, recap=str(review.get("recap") or ""),
                    homework=[str(h) for h in (review.get("homework") or [])][:5],
                    review={k: float(review.get(k) or 0.0)
                            for k in ("insight_delta", "distortion_delta", "negativity_carryover")})
        outcome = self.course.end_session(rec)
        snap = {"session": number, "review_applied": dict(rec.review), "outcome": outcome,
                "trajectory": self.course.trajectory()}
        self.trajectory.append(json.loads(json.dumps(snap, default=str)))
        return snap

    _COURSE_KEYS = ("session_index", "recaps", "homework", "carryover", "_prev_end", "surfacing")

    def export_state(self) -> Dict[str, Any]:
        """Cross-session patient state after a finished session (no in-session environment)."""
        if self.course is None:
            return {}
        return json.loads(json.dumps({"course": {k: getattr(self.course, k) for k in self._COURSE_KEYS},
                                      "trajectory": self.trajectory}, default=str))

    def restore_state(self, profile: ProfileSpec, state: Dict[str, Any]) -> None:
        """Rebuild the course of a resumed run from ``export_state`` of its last finished session."""
        course = (state or {}).get("course")
        if not isinstance(course, dict) or any(k not in course for k in self._COURSE_KEYS):
            raise ValueError("invalid v2pro visitor state")
        self._ensure_course(profile)
        self.course.session_index = int(course["session_index"])
        self.course.recaps = [str(r) for r in course["recaps"]]
        self.course.homework = [str(h) for h in course["homework"]]
        self.course.carryover = {k: float(v) for k, v in course["carryover"].items()}
        prev = course["_prev_end"]
        self.course._prev_end = None if prev is None else (float(prev[0]), float(prev[1]))
        self.course.surfacing = [dict(r) for r in course["surfacing"]]
        self.course.env = None
        self.trajectory = list(state.get("trajectory") or [])

    async def aclose(self) -> None:
        pass
