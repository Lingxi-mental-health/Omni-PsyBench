"""Provider Protocols + turn/context dataclasses (design §4).

Structural ``typing.Protocol`` contracts keep providers decoupled: the runner
depends only on these shapes, never on a concrete provider or HTTP client.
Pure-stdlib import (no keys/network) so CLI help and offline smoke stay light.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from .events import AudioRef, Usage
from .profiles.profile_spec import ProfileSpec, SessionPlan


@dataclass
class VisitorTurn:
    text: str
    audio_ref: Optional[AudioRef] = None
    end: bool = False            # visitor signals it wants to end the session
    # Optional per-call observability (defaults keep existing providers valid):
    # populated by LLM visitors so the transport can emit latency/usage on the
    # visitor_turn event, matching the counselor side (design §5.1).
    latency_ms: int = 0
    usage: Optional[Usage] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CounselorTurn:
    text: str
    audio_ref: Optional[AudioRef] = None
    latency_ms: int = 0
    usage: Optional[Usage] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    # Raw policy output (think block + speech) when the provider splits them;
    # "" means the provider returned speech only. Consumed by the course agents.
    raw: str = ""


@dataclass
class SessionClose:
    reason: str = "completed"
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EndDecision:
    end: bool
    reason: str = ""


@dataclass
class SessionContext:
    """Mutable per-session state shared with providers and the transport loop."""

    profile: ProfileSpec
    plan: SessionPlan
    session_index: int
    modality: str = "text"
    turn_budget: int = 24
    seed: int = 0
    # Running dialogue as (role, text): role in {"counselor", "client"}.
    history: List[Any] = field(default_factory=list)
    turn_count: int = 0          # counselor turns emitted so far
    crisis: bool = False
    # Crisis cues observed this session: [{"turn": n, "cue_text": ...}]. Recording
    # is decoupled from interruption — the loop only stops on crisis when
    # explicitly configured (design: crisis is a scored outcome, not a flow gate).
    crisis_events: List[Dict[str, Any]] = field(default_factory=list)
    # Goal-driven ending (design §8 改动五): set by the transport's goal check.
    wrap_up: bool = False               # steer the visitor toward a natural close
    goal_reached: Optional[bool] = None  # None = never judged this session
    goal_rationale: str = ""
    # 2026-11-06 closure options (see dynamic/closure.py); both default off.
    final_session: bool = False          # last planned session, announced as such
    prior_record: str = ""               # earlier sessions' dialogue for the counselor
    hold_end: bool = False               # an end request came too early; visitor keeps talking
    closing_lead: bool = False           # 2026-11-07 final session: client tried to leave early; counselor leads the close
    meta: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CounselorProvider(Protocol):
    name: str
    modality: str  # "text" | "audio" | "realtime"

    async def open_session(self, ctx: SessionContext) -> None: ...
    async def respond(self, turn: VisitorTurn, ctx: SessionContext) -> CounselorTurn: ...
    async def close_session(self, ctx: SessionContext) -> SessionClose: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class VisitorProvider(Protocol):
    name: str

    # Optional ``prepare_session(plan, profile, ctx)``: set the persona up without
    # speaking, for counselor-first sessions (course protocol). Checked by hasattr.

    async def open_session(
        self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext
    ) -> VisitorTurn: ...
    async def reply(self, counselor: CounselorTurn, ctx: SessionContext) -> VisitorTurn: ...
    def should_end(self, ctx: SessionContext) -> EndDecision: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class SpeechAdapter(Protocol):
    # Optional prepare_session(ctx): bind a profile voice before its first TTS.
    name: str

    async def tts(self, text: str, voice: str) -> Optional[AudioRef]: ...
    async def stt(self, audio: AudioRef) -> str: ...
    async def aclose(self) -> None: ...
