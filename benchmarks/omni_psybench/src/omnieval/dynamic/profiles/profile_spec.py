"""Canonical ProfileSpec + SessionPlan dataclasses (design §5.4).

A ProfileSpec is provider-agnostic seed material for the visitor agent and the
between-session arc. It is produced by an adapter (e.g. ``psycheval_profile``)
from an external corpus, but carries no coupling to that corpus's file layout.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SessionPlan:
    """One planned counseling session for the visitor agent to enact."""

    session_number: int
    stage: str  # S1 | S2 | S3 (position-derived; scorer re-classifies after generation)
    session_goals: str = ""
    suggest_skills: List[str] = field(default_factory=list)
    # Free-form per-session seed carried from the source corpus (summary, last state…).
    notes: str = ""
    # 本次会谈的流程要点（议程→工作→小结…），供目标判定与人设参考（改动五）。
    procedure: str = ""
    # Runtime-injected visitor-facing context（长期记忆摘要、间隔生活事件、
    # 咨询投入度）；语料备注 notes 不进入人设，这个字段才进入（改动二/三）。
    visitor_context: str = ""
    # 2026-11-10 阶段脚手架：咨询师看到的目标（空则沿用 session_goals）；是否疗程最后一次。
    counselor_goals: str = ""
    final: bool = False
    # What the client wants to talk about, in the client's terms. Under the course protocol
    # ``session_goals`` is the counselor's focus list (incl. stage-gate checklist items) and must
    # not reach the persona; empty = legacy behavior (the persona is shown ``session_goals``).
    visitor_goals: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SessionPlan":
        return cls(
            session_number=int(d["session_number"]),
            stage=str(d.get("stage") or "S1"),
            session_goals=str(d.get("session_goals") or ""),
            suggest_skills=list(d.get("suggest_skills") or []),
            notes=str(d.get("notes") or ""),
            procedure=str(d.get("procedure") or ""),
            visitor_context=str(d.get("visitor_context") or ""),
            counselor_goals=str(d.get("counselor_goals") or ""),
            final=bool(d.get("final", False)),
            visitor_goals=str(d.get("visitor_goals") or ""),
        )


@dataclass
class ProfileSpec:
    """Client profile seeding the visitor agent across a multi-session arc."""

    profile_id: str            # e.g. "cbt/1"
    theoretical: str           # e.g. "cbt"
    client_info: Dict[str, Any] = field(default_factory=dict)
    global_plan: List[str] = field(default_factory=list)
    session_plans: List[SessionPlan] = field(default_factory=list)

    @property
    def n_sessions(self) -> int:
        return len(self.session_plans)

    @property
    def client_name(self) -> str:
        traits = self.client_info.get("static_traits") or {}
        if isinstance(traits, dict) and traits.get("name"):
            return str(traits["name"])
        return self.client_info.get("name") or self.profile_id

    def visitor_key(self) -> str:
        """Directory-safe key used for the generated visitor tree.

        ``discover_visitors`` parses ``visitor-<id>_<name>``; we mirror that so
        the untouched scorer picks up generated transcripts with no change.
        """
        safe_id = self.profile_id.replace("/", "-").replace(" ", "-")
        return f"visitor-{safe_id}_{self.client_name}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["session_plans"] = [p.to_dict() for p in self.session_plans]
        d["n_sessions"] = self.n_sessions
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ProfileSpec":
        return cls(
            profile_id=str(d["profile_id"]),
            theoretical=str(d.get("theoretical") or ""),
            client_info=dict(d.get("client_info") or {}),
            global_plan=list(d.get("global_plan") or []),
            session_plans=[SessionPlan.from_dict(p) for p in (d.get("session_plans") or [])],
        )


def stage_for_position(session_number: int, n_sessions: int) -> str:
    """Position-derived stage: first third=S1, last third=S3, middle=S2.

    Matches the scorer's own position fallback intent (first=S1, last=S3); the
    scorer re-classifies after generation, so this is only an initial seed.
    """
    if n_sessions <= 1 or session_number <= 1:
        return "S1"
    if session_number >= n_sessions:
        return "S3"
    third = max(1, n_sessions // 3)
    if session_number <= third:
        return "S1"
    if session_number > n_sessions - third:
        return "S3"
    return "S2"
