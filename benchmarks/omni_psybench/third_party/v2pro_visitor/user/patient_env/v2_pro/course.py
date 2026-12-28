"""v2_pro course: native v2_tuned PatientCourse / CoursePatientAdapter with PatientEnvV2Pro sessions.

Cross-session behaviour is native v2_tuned: slow-variable carryover from the
counselor reflect, review clipping, alliance/resistance residual, recaps and
homework. Only the per-session environment class changes, and each finished
session's surfacing record is kept for the run trajectory.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..v2_tuned.course import course as _native_course
from ..v2_tuned.course.bridge import CoursePatientAdapter as _NativeAdapter
from ..v2_tuned.course.course import Recap
from ..v2_tuned.profile_init import cross_session_init
from .env import PatientEnvV2Pro
from .persona import validate

__all__ = ["CoursePatientAdapter", "PatientCourse", "Recap"]


class PatientCourse(_native_course.PatientCourse):
    """Native course over PatientEnvV2Pro; ``persona`` is a v2_pro persona (see persona_from_case)."""

    def __init__(self, persona: Dict[str, Any], **kwargs: Any) -> None:
        validate(persona)  # fail before the first request
        super().__init__(persona, **kwargs)
        self.surfacing: List[Dict[str, Any]] = []

    def begin_session(self) -> PatientEnvV2Pro:
        """Native begin_session with the environment class swapped; nothing else differs."""
        self.session_index += 1
        self.env = PatientEnvV2Pro(
            self.persona, client=self.client, model=self.model,
            temperature=self.temperature, max_tokens=self.max_tokens,
            max_turns=self.max_turns, session_index=self.session_index,
            carryover=dict(self.carryover),
            history_recaps=list(self.recaps),
            homework=list(self.homework),
            update_rule=self.update_rule)
        if self._prev_end is not None:
            self.env.state.alliance = cross_session_init(self.env.state.alliance, self._prev_end[0], self.gap_weeks)
            self.env.state.resistance = cross_session_init(
                self.env.state.resistance, self._prev_end[1], self.gap_weeks)
            self.env._init_snapshot = self.env.state.outcome_dict()
        return self.env

    def end_session(self, recap: Recap) -> dict:
        assert isinstance(self.env, PatientEnvV2Pro), "begin_session() first"
        self.surfacing.append(self.env.surfacing_record())
        return super().end_session(recap)

    def trajectory(self) -> dict:
        return {**super().trajectory(), "surfacing": [dict(r) for r in self.surfacing]}


class CoursePatientAdapter(_NativeAdapter):
    """Native T3 / natural-v02 adapter; the course it drives is the v2_pro course."""

    def __init__(self, persona_v2_pro: Dict[str, Any], *, client: Any, model: str,
                 temperature: float = 0.8, gap_weeks: float = 1.0, max_turns: int = 30, **kwargs: Any) -> None:
        super().__init__(persona_v2_pro, client=client, model=model, temperature=temperature,
                         gap_weeks=gap_weeks, max_turns=max_turns, **kwargs)
        self.course = PatientCourse(persona_v2_pro, client=client, model=model, temperature=temperature,
                                    gap_weeks=gap_weeks, max_turns=max_turns)
