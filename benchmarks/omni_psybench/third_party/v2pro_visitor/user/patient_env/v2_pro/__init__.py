"""PatientEnv v2_pro: v2_tuned for every PsychEval school, with state-gated content surfacing.

Built on the native ``..v2_tuned`` package, which stays byte-identical: same
requests, dynamics, parameters and cross-session course. v2_pro adds

- school adaptation (:mod:`.profile`, :mod:`.persona`): cbt / bt / het / pdt / pmt
  cases map onto the native prompt template, only 【心里压着的事】 differs;
- content surfacing (:mod:`.env`): what happened is always shown, half-felt material
  after the client has felt safe in the session, formulated material at high insight.

Design: user/docs/patient-env/V2_PRO_DESIGN.md.
"""
from .course import CoursePatientAdapter, PatientCourse
from .env import SYSTEM_RULES, PatientEnvV2Pro
from .persona import persona_from_case, surfacing_counts

__all__ = ["CoursePatientAdapter", "PatientCourse", "PatientEnvV2Pro", "SYSTEM_RULES", "persona_from_case",
           "surfacing_counts"]
