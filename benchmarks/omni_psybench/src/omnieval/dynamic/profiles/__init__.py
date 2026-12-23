"""Profile adapters: external corpus JSON → corpus-agnostic ProfileSpec."""

from .profile_spec import ProfileSpec, SessionPlan, stage_for_position
from .psycheval_profile import (
    load_profile,
    load_profiles,
    profile_from_dict,
    resolve_profile_path,
)

__all__ = [
    "ProfileSpec",
    "SessionPlan",
    "stage_for_position",
    "load_profile",
    "load_profiles",
    "profile_from_dict",
    "resolve_profile_path",
]
