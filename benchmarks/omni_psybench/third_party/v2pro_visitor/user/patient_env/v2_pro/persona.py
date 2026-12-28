"""v2_pro persona: one PsychEval case (any school) as the dict PatientEnvV2Pro and its callers read.

A v2_pro persona carries the original case unchanged under ``client_info`` plus the
numeric-initialization view under the native field names (``medical_history``,
``growth_experiences``, ``core_beliefs``, ``distortion_types``, ``difficulty``).
Native ``init_state_from_profile`` (the patient's and the T3 generator's) reads only
that view, so both start from the same numbers; the prompt never shows it. What the
prompt shows is derived from ``client_info`` by :mod:`.profile`.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional

from .profile import cbt_distortion_types, native_profile

MODALITIES = ("cbt", "bt", "het", "pdt", "pmt")
DIFFICULTIES = ("easy", "medium", "hard")
INIT_KEYS = ("medical_history", "growth_experiences", "core_beliefs", "distortion_types", "difficulty")


def init_view(modality: str, client_info: Mapping[str, Any], difficulty: str) -> Dict[str, Any]:
    """Native-named fields for numeric initialization; scores stay raw here and only here."""
    traits = client_info.get("static_traits")
    if not isinstance(traits, dict):
        raise ValueError("patient profile requires static_traits")
    view: Dict[str, Any] = {"medical_history": traits.get("medical_history", ""),
                            "growth_experiences": copy.deepcopy(client_info.get("growth_experiences", [])),
                            "core_beliefs": copy.deepcopy(client_info.get("core_beliefs", [])),
                            # Persona-pool CBT profiles list every chain's cognitive_pattern here; PsychEval
                            # CBT cases keep it per situation. Other schools have no such field.
                            "distortion_types": cbt_distortion_types(client_info) if modality == "cbt" else [],
                            "difficulty": difficulty}
    if not isinstance(view["medical_history"], str):
        raise ValueError("patient medical_history must be text")
    for key in ("growth_experiences", "core_beliefs", "distortion_types"):
        if not isinstance(view[key], list) or any(not isinstance(x, str) for x in view[key]):
            raise ValueError("patient " + key + " must be a list of strings")
    return view


def persona_from_case(profile_id: str, modality: str, client_info: Mapping[str, Any],
                      difficulty: Optional[str] = None) -> Dict[str, Any]:
    """Build a v2_pro persona; PsychEval cases have no difficulty, so the native default is medium."""
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError("patient profile_id is required")
    if modality not in MODALITIES:
        raise ValueError("patient modality must be one of " + ", ".join(MODALITIES))
    if not isinstance(client_info, Mapping) or not client_info:
        raise ValueError("patient requires a complete client_info profile")
    difficulty = "medium" if difficulty is None else difficulty
    if difficulty not in DIFFICULTIES:
        raise ValueError("patient difficulty must be easy, medium or hard")
    info = copy.deepcopy(dict(client_info))
    persona = {"profile_id": profile_id, "modality": modality, **init_view(modality, info, difficulty),
               "client_info": info}
    validate(persona)
    return persona


def validate(persona: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the patient-visible profile; reject personas whose init view drifted from the case."""
    if not isinstance(persona, Mapping):
        raise ValueError("v2_pro persona must be an object")
    modality, info = persona.get("modality"), persona.get("client_info")
    if modality not in MODALITIES or not isinstance(info, Mapping):
        raise ValueError("v2_pro persona requires modality and client_info (see persona_from_case)")
    if persona.get("difficulty") not in DIFFICULTIES:
        raise ValueError("patient difficulty must be easy, medium or hard")
    expected = init_view(modality, info, persona["difficulty"])
    if {key: persona.get(key) for key in INIT_KEYS} != expected:
        raise ValueError("v2_pro persona init fields differ from its client_info; rebuild with persona_from_case")
    return native_profile(modality, info)


def surfacing_counts(persona: Mapping[str, Any]) -> Dict[str, int]:
    """Number of shallow/deep lines this persona can surface (for sampling and reports)."""
    layers: Mapping[str, List[str]] = validate(persona)["surfacing"]
    return {key: len(layers.get(key, [])) for key in ("shallow", "deep")}
