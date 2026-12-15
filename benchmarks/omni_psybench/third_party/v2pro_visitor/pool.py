"""Stratified sample from the 760-persona mom library -> a persona selection JSON for gen_conversation.

    python -m data_pipeline.gen_conversation.sample_profiles [--runtime FILE] --out FILE [--seed N]
        [--patient v2|v2-pro] [--sessions N] [--quota easy=6,medium=8,hard=6] [--exclude-from FILE ...]
        [--ids-from FILE]

The library directory is ``persona_library`` in the local runtime file; record the output's sha256
in the recipe (``profiles.sha256``).

Quota per difficulty; at most one persona per problem node and a per-category cap,
so the batch spreads over the 8 top-level problem categories. Deterministic for a seed.

``--patient v2`` (default) projects each profile with the v2 ``persona_from_profile``.
``--patient v2-pro`` maps it onto a PsychEval-style CBT case (:func:`pool_case`) and builds the
persona with ``user.patient_env.v2_pro.persona_from_case``; only profiles whose mapping drops no
content and that have both surfacing layers are eligible. ``--sessions N`` adds the natural-v02
course fields (``sessions``, ``persona_sha256``, ``problem_group``, ``problem_name``).
``--ids-from FILE`` takes the people of an earlier selection file instead of sampling (the same
people under another patient projection); quota, seed and exclusions do not apply.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


# Library profile keys -> PsychEval static_traits keys (education is "educational_background" there).
POOL_TRAITS = {"name": "name", "age": "age", "gender": "gender", "occupation": "occupation",
               "education": "educational_background", "family_status": "family_status",
               "medical_history": "medical_history", "language_features": "language_features"}
POOL_CASE_FIELDS = ("main_problem", "growth_experiences", "core_beliefs", "core_demands", "topic")
# Not carried into the case: duplicates (age_numeric; children, which family_status describes;
# distortion_types, which v2_pro recomputes from the chains), the persona-level difficulty and id,
# and first_talk (natural-v02 sessions open with the counselor).
POOL_DROPPED = frozenset({"profile_id", "difficulty", "age_numeric", "children", "distortion_types", "first_talk"})
POOL_KEYS = frozenset(POOL_TRAITS) | frozenset(POOL_CASE_FIELDS) | POOL_DROPPED | {"cognitive_chains"}
_CHILD_WORDS = re.compile(r"孩子|儿子|女儿|宝宝|娃|胎|儿|女")


def pool_case(profile: Mapping[str, Any]) -> Dict[str, Any]:
    """One library profile as a PsychEval CBT ``client_info``: chains become ``special_situations``."""
    unknown = set(profile) - POOL_KEYS
    if unknown:
        raise ValueError("persona library profile has unmapped fields: " + ", ".join(sorted(unknown)))
    info: Dict[str, Any] = {"static_traits": {dst: profile[src] for src, dst in POOL_TRAITS.items()}}
    info.update({key: copy.deepcopy(profile[key]) for key in POOL_CASE_FIELDS})
    info["special_situations"] = copy.deepcopy(profile["cognitive_chains"])
    return info


def pool_persona_v2_pro(profile: Mapping[str, Any]) -> Dict[str, Any]:
    from user.patient_env.v2_pro.persona import persona_from_case

    return persona_from_case(profile["profile_id"], "cbt", pool_case(profile), profile["difficulty"])


def v2_pro_ineligible(profile: Mapping[str, Any]) -> Optional[str]:
    """Why a library profile cannot be used with v2_pro without losing content; None if it can."""
    from user.patient_env.v2_pro.persona import surfacing_counts

    if set(profile) - POOL_KEYS:
        return "unmapped fields"
    if profile["distortion_types"] != [c.get("cognitive_pattern") for c in profile["cognitive_chains"]]:
        return "distortion_types differ from the chains"
    if profile["children"] and not _CHILD_WORDS.search(profile["family_status"]):
        return "children missing from family_status"
    try:
        counts = surfacing_counts(pool_persona_v2_pro(profile))
    except ValueError as exc:
        return "v2_pro rejects the case: " + str(exc)
    if not (counts["shallow"] and counts["deep"]):
        return "empty surfacing layer"
    return None

