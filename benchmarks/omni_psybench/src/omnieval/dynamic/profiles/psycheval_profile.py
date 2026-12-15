"""PsychEval JSON → ProfileSpec adapter (design §5.4).

Maps ``PsychEval/data/<therapy>/<id>.json`` (schema inspected in the arch doc)
to the corpus-agnostic ``ProfileSpec``. Pure-stdlib; reads only the profile JSON
passed in — never ``.env``, credentials, or any other corpus file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .profile_spec import ProfileSpec, SessionPlan, stage_for_position


def _as_text(value: Any) -> str:
    """Flatten dict/list session_goals/summary into readable plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "；".join(_as_text(v) for v in value if v is not None).strip()
    if isinstance(value, dict):
        parts = [f"{k}：{_as_text(v)}" for k, v in value.items() if v is not None]
        return "；".join(p for p in parts if p).strip()
    return str(value).strip()


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return [str(value).strip()]


def profile_from_dict(data: Dict[str, Any], profile_id: str) -> ProfileSpec:
    """Build a ProfileSpec from a parsed PsychEval profile dict."""
    sessions_raw = data.get("sessions") or []
    n_sessions = len(sessions_raw)
    plans: List[SessionPlan] = []
    for i, s in enumerate(sessions_raw, start=1):
        num = int(s.get("session_number") or i)
        plans.append(
            SessionPlan(
                session_number=num,
                stage=stage_for_position(num, n_sessions),
                session_goals=_as_text(s.get("session_goals")),
                suggest_skills=_as_list(s.get("suggest_skills")),
                notes=_as_text(s.get("session_summary")),
            )
        )
    plans.sort(key=lambda p: p.session_number)
    return ProfileSpec(
        profile_id=profile_id,
        theoretical=str(data.get("theoretical") or ""),
        client_info=dict(data.get("client_info") or {}),
        global_plan=_as_list(data.get("global_plan")),
        session_plans=plans,
    )


def load_profile(path: Path, profile_id: Optional[str] = None) -> ProfileSpec:
    """Load a single PsychEval profile JSON into a ProfileSpec."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    pid = profile_id or f"{path.parent.name}/{path.stem}"
    return profile_from_dict(data, pid)


def resolve_profile_path(profiles_root: Path, selector: str) -> Path:
    """Resolve a ``therapy/id`` selector to a JSON path under ``profiles_root``."""
    profiles_root = Path(profiles_root)
    sel = selector.strip()
    cand = profiles_root / f"{sel}.json"
    if cand.exists():
        return cand
    # Allow bare id under a single therapy dir, or explicit path.
    p = Path(sel)
    if p.exists():
        return p
    raise FileNotFoundError(f"profile not found for selector {selector!r} under {profiles_root}")


def load_profiles(profiles_root: Path, selectors: List[str]) -> List[ProfileSpec]:
    out: List[ProfileSpec] = []
    for sel in selectors:
        path = resolve_profile_path(profiles_root, sel)
        pid = sel if "/" in sel else f"{path.parent.name}/{path.stem}"
        out.append(load_profile(path, pid))
    return out
