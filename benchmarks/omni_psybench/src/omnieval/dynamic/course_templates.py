"""Frozen counselor course templates: loading, hash verification and rendering (OPE-VB-08).

The assets under ``assets/prompts/counsel/<modality>/`` are byte copies of the training
repository's shared counselor template (``system_ours.jinja2``), the summary/profile
agent templates, the per-stage CBT skill candidates aggregated from the original
PsychEval annotations, and the two texts this repository adds (the ``think_format=none``
output section and the external end-judge prompt). ``manifest.json`` pins every file by
sha256; a mismatch fails before any provider is created.

Rendering mirrors ``harness_rl.orchestra.renderer.render_counselor_system`` call for
call (plain ``jinja2.Template``, same variable names) so a ``four_tag`` render is byte
identical to the training prompt for the same CourseState. ``think_format=none`` keeps
that render and replaces only the block from 【输出格式】 up to 【参考技能列表】.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..paths import ASSETS_DIR

COUNSEL_ASSET_ROOT = ASSETS_DIR / "prompts" / "counsel"
THINK_FORMATS = ("four_tag", "none")
_OUTPUT_START = "【输出格式】"
_OUTPUT_END = "【参考技能列表】"


class CounselAssetError(ValueError):
    """A frozen asset is missing, altered, or cannot be rendered."""


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def asset_dir(modality: str, root: Optional[Path] = None) -> Path:
    if not modality or "/" in modality or modality.startswith("."):
        raise CounselAssetError(f"invalid modality {modality!r}")
    return (root or COUNSEL_ASSET_ROOT) / modality


def load_manifest(modality: str, root: Optional[Path] = None) -> Dict[str, Any]:
    path = asset_dir(modality, root) / "manifest.json"
    if not path.is_file():
        raise CounselAssetError(f"no frozen counsel assets for modality {modality!r}: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise CounselAssetError(f"unreadable manifest {path}") from exc
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise CounselAssetError(f"manifest without files: {path}")
    return manifest


def verify_assets(modality: str, root: Optional[Path] = None) -> Dict[str, str]:
    """Check every manifest entry's sha256; return ``{name: sha256}`` on success."""
    manifest = load_manifest(modality, root)
    base = asset_dir(modality, root)
    digests: Dict[str, str] = {}
    for name, expected in manifest["files"].items():
        path = base / name
        if not path.is_file():
            raise CounselAssetError(f"frozen asset missing: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise CounselAssetError(
                f"frozen asset {name} for {modality} changed (sha256 {actual[:12]} != manifest {expected[:12]})")
        digests[name] = actual
    return digests


def read_asset(modality: str, name: str, root: Optional[Path] = None) -> str:
    manifest = load_manifest(modality, root)
    if name not in manifest["files"]:
        raise CounselAssetError(f"{name} is not a frozen asset of {modality}")
    path = asset_dir(modality, root) / name
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][name]:
        raise CounselAssetError(f"frozen asset {name} for {modality} changed")
    return text


def _template(text: str):
    try:
        from jinja2 import Template
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise CounselAssetError("rendering course templates requires jinja2 (pip install -e '.[course]')") from exc
    return Template(text)


def stage_skills(modality: str, stage: str, root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Frozen per-stage skill candidates (original PsychEval ids, names, descriptions)."""
    from .course import STAGES

    if stage not in STAGES:
        raise CounselAssetError(f"unknown stage {stage!r}")
    idx = STAGES.index(stage) + 1
    block = json.loads(read_asset(modality, f"skills_stage{idx}.json", root))
    skills = block.get("skills") or []
    for skill in skills:
        for key in ("skill_id", "skill_description", "sect", "meta_skill"):
            if not str(skill.get(key, "")).strip():
                raise CounselAssetError(f"skill candidate without {key} in skills_stage{idx}.json")
    return [dict(s) for s in skills]


def render_counselor_system(state: Any, *, max_turns: int, think_format: str = "four_tag",
                            root: Optional[Path] = None) -> str:
    """Render the shared counselor template exactly like the training renderer.

    ``state`` is a ``course.CourseState``; ``think_format`` selects whether the
    four-tag think output block stays (``four_tag``) or is swapped for the
    direct-speech block (``none``). Everything else is byte identical.
    """
    if think_format not in THINK_FORMATS:
        raise CounselAssetError(f"think_format must be one of {THINK_FORMATS}, got {think_format!r}")
    if not state.suggested_skills:
        raise CounselAssetError("the atomic protocol requires session skill candidates")
    for skill in state.suggested_skills:
        if any(not str(skill.get(k, "")).strip() for k in ("skill_id", "skill_description", "sect", "meta_skill")):
            raise CounselAssetError("skill candidate lacks id/description/sect/meta_skill")
    rendered = _template(read_asset(state.modality, "system_ours.jinja2", root)).render(
        max_turns=max_turns,
        client_info=state.obtain_client_info,
        history=state.history_list,
        session_stage=state.stage,
        session_focus=state.session_focus,
        homework_assigned_from_last_session=state.homework_assigned,
        suggested_skills=state.suggested_skills,
    )
    if think_format == "none":
        start = rendered.find(_OUTPUT_START)
        end = rendered.find(_OUTPUT_END)
        if start < 0 or end < 0 or end <= start:
            raise CounselAssetError("counselor template lacks the output-format markers needed for think_format=none")
        rendered = rendered[:start] + read_asset(state.modality, "output_format_none.txt", root) + rendered[end:]
    return rendered


def render_summary(state: Any, dialogue: str, root: Optional[Path] = None) -> Tuple[str, str]:
    """(system, user) prompts for the session summarizer."""
    system = read_asset(state.modality, "summary_system.jinja2", root)
    user = _template(read_asset(state.modality, "summary_user.jinja2", root)).render(
        session_stage=state.stage,
        client_info=state.obtain_client_info,
        session_focus=state.session_focus,
        history=state.history_list,
        current_session_dialogue=dialogue,
    )
    return system, user


def render_profile(state: Any, dialogue: str, root: Optional[Path] = None) -> Tuple[str, str]:
    """(system, user) prompts for the profile updater."""
    system = read_asset(state.modality, "profile_system.jinja2", root)
    user = _template(read_asset(state.modality, "profile_user.jinja2", root)).render(
        client_info=state.obtain_client_info,
        current_session_dialogue=dialogue,
    )
    return system, user


def end_judge_system(modality: str, root: Optional[Path] = None) -> str:
    return read_asset(modality, "end_judge_system.txt", root).strip()


def history_compact_system(modality: str, root: Optional[Path] = None) -> str:
    """System prompt of the history-compaction agent (frozen asset, OPE-VB-05)."""
    return read_asset(modality, "history_compact_system.txt", root).strip()


def profile_compact_system(modality: str, root: Optional[Path] = None) -> str:
    """System prompt of the profile-compaction agent (frozen asset, OPE-VB-36)."""
    return read_asset(modality, "profile_compact_system.txt", root).strip()


def profile_compact_narrative_system(modality: str, root: Optional[Path] = None) -> str:
    """Profile compaction that shortens only the narrative fields (frozen asset, OPE-VB-38)."""
    return read_asset(modality, "profile_compact_narrative_system.txt", root).strip()


def gate_system(modality: str, asset: str, root: Optional[Path] = None) -> str:
    """System prompt of one LLM stage gate (frozen asset, OPE-VB-14)."""
    return read_asset(modality, asset, root).strip()


def closing_hint(modality: str, root: Optional[Path] = None) -> str:
    return read_asset(modality, "closing_hint.txt", root).strip()


@lru_cache(maxsize=None)
def asset_digests(modality: str) -> Dict[str, str]:
    """Verified digests for the run manifest (cached per process)."""
    return dict(verify_assets(modality))
