"""Run/session artifact writers → scorer-compatible layout (design §5.2, §7).

The single integration seam is ``record_generated.txt``, written in the exact
line format ``data_adapter.parse_turns()`` expects (``咨询师: …`` / ``来访者: …``)
with explicit unambiguous labels so ``resolve_roles()`` never has to guess.
Pure-stdlib; no keys/network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Canonical role labels the scorer's parser accepts verbatim.
LABEL_COUNSELOR = "咨询师"
LABEL_CLIENT = "来访者"
GENERATED_TRANSCRIPT_NAME = "record_generated.txt"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def render_transcript(history: List[Tuple[str, str]]) -> str:
    """Render (role, text) turns to the scorer's line format.

    ``role`` is the internal role ("counselor"/"client"); labels are written
    explicitly so the downstream heuristic role resolver is unambiguous.
    """
    lines: List[str] = []
    for role, text in history:
        label = LABEL_COUNSELOR if role == "counselor" else LABEL_CLIENT
        # Collapse newlines so each turn is a single parseable line.
        one = " ".join(str(text).split())
        lines.append(f"{label}: {one}")
    return "\n".join(lines) + ("\n" if lines else "")


def visitor_dir(run_root: Path, visitor_key: str) -> Path:
    return Path(run_root) / visitor_key


def session_dir(run_root: Path, visitor_key: str, session_index: int) -> Path:
    return visitor_dir(run_root, visitor_key) / f"session_{session_index:02d}"


def write_session_artifacts(
    run_root: Path,
    visitor_key: str,
    session_index: int,
    history: List[Tuple[str, str]],
    *,
    events_written: bool = True,
) -> Path:
    """Write ``record_generated.txt`` for one generated session; return its path.

    ``events.jsonl`` is streamed live by the session runner's EventLog, so we do
    not rewrite it here unless asked. Returns the transcript path.
    """
    sdir = session_dir(run_root, visitor_key, session_index)
    sdir.mkdir(parents=True, exist_ok=True)
    transcript = sdir / GENERATED_TRANSCRIPT_NAME
    _write_text(transcript, render_transcript(history))
    return transcript


def write_dynamic_meta(
    run_root: Path,
    visitor_key: str,
    meta: Dict[str, Any],
) -> Path:
    """Per-visitor ``dynamic_meta.json``: provider ids, profile id, seeds, usage."""
    path = visitor_dir(run_root, visitor_key) / "dynamic_meta.json"
    _write_json(path, meta)
    return path


def write_dynamic_summary(run_root: Path, summary: Dict[str, Any]) -> Path:
    """Run-level ``dynamic_summary.json``: provider ids, profiles, seeds, cost."""
    path = Path(run_root) / "dynamic_summary.json"
    _write_json(path, summary)
    return path


def session_generated(run_root: Path, visitor_key: str, session_index: int) -> bool:
    """Resume check: a session is already generated if its transcript exists."""
    t = session_dir(run_root, visitor_key, session_index) / GENERATED_TRANSCRIPT_NAME
    return t.exists() and t.stat().st_size > 0


def write_role_provenance(run_root: Path) -> Path:
    """Declare who speaks in every generated transcript of ``run_root``.

    The scorer otherwise infers the counselor from opening phrases, an LLM guess or, last,
    "whoever talks more" - and labelled a terse voice counselor's client as the counselor. The
    generator knows the roles: ``record_generated.txt`` is written with the fixed labels below.
    The sidecar binds each transcript by SHA-256 (``inputs.data_adapter`` verifies it).
    """
    import hashlib

    from ..inputs.data_adapter import ROLE_CLIENT, ROLE_COUNSELOR, parse_turns

    run_root = Path(run_root)
    labels = {"咨询师": ROLE_COUNSELOR, "来访者": ROLE_CLIENT}
    sessions = []
    for transcript in sorted(run_root.glob(f"visitor-*/session_*/{GENERATED_TRANSCRIPT_NAME}")):
        data = transcript.read_bytes()
        speakers = {label for label, _ in parse_turns(data.decode("utf-8", errors="replace"))}
        if not speakers:
            continue
        if not speakers <= set(labels):
            raise ValueError(f"generated transcript has unexpected speaker labels: {transcript}")
        sessions.append({"path": transcript.relative_to(run_root).as_posix(),
                         "transcript_sha256": hashlib.sha256(data).hexdigest(),
                         "role_map": {label: labels[label] for label in sorted(speakers)}})
    path = run_root / "_provenance" / "generated_roles.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_text(path, json.dumps({"schema_version": "counselor.mapping/v1", "benchmark": "OmniPsychoEval",
                                  "source": "omnieval.dynamic generator labels", "sessions": sessions},
                                 ensure_ascii=False, indent=2))
    return path
