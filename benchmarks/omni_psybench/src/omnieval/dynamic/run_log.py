"""Run-level observability: ``logs/run.log`` + redacted config snapshot (LIN-332).

Two secret-safe surfaces that span the whole dynamic run lifecycle:

* ``RunLogger`` — an append-only, timestamped ``logs/run.log`` written beside the
  scorer artifacts. It records run start/finish, per-profile arc progress,
  scoring, HTML rendering, and any error, so a run is auditable offline without
  a live console. Every line is also mirrored to the in-memory buffer so the
  HTML renderer can embed the tail.
* ``redact_config`` — turns a ``DynamicConfig`` into a JSON-safe snapshot with
  any secret-bearing key (api_key/token/secret/password/authorization) replaced
  by a fixed ``"***"`` sentinel. Values are never read from ``.env``; only what
  is already on the config object is snapshotted, and secrets are masked before
  they can reach disk or HTML.

Pure-stdlib; importing this module needs no keys or network.
"""

from __future__ import annotations

import json
from dataclasses import is_dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

LOGS_DIRNAME = "logs"
RUN_LOG_NAME = "run.log"

# Substrings that mark a config key as secret-bearing; masked before snapshot.
_SECRET_KEY_MARKERS = (
    "api_key", "apikey", "token", "secret", "password", "passwd",
    "authorization", "auth_token", "access_key", "private_key",
)
_REDACTED = "***"


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_secret_key(key: str) -> bool:
    k = str(key).lower()
    return any(marker in k for marker in _SECRET_KEY_MARKERS)


def _redact_value(key: str, value: Any) -> Any:
    """Recursively mask secret-bearing keys; make paths/objects JSON-safe."""
    if _is_secret_key(key) and value is not None:
        return _REDACTED
    if isinstance(value, dict):
        return {k: _redact_value(k, v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_value(key, v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def redact_config(cfg: Any) -> Dict[str, Any]:
    """Return a JSON-safe, secret-redacted snapshot of a DynamicConfig.

    Accepts either the dataclass or a plain dict. Secret-bearing keys anywhere
    in the (possibly nested) structure are replaced by ``"***"``.
    """
    if is_dataclass(cfg) and not isinstance(cfg, type):
        raw = {f.name: getattr(cfg, f.name) for f in fields(cfg)}
    elif isinstance(cfg, dict):
        raw = dict(cfg)
    else:  # best-effort for unknown shapes
        raw = dict(getattr(cfg, "__dict__", {}))
    return {k: _redact_value(k, v) for k, v in raw.items()}


class RunLogger:
    """Append-only run log persisted to ``<run_root>/logs/run.log``.

    Lines are ``<UTC-ts> <LEVEL> <message>``. The full message list is also kept
    in memory (``self.lines``) for HTML embedding. Never write secret values —
    callers pass already-redacted text.
    """

    def __init__(self, run_root: Optional[Path], *, echo: bool = False) -> None:
        self.run_root = Path(run_root) if run_root else None
        self.echo = echo
        self.lines: List[str] = []
        self.path: Optional[Path] = None
        if self.run_root is not None:
            self.path = self.run_root / LOGS_DIRNAME / RUN_LOG_NAME

    def log(self, message: str, *, level: str = "INFO") -> str:
        line = f"{_utcnow()} {level:<5} {message}"
        self.lines.append(line)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        if self.echo:
            print(line)
        return line

    def info(self, message: str) -> str:
        return self.log(message, level="INFO")

    def warn(self, message: str) -> str:
        return self.log(message, level="WARN")

    def error(self, message: str) -> str:
        return self.log(message, level="ERROR")

    def tail(self, n: int = 200) -> List[str]:
        return self.lines[-n:]

    @classmethod
    def load_lines(cls, run_root: Path) -> List[str]:
        p = Path(run_root) / LOGS_DIRNAME / RUN_LOG_NAME
        if not p.exists():
            return []
        return [ln for ln in p.read_text(encoding="utf-8").splitlines()]


def set_run_status(
    manifest: Dict[str, Any],
    status: str,
    *,
    detail: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Set the run-level lifecycle status on a manifest dict (LIN-332).

    ``status`` is one of ``running`` / ``completed`` / ``failed``. Only additive
    top-level keys are set, so the core scorer's per-task records are untouched.
    First entry to ``running`` stamps ``run_started_at``; terminal states stamp
    ``run_finished_at`` and optional ``status_detail`` (e.g. partial-failure info).
    """
    manifest["status"] = status
    if status == "running" and not manifest.get("run_started_at"):
        manifest["run_started_at"] = _utcnow()
    if status in ("completed", "failed"):
        manifest["run_finished_at"] = _utcnow()
    if detail is not None:
        manifest["status_detail"] = detail
    return manifest


def write_config_snapshot(run_root: Path, cfg: Any) -> Path:
    """Persist the redacted config snapshot to ``config_snapshot.json``."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "config_snapshot.json"
    path.write_text(
        json.dumps(redact_config(cfg), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
