"""Condition-aware evaluation caches; invalid/missing is never a zero score."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path


def content_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def implementation_hash(root):
    root = Path(root)
    digest = hashlib.sha256()
    sources = list((root / "src/eval").rglob("*.py"))
    sources += [p for p in (root / "prompts/eval").rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".jinja2"}]
    for path in sorted(sources):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def valid_scores(scores):
    if not isinstance(scores, dict) or not scores:
        return False
    values = [value for value in scores.values() if not isinstance(value, dict)]
    return bool(values) and all(type(v) in (int, float) and math.isfinite(v) for v in values)


def completed_record(path, fingerprint):
    if not fingerprint:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (isinstance(data, dict) and data.get("status") == "completed"
            and data.get("evaluation_fingerprint") == fingerprint and valid_scores(data.get("scores"))):
        return data
    return None
