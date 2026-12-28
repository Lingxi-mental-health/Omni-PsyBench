"""Offline resolution of explicit, byte-checked evaluation combinations."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from omnieval.paths import PACKAGE_DIR, asset_path as resource_path

ROOT = PACKAGE_DIR
CATALOG_PATH = "assets/catalog.json"

V0_5 = "omnipsyeval/0.5.0"
V1_0 = "omnipsyeval/1.0.0"
# Scoring standards each native driver actually implements (OPE-V1-09). Kept with
# the resolver: frozen v0.5 harness descriptors cannot carry it without changing
# published release digests. A catalog release alone never makes a driver capable.
DRIVER_STANDARDS: dict[str, frozenset[str]] = {
    "pipeline": frozenset({V0_5, V1_0}),
    "judge": frozenset({V0_5}),
    "agent": frozenset({V0_5}),
    "panel": frozenset({V0_5}),
    "verifier": frozenset({V0_5}),
    "dynamic": frozenset({V0_5}),
    "report-export": frozenset({V0_5}),
}


def require_driver_standard(standard_id: str, driver: str, release_id: str | None = None) -> None:
    """Fail before any work when ``driver`` has no implementation of ``standard_id``."""
    supported = DRIVER_STANDARDS.get(driver, frozenset())
    if standard_id not in supported:
        where = f" (release {release_id})" if release_id else ""
        raise ValueError(
            f"Scoring standard {standard_id}{where} is not implemented by the {driver} driver; "
            f"supported: {', '.join(sorted(supported)) or 'none'}"
        )


def driver_of(harness: str) -> str:
    """Native driver that executes a catalog harness id."""
    return "agent" if harness.startswith("agent-") else harness


def digest(value: Any) -> str:
    """Hash canonical JSON; reject non-finite numbers."""
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    try:
        result = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError("Non-finite JSON")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON: {path.name}") from exc
    if not isinstance(result, dict):
        raise ValueError("JSON object required")
    return result


def asset_path(root: Path, relative: str) -> Path:
    return resource_path(relative, root=root)


def catalog(*, root: Path | None = None) -> dict:
    root = root or ROOT
    index = read_json(root / CATALOG_PATH)
    if type(index.get("schema_version")) is not int or index["schema_version"] != 2:
        raise ValueError("Unsupported catalog schema")
    sections = index.get("sections")
    if not isinstance(sections, dict):
        raise ValueError("Invalid catalog sections")
    data = {"schema_version": 1}  # Stable resolved catalog representation.
    for section in ("standards", "prompt_sets", "harnesses", "modalities", "releases"):
        references = sections.get(section)
        if not isinstance(references, dict):
            raise ValueError(f"Invalid catalog section: {section}")
        data[section] = {}
        for key, relative in references.items():
            value = read_json(asset_path(root, relative))
            if value.get("id") != key:
                raise ValueError(f"Invalid identity in {section}")
            data[section][key] = value
    return data


def _entry(data: dict, section: str, key: str) -> dict:
    if not isinstance(key, str) or key not in data[section]:
        raise ValueError(f"Unknown {section} identity: {key!r}")
    return data[section][key]


def resolve_release(release_id: str, *, root: Path | None = None) -> dict:
    root = root or ROOT
    data = catalog(root=root)
    release = _entry(data, "releases", release_id)
    if release.get("status") not in ("candidate", "released"):
        raise ValueError("Release is not runnable")
    standard = _entry(data, "standards", release.get("standard"))
    # "candidate": implemented and checked offline, human validity pending (OPE-V1-02).
    if standard.get("status") not in ("supported", "candidate"):
        raise ValueError("Scoring standard is not implemented")
    if standard["status"] == "candidate" and release["status"] != "candidate":
        raise ValueError("A candidate scoring standard admits only candidate releases")
    harness = _entry(data, "harnesses", release.get("harness"))
    modality = _entry(data, "modalities", release.get("modality"))
    if modality["id"] not in harness.get("modalities", []):
        raise ValueError("Unsupported harness/modality combination")
    for flag in ("scorer_transcript", "scorer_audio", "auxiliary_text_possible"):
        if type(modality.get(flag)) is not bool:
            raise ValueError(f"Invalid modality flag: {flag}")
    prompt_sets = [
        _entry(data, "prompt_sets", standard.get("prompt_set")),
        _entry(data, "prompt_sets", harness.get("prompt_set")),
    ]
    assets = {}
    for group in [standard, *prompt_sets]:
        records = group.get("assets")
        if not isinstance(records, dict):
            raise ValueError("Invalid assets mapping")
        for relative, expected in records.items():
            path = asset_path(root, relative)
            if not isinstance(expected, str) or not re.fullmatch(
                "[0-9a-f]{64}", expected
            ):
                raise ValueError("Invalid asset digest")
            if relative in assets and assets[relative] != expected:
                raise ValueError("Conflicting asset digest")
            if not path.is_file() or file_digest(path) != expected:
                raise ValueError(f"Asset digest mismatch: {relative}")
            assets[relative] = expected
    return {
        **release,
        "standard": standard,
        "harness": harness,
        "modality": modality,
        "prompt_sets": prompt_sets,
        "assets": assets,
        "assets_sha256": digest(assets),
    }


def prompt_root(release: dict) -> str:
    """Logical root of the release's rubric prompts (v0.5 keeps its historical key)."""
    root = None
    for prompt_set in release["prompt_sets"]:
        if prompt_set["id"] == release["standard"].get("prompt_set"):
            root = prompt_set.get("root", root)
    if root is None:
        return "prompts_cn"
    if not isinstance(root, str) or not root or root.startswith("/") or ".." in root.split("/"):
        raise ValueError("Invalid prompt set root")
    return root


def select_release(harness: str, modality: str, release_id: str | None = None) -> dict:
    expected = f"v0.5/{harness}/{modality}"
    if release_id is None and expected not in catalog()["releases"]:
        raise ValueError(f"Unsupported combination: {harness}/{modality}")
    release = resolve_release(release_id or expected)
    require_driver_standard(release["standard"]["id"], driver_of(harness), release["id"])
    if release["harness"]["id"] != harness or release["modality"]["id"] != modality:
        raise ValueError("Release and requested harness/modality conflict")
    return release
