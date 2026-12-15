"""Content identities and immutable run bindings; no raw data or credentials."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

from .catalog import ROOT, digest, file_digest, read_json

IDENTITY_FILE = "evaluation_identity.json"


def without_secrets(value: Any) -> Any:
    """Remove credential fields before hashing; never persist raw parameters."""
    if isinstance(value, dict):
        return {
            str(k): without_secrets(v)
            for k, v in value.items()
            if not any(
                word in str(k).lower()
                for word in (
                    "api_key",
                    "password",
                    "secret",
                    "authorization",
                    "access_token",
                    "auth_token",
                )
            )
        }
    if isinstance(value, (list, tuple)):
        return [without_secrets(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def source_identity(root: Path = ROOT) -> dict:
    files = {}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if "assets" not in relative.parts and "__pycache__" not in relative.parts:
            files[relative.as_posix()] = file_digest(path)
    result = {"sha256": digest(files), "commit": None, "dirty": None}
    git_root = root.parent.parent if root.parent.name == "src" else root
    if (git_root / ".git").exists():
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=git_root,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=git_root,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            result.update(commit=revision, dirty=bool(status))
        except (OSError, subprocess.SubprocessError):
            pass  # Installed distributions need not have a Git checkout.
    return result


def _environment() -> dict:
    packages = {}
    for name in (
        "openai",
        "tenacity",
        "pyyaml",
        "httpx",
        "websockets",
        "imageio-ffmpeg",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "packages": packages}


def build_identity(
    release: dict, *, inputs: dict[str, Path], parameters: dict, root: Path = ROOT
) -> dict:
    source = source_identity(root)
    payload = {
        "schema_version": 1,
        "release_id": release["id"],
        "standard_id": release["standard"]["id"],
        "harness_id": release["harness"]["id"],
        "modality_id": release["modality"]["id"],
        "release_sha256": digest(release),
        "assets_sha256": release["assets_sha256"],
        "inputs_sha256": digest(
            {name: file_digest(path) for name, path in sorted(inputs.items())}
        ),
        "parameters_sha256": digest(without_secrets(parameters)),
        "source_sha256": source["sha256"],
        "environment": _environment(),
    }
    return {
        **payload,
        "fingerprint": digest(payload),
        "verification": "content_bound",
        "source": source,
        "model_revision": "unknown_unless_pinned_by_caller",
    }


def validate_identity(value: dict) -> None:
    required_strings = ("release_id", "standard_id", "harness_id", "modality_id")
    required_hashes = (
        "release_sha256",
        "assets_sha256",
        "inputs_sha256",
        "parameters_sha256",
        "source_sha256",
        "fingerprint",
    )
    if not isinstance(value, dict) or any(
        not isinstance(value.get(key), str) or not value[key]
        for key in required_strings
    ):
        raise ValueError("Invalid run identity fields")
    if any(
        not isinstance(value.get(key), str)
        or not re.fullmatch("[0-9a-f]{64}", value[key])
        for key in required_hashes
    ):
        raise ValueError("Invalid run identity hashes")
    if not isinstance(value.get("environment"), dict) or not isinstance(
        value.get("source"), dict
    ):
        raise ValueError("Invalid run identity provenance")
    if value.get("verification") != "content_bound" or value.get("schema_version") != 1:
        raise ValueError("Invalid run identity")
    payload = {
        key: val
        for key, val in value.items()
        if key not in ("fingerprint", "verification", "source", "model_revision")
    }
    if digest(payload) != value.get("fingerprint"):
        raise ValueError("Run identity digest is corrupt")


def bind_run(
    directory: Path,
    identity: dict,
    *,
    legacy_resume: bool = False,
    filename: str = IDENTITY_FILE,
    legacy_present: bool | None = None,
) -> dict:
    """Bind once. Conflicts never overwrite history, even with legacy opt-in.

    ``legacy_present`` is supplied by a driver when generation and scoring own
    different artifacts in the same directory. Default: any existing artifact.
    """
    validate_identity(identity)
    if Path(filename).name != filename:
        raise ValueError("Identity filename must be a basename")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    if path.exists():
        previous = read_json(path)
        validate_identity(previous)
        if previous["fingerprint"] != identity["fingerprint"]:
            raise ValueError("Run identity changed; use a new run directory")
        return previous
    if legacy_present is None:
        # Ignore only our atomic temporary files, including concurrent writers.
        legacy_present = any(
            not p.name.startswith(".identity-") for p in directory.iterdir()
        )
    if path.exists():
        return bind_run(
            directory, identity, legacy_resume=legacy_resume, filename=filename
        )
    if legacy_present:
        if not legacy_resume:
            raise ValueError(
                "Unversioned legacy output; use a new directory or explicit legacy resume"
            )
        return {**identity, "verification": "legacy_unverified"}
    fd, temporary = tempfile.mkstemp(prefix=".identity-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(identity, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(
                temporary, path
            )  # Atomic create-if-absent, never replace another writer.
        except FileExistsError:
            return bind_run(
                directory, identity, legacy_resume=legacy_resume, filename=filename
            )
    finally:
        os.unlink(temporary)
    return identity


def compare_identities(left: dict, right: dict) -> dict:
    validate_identity(left)
    validate_identity(right)
    fields = (
        "standard_id",
        "release_sha256",
        "harness_id",
        "modality_id",
        "inputs_sha256",
        "parameters_sha256",
        "source_sha256",
        "environment",
    )
    differences = [key for key in fields if left[key] != right[key]]
    return {
        "same_identity": left["fingerprint"] == right["fingerprint"],
        "standard_compatible": left["standard_id"] == right["standard_id"],
        "changed_axes": differences,
        "pool_scores_allowed": not differences,
        "note": "Different axes require an explicit paired experiment; never pool different scoring standards.",
    }


def require_parent_identity(
    directory: Path, result: dict, *, legacy_resume: bool
) -> dict | None:
    """Validate both the parent's immutable binding and result provenance."""
    path = directory / IDENTITY_FILE
    if not path.exists():
        if not legacy_resume:
            raise ValueError("Legacy verifier parent requires explicit --legacy-resume")
        return None
    parent = read_json(path)
    validate_identity(parent)
    embedded = result.get("evaluation_identity")
    if not isinstance(embedded, dict):
        raise ValueError("Parent result is missing its evaluation identity")
    validate_identity(embedded)
    if embedded["fingerprint"] != parent["fingerprint"]:
        raise ValueError("Parent result identity conflicts with run binding")
    return parent
