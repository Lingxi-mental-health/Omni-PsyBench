"""Small compatibility seam shared by the existing opencode drivers."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .catalog import (
    digest,
    file_digest,
    require_driver_standard,
    resolve_release,
    select_release,
)
from .identity import bind_run, build_identity, validate_identity

AGENTS = {
    "omnieval-agent": "agent-v1",
    "omnieval-agent-v2": "agent-v2",
    "omnieval-agent-v3": "agent-v3",
    "omnieval-agent-v4": "agent-v4",
}


def add_version_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--evaluation-release", help="Exact catalog release ID")
    parser.add_argument(
        "--modality-profile", choices=["text", "audio-only", "audio-text"]
    )
    parser.add_argument(
        "--legacy-resume",
        action="store_true",
        help="Allow unverifiable legacy outputs without attesting their identity",
    )


def configure_harness(args: argparse.Namespace, kind: str) -> str:
    release = (
        resolve_release(args.evaluation_release) if args.evaluation_release else None
    )
    if release is not None:
        require_driver_standard(release["standard"]["id"], kind, release["id"])
    harness = kind
    if kind == "agent":
        if args.agent_name is None:
            harness = release["harness"]["id"] if release else "agent-v1"
            args.agent_name = next(
                (name for name, key in AGENTS.items() if key == harness), None
            )
        if args.agent_name not in AGENTS:
            raise ValueError("Unknown agent variant")
        harness = AGENTS[args.agent_name]
    profile = args.modality_profile or (release["modality"]["id"] if release else None)
    audio = getattr(args, "audio", None)
    if profile is None:
        profile = "audio-text" if audio else "text"
    if audio is not None and audio != (profile == "audio-text"):
        raise ValueError("Audio flag and modality profile conflict")
    selected = select_release(harness, profile, args.evaluation_release)
    args.audio = profile == "audio-text"
    args.modality_profile = profile
    args.evaluation_release = selected["id"]
    if kind == "agent":
        direct = selected["harness"]["output"] == "direct-json"
        if args.direct_json is not None and args.direct_json != direct:
            raise ValueError("Agent variant and direct-json flag conflict")
        args.direct_json = direct
    return harness


def engine_identity(engine: dict) -> dict:
    from omnieval.paths import engine_path

    path = engine_path(engine["path"])
    result = {**engine, "initialized": False}
    if not (path / ".git").exists():
        return result

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", *args], cwd=path, check=True, capture_output=True, timeout=10
        ).stdout

    revision = git("rev-parse", "HEAD").decode().strip()
    if revision != engine["revision"]:
        raise ValueError("Engine revision differs from the pinned harness profile")
    # Include local patches and untracked source, without exposing their contents.
    diff = git("diff", "HEAD", "--binary")
    names = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
    extra = {
        name: file_digest(path / name)
        for name in names
        if name and (path / name).is_file()
    }
    result.update(
        initialized=True,
        dirty=bool(diff or extra),
        changes_sha256=digest({"diff": diff.hex(), "untracked": extra}),
    )
    return result


def prepare_harness(
    args: argparse.Namespace,
    *,
    harness: str,
    directory: Path,
    inputs: dict[str, Path],
    parent_identity: dict | None = None,
) -> dict:
    release = select_release(harness, args.modality_profile, args.evaluation_release)
    if release["modality"]["scorer_audio"] and "audio" not in inputs:
        raise ValueError("Requested audio profile requires an audio input")
    parameters = vars(args).copy()
    for name in (
        "out_dir",
        "resume",
        "legacy_resume",
        "visitor",
        "rubrics_dir",
        "schema_file",
        "standard_doc",
    ):
        parameters.pop(name, None)
    if hasattr(args, "rubrics_dir"):
        root = Path(args.rubrics_dir)
        expected = {
            name.removeprefix("prompts_cn/"): sha
            for name, sha in release["assets"].items()
            if name.startswith("prompts_cn/")
        }
        actual = {
            p.relative_to(root).as_posix(): file_digest(p) for p in root.rglob("*.txt")
        }
        if expected != actual:
            raise ValueError("Unregistered rubric digest; use a new catalog version")
    parameters["engine"] = engine_identity(release["harness"]["engine"])
    parameters["role_modalities"] = {
        "lead": args.modality_profile,
        "critic_audio_direct": release["harness"].get("critic_audio_direct"),
    }
    identity = build_identity(release, inputs=inputs, parameters=parameters)
    if harness == "verifier" and parent_identity is None:
        if not args.legacy_resume:
            raise ValueError("Legacy verifier parent requires explicit --legacy-resume")
        return {**identity, "verification": "legacy_unverified"}
    if harness == "verifier":
        validate_identity(parent_identity)
        return bind_run(
            directory,
            identity,
            legacy_resume=args.legacy_resume,
            filename="verifier_identity.json",
            legacy_present=(directory / "verified.json").exists(),
        )
    return bind_run(directory, identity, legacy_resume=args.legacy_resume)


def sandbox_path(directory: Path, identity: dict, parent: Path) -> Path:
    """Different run roots never share mutable agent working directories."""
    key = digest(
        {"run": str(directory.resolve()), "identity": identity["fingerprint"]}
    )[:24]
    return parent / key
