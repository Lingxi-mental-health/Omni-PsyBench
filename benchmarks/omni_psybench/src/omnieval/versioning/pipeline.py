"""Version checks at the native scorer boundary."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from .catalog import file_digest, prompt_root, resolve_release, select_release
from .identity import bind_run, build_identity, read_json, validate_identity
from ..modalities.provider_pin import pinned_provider

MODES = {
    "text": ("text", True),
    "audio-only": ("audio", False),
    "audio-text": ("audio", True),
}



def _effective(spec: Any) -> dict:
    """Model binding for the identity. The pinned OpenRouter provider is included
    only when there is one, so identities of unpinned or local runs are unchanged."""
    out = {"model": spec.model, "base_url": spec.base_url, "backend": spec.backend}
    provider = pinned_provider(spec.model) if spec.backend == "openrouter" else None
    if provider:
        out["openrouter_provider"] = provider
    return out

def configure_selection(cfg: Any, explicit: set[str]) -> None:
    """Resolve new selectors while rejecting conflicting legacy flags."""
    profile = cfg.modality_profile
    if cfg.evaluation_release:
        release = resolve_release(cfg.evaluation_release)
        if release["harness"]["id"] != "pipeline":
            raise ValueError("Release conflicts with pipeline entrypoint")
        selected = release["modality"]["id"]
        if profile is not None and profile != selected:
            raise ValueError("Release/modality profile conflict")
        profile = selected
        root = prompt_root(release)
        if root != "prompts_cn" and "prompts_root" not in explicit:
            # Non-default standards read their own frozen prompt set (OPE-V1-10).
            from omnieval.paths import asset_path

            cfg.prompts_root = asset_path(root)
    if profile is not None:
        if not isinstance(profile, str) or profile not in MODES:
            raise ValueError(f"Unsupported modality profile: {profile}")
        mode, transcript = MODES[profile]
        if ("mode" in explicit and cfg.mode != mode) or (
            "audio_include_transcript" in explicit
            and cfg.audio_include_transcript != transcript
        ):
            raise ValueError("Modality profile and legacy flags conflict")
        cfg.mode, cfg.audio_include_transcript = mode, transcript
        cfg.modality_profile = profile
    validate_config(cfg)


def validate_config(cfg: Any) -> dict:
    if (
        cfg.mode not in ("text", "audio")
        or type(cfg.audio_include_transcript) is not bool
    ):
        raise ValueError("Unsupported mode or transcript flag")
    modality = (
        "text"
        if cfg.mode == "text"
        else ("audio-text" if cfg.audio_include_transcript else "audio-only")
    )
    if cfg.modality_profile is not None and cfg.modality_profile != modality:
        raise ValueError("Modality profile and legacy flags conflict")
    release = select_release("pipeline", modality, cfg.evaluation_release)
    # Existing custom paths remain usable only when they contain the pinned bytes
    # of the selected release's own rubric prompt set.
    prefix = prompt_root(release) + "/"
    expected = {
        name.removeprefix(prefix): sha
        for name, sha in release["assets"].items()
        if name.startswith(prefix)
    }
    actual = {
        p.relative_to(cfg.prompts_root).as_posix(): file_digest(p)
        for p in Path(cfg.prompts_root).rglob("*.txt")
    }
    if actual != expected:
        raise ValueError(
            "Unregistered prompt digest; create a new versioned catalog entry"
        )
    return release


def prepare_pipeline(
    cfg: Any, directory: Path, visitors: dict, *, evaluator: str = "live"
) -> dict:
    release = validate_config(cfg)
    inputs = {}
    for key, sessions in visitors.items():
        for session in sessions:
            inputs[f"{key}/{session.session_name}/transcript"] = session.transcript_path
            if cfg.mode == "audio":
                if session.audio_path is None or not session.audio_path.is_file():
                    raise ValueError(
                        "Requested audio modality requires audio for every input session"
                    )
                inputs[f"{key}/{session.session_name}/audio"] = session.audio_path
        concept = Path(cfg.data_root) / key / "conceptualization.txt"
        if concept.is_file():
            inputs[f"{key}/conceptualization"] = concept
    parameters = asdict(cfg)
    for name in (
        "data_root",
        "output_root",
        "run_dir",
        "run_name",
        "run_subdir",
        "run_id",
        "task_id",
        "prompts_root",
        "resume",
        "overwrite",
        "legacy_resume",
        "evaluation_release",
        "modality_profile",
        "visitor_select",
        "session_select",
        "metrics",
        "visitor_limit",
        "session_limit",
    ):
        parameters.pop(name, None)
    parameters["context_session_limit"] = (
        (cfg.session_limit or None) if not cfg.session_select else None
    )
    model = cfg.model_spec()
    aux = cfg.aux_model_spec()
    parameters.update(
        evaluator=evaluator,
        effective_model=_effective(model),
        effective_aux=None if aux is None else _effective(aux),
    )
    generation = Path(directory) / "generation_identity.json"
    if generation.exists():
        generated = read_json(generation)
        validate_identity(generated)
        parameters["generation_fingerprint"] = generated["fingerprint"]
    identity = build_identity(release, inputs=inputs, parameters=parameters)
    # Dynamic runs share the root with generated transcripts/logs. Scorer caches
    # are only trusted after the scorer binding exists, never from directory age.
    legacy = None
    if generation.exists():
        manifest_path = Path(directory) / "run_manifest.json"
        prior_tasks = (
            read_json(manifest_path).get("tasks", []) if manifest_path.exists() else []
        )
        legacy = any(Path(directory).rglob("intake_form.txt")) or bool(prior_tasks)
    return bind_run(
        directory, identity, legacy_resume=cfg.legacy_resume, legacy_present=legacy
    )
