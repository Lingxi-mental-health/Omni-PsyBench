"""Keep dialogue-generation identity separate from evaluation identity."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .catalog import read_json, require_driver_standard
from .identity import bind_run, build_identity
from .pipeline import prepare_pipeline, validate_config


def prepare_generation(cfg: Any, directory: Path, profiles: list) -> dict:
    from ..dynamic.bridge import build_eval_config

    eval_cfg = build_eval_config(cfg, directory)
    release = validate_config(eval_cfg)
    # The generation bridge and its offline evaluator use v0.5 metric tables.
    require_driver_standard(release["standard"]["id"], "dynamic", release["id"])
    if cfg.is_offline() and eval_cfg.mode != "text":
        raise ValueError("Offline plumbing evaluator only supports text scoring")
    # Reject corrupt/mismatched prior scoring state before providers or memory run.
    manifest_path = directory / "run_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if not isinstance(manifest.get("run_id"), str) or not isinstance(
            manifest.get("tasks"), list
        ):
            raise ValueError("Invalid run manifest")
    if (directory / "evaluation_identity.json").exists():
        from omnieval.inputs.data_adapter import discover_visitors
        from ..dynamic.artifacts import GENERATED_TRANSCRIPT_NAME

        visitors = discover_visitors(
            directory, GENERATED_TRANSCRIPT_NAME, eval_cfg.audio_filename
        )
        prepare_pipeline(
            eval_cfg,
            directory,
            visitors,
            evaluator="deterministic_plumbing" if cfg.is_offline() else "live",
        )
    parameters = asdict(cfg)
    for name in (
        "output_root",
        "run_dir",
        "run_name",
        "resume",
        "overwrite",
        "legacy_resume",
        "profile_file",
        "profiles_root",
        "profile_select",
    ):
        parameters.pop(name, None)
    parameters["profiles"] = [asdict(profile) for profile in profiles]
    # All non-credential environment fallbacks used by native providers. Capture
    # conservatively even when an explicit config overrides one; never save values.
    parameters["provider_environment"] = {
        key: os.environ.get(key)
        for key in (
            "CHAT_API_BASE",
            "OPENAI_REALTIME_MODEL",
            "OPENAI_REALTIME_WS_URL",
            "OMNI_GATEWAY_URL",
            "OMNI_WS_URL",
            "OMNI_MODEL_NAME",
            "QWEN_TTS_URL",
            "BREEZE_TTS_URL",
            "BREEZE_VOICE_CACHE_ROOT",
            "QWEN_ASR_URL",
            "CBT_DEMO_WS_URL",
            "CBT_DEMO_BASE_URL",
        )
    }
    # Model lists that change the request a chat client sends (thinking on, temperature omitted).
    # Bound only when set, so run directories created without them keep their identity.
    for key in ("OMNI_THINKING_MODELS", "OMNI_NO_TEMPERATURE_MODELS"):
        if os.environ.get(key):
            parameters["provider_environment"][key] = os.environ[key]
    parameters["purpose"] = "dialogue-generation"
    identity = build_identity(release, inputs={}, parameters=parameters)
    return bind_run(
        directory,
        identity,
        filename="generation_identity.json",
        legacy_resume=cfg.legacy_resume,
    )
