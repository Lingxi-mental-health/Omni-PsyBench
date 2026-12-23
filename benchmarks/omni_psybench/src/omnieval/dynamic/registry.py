"""Provider factory: name → builder (design §4.4).

Model specs parse through the **existing** ``omnieval.config.parse_model_spec``
so ``MODEL@host:port`` (vLLM) and ``vendor/model`` (OpenRouter) semantics are
shared verbatim. Live providers and their ChatClient are imported/built lazily
so building a replay/noop provider needs no key, network, or optional dep.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..config import parse_model_spec
from .config import DynamicConfig
from .course import S1_MAX_SESSIONS_DEFAULT, S3_FORCE_SESSION_DEFAULT
from .protocols import CounselorProvider, SpeechAdapter, VisitorProvider

# Known provider names (used for CLI listing / validation).
COUNSELOR_PROVIDERS = ("replay", "openai_text", "realtime", "qwen_omni", "moss_live", "cbt_demo")
VISITOR_PROVIDERS = ("replay", "llm", "v2pro")
SPEECH_PROVIDERS = ("noop", "elevenlabs", "huoshan", "qwen_local", "breeze", "breeze_api")


def _build_chat_client(block: Dict[str, Any], cfg: DynamicConfig, *, thinking: Optional[bool] = None) -> Any:
    """Lazily construct an omnieval ChatClient from a provider block.

    Imports openai-backed ChatClient only here so replay/noop paths never touch
    it. Secrets are resolved by parse_model_spec/ChatClient from the environment;
    never read from a config file. ``thinking`` overrides the eval block's
    ``enable_thinking`` / ``reasoning_off`` pair for one client: a think-split
    counselor must be allowed to think (its four-tag block is part of the output
    canon), so neither ``enable_thinking=False`` nor a reasoning exclusion may be
    injected for it (OPE-VB-08/09).
    """
    from omnieval.modalities.client import ChatClient  # lazy: pulls in openai

    model = block.get("model")
    if not model:
        raise ValueError("live provider requires a 'model' spec (MODEL@host:port or vendor/model)")
    spec = parse_model_spec(
        model, api_base_url=block.get("api_base_url"), api_key=block.get("api_key")
    )
    eval_block = cfg.eval or {}
    enable_thinking = bool(eval_block.get("enable_thinking", False))
    reasoning_off = bool(eval_block.get("reasoning_off", True))
    if thinking is not None:
        enable_thinking, reasoning_off = bool(thinking), not thinking
    return ChatClient(
        spec,
        max_concurrency=int(eval_block.get("api_concurrency", 16) or 16),
        rps=block.get("rps") or eval_block.get("rps"),
        timeout=float(eval_block.get("timeout", 300.0) or 300.0),
        enable_thinking=enable_thinking,
        reasoning_off=reasoning_off,
    )


def build_counselor(cfg: DynamicConfig) -> CounselorProvider:
    block = cfg.counselor or {}
    name = block.get("provider", "openai_text")
    if name == "replay":
        from .providers.counselor_replay import ReplayCounselor
        return ReplayCounselor(seed=cfg.seed)
    if name == "openai_text":
        from .providers.counselor_openai import OpenAITextCounselor
        extraction = str(block.get("response_extraction") or "none")
        client = _build_chat_client(block, cfg, thinking=True if extraction == "think_split" else None)
        style = ""
        if block.get("style_file"):   # 2026-11-11 style ablation
            from pathlib import Path
            style = Path(block["style_file"]).read_text(encoding="utf-8").strip()
        return OpenAITextCounselor(client, temperature=float(block.get("temperature", 0.6)),
                                   response_extraction=extraction,
                                   history_raw=bool(block.get("history_raw", False)),
                                   think_format=str(block.get("think_format") or "four_tag"),
                                   style=style)
    if name == "realtime":
        from .providers.counselor_realtime import RealtimeCounselor
        return RealtimeCounselor(block, cfg)
    if name == "qwen_omni":
        from .providers.counselor_qwen_omni import QwenOmniCounselor
        return QwenOmniCounselor(block, cfg)
    if name == "moss_live":
        from .providers.counselor_moss_live import MossLiveCounselor
        return MossLiveCounselor(block, cfg)
    if name == "cbt_demo":
        from .providers.counselor_cbt_demo import CbtDemoCounselor
        return CbtDemoCounselor(block, cfg)
    raise ValueError(f"unknown counselor provider: {name!r} (known: {COUNSELOR_PROVIDERS})")


def build_visitor(cfg: DynamicConfig) -> VisitorProvider:
    block = cfg.visitor or {}
    name = block.get("provider", "llm")
    if name == "replay":
        from .providers.visitor_replay import ReplayVisitor
        return ReplayVisitor(seed=cfg.seed)
    if name == "llm":
        from .providers.visitor_llm import LLMVisitor
        client = _build_chat_client(block, cfg)
        course_on = bool((cfg.course or {}).get("enabled"))
        return LLMVisitor(client, temperature=float(block.get("temperature", 0.6)),
                          persona=str(block.get("persona") or "basic"),
                          realism=bool(block.get("realism", False)),
                          stage_directions=bool(block.get("stage_directions", True)),
                          # OPE-VB-03: under the course protocol the visitor cannot end a
                          # session, so it is not told about the [END] cue at all.
                          end_cue=bool(block.get("end_cue", not course_on)),
                          # OPE-VB-21: opt-in client end signal for the course protocol.
                          course_end_cue=course_on and bool((cfg.course or {}).get("visitor_end_signal", False)),
                          role_guard=bool(block.get("role_guard", False)))
    if name == "v2pro":
        from .providers.visitor_v2pro import V2ProVisitor
        return V2ProVisitor(block)
    raise ValueError(f"unknown visitor provider: {name!r} (known: {VISITOR_PROVIDERS})")


def build_speech(cfg: DynamicConfig) -> SpeechAdapter:
    block = cfg.speech or {}
    name = block.get("provider", "noop")
    if name == "noop":
        from .providers.speech_noop import NoopSpeech
        return NoopSpeech()
    if name == "elevenlabs":
        from .providers.speech_elevenlabs import ElevenLabsSpeech
        return ElevenLabsSpeech(block, cfg)
    if name == "huoshan":
        from .providers.speech_huoshan import HuoshanSpeech
        return HuoshanSpeech(block, cfg)
    if name == "qwen_local":
        from .providers.speech_qwen_local import QwenLocalSpeech
        return QwenLocalSpeech(block, cfg)
    if name == "breeze_api":
        from .providers.speech_api import BreezeAPISpeech
        return BreezeAPISpeech(block, cfg)
    if name == "breeze":
        from .providers.speech_breeze import BreezeSpeech
        return BreezeSpeech(block, cfg)
    raise ValueError(f"unknown speech provider: {name!r} (known: {SPEECH_PROVIDERS})")


# Which counselor providers imply which dialogue modality (design §10). Live
# realtime/omni providers must run under an audio/realtime modality; text/cbt
# providers run under text (or audio via a speech adapter).
_COUNSELOR_MODALITY = {
    "replay": ("text", "audio"),
    "openai_text": ("text", "audio"),
    "cbt_demo": ("text", "audio"),
    "realtime": ("audio", "realtime"),
    "qwen_omni": ("audio", "realtime"),
    "moss_live": ("audio", "realtime"),
}


_TEXT_ONLY_COUNSELOR_KEYS = ("response_extraction", "history_raw")


PRIOR_MODES = ("full", "summary")


def _validate_prior_mode(cfg: DynamicConfig) -> None:
    """``counselor.prior_mode`` and what it needs, before any session is generated.

    ``summary`` shows the counselor notes written by a supervisor model after each session
    (``dynamic/counselor_notes.py``). The course protocol carries its own history overview and
    writes no such notes, and without a supervisor model nothing can write them.
    """
    block = cfg.counselor or {}
    mode = block.get("prior_mode") or "full"
    if mode not in PRIOR_MODES:
        raise ValueError(f"counselor.prior_mode must be one of {PRIOR_MODES}, got {mode!r}")
    if mode != "summary" or not block.get("prior_sessions"):
        return
    if (cfg.course or {}).get("enabled"):
        raise ValueError("counselor.prior_mode: summary is not supported with course.enabled "
                         "(the course protocol has no counselor notes)")
    supervisors = ((cfg.arc or {}).get("stage_scaffold") or {}, cfg.session_end or {})
    if not any(s.get("enabled") and (s.get("model") or s.get("llm_model")) for s in supervisors):
        raise ValueError("counselor.prior_mode: summary needs a supervisor model "
                         "(arc.stage_scaffold or session_end, enabled with a model)")


def _validate_course_keys(cfg: DynamicConfig, counselor: str) -> None:
    """Course-protocol keys fail before launch when the provider cannot honor them (OPE-VB-09)."""
    from .providers.capabilities import END_SIGNALS, THINK_FORMATS

    block = cfg.counselor or {}
    for key in _TEXT_ONLY_COUNSELOR_KEYS:
        if key in block and block[key] not in (None, False, "none") and counselor != "openai_text":
            raise ValueError(f"counselor.{key} is only supported by the openai_text provider, not {counselor!r}")
    if block.get("response_extraction") not in (None, "none", "think_split"):
        raise ValueError(f"counselor.response_extraction must be none or think_split, got {block.get('response_extraction')!r}")
    if block.get("think_format") not in (None, *THINK_FORMATS):
        raise ValueError(f"counselor.think_format must be one of {THINK_FORMATS}")
    if block.get("end_signal") not in (None, *END_SIGNALS):
        raise ValueError(f"counselor.end_signal must be one of {END_SIGNALS}")
    course = cfg.course or {}
    if not isinstance(((cfg.arc or {}).get("stage_scaffold") or {}).get("dynamic_goals", False), bool):
        raise ValueError("arc.stage_scaffold.dynamic_goals must be true or false")
    _validate_prior_mode(cfg)
    if block.get("history_raw") and block.get("response_extraction") != "think_split":
        raise ValueError("counselor.history_raw requires counselor.response_extraction: think_split")
    if block.get("end_signal") == "assisted" and not course.get("enabled"):
        raise ValueError("counselor.end_signal: assisted needs course.enabled (the end judge runs on course.aux_model)")
    if course.get("enabled"):
        if not course.get("aux_model"):
            raise ValueError("course.enabled needs course.aux_model (summary/profile agents and end judge)")
        from .aux_llm import resolve_api_key_env, resolve_env_placeholders
        resolve_api_key_env(course.get("aux_api_key"))   # an env var *name*; unset fails here, not mid-run
        resolve_env_placeholders(course.get("aux_model"))  # ``${VAR}`` deployment ids; unset fails here too
        if int(course.get("max_sessions") or 0) < 1:
            raise ValueError("course.max_sessions must be >= 1")
        budget = course.get("prompt_char_budget")
        if budget is not None and (not isinstance(budget, int) or isinstance(budget, bool) or budget < 2000):
            raise ValueError("course.prompt_char_budget must be null or an integer >= 2000 characters")
        pbudget = course.get("profile_char_budget")
        if pbudget is not None and (type(pbudget) is not int or pbudget < 1000):
            raise ValueError("course.profile_char_budget must be null or an integer >= 1000 characters")
        ratio = course.get("context_compact_ratio")
        if ratio is not None:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
                raise ValueError("course.context_compact_ratio must be null or a number in (0, 1]")
            window, reserve = course.get("context_tokens"), course.get("session_reserve_tokens")
            if type(window) is not int or window < 4000:
                raise ValueError("course.context_compact_ratio needs the counselor's course.context_tokens "
                                 "(its native context window, an integer >= 4000)")
            if reserve is not None and (type(reserve) is not int or reserve < 0):
                raise ValueError("course.session_reserve_tokens must be null or a non-negative integer")
            if int(ratio * window) - int(reserve or 0) < 2000:
                raise ValueError("course.context_compact_ratio * context_tokens - session_reserve_tokens "
                                 "leaves under 2000 tokens for the counselor prompt")
        if not isinstance(course.get("aux_thinking", False), bool):
            raise ValueError("course.aux_thinking must be true or false")
        amt = course.get("aux_max_tokens")
        if amt is not None and (type(amt) is not int or amt <= 0):
            raise ValueError("course.aux_max_tokens must be a positive integer")
        review = course.get("client_review") or {}
        if not isinstance(review, dict):
            raise ValueError("course.client_review must be a mapping")
        rmt = review.get("max_tokens")
        if rmt is not None and (type(rmt) is not int or rmt <= 0):
            raise ValueError("course.client_review.max_tokens must be a positive integer")
        if not isinstance(course.get("force_final_consolidation", False), bool):
            raise ValueError("course.force_final_consolidation must be true or false")
        if not isinstance(course.get("stage_gate", True), bool):
            raise ValueError("course.stage_gate must be true or false")
        for flag in ("dynamic_goals", "degenerate_guard", "visitor_carryover", "visitor_end_signal", "normalize_voice_markup"):
            if not isinstance(course.get(flag, False), bool):
                raise ValueError(f"course.{flag} must be true or false")
        end_floor = course.get("visitor_end_min_turns", 8)
        if not isinstance(end_floor, int) or isinstance(end_floor, bool) or end_floor < 1:
            raise ValueError("course.visitor_end_min_turns must be an integer >= 1")
        s1_cap = course.get("s1_max_sessions", S1_MAX_SESSIONS_DEFAULT)
        if not isinstance(s1_cap, int) or isinstance(s1_cap, bool) or s1_cap < 1:
            raise ValueError("course.s1_max_sessions must be an integer >= 1")
        s3_at = course.get("s3_force_session", S3_FORCE_SESSION_DEFAULT)
        if not isinstance(s3_at, int) or isinstance(s3_at, bool) or s3_at < 2:
            raise ValueError("course.s3_force_session must be an integer >= 2")
        if cfg.turn_budget < 1:
            raise ValueError("course.enabled needs turn_budget >= 1")
        if block.get("directions_to_counselor") not in (None, "stripped", "verbatim"):
            raise ValueError("counselor.directions_to_counselor must be stripped or verbatim")


def validate_config(cfg: DynamicConfig) -> Dict[str, Any]:
    """Dry-run validate provider selection WITHOUT touching keys or the network.

    Returns a compact, secret-free summary (provider names, modality, whether a
    live model spec / gateway endpoint is required) suitable for a CLI
    ``--check`` style print. Raises ``ValueError`` on an unknown provider or a
    provider/modality mismatch so misconfiguration fails closed before any run.
    """
    counselor = (cfg.counselor or {}).get("provider", "openai_text")
    visitor = (cfg.visitor or {}).get("provider", "llm")
    speech = (cfg.speech or {}).get("provider", "noop")
    if counselor not in COUNSELOR_PROVIDERS:
        raise ValueError(f"unknown counselor provider: {counselor!r}")
    if visitor not in VISITOR_PROVIDERS:
        raise ValueError(f"unknown visitor provider: {visitor!r}")
    if speech not in SPEECH_PROVIDERS:
        raise ValueError(f"unknown speech provider: {speech!r}")

    if speech == "breeze_api":
        from .providers.speech_api import BreezeAPISpeech
        BreezeAPISpeech(cfg.speech, cfg)  # offline config validation
    if speech == "breeze":
        from .providers.speech_breeze import BreezeSpeech
        BreezeSpeech(cfg.speech, cfg)  # config validation only; no network
        if (cfg.speech or {}).get("voice"):
            raise ValueError("Breeze speech.voice must be empty; identity comes from the profile")

    allowed = _COUNSELOR_MODALITY.get(counselor, ("text", "audio", "realtime"))
    if cfg.modality not in allowed:
        raise ValueError(
            f"counselor {counselor!r} requires modality in {allowed}, "
            f"got {cfg.modality!r}"
        )
    _validate_course_keys(cfg, counselor)

    live_counselor = counselor in ("openai_text",)  # needs a model spec
    ws_counselor = counselor in ("realtime", "qwen_omni", "moss_live", "cbt_demo")
    return {
        "counselor": counselor,
        "visitor": visitor,
        "speech": speech,
        "modality": cfg.modality,
        "requires_model_spec": bool(live_counselor or visitor == "llm"),
        "requires_gateway": ws_counselor,
        "offline": cfg.is_offline(),
    }
