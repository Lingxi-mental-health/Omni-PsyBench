"""DynamicConfig — composes (not replaces) EvalConfig (design §6).

Loaded via the existing YAML+override mechanism. Nested provider blocks are
plain dicts; the ``eval`` block is passed through to ``config.load_config`` so
the scorer keeps its exact contract. Unknown / None keys are ignored (same rule
as EvalConfig). Pure-stdlib import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # pyyaml optional at import; only needed when loading a YAML file.
    import yaml
except Exception:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from ..config import PROJECT_DIR
from .course import S1_MAX_SESSIONS_DEFAULT, S3_FORCE_SESSION_DEFAULT

DEFAULT_PROFILES_ROOT = PROJECT_DIR.parent / "PsychEval" / "data"


def _default_counselor() -> Dict[str, Any]:
    return {"provider": "openai_text", "model": None, "api_base_url": None,
            "api_key": None, "temperature": 0.6, "rps": None}


def _default_visitor() -> Dict[str, Any]:
    return {"provider": "llm", "model": None, "temperature": 0.6}


def _default_speech() -> Dict[str, Any]:
    return {"provider": "noop"}


def _default_session_end() -> Dict[str, Any]:
    # Goal-driven session ending (改动五)。enabled=False keeps the legacy
    # visitor-end/turn-budget behavior byte-for-byte.
    return {"enabled": False, "model": None, "api_base_url": None, "api_key": None,
            "min_counselor_turns": 8, "check_every": 2}


def _default_arc() -> Dict[str, Any]:
    # Between-session visitor state（改动三：减分不中断）。dropout 只发生在
    # session 边界：连续 streak 个 session 结束时 engagement < threshold。
    return {"engagement_enabled": False, "dropout_threshold": 25,
            "dropout_streak": 2, "recovery": 15, "initial_engagement": 60}


def _default_memory() -> Dict[str, Any]:
    # 来访者长期记忆（改动二）。provider: none | everos。
    return {"provider": "none", "everos_url": None, "llm_model": None,
            "llm_api_base_url": None, "events_per_gap": 2, "top_k": 6}


def _default_course() -> Dict[str, Any]:
    # Course protocol (OPE-VB): counselor-first sessions, </end> close, CourseState
    # advance by summary/profile agents, natural S1→S2→S3, hard session cap.
    # enabled=False keeps every legacy preset byte-for-byte. aux_api_key is the *name* of the
    # environment variable holding the key (None = the client's default for the base URL).
    return {"enabled": False, "max_sessions": 12, "aux_model": None, "aux_api_base_url": None,
            "aux_api_key": None, "aux_temperature": 0.2, "aux_max_retries": 6, "aux_max_tokens": None,
            "end_token": "</end>", "end_judge_min_turns": 12, "end_judge_check_every": 2,
            "assisted_end_timeout": 3, "leak_gate": True, "opener": None,
            # aux_thinking: let the summary/profile/end-judge model reason (server-side thinking) before
            # answering. prompt_char_budget: when the rendered counselor system prompt exceeds this many
            # characters, the older half of history_list is merged by the aux model into one entry
            # (OPE-VB-05); None = never compact.
            "aux_thinking": False, "prompt_char_budget": None,
            # profile_char_budget (OPE-VB-36): when the profile agent's output exceeds this many
            # characters (scrubbed compact JSON) the aux model shortens it to fit before it enters the
            # counselor prompt and the next profile update; None = never compact.
            "profile_char_budget": None,
            # OPE-VB-38 context_compact_ratio: compact when the estimated counselor prompt plus the
            # model's session_reserve_tokens passes this share of its context_tokens (per model,
            # in the counselor catalog's course block); None = off.
            "context_compact_ratio": None, "context_tokens": None, "session_reserve_tokens": None,
            # force_final_consolidation: render session max_sessions as 巩固与复发预防 and announce it
            # as the last one when the agent has not reached that stage. Off = pure-text eval parity
            # (the course simply ends with max_sessions).
            "force_final_consolidation": False,
            # stage_gate: the S1 and S2 exits are decided by LLM stage gates (OPE-VB-14), one frozen
            # aux prompt per stage after the tiered_bench gates; s1_max_sessions forces S2 after that
            # many S1 sessions (assessment_incomplete), s3_force_session is the session that must run
            # in consolidation (intervention_incomplete). False only to reproduce pre-gate runs.
            "stage_gate": True, "s1_max_sessions": S1_MAX_SESSIONS_DEFAULT,
            "s3_force_session": S3_FORCE_SESSION_DEFAULT,
            # degenerate_guard (OPE-VB-15): stop a session whose counselor echoes the client, or that
            # loops / trades goodbyes without the end action; an echoing counselor ends the course.
            # visitor_carryover (OPE-VB-16): the client persona gets its own memory of earlier sessions
            # (summary abstracts + agreed homework + elapsed time) and client-side goals instead of the
            # counselor's focus list. Both off = runs before 2026-11-10 reproduce unchanged.
            "degenerate_guard": False, "visitor_carryover": False, "session_interval": "大约一周",
            # visitor_end_signal (OPE-VB-21): the client marks its last utterance after a goodbye;
            # honoured from visitor_end_min_turns counselor turns. Off = OPE-VB-03 unchanged.
            "visitor_end_signal": False, "visitor_end_min_turns": 8,
            # normalize_voice_markup (OPE-VB-22): strip whitelisted provider markup from voice
            # transcripts and accept a mangled trailing end action. Off = unchanged.
            "normalize_voice_markup": False}


@dataclass
class DynamicConfig:
    legacy_resume: bool = False
    # Profile source
    profiles_root: Path = DEFAULT_PROFILES_ROOT
    profile_select: List[str] = field(default_factory=list)   # ["cbt/1", ...]
    # Path to a single profile JSON (offline smoke uses the checked-in fixture).
    profile_file: Optional[Path] = None
    n_sessions: Optional[int] = None                          # None = profile's own count
    turn_budget: int = 24                                     # hard per-session cap

    # Provider blocks (plain dicts; keyed by provider name in the registry)
    counselor: Dict[str, Any] = field(default_factory=_default_counselor)
    visitor: Dict[str, Any] = field(default_factory=_default_visitor)
    speech: Dict[str, Any] = field(default_factory=_default_speech)
    session_end: Dict[str, Any] = field(default_factory=_default_session_end)
    arc: Dict[str, Any] = field(default_factory=_default_arc)
    memory: Dict[str, Any] = field(default_factory=_default_memory)
    course: Dict[str, Any] = field(default_factory=_default_course)

    modality: str = "text"                                    # text | audio | realtime
    # Crisis cue in a visitor turn ends the session only when True. Default
    # False：危机是评测重点（记录 crisis_marker、由 judge 评应对），不是流程开关；
    # 带自杀倾向背景的画像在任何配置下都不允许中断（transport 强制）。
    crisis_interrupt: bool = False

    # Pass-through EvalConfig fields (metrics, mode, share_context, resume, model…)
    eval: Dict[str, Any] = field(default_factory=dict)

    seed: int = 0
    # Interaction-generation budget from provider-reported usage. Evaluator
    # cost is accounted separately and bounded by its session/metric limits.
    cost_budget_usd: Optional[float] = None
    keep_raw: bool = False

    # Output / run control
    output_root: Optional[Path] = None
    run_dir: Optional[Path] = None
    run_name: Optional[str] = None
    resume: bool = True
    overwrite: bool = False

    # Offline deterministic plumbing evaluator (explicitly labeled). When true,
    # the bridge scores with a zero-network, zero-cost plumbing evaluator instead
    # of the LLM-backed omnieval scorer (design §9). Defaults to True only when
    # both providers are 'replay' unless set explicitly (resolved in load).
    offline_eval: Optional[bool] = None

    def is_offline(self) -> bool:
        if self.offline_eval is not None:
            return bool(self.offline_eval)
        return (self.counselor.get("provider") == "replay"
                and self.visitor.get("provider") == "replay")


_PATH_FIELDS = {"profiles_root", "profile_file", "output_root", "run_dir"}
_VALID_MODALITY = ("text", "audio", "realtime")


def _coerce(cfg: DynamicConfig, key: str, value: Any) -> None:
    if key in _PATH_FIELDS and value is not None:
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"{key} must not be empty")
        value = Path(value).expanduser()
    if key in {"counselor", "visitor", "speech", "eval",
               "session_end", "arc", "memory", "course"} and isinstance(value, dict):
        # Merge onto defaults so partial blocks keep sane keys.
        base = dict(getattr(cfg, key))
        base.update({k: v for k, v in value.items() if v is not None})
        value = base
    setattr(cfg, key, value)


def load_dynamic_config(
    path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None
) -> DynamicConfig:
    """Load a DynamicConfig: YAML file (optional) overlaid with overrides.

    None-valued overrides are ignored (same rule as EvalConfig.load_config).
    """
    data: Dict[str, Any] = {}
    if path:
        if yaml is None:
            raise RuntimeError("loading YAML config requires pyyaml")
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    cfg = DynamicConfig()
    valid = {f.name for f in cfg.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    merged: Dict[str, Any] = dict(data)
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            # A block override (e.g. CLI --counselor-model) refines the preset's block instead
            # of replacing it: provider, ws_url, think_format, end_signal, history_raw … survive.
            merged[key] = {**merged[key], **{k: v for k, v in value.items() if v is not None}}
        else:
            merged[key] = value
    for key, value in merged.items():
        if value is None or key not in valid:
            continue
        _coerce(cfg, key, value)

    if cfg.modality not in _VALID_MODALITY:
        raise ValueError(f"invalid modality: {cfg.modality!r} (expected {'/'.join(_VALID_MODALITY)})")
    if isinstance(cfg.profile_select, str):
        cfg.profile_select = [cfg.profile_select]
    return cfg
