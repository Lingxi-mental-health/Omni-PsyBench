"""CLI: python -m omnieval.dynamic [options]

Examples:
  # Offline deterministic smoke (zero network, zero cost) — CI-safe:
  python -m omnieval.dynamic --config configs/dynamic_smoke.yaml
  # Live text run (OpenAI-compatible counselor + LLM visitor) on a profile:
  python -m omnieval.dynamic --config configs/dynamic_default.yaml --profile cbt/1

Imports are lazy: CLI help and the offline smoke path never construct a network
client, and no keys/.env are required for --help or offline runs.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="omnieval.dynamic",
        description="Dynamic multi-session counseling benchmark (generate → score → HTML).",
    )
    p.add_argument("--config", help="YAML DynamicConfig path (optional).")
    p.add_argument("--profiles-root", dest="profiles_root",
                   help="Root for therapy/id profile selectors (PsychEval/data).")
    p.add_argument("--profile", dest="profile_select", action="append",
                   help="Profile selector therapy/id (repeatable or comma-separated).")
    p.add_argument("--profile-file", dest="profile_file",
                   help="Path to a single profile JSON (e.g. the smoke fixture).")
    p.add_argument("--n-sessions", dest="n_sessions", type=int,
                   help="Cap sessions per arc (default: profile's own count).")
    p.add_argument("--turn-budget", dest="turn_budget", type=int,
                   help="Hard per-session counselor-turn cap (default 24).")
    p.add_argument("--counselor", dest="counselor_provider",
                   help="Counselor provider: replay|openai_text|realtime|qwen_omni|moss_live|cbt_demo")
    p.add_argument("--counselor-model", dest="counselor_model",
                   help="Counselor model spec (MODEL@host:port or vendor/model).")
    p.add_argument("--visitor", dest="visitor_provider",
                   help="Visitor provider: replay|llm")
    p.add_argument("--visitor-model", dest="visitor_model",
                   help="Visitor model spec (MODEL@host:port or vendor/model).")
    p.add_argument("--speech", dest="speech_provider",
                   help="Speech provider: noop|elevenlabs (default noop).")
    p.add_argument("--modality", choices=["text", "audio", "realtime"],
                   help="Dialogue modality (default text).")
    p.add_argument("--seed", type=int, help="Deterministic seed (default 0).")
    p.add_argument("--cost-budget-usd", dest="cost_budget_usd", type=float,
                   help=("Stop interaction when provider-reported generation cost exceeds "
                         "this; evaluator work is bounded separately by --metrics/config."))
    p.add_argument("--output-root", dest="output_root")
    p.add_argument("--run-dir", dest="run_dir", help="Explicit run root (append/resume).")
    p.add_argument("--run-name", dest="run_name")
    p.add_argument("--legacy-resume", action="store_true", default=None)
    p.add_argument("--offline", dest="offline_eval", action="store_const", const=True, default=None,
                   help="Force the deterministic plumbing evaluator (no LLM).")
    p.add_argument("--live-eval", dest="offline_eval", action="store_const", const=False,
                   help="Force the live omnieval scorer.")
    p.add_argument("--no-resume", dest="resume", action="store_const", const=False, default=None)
    p.add_argument("--overwrite", dest="overwrite", action="store_const", const=True, default=None)
    p.add_argument("--load-dotenv", dest="load_dotenv", action="store_true",
                   help="Load project .env for local live runs (values never printed/logged).")
    p.add_argument("--set", dest="set_values", action="append", metavar="KEY=VALUE",
                   help="Override one config value by dotted path, merged onto the preset block "
                        "(repeatable; the value is parsed as a YAML scalar), e.g. "
                        "--set counselor.think_format=none --set counselor.end_signal=assisted.")
    return p


def _parse_scalar(raw: str) -> Any:
    """YAML-scalar parse for --set values (ints, floats, bools, null); strings otherwise."""
    try:
        import yaml  # optional dep, already required for --config
        return yaml.safe_load(raw) if raw.strip() else ""
    except Exception:
        return raw


def _assign_dotted(target: Dict[str, Any], parts: List[str], value: Any) -> None:
    node = target
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def _split_csv(values: Optional[List[str]]) -> List[str]:
    out: List[str] = []
    for v in values or []:
        out.extend(x.strip() for x in str(v).split(",") if x.strip())
    return out


def _overrides(args: argparse.Namespace) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("profiles_root", "profile_file", "n_sessions", "turn_budget",
                "modality", "seed", "cost_budget_usd", "output_root", "run_dir",
                "run_name", "offline_eval", "resume", "overwrite", "legacy_resume"):
        val = getattr(args, key, None)
        if val is not None:
            out[key] = val
    if getattr(args, "profile_select", None):
        out["profile_select"] = _split_csv(args.profile_select)
    counselor: Dict[str, Any] = {}
    if getattr(args, "counselor_provider", None):
        counselor["provider"] = args.counselor_provider
    if getattr(args, "counselor_model", None):
        counselor["model"] = args.counselor_model
    if counselor:
        out["counselor"] = counselor
    visitor: Dict[str, Any] = {}
    if getattr(args, "visitor_provider", None):
        visitor["provider"] = args.visitor_provider
    if getattr(args, "visitor_model", None):
        visitor["model"] = args.visitor_model
    if visitor:
        out["visitor"] = visitor
    if getattr(args, "speech_provider", None):
        out["speech"] = {"provider": args.speech_provider}
    for item in getattr(args, "set_values", None) or []:
        key, sep, raw = str(item).partition("=")
        parts = [k.strip() for k in key.split(".")]
        if not sep or not all(parts):
            raise SystemExit(f"--set expects KEY=VALUE with a dotted key, got {item!r}")
        _assign_dotted(out, parts, _parse_scalar(raw))
    return out


def _maybe_load_dotenv() -> None:
    """Load project .env for local live runs; never print/log secret values."""
    try:
        from dotenv import load_dotenv  # optional dep
        from ..config import PROJECT_DIR
        env_path = PROJECT_DIR / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)
    except Exception:
        # Missing python-dotenv or unreadable .env is non-fatal; live providers
        # still resolve keys directly from the environment.
        pass


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if getattr(args, "load_dotenv", False):
        _maybe_load_dotenv()
    # Lazy import so --help never pulls in the runtime graph.
    from . import load_dynamic_config, run_dynamic
    cfg = load_dynamic_config(args.config, _overrides(args))
    result = run_dynamic(cfg)
    # Print a compact summary (no secrets).
    print(json.dumps({
        "run_dir": result["run_dir"],
        "offline": result["offline"],
        "total_cost_usd": result["total_cost_usd"],
        "report_html": result["report_html"],
        "eval_run_id": result["evaluation"].get("run_id"),
        "completed": result["evaluation"].get("completed"),
        "failed": result["evaluation"].get("failed"),
    }, ensure_ascii=False, indent=2))
    return 0 if result["evaluation"].get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
