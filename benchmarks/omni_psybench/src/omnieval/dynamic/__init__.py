"""Dynamic multi-session, multi-provider, multimodal counseling benchmark.

Layers a live visitor↔counselor dialogue generator + bridge on top of the
**unchanged** omnieval scorer. The offline deterministic smoke path needs no
keys/network/cost. Public facade: ``run_dynamic`` (sync) / ``run_dynamic_async``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from omnieval.results import manifest as manifest_io
from ..config import DEFAULT_OUTPUT_ROOT
from omnieval.evaluation.orchestrator import run_dir_name
from . import bridge, trace_html
from .artifacts import write_dynamic_summary
from .config import DynamicConfig, load_dynamic_config
from .profiles.psycheval_profile import load_profile, load_profiles
from .profiles.profile_spec import ProfileSpec
from .run_log import RunLogger, redact_config, set_run_status, write_config_snapshot
from .run_runner import run_all_arcs

__all__ = [
    "DynamicConfig",
    "load_dynamic_config",
    "run_dynamic",
    "run_dynamic_async",
]


def _resolve_profiles(cfg: DynamicConfig) -> List[ProfileSpec]:
    profiles: List[ProfileSpec] = []
    if cfg.profile_file:
        profiles.append(load_profile(Path(cfg.profile_file)))
    if cfg.profile_select:
        selectors = list(cfg.profile_select)
        # 职场妈妈画像库走 mom/ 前缀选择器；其余仍走 PsychEval 适配器。
        from .profiles.mom_profile import MOM_SELECTOR_PREFIX, load_mom_profiles

        mom_sel = [s for s in selectors if s.startswith(MOM_SELECTOR_PREFIX)]
        psy_sel = [s for s in selectors if not s.startswith(MOM_SELECTOR_PREFIX)]
        if mom_sel:
            # Stage the plans for the sessions actually run: slicing a 10-session
            # plan to 3 left every session at S1 (2026-11-06).
            kw = {"n_sessions": cfg.n_sessions} if cfg.n_sessions else {}
            profiles.extend(load_mom_profiles(Path(cfg.profiles_root), mom_sel, **kw))
        if psy_sel:
            profiles.extend(load_profiles(Path(cfg.profiles_root), psy_sel))
    if not profiles:
        raise ValueError("no profiles selected: set profile_file or profile_select")
    return profiles


def _resolve_run_root(cfg: DynamicConfig, offline: bool) -> Path:
    if cfg.run_dir:
        return Path(cfg.run_dir)
    output_root = Path(cfg.output_root) if cfg.output_root else DEFAULT_OUTPUT_ROOT
    model_tag = (cfg.counselor.get("model")
                 or cfg.counselor.get("provider")
                 or ("offline" if offline else "dynamic"))
    name = cfg.run_name or run_dir_name(str(model_tag), datetime.now())
    return output_root / name


def _update_run_status(
    run_root: Path, status: str, *, detail: Optional[Dict[str, Any]] = None
) -> None:
    """Best-effort run-level status write into run_manifest.json (additive).

    The manifest is created by the scorer during ``bridge.score``; before that
    exists we still stamp a minimal one so a crash during generation leaves a
    ``running``/``failed`` record on disk (failure-path artifact proof).
    """
    try:
        manifest = manifest_io.load_or_init(run_root)
        set_run_status(manifest, status, detail=detail)
        manifest_io.save(run_root, manifest)
    except Exception:  # noqa: BLE001 — status bookkeeping must never mask work
        pass


# 2026-11-24: state_error is resumable too (a course agent gave no valid output after a finished
# session; nothing was saved for that session, so a resume generates it again). Scoring such a
# course bound the evaluation identity to the unfinished transcript and every later resume failed
# with "Run identity changed" (voice warmup, session 9).
RESUMABLE_ARC_OUTCOMES = ("provider_error", "state_error")


def resumable_generation_failure(metas: List[Dict[str, Any]]) -> bool:
    """True when any generated arc stopped on a resumable failure (provider or course-state error)."""
    return any(isinstance(meta, dict) and meta.get("arc_outcome") in RESUMABLE_ARC_OUTCOMES for meta in metas)


async def run_dynamic_async(cfg: DynamicConfig) -> Dict[str, Any]:
    """Generate → bridge → score → HTML for the whole run; return summary."""
    # Fail closed on unknown providers or counselor/modality mismatches before
    # creating artifacts, resolving credentials, or opening any connection.
    from .registry import validate_config

    validate_config(cfg)
    profiles = _resolve_profiles(cfg)
    offline = cfg.is_offline()
    run_root = _resolve_run_root(cfg, offline)
    from ..versioning.dynamic import prepare_generation
    generation_identity = prepare_generation(cfg, run_root, profiles)
    run_root.mkdir(parents=True, exist_ok=True)

    # 0) Observability bootstrap: redacted config snapshot + run log + status.
    logger = RunLogger(run_root)
    write_config_snapshot(run_root, cfg)
    logger.info(
        f"run start · offline={offline} · modality={cfg.modality} · "
        f"counselor={cfg.counselor.get('provider')} · visitor={cfg.visitor.get('provider')} · "
        f"profiles={[p.profile_id for p in profiles]} · seed={cfg.seed}"
    )
    _update_run_status(run_root, "running")

    metas: List[Dict[str, Any]] = []
    eval_summary: Dict[str, Any] = {}
    visitor_keys = [p.visitor_key() for p in profiles]
    report_html = run_root / "report.html"

    try:
        # 1) Generate multi-session arcs (visitor↔counselor → record_generated.txt).
        metas = await run_all_arcs(profiles, cfg, run_root)
        for m in metas:
            logger.info(
                f"arc generated · {m.get('visitor_key')} · sessions={m.get('n_sessions')} · "
                f"cost_usd={m.get('total_cost_usd')}"
            )
        if (cfg.course or {}).get("enabled"):
            from .run_runner import course_manifest

            manifest = manifest_io.load_or_init(run_root)
            manifest["course"] = course_manifest(cfg, metas)
            manifest_io.save(run_root, manifest)
            logger.info(f"course manifest recorded · end_reasons={manifest['course']['end_reasons']}")

        # Publish a running HTML checkpoint before the scorer starts. This is
        # useful for long live evaluations and is overwritten by the terminal
        # report below.
        report_html = trace_html.render_all(run_root, visitor_keys)
        logger.info(f"generation checkpoint html rendered · {report_html}")

        # Declared speaker roles for every generated transcript, before any scorer reads them.
        from .artifacts import write_role_provenance
        write_role_provenance(run_root)

        # 2) Bridge → score (offline plumbing evaluator, or live Orchestrator).
        if resumable_generation_failure(metas):
            # A provider failure leaves the course unfinished. Scoring it now would bind the
            # evaluation identity to partial transcripts and make the native resume of this
            # run directory fail with "Run identity changed" once the course completes.
            eval_summary = {"evaluator": "skipped_incomplete_generation", "completed": 0,
                            "failed": 0, "errors": [], "total_cost_usd": 0.0}
            logger.warn("scoring skipped · generation ended with a resumable failure; resume this run directory")
        else:
            eval_summary = await bridge.score(cfg, run_root, profiles)
        logger.info(
            f"scored · evaluator={eval_summary.get('evaluator')} · "
            f"completed={eval_summary.get('completed')} · failed={eval_summary.get('failed')}"
        )
        for err in eval_summary.get("errors", []) or []:
            logger.error(f"scorer error · {err}")
    except Exception as exc:  # noqa: BLE001 — record failure, keep partial artifacts
        logger.error(f"run failed · {type(exc).__name__}: {exc}")
        generation_cost = round(sum(m.get("total_cost_usd", 0.0) for m in metas), 8)
        evaluation_cost = round(float(eval_summary.get("total_cost_usd", 0.0) or 0.0), 8)
        error_text = f"{type(exc).__name__}: {exc}"
        failure_summary = {
            "run_dir": str(run_root),
            "status": "failed",
            "offline": offline,
            "seed": cfg.seed,
            "modality": cfg.modality,
            "counselor_provider": cfg.counselor.get("provider"),
            "visitor_provider": cfg.visitor.get("provider"),
            "speech_provider": (cfg.speech or {}).get("provider", "noop"),
            "profiles": [p.profile_id for p in profiles],
            "config_snapshot": redact_config(cfg),
            "generation_cost_usd": generation_cost,
            "evaluation_cost_usd": evaluation_cost,
            "total_cost_usd": round(generation_cost + evaluation_cost, 8),
            "cost_source": "provider_reported",
            "arcs": metas,
            "eval_run_id": eval_summary.get("run_id"),
            "completed": int(eval_summary.get("completed", 0) or 0),
            "failed": max(int(eval_summary.get("failed", 0) or 0), 1),
            "errors": list(eval_summary.get("errors", []) or []) + [error_text],
            "report_html": str(report_html),
        }
        write_dynamic_summary(run_root, failure_summary)
        _update_run_status(
            run_root, "failed",
            detail={"error": error_text, "phase": "run"},
        )
        # Render whatever partial artifacts exist so the failure is inspectable
        # in-browser (design §12); rendering must never mask the original error.
        try:
            partial_html = trace_html.render_all(run_root, [p.visitor_key() for p in profiles])
            logger.info(f"partial html rendered on failure · {partial_html}")
        except Exception as render_exc:  # noqa: BLE001
            logger.warn(f"partial html render skipped · {type(render_exc).__name__}: {render_exc}")
        raise

    # 3) Terminal summary/status, then re-render HTML so it shows the terminal
    # state rather than the earlier running checkpoint.
    generation_cost = round(sum(m.get("total_cost_usd", 0.0) for m in metas), 8)
    evaluation_cost = round(float(eval_summary.get("total_cost_usd", 0.0) or 0.0), 8)
    total_cost = round(generation_cost + evaluation_cost, 8)
    failed = int(eval_summary.get("failed", 0) or 0)
    run_status = "failed" if failed else "completed"
    dyn_summary = {
        "generation_identity": generation_identity,
        "evaluation_identity": eval_summary.get("evaluation_identity"),
        "run_dir": str(run_root),
        "status": run_status,
        "offline": offline,
        "seed": cfg.seed,
        "modality": cfg.modality,
        "counselor_provider": cfg.counselor.get("provider"),
        "visitor_provider": cfg.visitor.get("provider"),
        "speech_provider": (cfg.speech or {}).get("provider", "noop"),
        "profiles": [p.profile_id for p in profiles],
        "config_snapshot": redact_config(cfg),
        "generation_cost_usd": generation_cost,
        "evaluation_cost_usd": evaluation_cost,
        "total_cost_usd": total_cost,
        "cost_source": "provider_reported",
        "arcs": metas,
        "eval_run_id": eval_summary.get("run_id"),
        "completed": eval_summary.get("completed"),
        "failed": failed,
        "errors": eval_summary.get("errors", []),
        "report_html": str(report_html),
    }
    write_dynamic_summary(run_root, dyn_summary)

    status_detail = {"completed": eval_summary.get("completed"), "failed": failed}
    if failed:
        status_detail["errors"] = eval_summary.get("errors", [])
    _update_run_status(run_root, run_status, detail=status_detail)
    log_terminal = logger.warn if failed else logger.info
    log_terminal(
        f"run {run_status} · generation_cost_usd={generation_cost} · "
        f"evaluation_cost_usd={evaluation_cost} · total_cost_usd={total_cost}"
    )

    try:
        report_html = trace_html.render_all(run_root, visitor_keys)
        dyn_summary["report_html"] = str(report_html)
        write_dynamic_summary(run_root, dyn_summary)
    except Exception as exc:
        logger.error(f"final html failed · {type(exc).__name__}: {exc}")
        dyn_summary["status"] = "failed"
        dyn_summary["failed"] = max(failed, 1)
        dyn_summary["errors"] = list(dyn_summary.get("errors", []) or []) + [
            f"HTML: {type(exc).__name__}: {exc}"
        ]
        write_dynamic_summary(run_root, dyn_summary)
        _update_run_status(
            run_root,
            "failed",
            detail={"error": f"HTML: {type(exc).__name__}: {exc}", "phase": "html"},
        )
        raise

    return {
        "run_dir": str(run_root),
        "status": run_status,
        "offline": offline,
        "total_cost_usd": total_cost,
        "report_html": str(report_html),
        "evaluation": eval_summary,
        "dynamic_summary": dyn_summary,
    }


def run_dynamic(cfg: DynamicConfig) -> Dict[str, Any]:
    """Synchronous facade for ``run_dynamic_async``."""
    return asyncio.run(run_dynamic_async(cfg))
