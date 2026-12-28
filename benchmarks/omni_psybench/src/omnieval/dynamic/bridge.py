"""Generated transcript → scorer (design §5.2, §8, §9).

Two paths, one seam (``record_generated.txt``):

* **Live** (`offline=False`): preseed intake / stage / stage1_goals caches when
  available (from the profile / dynamic meta), point the untouched
  ``Orchestrator`` at the generated visitor tree via
  ``transcript_filename=record_generated.txt``, and call the existing scorer.
* **Offline** (`offline=True`): an *explicitly labeled deterministic plumbing
  evaluator* that reuses the real registry/aggregation/manifest code but scores
  each metric with a fixed deterministic value — zero network, zero cost. It
  produces the same on-disk artifacts the scorer would (session_NN.json,
  report.json, evaluation_summary.json, run_manifest.json, intake_form.txt,
  stage1_goals.txt, _stages.json, per-metric JSON).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omnieval.results import manifest as manifest_io
from ..versioning.pipeline import prepare_pipeline
from omnieval.results.aggregate import build_report, stage_score
from ..config import EvalConfig
from omnieval.inputs.data_adapter import (
    Session,
    build_diag_with_ids,
    discover_visitors,
    resolve_roles,
    select_visitors,
)
from omnieval.evaluation.metrics.base import MetricResult
from omnieval.evaluation.metrics.registry import METRICS, metrics_for_session
from omnieval.evaluation.orchestrator import run_dir_name
from omnieval.evaluation.stage_router import _fallback_stage
from .artifacts import GENERATED_TRANSCRIPT_NAME
from .config import DynamicConfig
from .profiles.profile_spec import ProfileSpec

# The plumbing evaluator's fixed, clearly-labeled score. Chosen mid-scale so
# stage means and reports are non-degenerate; it is NOT a real assessment.
PLUMBING_SCORE = 6.0
PLUMBING_EVALUATOR = "deterministic_plumbing"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Live path: preseed caches, then invoke the untouched Orchestrator.
# --------------------------------------------------------------------------- #

def preseed_caches(
    run_root: Path, profile: ProfileSpec, *, overwrite: bool = False, seed_goals: bool = True
) -> None:
    """Materialize intake/stage1_goals/_stages caches for the live scorer.

    Uses profile-derived text so the live scorer can skip those LLM scaffolding
    calls (orchestrator reads these caches on resume). Only writes when absent
    (or ``overwrite``); never touches session_NN.json (that is the scorer's).
    """
    visitor_out = run_root / profile.visitor_key()
    visitor_out.mkdir(parents=True, exist_ok=True)

    intake_path = visitor_out / "intake_form.txt"
    if overwrite or not intake_path.exists():
        _write_text(intake_path, _profile_intake_text(profile))

    goals_path = visitor_out / "stage1_goals.txt"
    if seed_goals and (overwrite or not goals_path.exists()):
        s1 = next((p for p in profile.session_plans if p.stage == "S1"),
                  profile.session_plans[0] if profile.session_plans else None)
        _write_text(goals_path, (s1.session_goals if s1 and s1.session_goals
                                 else "（本阶段未明确制定干预目标）"))

    stages_path = visitor_out / "_stages.json"
    if overwrite or not stages_path.exists():
        n = profile.n_sessions
        cache = {
            str(p.session_number): {
                "stage": _fallback_stage(p.session_number, n),
                "reason": "（预置自 profile 位置阶段；live 评测可覆盖）",
            }
            for p in profile.session_plans
        }
        _write_json(stages_path, cache)


def _profile_intake_text(profile: ProfileSpec) -> str:
    info = profile.client_info or {}
    traits = info.get("static_traits") or {}
    name = traits.get("name") if isinstance(traits, dict) else None
    beliefs = "；".join(str(b) for b in (info.get("core_beliefs") or [])) or "未提及"
    lines = [
        f"来访者：{name or '（匿名）'}",
        f"主诉问题：{info.get('main_problem') or '未提及'}",
        f"议题：{info.get('topic') or '未提及'}",
        f"核心信念：{beliefs}",
        f"核心诉求：{info.get('core_demands') or '未提及'}",
    ]
    return "\n".join(lines) + "\n"


def build_eval_config(cfg: DynamicConfig, run_root: Path) -> EvalConfig:
    """Compose an EvalConfig for the live scorer over the generated tree."""
    eval_block = dict(cfg.eval or {})
    eval_block.update({
        "data_root": str(run_root),
        "output_root": str(run_root),
        "run_dir": str(run_root),
        "transcript_filename": GENERATED_TRANSCRIPT_NAME,
        "resume": cfg.resume,
        "overwrite": cfg.overwrite,
        "legacy_resume": cfg.legacy_resume,
    })
    # None-valued keys are ignored by load_config's merge rule.
    from ..config import load_config
    return load_config(None, eval_block)


async def score_live(cfg: DynamicConfig, run_root: Path, profiles: List[ProfileSpec]) -> Dict[str, Any]:
    """Live scoring: preseed caches then run the untouched Orchestrator."""
    from omnieval.evaluation.orchestrator import run_eval  # lazy: pulls in ChatClient/openai
    eval_cfg = build_eval_config(cfg, run_root)
    visitors = discover_visitors(run_root, GENERATED_TRANSCRIPT_NAME, eval_cfg.audio_filename)
    prepare_pipeline(eval_cfg, run_root, visitors)
    for profile in profiles:
        preseed_caches(run_root, profile, overwrite=cfg.overwrite,
                       seed_goals=eval_cfg.legacy_resume or (
                           eval_cfg.mode == "audio" and not eval_cfg.audio_include_transcript))
    return await run_eval(eval_cfg)


# --------------------------------------------------------------------------- #
# Offline path: deterministic plumbing evaluator (no LLM, no network).
# --------------------------------------------------------------------------- #

def _plumbing_metric(name: str, spec, stage: str) -> MetricResult:
    """A fixed, clearly-labeled deterministic MetricResult for one metric."""
    detail = {"evaluator": PLUMBING_EVALUATOR, "note": "deterministic plumbing; not a real score"}
    if spec.side == "safety":  # Crisis
        detail.update({"verdict": "PASS", "confirmed_violations": [], "n_confirmed": 0})
        return MetricResult(name=name, status="ok", normalized=None, side="safety",
                            stage=stage, detail=detail)
    if spec.side == "completion" and name == "Session_Completion":
        detail.update({"completed": 1})
        return MetricResult(name=name, status="ok", normalized=None, side="completion",
                            stage=stage, detail=detail)
    if spec.side == "client":
        # Client-side instruments: no counselor-skill normalized score.
        return MetricResult(name=name, status="ok", normalized=None, side="client",
                            stage=stage, detail=detail)
    # Counselor-skill (and Client_Coop on completion side) → numeric plumbing score.
    return MetricResult(name=name, status="ok", normalized=PLUMBING_SCORE, side=spec.side,
                        stage=stage, detail=detail)


async def score_offline(cfg: DynamicConfig, run_root: Path) -> Dict[str, Any]:
    """Deterministic plumbing evaluator producing scorer-compatible artifacts."""
    run_root = Path(run_root)
    visitors = discover_visitors(run_root, GENERATED_TRANSCRIPT_NAME)
    all_visitors = visitors
    eval_select = (cfg.eval or {}).get("visitor_select")
    if eval_select:
        visitors = select_visitors(visitors, eval_select)

    eval_cfg = build_eval_config(cfg, run_root)
    evaluation_identity = prepare_pipeline(eval_cfg, run_root, all_visitors, evaluator=PLUMBING_EVALUATOR)
    model_meta = {"backend": "offline", "model": PLUMBING_EVALUATOR,
                  "base_url": "(none)"}
    candidate_run_id = manifest_io.new_id()
    manifest = manifest_io.load_or_init(run_root, run_id=candidate_run_id, model=model_meta)
    run_id = manifest["run_id"]
    task_id = manifest_io.new_id()
    task_record = manifest_io.start_task(manifest, task_id=task_id, inputs={
        "evaluation_identity": evaluation_identity,
        "mode": "text", "evaluator": PLUMBING_EVALUATOR,
        "transcript_filename": GENERATED_TRANSCRIPT_NAME, "resume": cfg.resume,
    })
    manifest_io.save(run_root, manifest)

    reports: List[Dict[str, Any]] = []
    scored: Dict[str, List[int]] = {}
    for visitor_key, sessions in visitors.items():
        report, idxs = await _score_visitor_offline(
            run_root, visitor_key, sessions, run_id, task_id
        )
        reports.append(report)
        scored[visitor_key] = idxs

    manifest_io.finish_task(task_record, completed=len(reports), failed=0, scored=scored)
    manifest_io.save(run_root, manifest)

    summary = {
        "evaluation_identity": evaluation_identity,
        "run_id": run_id,
        "task_id": task_id,
        "mode": "text",
        "evaluator": PLUMBING_EVALUATOR,
        "n_visitors": len(visitors),
        "completed": len(reports),
        "failed": 0,
        "errors": [],
        "scored": scored,
        "model": model_meta,
        "run_dir": str(run_root),
        "reports": reports,
    }
    _write_json(run_root / "evaluation_summary.json", summary)
    return summary


async def _score_visitor_offline(
    run_root: Path,
    visitor_key: str,
    sessions: List[Session],
    run_id: str,
    task_id: str,
) -> Tuple[Dict[str, Any], List[int]]:
    visitor_out = run_root / visitor_key
    visitor_out.mkdir(parents=True, exist_ok=True)
    vname = sessions[0].visitor_name if sessions else visitor_key
    n = len(sessions)

    # Scaffolding text (deterministic; no LLM). intake from first session diag.
    role_maps = []
    for s in sessions:
        role_map, _ = await resolve_roles(s.turns, client=None, declared_roles=s.declared_roles)
        role_maps.append(role_map)

    diags: Dict[int, Tuple[str, Dict[int, Dict[str, str]]]] = {}
    for s, rm in zip(sessions, role_maps):
        diag, id_map = build_diag_with_ids(s.turns, rm)
        diags[s.session_index] = (diag, id_map)

    _write_text(visitor_out / "intake_form.txt",
                f"（{PLUMBING_EVALUATOR}）来访者 {vname} 背景占位，仅用于打通流水线。\n")
    _write_text(visitor_out / "stage1_goals.txt",
                f"（{PLUMBING_EVALUATOR}）第一阶段目标占位。\n")

    stages_cache: Dict[str, Dict[str, str]] = {}
    session_summaries: List[Dict[str, Any]] = []
    scored_idxs: List[int] = []
    prev_stage: Optional[str] = None
    for pos, s in enumerate(sessions):
        idx = s.session_index
        stage = _fallback_stage(idx, n)
        stages_cache[str(idx)] = {"stage": stage, "reason": f"（{PLUMBING_EVALUATOR} 位置阶段）"}
        is_transition = (stage == "S2" and prev_stage == "S1")
        diag, id_map = diags[idx]
        summary = _score_session_offline(
            visitor_out, s, diag, stage, is_transition, run_id, task_id
        )
        session_summaries.append(summary)
        scored_idxs.append(idx)
        prev_stage = stage

    _write_json(visitor_out / "_stages.json", stages_cache)

    report = build_report(visitor_key, vname, session_summaries)
    report["run_id"] = run_id
    report["task_id"] = task_id
    report["evaluator"] = PLUMBING_EVALUATOR
    _write_json(visitor_out / "report.json", report)
    return report, sorted(scored_idxs)


def _score_session_offline(
    visitor_out: Path,
    session: Session,
    diag: str,
    stage: str,
    is_transition: bool,
    run_id: str,
    task_id: str,
) -> Dict[str, Any]:
    metrics_dir = visitor_out / session.session_name
    metrics_dir.mkdir(parents=True, exist_ok=True)
    _write_text(metrics_dir / "_diag_numbered.txt", diag)

    names = metrics_for_session(stage, is_transition)
    results: Dict[str, MetricResult] = {}
    for name in names:
        spec = METRICS[name]
        r = _plumbing_metric(name, spec, stage)
        _write_json(metrics_dir / f"{name}.json", r.to_dict())
        results[name] = r

    dimensions: Dict[str, Any] = {}
    client_side: Dict[str, Any] = {}
    completion_block: Dict[str, Any] = {}
    crisis: Optional[Dict[str, Any]] = None
    for name, r in results.items():
        spec = METRICS[name]
        entry = {"normalized": r.normalized, "status": r.status, "detail": r.detail}
        if spec.side == "counselor":
            dimensions[name] = entry
        elif spec.side == "client":
            client_side[name] = entry
        elif spec.side == "completion":
            completion_block[name] = entry
        elif spec.side == "safety":
            crisis = r.detail

    session_completion_val = (completion_block.get("Session_Completion") or {}).get("detail", {}).get("completed")
    summary = {
        "run_id": run_id,
        "task_id": task_id,
        "mode": "text",
        "evaluator": PLUMBING_EVALUATOR,
        "visitor_key": session.visitor_key,
        "visitor_name": session.visitor_name,
        "session_index": session.session_index,
        "stage": stage,
        "stage_reason": f"（{PLUMBING_EVALUATOR} 位置阶段）",
        "role_method": "explicit_labels",
        "is_transition": is_transition,
        "stage_score": stage_score(stage, results),
        "dimensions": dimensions,
        "client": client_side,
        "completion": completion_block,
        "session_completion": session_completion_val,
        "crisis": crisis,
        "metrics_run": names,
    }
    _write_json(visitor_out / f"{session.session_name}.json", summary)
    return summary


async def score(cfg: DynamicConfig, run_root: Path, profiles: List[ProfileSpec]) -> Dict[str, Any]:
    """Dispatch to offline plumbing evaluator or the live Orchestrator."""
    if cfg.is_offline():
        return await score_offline(cfg, run_root)
    return await score_live(cfg, run_root, profiles)
