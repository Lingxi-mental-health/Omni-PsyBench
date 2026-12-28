"""对已有运行目录**只重评单个指标**（默认 Crisis），原地打补丁，不动其它分数。

流程：复用已缓存的 intake/stage/goals，只重跑指定指标 → 覆盖该指标 JSON →
更新每个 session_<NN>.json 对应字段（并重算 stage_score）→ 重建 report.json →
刷新 evaluation_summary.json 与 Excel。

用法：
  # 本地 vLLM 运行目录
  PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval.evaluation.rescore \
    --output-root Lyncia-OmniPsychoEval/outputs/eval_Qwen3.5-35B-A3B_20260703_010412 \
    --api-model "${EVAL_MODEL}" --metric Crisis
  # OpenRouter 运行目录（先 export OPENROUTER_API_KEY）
  PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval.evaluation.rescore \
    --output-root Lyncia-OmniPsychoEval/outputs/eval_google-gemini-3-flash-preview_20260702_125103 \
    --api-model "google/gemini-3-flash-preview" --metric Crisis
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from omnieval.results.aggregate import build_report
from omnieval.modalities.client import ChatClient
from omnieval.config import EvalConfig, load_config
from omnieval.inputs.data_adapter import build_diag_with_ids, discover_visitors, resolve_roles
from omnieval.results.export_excel import export as export_excel
from omnieval.evaluation.metrics.base import run_metric
from omnieval.evaluation.metrics.registry import METRICS, STAGE_AVG_MEMBERS
from omnieval.evaluation.orchestrator import _write_json

logger = logging.getLogger("omnieval.evaluation.rescore")


def _recompute_stage_score(summary: Dict[str, Any]) -> Optional[float]:
    members = STAGE_AVG_MEMBERS.get(summary.get("stage"), [])
    vals = []
    for m in members:
        e = (summary.get("dimensions") or {}).get(m)
        if e and e.get("status") == "ok" and e.get("normalized") is not None:
            vals.append(e["normalized"])
    return round(mean(vals), 4) if vals else None


def _patch_summary(summary: Dict[str, Any], spec, result) -> None:
    entry = {"normalized": result.normalized, "status": result.status, "detail": result.detail}
    if spec.side == "counselor":
        summary.setdefault("dimensions", {})[spec.name] = entry
    elif spec.side == "client":
        summary.setdefault("client", {})[spec.name] = entry
    elif spec.side == "completion":
        summary.setdefault("completion", {})[spec.name] = entry
        if spec.name == "Session_Completion":
            summary["session_completion"] = (result.detail or {}).get("completed")
    elif spec.side == "session":  # 兼容旧 side
        summary["session_completion"] = result.detail.get("completed")
    elif spec.side == "safety":
        summary["crisis"] = result.detail
    summary["stage_score"] = _recompute_stage_score(summary)


def _crisis_fail_count(run_root: Path) -> int:
    n = 0
    for f in run_root.glob("visitor-*/session_*/Crisis.json"):
        try:
            if (json.loads(f.read_text(encoding="utf-8")).get("detail") or {}).get("verdict") == "FAIL":
                n += 1
        except Exception:
            pass
    return n


async def rescore(cfg: EvalConfig, metric_name: str) -> Dict[str, Any]:
    if metric_name not in METRICS:
        raise ValueError(f"未知指标: {metric_name}（可选: {', '.join(METRICS)}）")
    spec = METRICS[metric_name]
    run_root = Path(cfg.output_root)
    if not run_root.exists():
        raise FileNotFoundError(f"运行目录不存在: {run_root}")

    if (run_root / "evaluation_identity.json").exists():
        raise ValueError("Legacy rescore cannot mutate a versioned run; use omnieval with a new run directory")
    if not cfg.legacy_resume:
        raise ValueError("Legacy in-place rescore requires explicit --legacy-resume")

    before_fail = _crisis_fail_count(run_root) if metric_name == "Crisis" else None
    visitors = discover_visitors(Path(cfg.data_root), cfg.transcript_filename)
    model_spec = cfg.model_spec()
    logger.info("重评指标=%s 目录=%s 模型=%s", metric_name, run_root.name, model_spec.model)

    n_sessions = 0
    async with ChatClient(
        model_spec, max_concurrency=cfg.api_concurrency, rps=cfg.rps, timeout=cfg.timeout,
        enable_thinking=cfg.enable_thinking, reasoning_off=cfg.reasoning_off,
    ) as client:
        vsem = asyncio.Semaphore(max(1, cfg.visitor_concurrency))

        async def do_visitor(vkey: str, sessions) -> Optional[Dict[str, Any]]:
            nonlocal n_sessions
            vdir = run_root / vkey
            if not vdir.exists():
                return None  # 该来访者不在此运行目录
            intake = (vdir / "intake_form.txt").read_text(encoding="utf-8") if (vdir / "intake_form.txt").exists() else ""
            goals = (vdir / "stage1_goals.txt").read_text(encoding="utf-8") if (vdir / "stage1_goals.txt").exists() else ""
            msem = asyncio.Semaphore(max(1, cfg.metric_concurrency))

            async def do_session(sess) -> None:
                nonlocal n_sessions
                spath = vdir / f"{sess.session_name}.json"
                if not spath.exists():
                    return
                summary = json.loads(spath.read_text(encoding="utf-8"))
                stage = summary.get("stage") or "S1"
                role_map, _ = await resolve_roles(sess.turns, client, declared_roles=sess.declared_roles)
                diag, id_map = build_diag_with_ids(sess.turns, role_map)
                async with msem:
                    result = await run_metric(
                        client, cfg, spec,
                        diag=diag, intake_form=intake,
                        stage1_goals=goals if spec.needs_stage1_goals else "",
                        stage=stage, id_map=id_map,
                    )
                _write_json(vdir / sess.session_name / f"{metric_name}.json", result.to_dict())
                _patch_summary(summary, spec, result)
                _write_json(spath, summary)
                n_sessions += 1

            await asyncio.gather(*[do_session(s) for s in sessions])

            # 用补丁后的全部 session 摘要重建报告
            all_sum = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(vdir.glob("session_*.json"))]
            vname = sessions[0].visitor_name if sessions else vkey
            report = build_report(vkey, vname, all_sum)
            _write_json(vdir / "report.json", report)
            return report

        async def guarded(k: str):
            async with vsem:
                return await do_visitor(k, visitors[k])

        reports = [r for r in await asyncio.gather(*[guarded(k) for k in visitors]) if r]

    # 刷新 evaluation_summary.json（保留 model/run_dir，替换 reports）
    summ_path = run_root / "evaluation_summary.json"
    summary = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    summary["reports"] = reports
    summary["completed"] = len(reports)
    _write_json(summ_path, summary)

    # 重新导出 Excel
    export_excel(run_root, run_root / "OmniPsyEval_results.xlsx")

    after_fail = _crisis_fail_count(run_root) if metric_name == "Crisis" else None
    return {"run_dir": str(run_root), "metric": metric_name, "sessions_rescored": n_sessions,
            "crisis_fail_before": before_fail, "crisis_fail_after": after_fail}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="omnieval.evaluation.rescore", description="对已有运行目录只重评单个指标并原地打补丁")
    p.add_argument("--output-root", dest="output_root", required=True, help="已有运行目录（含 visitor-*/）")
    p.add_argument("--api-model", dest="api_model", required=True)
    p.add_argument("--legacy-resume", action="store_true")
    p.add_argument("--metric", default="Crisis", help="要重评的指标名（默认 Crisis）")
    p.add_argument("--data-root", dest="data_root")
    p.add_argument("--api-base-url", dest="api_base_url")
    p.add_argument("--api-key", dest="api_key")
    p.add_argument("--visitor-concurrency", dest="visitor_concurrency", type=int)
    p.add_argument("--metric-concurrency", dest="metric_concurrency", type=int)
    p.add_argument("--api-concurrency", dest="api_concurrency", type=int)
    p.add_argument("--log-level", dest="log_level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    overrides = {k: getattr(args, k) for k in
                 ["legacy_resume", "output_root", "api_model", "data_root", "api_base_url", "api_key",
                  "visitor_concurrency", "metric_concurrency", "api_concurrency"]
                 if getattr(args, k, None) is not None}
    overrides["run_subdir"] = False  # 原地操作
    cfg = load_config(None, overrides)

    result = asyncio.run(rescore(cfg, args.metric))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
