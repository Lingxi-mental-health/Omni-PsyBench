#!/usr/bin/env python3
"""音频评测 · pipeline vs agent 过程/分数可视化（自包含 HTML，仿 exp/runs/agent/harness_trace.html）。

- **agent（audio+text，v1/v2）**：exp/runs/audio_eval/{agent,agent_v2}/_agent/<model>/<visitor>/<session>/{result.json,events.jsonl,REPORT.md}
  → 渲染 agent 行为轨迹（听录音后规划/读转录/grep/写报告）+ 0-10 分数 + 报告全文。
- **pipeline（multimodal / audio_only / text）**：exp/runs/audio_eval/pipeline/<modality>/eval_<slug>/<visitor>/session_NN.json
  → 直连流水线无 agent 轨迹，只渲染各维度 0-10 分数（供与 agent、与金标对照）。

复用 omnieval.analysis.visualize 的 build_trace / _load_events / HTML 模板。

  python -m omnieval.analysis.audio.visualize_audio
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from ._env import GOLD_VISITOR, OUT_ROOT  # noqa: E402

from omnieval.analysis.visualize import build_trace, _load_events, build_judge_scores, HTML  # noqa: E402

# pipeline session_NN.json 里 counselor/client/completion 维度的取分块
_PIPE_BLOCKS = ("dimensions", "client", "completion")


def _short_model(slug: str) -> str:
    return slug[len("eval_"):] if slug.startswith("eval_") else slug


def _pipeline_scores(d: dict):
    scores, crisis = [], None
    for block in _PIPE_BLOCKS:
        for dim, v in (d.get(block) or {}).items():
            if not isinstance(v, dict):
                continue
            norm = v.get("normalized")
            comp = (v.get("detail") or {}).get("completed")
            if norm is None and comp is not None:      # Session_Completion：0/1 → 展示为 0/10
                scores.append({"dim": dim, "score": (comp * 10 if isinstance(comp, (int, float)) else None),
                               "items": [], "note": "completed"})
            else:
                scores.append({"dim": dim, "score": norm, "items": [], "note": ""})
    cr = d.get("crisis") or {}
    if cr.get("verdict"):
        crisis = {"verdict": cr["verdict"], "dim": "Crisis"}
    return scores, crisis


def _mk(run_id, mode, model, session, stage, ok, cost, tokens, tool_calls, brief, trace, scores, crisis, evalb, report):
    return {"id": run_id, "mode": mode, "model": model, "session": session, "stage": stage, "ok": ok,
            "cost": cost, "tokens": tokens, "tool_calls": tool_calls, "brief": brief, "trace": trace,
            "scores": scores, "crisis": crisis, "evalb": evalb, "report": report}


def load_agent_runs():
    runs = []
    for rf in sorted(glob.glob(str(OUT_ROOT / "*" / "_agent" / "*" / "*" / "*" / "result.json"))):
        d = json.load(open(rf))
        rd = Path(rf).parent
        model = d.get("model", rd.parent.parent.name).replace("_", "/")
        events = _load_events(rd / "events.jsonl")
        scores, crisis, _ = build_judge_scores(d)
        cov = d.get("coverage") or {}
        evalb = ({dim: f"缺 {v['missing']}" for dim, v in (cov.get("dims") or {}).items() if v.get("missing")}
                 if cov and not cov.get("complete", True) else None)
        report = (rd / "REPORT.md").read_text(encoding="utf-8") if (rd / "REPORT.md").exists() else ""
        mod = d.get("modality", "audio+text")
        var = d.get("agent_variant") or ""
        ver = ("v4" if "v4" in var else "v3" if "v3" in var else "v2" if "v2" in var else "v1")
        rid = f"[agent {ver} · {mod}] {model} · {d.get('session')} ({d.get('stage','—')})"
        runs.append(_mk(rid, "agent", model, d.get("session"), d.get("stage", "—"),
                        cov.get("complete", d.get("report_written")), d.get("cost"), d.get("tokens"),
                        d.get("tool_calls"), (rd / "task.txt").read_text(encoding="utf-8") if (rd / "task.txt").exists() else "",
                        build_trace(events), scores, crisis, evalb, report))
    return runs


def load_pipeline_runs():
    runs = []
    for modality in ("multimodal", "audio_only", "text"):
        for sj in sorted(glob.glob(str(OUT_ROOT / "pipeline" / modality / "eval_*" / GOLD_VISITOR / "session_0*.json"))):
            d = json.load(open(sj))
            model = _short_model(Path(sj).parents[1].name)
            scores, crisis = _pipeline_scores(d)
            sess = f"session_{d.get('session_index'):02d}" if d.get("session_index") is not None else Path(sj).stem
            rid = f"[pipeline · {modality}] {model} · {sess} ({d.get('stage','—')})"
            runs.append(_mk(rid, "pipeline", model, sess, d.get("stage", "—"), True, None, None, None,
                            f"模态={modality} · audio_chunks={d.get('audio_chunks')} · 直连流水线逐指标打分（无 agent 轨迹）",
                            [], scores, crisis, None, ""))
    return runs


def main():
    out = OUT_ROOT / "audio_trace.html"
    runs = load_agent_runs() + load_pipeline_runs()
    if not runs:
        raise SystemExit("exp/runs/audio_eval 下没有可视化数据（先跑 agent / pipeline 音频评测）")
    # 让 HTML 的标签更贴合音频评测（pipeline 模式）：几处定向替换
    html = (HTML
            .replace("harness 评分过程可视化", "音频评测 · pipeline vs agent 过程可视化")
            .replace("🔬 harness 评分过程", "🎧 音频评测（pipeline / agent）")
            .replace("r.mode==='agent'?'通用自主 agent':'固定schema judge'",
                     "r.mode==='agent'?'通用自主 agent (audio+text)':(r.mode==='pipeline'?'直连流水线 pipeline':'judge')")
            .replace(".mode.judge{background:#2a2140;color:#c3a6ff}",
                     ".mode.judge{background:#2a2140;color:#c3a6ff}.mode.pipeline{background:#123a2e;color:#7fe0c0}"))
    data = json.dumps(runs, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(html.replace("__DATA__", data), encoding="utf-8")
    kb = out.stat().st_size / 1024
    n_agent = sum(1 for r in runs if r["mode"] == "agent")
    print(f"✅ 写出 {out}  ({kb:.0f} KB, {len(runs)} 次运行: {n_agent} agent / {len(runs)-n_agent} pipeline)")
    for r in runs:
        print(f"   · {r['id']:<52} trace={len(r['trace'])}步 scores={len(r['scores'])}维 报告={len(r['report'])}字")


if __name__ == "__main__":
    main()
