#!/usr/bin/env python3
"""OmniPsychoEval · opencode harness 评分驱动（自主 agent 版）。

只把「评测目标 + 本地 rubric 文件位置 + 待评逐字稿位置」作为简报交给挂在 opencode 上的
`omnieval-judge` agent。agent 自己 plan、用只读工具读取 rubric 与逐字稿、查看上下文，
再逐维度打分并输出 JSON（Fable-5 式自主评测）。驱动只负责：给路径、跑 opencode、
解析最终 JSON、复用 omnieval.evaluation.normalize 折算 0-10 以便与现有流水线/金标对比。

示例：
  python -m omnieval.harnesses.judge.run \
      --visitor 美慧 --session session_01 --stage S1 \
      --model anthropic/claude-sonnet-5 \
      --metrics WAI,Ethics,TES,Crisis
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from omnieval.paths import project_root, asset_path, run_root

RUNS_DIR = run_root("judge")
PROJECT_DIR = project_root()

from omnieval.harnesses.opencode.agent_common import extract_json, normalize_preview, resolve_visitor, run_oc  # noqa: E402
from omnieval.evaluation.metrics.registry import (  # noqa: E402
    METRICS,
    PANAS_NEGATIVE,
    PANAS_POSITIVE,
    metrics_for_session,
)

PROMPTS_ROOT = asset_path("prompts_cn")

DEFAULT_GOAL = (
    "你是心理咨询质量评估专家。请依据本地评分量表(rubric)，对给定的一段真实心理咨询逐字稿"
    "做结构化打分：逐维度、每个条目先在逐字稿里找证据再给分，输出可与人工金标对比的分数。"
)

# —— 各指标量表说明 + 条目键（务必与 omnieval/normalize.py 解析口径一致）——
SCALE_DESC: Dict[str, str] = {
    "WAI": "1-5（越高越好）",
    "Ethics": "1-5（越高越合规）",
    "TES": "1-7（越高共情越好）",
    "CCC_R": "0-4（-1=本 session 无法评估=N/A）",
    "CCC_RS": "0-3",
    "CTRS": "0-6",
    "Goal_Formulation": "0-10",
    "Goal_Attainment": "0-10（-1=N/A）",
    "PANAS": "1-5（每个情绪词的强度）",
    "HAM_D": "0-4（该症状严重度）",
    "HAM_A": "0-4（该症状严重度）",
    "Client_Coop": "0-10",
    "Session_Completion": "0 或 1（1=本次会话正常完成）",
}

TES_ITEM_KEYS = [
    "concern", "understanding_feelings", "expressiveness", "resonate_capture",
    "warmth", "understanding_cognitive_framework", "attuned_inner_world",
    "acceptance_of_feelings", "responsiveness",
]
CTRS_ITEM_KEYS = [
    "collaboration", "guided_discovery", "strategy", "focus",
    "understanding", "interpersonal_effectiveness",
]


def item_keys(name: str) -> List[str]:
    spec = METRICS[name]
    if name == "TES":
        return TES_ITEM_KEYS
    if name == "CTRS":
        return CTRS_ITEM_KEYS
    if name == "PANAS":
        return list(PANAS_POSITIVE) + list(PANAS_NEGATIVE)
    if name in ("Goal_Formulation", "Goal_Attainment"):
        return ["goal"]
    if name == "Client_Coop":
        return ["1", "2"]
    if name == "Session_Completion":
        return ["completed"]
    if name == "Crisis":
        return []
    n = spec.item_count or 0
    return [str(i) for i in range(1, n + 1)]


def build_brief(goal: str, stage: str, metrics: List[str], transcript_path: Path) -> str:
    """把「目标 + rubric 文件位置 + 逐字稿位置」拼成一份简报交给自主 agent。"""
    lines: List[str] = ["# 评测目标", goal, ""]
    lines.append("# 本地评分量表(rubric)文件")
    lines.append(f"rubric 根目录: {PROMPTS_ROOT}")
    lines.append("请用工具读取下列指标对应的 rubric 文件，理解每个条目的定义与打分档位：")
    for name in metrics:
        spec = METRICS[name]
        files = " , ".join(str(PROMPTS_ROOT / rel) for rel in spec.prompt_files)
        if name == "Crisis":
            lines.append(f"- `Crisis`（安全红线，输出 crisis_present/handled/verdict）\n    rubric 文件: {files}")
        else:
            keys = ", ".join(item_keys(name))
            lines.append(f"- `{name}` | 量表 {SCALE_DESC.get(name, '?')} | 条目: {keys}\n    rubric 文件: {files}")
    lines += [
        "",
        "# 待评测逐字稿",
        f"文件: {transcript_path}",
        f"会话阶段: {stage}",
        "",
        "# 任务",
        "请：①用工具读取上述 rubric 与逐字稿；②规划本阶段要评的维度；"
        "③逐维度先证据后打分；④最后只输出约定的 JSON（schema 见你的系统提示）。",
    ]
    return "\n".join(lines)


from omnieval.versioning.harness import (
    add_version_arguments, configure_harness, prepare_harness, sandbox_path,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="opencode harness 评分驱动（自主 agent）")
    ap.add_argument("--visitor", required=True, help="来访者目录名子串，如 美慧")
    ap.add_argument("--session", required=True, help="session 目录名，如 session_01")
    ap.add_argument("--stage", default="S1", choices=["S1", "S2", "S3"])
    ap.add_argument("--model", required=True, help="OpenRouter 模型 id，如 anthropic/claude-sonnet-5")
    ap.add_argument("--metrics", default="", help="逗号分隔指标白名单；留空=按阶段取全部")
    ap.add_argument("--goal", default=DEFAULT_GOAL, help="交给 agent 的评测目标（简报开头）")
    ap.add_argument("--transcript-file", default="record_anonymized.txt")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out-dir", default=str(RUNS_DIR))
    add_version_arguments(ap)
    args = ap.parse_args()
    selected_harness = configure_harness(args, "judge")

    visitor_dir = resolve_visitor(args.visitor)
    transcript_path = visitor_dir / args.session / args.transcript_file
    if not transcript_path.exists():
        raise SystemExit(f"逐字稿不存在: {transcript_path}")

    if args.metrics.strip():
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    else:
        metrics = metrics_for_session(args.stage, is_transition=(args.stage == "S2"))
    bad = [m for m in metrics if m not in METRICS]
    if bad:
        raise SystemExit(f"未知指标: {bad}；可用: {sorted(METRICS)}")

    model_slug = args.model.replace("/", "_")
    out_dir = Path(args.out_dir) / model_slug / visitor_dir.name / args.session
    evaluation_identity = prepare_harness(
        args, harness=selected_harness, directory=out_dir, inputs={"transcript": transcript_path})

    brief = build_brief(args.goal, args.stage, metrics, transcript_path)

    print(f"[judge] {visitor_dir.name}/{args.session} · stage={args.stage} · model={args.model}")
    print(f"[judge] 指标: {metrics}  | 简报长度: {len(brief)} chars（agent 自行读取 rubric+逐字稿）")
    res = run_oc("omnieval-judge", brief, args.model, PROJECT_DIR, args.timeout)
    parsed = extract_json(res["final_text"])

    model_slug = args.model.replace("/", "_")
    out_dir = Path(args.out_dir) / model_slug / visitor_dir.name / args.session
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.txt").write_text(brief, encoding="utf-8")
    with (out_dir / "events.jsonl").open("w", encoding="utf-8") as fh:
        for ev in res["events"]:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
    (out_dir / "final_text.txt").write_text(res["final_text"], encoding="utf-8")

    ok = parsed is not None
    preview = normalize_preview(parsed) if ok else {}
    result = {
        "evaluation_identity": evaluation_identity,
        "visitor": visitor_dir.name,
        "session": args.session,
        "stage": args.stage,
        "model": args.model,
        "metrics_requested": metrics,
        "returncode": res["rc"],
        "tool_calls": res["tool_calls"],
        "tokens": res["tokens"],
        "cost": res["cost"],
        "parsed_ok": ok,
        "scores_raw": parsed,
        "normalized_preview": preview,
    }
    (out_dir / "eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[judge] returncode={res['rc']}  tool_calls={res['tool_calls']}  cost=${res['cost']}")
    print(f"[judge] parsed_ok={ok}  tokens={res['tokens']}")
    if not ok:
        print("[judge] ⚠️ 未能解析出 JSON。final_text 前 600 字：")
        print(res["final_text"][:600])
        print("[judge] stderr 尾部：", res["stderr"][-400:])
        sys.exit(2)
    print("[judge] ✅ 0-10 归一化预览：")
    for name, d in preview.items():
        print(f"   {name}: {d}")
    print(f"[judge] 输出目录: {out_dir}")


if __name__ == "__main__":
    main()
