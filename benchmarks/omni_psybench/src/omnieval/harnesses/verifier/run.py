#!/usr/bin/env python3
"""verifier：把通用 agent 的自由报告输出，校验/归一化成统一标准格式(全维度 0-10)。

不重新评判——只抽取 agent 报告里已给出的判断，按主流水线公式归一化到 0-10，产出 verified.json。
用一个**固定的 verifier 模型**跑所有 agent 输出，保证跨模型评判口径一致。

  python -m omnieval.harnesses.verifier.run --session session_01 --agent-model deepseek/deepseek-v4-pro
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

from omnieval.paths import project_root, asset_path, run_root

RUNS_DIR = run_root("agent")
import sys
from omnieval.harnesses.opencode.agent_common import run_oc, extract_json  # noqa: E402

# 会话 → 阶段 → 需要归一化的维度(与 17 点金标一致)
STAGE_OF = {"session_01": "S1", "session_04": "S2"}
DIMS_OF = {
    "S1": ["WAI", "Ethics", "TES", "CCC_R", "Client_Coop", "PANAS", "HAM_D", "HAM_A"],
    "S2": ["WAI", "Ethics", "TES", "CTRS", "CCC_R", "Client_Coop", "PANAS", "HAM_D", "HAM_A"],
}


from omnieval.versioning.harness import (
    add_version_arguments, configure_harness, prepare_harness, sandbox_path,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--visitor", default="美慧")
    ap.add_argument("--session", required=True)
    ap.add_argument("--agent-model", required=True, help="被校验的 agent 运行所用模型")
    ap.add_argument("--verifier-model", default="deepseek/deepseek-v4-pro", help="固定校验器模型")
    ap.add_argument("--results-root", type=Path, default=RUNS_DIR)
    ap.add_argument("--timeout", type=float, default=600.0)
    add_version_arguments(ap)
    args = ap.parse_args()
    selected_harness = configure_harness(args, "verifier")

    slug = args.agent_model.replace("/", "_")
    hits = list((args.results_root / "_agent" / slug).glob(f"*{args.visitor}*/{args.session}"))
    if not hits:
        raise SystemExit(f"找不到 agent 运行: _agent/{slug}/*{args.visitor}*/{args.session}")
    run_dir = hits[0]
    report = run_dir / "REPORT.md"
    if not report.exists():
        raise SystemExit(f"REPORT.md 不存在: {report}")
    from omnieval.versioning.catalog import read_json
    result = read_json(run_dir / "result.json")
    from omnieval.versioning.identity import require_parent_identity
    parent_identity = require_parent_identity(run_dir, result, legacy_resume=args.legacy_resume)
    version_inputs = {"report": report, "result": run_dir / "result.json"}
    if (run_dir / "evaluation_identity.json").exists():
        version_inputs["parent_identity"] = run_dir / "evaluation_identity.json"
    evaluation_identity = prepare_harness(
        args, harness=selected_harness, directory=run_dir, inputs=version_inputs, parent_identity=parent_identity)

    stage = STAGE_OF.get(args.session, "S1")
    dims = DIMS_OF[stage]
    msg = "\n".join([
        "# 待校验的评估输出",
        "## 评估报告(上游 agent 撰写)", report.read_text(encoding="utf-8"),
        "", "## agent 原始分数块(scores_block)", json.dumps(result.get("scores_block"), ensure_ascii=False, indent=2),
        "", "# 本次会话", f"阶段: {stage}", f"需要输出并归一化到 0-10 的维度: {', '.join(dims)}",
        "", "# 任务",
        "不要重新评判。从上面报告/分数里抽取评估者的判断，按系统提示的公式归一化到 0-10，"
        "对上列每个维度给出 normalized_0_10。只输出 JSON。",
    ])

    print(f"[verify] agent={args.agent_model} · {args.session}({stage}) · verifier={args.verifier_model}")
    res = run_oc("omnieval-verifier", msg, args.verifier_model, run_dir, args.timeout)
    parsed = extract_json(res["final_text"])

    out = {
        "evaluation_identity": evaluation_identity,
        "agent_model": args.agent_model, "session": args.session, "stage": stage,
        "verifier_model": args.verifier_model, "required_dims": dims,
        "cost": res["cost"], "tokens": res["tokens"], "rc": res["rc"],
        "parsed_ok": parsed is not None, "verified": parsed,
    }
    (run_dir / "verified.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[verify] parsed_ok={out['parsed_ok']} cost=${res['cost']}")
    if parsed:
        for d in dims:
            v = (parsed.get("dimensions") or {}).get(d, {})
            print(f"   {d:12s} -> {v.get('normalized_0_10')}   {v.get('note','')[:60]}")
    else:
        print("[verify] ⚠️ 未解析出 JSON；final 尾部：", res["final_text"][-300:])
    print(f"[verify] 写出 {run_dir/'verified.json'}")


if __name__ == "__main__":
    main()
