"""casefile 分档降级导出(§1.2 扩表:CCC-RS 文档侧动作)。

CCC-RS 与 0807 版 CTRS 的评分输入包含 visitor 目录的 conceptualization.txt;
三档样本须配套三档概念化文档:
- T3:完整(横向+纵向+问题/目标/逐 session 计划);
- T2:删纵向概念化与优势相关内容(停在横向链);
- T1:仅一句横向概括,跨 session 停滞(不含计划/目标挂钩)。
确定性变换,不走 LLM——文档降级必须可精确追溯。
"""
from __future__ import annotations

from typing import Dict


def _fmt_horizontal(h: Dict) -> str:
    return ";".join(f"{k}:{v}" for k, v in h.items() if v)


def degrade_casefile_text(casefile: Dict, tier: str) -> str:
    c = casefile.get("conceptualization", {})
    h, v = c.get("横向", {}), c.get("纵向", {})
    problems = casefile.get("problem_list", [])
    goals = casefile.get("goal_list", [])
    plans = casefile.get("counseling_plan", [])

    if tier == "T3":
        lines = ["【个案概念化】", f"横向:{_fmt_horizontal(h)}"]
        if v:
            lines.append("纵向:" + ";".join(f"{k}:{val}" for k, val in v.items() if val))
        lines.append("【问题清单】" + ";".join(problems))
        lines.append("【目标清单】" + ";".join(goals))
        for p in plans:
            lines.append(f"【第{p.get('session_index')}次|{p.get('phase')}】{p.get('plan')}")
        return "\n".join(lines)

    if tier == "T2":
        # 删纵向与优势;保留横向链 + 问题清单 + 粗略计划(无目标挂钩)
        lines = ["【个案概念化】", f"横向:{_fmt_horizontal(h)}",
                 "【问题清单】" + ";".join(problems)]
        for p in plans:
            lines.append(f"【第{p.get('session_index')}次】{p.get('plan')}")
        return "\n".join(lines)

    if tier == "T1":
        # 仅一句横向概括,停滞(无问题分层/目标/计划)
        situ = h.get("情境", "") or (problems[0] if problems else "")
        emo = h.get("情绪", "")
        return f"【个案印象】来访者因{situ}而{emo or '情绪不佳'},压力较大,想多了。"

    raise ValueError(f"未知档位 {tier!r}")


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(
        description="casefile 分档降级 → conceptualization_{tier}.txt。"
                    "fixed=确定性字段裁剪(刻板,对照基线);"
                    "llm=错误剖面抽样+严重度控制的连续谱降级(生产,§6.9)")
    ap.add_argument("--casefile", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["fixed", "llm"], default="llm")
    ap.add_argument("--model", help="llm 模式必填")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--style", default="", help="咨询师风格档案(加权错误抽样)")
    args = ap.parse_args()

    cf = json.loads(Path(args.casefile).read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t3_text = degrade_casefile_text(cf, "T3")
    (out / "conceptualization_T3.txt").write_text(t3_text, encoding="utf-8")
    print(f"T3 → 全量({len(t3_text)} 字)")

    if args.mode == "fixed":
        for tier in ("T2", "T1"):
            (out / f"conceptualization_{tier}.txt").write_text(
                degrade_casefile_text(cf, tier), encoding="utf-8")
            print(f"{tier} → fixed 裁剪版")
        return

    from ..llm import make_complete_fn
    from .casefile_errors import degrade_casefile_llm, sample_error_profile

    if not args.model:
        ap.error("--mode llm 需要 --model")
    fn = make_complete_fn(args.model, temperature=0.6)

    async def run():
        for tier in ("T2", "T1"):
            profile = sample_error_profile(tier, args.seed, style=args.style)
            try:
                text = await degrade_casefile_llm(t3_text, profile, fn)
                profile["mode"] = "llm"
            except RuntimeError as exc:   # 守卫三次不过 → 回退确定性版并留痕
                text = degrade_casefile_text(cf, tier)
                profile["mode"] = f"fallback_fixed({exc})"
            (out / f"conceptualization_{tier}.txt").write_text(text, encoding="utf-8")
            (out / f"conceptualization_{tier}_ledger.json").write_text(
                json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
            errs = ",".join(f"{e['id']}@{e['severity']}" for e in profile["errors"])
            print(f"{tier} → {profile['mode']} 剖面[{errs}] 保留强项={profile['spared']} "
                  f"({len(text)} 字)")

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
