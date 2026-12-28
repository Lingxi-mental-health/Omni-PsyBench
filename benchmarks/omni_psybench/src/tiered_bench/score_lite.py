"""轻量三卷评分器:WAI/TES/CTRS(2026-08-07 专家版整卷 prompt)。

绕过 omnieval orchestrator(免 visitor 目录/intake 依赖),直接渲染 prompts_cn
整卷问卷对单个对话打分——用于评测集梯度体检与外部样例快评。
生产评测仍走 omnieval(阶段路由/全量指标/证据溯源)。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from .contracts import Transcript
from .llm import CompleteFn, parse_llm_json

from omnieval.paths import asset_path

PROMPTS_ROOT = asset_path("prompts_cn")

SCALES: Dict[str, Dict] = {
    "WAI": {"file": "wai/wai.txt", "kind": "likert5", "n_items": 12},
    "TES": {"file": "tes/tes.txt", "kind": "likert7", "n_items": 9},
    "CTRS": {"file": "ctrs/ctrs.txt", "kind": "scale06", "n_items": 11},
}

SCORER_SYSTEM = "你是严格、客观的第三方专业评估者。只输出合法 JSON,不输出任何其他文本。"


def normalize(kind: str, scores: List[float]) -> Optional[float]:
    """归一化到 0-10(与 omnieval/normalize.py 同规则)。"""
    if not scores:
        return None
    if kind == "likert5":
        return mean((min(max(s, 1), 5) - 1) * 2.5 for s in scores)
    if kind == "likert7":
        return mean((min(max(s, 1), 7) - 1) / 6 * 10 for s in scores)
    if kind == "scale06":
        return mean(min(max(s, 0), 6) / 6 * 10 for s in scores)
    raise ValueError(f"未知 kind {kind!r}")


@lru_cache(maxsize=None)
def _load_template(scale: str) -> str:
    return (PROMPTS_ROOT / SCALES[scale]["file"]).read_text(encoding="utf-8")


def diag_from_lines(text: str) -> str:
    """把 `咨询师: xxx` / `来访者: xxx` 逐行编号成 [msg_id: N] 格式。"""
    out, n = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(f"[msg_id: {n}] {line}")
        n += 1
    return "\n".join(out)


def diag_from_transcript(t: Transcript) -> str:
    return "\n".join(
        f"[msg_id: {x.i}] {'咨询师' if x.role == 'counselor' else '来访者'}：{x.content}"
        for x in t.turns)


async def score_scale(
    diag: str,
    scale: str,
    complete_fn: CompleteFn,
    *,
    context_doc: str = "",
) -> Dict:
    """对单个对话打一卷分;context_doc(如概念化文档)置于对话前。"""
    spec = SCALES[scale]
    template = _load_template(scale)
    full_diag = (f"[个案概念化文档](前期评估阶段产出,供评分参照)\n{context_doc}\n\n"
                 f"[咨询对话]\n{diag}") if context_doc else diag
    prompt = template.replace("{{diag}}", full_diag)
    resp = parse_llm_json(await complete_fn(SCORER_SYSTEM, prompt))
    items = resp.get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError(f"{scale}: 响应缺少 items")
    scores: List[float] = []
    detail = []
    for it in items:
        try:
            s = float(it.get("score"))
        except (TypeError, ValueError):
            continue
        scores.append(s)
        detail.append({"item": str(it.get("item")), "score": s,
                       "thought": str(it.get("thought", ""))[:200],
                       "evidence_pos": [str(e)[:300] for e in (it.get("evidence_pos") or []) if e][:4],
                       "evidence_neg": [str(e)[:300] for e in (it.get("evidence_neg") or []) if e][:4]})
    if len(scores) < spec["n_items"] // 2:
        raise ValueError(f"{scale}: 有效条目过少 {len(scores)}/{spec['n_items']}")
    return {"scale": scale, "n_items": len(scores),
            "normalized": round(normalize(spec["kind"], scores), 3),
            "items": detail}


async def score_dialogue(
    diag: str,
    scales: List[str],
    complete_fn: CompleteFn,
    *,
    context_doc: str = "",
    retries: int = 1,
) -> Dict[str, Dict]:
    """三卷并发打分(各卷独立重试);CTRS 附概念化文档,其余卷纯对话。"""
    async def one(sc: str) -> Dict:
        err = None
        for _ in range(retries + 1):
            try:
                return await score_scale(diag, sc, complete_fn,
                                         context_doc=context_doc if sc == "CTRS" else "")
            except Exception as exc:  # noqa: BLE001
                err = exc
        return {"scale": sc, "error": repr(err)[:200]}

    import asyncio
    results = await asyncio.gather(*(one(sc) for sc in scales))
    return dict(zip(scales, results))


def scales_for_stage(stage: str) -> List[str]:
    """梯度体检评分口径(设计文档 §7):WAI/TES 全 session;CTRS 仅 S2。"""
    return ["WAI", "TES"] + (["CTRS"] if stage == "S2" else [])


def main() -> None:  # pragma: no cover - 编排薄封装
    """梯度体检评分 CLI:对 sop 管线输出目录按既定口径三卷打分。

    口径(设计文档 §7,勿在脚本侧另行复制):WAI/TES 全 session;CTRS 仅 S2 且
    context_doc = 与被评档位匹配的降级概念化文档(casefile_degrade)。
    目录约定:<base>/<case>/{t3.jsonl, verified_t2/transcript.jsonl,
    verified_t1/transcript.jsonl, casefiles/<case>.json}。
    """
    import argparse
    import asyncio
    import json

    from .contracts import read_transcripts
    from .llm import make_complete_fn
    from .sop.casefile_degrade import degrade_casefile_text
    from .sop.profiling import stage_of

    ap = argparse.ArgumentParser(description="三卷梯度体检评分(WAI/TES 全程,CTRS 仅 S2)")
    ap.add_argument("--base", required=True, help="sop 管线输出根目录")
    ap.add_argument("--cases", required=True, help="逗号分隔 case_id")
    ap.add_argument("--out", required=True, help="输出 scores jsonl 路径")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tiers", default="T3,T2,T1")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.1)
    args = ap.parse_args()

    base, out = Path(args.base), Path(args.out)
    fn = make_complete_fn(args.model, temperature=args.temperature)
    sem = asyncio.Semaphore(max(1, args.concurrency))
    tier_src = {"T3": "t3.jsonl", "T2": "verified_t2/transcript.jsonl",
                "T1": "verified_t1/transcript.jsonl"}

    async def one(case: str, tier: str, t: Transcript, ctx_doc: str) -> Dict:
        stage = stage_of(t)
        async with sem:
            r = await score_dialogue(diag_from_transcript(t), scales_for_stage(stage),
                                     fn, context_doc=ctx_doc, retries=1)
        row = {"case": case, "tier": tier, "session": t.session_index, "stage": stage,
               **{k: v.get("normalized") for k, v in r.items()},
               "errors": {k: v["error"] for k, v in r.items() if "error" in v}}
        print(case, tier, f"s{t.session_index:02d}", stage,
              {k: v.get("normalized", "ERR") for k, v in r.items()}, flush=True)
        return row

    async def run():
        jobs = []
        for case in [c.strip() for c in args.cases.split(",") if c.strip()]:
            cf = json.loads((base / case / "casefiles" / f"{case}.json")
                            .read_text(encoding="utf-8"))
            for tier in [x.strip().upper() for x in args.tiers.split(",") if x.strip()]:
                # 优先用盘上的降级文档(llm 错误剖面版);缺失时回退确定性裁剪并告警
                ctx_path = base / case / f"conceptualization_{tier}.txt"
                if ctx_path.exists():
                    ctx = ctx_path.read_text(encoding="utf-8")
                else:
                    print(f"[warn] {ctx_path} 缺失,CTRS 上下文回退确定性裁剪版"
                          f"(档位指纹明显,体检结果可能失真)", flush=True)
                    ctx = degrade_casefile_text(cf, tier)
                for t in read_transcripts(base / case / tier_src[tier]):
                    jobs.append(one(case, tier, t, ctx))
        rows = await asyncio.gather(*jobs)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                       encoding="utf-8")
        print(f"total {len(rows)} rows -> {out}")

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
