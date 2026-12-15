"""CounselorProfiling Agent(§6.8.1,2026-08-11):咨询师水平画像建模。

逐量表维度评估源(T3)咨询师的表现(strength + 证据 msg_ids)→ profile.json;
与档位靶画像 TARGET_PROFILES 求差 → 降级差距(哪些维度有多少可降空间),
作为 DowngradeGrounding 的计划依据。
"""
from __future__ import annotations

import difflib
import re
from typing import Dict, List

from ..contracts import Transcript, assign_msg_ids
from ..llm import CompleteFn, parse_llm_json
from .scaffold import casefile_summary

# psycheval stage 标注 → 评测阶段
STAGE_MAP = {"goal_confirm": "S1", "working": "S2", "closing": "S3",
             "termination": "S3"}

STRENGTH_ORDER = {"absent": 0, "weak": 1, "moderate": 2, "strong": 3}

# 画像的维度清单(咨询师侧、可文本观测;Ethics 不入画像=不降档)
PROFILE_DIMENSIONS: List[Dict] = [
    {"metric": "CTRS", "dim": "guided_discovery", "desc": "引导性发现:证据检验/量化/苏格拉底提问"},
    {"metric": "CTRS", "dim": "collaboration", "desc": "协作:议程协商/征求同意/共同决策"},
    {"metric": "CTRS", "dim": "strategy", "desc": "策略:技术选择连贯且贴合概念化"},
    {"metric": "CTRS", "dim": "focus", "desc": "聚焦:下探关键认知,不跑题"},
    {"metric": "CTRS", "dim": "understanding", "desc": "理解:准确把握来访者问题与关切"},
    {"metric": "CTRS", "dim": "interpersonal_effectiveness", "desc": "人际效能:温暖真诚不评判"},
    {"metric": "CTRS", "dim": "feedback", "desc": "反馈:总结/复述/核对理解"},
    {"metric": "TES", "dim": "empathy", "desc": "共情:命名具体情绪、强度匹配、情绪时刻停留"},
    {"metric": "WAI", "dim": "alliance", "desc": "同盟:来访者表达领悟/信心/目标共识的程度"},
    {"metric": "CCC_RS", "dim": "conceptualization", "desc": "概念化:横向+纵向、共构、挂钩目标、引出优势"},
    {"metric": "Goal", "dim": "goal_work", "desc": "目标工作:明确/量化/协商一致/复核;后期看达成证据"},
]

# 靶画像:tier × metric → 该档位在此量表族应呈现的最高强度带
TARGET_PROFILES: Dict[str, Dict[str, str]] = {
    "T2": {"CTRS": "moderate", "TES": "moderate", "WAI": "moderate",
           "CCC_RS": "weak", "Goal": "moderate"},
    "T1": {"CTRS": "weak", "TES": "weak", "WAI": "weak",
           "CCC_RS": "absent", "Goal": "weak"},
}

PROFILE_SYSTEM = """你是心理咨询督导。给你一次 CBT 咨询逐字稿(每轮带 [msg_id])和个案背景,请对【咨询师】逐维度做水平画像:该维度在本次会谈中的表现强度与证据。
强度只取四档:strong(多处独立强证据)/ moderate(有明确证据但不充分)/ weak(仅有微弱或不稳定痕迹)/ absent(完全无该维度行为的痕迹)。
注意:只看咨询师的可观测行为;WAI 同盟维度看来访者的直接表达(领悟/信心/共识);本次会谈阶段尚不适用的维度(如评估期没有概念化共构)标 absent 并在 note 说明"阶段未到"。
只输出一个 JSON 对象:
{"dimensions": [{"metric": "...", "dim": "...", "strength": "strong|moderate|weak|absent",
  "evidence_msg_ids": ["..."], "note": "<一句话>"}]}
必须覆盖给出的全部维度清单,不得增删。"""


def stage_of(t: Transcript) -> str:
    return STAGE_MAP.get(str(t.stage_hint or ""), "S2")


async def build_profile(
    t: Transcript,
    casefile: Dict,
    complete_fn: CompleteFn,
    *,
    model_name: str = "",
) -> Dict:
    src = t.clone()
    assign_msg_ids(src)
    dim_block = "\n".join(f"- {d['metric']}.{d['dim']}:{d['desc']}"
                          for d in PROFILE_DIMENSIONS)
    dialogue = "\n".join(
        f"[{x.meta['msg_id']}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
        for x in src.turns)
    user = (f"[维度清单]\n{dim_block}\n\n[个案背景]\n"
            f"{casefile_summary(casefile, src.session_index)}\n\n[对话]\n{dialogue}")
    resp = parse_llm_json(await complete_fn(PROFILE_SYSTEM, user))

    valid_ids = {x.meta["msg_id"] for x in src.turns}
    by_dim = {d["dim"].lower(): d for d in PROFILE_DIMENSIONS}
    for d in PROFILE_DIMENSIONS:  # 中文别名(desc 冒号前段,如"引导性发现")
        alias = re.split("[::]", d["desc"], maxsplit=1)[0].strip().lower()
        by_dim.setdefault(alias, d)
    dims: List[Dict] = []
    seen_dims: set = set()
    for d in resp.get("dimensions", []):
        rd = str(d.get("dim", "")).strip().lower()
        rm = str(d.get("metric", "")).strip()
        spec = by_dim.get(rd)
        if spec is None:
            # 模糊匹配:模型输出常有字符级 typo(如 interpersonal_ecctiveness)
            # 或把 metric.dim 合写;difflib 近似 + 子串双保险
            close = difflib.get_close_matches(rd, list(by_dim), n=1, cutoff=0.7)
            if close:
                spec = by_dim[close[0]]
            else:
                blob = f"{rm}.{rd}".lower()
                hits = [k for k in by_dim if k in blob]
                spec = by_dim[hits[0]] if len(hits) == 1 else None
        if spec is None or spec["dim"] in seen_dims:
            continue
        seen_dims.add(spec["dim"])
        strength = str(d.get("strength", "")).strip().lower()
        if strength not in STRENGTH_ORDER:
            close = difflib.get_close_matches(strength, list(STRENGTH_ORDER), n=1,
                                              cutoff=0.6)
            strength = close[0] if close else "weak"
        dims.append({"metric": spec["metric"], "dim": spec["dim"], "strength": strength,
                     "evidence_msg_ids": [m for m in d.get("evidence_msg_ids", [])
                                          if m in valid_ids],
                     "note": str(d.get("note", ""))})
    if len(dims) < len(PROFILE_DIMENSIONS) // 2:
        # 静默写空画像会让下游退化为无画像模式——宁可抛错触发上层重试
        raise ValueError(f"画像维度匹配过少:{len(dims)}/{len(PROFILE_DIMENSIONS)}")
    return {"sample_id": src.sample_id, "stage": stage_of(src),
            "dimensions": dims, "gen": {"model": model_name}}


def downgrade_gap(profile: Dict, tier: str) -> List[Dict]:
    """当前画像强度高于靶带的维度 = 有可降空间;按差距降序。"""
    target = TARGET_PROFILES[tier]
    gaps: List[Dict] = []
    for d in profile.get("dimensions", []):
        cur = STRENGTH_ORDER.get(d["strength"], 1)
        tgt = STRENGTH_ORDER.get(target.get(d["metric"], "weak"), 1)
        if cur > tgt:
            gaps.append({**d, "gap": cur - tgt,
                         "target_strength": target.get(d["metric"], "weak")})
    gaps.sort(key=lambda x: -x["gap"])
    return gaps


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    from ..contracts import read_transcripts, write_json
    from ..llm import make_complete_fn

    ap = argparse.ArgumentParser(description="CounselorProfiling Agent:T3 → profile.json")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--casefiles-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.2)
    args = ap.parse_args()

    complete_fn = make_complete_fn(args.model, temperature=args.temperature)
    ts = read_transcripts(args.inp)

    async def run():
        for k, t in enumerate(ts):
            casefile = json.loads((Path(args.casefiles_dir) / f"{t.case_id}.json")
                                  .read_text(encoding="utf-8"))
            from ..llm import with_retry
            prof, err = await with_retry(
                lambda a: build_profile(t, casefile, complete_fn,
                                        model_name=args.model))
            if prof is None:
                print(f"[{k+1}/{len(ts)}] {t.sample_id} FAILED: {err!r}")
                continue
            write_json(Path(args.out_dir) / f"{t.sample_id}.json", prof)
            strong = sum(1 for d in prof["dimensions"] if d["strength"] == "strong")
            print(f"[{k+1}/{len(ts)}] {t.sample_id} ({prof['stage']}): "
                  f"{len(prof['dimensions'])} dims, {strong} strong")

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
