"""CaseFormulation Agent(脚手架,§6.8.1):从 T3 源对话反推个案中间文件。

产出 casefile.json:个案概念化(横向+纵向)/问题清单/目标清单/咨询计划(逐 session)
/info_timeline(每个来访者信息点的首次披露 msg_id——未卜先知检查的锚)。
轨B 生产者是本模块(从 psycheval 抽取);轨A 生产者是 Counselor/Patient Agent 实时落盘,
两者共享同一契约。
"""
from __future__ import annotations

from typing import Dict, List

from ..contracts import Transcript, assign_msg_ids
from ..llm import CompleteFn, parse_llm_json

CASEFILE_SYSTEM = """你是 CBT 个案概念化专家。给你一个来访者完整疗程的咨询逐字稿,请反推出咨询师工作时依据的个案中间文件。
只输出一个 JSON 对象,结构:
{"conceptualization": {"横向": {"情境": "...", "自动思维": "...", "情绪": "...", "行为": "...", "生理": "..."},
                        "纵向": {"童年经历": "...", "核心信念": "...", "中间信念": "...", "补偿策略": "..."}},
 "problem_list": ["问题1", "..."],
 "goal_list": ["目标1", "..."],
 "counseling_plan": [{"session_index": 1, "phase": "评估与概念化|目标与议程|分阶段干预|巩固与结束", "plan": "本次会谈做什么"}]}
要求:全部内容须有逐字稿依据,不得虚构;counseling_plan 覆盖每一次 session。
注意:必须是合法 JSON——字符串值内部如需引用原话,用『』而不要用双引号。"""

JSON_FIX_SYSTEM = """你是 JSON 修复器。用户给你一段"近似 JSON"的文本(可能有引号未转义、缺逗号/冒号、结尾截断)。
把它修复为合法 JSON:只修语法,不增删改任何内容;若结尾被截断,就把未完成的字段丢弃并合法收尾。只输出修复后的 JSON,不输出其他文字。"""


async def _parse_or_repair(raw: str, complete_fn: CompleteFn) -> Dict:
    """坏 JSON 兜底(2026-08-17:整案 casefile 长 JSON 偶发引号/截断毛刺,
    重抽整个 casefile 又贵又不一定过)——先解析,失败则让模型只修语法再解析。"""
    try:
        return parse_llm_json(raw)
    except Exception:  # noqa: BLE001
        return parse_llm_json(await complete_fn(JSON_FIX_SYSTEM, raw))


TIMELINE_SYSTEM = """你是对话信息审计员。给你一次咨询的逐字稿(每轮带 [msg_id]),请列出【来访者】在本次会谈中首次披露的信息点。
只输出一个 JSON 对象:{"points": [{"point": "<信息点关键词,≤14字,尽量摘用原文字词>", "category": "基本信息|症状|经历事件|想法信念|人际关系|其他", "first_msg_id": "<该信息首次出现的来访者轮 msg_id>"}]}
要求:只收录来访者披露的事实性信息(症状/经历/背景/想法),不收录寒暄;first_msg_id 必须是来访者轮;宁可多列不要漏列。"""


async def build_casefile(
    sessions: List[Transcript],
    complete_fn: CompleteFn,
    *,
    model_name: str = "",
) -> Dict:
    """sessions 为同一 case 的全部 T3 session(将按 session_index 排序)。"""
    if not sessions:
        raise ValueError("sessions 为空")
    sessions = sorted(sessions, key=lambda x: x.session_index)
    case_id = sessions[0].case_id
    for t in sessions:
        if t.case_id != case_id:
            raise ValueError("sessions 必须属于同一 case")
        assign_msg_ids(t)

    def block(t: Transcript) -> str:
        lines = [f"== 第 {t.session_index} 次会谈 =="]
        for x in t.turns:
            who = "咨询师" if x.role == "counselor" else "来访者"
            lines.append(f"[{x.meta['msg_id']}] {who}: {x.content}")
        return "\n".join(lines)

    full = "\n\n".join(block(t) for t in sessions)
    core = await _parse_or_repair(await complete_fn(CASEFILE_SYSTEM, full), complete_fn)

    timeline: List[Dict] = []
    seen_points: set = set()
    for t in sessions:
        client_ids = {x.meta["msg_id"] for x in t.turns if x.role == "client"}
        resp = parse_llm_json(await complete_fn(TIMELINE_SYSTEM, block(t)))
        for p in resp.get("points", []):
            point = str(p.get("point", "")).strip()
            mid = str(p.get("first_msg_id", ""))
            if not point or mid not in client_ids:
                continue  # 幻觉 msg_id / 空信息点 → 丢弃
            if point in seen_points:
                continue  # 跨 session 去重,保留最早披露
            seen_points.add(point)
            timeline.append({"point": point,
                             "category": str(p.get("category", "其他")),
                             "first_msg_id": mid})

    return {
        "case_id": case_id,
        "source_tier": sessions[0].tier,
        "conceptualization": core.get("conceptualization", {}),
        "problem_list": core.get("problem_list", []),
        "goal_list": core.get("goal_list", []),
        "counseling_plan": core.get("counseling_plan", []),
        "info_timeline": timeline,
        "gen": {"model": model_name, "n_sessions": len(sessions)},
    }


def casefile_summary(casefile: Dict, session_index: int | None = None) -> str:
    """给 grounding/implement 用的紧凑摘要。"""
    c = casefile.get("conceptualization", {})
    lines = [f"[问题清单] {';'.join(casefile.get('problem_list', []))}",
             f"[目标清单] {';'.join(casefile.get('goal_list', []))}"]
    h, v = c.get("横向", {}), c.get("纵向", {})
    if h:
        lines.append("[横向概念化] " + ";".join(f"{k}:{val}" for k, val in h.items()))
    if v:
        lines.append("[纵向概念化] " + ";".join(f"{k}:{val}" for k, val in v.items()))
    for p in casefile.get("counseling_plan", []):
        if session_index is None or p.get("session_index") == session_index:
            lines.append(f"[第{p.get('session_index')}次计划|{p.get('phase')}] {p.get('plan')}")
    return "\n".join(lines)


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    from collections import defaultdict
    from pathlib import Path

    from ..contracts import read_transcripts, write_json
    from ..llm import make_complete_fn

    ap = argparse.ArgumentParser(description="CaseFormulation Agent:T3 → casefile.json")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.2)
    args = ap.parse_args()

    complete_fn = make_complete_fn(args.model, temperature=args.temperature)
    by_case = defaultdict(list)
    for t in read_transcripts(args.inp):
        by_case[t.case_id].append(t)

    async def run():
        for case_id, sessions in by_case.items():
            cf = await build_casefile(sessions, complete_fn, model_name=args.model)
            write_json(Path(args.out_dir) / f"{case_id}.json", cf)
            print(f"{case_id}: plan {len(cf['counseling_plan'])} sessions, "
                  f"timeline {len(cf['info_timeline'])} points")

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
