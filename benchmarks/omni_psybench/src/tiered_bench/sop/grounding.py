"""DowngradeGrounding Agent(§6.8.1):降级的意图判断——只定位、只计划,不动文本。

输入:目标档位 + 抽样后的算子集 + 带 msg_id 的对话 + casefile(含 info_timeline)+ episodes。
输出:plan.json(§6.8.2)——每条编辑 = 算子 × 作用域 × 目标 msg_id × 具体指令
× 来访者跟改指令(answer_to / keep_info / withhold_info)。
密度规则(§6.8.4):档内算子抽样 2–4 条;带 max_hits 的算子命中限额。
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

from ..contracts import Transcript, assign_msg_ids
from ..llm import CompleteFn, parse_llm_json
from ..naturalize import style_for
from ..rewrite.operators import OperatorSpec, operators_for_tier
from .scaffold import casefile_summary

GROUNDING_SYSTEM = """你是心理咨询评测集的降级规划师。给你一段高水平(T3)CBT 咨询对话、个案背景、语义片段(trunk)划分、源咨询师的水平画像与目标档位的差距,以及本样本抽中的降级算子清单。你的任务是**只做计划,不改文本**:为每个算子决定降在哪里、怎么降,输出可执行的编辑计划。
规划规则:
1) 每条编辑(edit)只服务一个算子;scope 必须与算子的作用域一致。算子标注 side=counselor 时编辑目标写 counselor_msg_ids(咨询师轮);side=client 时写 client_msg_ids(来访者轮,如弱化领悟/信心/改善表达——WAI 与疗效证据在来访者嘴里);side=both 两者都可。优先在[画像差距]列出的证据轮次上动手(那里是该维度的强表现所在)。
1b) client_msg_ids 编辑必须事实守恒:只降表达的投入度/确定度/改善幅度,不得增删任何事实。
2) instruction 必须具体到该处上下文(引用原文关键词),说明"把什么改成什么样的行为",不写抽象套话。**只描述行为变化,严禁给出整句替换文本**(执行器负责措辞);并注明"删除的技术环节须用共情/复述/家常式关心补足篇幅,改写后与原轮字数相当"——降级是换内容,不是删台词。**降的是技术,不是态度**;严禁计划出伦理越界。
3) 【问答守恒——最重要】若某条编辑会改变咨询师问句的话题(问的不再是原来那件事),必须为紧随其后的来访者轮给出 client_followups:
   - answer_to:改写后咨询师实际在问什么;
   - keep_info:该来访者轮原本披露的信息点中,新问题仍然会引出的 → 保留披露;
   - withhold_info:新问题问不到的信息点 → 本轮不得披露(参照 info_timeline 判断该轮披露了什么);
   - instruction:如何自然地回答新问题(可犹疑、可展开细节,但不得说 withhold 的内容)。
4) 若编辑只降技术层次而不换话题(如删掉量化环节但仍问同一件事),来访者轮可不跟改,client_followups 留空数组。
5) 带 max_hits 的算子,编辑处数不得超过限额;优先选择对该维度最有代表性的位置。
6) 基本信息收集类提问(称呼/年龄/家庭/近况/经过)不得计划为取消提问——再差的新手也会收集信息。
只输出一个 JSON 对象:
{"edits": [{"edit_id": "e01", "operator_id": "...", "scope": "turn|episode|session|multi_session",
  "trunk_id": "<episode/turn 级填所在 trunk,否则空串>",
  "counselor_msg_ids": ["...(side=client 时可为空数组)"],
  "client_msg_ids": ["...(side=counselor 时省略或空数组)"],
  "instruction": "...",
  "client_followups": [{"msg_id": "...", "answer_to": "...", "keep_info": ["..."], "withhold_info": ["..."], "instruction": "..."}],
  "rationale": "<为何选这里,一句话>"}]}"""


def sample_operators(
    tier: str, seed: int, *, k_min: int = 2, k_max: int = 4,
    always_include: Sequence[str] = (), stage: Optional[str] = None,
) -> List[OperatorSpec]:
    """档内算子抽样(§6.8.4):可复现、有档内变异,不再全上。"""
    pool = operators_for_tier(tier, stage=stage)
    rng = random.Random(seed)
    k = rng.randint(k_min, min(k_max, len(pool)))
    by_id = {op.operator_id: op for op in pool}
    chosen = [by_id[i] for i in always_include if i in by_id]
    rest = [op for op in pool if op.operator_id not in {c.operator_id for c in chosen}]
    rng.shuffle(rest)
    chosen.extend(rest[: max(0, k - len(chosen))])
    return chosen


def sample_operators_stratified(
    tier: str, seed: int, stage: str, gaps: List[Dict],
    *, k_families_min: int = 2, k_families_max: int = 3,
) -> List[OperatorSpec]:
    """量表族分层抽样(v3):优先画像差距大的族,每族抽 1 条算子。"""
    pool = operators_for_tier(tier, stage=stage)
    by_metric: Dict[str, List[OperatorSpec]] = {}
    for op in pool:
        by_metric.setdefault(op.metric, []).append(op)
    rng = random.Random(seed)
    gap_metrics = [g["metric"] for g in gaps if g["metric"] in by_metric]
    seen: List[str] = []
    for m in gap_metrics:            # 保序去重(差距降序)
        if m not in seen:
            seen.append(m)
    others = [m for m in by_metric if m not in seen]
    rng.shuffle(others)
    k = rng.randint(k_families_min, min(k_families_max, len(by_metric)))
    families = (seen + others)[:k]
    chosen = []
    for m in families:
        ops = sorted(by_metric[m], key=lambda o: o.operator_id)
        chosen.append(ops[rng.randrange(len(ops))])
    return chosen


def _validate_plan(plan_edits: List[Dict], t: Transcript,
                   ops: Dict[str, OperatorSpec]) -> List[Dict]:
    """丢弃非法编辑(记录原因),执行 max_hits 限额。"""
    role_of = {x.meta["msg_id"]: x.role for x in t.turns}
    valid: List[Dict] = []
    hits_per_op: Dict[str, int] = {}
    for ed in plan_edits:
        oid = str(ed.get("operator_id", ""))
        op = ops.get(oid)
        reasons = []
        if op is None:
            reasons.append(f"未知算子 {oid}")
        cmids = [str(m) for m in ed.get("counselor_msg_ids") or []]
        kmids = [str(m) for m in ed.get("client_msg_ids") or []]
        side = op.side if op is not None else "counselor"
        if side == "counselor" and not cmids:
            reasons.append("counselor_msg_ids 为空")
        if side == "client" and not kmids:
            reasons.append("client_msg_ids 为空")
        if side == "both" and not (cmids or kmids):
            reasons.append("编辑目标为空")
        for m in cmids:
            if role_of.get(m) != "counselor":
                reasons.append(f"{m} 不是咨询师轮")
        for m in kmids:
            if role_of.get(m) != "client":
                reasons.append(f"{m} 不是来访者轮")
        followups = ed.get("client_followups") or []
        for fu in followups:
            if role_of.get(str(fu.get("msg_id"))) != "client":
                reasons.append(f"{fu.get('msg_id')} 不是来访者轮")
        if op is not None and op.max_hits:
            used = hits_per_op.get(oid, 0)
            if used + len(cmids) + len(kmids) > op.max_hits:
                reasons.append(f"{oid} 超出限额 {op.max_hits}")
        if reasons:
            ed["_dropped"] = ";".join(reasons)
            continue
        hits_per_op[oid] = hits_per_op.get(oid, 0) + len(cmids) + len(kmids)
        valid.append(ed)
    return valid


async def ground(
    t: Transcript,
    tier: str,
    casefile: Dict,
    episodes: List[Dict],
    complete_fn: CompleteFn,
    *,
    seed: int = 0,
    operators: Optional[Sequence[OperatorSpec]] = None,
    profile: Optional[Dict] = None,
) -> Dict:
    if tier not in ("T1", "T2"):
        raise ValueError(f"降级目标档位只能是 T1/T2,得到 {tier!r}")
    src = t.clone()
    assign_msg_ids(src)
    gaps: List[Dict] = []
    if operators is not None:
        ops = list(operators)
    elif profile is not None:
        from .profiling import downgrade_gap
        gaps = downgrade_gap(profile, tier)
        ops = sample_operators_stratified(tier, seed, profile.get("stage", "S2"), gaps)
    else:
        ops = sample_operators(tier, seed)
    by_id = {op.operator_id: op for op in ops}

    gap_block = "\n".join(
        f"- {g['metric']}.{g['dim']}:当前 {g['strength']} → 目标 {g['target_strength']}"
        f"(证据轮 {g['evidence_msg_ids']};{g['note']})"
        for g in gaps) or "(无画像,按算子清单执行)"
    op_block = "\n".join(
        f"- {op.operator_id}({op.metric}.{op.dim}, scope={op.scope}, side={op.side}"
        + (f", 限额≤{op.max_hits}处" if op.max_hits else "")
        + f"):{op.rewrite_instruction}"
        for op in ops)
    ep_block = "\n".join(
        f"- {ep['trunk_id']} [{ep['msg_ids'][0]}..{ep['msg_ids'][-1]}] "
        f"{ep.get('topic', '')}({ep.get('technique', '')})"
        for ep in episodes) or "(无切分信息)"
    timeline = "\n".join(
        f"- {p['point']}(首次披露于 {p['first_msg_id']})"
        for p in casefile.get("info_timeline", [])
        if p["first_msg_id"].startswith(f"s{src.session_index:02d}-")) or "(本 session 无新信息点)"
    dialogue = "\n".join(
        f"[{x.meta['msg_id']}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
        for x in src.turns)
    user = (f"目标档位:{tier}\n\n[画像差距(当前→目标)]\n{gap_block}\n\n"
            f"[抽中的降级算子]\n{op_block}\n\n"
            f"[个案背景]\n{casefile_summary(casefile, src.session_index)}\n\n"
            f"[本 session 信息点首披时间线]\n{timeline}\n\n"
            f"[trunk 划分]\n{ep_block}\n\n[对话原文]\n{dialogue}")
    resp = parse_llm_json(await complete_fn(GROUNDING_SYSTEM, user))
    raw_edits = resp.get("edits", [])
    edits = _validate_plan(raw_edits, src, by_id)

    return {
        "sample_id": src.sample_id.replace("-T3-", f"-{tier}-"),
        "tier": tier,
        "source": src.sample_id,
        "case_id": src.case_id,
        "session_index": src.session_index,
        "edits": edits,
        "dropped_edits": [e for e in raw_edits if e.get("_dropped")],
        "sampled_operators": [op.operator_id for op in ops],
        "style": style_for(src.case_id, tier, seed),
        "gen": {"seed": seed},
    }


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    from ..contracts import read_transcripts, write_json
    from ..llm import make_complete_fn

    ap = argparse.ArgumentParser(description="DowngradeGrounding Agent:算子 → plan.json")
    ap.add_argument("--in", dest="inp", required=True, help="chunking 后的 T3 transcript.jsonl")
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--casefiles-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tier", required=True, choices=["T1", "T2"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.3)
    args = ap.parse_args()

    complete_fn = make_complete_fn(args.model, temperature=args.temperature)
    ts = read_transcripts(args.inp)
    out_dir = Path(args.out_dir)

    async def run():
        for k, t in enumerate(ts):
            casefile = json.loads((Path(args.casefiles_dir) / f"{t.case_id}.json")
                                  .read_text(encoding="utf-8"))
            episodes = json.loads((Path(args.episodes_dir) / f"{t.sample_id}.json")
                                  .read_text(encoding="utf-8"))
            from ..llm import with_retry
            plan, err = await with_retry(
                lambda a: ground(t, args.tier, casefile, episodes, complete_fn,
                                 seed=args.seed + k + a * 1000))
            if plan is None:
                print(f"[{k+1}/{len(ts)}] {t.sample_id} FAILED: {err!r}")
                continue
            write_json(out_dir / f"{plan['sample_id']}.json", plan)
            n_fu = sum(len(e.get("client_followups") or []) for e in plan["edits"])
            print(f"[{k+1}/{len(ts)}] {plan['sample_id']}: {len(plan['edits'])} edits "
                  f"({n_fu} client followups, ops={plan['sampled_operators']}, "
                  f"dropped={len(plan['dropped_edits'])})")

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
