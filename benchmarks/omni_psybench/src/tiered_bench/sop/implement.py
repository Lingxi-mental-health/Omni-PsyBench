"""DowngradeImplement Agent(§6.8.1):只执行 grounding 的编辑计划。

关键改进(修 v1 答非所问):咨询师轮与其后的来访者轮按 plan 的 client_followups
**成对**改写——来访者回答改写后的新问题;keep_info 保留披露、withhold_info 不得披露
(L1"没问到就不披露"的真正落地)。披露/滞留记入 ledger.info_points。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..contracts import Ledger, OperatorApplication, Transcript, assign_msg_ids
from ..llm import CompleteFn, parse_llm_json
from ..rewrite.operators import REGISTRY
from .scaffold import casefile_summary

IMPLEMENT_SYSTEM = """你是心理咨询对话改写执行器。给你一段高水平 CBT 咨询对话和一份逐条编辑计划,请严格按计划执行改写,用于评测集构造。
硬性约束:
1) 只改写计划中列出的轮次(counselor_msg_ids 与 client_followups 的 msg_id);其他任何轮次一字不动。
2) 咨询师轮:按该编辑的 instruction 执行;保留温暖口吻(降的是技术不是态度);严禁伦理越界;严禁元话语;改写后字数保持在原轮次的 85%–130% 之间(删掉技术环节后用共情、复述、生活化关心、唠叨式叮嘱补足篇幅,严禁用 CBT 技术补足)。
3) 来访者轮(client_followups):回答的是【改写后】咨询师的新问题(见 answer_to)——绝不能答非所问;keep_info 列出的信息照常披露;withhold_info 列出的信息本轮严禁出现(新问题问不到它);可以犹疑、展开细节、口语化,字数保持在原轮次的 70%–150%。
3b) 来访者轮(client_msg_ids 主编辑,如弱化领悟/信心/改善表达):**事实一字不增删**,只降表达的投入度/确定度/热度/改善幅度;仍要接住咨询师上一轮的话头,不得答非所问;字数保持在原轮次的 70%–150%。
4) 咨询师不得说出来访者在本对话此刻尚未披露的信息(不能未卜先知)。特别注意:把提问降级为说教/断言时,断言内容只能基于来访者**此前已经说过**的内容;严禁把来访者后续轮次才会说的事实(证据/经历/成绩)搬进咨询师嘴里——新手的说教本来就空泛,空泛才真实(如『你要多看自己的优点』而不是替来访者列出具体优点)。
5) 全场语域一致:咨询师按[说话风格档案]说话,来访者的口吻与源对话一致但衔接自然;不得出现口号式套话;各轮开头句式要有变化。
6) 计划 instruction 中的示例句只是示意,严禁照抄——用符合本对话语境的说法实现同等行为。
只输出一个 JSON 对象:
{"rewrites": [{"msg_id": "...", "content": "<改写后发言>"}],
 "evidence": {"<edit_id>": "<该编辑落地方式一句话>"}}"""


def _dialogue_block(t: Transcript) -> str:
    return "\n".join(
        f"[{x.meta['msg_id']}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
        for x in t.turns)


def _guard(old: str, new: str, *, lo: float, hi: float,
           withhold: List[str] = ()) -> str | None:
    """返回拒收原因;None = 通过。"""
    ratio = len(new) / max(1, len(old))
    if ratio < lo or ratio > hi:
        return f"length({ratio:.2f})"
    for w in withhold or []:
        if w and w in new:
            return f"withhold_leak({w})"
    return None


async def implement(
    src: Transcript,
    plan: Dict,
    casefile: Dict,
    complete_fn: CompleteFn,
) -> Tuple[Transcript, Ledger]:
    t = src.clone()
    assign_msg_ids(t)
    tier = plan["tier"]
    edits = plan.get("edits", [])
    idx_of = {x.meta["msg_id"]: x.i for x in t.turns}

    # 允许改动的轮次与每轮的 withhold 约束
    counselor_targets: Dict[str, List[str]] = {}   # msg_id -> [edit_id]
    client_specs: Dict[str, Dict] = {}             # msg_id -> followup spec
    client_primary: Dict[str, List[str]] = {}      # msg_id -> [edit_id](client 侧算子主编辑)
    for ed in edits:
        for m in ed.get("counselor_msg_ids") or []:
            counselor_targets.setdefault(str(m), []).append(str(ed.get("edit_id")))
        for m in ed.get("client_msg_ids") or []:
            client_primary.setdefault(str(m), []).append(str(ed.get("edit_id")))
        for fu in ed.get("client_followups") or []:
            client_specs[str(fu["msg_id"])] = fu

    ed_lines = []
    for ed in edits:
        fu_txt = ""
        for fu in ed.get("client_followups") or []:
            fu_txt += (f"\n    ↳ 来访者轮 {fu['msg_id']}:回答『{fu.get('answer_to', '')}』;"
                       f"保留披露 {fu.get('keep_info', [])};严禁披露 {fu.get('withhold_info', [])};"
                       f"{fu.get('instruction', '')}")
        targets = []
        if ed.get("counselor_msg_ids"):
            targets.append(f"咨询师轮 {ed['counselor_msg_ids']}")
        if ed.get("client_msg_ids"):
            targets.append(f"来访者轮(主编辑){ed['client_msg_ids']}")
        ed_lines.append(
            f"- {ed.get('edit_id')} [{ed.get('operator_id')}|scope={ed.get('scope')}] "
            f"目标 {';'.join(targets)}:{ed.get('instruction')}{fu_txt}")
    dialogue = "\n".join(
        f"[{x.meta['msg_id']}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
        for x in t.turns)
    user = (f"目标档位:{tier}\n\n[说话风格档案]\n{plan.get('style', '')}\n\n"
            f"[个案背景(仅供一致性参照,不得把未披露信息写进咨询师发言)]\n"
            f"{casefile_summary(casefile, t.session_index)}\n\n"
            f"[编辑计划]\n" + "\n".join(ed_lines) + f"\n\n[对话原文]\n{dialogue}")
    resp = parse_llm_json(await complete_fn(IMPLEMENT_SYSTEM, user))

    instr_of: Dict[str, str] = {}
    for ed in edits:
        for m in list(ed.get("counselor_msg_ids") or []) + list(ed.get("client_msg_ids") or []):
            instr_of[str(m)] = str(ed.get("instruction", ""))
        for fu in ed.get("client_followups") or []:
            instr_of[str(fu["msg_id"])] = (
                f"回答『{fu.get('answer_to', '')}』;严禁披露 {fu.get('withhold_info', [])};"
                f"{fu.get('instruction', '')}")

    def _apply(rewrites: List[Dict], allowed: Optional[set] = None) -> List[Dict]:
        rejected: List[Dict] = []
        for rw in rewrites:
            mid = str(rw.get("msg_id"))
            if mid not in idx_of or (allowed is not None and mid not in allowed):
                continue
            i = idx_of[mid]
            old, new = t.turns[i].content, str(rw.get("content", ""))
            if mid in counselor_targets:
                why = _guard(old, new, lo=0.7, hi=1.4)
                if why:
                    rejected.append({"msg_id": mid, "reason": why})
                    continue
                t.turns[i].content = new
                t.turns[i].meta["rewritten_by"] = counselor_targets[mid]
            elif mid in client_specs:
                fu = client_specs[mid]
                why = _guard(old, new, lo=0.6, hi=1.6,
                             withhold=[str(w) for w in fu.get("withhold_info") or []])
                if why:
                    rejected.append({"msg_id": mid, "reason": why})
                    continue
                t.turns[i].content = new
                t.turns[i].meta["client_followup"] = True
            elif mid in client_primary:
                why = _guard(old, new, lo=0.6, hi=1.6)
                if why:
                    rejected.append({"msg_id": mid, "reason": why})
                    continue
                t.turns[i].content = new
                t.turns[i].meta["rewritten_by"] = client_primary[mid]
                t.turns[i].meta["client_downgrade"] = True
            # 计划外轮次:忽略(不允许 LLM 自由发挥)
        return rejected

    rejected = _apply(resp.get("rewrites", []))

    # 拒收轮修补 pass(一次):常见原因是执行输出过短(删台词而非换内容),
    # 单独重写这些轮并强调字数守恒;仍不合格则保留原文并记录。
    if rejected:
        rej_lines = []
        for r in rejected:
            i = idx_of[r["msg_id"]]
            rej_lines.append(
                f"- {r['msg_id']}({'咨询师' if t.turns[i].role == 'counselor' else '来访者'},"
                f"原文 {len(t.turns[i].content)} 字,上次拒收原因 {r['reason']}):"
                f"{instr_of.get(r['msg_id'], '')}")
        user2 = (f"目标档位:{tier}\n\n[说话风格档案]\n{plan.get('style', '')}\n\n"
                 "下列轮次的上一次改写因不满足硬性约束被拒收。请只重写这些轮次,"
                 "尤其注意:改写后字数必须与原轮字数相当(咨询师 85%-130%,来访者 70%-150%)"
                 "——删掉的内容必须用共情、复述、家常式关心、犹疑展开等补足,不许缩短;"
                 "严禁披露清单依然生效。\n\n[待重写轮次]\n" + "\n".join(rej_lines)
                 + f"\n\n[当前对话]\n{_dialogue_block(t)}")
        resp2 = parse_llm_json(await complete_fn(IMPLEMENT_SYSTEM, user2))
        still = _apply(resp2.get("rewrites", []), allowed={r["msg_id"] for r in rejected})
        covered = {str(rw.get("msg_id")) for rw in resp2.get("rewrites", [])}
        rejected = still + [r for r in rejected if r["msg_id"] not in covered]

    t.tier = tier
    t.sample_id = plan["sample_id"]
    t.track = "rewrite"
    t.gen = dict(t.gen, sop=True, implement_rejected=rejected)

    evidence = resp.get("evidence", {})
    by_op: Dict[str, List[int]] = {}
    ev_by_op: Dict[str, List[str]] = {}
    for ed in edits:
        oid = str(ed.get("operator_id"))
        by_op.setdefault(oid, []).extend(
            idx_of[m] for m in (list(ed.get("counselor_msg_ids") or [])
                                + list(ed.get("client_msg_ids") or [])) if m in idx_of)
        ev = str(evidence.get(str(ed.get("edit_id")), "") or ed.get("instruction", ""))
        ev_by_op.setdefault(oid, []).append(ev)
    kept, withheld = [], []
    for fu in client_specs.values():
        kept.extend(fu.get("keep_info") or [])
        withheld.extend(fu.get("withhold_info") or [])
    ledger = Ledger(
        sample_id=t.sample_id, case_id=t.case_id, cohort=t.cohort,
        track="rewrite", tier=tier, session_index=t.session_index,
        source=plan.get("source"),
        applied_operators=[
            OperatorApplication(
                operator_id=oid,
                dim=REGISTRY[oid].dim if oid in REGISTRY else "",
                severity=tier, turn_indices=sorted(set(idxs)),
                evidence_span=" / ".join(ev_by_op.get(oid, []))[:500])
            for oid, idxs in by_op.items()],
        info_points={"kept": kept, "withheld": withheld},
        gen={"sop": True, "style": plan.get("style", ""),
             "sampled_operators": plan.get("sampled_operators", []),
             "seed": plan.get("gen", {}).get("seed")},
    )
    t.validate()
    return t, ledger


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    from ..contracts import read_transcripts, write_json, write_transcripts
    from ..llm import make_complete_fn

    ap = argparse.ArgumentParser(description="DowngradeImplement Agent:plan → 降档 transcript")
    ap.add_argument("--in", dest="inp", required=True, help="chunking 后的 T3 transcript.jsonl")
    ap.add_argument("--plans-dir", required=True)
    ap.add_argument("--casefiles-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tier", required=True, choices=["T1", "T2"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args()

    complete_fn = make_complete_fn(args.model, temperature=args.temperature)
    ts = read_transcripts(args.inp)
    out_dir = Path(args.out_dir)

    async def run():
        outs = []
        for k, t in enumerate(ts):
            plan_path = Path(args.plans_dir) / f"{t.sample_id.replace('-T3-', f'-{args.tier}-')}.json"
            if not plan_path.exists():
                print(f"[{k+1}/{len(ts)}] {t.sample_id}: 无 plan,跳过")
                continue
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            casefile = json.loads((Path(args.casefiles_dir) / f"{t.case_id}.json")
                                  .read_text(encoding="utf-8"))
            from ..llm import with_retry
            nt_led, err = await with_retry(
                lambda a: implement(t, plan, casefile, complete_fn))
            nt, ledger = nt_led if nt_led is not None else (None, None)
            if nt is None:
                print(f"[{k+1}/{len(ts)}] {t.sample_id} FAILED: {err!r}")
                continue
            write_json(out_dir / "ledgers" / f"{nt.sample_id}.json", ledger)
            outs.append(nt)
            n_rej = len(nt.gen.get("implement_rejected", []))
            print(f"[{k+1}/{len(ts)}] {nt.sample_id}: {len(plan['edits'])} edits 执行"
                  f"(拒收 {n_rej})")
        write_transcripts(out_dir / "transcript.jsonl", outs)

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
