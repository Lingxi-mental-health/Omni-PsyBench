"""Verifier Agent(§6.8.1):兜底自检——自然性/准确性/一致性/未卜先知 → 定向修复。

与 Implement 分离(生成 vs 兜底),自检不受"为自己辩护"偏置影响。
未卜先知为混合检查:确定性子串扫描(info_timeline 锚)出候选,连同 LLM 检查合并。
修复带安全回退(长度/问句保留/withhold),至多 max_rounds 轮;selfcheck.jsonl 落盘。
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from ..contracts import Ledger, Transcript, assign_msg_ids
from ..llm import CompleteFn, parse_llm_json

VERIFY_SYSTEM = """你是心理咨询评测数据的质检员。这段对话是**故意降级**的咨询师能力评测样本:台账列出的降级行为是设计意图,**不是缺陷,不得报告或修复**。你要找的是降级之外的工艺缺陷:
1) coherence(一致性):来访者的回答和咨询师刚问的问题对不上(答非所问)——注意方向:咨询师没接住来访者是台账内的降级行为(如 UN-1);来访者答非所问是缺陷。例外:台账标 side=client 的算子(WA/TR)会故意弱化来访者的领悟/信心/改善表达(将信将疑、困惑、"还是老样子")——只要仍在接咨询师的话头,这是设计意图不是缺陷。前后轮事实矛盾始终属缺陷。
2) accuracy(准确性):与个案背景或对话内既有事实冲突(年龄/经历/症状对不上)。
3) naturalness(自然性):AI 腔——口号式套话、整齐排比、『首先/其次/总之』结构、同屏语域断裂(咨询师像聊天来访者像书面报告)。
4) foresight(未卜先知):咨询师说出了来访者此刻尚未披露的信息(对照信息点首披时间线;[待核候选]是自动扫描的疑似项,请逐条判真伪)。
只输出一个 JSON 对象:
{"issues": [{"msg_id": "...", "type": "coherence|accuracy|naturalness|foresight", "severity": "P0|P1",
  "desc": "<缺陷是什么,一句话>", "fix_instruction": "<怎么改,具体到内容;修复不得提升咨询师的技术水平>"}]}
没有缺陷则输出 {"issues": []}。宁缺毋滥:不确定的不报。"""

FIX_SYSTEM = """你是心理咨询对话的定向修复器。按 issue 清单逐轮修复,除此之外一字不动。
硬性约束:
1) 只改 issue 列出的轮次;修复该 issue 描述的缺陷,不做其他"优化"。
2) 修复**不得提升咨询师的技术水平**(这是故意降级的评测样本):不新增提问链/量化/检验环节;台账降级行为必须保持。
3) 来访者轮修复:回答须对准咨询师上一轮实际问的问题;不得引入对话中不存在的新事实;[严禁披露]清单中的信息不得出现。
4) 字数与被修复轮原文相近(70%–140%);语域与全场一致;不得用口号式套话。
只输出一个 JSON 对象:{"rewrites": [{"msg_id": "...", "content": "<修复后发言>"}]}"""

_TOKEN_RE = re.compile(r"[^一-鿿A-Za-z0-9]+")
_Q_RE = re.compile(r"[?？]|吗")


def foresight_candidates(t: Transcript, casefile: Dict) -> List[Dict]:
    """确定性扫描:咨询师轮 i 引用了 first_msg_id 在 i 之后(同 session)的信息点。"""
    idx_of = {x.meta["msg_id"]: x.i for x in t.turns}
    prefix = f"s{t.session_index:02d}-"
    out: List[Dict] = []
    for p in casefile.get("info_timeline", []):
        fmid = p.get("first_msg_id", "")
        if not fmid.startswith(prefix) or fmid not in idx_of:
            continue
        first_i = idx_of[fmid]
        tokens = [tok for tok in _TOKEN_RE.split(str(p.get("point", ""))) if len(tok) >= 3]
        if not tokens:
            continue
        for x in t.turns:
            if x.role != "counselor" or x.i >= first_i:
                continue
            hit = [tok for tok in tokens if tok in x.content]
            if hit:
                out.append({"msg_id": x.meta["msg_id"], "point": p["point"],
                            "first_msg_id": fmid, "tokens": hit})
    return out


def _dialogue(t: Transcript) -> str:
    return "\n".join(
        f"[{x.meta['msg_id']}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
        for x in t.turns)


async def verify_once(
    t: Transcript, ledger: Ledger, casefile: Dict, complete_fn: CompleteFn,
) -> List[Dict]:
    ops = ledger.applied_operators or []
    from ..rewrite.operators import REGISTRY as _REG
    op_block = "\n".join(
        f"- {op.operator_id}({op.dim}, side={_REG[op.operator_id].side if op.operator_id in _REG else 'counselor'}):"
        f"作用于轮次 {op.turn_indices}"
        for op in ops) or "(无——本样本未降级)"
    prefix = f"s{t.session_index:02d}-"
    timeline = "\n".join(
        f"- {p['point']}(首披 {p['first_msg_id']})"
        for p in casefile.get("info_timeline", [])
        if str(p.get("first_msg_id", "")).startswith(prefix)) or "(无)"
    cands = foresight_candidates(t, casefile)
    cand_block = "\n".join(
        f"- {c['msg_id']} 疑似提前提及『{c['point']}』(命中词 {c['tokens']},首披 {c['first_msg_id']})"
        for c in cands) or "(无)"
    from .scaffold import casefile_summary
    user = (f"[降级台账(设计意图,不得修)]\n{op_block}\n\n"
            f"[个案背景]\n{casefile_summary(casefile, t.session_index)}\n\n"
            f"[信息点首披时间线(本 session)]\n{timeline}\n\n"
            f"[未卜先知待核候选]\n{cand_block}\n\n[对话]\n{_dialogue(t)}")
    resp = parse_llm_json(await complete_fn(VERIFY_SYSTEM, user))
    issues = []
    valid_ids = {x.meta["msg_id"] for x in t.turns}
    for it in resp.get("issues", []):
        if str(it.get("msg_id")) in valid_ids and it.get("type") in (
                "coherence", "accuracy", "naturalness", "foresight"):
            issues.append({k: str(it.get(k, "")) for k in
                           ("msg_id", "type", "severity", "desc", "fix_instruction")})
    return issues


async def fix_once(
    t: Transcript, ledger: Ledger, issues: List[Dict], complete_fn: CompleteFn,
) -> Tuple[Transcript, List[str]]:
    if not issues:
        return t, []
    withheld = [str(w) for w in (ledger.info_points or {}).get("withheld", [])]
    issue_block = "\n".join(
        f"- {it['msg_id']} [{it['type']}|{it['severity']}] {it['desc']} → {it['fix_instruction']}"
        for it in issues)
    ops = ledger.applied_operators or []
    op_block = "\n".join(
        f"- {op.operator_id}({op.dim}):作用于轮次 {op.turn_indices}" for op in ops) or "(无)"
    user = (f"[降级台账(必须保持)]\n{op_block}\n\n[严禁披露]\n{withheld}\n\n"
            f"[issue 清单]\n{issue_block}\n\n[对话]\n{_dialogue(t)}")
    resp = parse_llm_json(await complete_fn(FIX_SYSTEM, user))

    out = t.clone()
    assign_msg_ids(out)
    idx_of = {x.meta["msg_id"]: x.i for x in out.turns}
    allowed = {it["msg_id"] for it in issues}
    fixed: List[str] = []
    for rw in resp.get("rewrites", []):
        mid = str(rw.get("msg_id"))
        if mid not in allowed or mid not in idx_of:
            continue
        i = idx_of[mid]
        old, new = out.turns[i].content, str(rw.get("content", ""))
        ratio = len(new) / max(1, len(old))
        if ratio < 0.6 or ratio > 1.6:
            out.turns[i].meta["verifier_rejected"] = "length"
            continue
        if out.turns[i].role == "counselor" and _Q_RE.search(old) and not _Q_RE.search(new):
            out.turns[i].meta["verifier_rejected"] = "question_lost"
            continue
        if out.turns[i].role == "client" and out.turns[i].meta.get("client_followup") \
                and any(w and w in new for w in withheld):
            out.turns[i].meta["verifier_rejected"] = "withhold_leak"
            continue
        out.turns[i].content = new
        out.turns[i].meta["verifier_fixed"] = True
        fixed.append(mid)
    return out, fixed


async def verify_and_fix(
    t: Transcript,
    ledger: Ledger,
    casefile: Dict,
    complete_fn: CompleteFn,
    *,
    max_rounds: int = 2,
) -> Tuple[Transcript, List[Dict]]:
    cur = t.clone()
    assign_msg_ids(cur)
    reports: List[Dict] = []
    for rnd in range(1, max_rounds + 1):
        issues = await verify_once(cur, ledger, casefile, complete_fn)
        if not issues:
            reports.append({"sample_id": cur.sample_id, "round": rnd,
                            "issues": [], "fixed": [], "clean": True})
            break
        cur, fixed = await fix_once(cur, ledger, issues, complete_fn)
        reports.append({"sample_id": cur.sample_id, "round": rnd,
                        "issues": issues, "fixed": fixed, "clean": False})
    else:
        # 以 fix 结尾:补一次终验,让 clean 状态诚实(残留 issue 只记录不再修)
        final_issues = await verify_once(cur, ledger, casefile, complete_fn)
        reports.append({"sample_id": cur.sample_id, "round": max_rounds + 1,
                        "issues": final_issues, "fixed": [], "final_check": True,
                        "clean": not final_issues})
    cur.gen = dict(cur.gen, verifier_rounds=len(reports),
                   verifier_clean=bool(reports and reports[-1]["clean"]))
    return cur, reports


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    from ..contracts import Ledger as _Ledger
    from ..contracts import append_jsonl, read_transcripts, write_json, write_transcripts
    from ..llm import make_complete_fn

    ap = argparse.ArgumentParser(description="Verifier Agent:自检 + 定向修复")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--ledgers-dir", required=True)
    ap.add_argument("--casefiles-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.3)
    args = ap.parse_args()

    complete_fn = make_complete_fn(args.model, temperature=args.temperature)
    ts = read_transcripts(args.inp)
    out_dir = Path(args.out_dir)
    selfcheck = out_dir / "selfcheck.jsonl"
    if selfcheck.exists():
        selfcheck.unlink()

    async def run():
        outs = []
        for k, t in enumerate(ts):
            led = _Ledger.from_dict(json.loads(
                (Path(args.ledgers_dir) / f"{t.sample_id}.json").read_text(encoding="utf-8")))
            casefile = json.loads((Path(args.casefiles_dir) / f"{t.case_id}.json")
                                  .read_text(encoding="utf-8"))
            from ..llm import with_retry
            nt_rep, err = await with_retry(
                lambda a: verify_and_fix(t, led, casefile, complete_fn,
                                         max_rounds=args.max_rounds))
            nt, reports = nt_rep if nt_rep is not None else (None, [])
            if nt is None:
                print(f"[{k+1}/{len(ts)}] {t.sample_id} FAILED: {err!r}")
                nt, reports = t, [{"sample_id": t.sample_id, "round": 0, "issues": [],
                                   "fixed": [], "clean": False, "error": repr(err)}]
            for r in reports:
                append_jsonl(selfcheck, r)
            write_json(out_dir / "ledgers" / f"{nt.sample_id}.json", led)
            outs.append(nt)
            n_issues = sum(len(r["issues"]) for r in reports)
            print(f"[{k+1}/{len(ts)}] {nt.sample_id}: {n_issues} issues, "
                  f"clean={nt.gen.get('verifier_clean')}")
        write_transcripts(out_dir / "transcript.jsonl", outs)

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
