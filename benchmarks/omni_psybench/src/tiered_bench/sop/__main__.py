"""SOP 管线编排:scaffold → chunking → profiling → grounding → implement → verifier。

各阶段亦可用各自模块 CLI 单独重跑(python -m tiered_bench.sop.scaffold 等);
本入口按 --stages 串行调用,文件通信,任一阶段可跳过复用已有产物。

v3(2026-08-13)编排能力:
- --tier 接受逗号并列(如 T2,T1):tier 无关阶段(scaffold/chunk/profile)只跑一遍,
  降档三阶段逐 tier 执行;
- --only-sessions 3,7:只对指定 session 重跑降档三阶段(失败补跑),产物 merge 进
  已有 transcript.jsonl 而非整文件覆盖——批跑与补跑共用同一套编排与参数;
- --concurrency:阶段内各 session 相互独立(ground 的 seed 由 session 在全量列表中的
  下标决定,与执行顺序无关),按信号量并发;同一 session 的阶段间依赖由文件通信保证。
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..contracts import (Ledger, Transcript, append_jsonl, read_transcripts,
                         write_json, write_transcripts)
from ..llm import make_complete_fn, with_retry
from .chunking import chunk_session
from .grounding import ground
from .implement import implement
from .profiling import build_profile
from .scaffold import build_casefile
from .verifier import verify_and_fix

ALL_STAGES = ("scaffold", "chunk", "profile", "ground", "implement", "verify")


def _merge_write(path: Path, new_ts: List[Transcript]) -> None:
    """按 sample_id 把新产物并入已有 transcript.jsonl。

    键必须是 sample_id 而非 session_index:输入可含多个 case,补跑部分失败时
    以 session_index 合并会把其他 case 同号 session 的既有产物一并剔除(数据丢失)。
    """
    old = read_transcripts(path) if path.exists() else []
    fresh = {t.sample_id for t in new_ts}
    outs = [t for t in old if t.sample_id not in fresh] + list(new_ts)
    outs.sort(key=lambda t: (t.case_id, t.session_index))
    write_transcripts(path, outs)


def main() -> None:  # pragma: no cover - LLM 编排段;纯函数逻辑(merge/守卫)在 test_sop_orchestration 覆盖
    ap = argparse.ArgumentParser(description="Agent SOP 降级管线(§6.6/§6.8)")
    ap.add_argument("--in", dest="inp", required=True, help="T3 transcript.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tier", required=True,
                    help="T1 / T2,或逗号并列(如 T2,T1:共享前三阶段,逐 tier 降档)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default=",".join(ALL_STAGES),
                    help="逗号分隔子集,默认全部;跳过的阶段复用 out-dir 已有产物")
    ap.add_argument("--only-sessions", default="",
                    help="逗号分隔 session_index;仅作用于 ground/implement/verify(补跑)")
    ap.add_argument("--concurrency", type=int, default=4, help="阶段内 session 并发度")
    ap.add_argument("--max-rounds", type=int, default=2)
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    tiers = [x.strip().upper() for x in args.tier.split(",") if x.strip()]
    for tier in tiers:
        if tier not in ("T1", "T2"):
            raise SystemExit(f"--tier 只接受 T1/T2,得到 {tier!r}")
    only = {int(x) for x in args.only_sessions.split(",") if x.strip()}
    tier_free = [s for s in ("scaffold", "chunk", "profile") if s in stages]
    if only and tier_free:
        raise SystemExit(
            f"--only-sessions 只能与降档三阶段连用(--stages ground,implement,verify),"
            f"当前 stages 含共享阶段 {tier_free}——它们全量重跑(LLM 非确定)会覆盖 "
            f"casefiles/episodes/profiles,使未补跑 session 的产物失去生成基础一致性")
    out = Path(args.out_dir)
    complete_fn = make_complete_fn(args.model, temperature=0.5)
    complete_cold = make_complete_fn(args.model, temperature=0.2)
    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def gathered(items, worker):
        """保序并发:结果列表与 items 一一对应。"""
        async def wrapped(it):
            async with sem:
                return await worker(it)
        return await asyncio.gather(*(wrapped(it) for it in items))

    async def run():
        ts = read_transcripts(args.inp)
        by_case = defaultdict(list)
        for t in ts:
            by_case[t.case_id].append(t)

        # ① scaffold(每 case 一份 casefile)
        cf_dir = out / "casefiles"
        if "scaffold" in stages:
            for case_id, sessions in by_case.items():
                # 整案 casefile 是长 JSON,flash 单次格式失误率高 → 4 次重试
                cf, err = await with_retry(
                    lambda a: build_casefile(sessions, complete_cold,
                                             model_name=args.model), attempts=4)
                if cf is None:
                    raise RuntimeError(f"scaffold {case_id} 4 次失败") from err
                write_json(cf_dir / f"{case_id}.json", cf)
                print(f"scaffold {case_id}: timeline {len(cf['info_timeline'])} points",
                      flush=True)
        casefiles: Dict[str, dict] = {
            cid: json.loads((cf_dir / f"{cid}.json").read_text(encoding="utf-8"))
            for cid in by_case}

        # ② chunk
        chunked_path = out / "chunked" / "transcript.jsonl"
        if "chunk" in stages:
            async def do_chunk(t):
                nt, eps = await chunk_session(t, complete_cold)
                write_json(out / "chunked" / "episodes" / f"{nt.sample_id}.json", eps)
                print(f"chunk {nt.sample_id}: {len(eps)} trunks ({nt.gen.get('chunking')})",
                      flush=True)
                return nt
            chunked = await gathered(ts, do_chunk)
            write_transcripts(chunked_path, chunked)
        else:
            chunked = read_transcripts(chunked_path)

        # ②′ profile(咨询师水平画像)
        prof_dir = out / "profiles"
        if "profile" in stages:
            async def do_profile(t):
                prof, err = await with_retry(
                    lambda a: build_profile(t, casefiles[t.case_id], complete_cold,
                                            model_name=args.model))
                if prof is None:
                    print(f"profile {t.sample_id} FAILED: {err!r}", flush=True)
                    return
                write_json(prof_dir / f"{t.sample_id}.json", prof)
                strong = sum(1 for d in prof["dimensions"] if d["strength"] == "strong")
                print(f"profile {t.sample_id} ({prof['stage']}): {strong} strong dims",
                      flush=True)
            await gathered(chunked, do_profile)

        # 降档三阶段:逐 tier;--only-sessions 只影响这里(seed 仍按全量下标,补跑可复现)
        targets = [(k, t) for k, t in enumerate(chunked)
                   if not only or t.session_index in only]

        for tier in tiers:
            # ③ ground
            plans_dir = out / f"plans_{tier.lower()}"
            if "ground" in stages:
                async def do_ground(kt):
                    k, t = kt
                    eps = json.loads((out / "chunked" / "episodes" / f"{t.sample_id}.json")
                                     .read_text(encoding="utf-8"))
                    prof_path = prof_dir / f"{t.sample_id}.json"
                    profile = (json.loads(prof_path.read_text(encoding="utf-8"))
                               if prof_path.exists() else None)
                    plan, err = await with_retry(
                        lambda a: ground(t, tier, casefiles[t.case_id], eps, complete_fn,
                                         seed=args.seed + k + a * 1000, profile=profile))
                    if plan is None:
                        print(f"ground {t.sample_id} FAILED: {err!r}", flush=True)
                        return
                    write_json(plans_dir / f"{plan['sample_id']}.json", plan)
                    n_fu = sum(len(e.get("client_followups") or []) for e in plan["edits"])
                    print(f"ground {plan['sample_id']}: {len(plan['edits'])} edits, "
                          f"{n_fu} followups, ops={plan['sampled_operators']}", flush=True)
                await gathered(targets, do_ground)

            # ④ implement
            impl_dir = out / f"impl_{tier.lower()}"
            if "implement" in stages:
                async def do_impl(kt):
                    _, t = kt
                    plan_path = plans_dir / f"{t.sample_id.replace('-T3-', f'-{tier}-')}.json"
                    if not plan_path.exists():
                        return None
                    plan = json.loads(plan_path.read_text(encoding="utf-8"))
                    nt_led, err = await with_retry(
                        lambda a: implement(t, plan, casefiles[t.case_id], complete_fn))
                    if nt_led is None:
                        print(f"implement {plan['sample_id']} FAILED: {err!r}", flush=True)
                        return None
                    nt, ledger = nt_led
                    write_json(impl_dir / "ledgers" / f"{nt.sample_id}.json", ledger)
                    print(f"implement {nt.sample_id}: "
                          f"拒收 {len(nt.gen.get('implement_rejected', []))}", flush=True)
                    return nt
                outs = [x for x in await gathered(targets, do_impl) if x is not None]
                _merge_write(impl_dir / "transcript.jsonl", outs)

            # ⑤ verify
            if "verify" in stages:
                ver_dir = out / f"verified_{tier.lower()}"
                selfcheck = ver_dir / "selfcheck.jsonl"
                impl_ts = [t for t in read_transcripts(impl_dir / "transcript.jsonl")
                           if not only or t.session_index in only]
                if selfcheck.exists():
                    if not only:                     # 全量:重建
                        selfcheck.unlink()
                    else:                            # 补跑:剔除被重验 sample 的旧行再追加
                        rerun = {t.sample_id for t in impl_ts}
                        kept = [ln for ln in
                                selfcheck.read_text(encoding="utf-8").splitlines()
                                if ln.strip()
                                and json.loads(ln).get("sample_id") not in rerun]
                        selfcheck.write_text(
                            "\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

                async def do_verify(t):
                    led = Ledger.from_dict(json.loads(
                        (impl_dir / "ledgers" / f"{t.sample_id}.json")
                        .read_text(encoding="utf-8")))
                    nt_reports, err = await with_retry(
                        lambda a: verify_and_fix(t, led, casefiles[t.case_id],
                                                 complete_fn, max_rounds=args.max_rounds))
                    if nt_reports is None:
                        print(f"verify {t.sample_id} FAILED: {err!r}", flush=True)
                        nt, reports = t, [{"sample_id": t.sample_id, "round": 0,
                                           "issues": [], "fixed": [], "clean": False,
                                           "error": repr(err)}]
                        nt.gen = dict(nt.gen, verifier_failed=True)   # 显式标记,免下游反推
                    else:
                        nt, reports = nt_reports
                    for r in reports:
                        append_jsonl(selfcheck, r)
                    write_json(ver_dir / "ledgers" / f"{nt.sample_id}.json", led)
                    n_issues = sum(len(r["issues"]) for r in reports)
                    print(f"verify {nt.sample_id}: {n_issues} issues, "
                          f"clean={nt.gen.get('verifier_clean')}", flush=True)
                    return nt
                outs = await gathered(impl_ts, do_verify)
                _merge_write(ver_dir / "transcript.jsonl", outs)

    asyncio.run(run())


if __name__ == "__main__":
    main()
