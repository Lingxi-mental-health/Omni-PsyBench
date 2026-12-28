"""CLI:python -m tiered_bench.gates --in transcript.jsonl --ledgers-dir ledgers/
        --gates G1,G3 [--source-in t3.jsonl] [--auditor-model spec] --verdicts verdict.jsonl"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from ..contracts import Ledger, append_jsonl, read_transcripts
from .g1_structure import G1Structure


def main() -> None:
    ap = argparse.ArgumentParser(description="质量闸门")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--ledgers-dir", required=True)
    ap.add_argument("--gates", default="G1", help="逗号分隔:G1,G3")
    ap.add_argument("--source-in", default=None, help="T3 源 transcript.jsonl(G1 偏差比对)")
    ap.add_argument("--auditor-model", default=None, help="G3 审计模型 spec")
    ap.add_argument("--verdicts", required=True, help="输出 verdict.jsonl(追加)")
    args = ap.parse_args()

    wanted = [g.strip().upper() for g in args.gates.split(",") if g.strip()]
    gates = []
    if "G1" in wanted:
        gates.append(G1Structure())
    if "G3" in wanted:
        if not args.auditor_model:
            ap.error("--gates 含 G3 时必须提供 --auditor-model")
        from ..llm import make_complete_fn
        from .g3_operator_landing import G3OperatorLanding
        gates.append(G3OperatorLanding(make_complete_fn(args.auditor_model),
                                       auditor_model=args.auditor_model))

    ts = read_transcripts(args.inp)
    sources = {}
    if args.source_in:
        sources = {t.sample_id: t for t in read_transcripts(args.source_in)}

    async def run():
        n_fail = 0
        for t in ts:
            led_path = Path(args.ledgers_dir) / f"{t.sample_id}.json"
            led = Ledger.from_dict(json.loads(led_path.read_text(encoding="utf-8")))
            src = sources.get(led.source or "")
            for gate in gates:
                v = await gate.check(t, led, source=src)
                append_jsonl(args.verdicts, v)
                if not v.passed:
                    n_fail += 1
                print(f"{t.sample_id} {gate.name}: {'PASS' if v.passed else 'FAIL'}")
        print(f"done. failures={n_fail}")

    asyncio.run(run())


if __name__ == "__main__":
    main()
