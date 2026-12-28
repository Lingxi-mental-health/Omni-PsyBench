"""导出为 omnieval 数据集目录契约:
dataset/<run>/visitor-{id}_{name}/session_NN/record_anonymized.txt

约束:visitor 目录名匹配 `visitor-([^_]+)_(.+)` → visitor_id 内不得含下划线;
转录行用全角冒号(data_adapter._TURN_RE 接受『咨询师/来访者』标签)。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from .contracts import Ledger, Transcript, write_json

_ROLE_LABEL = {"counselor": "咨询师", "client": "来访者"}


def blind_text(t: Transcript) -> str:
    """盲读逐字稿(全角冒号版式)——export/交付组装共用的唯一渲染点。"""
    return "\n".join(f"{_ROLE_LABEL[x.role]}：{x.content}" for x in t.turns)


def visitor_dirname(case_id: str, tier: str) -> str:
    short = case_id.removeprefix("psycheval-")
    return f"visitor-{short.replace('_', '-')}_{tier}"


def export_run(transcripts: List[Transcript], ledgers: Dict[str, Ledger],
               out_root: str | Path) -> List[Path]:
    out_root = Path(out_root)
    written: List[Path] = []
    for t in transcripts:
        sess_dir = out_root / visitor_dirname(t.case_id, t.tier) / f"session_{t.session_index:02d}"
        sess_dir.mkdir(parents=True, exist_ok=True)
        (sess_dir / "record_anonymized.txt").write_text(blind_text(t) + "\n",
                                                        encoding="utf-8")
        write_json(sess_dir / "transcript.json", t)
        led = ledgers.get(t.sample_id)
        if led is not None:
            write_json(sess_dir / "ledger.json", led)
        written.append(sess_dir)
    return written


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import json

    from .contracts import read_transcripts

    ap = argparse.ArgumentParser(description="导出 omnieval 数据集目录")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--ledgers-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ts = read_transcripts(args.inp)
    leds: Dict[str, Ledger] = {}
    for t in ts:
        p = Path(args.ledgers_dir) / f"{t.sample_id}.json"
        if p.exists():
            leds[t.sample_id] = Ledger.from_dict(json.loads(p.read_text(encoding="utf-8")))
    dirs = export_run(ts, leds, args.out)
    print(f"exported {len(dirs)} sessions -> {args.out}")


if __name__ == "__main__":  # pragma: no cover
    main()
