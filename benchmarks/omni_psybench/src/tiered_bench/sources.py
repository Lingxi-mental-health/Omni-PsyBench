"""psycheval 处理后数据 → Transcript(T3 基线)。

输入 schema(dataset/processed/psycheval/cbt.jsonl):
每行 {case_id: "psycheval-cbt-1-s01", messages: [{role, content, stage,
      annotations: [{think: "...<skill>ID:描述; ID:描述</skill>..."}]}]}
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .contracts import Transcript, Turn

_SKILL_RE = re.compile(r"<skill>(.*?)</skill>", re.DOTALL)
_SKILL_ID_RE = re.compile(r"(\d+)\s*[::]")


def _parse_skills(message: dict) -> tuple[List[str], str]:
    anns = message.get("annotations") or []
    think = anns[0].get("think", "") if anns else ""
    m = _SKILL_RE.search(think)
    if not m:
        return [], ""
    text = m.group(1).strip()
    ids = _SKILL_ID_RE.findall(text)
    return ids, text


def load_psycheval_cbt(
    jsonl_path: str | Path,
    min_sessions: int = 6,
    case_limit: Optional[int] = None,
) -> List[Transcript]:
    by_case: Dict[str, List[tuple[int, dict]]] = defaultdict(list)
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            base, s = row["case_id"].rsplit("-s", 1)
            by_case[base].append((int(s), row))

    cases = [c for c in sorted(by_case) if len(by_case[c]) >= min_sessions]
    if case_limit is not None:
        cases = cases[:case_limit]

    out: List[Transcript] = []
    for base in cases:
        short = base.removeprefix("psycheval-")
        sessions = sorted(by_case[base])
        for idx, row in sessions:
            turns: List[Turn] = []
            stages: List[str] = []
            for k, msg in enumerate(row["messages"]):
                meta: dict = {}
                if msg.get("stage"):
                    meta["stage"] = msg["stage"]
                    stages.append(msg["stage"])
                if msg["role"] == "counselor":
                    ids, text = _parse_skills(msg)
                    if ids:
                        meta["skill_ids"] = ids
                    if text:
                        meta["skill_text"] = text
                turns.append(Turn(i=k, role=msg["role"], content=msg["content"], meta=meta))
            stage_hint = max(set(stages), key=stages.count) if stages else None
            t = Transcript(
                sample_id=f"R-{short}-T3-s{idx:02d}", case_id=base, cohort="psycheval",
                track="rewrite", tier="T3", session_index=idx, n_sessions=len(sessions),
                turns=turns, stage_hint=stage_hint,
                gen={"source_file": str(jsonl_path), "source_case": row["case_id"]},
            )
            t.validate()
            out.append(t)
    return out
