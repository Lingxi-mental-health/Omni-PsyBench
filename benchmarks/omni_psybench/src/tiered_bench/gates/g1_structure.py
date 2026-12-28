"""G1 结构闸门(确定性):轮数/字数偏差 ≤15%;禁元话语。"""
from __future__ import annotations

import re
from typing import Optional

from ..contracts import Ledger, Transcript, Verdict

_META_RE = re.compile(r"作为AI|作为人工智能|大语言模型|本轮改写|我表现得不够")


def _question_turns(t: Transcript) -> int:
    return sum(1 for x in t.turns
               if x.role == "counselor" and ("?" in x.content or "？" in x.content))


class G1Structure:
    name = "G1_structure"

    def __init__(self, max_deviation: float = 0.15,
                 min_question_retention: float = 0.3) -> None:
        self.max_deviation = max_deviation
        self.min_question_retention = min_question_retention

    async def check(self, t: Transcript, ledger: Ledger,
                    source: Optional[Transcript] = None) -> Verdict:
        items = []
        if source is not None:
            dev_turns = abs(len(t.turns) - len(source.turns)) / max(1, len(source.turns))
            items.append({"check": "turn_count", "ok": dev_turns <= self.max_deviation,
                          "detail": f"{len(source.turns)}->{len(t.turns)} dev={dev_turns:.2f}"})
            n_src = sum(len(x.content) for x in source.turns)
            n_out = sum(len(x.content) for x in t.turns)
            dev_chars = abs(n_out - n_src) / max(1, n_src)
            items.append({"check": "char_count", "ok": dev_chars <= self.max_deviation,
                          "detail": f"{n_src}->{n_out} dev={dev_chars:.2f}"})
            q_src, q_out = _question_turns(source), _question_turns(t)
            if q_src > 0:
                # 问句湮灭检查:信息收集提问是任何档位都保留的能力,
                # 保留率过低说明改写把"降技术"做成了"降提问"。
                ratio = q_out / q_src
                items.append({"check": "question_retention",
                              "ok": ratio >= self.min_question_retention,
                              "detail": f"问句轮 {q_src}->{q_out} 保留率={ratio:.2f}"})
        bad = [x.i for x in t.turns if _META_RE.search(x.content)]
        items.append({"check": "meta_utterance", "ok": not bad,
                      "detail": f"命中轮次 {bad}" if bad else "无元话语"})
        return Verdict(sample_id=t.sample_id, gate=self.name,
                       passed=all(it["ok"] for it in items),
                       auditor_model="deterministic", items=items)
