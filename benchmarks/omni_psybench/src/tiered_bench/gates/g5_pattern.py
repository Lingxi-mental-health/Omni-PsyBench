"""G5-lite 模式闸门(确定性):跨样本套话/算子指纹检测。

原理:对每个样本的咨询师发言取字符 n-gram(shingle),出现在 ≥min_cross 个**不同 case**、
且不存在于 T3 源文本(源自带的问候语/称呼属合法重复)的 shingle 判为套话。
按 case 计数的理由:同一咨询师(case)跨 session 有口头禅是真实人类行为;
不同咨询师共享同一句口头禅才是改写模型的指纹。单 case 内的重复由
naturalize 的跨 session 禁用表达机制治理。
设计文档 §7 的 G5(TF-IDF 文体分类器)为完整版;本模块是其确定性子集,先行拦截
最显性的模板句。批处理接口 check_batch 与单样本 Gate 接口并存。
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Set

from ..contracts import Transcript, Verdict


def _counselor_shingles(t: Transcript, n: int) -> Set[str]:
    out: Set[str] = set()
    for x in t.turns:
        if x.role == "counselor":
            c = x.content
            out |= {c[i:i + n] for i in range(len(c) - n + 1)}
    return out


class G5Pattern:
    name = "G5_pattern"

    def __init__(self, ngram: int = 8, min_cross: int = 3, max_show: int = 5) -> None:
        self.ngram = ngram
        self.min_cross = min_cross
        self.max_show = max_show

    def check_batch(self, transcripts: List[Transcript],
                    sources: Optional[List[Transcript]] = None) -> List[Verdict]:
        src_sh: Set[str] = set()
        for s in sources or []:
            src_sh |= _counselor_shingles(s, self.ngram)

        per_sample: Dict[str, Set[str]] = {
            t.sample_id: _counselor_shingles(t, self.ngram) - src_sh
            for t in transcripts
        }
        # 按不同 case 计数(见模块 docstring)
        per_case: Dict[str, Set[str]] = {}
        for t in transcripts:
            per_case.setdefault(t.case_id, set()).update(per_sample[t.sample_id])
        counter: Counter = Counter()
        for sh in per_case.values():
            counter.update(sh)
        stock = {s for s, c in counter.items() if c >= self.min_cross}

        verdicts: List[Verdict] = []
        for t in transcripts:
            hits = sorted(per_sample[t.sample_id] & stock)
            verdicts.append(Verdict(
                sample_id=t.sample_id, gate=self.name, passed=not hits,
                auditor_model="deterministic",
                items=[{"check": "cross_sample_stock_phrase", "ok": not hits,
                        "detail": f"跨样本套话 {len(hits)} 个 shingle" if hits else "无跨样本套话",
                        "shingles": hits[:20]}]))
        return verdicts
