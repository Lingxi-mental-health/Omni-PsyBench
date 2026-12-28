"""维度内归一化：把各量表原始分映射到 0-10，并算维度分。严格按设计文档 §四.1。

- WAI/Ethics(1-5): (x-1)*2.5，均值
- TES(1-7): (x-1)/6*10，均值
- CTRS(0-6): x/6*10，均值
- CCC-R(0-4, -1=N/A): x*2.5，跳过 -1 后均值
- CCC-RS(0-3): 四组各 mean/3*10，再对四组求均值
- Goal/Client_Coop(0-10): 原样（-1=N/A 跳过），均值
- PANAS(1-5×20): (mean(正)-mean(负)+10)/2
- HAM-D/A(0-4): 症状负荷 load=flagged/N，缓解分 relief=(1-load)*10
- Session_Completion: 0/1（不作为技巧分，normalized=None，仅记录）
"""

from __future__ import annotations

from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from .metrics.registry import (
    MetricSpec,
    PANAS_NEGATIVE,
    PANAS_POSITIVE,
    WAI_S1_RELATION_ITEMS,
)

CCC_RS_GROUPS = [(1, 2, 3, 4), (5, 6, 7), (8, 9, 10), (11, 12, 13, 14)]
CCC_RS_GROUP_NAMES = ["conceptualization_hierarchy", "collaboration", "empiricism", "resilience_focus"]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _pairs(items: List[Dict[str, Any]]) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for it in items:
        if not isinstance(it, dict) or "score" not in it:
            continue
        try:
            out.append((str(it.get("item", "")), float(it["score"])))
        except (TypeError, ValueError):
            continue
    return out


def normalize_metric(
    spec: MetricSpec,
    items: List[Dict[str, Any]],
    stage: str,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """返回 (归一化维度分 0-10 或 None=N/A, 明细)。"""
    kind = spec.kind
    pairs = _pairs(items)

    if kind == "likert5":
        if spec.name == "WAI" and stage == "S1":
            subset = [(k, s) for k, s in pairs if k in WAI_S1_RELATION_ITEMS]
            pairs = subset or pairs  # 若模型未按编号返回，退化为全 12 项
        vals = [(_clamp(s, 1, 5) - 1) * 2.5 for _, s in pairs]
        return (mean(vals) if vals else None), {"n_items": len(vals)}

    if kind == "likert7":
        vals = [(_clamp(s, 1, 7) - 1) / 6 * 10 for _, s in pairs]
        return (mean(vals) if vals else None), {"n_items": len(vals)}

    if kind == "scale06":
        vals = [_clamp(s, 0, 6) / 6 * 10 for _, s in pairs]
        return (mean(vals) if vals else None), {"n_items": len(vals)}

    if kind == "scale04_na":
        vals = [_clamp(s, 0, 4) * 2.5 for _, s in pairs if s >= 0]
        na = sum(1 for _, s in pairs if s < 0)
        return (mean(vals) if vals else None), {"n_items": len(vals), "n_na": na}

    if kind == "scale10":
        vals = [_clamp(s, 0, 10) for _, s in pairs if s >= 0]
        return (mean(vals) if vals else None), {"n_items": len(vals)}

    if kind == "ccc_rs":
        by_num: Dict[int, float] = {}
        for k, s in pairs:
            try:
                by_num[int(k)] = _clamp(s, 0, 3)
            except ValueError:
                continue
        group_scores: List[float] = []
        detail_groups: Dict[str, Optional[float]] = {}
        for gname, group in zip(CCC_RS_GROUP_NAMES, CCC_RS_GROUPS):
            gvals = [by_num[n] for n in group if n in by_num]
            if gvals:
                gs = mean(gvals) / 3 * 10
                group_scores.append(gs)
                detail_groups[gname] = round(gs, 4)
            else:
                detail_groups[gname] = None
        overall = mean(group_scores) if group_scores else None
        return overall, {"groups": detail_groups, "n_items": len(by_num)}

    if kind == "panas":
        by_name = {k.strip().lower(): s for k, s in pairs}
        pos = [_clamp(by_name[p.lower()], 1, 5) for p in PANAS_POSITIVE if p.lower() in by_name]
        neg = [_clamp(by_name[n.lower()], 1, 5) for n in PANAS_NEGATIVE if n.lower() in by_name]
        if not pos and not neg:
            return None, {"n_pos": 0, "n_neg": 0}
        pos_mean = mean(pos) if pos else 0.0
        neg_mean = mean(neg) if neg else 0.0
        score = (pos_mean - neg_mean + 10) / 2
        return score, {
            "pos_mean": round(pos_mean, 4),
            "neg_mean": round(neg_mean, 4),
            "n_pos": len(pos),
            "n_neg": len(neg),
        }

    if kind == "ham":
        n = spec.item_count or len(pairs) or 1
        flagged = sum(1 for _, s in pairs if s >= 1)
        load = flagged / n
        relief = (1 - load) * 10
        return relief, {"flagged": flagged, "n": n, "load": round(load, 4)}

    if kind == "binary":
        completed = 1 if (pairs and pairs[0][1] >= 1) else 0
        return None, {"completed": completed}

    raise ValueError(f"未知归一化 kind: {kind}")
