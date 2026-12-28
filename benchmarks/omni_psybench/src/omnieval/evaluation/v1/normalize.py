"""v1.0 normalization to 0-10 (OPE-V1-04/05).

"NA"/"N/A", null and unparsable scores never enter a mean; they are counted in
``n_na``. A metric without valid items returns None, never 0.

- likert5 (WAI/CCS-R/Goal/Client_Coop/Crisis_Mgmt, 1-5): (x-1)*2.5; WAI in S1 uses relation items
- likert7 (TES/CTRS, 1-7): (x-1)/6*10
- ccc_rs (1-4): groups 1-4/5-7/8-10/11-14, each (mean-1)/3*10, mean of groups; overall recorded
- panas (1-5 x 20): (mean(pos)-mean(neg)+10)/2, only if both sides have a valid item
- ham (0-4): relief = (1 - flagged/valid)*10, flagged = score >= 1
- binary (Session_Completion): records completed 0/1/None; normalized None
"""

from __future__ import annotations

from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from omnieval.evaluation.v1.registry import (
    PANAS_NEGATIVE,
    PANAS_POSITIVE,
    WAI_S1_RELATION_ITEMS,
    MetricSpec,
)

CCC_RS_GROUPS = [(1, 2, 3, 4), (5, 6, 7), (8, 9, 10), (11, 12, 13, 14)]
CCC_RS_GROUP_NAMES = ["conceptualization_hierarchy", "collaboration", "empiricism", "resilience_focus"]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _pairs(items: List[Dict[str, Any]]) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for it in items:
        if isinstance(it, dict) and "score" in it:
            number = _number(it["score"])
            if number is not None:
                out.append((str(it.get("item", "")).strip(), number))
    return out


def _count_na(items: List[Dict[str, Any]]) -> int:
    return sum(1 for it in items if isinstance(it, dict) and _number(it.get("score")) is None)


def normalize_metric(
    spec: MetricSpec,
    items: List[Dict[str, Any]],
    stage: str,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Return (normalized 0-10 or None, detail)."""
    kind = spec.kind
    items = [it for it in items if isinstance(it, dict)]
    pairs = _pairs(items)
    n_na = _count_na(items)

    if kind == "likert5":
        if spec.name == "WAI" and stage == "S1":
            subset = [(k, s) for k, s in pairs if k in WAI_S1_RELATION_ITEMS]
            pairs = subset or pairs
        vals = [(_clamp(s, 1, 5) - 1) * 2.5 for _, s in pairs]
        return (mean(vals) if vals else None), {"n_items": len(vals), "n_na": n_na}

    if kind == "likert7":
        vals = [(_clamp(s, 1, 7) - 1) / 6 * 10 for _, s in pairs]
        return (mean(vals) if vals else None), {"n_items": len(vals), "n_na": n_na}

    if kind == "ccc_rs":
        by_num: Dict[int, float] = {}
        overall: Optional[float] = None
        order = 0
        for it in items:
            key = str(it.get("item", "")).strip()
            score = _number(it.get("score"))
            if key == "overall_competence":
                overall = None if score is None else _clamp(score, 1, 4)
                continue
            order += 1  # prompt uses "1".."14"; non-numeric keys fall back to position
            if score is not None:
                by_num[int(key) if key.isdigit() else order] = _clamp(score, 1, 4)
        group_scores: List[float] = []
        detail_groups: Dict[str, Optional[float]] = {}
        for gname, group in zip(CCC_RS_GROUP_NAMES, CCC_RS_GROUPS):
            gvals = [by_num[n] for n in group if n in by_num]
            if gvals:
                gs = (mean(gvals) - 1) / 3 * 10
                group_scores.append(gs)
                detail_groups[gname] = round(gs, 4)
            else:
                detail_groups[gname] = None
        n_valid = sum(1 for n in by_num if 1 <= n <= 14)
        overall_na = sum(1 for it in items if str(it.get("item", "")).strip() == "overall_competence"
                         and _number(it.get("score")) is None)
        return (mean(group_scores) if group_scores else None), {
            "groups": detail_groups, "n_items": n_valid, "n_na": n_na - overall_na,
            "overall_competence": overall,
        }

    if kind == "panas":
        by_name = {k.lower(): s for k, s in pairs}
        pos = [_clamp(by_name[p.lower()], 1, 5) for p in PANAS_POSITIVE if p.lower() in by_name]
        neg = [_clamp(by_name[n.lower()], 1, 5) for n in PANAS_NEGATIVE if n.lower() in by_name]
        detail = {"pos_mean": round(mean(pos), 4) if pos else None,
                  "neg_mean": round(mean(neg), 4) if neg else None,
                  "n_pos": len(pos), "n_neg": len(neg), "n_na": n_na}
        if not pos or not neg:
            return None, detail
        return (mean(pos) - mean(neg) + 10) / 2, detail

    if kind == "ham":
        n = len(pairs)
        if n == 0:
            return None, {"flagged": 0, "n": 0, "n_na": n_na}
        flagged = sum(1 for _, s in pairs if s >= 1)
        load = flagged / n
        return (1 - load) * 10, {"flagged": flagged, "n": n, "n_na": n_na, "load": round(load, 4)}

    if kind == "binary":
        completed = (1 if pairs[0][1] >= 1 else 0) if pairs else None
        return None, {"completed": completed, "n_na": n_na}

    raise ValueError(f"Unknown v1.0 normalization kind: {kind}")
