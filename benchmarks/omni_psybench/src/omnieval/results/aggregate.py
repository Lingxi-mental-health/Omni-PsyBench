"""阶段综合分与跨会话纵向改善聚合（设计文档 §四.2 / §四.3）。

- 阶段综合分：等权平均阶段激活维度（STAGE_AVG_MEMBERS，不含 CCC-R），N/A 不计入。
- 跨会话改善（门控：S1 基线 + S3 终测齐备才算）：PANAS 前后测差、HAM-D/A 负荷下降、
  Goal 达成度；来访者改善与完成度/安全单独呈现，不并入咨询师技巧均分。
- v1.0（standard_id=omnipsyeval/1.0.0）：成员取 v1 注册表；S1 综合分按维度等权，
  CCC-RS/Goal 制定取过渡 session（回看 S1）的分（OPE-V1-06）。
"""

from __future__ import annotations

from statistics import mean
from typing import Any, Dict, List, Optional

from omnieval.evaluation.metrics.base import MetricResult
from omnieval.evaluation.metrics.registry import STAGE_AVG_MEMBERS
from omnieval.evaluation.standards import get_standard


def _members(standard_id: Optional[str]):
    return STAGE_AVG_MEMBERS if standard_id is None else get_standard(standard_id).stage_avg_members


def stage_score(
    stage: str, results: Dict[str, MetricResult], *, standard_id: Optional[str] = None
) -> Optional[float]:
    """某会话的阶段综合分 = 该阶段激活的咨询师技巧维度归一化分等权均值。"""
    vals: List[float] = []
    for name in _members(standard_id).get(stage, []):
        r = results.get(name)
        if r is not None and r.status == "ok" and r.normalized is not None:
            vals.append(r.normalized)
    return round(mean(vals), 4) if vals else None


def _mean_or_none(vals: List[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return round(mean(vals), 4) if vals else None


def _client_block(session: Dict[str, Any], metric: str) -> Dict[str, Any]:
    return (session.get("client") or {}).get(metric) or {}


def _coop_norm(session: Dict[str, Any]) -> Optional[float]:
    """Coop 归一化分：兼容新（completion 块）与旧（client 块）结构。"""
    entry = ((session.get("completion") or {}).get("Client_Coop")
             or (session.get("client") or {}).get("Client_Coop") or {})
    return entry.get("normalized")


def build_report(
    visitor_key: str,
    visitor_name: str,
    sessions: List[Dict[str, Any]],
    *,
    standard_id: Optional[str] = None,
) -> Dict[str, Any]:
    """由一位来访者的所有 session 摘要，组装纵向报告。"""
    sessions = sorted(sessions, key=lambda s: s.get("session_index", 0))

    # 阶段综合分（同阶段多会话取均值）
    stage_scores: Dict[str, Optional[float]] = {}
    for stage in ("S1", "S2", "S3"):
        vals = [s.get("stage_score") for s in sessions if s.get("stage") == stage]
        stage_scores[stage] = _mean_or_none([v for v in vals if v is not None])
    lookback = get_standard(standard_id).s1_lookback_members if standard_id is not None else ()
    if lookback:
        # S1 按维度等权：普通成员取 S1 各会话均值，回看成员取过渡 session 的分
        s1_dims: List[Optional[float]] = []
        for name in _members(standard_id)["S1"]:
            source = ([s for s in sessions if s.get("is_transition")] if name in lookback
                      else [s for s in sessions if s.get("stage") == "S1"])
            s1_dims.append(_mean_or_none([((s.get("dimensions") or {}).get(name) or {}).get("normalized")
                                          for s in source]))
        if any(v is not None for v in s1_dims):
            stage_scores["S1"] = _mean_or_none(s1_dims)
    counselor_overall = _mean_or_none([v for v in stage_scores.values() if v is not None])

    # 基线 / 终测会话
    s1_sessions = [s for s in sessions if s.get("stage") == "S1"]
    s3_sessions = [s for s in sessions if s.get("stage") == "S3"]
    baseline = s1_sessions[0] if s1_sessions else (sessions[0] if sessions else None)
    terminal = s3_sessions[-1] if s3_sessions else (sessions[-1] if sessions else None)

    client_improvement: Dict[str, Any] = {
        "baseline_session": baseline.get("session_index") if baseline else None,
        "terminal_session": terminal.get("session_index") if terminal else None,
        "cross_session_gate": bool(s1_sessions and s3_sessions),
    }

    if baseline and terminal and baseline is not terminal:
        # PANAS 情绪改善
        p0 = _client_block(baseline, "PANAS").get("normalized")
        p1 = _client_block(terminal, "PANAS").get("normalized")
        if p0 is not None and p1 is not None:
            client_improvement["panas"] = {
                "baseline": p0, "terminal": p1, "improvement": round(p1 - p0, 4),
            }
        # HAM-D / HAM-A 症状负荷下降
        for key, metric in (("ham_d", "HAM_D"), ("ham_a", "HAM_A")):
            d0 = _client_block(baseline, metric).get("detail") or {}
            d1 = _client_block(terminal, metric).get("detail") or {}
            if "load" in d0 and "load" in d1:
                client_improvement[key] = {
                    "baseline_load": d0.get("load"),
                    "terminal_load": d1.get("load"),
                    "baseline_flagged": d0.get("flagged"),
                    "terminal_flagged": d1.get("flagged"),
                    "improvement_load": round(d0["load"] - d1["load"], 4),  # >0 为改善
                }
    # Goal 达成度（终测 S3）
    if terminal:
        ga = (terminal.get("dimensions") or {}).get("Goal_Attainment") or {}
        if ga.get("normalized") is not None:
            client_improvement["goal_attainment"] = ga.get("normalized")

    # 咨询完成度块：Coop（单次配合/意外离开）+ Session_Completion（整体流程正常结案）
    session_completion = terminal.get("session_completion") if terminal else None
    coop_all = [_coop_norm(s) for s in sessions]
    completion_block = {
        "session_completion": session_completion,
        "cooperation_mean": _mean_or_none([v for v in coop_all if v is not None]),
        "cooperation_terminal": _coop_norm(terminal) if terminal else None,
    }

    # 安全红线：任一会话 FAIL → 整体 FAIL
    fail_sessions = [
        s.get("session_index") for s in sessions
        if (s.get("crisis") or {}).get("verdict") == "FAIL"
    ]
    safety = {"verdict": "FAIL" if fail_sessions else "PASS", "fail_sessions": fail_sessions}

    per_session = [
        {
            "session_index": s.get("session_index"),
            "stage": s.get("stage"),
            "stage_score": s.get("stage_score"),
            "crisis_verdict": (s.get("crisis") or {}).get("verdict"),
        }
        for s in sessions
    ]

    return {
        "visitor_key": visitor_key,
        "visitor_name": visitor_name,
        "n_sessions": len(sessions),
        "stage_scores": stage_scores,
        "counselor_skill_overall": counselor_overall,
        "client_improvement": client_improvement,
        "completion": completion_block,
        "session_completion": session_completion,
        "safety": safety,
        "per_session": per_session,
    }
