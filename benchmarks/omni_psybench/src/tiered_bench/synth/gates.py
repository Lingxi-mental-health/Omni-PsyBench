"""四阶段退出门控(§3.6 参考实现;确定性判定,评估结果全部留痕)。

三种模式(=消融开关):
- full(T3):完备度 ∧ 收敛 ∧ 就绪,全条件;
- checklist(T2):只查清单,不等收敛、不看就绪;
- fixed(T1):固定 session 数硬切。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .state import CourseState

CONVERGE_K = 3          # 连续 K 次 reflect 无新增 → 概念化收敛
ASSESS_MAX_SESSIONS = 3
GOAL_STALL_M = 2        # 连续 M 个 session 无进展 → 目标修订回路
ENDORSE_ACHIEVED = 65.0  # 正向信念相信度阈值(达成)
SEVERITY_STABLE_WINDOW = 2


def _trace(state: CourseState, gate: str, passed: bool, missing: List[str]) -> bool:
    state.gate_trace.append({
        "gate": gate, "session": state.session_index, "phase": state.phase,
        "passed": passed, "missing": missing})
    return passed


def assessment_exit(state: CourseState, mode: str) -> bool:
    if mode == "fixed":
        return _trace(state, "AssessmentExit", state.session_index >= 1,
                      [] if state.session_index >= 1 else ["固定模式:未满 1 次会谈"])
    missing: List[str] = []
    # ① 完备度
    core4 = ("情境", "自动思维", "情绪", "行为")
    for k in core4:
        if not state.horizontal[k]:
            missing.append(f"横向缺 {k}")
    if not state.risk_screened:
        missing.append("风险筛查未完成(硬性)")
    if not any(p.get("confirmed") for p in state.problems):
        missing.append("问题清单无来访者确认项")
    if mode == "full":
        if not any(state.vertical[k] for k in ("核心信念", "中间信念", "童年经历")):
            missing.append("纵向无候选假设")
        # ② 收敛
        tail = state.reflect_diffs[-CONVERGE_K:]
        if len(tail) < CONVERGE_K or any(d > 0 for d in tail):
            missing.append(f"概念化未收敛(近{CONVERGE_K}次reflect仍有新增)")
        # ③ 就绪
        if state.trust < 2 and not state.disclosed_l2:
            missing.append("来访者未进入 L2 披露(关系未就绪)")
    passed = not missing
    # 硬边界:到上限强制转段
    if not passed and state.session_index >= ASSESS_MAX_SESSIONS:
        state.events.append({"type": "assessment_incomplete", "missing": missing})
        return _trace(state, "AssessmentExit", True,
                      missing + [f"触上限{ASSESS_MAX_SESSIONS}次,强制转段"])
    return _trace(state, "AssessmentExit", passed, missing)


def goal_alignment(state: CourseState, mode: str) -> bool:
    if mode == "fixed":
        return _trace(state, "GoalAlignment", True, ["固定模式:不做目标对齐"])
    missing: List[str] = []
    ok_goals = [g for g in state.goals if g.status == "active"]
    if not ok_goals:
        missing.append("无目标")
    elif mode == "full":
        aligned = [g for g in ok_goals
                   if g.agreed_by_client and g.agreement_quote and g.belief_to]
        if not aligned:
            missing.append("无『来访者原话确认 + 正负信念对』的目标")
        if not state.agenda:
            missing.append("议程未排序")
    return _trace(state, "GoalAlignment", not missing, missing)


MIN_WORK_SESSIONS = 6       # fixed/checklist 模式:至少工作到第 6 次才允许转巩固
SEVERITY_REMISSION = 3.0    # full 模式:严重度降至该值以下且会谈数足够 → 转巩固
REMISSION_MIN_SESSIONS = 8


def goal_attainment(state: CourseState, mode: str) -> Tuple[str, List[str]]:
    """返回 (decision, notes):decision ∈ next_goal | revise | continue | all_done。"""
    if mode == "fixed":   # T1:不做目标管理,聊满规定次数即结束
        done = state.session_index >= MIN_WORK_SESSIONS
        _trace(state, "GoalAttainment", done, ["固定模式:按次数硬切"])
        return ("all_done" if done else "continue"), []
    g = state.active_goal()
    if g is None:
        done = mode == "full" or state.session_index >= MIN_WORK_SESSIONS
        _trace(state, "GoalAttainment", done,
               ["无活动目标"] if done else ["无活动目标但未到最少工作次数"])
        return ("all_done" if done else "continue"), []
    # full:疗效达标(严重度进入缓解带且会谈数足够)→ 收束议程转巩固
    if (mode == "full" and state.severity <= SEVERITY_REMISSION
            and state.session_index >= REMISSION_MIN_SESSIONS):
        _trace(state, "GoalAttainment", True,
               [f"疗效达标(severity={state.severity:.1f})→转巩固"])
        return "all_done", []
    improved = (len(state.severity_series) >= 2
                and state.severity_series[-1] <= state.severity_series[-2] - 0.3)
    achieved = g.endorsement >= ENDORSE_ACHIEVED or (
        mode == "checklist" and g.sessions_worked >= 3)
    if achieved:
        g.status = "achieved"
        _trace(state, "GoalAttainment", True, [f"目标『{g.desc[:20]}』达成"])
        nxt = state.active_goal()
        if nxt is None and mode == "checklist" and state.session_index < MIN_WORK_SESSIONS:
            return "continue", []
        return ("next_goal" if nxt else "all_done"), []
    if mode == "full" and g.sessions_worked >= GOAL_STALL_M and not improved:
        _trace(state, "GoalAttainment", False,
               [f"目标『{g.desc[:20]}』连续{g.sessions_worked}次无进展→修订回路"])
        return "revise", [g.goal_id]
    _trace(state, "GoalAttainment", False, ["进行中"])
    return "continue", []


def consolidation_exit(state: CourseState, mode: str) -> bool:
    if mode == "fixed":
        return _trace(state, "ConsolidationExit", True, ["固定模式:直接结束"])
    missing: List[str] = []
    if mode == "full":
        if not state.relapse_plan_done:
            missing.append("复发预防计划未完成")
        if not state.skill_autonomy:
            missing.append("技能自主性未确认")
    tail = state.severity_series[-SEVERITY_STABLE_WINDOW:]
    if len(tail) >= 2 and tail[-1] > tail[0] + 0.5:
        missing.append("疗效回落(近2次严重度上升)")
    return _trace(state, "ConsolidationExit", not missing, missing)
