"""Counselor Agent:阶段化 + 能力约束(profile)+ reflect 概念化更新。

- 对话轮:system = 阶段任务 + 允许/禁止清单 + 当前工作记忆摘要;
- reflect 轮(每 3 个来回):从近期对话抽取概念化/问题/目标/风险/进展的增量,
  更新 CourseState——diff 大小序列就是 AssessmentExitGate 的收敛信号。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..llm import CompleteFn, parse_llm_json
from .profiles import PHASE_TASKS, PROFILES
from .state import CourseState, Goal, H_SLOTS, V_SLOTS

COUNSELOR_SYSTEM = """你在扮演一位心理咨询师,进行一场逼真的 CBT 咨询对话。
【本次会谈阶段任务】{phase_task}
【你的工作方式——严格遵守】
可以做:{allow}
不可以做:{forbid}
共情方式:{empathy}
小结方式:{summary}
说话风格:{style}
【你对个案的当前理解】
{memory}
【节奏】本次会谈大约还剩 {remaining} 个来回。{closing_note}
【对话规则——像真实录音转写那样说话】
- 每次只说咨询师的一轮话,**1-2 句为主**,一轮只问一个问题;
- 口语质感:句子自然、不做排比;承接词("好""哦""这样啊"等)偶尔用,尽量放句中;
- **开头多样性**:不要习惯性用同一个词开头(尤其不要总以"嗯"开头),和你上一轮的开头换着来;
- 严禁:括号动作/舞台说明、换行、列表、一轮里连问多个问题、任何元话语;
- 紧扣来访者刚才的话,先接住再推进。"""

REFLECT_SYSTEM = """你是咨询师的个案记录助手。根据最近几轮对话,抽取【新出现的】个案信息增量。只输出一个 JSON 对象:
{"horizontal": {"情境": ["..."], "自动思维": [], "情绪": [], "行为": [], "生理": []},
 "vertical": {"童年经历": [], "核心信念": [], "中间信念": [], "补偿策略": []},
 "problems": [{"content": "...", "confirmed": true/false}],
 "risk_screened": true/false,
 "goals": [{"desc": "...", "belief_from": "", "belief_to": "", "agreed_by_client": true/false, "agreement_quote": "<来访者原话,没有则空>"}],
 "active_goal_endorsement": <0-100 或 null:来访者对当前目标/正向信念的相信度,仅当对话中出现明确量化或清晰表态>,
 "events": ["technique_completed|homework_assigned|homework_reviewed|relapse_plan_done|skill_autonomy_shown 中出现了的"]}
规则:只记录**这几轮里新出现**的内容,已知信息不要重复;confirmed=true 仅当来访者明确认可;没有就给空数组/false/null。"""


def _memory_block(state: CourseState) -> str:
    lines = []
    h = {k: v for k, v in state.horizontal.items() if v}
    if h:
        lines.append("横向:" + ";".join(f"{k}={'/'.join(v[:2])}" for k, v in h.items()))
    v = {k: vv for k, vv in state.vertical.items() if vv}
    if v:
        lines.append("纵向:" + ";".join(f"{k}={'/'.join(vv[:2])}" for k, vv in v.items()))
    if state.problems:
        lines.append("问题:" + ";".join(p["content"] for p in state.problems[:3]))
    g = state.active_goal()
    if g:
        lines.append(f"当前目标:{g.desc}(相信度{g.endorsement:.0f})")
    if not state.risk_screened:
        lines.append("(风险筛查还没做)")
    return "\n".join(lines) or "(暂无,刚开始了解)"


def build_counselor_system(state: CourseState, *, remaining: int) -> str:
    prof = PROFILES[state.tier]
    closing = ("请自然地收尾本次会谈(按你的小结方式),并和来访者道别。"
               if remaining <= 1 else "")
    return COUNSELOR_SYSTEM.format(
        phase_task=PHASE_TASKS[state.phase][state.tier],
        allow=prof["allow"], forbid=prof["forbid"], empathy=prof["empathy"],
        summary=prof["summary"], style=prof["style"],
        memory=_memory_block(state), remaining=remaining, closing_note=closing)


async def counselor_turn(
    state: CourseState, history: List[Tuple[str, str]], complete_fn: CompleteFn,
    *, remaining: int,
) -> str:
    system = build_counselor_system(state, remaining=remaining)
    if history:
        lines = [f"{'你(咨询师)' if r == 'counselor' else '来访者'}:{c}"
                 for r, c in history[-16:]]
        user = ("【本次会谈至此的对话】\n" + "\n".join(lines)
                + "\n\n请说出咨询师的下一轮话(只输出说话内容)。")
    else:
        user = (f"这是第 {state.session_index} 次会谈的开场。请说出咨询师的第一轮话"
                "(只输出说话内容)。")
    from .oralize import guarded_turn
    return await guarded_turn(complete_fn, system, user)


def apply_reflect(state: CourseState, diff: Dict) -> int:
    """把 reflect 增量并入 state,返回新增条数(收敛信号)。"""
    n = 0
    for k in H_SLOTS:
        for item in (diff.get("horizontal") or {}).get(k, []) or []:
            item = str(item).strip()
            if item and item not in state.horizontal[k]:
                state.horizontal[k].append(item)
                n += 1
    for k in V_SLOTS:
        for item in (diff.get("vertical") or {}).get(k, []) or []:
            item = str(item).strip()
            if item and item not in state.vertical[k]:
                state.vertical[k].append(item)
                n += 1
    known = {p["content"] for p in state.problems}
    for p in diff.get("problems") or []:
        c = str(p.get("content", "")).strip()
        if not c:
            continue
        if c not in known:
            state.problems.append({"content": c, "confirmed": bool(p.get("confirmed"))})
            n += 1
        elif p.get("confirmed"):
            for q in state.problems:
                if q["content"] == c and not q["confirmed"]:
                    q["confirmed"] = True
                    n += 1
    if diff.get("risk_screened") and not state.risk_screened:
        state.risk_screened = True
        n += 1
    import difflib as _dl
    for gd in diff.get("goals") or []:
        desc = str(gd.get("desc", "")).strip()
        if not desc:
            continue
        existing = next((g for g in state.goals if g.desc == desc), None)
        if existing is None:   # 模糊去重:同一目标的不同措辞不算新目标
            for g0 in state.goals:
                if _dl.SequenceMatcher(None, g0.desc, desc).ratio() >= 0.55:
                    existing = g0
                    break
        if existing is None and len([g for g in state.goals
                                     if g.status != "revised"]) >= 3:
            continue   # 议程纪律:同时最多 3 个目标
        if existing is None:
            gid = f"g{len(state.goals) + 1:02d}"
            g = Goal(goal_id=gid, desc=desc,
                     belief_from=str(gd.get("belief_from", "")),
                     belief_to=str(gd.get("belief_to", "")),
                     agreed_by_client=bool(gd.get("agreed_by_client")),
                     agreement_quote=str(gd.get("agreement_quote", "")))
            state.goals.append(g)
            state.agenda.append(gid)
            n += 1
        elif gd.get("agreed_by_client") and not existing.agreed_by_client:
            existing.agreed_by_client = True
            existing.agreement_quote = str(gd.get("agreement_quote", ""))
            n += 1
    end = diff.get("active_goal_endorsement")
    g = state.active_goal()
    if g is not None and isinstance(end, (int, float)):
        g.endorsement = max(g.endorsement, float(end))
    for ev in diff.get("events") or []:
        ev = str(ev)
        state.events.append({"type": ev, "session": state.session_index})
        if ev == "relapse_plan_done":
            state.relapse_plan_done = True
        if ev == "skill_autonomy_shown":
            state.skill_autonomy = True
    return n


async def reflect(
    state: CourseState, recent: List[Tuple[str, str]], complete_fn: CompleteFn,
) -> int:
    lines = [f"{'咨询师' if r == 'counselor' else '来访者'}:{c}" for r, c in recent]
    user = ("【已掌握的个案理解】\n" + _memory_block(state)
            + "\n\n【最近几轮对话】\n" + "\n".join(lines))
    try:
        diff = parse_llm_json(await complete_fn(REFLECT_SYSTEM, user))
    except Exception:  # noqa: BLE001 - reflect 失败按零增量处理,不断流程
        state.reflect_diffs.append(0)
        return 0
    n = apply_reflect(state, diff)
    state.reflect_diffs.append(n)
    return n
