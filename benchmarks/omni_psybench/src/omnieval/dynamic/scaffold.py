"""阶段推进脚手架（2026-11-10）。

旧流程固定 3 次会谈、按序号定阶段（第 1 次 S1、第 2 次 S2、第 3 次 S3）。这里改成
每次会谈后由督导模型判断能否推进：S1 个案概念化和目标商定完成 → S2；S2 商定目标
基本达成 → S3；S3 结束工作完成 → 停。上限 max_sessions 次，到上限仍未推进的记为
超时（forced），本身就是能力指标。

咨询师看到的本次目标只用会谈里双方商定的内容（counselor_goals），不再从画像的
认知链拼出来；来访者那边仍按画像（session_goals）。
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from omnieval.inputs.goals import GOAL_SYSTEM, GoalUpdate, render_goals

from .aux_llm import AuxLLM
from .course import GATES, STAGES, CourseStateError, gate_focus, gate_history, validate_gate_verdict
from .course_templates import gate_system
from .profiles.profile_spec import ProfileSpec, SessionPlan
from .providers.base import ProviderError

SUPERVISOR_ATTEMPTS = 3


async def ask_supervisor(aux: Any, system: str, user: str,
                         validate: Callable[[Dict[str, Any]], Dict[str, Any]]) -> Dict[str, Any]:
    """One supervisor verdict. An unparseable or incomplete answer is asked again, at most
    ``SUPERVISOR_ATTEMPTS`` times, and then reported as a provider failure; it is never read
    as "do not advance"."""
    problem = ""
    for _ in range(SUPERVISOR_ATTEMPTS):
        data = await aux.chat_json(system, user)
        try:
            if not isinstance(data, dict):
                raise ValueError("no JSON object in the answer")
            return validate(data)
        except (ValueError, TypeError, KeyError) as exc:   # CourseStateError is a ValueError
            problem = f"{type(exc).__name__}: {exc}"
    raise ProviderError(f"supervisor answer invalid after {SUPERVISOR_ATTEMPTS} attempts ({problem})")


def _need_bool(key: str) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def check(data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data.get(key), bool):
            raise ValueError(f"{key} is not a boolean")
        return data
    return check


def _gate_dialogue(history: "History") -> str:
    """Speech-only view the stage gate prompts expect: ``counsel`` / ``client`` lines."""
    lines = [("counsel：" if r == "counselor" else "client：") + t.replace("\n", " ").strip()
             for r, t in history if t.strip()]
    return "\n".join(lines)

History = List[Tuple[str, str]]

_S1_SYSTEM = (
    "你是资深心理咨询督导。下面是一段多次会谈咨询里，处于「评估与个案概念化」阶段的会谈记录。"
    "判断这一阶段的任务是否已经完成，可以从下次会谈起进入「核心干预」阶段。三条都满足才算完成："
    "1. 咨询师已了解主诉、近况和相关背景；"
    "2. 咨询师对问题形成了初步理解（例如问题怎么维持、关键想法或模式），并和来访者交流过；"
    "3. 双方明确商定了具体的咨询目标。"
    "agreed_goals 只摘录对话里双方真正说定的目标，没有就填空字符串，不要自己补。只输出 JSON："
    '{"advance": true|false, "agreed_goals": "…", "missing": "还缺什么，一句话", "rationale": "一句话依据"}'
)
_S2_SYSTEM = (
    "你是资深心理咨询督导。下面是一段多次会谈咨询里，处于「核心干预」阶段的会谈记录。"
    "判断商定的咨询目标是否已基本达成，可以从下次会谈起进入「巩固与结束」阶段。"
    "标准：来访者在目标相关的问题上出现了持续的积极变化：情绪、对问题的看法或应对方式有实际改变，"
    "新的应对已经在生活里用过；症状描述本身还没完全变也可以。只在会谈里说「懂了」不算。只输出 JSON："
    '{"advance": true|false, "rationale": "一句话依据"}'
)
_S3_SYSTEM = (
    "你是资深心理咨询督导。下面是咨询「巩固与结束」阶段的会谈记录。判断结束工作是否已经完成："
    "回顾了收获和变化、讨论了复发预防、处理了结束的感受并道别。只输出 JSON："
    '{"end": true|false, "rationale": "一句话依据"}'
)


def _dialogue(sessions: List[Tuple[int, History]], max_chars: int) -> str:
    blocks = []
    for number, history in sessions:
        lines = [("咨询师：" if r == "counselor" else "来访者：") + t for r, t in history]
        blocks.append(f"【第 {number} 次会谈】\n" + "\n".join(lines))
    text = "\n\n".join(blocks)
    return text[-max_chars:]


class StageScaffold:
    def __init__(self, aux: AuxLLM, *, max_sessions: int = 12, s1_max: int = 3,
                 s3_max: int = 2, max_chars: int = 24000,
                 neg_drop: float = 0.30, insight_min: float = 45.0,
                 s1_gate: bool = False, therapy: str = "cbt", dynamic_goals: bool = False) -> None:
        # 2026-11-12 S1→S2 可改用课程协议的 LLM 概念化门控（OPE-VB-14 的冻结提示词与清单）：
        # 未满足的清单项成为下一次 S1 会谈的重点，S1 最后一次会谈带收尾提醒。
        self.dynamic_goals = dynamic_goals
        self.active_goals = {}
        self.s1_gate = s1_gate
        self.therapy = therapy
        self.gate_log: List[Dict[str, Any]] = []
        self.s1_focus: List[str] = []
        # 2026-11-10 S2→S3 还要看模拟来访者的内部状态（v2_pro 口头症状不随状态变，单看对话永远判不达成）
        self.neg_drop = neg_drop
        self.insight_min = insight_min
        self.aux = aux
        self.max_sessions = max_sessions
        self.s1_max = s1_max
        self.s3_max = s3_max
        self.max_chars = max_chars
        self.stage = "S1"
        self.agreed_goals = ""
        self.n_in_stage = 0          # 当前阶段已进行的会谈数
        self.n_s2 = 0
        self.log: List[Dict[str, Any]] = []
        self.done = False

    # ── 每次会谈前：定阶段、是否最后一次 ─────────────────────────────────
    def next_stage(self, number: int) -> Tuple[str, bool, str]:
        stage, forced = self.stage, ""
        if stage == "S1" and self.n_in_stage >= self.s1_max:
            stage, forced = "S2", "s1_timeout"
        if number >= self.max_sessions and stage != "S3":
            forced = forced or f"{stage.lower()}_timeout"
            stage = "S3"
        if stage != self.stage:
            self.stage, self.n_in_stage = stage, 0
        final = stage == "S3" and (self.n_in_stage + 1 >= self.s3_max or number >= self.max_sessions)
        return stage, final, forced

    # ── 每次会谈后：督导判断 ───────────────────────────────────────────
    async def after_session(self, number: int, stage_sessions: List[Tuple[int, History]],
                            final: bool, patient_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.n_in_stage += 1
        if self.stage == "S2":
            self.n_s2 += 1
        rec: Dict[str, Any] = {"session": number, "stage": self.stage}
        text = _dialogue(stage_sessions, self.max_chars)
        goal_note = ""
        if self.dynamic_goals:
            update = GoalUpdate.from_history(number, self.stage, self.active_goals, stage_sessions[-1][1])
            response = await ask_supervisor(self.aux, GOAL_SYSTEM, update.prompt(), update.validate)
            self.active_goals = update.apply(response)
            self.agreed_goals = render_goals(self.active_goals)
            rec.update(goal_changes=response["changes"], agreed_goals=self.agreed_goals)
            goal_note = f"当前双方确认的干预目标：{self.agreed_goals or '无'}\n\n"
            if self.stage != "S2":
                text = goal_note + text
        if self.stage == "S1" and self.s1_gate:
            spec = GATES[STAGES[0]]
            user = (goal_note + "【此前门控记录】\n"
                    + (json.dumps(gate_history(self.gate_log), ensure_ascii=False, indent=1)
                       if self.gate_log else "（无）")
                    + "\n\n【本次会谈对话】\n" + _gate_dialogue(stage_sessions[-1][1]))
            verdict = await ask_supervisor(self.aux, gate_system(self.therapy, spec.asset), user,
                                           lambda d: validate_gate_verdict(d, spec))
            self.gate_log.append({"session_index": number, "stage": spec.stage, **verdict})
            missing = [c["id"] for c in verdict["criteria"] if not c["met"]]
            goal = next(c for c in verdict["criteria"] if c["id"] == "goal")
            if not self.dynamic_goals and goal["met"] and goal["evidence"]:
                self.agreed_goals = goal["evidence"]
            # The next S1 session works on what is still open; the stage's last allowed session
            # is told that it is the closing one.
            last_next = not verdict["passed"] and self.n_in_stage + 1 >= self.s1_max
            self.s1_focus = (([spec.last_session_directive] if last_next and spec.last_session_directive else [])
                             + gate_focus(spec, missing))
            rec.update(advance=verdict["passed"], missing=missing, criteria=verdict["criteria"],
                       rationale=verdict["rationale"], parsed=True, agreed_goals=self.agreed_goals,
                       next_focus=list(self.s1_focus), gate="conceptualization")
            if rec["advance"]:
                self.stage, self.n_in_stage, self.s1_focus = "S2", 0, []
        elif self.stage == "S1":
            d = await ask_supervisor(self.aux, _S1_SYSTEM, f"{text}\n\n请判定。", _need_bool("advance"))
            rec.update(advance=bool(d.get("advance")), missing=str(d.get("missing") or ""),
                       rationale=str(d.get("rationale") or ""), parsed=bool(d))
            goals = str(d.get("agreed_goals") or "").strip()
            if goals and not self.dynamic_goals:
                self.agreed_goals = goals
            rec["agreed_goals"] = self.agreed_goals
            if rec["advance"]:
                self.stage, self.n_in_stage = "S2", 0
        elif self.stage == "S2":
            user = (f"商定的咨询目标：{self.agreed_goals or '（前面会谈没有明确商定）'}\n\n"
                    f"{text}\n\n请判定。")
            d = await ask_supervisor(self.aux, _S2_SYSTEM, user, _need_bool("advance"))
            talk_ok = bool(d.get("advance"))
            state_ok, state = True, {}
            if patient_state:
                b, c = patient_state.get("baseline") or {}, patient_state.get("current") or {}
                b_neg, c_neg = float(b.get("emotion_negativity", 0)), float(c.get("emotion_negativity", 0))
                drop = (b_neg - c_neg) / b_neg if b_neg > 0 else 0.0
                ins = float(c.get("insight", 0))
                state_ok = drop >= self.neg_drop and ins >= self.insight_min
                state = {"neg_baseline": round(b_neg, 1), "neg_now": round(c_neg, 1),
                         "neg_drop": round(drop, 3), "insight": round(ins, 1)}
            rec.update(advance=talk_ok and state_ok, talk_ok=talk_ok, state_ok=state_ok,
                       patient_state=state, rationale=str(d.get("rationale") or ""), parsed=bool(d))
            if rec["advance"]:
                self.stage, self.n_in_stage = "S3", 0
        else:
            d = await ask_supervisor(self.aux, _S3_SYSTEM, f"{text}\n\n请判定。", _need_bool("end"))
            rec.update(end=bool(d.get("end")), rationale=str(d.get("rationale") or ""),
                       parsed=bool(d))
            if rec["end"] or final:
                self.done = True
        if number >= self.max_sessions:
            self.done = True
        self.log.append(rec)
        return rec

    _STATE_KEYS = ("stage", "agreed_goals", "n_in_stage", "n_s2", "done")

    def export_state(self) -> Dict[str, Any]:
        """Everything a later process needs to continue this course after a finished session."""
        return {**{k: getattr(self, k) for k in self._STATE_KEYS}, "log": [dict(r) for r in self.log],
                "active_goals": self.active_goals,
                "gate_log": [dict(r) for r in self.gate_log], "s1_focus": list(self.s1_focus)}

    def restore_state(self, state: Dict[str, Any]) -> None:
        missing = [k for k in (*self._STATE_KEYS, "log") if k not in state]
        if missing or state["stage"] not in ("S1", "S2", "S3") or not isinstance(state["log"], list):
            raise ValueError(f"invalid scaffold state (missing={missing})")
        if self.dynamic_goals:
            active = state.get("active_goals")
            if not isinstance(active, dict):
                raise ValueError("missing scaffold goal snapshot")
            for key, goal in active.items():
                if (not isinstance(key, str) or not isinstance(goal, dict)
                        or not isinstance(goal.get("text"), str) or not goal["text"].strip()
                        or goal.get("stage") not in ("S1", "S2", "S3")
                        or type(goal.get("session")) is not int or goal["session"] < 1):
                    raise ValueError("invalid scaffold goal snapshot")
            if render_goals(active) != state["agreed_goals"]:
                raise ValueError("inconsistent scaffold goal snapshot")
            self.active_goals = active
        for key in self._STATE_KEYS:
            setattr(self, key, state[key])
        self.log = [dict(r) for r in state["log"]]
        self.gate_log = [dict(r) for r in state.get("gate_log") or []]
        self.s1_focus = [str(f) for f in state.get("s1_focus") or []]

    def summary(self) -> Dict[str, Any]:
        first = {s: next((r["session"] for r in self.log if r["stage"] == s), None)
                 for s in ("S1", "S2", "S3")}
        return {"stage_log": self.log, "first_session_of": first,
                "agreed_goals": self.agreed_goals, "n_sessions": len(self.log)}


def build_plan(profile: ProfileSpec, number: int, stage: str, *, final: bool,
               agreed_goals: str, s2_index: int, forced: str = "",
               focus: Sequence[str] = ()) -> SessionPlan:
    info = profile.client_info or {}
    chains = info.get("cognitive_chains") or []
    demands = str(info.get("core_demands") or "")
    goals_txt = agreed_goals or "（前面会谈没有明确商定目标，请根据之前的记录把握）"
    if stage == "S1":
        if number == 1:
            visitor = f"初次会谈：说说你的困扰和近况；你来咨询想要的是：{demands or '（见主诉）'}"
        else:
            visitor = "继续上次的话题，补充你的情况，和咨询师一起想清楚这次咨询想达到什么"
        counselor = ("评估与个案概念化阶段：建立关系，了解主诉与背景，形成对问题的理解，"
                     "和来访者协商具体的咨询目标")
        if focus:   # unmet items of the S1 gate (and the closing-session reminder)
            counselor += "\n本次会谈的重点：\n" + "\n".join(f"- {item}" for item in focus)
        procedure = "了解主诉与近况 → 评估 → 形成理解并与来访者交流 → 协商咨询目标 → 小结"
    elif stage == "S2":
        chain = chains[s2_index % len(chains)] if chains else {}
        event = str(chain.get("event") or "近期让你难受的事")
        visitor = f"最近又遇到「{event}」这类事，想和咨询师谈谈"
        counselor = f"核心干预阶段：围绕已商定的目标开展干预。已商定目标：{goals_txt}"
        procedure = "回顾上次练习与近况 → 设置议程 → 围绕目标做干预 → 布置练习 → 小结"
    else:
        visitor = "回顾这段咨询的变化，聊聊结束以后怎么办"
        counselor = ("巩固与结束阶段：回顾进展与收获，巩固有效策略，制定预防复发计划，"
                     f"处理结束议题。当初商定的目标：{goals_txt}")
        procedure = "回顾收获与变化 → 巩固策略 → 预防复发 → 处理离别情绪 → 结束"
    return SessionPlan(
        session_number=number, stage=stage, session_goals=visitor,
        counselor_goals=counselor, procedure=procedure, final=final,
        notes=f"scaffold forced={forced}" if forced else "",
    )


_REVIEW_SYSTEM = (
    "你是资深心理咨询督导。读完这次会谈，给出要带进下一次会谈的来访者侧信息。只输出 JSON："
    '{"recap": "来访者会记得的这次会谈内容，第三人称，不超过 120 字", '
    '"homework": ["咨询师布置的练习，没有就空列表"], '
    '"insight_delta": 0到3（来访者对自己问题的新理解：0 没有，1 一点，2 明显，3 很大）, '
    '"distortion_delta": -3到0（僵化想法的松动：0 没松动，-3 明显松动）, '
    '"negativity_carryover": -8到8（会谈后整体情绪负担：负数减轻，正数加重）}'
)


async def session_review(aux: AuxLLM, number: int, history: History) -> Dict[str, Any]:
    """v2_pro 来访者的会谈后慢变量（上游由咨询师 reflect 计数得到，这里由督导直接打）。"""
    def check(data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data.get("recap"), str) or not data["recap"].strip():
            raise ValueError("recap is missing")
        return data

    d = await ask_supervisor(aux, _REVIEW_SYSTEM, _dialogue([(number, history)], 20000) + "\n\n请给出。", check)
    return {"recap": str(d.get("recap") or ""), "homework": list(d.get("homework") or []),
            "insight_delta": d.get("insight_delta", 0), "distortion_delta": d.get("distortion_delta", 0),
            "negativity_carryover": d.get("negativity_carryover", 0), "parsed": bool(d)}
