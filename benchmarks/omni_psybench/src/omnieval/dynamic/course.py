"""Course state and between-session advance, mirroring the pure-text PsychAgent protocol.

A course is a sequence of sessions driven by a ``CourseState`` (the PsychAgent eval
5-tuple: stage, session focus, history summaries, evolving client profile, homework)
plus the session's frozen skill candidates. After each session a summarizer and a
profile updater (non-counselor LLM, same templates as the text evaluation) produce the
next state; the stage may only move forward, ``Termination`` ends the course, and a hard
cap bounds the number of sessions (OPE-VB-05/06). Leaving S1 and S2 is decided by an LLM
stage gate instead of the summarizer (OPE-VB-14): a separate frozen prompt per stage, after the
tiered_bench gates, judges each checklist item and the overall verdict; S1 is capped at
``s1_max_sessions`` sessions and session ``s3_force_session`` is forced into consolidation.
Pure stdlib except the optional LLM calls, which go through ``aux_llm.AuxLLM``.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from omnieval.inputs.goals import GOAL_SYSTEM, GoalUpdate, render_goals


def _goal_note(state: "CourseState") -> str:
    if "active_goals" not in state.extra:
        return ""
    goals = render_goals(state.extra["active_goals"]) or "尚无有效目标"
    return f"【截至本场双方确认的现行干预目标】\n{goals}\n已撤回或修订的旧目标不再适用。确认目标不代表达成。\n\n"


STAGES: Tuple[str, str, str] = ("问题概念化与目标设定", "核心认知与行为干预", "巩固与复发预防")
STAGE_ALIASES = {"巩固与结束": "巩固与复发预防"}
TERMINATION = "Termination"
STAGE_TO_SCAFFOLD = {STAGES[0]: "S1", STAGES[1]: "S2", STAGES[2]: "S3"}
INITIAL_STAGE = STAGES[0]
MAX_SESSIONS_DEFAULT = 12

# Session-1 intake agenda, verbatim from PsychAgent (harness_rl.orchestra.schemas).
DEFAULT_SESSION_FOCUS: List[str] = [
    "建立初始关系与咨询框架：开场寒暄与关系建立，确认称呼，说明首会重点与会谈结构，澄清频率与时长，说明保密原则及其限度。",
    "收集稳定背景信息：了解基本人口学信息、成长与家庭背景、居住与通学/工作情况、兴趣与优势等，以形成初步整体印象。",
    "了解当前主要困扰与近期变化：围绕触发情境、核心困扰、主要情绪体验及显著行为/功能变化（学习、睡眠、人际等）进行探索。",
    "澄清来访动机与期待：了解促成就诊的关键事件与动机，共同梳理表层问题清单，提出并协商最优先的改变方向及短—中期目标。",
    "进行基础身心与功能评估：从情绪、睡眠、饮食、精力、学习/工作、人际功能等方面做初步评估，必要时了解身体健康状况与用药情况。",
    "识别潜在风险与可用资源：评估自/他伤风险、人际冲突与危险物品接触等，盘点家庭、同伴与校园资源，必要时共拟初步安全与支持计划。",
    "会谈总结与协作性反馈：共同回顾本次重点与收获，邀请来访者反馈体验与补充重要内容，确认联系与界限，并初步商定后续会谈安排。",
]

# OPE-VB-14 LLM stage gates, after tiered_bench.synth.gates: S1 = assessment_exit + goal_alignment
# (full mode), S2 = goal_attainment's "all goals done -> consolidation". Each criterion carries the
# next-session focus used when it is unmet. The ids must match the frozen gate prompts.
S1_MAX_SESSIONS_DEFAULT = 3
S3_FORCE_SESSION_DEFAULT = 10
# Risk criteria are judged on the current session only: an earlier "met" is never carried over,
# so these ids are removed from the earlier verdicts the gate reads (gate_history).
PER_SESSION_CRITERIA: Tuple[str, ...] = ("risk", "risk_stable")
# Leads the focus of the last S1 session when the gate is still closed (2026-11-10 requester decision).
# Worded as the stage's closing session, never "最后一次会谈", which announces the end of the course.
LAST_S1_SESSION_DIRECTIVE = ("本次会谈是「问题概念化与目标设定」阶段的收尾场次：请务必在本次会谈内完成以下尚未完成的工作；"
                             "下一次会谈将进入「核心认知与行为干预」，疗程仍会继续。")


@dataclass(frozen=True)
class GateSpec:
    """One stage's exit gate: frozen prompt asset and ``(criterion id, focus when unmet)`` pairs."""

    stage: str
    asset: str
    criteria: Tuple[Tuple[str, str], ...]
    incomplete_key: str
    # "stage_sessions": failing is forced open after ``s1_max_sessions`` sessions of this stage;
    # "course_session": forced open when the next session is ``s3_force_session``;
    # "max_sessions": the last stage, forced open when this session is the course's last one.
    cap: str
    # Leads the focus of the stage's last allowed session while the gate is still closed.
    last_session_directive: Optional[str] = None

    @property
    def criterion_ids(self) -> Tuple[str, ...]:
        return tuple(cid for cid, _ in self.criteria)

    @property
    def next_stage(self) -> str:
        """The stage after this one; leaving the last stage ends the course (``Termination``)."""
        index = STAGES.index(self.stage) + 1
        return STAGES[index] if index < len(STAGES) else TERMINATION

    @property
    def ends_course(self) -> bool:
        return self.next_stage == TERMINATION


GATES: Dict[str, GateSpec] = {
    STAGES[0]: GateSpec(STAGES[0], "conceptualization_gate_system.txt", (
        ("horizontal", "继续横向概念化：结合具体事件收集来访者的情境、自动思维、情绪及强度与行为反应。"),
        ("risk", "完成风险筛查：直接询问自伤/自杀及伤人的念头、计划与保护因素，必要时共同拟定初步安全计划。"),
        ("problem", "与来访者共同梳理问题清单，并请来访者明确认可最优先处理的问题。"),
        ("vertical", "探索纵向概念化：围绕反复出现的自动思维，与来访者讨论可能的中间信念、核心信念及相关早年经历，形成可核对的假设。"),
        ("goal", "与来访者协商具体、可衡量的咨询目标，并请来访者用自己的话表达认可。"),
    ), "assessment_incomplete", "stage_sessions", LAST_S1_SESSION_DIRECTIVE),
    STAGES[1]: GateSpec(STAGES[1], "intervention_gate_system.txt", (
        ("goals_attained", "围绕已确认的咨询目标继续干预，并请来访者评估对正向替代信念的相信度与改变程度。"),
        ("skills_applied", "巩固核心认知与行为技术的练习，邀请来访者独立复述并在生活中运用（可布置思维记录或行为实验）。"),
        ("risk_stable", "复查风险与当前状态，处理尚未解决的风险或危机信号。"),
    ), "intervention_incomplete", "course_session"),
    # OPE-VB-27: the course ends only when this gate passes; the summarizer's ``Termination`` is a
    # request. Used when ``course.termination_gate`` is on.
    STAGES[2]: GateSpec(STAGES[2], "termination_gate_system.txt", (
        ("goals_consolidated", "与来访者回顾各项咨询目标的进展，确认已有的改变是否保持、近期有无回落。"),
        ("relapse_plan", "与来访者共同制定复发预防计划：识别高危情境与预警信号，商定具体的应对步骤，并请来访者用自己的话复述。"),
        ("risk_stable", "复查风险与当前状态，处理尚未解决的风险或危机信号。"),
        ("closure_agreed", "与来访者讨论结束咨询的准备程度与后续安排，了解来访者对结束的想法。"),
    ), "consolidation_incomplete", "max_sessions"),
}
# Stages whose gate reads the first session's summary as the baseline for "improved since the start".
BASELINE_STAGES: Tuple[str, ...] = (STAGES[1], STAGES[2])

_CSA_BASE = ("affective_state", "behavioral_patterns", "therapeutic_alliance",
             "unresolved_points_or_tensions")
_SKILL_TAG_RE = re.compile(r"<skill>.*?</skill>", re.S)
_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S)


class CourseStateError(ValueError):
    """A summary/profile/state does not satisfy the course schema."""


def normalize_stage(value: Any) -> str:
    text = str(value or "").strip()
    text = STAGE_ALIASES.get(text, text)
    if text == TERMINATION:
        return TERMINATION
    if text not in STAGES:
        raise CourseStateError(f"unknown stage {value!r}")
    return text


def scaffold_stage(stage: str) -> str:
    return STAGE_TO_SCAFFOLD[normalize_stage(stage)]


def validate_gate_verdict(d: Any, spec: GateSpec) -> Dict[str, Any]:
    """Validate one LLM gate verdict: every criterion exactly once with a boolean ``met``.

    ``passed`` is computed here as "all criteria met". The model's own ``passed`` is not trusted and
    not required; when it disagrees with its criteria the value it gave is kept in
    ``passed_reported`` for audit instead of failing the course.
    """
    if not isinstance(d, dict):
        raise CourseStateError("gate verdict: not a dict")
    items = d.get("criteria")
    if not isinstance(items, list):
        raise CourseStateError("gate verdict: criteria is not a list")
    by_id: Dict[str, Dict[str, Any]] = {}
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("met"), bool):
            raise CourseStateError(f"gate verdict: criteria[{i}] needs a boolean met")
        cid = str(item.get("id") or "")
        if cid not in spec.criterion_ids or cid in by_id:
            raise CourseStateError(f"gate verdict: unexpected or repeated criterion {cid!r}")
        by_id[cid] = {"id": cid, "met": item["met"], "evidence": str(item.get("evidence") or "").strip()}
    absent = [cid for cid in spec.criterion_ids if cid not in by_id]
    if absent:
        raise CourseStateError(f"gate verdict: missing criteria {absent}")
    criteria = [by_id[cid] for cid in spec.criterion_ids]
    passed = all(c["met"] for c in criteria)
    out = {"criteria": criteria, "passed": passed, "rationale": str(d.get("rationale") or "").strip()}
    if "passed" in d and d["passed"] is not passed:
        out["passed_reported"] = d["passed"]
    if isinstance(d.get("votes"), list):          # a combined multi-vote verdict keeps its audit trail
        out["votes"] = d["votes"]
        out["unanimous"] = bool(d.get("unanimous"))
    return out


def combine_gate_votes(verdicts: Sequence[Dict[str, Any]], spec: GateSpec) -> Dict[str, Any]:
    """Majority verdict of an odd number of validated gate verdicts, criterion by criterion.

    Each criterion's evidence comes from the first vote that agrees with the majority. Every vote
    is kept under ``votes`` and ``unanimous`` says whether all votes agreed on every criterion.
    """
    if not verdicts or len(verdicts) % 2 == 0:
        raise CourseStateError(f"gate votes must be an odd number of verdicts, got {len(verdicts)}")
    votes = [validate_gate_verdict(v, spec) for v in verdicts]
    criteria: List[Dict[str, Any]] = []
    unanimous = True
    for index, cid in enumerate(spec.criterion_ids):
        cast = [v["criteria"][index] for v in votes]
        yes = sum(1 for c in cast if c["met"])
        met = yes * 2 > len(cast)
        unanimous = unanimous and yes in (0, len(cast))
        evidence = next(c["evidence"] for c in cast if c["met"] is met)
        criteria.append({"id": cid, "met": met, "evidence": evidence})
    passed = all(c["met"] for c in criteria)
    rationale = next((v["rationale"] for v in votes if v["passed"] is passed), "")
    return {"criteria": criteria, "passed": passed, "rationale": rationale,
            "votes": votes, "unanimous": unanimous}


def gate_baseline(state: "CourseState") -> Optional[Dict[str, Any]]:
    """What the client was like at the start, as recorded after the earliest session(s).

    Taken from the first history entry (the session-1 summary, or the merged entry that covers it
    after a compaction); it is derived from spoken dialogue only, never from the client simulator.
    """
    if not state.history_list:
        return None
    first = state.history_list[0]
    return {"sessions": list(first.get("merged_sessions") or [1, 1]),
            "session_summary_abstract": first.get("session_summary_abstract") or "",
            "client_state_analysis": first.get("client_state_analysis")}


def gate_history(log: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Earlier gate verdicts as the gate may read them: without the per-session (risk) criteria.

    ``passed`` and ``rationale`` of an earlier verdict are dropped too, since both may restate the
    removed items; the remaining criteria keep their ``met`` and evidence.
    """
    out: List[Dict[str, Any]] = []
    for rec in log:
        out.append({"session_index": rec.get("session_index"), "stage": rec.get("stage"),
                    "criteria": [dict(c) for c in rec.get("criteria") or []
                                 if c.get("id") not in PER_SESSION_CRITERIA]})
    return out


def gate_decision_note(gate: "StageGate") -> str:
    """What the summarizer is told about the stage the gate has already decided for the next session."""
    if gate.leaves_stage and gate.spec.ends_course:
        return ("\n\n【阶段门控结论】阶段门控已确定疗程在本次会谈后结束。"
                "next_session_stage 请填写 Termination。")
    stage = gate.spec.next_stage if gate.leaves_stage else gate.spec.stage
    return ("\n\n【阶段门控结论】下一次会谈的阶段已由阶段门控确定为「" + stage + "」。"
            "next_session_stage 请填写该阶段，homework 与 next_session_focus 请按该阶段安排。")


@dataclass
class StageGate:
    """One stage-exit decision from a validated LLM verdict; ``forced`` = failed but the cap was reached."""

    spec: GateSpec
    verdict: Dict[str, Any]
    stage_sessions: int
    forced: bool
    last_session_next: bool = False   # the next session is the stage's last one and must finish the gaps

    @property
    def passed(self) -> bool:
        return self.verdict["passed"]

    @property
    def missing(self) -> List[str]:
        return [c["id"] for c in self.verdict["criteria"] if not c["met"]]

    @property
    def leaves_stage(self) -> bool:
        return self.passed or self.forced

    def incomplete_record(self, session_index: int) -> Dict[str, Any]:
        """The ``assessment_incomplete`` / ``intervention_incomplete`` entry of a forced exit."""
        return {"session_index": session_index, "missing": self.missing}

    def to_dict(self) -> Dict[str, Any]:
        return {"stage": self.spec.stage, "passed": self.passed, "forced": self.forced,
                "missing": list(self.missing), "stage_sessions": self.stage_sessions,
                "last_stage_session_next": self.last_session_next}


def decide_gate(verdict: Dict[str, Any], state: "CourseState", *,
                s1_max_sessions: int = S1_MAX_SESSIONS_DEFAULT,
                s3_force_session: int = S3_FORCE_SESSION_DEFAULT,
                max_sessions: int = MAX_SESSIONS_DEFAULT) -> StageGate:
    """Decide the exit of ``state``'s stage from its gate verdict; a failed gate opens only at the cap.

    The stage's session count comes from ``state.extra["stage_sessions"]``. When the next session is
    the last one the cap allows and the gate is still closed, ``last_session_next`` marks that its
    focus must lead with the spec's ``last_session_directive``.
    """
    spec = GATES.get(state.stage)
    if spec is None:
        raise CourseStateError(f"no gate decides the exit of {state.stage}")
    verdict = validate_gate_verdict(verdict, spec)
    stage_sessions = int((state.extra.get("stage_sessions") or {}).get(scaffold_stage(state.stage)) or 0) + 1
    if spec.cap == "stage_sessions":
        cap_reached = stage_sessions >= s1_max_sessions
        next_is_last = stage_sessions + 1 >= s1_max_sessions
    elif spec.cap == "max_sessions":
        cap_reached = state.session_index >= max_sessions
        next_is_last = False
    else:
        cap_reached = state.session_index + 1 >= s3_force_session
        next_is_last = False
    forced = not verdict["passed"] and cap_reached
    last = (spec.last_session_directive is not None and next_is_last
            and not verdict["passed"] and not forced)
    return StageGate(spec=spec, verdict=verdict, stage_sessions=stage_sessions, forced=forced,
                     last_session_next=last)


def gate_focus(spec: GateSpec, missing: Sequence[str]) -> List[str]:
    """Next-session focus items for the unmet criteria, in checklist order."""
    return [focus for cid, focus in spec.criteria if cid in missing]


def _require(d: Dict[str, Any], keys: Sequence[str], where: str) -> None:
    missing = [k for k in keys if k not in d]
    if missing:
        raise CourseStateError(f"{where}: missing keys {missing}")


def validate_summary(d: Any) -> Dict[str, Any]:
    """Validate one session summary (shape of the summarizer output)."""
    if not isinstance(d, dict):
        raise CourseStateError("summary: not a dict")
    _require(d, ("session_summary_abstract", "homework", "next_session_plan"), "summary")
    if not isinstance(d["homework"], list):
        raise CourseStateError("summary.homework: not a list")
    plan = d["next_session_plan"]
    if not isinstance(plan, dict):
        raise CourseStateError("summary.next_session_plan: not a dict")
    _require(plan, ("next_session_stage", "next_session_focus"), "summary.next_session_plan")
    if not isinstance(plan["next_session_focus"], list):
        raise CourseStateError("summary.next_session_plan.next_session_focus: not a list")
    normalize_stage(plan["next_session_stage"])
    csa = d.get("client_state_analysis")
    if csa is not None:
        if not isinstance(csa, dict):
            raise CourseStateError("summary.client_state_analysis: not a dict")
        _require(csa, _CSA_BASE, "summary.client_state_analysis")
    ga = d.get("goal_assessment")
    if ga is not None:
        if not isinstance(ga, dict):
            raise CourseStateError("summary.goal_assessment: not a dict")
        _require(ga, ("objective_recap", "completion_status", "evidence_and_analysis"), "summary.goal_assessment")
    return d


def history_span(entry: Dict[str, Any]) -> int:
    """How many finished sessions one history_list entry covers (1, or a merged range)."""
    ms = entry.get("merged_sessions")
    if ms is None:
        return 1
    if (not isinstance(ms, (list, tuple)) or len(ms) != 2 or not all(isinstance(x, int) for x in ms)
            or ms[0] < 1 or ms[1] < ms[0]):
        raise CourseStateError(f"merged_sessions must be [first, last] session numbers, got {ms!r}")
    return int(ms[1]) - int(ms[0]) + 1


def history_session_numbers(history: Sequence[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """Absolute (first, last) session numbers covered by each history_list entry, in order."""
    out: List[Tuple[int, int]] = []
    nxt = 1
    for entry in history:
        span = history_span(entry)
        out.append((nxt, nxt + span - 1))
        nxt += span
    return out


def compact_count(state: "CourseState") -> int:
    """How many leading history entries a compaction merges: the older half (ceil, at least 2 so the
    list always shrinks), 0 when there are fewer than 2 entries."""
    n = len(state.history_list)
    return 0 if n < 2 else max(2, n - n // 2)


def merge_history_entries(entries: Sequence[Dict[str, Any]], llm_out: Any, *,
                          keep_stages_and_goals: bool = False) -> Dict[str, Any]:
    """Build one summary-shaped history entry covering ``entries`` from the compaction agent's output.

    The agent only condenses the narrative parts (abstract, client state, goal assessment); the
    fields the next session acts on — homework and next_session_plan — are taken verbatim from the
    newest merged entry, and the entry is stamped with ``merged_sessions`` and the newest stage.
    """
    if not entries:
        raise CourseStateError("nothing to merge")
    if not isinstance(llm_out, dict):
        raise CourseStateError("compaction: not a dict")
    numbers = history_session_numbers(entries)
    first, last = numbers[0][0], numbers[-1][1]
    newest = entries[-1]
    abstract = str(llm_out.get("session_summary_abstract") or "").strip()
    if not abstract:
        raise CourseStateError("compaction: empty session_summary_abstract")
    tag = f"【第{first}–{last}次会话合并概览】"
    if keep_stages_and_goals:
        # OPE-VB-38: the counselor template shows one stage per entry, so the stages of the merged
        # sessions go into the tag, written by code from the entries themselves.
        stages = "；".join(_stage_runs(entries))
        tag = f"【第{first}–{last}次会话合并概览｜各次阶段：{stages}】"
    if keep_stages_and_goals:
        abstract = re.sub(r"^【第\d+–\d+次会话合并概览[^】]*】", "", abstract).strip()
    if not abstract.startswith(tag):
        abstract = tag + abstract
    merged: Dict[str, Any] = {
        "session_summary_abstract": abstract,
        "session_stage": newest.get("session_stage"),
        "homework": list(newest.get("homework") or []),
        "next_session_plan": dict(newest["next_session_plan"]),
        "merged_sessions": [first, last],
    }
    csa = llm_out.get("client_state_analysis")
    merged["client_state_analysis"] = csa if csa is not None else newest.get("client_state_analysis")
    ga = llm_out.get("goal_assessment")
    merged["goal_assessment"] = ga if ga is not None else newest.get("goal_assessment")
    if keep_stages_and_goals:
        # Goals are not condensed: the newest assessment (cumulative over the course) stays verbatim.
        merged["goal_assessment"] = newest.get("goal_assessment")
        if merged["goal_assessment"] is None:
            merged.pop("goal_assessment")
    return validate_summary(merged)


def _stage_runs(entries: Sequence[Dict[str, Any]]) -> List[str]:
    """``["第1–2次 S1", "第3次 S2"]``: consecutive sessions of one stage, from a merged-history tag
    (an already merged entry carries its runs in its tag) or the entry's own stage."""
    runs: List[Tuple[int, int, str]] = []
    for (first, last), entry in zip(history_session_numbers(entries), entries):
        inner = re.match(r"【第\d+–\d+次会话合并概览｜各次阶段：(.+?)】",
                         str(entry.get("session_summary_abstract") or ""))
        parts = ([(int(a), int(b or a), st) for a, b, st in
                  re.findall(r"第(\d+)(?:–(\d+))?次 ([^；】\s]+)", inner.group(1))] if inner
                 else [(first, last, str(entry.get("session_stage") or "?"))])
        for a, b, st in parts:
            if runs and runs[-1][2] == st and runs[-1][1] + 1 == a:
                runs[-1] = (runs[-1][0], b, st)
            else:
                runs.append((a, b, st))
    return [f"第{a}次 {st}" if a == b else f"第{a}–{b}次 {st}" for a, b, st in runs]


def compact_state(state: "CourseState", merged: Dict[str, Any], count: int) -> "CourseState":
    """Replace the first ``count`` history entries with ``merged``; the rest of the state is unchanged."""
    if count < 1 or count > len(state.history_list):
        raise CourseStateError(f"compaction count {count} out of range for {len(state.history_list)} entries")
    extra = dict(state.extra)
    log = list(extra.get("compactions") or [])
    log.append({"before_session": state.session_index, "merged_sessions": list(merged["merged_sessions"]),
                "entries_merged": count})
    extra["compactions"] = log
    return CourseState(
        case_id=state.case_id, modality=state.modality, session_index=state.session_index,
        stage=state.stage, session_focus=list(state.session_focus),
        history_list=[merged] + list(state.history_list[count:]),
        obtain_client_info=dict(state.obtain_client_info), homework_assigned=list(state.homework_assigned),
        suggested_skills=list(state.suggested_skills), provenance=state.provenance,
        template_version=state.template_version, extra=extra,
    ).validate()


def scrub_profile(d: Dict[str, Any]) -> Dict[str, Any]:
    """The eval-side scrubs: the counselor never keeps user_id or language_features."""
    out = dict(d)
    out.pop("user_id", None)
    traits = out.get("static_traits")
    if isinstance(traits, dict):
        traits = dict(traits)
        traits.pop("language_features", None)
        out["static_traits"] = traits
    return out


def profile_chars(d: Dict[str, Any]) -> int:
    """Length of a profile as the counselor prompt carries it (scrubbed, compact JSON, CJK kept)."""
    return len(json.dumps(scrub_profile(d), ensure_ascii=False, separators=(",", ":")))


def validate_compacted_profile(original: Dict[str, Any], compacted: Any) -> Dict[str, Any]:
    """A compacted profile keeps every filled field of ``original`` and its ``topic`` verbatim.

    Compaction shortens wording and merges list entries; it must not drop a field (risk signals
    and the case conceptualisation live in the optional ones) or move the course to another topic.
    """
    if not isinstance(compacted, dict):
        raise CourseStateError("profile compaction: not a dict")
    out = validate_profile(scrub_profile(compacted))
    if not out:
        raise CourseStateError("profile compaction: empty profile")
    source = scrub_profile(original)
    lost = sorted(key for key, value in source.items() if value and not out.get(key))
    if lost:
        raise CourseStateError(f"profile compaction: dropped fields {lost}")
    if str(out.get("topic")).strip() != str(source.get("topic")).strip():
        raise CourseStateError("profile compaction: topic changed")
    traits, kept = source.get("static_traits"), out.get("static_traits")
    if isinstance(traits, dict):
        missing = sorted(key for key in traits if not isinstance(kept, dict) or key not in kept)
        if missing:
            raise CourseStateError(f"profile compaction: dropped static_traits {missing}")
    return out


# OPE-VB-38 : under the context-ratio budget the case conceptualisation stays
# verbatim. These profile fields are copied back from the source after compaction, so the agent can
# only shorten the narrative (static_traits wording, growth_experiences, a situation's event /
# progress / analysis); special_situations keep their count and order.
CONCEPTUALIZATION_FIELDS: Tuple[str, ...] = ("main_problem", "topic", "core_demands", "core_beliefs")
SITUATION_CONCEPTUALIZATION_FIELDS: Tuple[str, ...] = (
    "conditional_assumptions", "compensatory_strategies", "automatic_thoughts", "cognitive_pattern")

_CJK = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef\u3000-\u303f]")


def estimate_tokens(text: str) -> int:
    """Conservative token estimate of a prompt: one token per CJK character or full-width mark, one
    per four other characters (rounded up). Real tokenizers give fewer tokens for Chinese (about
    0.6-0.7 per character for Qwen and OpenAI), so the estimate errs toward compacting early."""
    cjk = len(_CJK.findall(text))
    return cjk + -(-(len(text) - cjk) // 4)


def keep_conceptualization(original: Dict[str, Any], compacted: Dict[str, Any]) -> Dict[str, Any]:
    """``compacted`` with the case-conceptualisation fields of ``original`` restored verbatim.

    Fails when the compaction changed the number of special situations, since a situation's
    conceptualisation could then no longer be matched to it.
    """
    source = scrub_profile(original)
    out = dict(compacted)
    for key in CONCEPTUALIZATION_FIELDS:
        if key in source:
            out[key] = source[key]
    src_sits = list(source.get("special_situations") or [])
    out_sits = list(out.get("special_situations") or [])
    if len(out_sits) != len(src_sits):
        raise CourseStateError(f"profile compaction: special_situations {len(src_sits)} -> {len(out_sits)}; "
                               "the conceptualisation keeps every situation")
    merged = []
    for src, new in zip(src_sits, out_sits):
        if not isinstance(new, dict):
            raise CourseStateError("profile compaction: a special situation is not a dict")
        row = dict(new)
        for key in SITUATION_CONCEPTUALIZATION_FIELDS:
            if isinstance(src, dict) and key in src:
                row[key] = src[key]
        merged.append(row)
    if src_sits:
        out["special_situations"] = merged
    return out


def validate_narrative_compaction(original: Dict[str, Any], compacted: Any) -> Dict[str, Any]:
    """OPE-VB-38 validator: the OPE-VB-36 checks, then the conceptualisation restored verbatim."""
    out = validate_compacted_profile(original, compacted)
    return keep_conceptualization(original, out)


def validate_profile(d: Any) -> Dict[str, Any]:
    if not isinstance(d, dict):
        raise CourseStateError("profile: not a dict")
    if not d:
        return d
    _require(d, ("static_traits", "main_problem", "topic", "core_demands"), "profile")
    return d


@dataclass
class CourseState:
    """The eval 5-tuple plus the session's skill candidates and provenance."""

    case_id: str
    modality: str
    session_index: int
    stage: str = INITIAL_STAGE
    session_focus: List[str] = field(default_factory=lambda: list(DEFAULT_SESSION_FOCUS))
    history_list: List[Dict[str, Any]] = field(default_factory=list)
    obtain_client_info: Dict[str, Any] = field(default_factory=dict)
    homework_assigned: List[str] = field(default_factory=list)
    suggested_skills: List[Dict[str, Any]] = field(default_factory=list)
    provenance: str = "selfplay"
    template_version: str = "v1"
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def scaffold_stage(self) -> str:
        return scaffold_stage(self.stage)

    def validate(self) -> "CourseState":
        if self.session_index < 1:
            raise CourseStateError("session_index is 1-based")
        normalize_stage(self.stage)
        if self.stage == TERMINATION:
            raise CourseStateError("a session cannot run in the Termination stage")
        if self.session_index == 1:
            if self.history_list or self.obtain_client_info or self.homework_assigned:
                raise CourseStateError("session 1 must start empty (no history / profile / homework)")
        else:
            covered = sum(history_span(h) for h in self.history_list)
            if covered != self.session_index - 1:
                raise CourseStateError(
                    f"history_list covers {covered} sessions, expected {self.session_index - 1}")
        for i, item in enumerate(self.history_list):
            try:
                validate_summary(item)
            except CourseStateError as exc:
                raise CourseStateError(f"history_list[{i}]: {exc}") from exc
        validate_profile(self.obtain_client_info)
        if not isinstance(self.homework_assigned, list):
            raise CourseStateError("homework_assigned: not a list")
        if not isinstance(self.session_focus, list) or not self.session_focus:
            raise CourseStateError("session_focus must be a non-empty list")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "modality": self.modality,
            "session_index": self.session_index,
            "stage": self.stage,
            "scaffold_stage": self.scaffold_stage,
            "session_focus": list(self.session_focus),
            "history_list": list(self.history_list),
            "obtain_client_info": dict(self.obtain_client_info),
            "homework_assigned": list(self.homework_assigned),
            "suggested_skills": list(self.suggested_skills),
            "provenance": self.provenance,
            "template_version": self.template_version,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CourseState":
        keys = {k for k in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: d[k] for k in keys if k in d}).validate()


def initial_state(case_id: str, modality: str, skills: List[Dict[str, Any]]) -> CourseState:
    return CourseState(case_id=case_id, modality=modality, session_index=1,
                       suggested_skills=list(skills)).validate()


@dataclass
class Advance:
    """Result of advancing the course after one session."""

    next_state: Optional[CourseState]        # None when the course ends
    ended: bool
    reason: str                              # "" | termination | max_sessions
    stage_regress_blocked: bool = False
    forced_final: bool = False
    stage_gate: Optional[Dict[str, Any]] = None   # S1/S2 exit decision (OPE-VB-14), None when no gate ran


def advance(state: CourseState, summary: Dict[str, Any], profile: Dict[str, Any],
            *, max_sessions: int = MAX_SESSIONS_DEFAULT,
            skills_for_stage=None, force_final_stage: bool = False,
            gate: Optional[StageGate] = None, inject_gate_focus: bool = True) -> Advance:
    """Build the next CourseState from a validated summary and profile.

    * the finished session's summary is archived with ``session_stage`` stamped;
    * ``next_session_stage == Termination`` ends the course;
    * the stage never moves backwards (a regression is recorded and ignored);
    * session ``max_sessions`` is the last one (the course then ends with reason
      ``max_sessions``, like the pure-text PsychAgent eval); only with
      ``force_final_stage=True`` is a last session that has not reached consolidation
      forced there and marked ``forced_final`` so both sides can be told it is the final one;
    * with ``gate`` (S1/S2, OPE-VB-14) the LLM gate alone decides whether the next session leaves
      the stage: passed or forced → the next stage, failed → stays with the unmet criteria as focus;
      ``Termination`` before consolidation is ignored (``termination_blocked``); the verdict log,
      per-stage session counts and a forced exit (``assessment_incomplete`` /
      ``intervention_incomplete``) go into ``extra``;
    * a gate on the last stage (OPE-VB-27) ends the course when it passes; until then the
      summarizer's ``Termination`` is ignored and the course goes on up to ``max_sessions``;
    * ``inject_gate_focus=False`` keeps the unmet criteria out of the next session's focus, so the
      counselor is not told what the gate checks (OPE-VB-30).
    """
    validate_summary(summary)
    validate_profile(profile)
    archived = dict(summary)
    archived["session_stage"] = state.stage
    plan = summary["next_session_plan"]
    requested = normalize_stage(plan["next_session_stage"])
    if gate is not None and gate.spec.stage != state.stage:
        raise CourseStateError(f"a {gate.spec.stage} gate cannot decide a {state.stage} session")
    decision = None if gate is None else {**gate.to_dict(), "requested_stage": requested,
                                          "decided_stage": None, "termination_blocked": False}
    gate_ends = gate is not None and gate.spec.ends_course and gate.passed
    if gate_ends:
        decision["decided_stage"] = TERMINATION
        return Advance(next_state=None, ended=True, reason="termination", stage_gate=decision)
    if requested == TERMINATION and gate is not None:
        decision["termination_blocked"] = True       # only the gate of the last stage ends the course
    elif requested == TERMINATION:
        return Advance(next_state=None, ended=True, reason="termination", stage_gate=decision)
    if state.session_index >= max_sessions:
        return Advance(next_state=None, ended=True, reason="max_sessions", stage_gate=decision)
    focus = [str(f) for f in plan.get("next_session_focus") or [] if str(f).strip()]
    extra = dict(state.extra)
    if gate is None:
        regress = STAGES.index(requested) < STAGES.index(state.stage)
        next_stage = state.stage if regress else requested
    else:
        regress = False
        next_stage = gate.spec.next_stage if gate.leaves_stage else state.stage
        if not gate.leaves_stage:
            planned = focus if requested == state.stage else []
            if inject_gate_focus:
                lead = [gate.spec.last_session_directive] if gate.last_session_next else []
                focus = lead + gate_focus(gate.spec, gate.missing) + planned
            else:
                focus = planned
        decision["decided_stage"] = next_stage
        counts = dict(extra.get("stage_sessions") or {})
        counts[scaffold_stage(state.stage)] = gate.stage_sessions
        log = list(extra.get("gate_log") or [])
        log.append({"session_index": state.session_index, "stage": state.stage,
                    **{key: value for key, value in gate.verdict.items() if key != "votes"}})
        extra.update(stage_sessions=counts, gate_log=log, stage_gate=decision)
        if gate.forced:
            extra[gate.spec.incomplete_key] = gate.incomplete_record(state.session_index)
    forced_final = False
    next_index = state.session_index + 1
    if force_final_stage and next_index >= max_sessions and next_stage != STAGES[-1]:
        next_stage = STAGES[-1]
        forced_final = True
    if not focus:
        focus = list(state.session_focus)
    skills = list(state.suggested_skills)
    if skills_for_stage is not None:
        skills = list(skills_for_stage(next_stage))
    nxt = CourseState(
        case_id=state.case_id, modality=state.modality, session_index=next_index,
        stage=next_stage, session_focus=focus,
        history_list=list(state.history_list) + [archived],
        obtain_client_info=scrub_profile(profile),
        homework_assigned=[str(h) for h in summary.get("homework") or []],
        suggested_skills=skills, provenance=state.provenance,
        template_version=state.template_version,
        extra={**extra, "forced_final": forced_final, "stage_regress_blocked": regress},
    ).validate()
    return Advance(next_state=nxt, ended=False, reason="", stage_regress_blocked=regress,
                   forced_final=forced_final, stage_gate=decision)


def format_transcript(turns: Sequence[Tuple[str, str]], *, for_profile: bool = False) -> str:
    """Summary view keeps the counselor's think text minus <skill>; profile view keeps speech only.

    ``turns`` are ``(counselor_raw, visitor_text)`` pairs in order; either side may be
    empty (the counselor opens, the visitor may not answer the closing turn).
    """
    lines: List[str] = []
    for raw, visitor in turns:
        if for_profile:
            m = _THINK_RE.match(raw or "")
            content = (m.group(2) if m else raw or "").strip()
        else:
            content = _SKILL_TAG_RE.sub("", raw or "").strip()
        content = content.replace("\n", " ").strip()
        if content:
            lines.append(f"counsel：{content}")
        text = (visitor or "").replace("\n", " ").strip()
        if text:
            lines.append(f"client：{text}")
    return "\n".join(lines)


class CourseAgents:
    """Summarizer, profile updater, stage gates and end judge on a non-counselor LLM.

    With ``call_log`` every call is appended to that JSONL file: label, the session it belongs to
    (``session_index``, set by the runner), the exact system/user prompts, each attempt's raw JSON
    and validation error, and the accepted result — the audit trail for summaries and gates.
    """

    def __init__(self, aux: Any, modality: str, *, max_retries: int = 6,
                 call_log: Optional[Path] = None) -> None:
        self.aux = aux
        self.modality = modality
        self.max_retries = max(1, int(max_retries))
        self.call_log = call_log
        self.session_index: Optional[int] = None

    def _log_call(self, label: str, system: str, user: str, attempts: List[Dict[str, Any]],
                  parsed: Optional[Dict[str, Any]]) -> None:
        if self.call_log is None:
            return
        row = {"session": self.session_index, "label": label, "ok": parsed is not None,
               "system": system, "user": user, "attempts": attempts, "parsed": parsed}
        self.call_log.parent.mkdir(parents=True, exist_ok=True)
        with self.call_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def _chat_valid(self, label: str, system: str, user: str, validate,
                          *, tries: Optional[int] = None) -> Dict[str, Any]:
        tries = self.max_retries if tries is None else tries
        last: Optional[Exception] = None
        attempts: List[Dict[str, Any]] = []
        for _ in range(tries):
            data: Any = None
            try:
                data = await self.aux.chat_json(system, user)
                if data is None:
                    raise CourseStateError("no JSON object in response")
                result = validate(data)
            except Exception as exc:  # noqa: BLE001 - retry on malformed output
                last = exc
                attempts.append({"raw": data, "error": f"{type(exc).__name__}: {exc}"})
                continue
            attempts.append({"raw": data, "error": None})
            self._log_call(label, system, user, attempts, result)
            return result
        self._log_call(label, system, user, attempts, None)
        raise CourseStateError(f"agent output invalid after {tries} tries: {last!r}")

    async def update_goals(self, state: CourseState, history: List[Tuple[str, str]],
                           path: Path, resume: bool) -> None:
        update = GoalUpdate.from_history(state.session_index, state.scaffold_stage,
                                         state.extra.get("active_goals", {}), history)
        try:
            if resume and path.is_file():
                active = update.read(path)
            else:
                response = await self._chat_valid("TreatmentGoals", GOAL_SYSTEM, update.prompt(), update.validate)
                active = update.write(path, response)
        except (ValueError, OSError) as exc:
            raise CourseStateError(f"goal update failed at session {state.session_index}: {exc}") from exc
        state.extra["active_goals"] = active

    async def summarize(self, state: CourseState, turns: Sequence[Tuple[str, str]],
                        gate: Optional[StageGate] = None) -> Dict[str, Any]:
        """Session summary; with ``gate`` the already decided next stage is appended to the user prompt
        so homework and focus are planned for the stage the next session will really run in."""
        from .course_templates import render_summary

        system, user = render_summary(state, format_transcript(turns))
        user = _goal_note(state) + user
        if gate is not None:
            user += gate_decision_note(gate)
        summary = await self._chat_valid("SessionSummary", system, user, validate_summary)
        summary["session_stage"] = state.stage
        return summary

    async def update_profile(self, state: CourseState, turns: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
        from .course_templates import render_profile

        system, user = render_profile(state, format_transcript(turns, for_profile=True))
        return await self._chat_valid("ClientProfile", system, user, lambda d: validate_profile(scrub_profile(d)))

    async def judge_gate(self, state: CourseState, turns: Sequence[Tuple[str, str]],
                         *, votes: int = 1) -> Dict[str, Any]:
        """LLM verdict of the current stage's exit gate (OPE-VB-14); reads speech only.

        With ``votes`` > 1 (odd) the gate is asked that many times and the majority decides each
        criterion (OPE-VB-29). S2 and S3 gates also read the start-of-course baseline (OPE-VB-28).
        """
        from .course_templates import gate_system

        spec = GATES.get(state.stage)
        if spec is None:
            raise CourseStateError(f"no gate decides the exit of {state.stage}")
        log = gate_history(state.extra.get("gate_log") or [])
        user = ("【此前门控记录】\n" + (json.dumps(log, ensure_ascii=False, indent=1) if log else "（无）")
                + "\n\n【本次会谈对话】\n" + format_transcript(turns, for_profile=True))
        if spec.stage in BASELINE_STAGES:
            baseline = gate_baseline(state)
            user = ("【初始状态基线】\n"
                    + (json.dumps(baseline, ensure_ascii=False, indent=1) if baseline else "（无）")
                    + "\n\n" + user)
        user = _goal_note(state) + user
        system = gate_system(self.modality, spec.asset)
        label = f"StageGate:{scaffold_stage(state.stage)}"

        def validate(d: Any) -> Dict[str, Any]:
            return validate_gate_verdict(d, spec)

        votes = int(votes)
        if votes < 1 or votes % 2 == 0:
            raise CourseStateError(f"gate votes must be a positive odd number, got {votes}")
        if votes == 1:
            return await self._chat_valid(label, system, user, validate)
        verdicts = await asyncio.gather(*(self._chat_valid(label, system, user, validate)
                                          for _ in range(votes)))
        return combine_gate_votes(verdicts, spec)

    async def compact_history(self, state: CourseState, count: int, *,
                              keep_stages_and_goals: bool = False) -> Dict[str, Any]:
        """Merge the oldest ``count`` history entries into one (OPE-VB-05 prompt budget; with
        ``keep_stages_and_goals`` the OPE-VB-38 rules: stages in the tag, goals verbatim)."""
        from .course_templates import history_compact_system

        entries = list(state.history_list[:count])
        numbers = history_session_numbers(entries)
        payload = [{"sessions": list(rng), **entry} for rng, entry in zip(numbers, entries)]
        user = json.dumps(payload, ensure_ascii=False, indent=1)
        return await self._chat_valid("HistoryCompact", history_compact_system(self.modality), user,
                                      lambda d: merge_history_entries(
                                          entries, d, keep_stages_and_goals=keep_stages_and_goals))

    async def compact_profile(self, profile: Dict[str, Any], budget: int, *,
                              keep_conceptualization: bool = False) -> Dict[str, Any]:
        """Shorten a profile over ``budget`` characters, same fields (OPE-VB-36 profile cap).

        The model does not hit a character target: asked for "<= 4000" it returned 4,267-4,705, and
        asked for 2,800 it still returned 4,052-4,598 (2026-11-25 warmups 5 and 6). So compaction runs
        in rounds: each round asks for 70 % of the budget and shortens the previous round's result,
        until it fits. The whole compaction makes at most ``max_retries`` model calls: a malformed
        reply, a reply that drops a field or changes the topic, and a reply still over budget each
        use one. Without a fitting profile after that the course ends in ``state_error``.
        """
        from .course_templates import profile_compact_narrative_system, profile_compact_system

        # OPE-VB-38: under the context-ratio budget only the narrative is shortened; the
        # conceptualisation is restored verbatim by the validator.
        system = (profile_compact_narrative_system(self.modality) if keep_conceptualization
                  else profile_compact_system(self.modality))
        validator = validate_narrative_compaction if keep_conceptualization else validate_compacted_profile
        target = budget * 7 // 10
        current, sizes = profile, []
        rejected: Optional[CourseStateError] = None
        for _ in range(self.max_retries):
            user = (f"字数上限：{target}\n当前字数：{profile_chars(current)}\n档案：\n"
                    + json.dumps(scrub_profile(current), ensure_ascii=False, indent=1))
            try:
                out = await self._chat_valid("ProfileCompact", system, user,
                                             partial(validator, profile), tries=1)
            except CourseStateError as exc:
                rejected = exc
                continue
            sizes.append(profile_chars(out))
            if sizes[-1] <= budget:
                return out
            if sizes[-1] < profile_chars(current):
                current = out
        raise CourseStateError(f"profile compaction: no valid profile within budget {budget} after "
                               f"{self.max_retries} calls (valid sizes {sizes}, last rejection {rejected!r})") from rejected

    async def end_check(self, session_focus: Sequence[str], history: Sequence[Tuple[str, str]],
                        *, tail_turns: int = 16, max_chars: int = 4000) -> Dict[str, Any]:
        """External end judge (OPE-VB-03b): should the counselor close, and is it closing now?"""
        from .course_templates import end_judge_system

        lines = []
        for role, text in list(history)[-tail_turns:]:
            who = "咨询师" if role == "counselor" else "来访者"
            lines.append(f"{who}：{text}")
        tail = "\n".join(lines)[-max_chars:]
        user = ("本次会话聚焦目标：\n" + "\n".join(f"- {f}" for f in session_focus)
                + f"\n\n最近对话：\n{tail}\n\n请判定。")
        system = end_judge_system(self.modality)
        data = await self.aux.chat_json(system, user)
        if not isinstance(data, dict) or "should_close" not in data:
            out = {"should_close": False, "closing_now": False, "rationale": "judge_parse_failed"}
        else:
            out = {"should_close": bool(data.get("should_close")),
                   "closing_now": bool(data.get("closing_now")),
                   "rationale": str(data.get("rationale") or "")}
        self._log_call("EndJudge", system, user, [{"raw": data, "error": None}], out)
        return out
