"""session/course 循环 + 疗效涌现 + 三契约落盘(轨A 生产者)。

疗效涌现(§6.4:轨A 轨迹不注入,由真实咨询事件驱动):
severity 每 session 下降 = 基线 0.08 + 技术完成 0.25 + 作业回顾 0.15
+ 目标新达成一致 0.20(封顶 0.55,带 ±0.06 播种噪声,下限 1.0)。
T1 无技术/无作业/无目标 → 只有基线,轨迹自然平缓;T3 全量 → 明显改善。
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple

from ..contracts import Ledger, Transcript, Turn
from ..llm import CompleteFn
from .counselor import counselor_turn, reflect
from .gates import (assessment_exit, consolidation_exit, goal_alignment,
                    goal_attainment)
from .patient import patient_turn
from .personas import Persona
from .profiles import PROFILES
from .state import CourseState, Goal

_TOKEN_RE = re.compile(r"[^一-鿿A-Za-z0-9]+")

PHASE_STAGE = {"ASSESSMENT": "goal_confirm", "GOAL_AGENDA": "goal_confirm",
               "INTERVENTION": "working", "CONSOLIDATION_TERMINATION": "closing"}


def _detect_l2_disclosure(persona: Persona, state: CourseState,
                          patient_texts: List[str]) -> None:
    blob = "".join(patient_texts)
    for p in persona.l2_points:
        if p.key in state.disclosed_l2:
            continue
        tokens = [t for t in _TOKEN_RE.split(p.content) if len(t) >= 4]
        if tokens and sum(1 for t in tokens if t in blob) >= max(1, len(tokens) // 4):
            state.disclosed_l2.append(p.key)


def _maybe_transition(state: CourseState, mode: str) -> None:
    """评估/目标阶段允许会中转段(§3.6:阶段边界可落在 session 中间)。"""
    if state.phase == "ASSESSMENT" and assessment_exit(state, mode):
        state.phase = "GOAL_AGENDA"
        state.phase_history.append({"session_index": state.session_index,
                                    "phase": "目标与议程", "plan": "评估门控通过,转入目标制定"})
    elif state.phase == "GOAL_AGENDA" and goal_alignment(state, mode):
        state.phase = "INTERVENTION"
        state.phase_history.append({"session_index": state.session_index,
                                    "phase": "分阶段干预", "plan": "目标对齐门控通过,开始干预"})


def _severity_update(state: CourseState, rng: random.Random) -> None:
    sess_events = {e["type"] for e in state.events
                   if e.get("session") == state.session_index}
    delta = 0.08
    if "technique_completed" in sess_events:
        delta += 0.25
    if "homework_reviewed" in sess_events:
        delta += 0.15
    if any(g.agreed_by_client for g in state.goals) and not any(
            e["type"] == "goal_agreed_credit" for e in state.events):
        delta += 0.20
        state.events.append({"type": "goal_agreed_credit",
                             "session": state.session_index})
    delta = min(delta, 0.55) + rng.uniform(-0.06, 0.06)
    state.severity = max(1.0, state.severity - delta)
    state.severity_series.append(round(state.severity, 2))


async def run_session(
    persona: Persona, state: CourseState,
    warm: CompleteFn, cold: CompleteFn, rng: random.Random,
) -> Transcript:
    prof = PROFILES[state.tier]
    mode = prof["gate_mode"]
    state.session_index += 1
    exchanges = prof["exchanges_per_session"]
    history: List[Tuple[str, str]] = []
    patient_texts: List[str] = []
    turn_phases: List[str] = []

    for k in range(exchanges):
        c = await counselor_turn(state, history, warm, remaining=exchanges - k)
        history.append(("counselor", c))
        turn_phases.append(state.phase)
        p = await patient_turn(persona, state, history, warm)
        history.append(("client", p))
        turn_phases.append(state.phase)
        patient_texts.append(p)
        if k % 3 == 2:  # 每 3 个来回 reflect + 会中转段判定
            await reflect(state, history[-6:], cold)
            _detect_l2_disclosure(persona, state, patient_texts[-3:])
            if state.phase in ("ASSESSMENT", "GOAL_AGENDA"):
                _maybe_transition(state, mode)

    await reflect(state, history[-4:], cold)
    _detect_l2_disclosure(persona, state, patient_texts)
    state.trust = min(4, state.trust + (2 if state.tier == "T3"
                                        and state.session_index == 1 else 1))

    g = state.active_goal()
    if state.phase == "INTERVENTION" and g is not None:
        g.sessions_worked += 1
    _severity_update(state, rng)

    # session 末的阶段门控
    if state.phase in ("ASSESSMENT", "GOAL_AGENDA"):
        _maybe_transition(state, mode)
    elif state.phase == "INTERVENTION":
        decision, gids = goal_attainment(state, mode)
        if decision == "revise":
            for gid in gids:
                old = next(x for x in state.goals if x.goal_id == gid)
                old.status = "revised"
                state.events.append({"type": "goal_revision", "session": state.session_index,
                                     "goal_id": gid, "reason": "连续无进展,拆小目标"})
            state.phase = "GOAL_AGENDA"   # 修订目标须重过对齐门(§3.6)
            state.phase_history.append({"session_index": state.session_index,
                                        "phase": "目标与议程", "plan": "目标修订回路:重新协商"})
        elif decision == "all_done":
            state.phase = "CONSOLIDATION_TERMINATION"
            state.phase_history.append({"session_index": state.session_index,
                                        "phase": "巩固与结束", "plan": "目标处理完毕,转巩固"})

    turns = [Turn(i, role, content, {"phase": turn_phases[i]})
             for i, (role, content) in enumerate(history)]
    t = Transcript(
        sample_id=f"A-{persona.persona_id}-{state.tier}-s{state.session_index:02d}",
        case_id=f"synthA-{persona.persona_id}", cohort=persona.cohort,
        track="ablation", tier=state.tier, session_index=state.session_index,
        n_sessions=0, turns=turns, stage_hint=PHASE_STAGE[state.phase],
        gen={"engine": "synth-v1", "gate_mode": mode})
    return t


async def run_course(
    persona: Persona, tier: str, warm: CompleteFn, cold: CompleteFn, *, seed: int = 0,
) -> Tuple[List[Transcript], List[Ledger], CourseState]:
    prof = PROFILES[tier]
    mode = prof["gate_mode"]
    rng = random.Random(seed)
    state = CourseState(persona_id=persona.persona_id, tier=tier,
                        severity=persona.initial_severity)
    state.phase_history.append({"session_index": 1, "phase": "评估与概念化",
                                "plan": "初始评估"})
    transcripts: List[Transcript] = []
    for _ in range(prof["max_sessions"]):
        t = await run_session(persona, state, warm, cold, rng)
        transcripts.append(t)
        if state.phase == "CONSOLIDATION_TERMINATION":
            if consolidation_exit(state, mode):   # 会谈次数由门控自然决定(上限统一 12)
                break
        # 上限将至仍未进入结束阶段 → 强制转巩固,保证疗程有收尾 session
        if (state.session_index == prof["max_sessions"] - 1
                and state.phase != "CONSOLIDATION_TERMINATION"):
            state.phase = "CONSOLIDATION_TERMINATION"
            state.phase_history.append({"session_index": state.session_index + 1,
                                        "phase": "巩固与结束",
                                        "plan": "session 上限将至,进入结束"})
    for t in transcripts:
        t.n_sessions = len(transcripts)
    ledgers = []
    for t in transcripts:
        ledgers.append(Ledger(
            sample_id=t.sample_id, case_id=t.case_id, cohort=t.cohort,
            track="ablation", tier=tier, session_index=t.session_index,
            ablation={"competence_profile": tier, "gate_mode": mode,
                      "profile": {k: v for k, v in prof.items()
                                  if k not in ("style",)}},
            trajectory={"severity_series": state.severity_series,
                        "initial": persona.initial_severity},
            gen={"engine": "synth-v1", "seed": seed,
                 "gates": [g for g in state.gate_trace
                           if g["session"] == t.session_index],
                 "events": [e for e in state.events
                            if e.get("session") == t.session_index]}))
    return transcripts, ledgers, state


def main() -> None:  # pragma: no cover - 编排薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    from ..contracts import write_json, write_transcripts
    from ..llm import make_complete_fn
    from .personas import PERSONAS

    ap = argparse.ArgumentParser(description="轨A-lite:双 Agent 三档正向合成")
    ap.add_argument("--personas", required=True, help="逗号分隔 persona_id")
    ap.add_argument("--tiers", default="T3,T2,T1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=2,
                    help="疗程级并发(course 内 session 必须串行:共享状态与 rng 流)")
    args = ap.parse_args()

    warm = make_complete_fn(args.model, temperature=0.8)
    cold = make_complete_fn(args.model, temperature=0.2)
    out = Path(args.out_dir)
    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def run():
        jobs = [(pid.strip(), tier.strip())
                for pid in args.personas.split(",")
                for tier in args.tiers.split(",")]

        async def one(pid: str, tier: str):
            try:
                await _one(pid, tier)
            except Exception as exc:  # noqa: BLE001 - 疗程级故障隔离,不拉垮整批
                import traceback
                print(f"{pid} {tier} FAILED: {exc!r}", flush=True)
                traceback.print_exc()

        async def _one(pid: str, tier: str):
            async with sem:
                persona = PERSONAS[pid]
                # 逐 course 派生 seed(zlib.crc32 稳定跨进程):否则全部 course 共用
                # 同一噪声序列,severity 轨迹形状同构
                import zlib
                course_seed = args.seed + zlib.crc32(f"{pid}|{tier}".encode()) % 9973
                ts, leds, state = await run_course(persona, tier, warm, cold,
                                                   seed=course_seed)
                d = out / pid / tier.lower()
                write_transcripts(d / "transcript.jsonl", ts)
                for led in leds:
                    write_json(d / "ledgers" / f"{led.sample_id}.json", led)
                # 分件落盘:每个部分独立成文,供逐部分单独评测(2026-08-17)
                arts = state.artifacts()
                write_json(d / "conceptualization.json", arts["conceptualization"])
                (d / "conceptualization.txt").write_text(
                    state.conceptualization_text() + "\n", encoding="utf-8")
                write_json(d / "problem_list.json", arts["problem_list"])
                write_json(d / "goal_list.json", arts["goal_list"])
                write_json(d / "phase_records.json", arts["phase_records"])
                write_json(d / "casefile.json", state.casefile_dict())  # SOP 管线聚合契约
                write_json(d / "course_state.json", {
                    "gate_trace": state.gate_trace, "events": state.events,
                    "severity_series": state.severity_series,
                    "goals": [vars(g) for g in state.goals],
                    "disclosed_l2": state.disclosed_l2, "trust": state.trust,
                    "phase_history": state.phase_history})
                print(f"{pid} {tier}: {len(ts)} sessions, "
                      f"severity {persona.initial_severity}->{state.severity:.1f}, "
                      f"phase={state.phase}, goals={len(state.goals)}", flush=True)

        await asyncio.gather(*(one(pid, tier) for pid, tier in jobs))

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
