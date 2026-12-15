"""Multi-session arc; between-session profile advance (design §8).

For each profile: generate all sessions in order, advancing session-to-session
persona state, then write ``dynamic_meta.json``. A fresh counselor/visitor
provider pair is built per profile so per-session provider state does not leak
across arcs. Cost is accumulated and the run aborts (fail-closed) when
``cost_budget_usd`` is exceeded; partial artifacts are preserved.

改动二/三/五（多 session 改造）在这里编排：

* 目标驱动结束：``session_end.enabled`` 时构建 GoalChecker（本地小模型）传给
  transport；
* 长期记忆：``memory.provider=everos`` 时构建 EverOSVisitorMemory——固定事件
  时间线 + session 简介/心理反应 → EverOS；下一 session 检索注入
  ``plan.visitor_context``；
* 减分不断会：session 末 EngagementScorer 评投入度，跨 session 带恢复量；连续
  ``dropout_streak`` 个 session 低于阈值才在 **session 边界** 脱落（记为
  ``arc_outcome``），绝不在会谈中途打断；
* 危机不中断：带自杀风险背景的画像强制 ``crisis_interrupt=False``。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from .artifacts import write_dynamic_meta
from .aux_llm import (AuxLLM, EngagementScorer, GoalChecker, build_aux_llm, resolve_api_key_env,
                      resolve_env_placeholders)
from .config import DynamicConfig
from .counselor_notes import SUMMARY_HEADER, summary_record, write_note
from .closure import FINAL_COUNSELOR, prior_record
from .course import S1_MAX_SESSIONS_DEFAULT, S3_FORCE_SESSION_DEFAULT
from .memory import build_visitor_memory
from .profiles.profile_spec import ProfileSpec, SessionPlan
from .providers.base import ProviderError
from .registry import build_counselor, build_speech, build_visitor
from .scaffold import StageScaffold, build_plan, session_review
from .session_runner import run_session

# 背景/主诉中出现这些词的画像视为自杀风险背景：任何配置下都不允许危机中断。
_SUICIDE_RISK_MARKERS = ("自杀", "轻生", "想死", "不想活", "自伤", "自残",
                         "结束生命", "不用醒", "活着好累", "活不下去")


def _prior_text(prior_on: bool, prior_mode: str, earlier, notes, prior_max: int) -> str:
    """咨询师本次看到的之前会谈：关=空；full=原文（超长丢最早）；summary=之前各次咨询记录。"""
    if not prior_on:
        return ""
    if prior_mode == "summary":
        return SUMMARY_HEADER + summary_record(notes) if notes else ""
    return prior_record(earlier, prior_max) if earlier else ""


def _profile_has_suicide_risk(profile: ProfileSpec) -> bool:
    info = profile.client_info or {}
    flags = info.get("risk_flags") or []
    if any("suicid" in str(f).lower() or "自杀" in str(f) for f in flags):
        return True
    blob = json.dumps(info, ensure_ascii=False)
    return any(m in blob for m in _SUICIDE_RISK_MARKERS)


def _engagement_context(engagement: int) -> str:
    if engagement >= 75:
        return "你上次咨询后感觉有获益，对这位咨询师比较信任，态度积极配合。"
    if engagement >= 50:
        return ""
    if engagement >= 25:
        return ("你对目前的咨询效果有些失望，这次来的时候态度有所保留，"
                "回应可能更简短、更犹豫，但你还愿意再试试。")
    return ("你几乎不想再来了，这次是勉强来的：话少、防备、容易否定咨询师的"
            "建议。除非咨询师真正理解到你，否则你不会敞开。")


def _parse_transcript(path: Path) -> List[Tuple[str, str]]:
    """record_generated.txt（``来访者: …``/``咨询师: …`` 行式）→ history."""
    out: List[Tuple[str, str]] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("来访者:"):
            out.append(("client", line[len("来访者:"):].strip()))
        elif line.startswith("咨询师:"):
            out.append(("counselor", line[len("咨询师:"):].strip()))
    return out


def _select_plans(profile: ProfileSpec, n_sessions: Optional[int]) -> List[SessionPlan]:
    plans = list(profile.session_plans)
    if n_sessions is not None and n_sessions > 0:
        plans = plans[:n_sessions]
    return plans


class CostBudgetExceeded(RuntimeError):
    pass


async def run_arc(profile: ProfileSpec, cfg: DynamicConfig, run_root: Path) -> Dict[str, Any]:
    """Generate the full multi-session arc for one profile."""
    if (cfg.course or {}).get("enabled"):
        return await run_course_arc(profile, cfg, run_root)
    counselor = build_counselor(cfg)
    visitor = build_visitor(cfg)
    # Speech adapter: 'noop' on the text/default path (no key/dep). On the audio
    # path a real adapter voices visitor text and transcribes counselor audio.
    speech = build_speech(cfg)
    voice = str((cfg.speech or {}).get("voice") or "")
    plans = _select_plans(profile, cfg.n_sessions)

    # ── aux 小模型（本地）：goal 判定 / engagement / 记忆生成 ────────────────
    se_block = cfg.session_end or {}
    goal_checker: Optional[GoalChecker] = None
    aux_se: Optional[AuxLLM] = None
    if se_block.get("enabled"):
        aux_se = build_aux_llm(se_block, cfg)
        if aux_se is None:
            raise ValueError("session_end.enabled 需要 session_end.model（本地小模型）")
        goal_checker = GoalChecker(aux_se)

    mem_block = cfg.memory or {}
    aux_mem: Optional[AuxLLM] = None
    if mem_block.get("provider") == "everos":
        aux_mem = build_aux_llm(mem_block, cfg) or aux_se
    # user_id 带 run 名做命名空间：同一 EverOS 库上多 baseline 并存互不串忆。
    memory = build_visitor_memory(
        mem_block, aux_mem,
        memory_dir=run_root / profile.visitor_key() / "memory",
        user_id=f"{run_root.name}--{profile.profile_id.replace('/', '-')}",
    )
    if memory is not None:
        await memory.prepare(profile, len(plans), cfg.seed)

    arc_block = cfg.arc or {}
    engagement_enabled = bool(arc_block.get("engagement_enabled"))
    scorer: Optional[EngagementScorer] = None
    if engagement_enabled:
        aux_eng = aux_mem or aux_se
        if aux_eng is None:
            raise ValueError("arc.engagement_enabled 需要 session_end 或 memory 配置本地小模型")
        scorer = EngagementScorer(aux_eng)
    engagement = int(arc_block.get("initial_engagement") or 60)
    dropout_threshold = int(arc_block.get("dropout_threshold") or 25)
    dropout_streak = int(arc_block.get("dropout_streak") or 2)
    recovery = int(arc_block.get("recovery") or 15)
    low_streak = 0
    arc_outcome = "completed"

    # 危机中断策略：默认不中断；自杀风险背景画像强制不中断（改动三）。
    suicide_risk = _profile_has_suicide_risk(profile)
    crisis_interrupt = bool(cfg.crisis_interrupt) and not suicide_risk

    session_results: List[Dict[str, Any]] = []
    total_cost = 0.0
    # 2026-11-06 closure options (dynamic/closure.py)
    final_closure = bool(se_block.get("final_closure", False))
    co_block = cfg.counselor or {}
    prior_on = bool(co_block.get("prior_sessions", False))
    prior_max = int(co_block.get("prior_max_chars") or 12000)
    # 2026-11-23 prior_mode: full=原文（默认）；summary=每次会谈后督导模型写咨询记录，下次给咨询师看记录
    prior_mode = str(co_block.get("prior_mode") or "full")
    if prior_mode not in ("full", "summary"):
        raise ValueError(f"counselor.prior_mode 只能是 full 或 summary，现在是 {prior_mode!r}")
    notes: List[Tuple[int, str]] = []
    earlier: List[Tuple[int, List[Tuple[str, str]]]] = []
    # 2026-11-10 阶段脚手架：每次会谈后由督导判断是否推进阶段（dynamic/scaffold.py）
    sc_block = arc_block.get("stage_scaffold") or {}
    scaffold: Optional[StageScaffold] = None
    if sc_block.get("enabled"):
        # ``api_key_env`` names the variable holding the supervisor key (configs never carry
        # secrets); without it the model spec's own default lookup applies.
        from .aux_llm import resolve_api_key_env
        key = resolve_api_key_env(sc_block.get("api_key_env"))
        aux_sc = build_aux_llm({**sc_block, **({"api_key": key} if key else {})}, cfg)
        if aux_sc is None:
            raise ValueError("arc.stage_scaffold.enabled 需要 arc.stage_scaffold.model")
        aux_sc = RetryingAux(aux_sc)
        scaffold = StageScaffold(
            aux_sc, max_sessions=int(sc_block.get("max_sessions") or 12),
            s1_max=int(sc_block.get("s1_max") or 3), s3_max=int(sc_block.get("s3_max") or 2),
            neg_drop=float(sc_block.get("neg_drop", 0.30)),
            insight_min=float(sc_block.get("insight_min", 45.0)),
            dynamic_goals=sc_block.get("dynamic_goals", False),
            s1_gate=bool(sc_block.get("s1_gate", False)))
    stage_of_num: Dict[int, str] = {}
    # Voice counselors (2026-11-12): transport guards that do not change a normal dialogue, a
    # provider failure that ends the arc as ``provider_error``, and per-session post-state so a
    # rerun of the same run directory continues after the last reviewed session.
    transport_block = dict(arc_block.get("transport") or {})
    # ``opener``: the session starts with this sentence (``{k}`` = session number) and the
    # counselor speaks first; the client answers the counselor instead of opening.
    opener = str(transport_block.pop("opener", "") or "")
    transport_opts: Dict[str, Any] = {k: bool(v) for k, v in transport_block.items()}
    unknown = set(transport_opts) - {"normalize_voice_markup", "degenerate_guard"}
    if unknown:
        raise ValueError(f"arc.transport has unknown options: {sorted(unknown)}")
    if opener:
        transport_opts.update(counselor_first=True, opener_text=opener)
    stateful = scaffold is not None and callable(getattr(visitor, "export_state", None))
    state_dir = run_root / profile.visitor_key() / "course"
    can_resume = stateful and cfg.resume and not cfg.overwrite

    async def _plans():
        if scaffold is None:
            for p in plans:
                yield p
            return
        number = 0
        while not scaffold.done:
            number += 1
            stage, fin, forced = scaffold.next_stage(number)
            yield build_plan(profile, number, stage, final=fin,
                             agreed_goals=scaffold.agreed_goals,
                             s2_index=scaffold.n_s2, forced=forced,
                             focus=scaffold.s1_focus)
    try:
        async for plan in _plans():
            # ── session 前：组装 visitor_context（记忆 + 投入度）──────────────
            ctx_parts: List[str] = []
            if memory is not None:
                try:
                    mem_ctx = await memory.before_session(plan)
                except Exception as exc:
                    memory.errors.append(f"before_session: {exc}")
                    mem_ctx = ""
                if mem_ctx:
                    ctx_parts.append(mem_ctx)
            if engagement_enabled and plan.session_number > 1:
                att = _engagement_context(engagement)
                if att:
                    ctx_parts.append(att)
            live_plan = (replace(plan, visitor_context="\n\n".join(ctx_parts))
                         if ctx_parts else plan)

            remaining_budget = None
            if cfg.cost_budget_usd is not None:
                remaining_budget = max(cfg.cost_budget_usd - total_cost, 0.0)
            is_final = final_closure and (plan.final if scaffold is not None
                                          else plan.session_number == plans[-1].session_number)
            saved = _load_scaffold_state(state_dir, plan.session_number) if can_resume else None
            try:
                res = await run_session(
                    counselor, visitor, profile, live_plan, run_root,
                    modality=cfg.modality, turn_budget=cfg.turn_budget, seed=cfg.seed,
                    cost_budget_usd=remaining_budget, resume=cfg.resume,
                    overwrite=cfg.overwrite, speech=speech, voice=voice,
                    crisis_interrupt=crisis_interrupt,
                    goal_checker=goal_checker,
                    min_counselor_turns=int(se_block.get("min_counselor_turns") or 8),
                    check_every=int(se_block.get("check_every") or 2),
                    end_on_farewell=bool(se_block.get("end_on_farewell", False)),
                    min_farewell_turns=int(se_block.get("min_farewell_turns") or 4),
                    final_session=is_final,
                    min_end_turns=int(se_block.get("final_min_turns") or 0) if is_final else 0,
                    prior_record=_prior_text(prior_on, prior_mode, earlier, notes, prior_max),
                    course_options=transport_opts or None,
                    force_regenerate=stateful and saved is None,
                )
            except ProviderError as exc:
                if not stateful:
                    raise
                # The session runner already closed the event log with provider_error. End the arc
                # here; a rerun of this run directory regenerates only this session.
                session_results.append({
                    "session_index": plan.session_number, "scaffold_stage": plan.stage,
                    "stop_reason": "provider_error", "course_error": f"{type(exc).__name__}: {exc}",
                    "cost_usd": 0.0, "n_turns": 0})
                arc_outcome = "provider_error"
                break
            history = res.pop("history", None) or _parse_transcript(
                Path(res["transcript"]))
            if saved is not None and res.get("skipped"):
                # Finished and reviewed in an earlier process: restore instead of asking the
                # supervisor again (its verdicts and the patient state stay what they were).
                scaffold.restore_state(saved["scaffold"])
                visitor.restore_state(profile, saved["visitor"])
                res.update(saved["result"])
                earlier.append((plan.session_number, list(history)))
                if prior_on and prior_mode == "summary":   # 续跑时把这次会谈的摘要也读回来
                    try:
                        note = await _restored_note(scaffold.aux, state_dir, saved, plan.session_number, history)
                    except ProviderError as exc:
                        res.update(stop_reason="provider_error", course_error=f"{type(exc).__name__}: {exc}")
                        session_results.append(res)
                        arc_outcome = "provider_error"
                        break
                    notes.append((plan.session_number, note))
                    res["counselor_note"] = note
                stage_of_num[plan.session_number] = plan.stage
                session_results.append(res)
                total_cost = round(total_cost + res.get("cost_usd", 0.0), 6)
                if saved.get("terminal"):
                    arc_outcome = str(saved["terminal"])
                    break
                continue

            # ── session 后：engagement 评分（减分不断会）─────────────────────
            if scorer is not None and history:
                sc = await scorer.score(history, fallback=engagement)
                engagement = int(sc["engagement"])
                res["engagement"] = engagement
                res["engagement_reason"] = sc.get("reason", "")
                low_streak = low_streak + 1 if engagement < dropout_threshold else 0

            # ── session 后：写长期记忆 ────────────────────────────────────────
            if memory is not None and history:
                try:
                    await memory.after_session(
                        profile, plan.session_number, history,
                        stop_reason=str(res.get("stop_reason") or ""),
                        engagement=res.get("engagement"),
                    )
                except Exception as exc:
                    memory.errors.append(f"after_session: {exc}")

            if history:
                earlier.append((plan.session_number, list(history)))
            try:
                # prior_mode=summary：督导写这次会谈的咨询记录，下次会谈前给咨询师看。
                # 2026-11-24 修：原来失败时吞掉异常、记一个空记录继续跑，合并后 RetryingAux 缺 chat_text，
                # 整批记录都是「记录缺失」却没人发现。现在督导连续失败按 ProviderError 结束疗程（续跑重做这一场），
                # 其他异常直接抛出。
                if history and prior_on and prior_mode == "summary":
                    aux_note = scaffold.aux if scaffold is not None else aux_se
                    if aux_note is None:
                        raise ValueError("counselor.prior_mode=summary 需要 arc.stage_scaffold 或 session_end 配置督导模型")
                    note = await write_note(aux_note, plan.session_number, history)
                    notes.append((plan.session_number, note))
                    res["counselor_note"] = note
                # v2_pro 来访者：摘要/作业/慢变量带进下一次会谈
                if history and hasattr(visitor, "end_course_session"):
                    aux_rv = scaffold.aux if scaffold is not None else aux_se
                    rv = await session_review(aux_rv, plan.session_number, history) if aux_rv else {}
                    res["patient_review"] = rv
                    res["patient_course"] = visitor.end_course_session(plan.session_number, rv)
                stage_of_num[plan.session_number] = plan.stage
                if scaffold is not None:
                    if not history:
                        scaffold.done = True
                        arc_outcome = f"session_{plan.session_number}_empty"
                    else:
                        pstate = None
                        traj = getattr(visitor, "trajectory", None) or []
                        if traj:
                            pstate = {"baseline": (traj[0].get("outcome") or {}).get("init"),
                                      "current": (traj[-1].get("outcome") or {}).get("final")}
                        same = [(n, h) for n, h in earlier if stage_of_num.get(n) == plan.stage]
                        res["scaffold"] = await scaffold.after_session(
                            plan.session_number, same[-2:] if plan.stage == "S2" else same,
                            plan.final, patient_state=pstate)
            except ProviderError as exc:
                if not stateful:
                    raise
                # The dialogue finished but the supervisor could not be reached. Nothing is saved
                # for this session, so a rerun generates it again instead of guessing a verdict.
                res.update(stop_reason="provider_error", course_error=f"{type(exc).__name__}: {exc}")
                session_results.append(res)
                arc_outcome = "provider_error"
                break
            terminal = ""
            if res.get("stop_reason") == "degenerate_counselor":
                # A counselor that only echoes or loops is not counseling: the course ends here
                # and is reported as failed, never scored as a short course.
                terminal = "degenerate_counselor"
            if stateful and history:
                _write_json(_scaffold_state_path(state_dir, plan.session_number), {
                    "session": plan.session_number, "stage": plan.stage, "final": bool(plan.final),
                    "counselor_goals": plan.counselor_goals, "visitor_goals": plan.session_goals,
                    "result": {k: res[k] for k in ("patient_review", "patient_course", "scaffold", "counselor_note") if k in res},
                    "scaffold": scaffold.export_state(), "visitor": visitor.export_state(),
                    "terminal": terminal})
            session_results.append(res)
            total_cost = round(total_cost + res.get("cost_usd", 0.0), 6)
            if terminal:
                arc_outcome = terminal
                break
            if cfg.cost_budget_usd is not None and total_cost > cfg.cost_budget_usd:
                # Fail-closed: stop generating further sessions; keep what we have.
                res["stop_reason"] = "cost_budget"
                arc_outcome = "cost_budget"
                break

            # ── session 边界脱落判定（绝不在会谈中途打断）────────────────────
            if (engagement_enabled and low_streak >= dropout_streak
                    and plan.session_number < len(plans)):
                arc_outcome = f"dropout_after_session_{plan.session_number}"
                break
            # 跨 session 恢复量：时间与生活会部分修复咨询意愿。
            if engagement_enabled:
                engagement = min(100, engagement + recovery)
    finally:
        await counselor.aclose()
        await visitor.aclose()
        await speech.aclose()
        for aux in {id(a): a for a in (aux_se, aux_mem, scaffold.aux if scaffold else None)
                    if a is not None}.values():
            await aux.aclose()
        if memory is not None:
            await memory.aclose()

    n_crisis = sum(len(r.get("crisis_events") or []) for r in session_results)
    meta = {
        "profile_id": profile.profile_id,
        "theoretical": profile.theoretical,
        "visitor_key": profile.visitor_key(),
        "seed": cfg.seed,
        "modality": cfg.modality,
        "counselor_provider": cfg.counselor.get("provider"),
        "visitor_provider": cfg.visitor.get("provider"),
        "speech_provider": (cfg.speech or {}).get("provider", "noop"),
        "n_sessions": len(session_results),
        "n_sessions_planned": len(plans),
        "total_cost_usd": total_cost,
        "arc_outcome": arc_outcome,
        "interrupted": arc_outcome.startswith("dropout"),
        "suicide_risk_profile": suicide_risk,
        "crisis_interrupt": crisis_interrupt,
        "crisis_events_total": n_crisis,
        "memory_provider": mem_block.get("provider", "none"),
        "memory_errors": list(getattr(memory, "errors", []) or []) if memory else [],
        "sessions": session_results,
        "scaffold": scaffold.summary() if scaffold is not None else None,
        "visitor_trajectory": getattr(visitor, "trajectory", None),
    }
    write_dynamic_meta(run_root, profile.visitor_key(), meta)
    return meta


class RetryingAux:
    """Supervisor client with bounded retries; a persistent API failure is a provider error.

    One failed supervisor request after a finished session used to crash the run, and every
    rerun then generated that session again and failed at the same request.
    """

    ATTEMPTS = 3

    def __init__(self, aux: Any, *, pause: float = 20.0) -> None:
        self.aux, self.pause = aux, pause

    async def chat_json(self, system: str, user: str) -> Optional[Dict[str, Any]]:
        for attempt in range(1, self.ATTEMPTS + 1):
            try:
                return await self.aux.chat_json(system, user)
            except Exception as exc:  # noqa: BLE001 - any failure of the remote supervisor route
                if attempt == self.ATTEMPTS:
                    raise ProviderError(
                        f"supervisor request failed {attempt} times: {type(exc).__name__}") from exc
                await asyncio.sleep(self.pause * attempt)
        return None

    async def chat_text(self, system: str, user: str) -> str:
        """Free-text supervisor call (counselor notes, prior_mode=summary) with the same retries."""
        for attempt in range(1, self.ATTEMPTS + 1):
            try:
                return await self.aux.chat_text(system, user)
            except Exception as exc:  # noqa: BLE001 - any failure of the remote supervisor route
                if attempt == self.ATTEMPTS:
                    raise ProviderError(
                        f"supervisor request failed {attempt} times: {type(exc).__name__}") from exc
                await asyncio.sleep(self.pause * attempt)
        return ""

    async def aclose(self) -> None:
        await self.aux.aclose()


def _scaffold_state_path(state_dir: Path, number: int) -> Path:
    return state_dir / f"scaffold_s{number:02d}.json"


async def _restored_note(aux: Any, state_dir: Path, saved: Dict[str, Any], number: int,
                         history: List[Tuple[str, str]]) -> str:
    """Counselor note of a resumed session (prior_mode=summary).

    A state file written before notes existed, under ``prior_mode: full``, or with an empty note
    has nothing to show the counselor. The note is then written from the saved transcript and
    stored, instead of resuming with "记录缺失" for that session. A supervisor failure raises
    ``ProviderError``.
    """
    note = str(saved["result"].get("counselor_note") or "").strip()
    if note:
        return note
    note = await write_note(aux, number, history)
    saved["result"]["counselor_note"] = note
    _write_json(_scaffold_state_path(state_dir, number), saved)
    return note


def _load_scaffold_state(state_dir: Path, number: int) -> Optional[Dict[str, Any]]:
    """Post-session state of a finished, reviewed session; None when it was never written."""
    path = _scaffold_state_path(state_dir, number)
    if not path.is_file():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("session") != number or any(
            not isinstance(state.get(k), dict) for k in ("result", "scaffold", "visitor")):
        raise ValueError(f"invalid scaffold state file: {path}")
    return state


async def run_all_arcs(
    profiles: List[ProfileSpec], cfg: DynamicConfig, run_root: Path
) -> List[Dict[str, Any]]:
    metas: List[Dict[str, Any]] = []
    total_cost = 0.0
    for profile in profiles:
        # The budget is run-wide, not reset for each profile. A shallow
        # dataclass copy is sufficient because run_arc treats provider blocks
        # as read-only and receives only the remaining allowance.
        arc_cfg = cfg
        if cfg.cost_budget_usd is not None:
            remaining = round(max(float(cfg.cost_budget_usd) - total_cost, 0.0), 8)
            arc_cfg = replace(cfg, cost_budget_usd=remaining)
        meta = await run_arc(profile, arc_cfg, run_root)
        metas.append(meta)
        total_cost = round(total_cost + meta.get("total_cost_usd", 0.0), 6)
        if cfg.cost_budget_usd is not None and total_cost >= cfg.cost_budget_usd:
            break
    return metas


# ── Course protocol (OPE-VB-01..13): CourseState-driven arc ─────────────────────

def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


async def _cached_or(res: Dict[str, Any], path: Path, compute: Callable[[], Awaitable[Any]],
                    field: Optional[str] = None) -> Any:
    """A resumed (skipped) session reuses its cached course artifact; otherwise compute and cache it.

    With ``field`` the cache file wraps the value under that key and the caller writes it.
    """
    if res.get("skipped") and path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc[field] if field else doc
    value = await compute()
    if field is None:
        _write_json(path, value)
    return value


async def _none() -> None:
    return None


def _pairs_from_history(history: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """(counselor, visitor) pairs from a counselor-first transcript (resume path)."""
    pairs: List[Tuple[str, str]] = []
    for role, text in history:
        if role == "counselor":
            pairs.append((text, ""))
        elif pairs:
            pairs[-1] = (pairs[-1][0], text)
    return pairs


def course_manifest(cfg: DynamicConfig, metas: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run-level course record for run_manifest.json (OPE-VB-13)."""
    course = cfg.course or {}
    co_block = cfg.counselor or {}
    arcs = [m.get("course") or {} for m in metas]
    stop_reasons: Dict[str, int] = {}
    end_reasons: Dict[str, int] = {}
    leak_sessions: List[str] = []
    misplaced = 0
    for m in metas:
        for sess in m.get("sessions") or []:
            key = str(sess.get("stop_reason") or "")
            stop_reasons[key] = stop_reasons.get(key, 0) + 1
            misplaced += int(sess.get("end_token_misplaced") or 0)
            if sess.get("leak"):
                leak_sessions.append(f"{m.get('visitor_key')}/session_{int(sess.get('session_index') or 0):02d}")
        reason = str((m.get("course") or {}).get("end_reason") or "")
        end_reasons[reason] = end_reasons.get(reason, 0) + 1
    first = arcs[0] if arcs else {}
    return {
        "enabled": True,
        "template_sha256": first.get("asset_sha256") or {},
        "think_format": first.get("think_format"),
        "end_signal": first.get("end_signal"),
        "aux_model": first.get("aux_model") or course.get("aux_model"),
        "aux_model_config": course.get("aux_model"),
        "aux_thinking": bool(course.get("aux_thinking", False)),
        "prompt_char_budget": course.get("prompt_char_budget"),
        "profile_char_budget": course.get("profile_char_budget"),
        "context_compact_ratio": course.get("context_compact_ratio"),
        "context_tokens": course.get("context_tokens"),
        "session_reserve_tokens": course.get("session_reserve_tokens"),
        "force_final_consolidation": bool(course.get("force_final_consolidation", False)),
        "stage_gate": bool(course.get("stage_gate", True)),
        "s1_max_sessions": course.get("s1_max_sessions", S1_MAX_SESSIONS_DEFAULT),
        "s3_force_session": course.get("s3_force_session", S3_FORCE_SESSION_DEFAULT),
        "dynamic_goals": course.get("dynamic_goals", False),
        "termination_gate": bool(course.get("termination_gate", False)),
        "gate_votes": int(course.get("gate_votes") or 1),
        "gate_focus_injection": bool(course.get("gate_focus_injection", True)),
        **{key: [m.get("visitor_key") for m in metas if (m.get("course") or {}).get(key)]
           for key in ("assessment_incomplete", "intervention_incomplete", "consolidation_incomplete")},
        "compactions_total": sum(len((m.get("course") or {}).get("compactions") or []) for m in metas),
        "end_judge_model": (first.get("aux_model") or course.get("aux_model")) if first.get("end_signal") == "assisted" else None,
        "turn_budget": cfg.turn_budget,
        "max_sessions": int(course.get("max_sessions") or 12),
        "fixed_sessions": cfg.n_sessions if cfg.n_sessions else None,
        "directions_to_counselor": co_block.get("directions_to_counselor") or "stripped",
        "seed": cfg.seed,
        "stop_reasons": stop_reasons,
        "end_reasons": end_reasons,
        "end_token_misplaced": misplaced,
        "leak_sessions": leak_sessions,
        "counselor_system_sha256": {m.get("visitor_key"): (m.get("course") or {}).get("counselor_system_sha256") or []
                                    for m in metas},
    }


VISITOR_GOALS_FIRST = "你来咨询最想解决的困扰"
VISITOR_GOALS_LATER = "这段时间的近况，以及之前和咨询师谈到的事"
_CARRY_DETAIL_SESSIONS = 4      # most recent sessions kept at full abstract length
_CARRY_ABSTRACT_CHARS = 240
_CARRY_OLD_CHARS = 90


def visitor_carryover_context(memory: List[Dict[str, Any]], interval: str) -> str:
    """The client's own memory of the course so far (OPE-VB-16).

    ``memory`` holds one ``{"session": k, "abstract": str, "homework": [str]}`` per finished
    session, built from the summary agent's output (no extra model call). The newest sessions keep
    their abstract, older ones a short head; only the last session's homework is listed.
    """
    if not memory:
        return ""
    lines = [f"距离上一次会谈{interval}。",
             "你记得前面几次会谈的大致经过（这是你作为来访者的记忆，不是台词）："]
    recent_from = max(0, len(memory) - _CARRY_DETAIL_SESSIONS)
    for i, entry in enumerate(memory):
        text = " ".join(str(entry.get("abstract") or "").split())
        limit = _CARRY_ABSTRACT_CHARS if i >= recent_from else _CARRY_OLD_CHARS
        lines.append(f"- 第{entry['session']}次：{text[:limit]}{'…' if len(text) > limit else ''}")
    homework = [str(h).strip() for h in (memory[-1].get("homework") or []) if str(h).strip()]
    if homework:
        lines.append("上一次结束时咨询师请你回去做的事：" + "；".join(homework)[:400] + "。"
                     "这段时间你做没做、做了多少、感受如何，按你的性格和处境如实说，可以只做了一部分或没做成。")
    lines.append("不要一上来逐条汇报：咨询师问到，或聊到相关的事时再自然带出；前后说法要和上面的记忆一致。")
    return "\n".join(lines)



def context_token_budget(course: Dict[str, Any]) -> Optional[int]:
    """Tokens the rendered counselor prompt may use under OPE-VB-38, or None when it is off.

    ``ratio * context_tokens - session_reserve_tokens``: the window share left for the prompt once
    the session's own dialogue (user audio and both sides' text, at the turn cap) is set aside.
    """
    ratio = course.get("context_compact_ratio")
    if ratio is None:
        return None
    window = int(course["context_tokens"])
    reserve = int(course.get("session_reserve_tokens") or 0)
    return int(float(ratio) * window) - reserve


async def _compact_to_context(state: Any, system: str, budget: int, *, agents: Any, course_dir: Path,
                              k: int, render: Any, log: List[Dict[str, Any]]) -> Tuple[Any, str]:
    """Compact until the estimated prompt fits ``budget`` tokens (OPE-VB-38).

    First the older half of the history is merged (stages go into the merged tag, the newest goal
    assessment stays verbatim), repeated while two or more entries are left; then the profile's
    narrative is shortened once, its case conceptualisation copied back verbatim. Each step is
    cached per (session, round) so a resume replays it. Still over budget -> ``CourseStateError``,
    which ends the course in ``state_error`` (resumable, not scored).
    """
    from .course import compact_count, compact_state, estimate_tokens, profile_chars

    rnd = 0
    profile_done = False
    while estimate_tokens(system) > budget:
        rnd += 1
        before = len(system)
        before_tokens = estimate_tokens(system)
        if compact_count(state) > 0:
            count = compact_count(state)
            cache = course_dir / f"context_compact_s{k:02d}_{rnd}.json"
            if cache.is_file():
                merged = json.loads(cache.read_text(encoding="utf-8"))
            else:
                merged = await agents.compact_history(state, count, keep_stages_and_goals=True)
                _write_json(cache, merged)
            state = compact_state(state, merged, count)
            entry = {"kind": "history", "merged_sessions": list(merged["merged_sessions"]),
                     "entries_merged": count}
        elif not profile_done and state.obtain_client_info:
            profile_done = True
            excess = before_tokens - budget
            target = max(1000, profile_chars(state.obtain_client_info) - excess)
            cache = course_dir / f"context_profile_s{k:02d}.json"
            if cache.is_file():
                profile = json.loads(cache.read_text(encoding="utf-8"))
            else:
                profile = await agents.compact_profile(state.obtain_client_info, target,
                                                       keep_conceptualization=True)
                _write_json(cache, profile)
            state = replace(state, obtain_client_info=profile).validate()
            entry = {"kind": "profile", "target_chars": target}
        else:
            from .course import CourseStateError
            raise CourseStateError(f"context budget: prompt ~{before_tokens} tokens > {budget} after "
                                   f"{rnd - 1} compactions; the conceptualisation, stages and goals "
                                   "are not compacted")
        system = render(state)
        log.append({"session_index": k, **entry, "before_chars": before, "after_chars": len(system),
                    "before_tokens_est": before_tokens, "after_tokens_est": estimate_tokens(system),
                    "token_budget": budget})
    return state, system

async def run_course_arc(profile: ProfileSpec, cfg: DynamicConfig, run_root: Path) -> Dict[str, Any]:
    """One profile's course: counselor-first sessions until Termination or the cap."""
    from . import course_templates as ct
    from .course import (GATES, STAGES, CourseAgents, CourseStateError, advance, compact_count, compact_state,
                         estimate_tokens, profile_chars,
                         decide_gate, initial_state, profile_chars)

    course = cfg.course or {}
    co_block = cfg.counselor or {}
    modality = str(profile.theoretical or "cbt").lower()
    asset_sha256 = ct.verify_assets(modality)          # fail closed before any provider/credential
    counselor = build_counselor(cfg)
    visitor = build_visitor(cfg)
    speech = build_speech(cfg)
    voice = str((cfg.speech or {}).get("voice") or "")
    think_format = str(co_block.get("think_format") or getattr(counselor, "think_format", None) or "four_tag")
    end_signal = str(co_block.get("end_signal") or getattr(counselor, "end_signal", None) or "text")
    directions = str(co_block.get("directions_to_counselor") or "stripped")
    aux_model = resolve_env_placeholders(course.get("aux_model"))   # e.g. "${DEEPSEEK_4_1_FLASH_MODEL_NAME}"
    aux = build_aux_llm({"model": aux_model, "api_base_url": course.get("aux_api_base_url"),
                         "api_key": resolve_api_key_env(course.get("aux_api_key")),
                         "thinking": bool(course.get("aux_thinking", False)),
                         "temperature": float(course.get("aux_temperature", 0.2)),
                         "max_tokens": course.get("aux_max_tokens")}, cfg)
    if aux is None:
        raise ValueError("course.enabled needs course.aux_model")
    agents = CourseAgents(aux, modality, max_retries=int(course.get("aux_max_retries") or 6),
                          call_log=run_root / profile.visitor_key() / "course" / "aux_calls.jsonl")

    mem_block = cfg.memory or {}
    aux_mem: Optional[AuxLLM] = None
    if mem_block.get("provider") == "everos":
        aux_mem = build_aux_llm(mem_block, cfg) or aux
    max_sessions = int(course.get("max_sessions") or 12)
    stage_gate = bool(course.get("stage_gate", True))
    s1_max_sessions = course.get("s1_max_sessions", S1_MAX_SESSIONS_DEFAULT)
    s3_force_session = course.get("s3_force_session", S3_FORCE_SESSION_DEFAULT)
    termination_gate = bool(course.get("termination_gate", False))
    gate_votes = int(course.get("gate_votes") or 1)
    if gate_votes < 1 or gate_votes % 2 == 0:
        raise ValueError(f"course.gate_votes must be a positive odd number, got {gate_votes}")
    gate_focus_injection = bool(course.get("gate_focus_injection", True))
    fixed = int(cfg.n_sessions) if cfg.n_sessions and cfg.n_sessions > 0 else None
    if fixed is not None:
        max_sessions = min(max_sessions, fixed)
    memory = build_visitor_memory(
        mem_block, aux_mem,
        memory_dir=run_root / profile.visitor_key() / "memory",
        user_id=f"{run_root.name}--{profile.profile_id.replace('/', '-')}",
    )
    if memory is not None:
        await memory.prepare(profile, max_sessions, cfg.seed)
    arc_block = cfg.arc or {}
    engagement_enabled = bool(arc_block.get("engagement_enabled"))
    scorer: Optional[EngagementScorer] = EngagementScorer(aux_mem or aux) if engagement_enabled else None
    engagement = int(arc_block.get("initial_engagement") or 60)
    dropout_threshold = int(arc_block.get("dropout_threshold") or 25)
    dropout_streak = int(arc_block.get("dropout_streak") or 2)
    recovery = int(arc_block.get("recovery") or 15)
    low_streak = 0
    suicide_risk = _profile_has_suicide_risk(profile)
    crisis_interrupt = bool(cfg.crisis_interrupt) and not suicide_risk

    course_dir = run_root / profile.visitor_key() / "course"
    state = initial_state(profile.profile_id, modality, ct.stage_skills(modality, STAGES[0]))
    session_results: List[Dict[str, Any]] = []
    system_hashes: List[str] = []
    # v2_pro client under the course protocol (2026-11-12): after every session a reviewer model
    # writes the client-side recap, homework and slow-variable deltas, as in the text evaluation.
    # The review and the client's cross-session state are stored per session so a resumed run
    # restores them instead of reviewing again.
    stateful_client = callable(getattr(visitor, "end_course_session", None))
    review_block = course.get("client_review") or {}
    aux_review: Any = None
    if stateful_client:
        if not review_block.get("model"):
            raise ValueError("a client with cross-session state needs course.client_review.model")
        review_key = resolve_api_key_env(review_block.get("api_key_env"))
        aux_review = RetryingAux(build_aux_llm(
            {**review_block, **({"api_key": review_key} if review_key else {})}, cfg))
    compactions: List[Dict[str, Any]] = []
    prompt_budget = course.get("prompt_char_budget")
    prompt_budget = int(prompt_budget) if prompt_budget else None
    profile_budget = course.get("profile_char_budget")
    profile_budget = int(profile_budget) if profile_budget else None
    # OPE-VB-38 : no shared cap; each counselor compacts once its estimated
    # context would pass ``context_compact_ratio`` of the model's own window. The session's dialogue
    # is reserved up front (``session_reserve_tokens``, measured per model at the turn cap), so the
    # check before a session is: estimated prompt tokens + reserve > ratio * context_tokens.
    token_budget = context_token_budget(course)
    degenerate_guard = bool(course.get("degenerate_guard", False))
    visitor_carryover = bool(course.get("visitor_carryover", False))
    session_interval = str(course.get("session_interval") or "大约一周")
    visitor_memory: List[Dict[str, Any]] = []
    degenerate_sessions: List[Dict[str, Any]] = []
    total_cost = 0.0
    arc_outcome = "completed"
    end_reason = ""
    incomplete: Dict[str, Optional[Dict[str, Any]]] = {"assessment_incomplete": None,
                                                        "intervention_incomplete": None,
                                                        "consolidation_incomplete": None}
    try:
        while True:
            k = state.session_index
            agents.session_index = k
            forced_final = bool(state.extra.get("forced_final"))
            final_session = forced_final or (fixed is not None and k == fixed)
            system = ct.render_counselor_system(state, max_turns=cfg.turn_budget, think_format=think_format)
            # Prompt budget (OPE-VB-05): the history overview grows with every finished session; when the
            # rendered prompt exceeds the budget the aux agent merges the older half of the history into
            # one entry and the prompt is re-rendered. Cached per (session, round) so a resume replays it.
            session_compactions: List[Dict[str, Any]] = []
            try:
                if token_budget is not None:
                    # the final session's closing directive is appended after this check; count it here
                    suffix = estimate_tokens("\n" + FINAL_COUNSELOR) if final_session else 0
                    state, system = await _compact_to_context(
                        state, system, token_budget - suffix, agents=agents, course_dir=course_dir, k=k,
                        render=lambda st: ct.render_counselor_system(st, max_turns=cfg.turn_budget,
                                                                     think_format=think_format),
                        log=session_compactions)
                while prompt_budget and len(system) > prompt_budget and compact_count(state) > 0:
                    count = compact_count(state)
                    cache = course_dir / f"compact_s{k:02d}_{len(session_compactions) + 1}.json"
                    if cache.is_file():
                        merged = json.loads(cache.read_text(encoding="utf-8"))
                    else:
                        merged = await agents.compact_history(state, count)
                        _write_json(cache, merged)
                    before = len(system)
                    state = compact_state(state, merged, count)
                    system = ct.render_counselor_system(state, max_turns=cfg.turn_budget, think_format=think_format)
                    session_compactions.append({"session_index": k, "merged_sessions": list(merged["merged_sessions"]),
                                                "entries_merged": count, "before_chars": before, "after_chars": len(system)})
            except CourseStateError as exc:
                session_results.append({"session_index": k, "skipped": False, "cost_usd": 0.0, "n_turns": 0,
                                        "stop_reason": "state_error", "course_error": f"compaction: {exc}",
                                        "course_stage": state.stage, "scaffold_stage": state.scaffold_stage,
                                        "leak": False, "leak_turns": [], "end_token_misplaced": 0})
                arc_outcome = "state_error"
                end_reason = "state_error"
                break
            compactions.extend(session_compactions)
            _write_json(course_dir / f"state_s{k:02d}.json", state.to_dict())
            if final_session:
                system = system + "\n" + FINAL_COUNSELOR
            system_sha = ct.text_sha256(system)
            system_hashes.append(system_sha)
            plan = SessionPlan(session_number=k, stage=state.scaffold_stage,
                               session_goals="；".join(state.session_focus),
                               notes=f"course stage: {state.stage}")
            ctx_parts: List[str] = []
            if memory is not None:
                try:
                    mem_ctx = await memory.before_session(plan)
                except Exception as exc:  # noqa: BLE001 - memory is fail-open
                    memory.errors.append(f"before_session: {exc}")
                    mem_ctx = ""
                if mem_ctx:
                    ctx_parts.append(mem_ctx)
            if engagement_enabled and k > 1:
                att = _engagement_context(engagement)
                if att:
                    ctx_parts.append(att)
            if visitor_carryover:
                carry = visitor_carryover_context(visitor_memory, session_interval)
                if carry:
                    ctx_parts.insert(0, carry)
                plan = replace(plan, visitor_goals=VISITOR_GOALS_FIRST if k == 1 else VISITOR_GOALS_LATER)
            if ctx_parts:
                plan = replace(plan, visitor_context="\n\n".join(ctx_parts))
            remaining_budget = None
            if cfg.cost_budget_usd is not None:
                remaining_budget = max(cfg.cost_budget_usd - total_cost, 0.0)
            course_options = {
                "counselor_first": True,
                "opener_text": str(course.get("opener") or ""),
                "end_token": str(course.get("end_token") if course.get("end_token") is not None else "</end>"),
                "end_signal": end_signal,
                "end_judge": agents if end_signal == "assisted" else None,
                "end_judge_min_turns": int(course.get("end_judge_min_turns") or 12),
                "end_judge_check_every": int(course.get("end_judge_check_every") or 2),
                "assisted_end_timeout": int(course.get("assisted_end_timeout") or 3),
                "closing_hint": ct.closing_hint(modality) if end_signal == "assisted" else "",
                "leak_gate": bool(course.get("leak_gate", True)),
                "directions_to_counselor": directions,
                "degenerate_guard": degenerate_guard,
                "visitor_end_signal": bool(course.get("visitor_end_signal", False)),
                "visitor_end_min_turns": int(course.get("visitor_end_min_turns") or 8),
                "normalize_voice_markup": bool(course.get("normalize_voice_markup", False)),
            }
            client_state_path = course_dir / f"client_state_s{k:02d}.json"
            try:
                res = await run_session(
                    counselor, visitor, profile, plan, run_root,
                    modality=cfg.modality, turn_budget=cfg.turn_budget, seed=cfg.seed,
                    cost_budget_usd=remaining_budget, resume=cfg.resume, overwrite=cfg.overwrite,
                    speech=speech, voice=voice, crisis_interrupt=crisis_interrupt,
                    final_session=final_session, course_options=course_options,
                    # A finished transcript whose client state was never stored cannot be
                    # continued (the in-session client state is gone): generate it again.
                    force_regenerate=stateful_client and not client_state_path.is_file(),
                    ctx_meta={"counselor_system": system, "counselor_system_sha256": system_sha,
                              "session_focus": list(state.session_focus), "course_stage": state.stage},
                )
            except ProviderError as exc:
                # The session runner has already logged the provider_error close event; end the
                # arc here so the sessions generated so far, dynamic_meta and the run manifest are
                # kept (a resume retries this session). Never continue with a fabricated session.
                session_results.append({
                    "session_index": k, "skipped": False, "cost_usd": 0.0, "n_turns": 0,
                    "stop_reason": "provider_error", "course_error": f"{type(exc).__name__}: {exc}",
                    "course_stage": state.stage, "scaffold_stage": state.scaffold_stage, "leak": False,
                    "leak_turns": [], "end_token_misplaced": 0, "counselor_system_sha256": system_sha,
                    "final_session": final_session, "forced_final": forced_final,
                    "think_format": think_format, "end_signal": end_signal,
                })
                arc_outcome = "provider_error"
                end_reason = "provider_error"
                break
            history = res.pop("history", None) or _parse_transcript(Path(res["transcript"]))
            pairs = res.pop("turn_pairs", None) or _pairs_from_history(history)
            res.update({"course_stage": state.stage, "scaffold_stage": state.scaffold_stage,
                        "leak": bool(res.get("leak_turns")), "counselor_system_sha256": system_sha,
                        "final_session": final_session, "forced_final": forced_final,
                        "think_format": think_format, "end_signal": end_signal,
                        "prompt_chars": len(system), "history_compactions": session_compactions,
                        **({"prompt_tokens_est": estimate_tokens(system), "context_token_budget": token_budget}
                           if token_budget is not None else {})})
            if res.get("degenerate"):
                degenerate_sessions.append({"session_index": k, **res["degenerate"]})
            if res.get("stop_reason") == "degenerate_counselor":
                # OPE-VB-15: an echo is not a counseling session. It is not summarized, profiled or
                # gated, and the course does not go on to produce eleven more of them.
                session_results.append(res)
                arc_outcome = "degenerate_counselor"
                end_reason = "degenerate_counselor"
                break

            if scorer is not None and history:
                sc = await scorer.score(history, fallback=engagement)
                engagement = int(sc["engagement"])
                res["engagement"] = engagement
                res["engagement_reason"] = sc.get("reason", "")
                low_streak = low_streak + 1 if engagement < dropout_threshold else 0
            if memory is not None and history:
                try:
                    await memory.after_session(profile, k, history,
                                               stop_reason=str(res.get("stop_reason") or ""),
                                               engagement=res.get("engagement"))
                except Exception as exc:  # noqa: BLE001
                    memory.errors.append(f"after_session: {exc}")

            summary_path = course_dir / f"summary_s{k:02d}.json"
            profile_path = course_dir / f"profile_s{k:02d}.json"
            # OPE-VB-14: the stage's LLM gate reads this session's speech and the earlier verdicts.
            # The gate decides the next stage before the summary is written, so the summarizer plans
            # homework and focus for that stage; the profile call is independent and runs alongside.
            gated = (stage_gate and state.stage in GATES
                     and (termination_gate or not GATES[state.stage].ends_course))
            gate_path = course_dir / f"gate_s{k:02d}.json"
            try:
                if course.get("dynamic_goals"):
                    goal_path = course_dir / f"goals_s{k:02d}.json"
                    if res.get("skipped") and not goal_path.exists() and (gate_path.exists() or summary_path.exists()):
                        raise CourseStateError(f"missing goal snapshot for cached session {k}")
                    await agents.update_goals(state, _parse_transcript(Path(res["transcript"])),
                                              goal_path, bool(res.get("skipped")))

                async def _gate_then_summary() -> Tuple[Dict[str, Any], Any]:
                    if not gated:
                        return await _cached_or(res, summary_path, partial(agents.summarize, state, pairs)), None
                    verdict = await _cached_or(res, gate_path, partial(agents.judge_gate, state, pairs, votes=gate_votes),
                                               field="verdict")
                    decided = decide_gate(verdict, state, s1_max_sessions=s1_max_sessions,
                                          s3_force_session=s3_force_session, max_sessions=max_sessions)
                    return await _cached_or(res, summary_path,
                                            partial(agents.summarize, state, pairs, decided)), decided

                (summary, gate), profile_doc = await asyncio.gather(
                    _gate_then_summary(),
                    _cached_or(res, profile_path, partial(agents.update_profile, state, pairs)))
                # OPE-VB-36: cap the profile before it enters the next prompt and the next update.
                before_chars = profile_chars(profile_doc)
                if profile_budget and before_chars > profile_budget:
                    profile_doc = await _cached_or(res, course_dir / f"profile_compact_s{k:02d}.json",
                                                   partial(agents.compact_profile, profile_doc, profile_budget))
                    res["profile_compaction"] = {"before_chars": before_chars,
                                                 "after_chars": profile_chars(profile_doc),
                                                 "budget": profile_budget}
                adv = advance(state, summary, profile_doc, max_sessions=max_sessions,
                              skills_for_stage=lambda stage: ct.stage_skills(modality, stage),
                              force_final_stage=bool(course.get("force_final_consolidation", False)),
                              gate=gate, inject_gate_focus=gate_focus_injection)
                if gate is not None:
                    _write_json(gate_path, {"session_index": k, "stage": state.stage,
                                            "verdict": gate.verdict, "gate": adv.stage_gate})
                    res["stage_gate"] = adv.stage_gate
                    if gate.forced:
                        incomplete[gate.spec.incomplete_key] = gate.incomplete_record(k)
            except CourseStateError as exc:
                res["course_error"] = str(exc)
                session_results.append(res)
                arc_outcome = "state_error"
                end_reason = "state_error"
                break
            if stateful_client:
                try:
                    if res.get("skipped") and client_state_path.is_file():
                        saved = json.loads(client_state_path.read_text(encoding="utf-8"))
                        visitor.restore_state(profile, saved["visitor"])
                        res.update(patient_review=saved["review"], patient_course=saved["course"])
                    else:
                        from .scaffold import session_review
                        review = await session_review(aux_review, k, history)
                        res["patient_review"] = review
                        res["patient_course"] = visitor.end_course_session(k, review)
                        _write_json(client_state_path, {"session": k, "review": review,
                                                        "course": res["patient_course"],
                                                        "visitor": visitor.export_state()})
                except ProviderError as exc:
                    res.update(stop_reason="provider_error", course_error=f"{type(exc).__name__}: {exc}")
                    session_results.append(res)
                    arc_outcome = "provider_error"
                    end_reason = "provider_error"
                    break
            visitor_memory.append({"session": k, "abstract": summary.get("session_summary_abstract") or "",
                                   "homework": list(summary.get("homework") or [])})
            res["next_stage"] = summary["next_session_plan"]["next_session_stage"]
            res["goal_completion"] = (summary.get("goal_assessment") or {}).get("completion_status")
            session_results.append(res)
            total_cost = round(total_cost + res.get("cost_usd", 0.0), 6)
            if cfg.cost_budget_usd is not None and total_cost > cfg.cost_budget_usd:
                res["stop_reason"] = "cost_budget"
                arc_outcome = "cost_budget"
                end_reason = "cost_budget"
                break
            if fixed is not None and k >= fixed:
                end_reason = "fixed_sessions"
                break
            if adv.ended:
                end_reason = adv.reason
                break
            if engagement_enabled and low_streak >= dropout_streak:
                arc_outcome = f"dropout_after_session_{k}"
                end_reason = "dropout"
                break
            if engagement_enabled:
                engagement = min(100, engagement + recovery)
            state = adv.next_state
    finally:
        await counselor.aclose()
        await visitor.aclose()
        await speech.aclose()
        for a in {id(x): x for x in (aux, aux_mem, aux_review) if x is not None}.values():
            await a.aclose()
        if memory is not None:
            await memory.aclose()

    aux_usage = getattr(getattr(aux, "client", None), "total_usage", None)
    n_crisis = sum(len(r.get("crisis_events") or []) for r in session_results)
    meta = {
        "profile_id": profile.profile_id,
        "theoretical": profile.theoretical,
        "visitor_key": profile.visitor_key(),
        "seed": cfg.seed,
        "modality": cfg.modality,
        "counselor_provider": cfg.counselor.get("provider"),
        "visitor_provider": cfg.visitor.get("provider"),
        "speech_provider": (cfg.speech or {}).get("provider", "noop"),
        "n_sessions": len(session_results),
        "n_sessions_planned": max_sessions,
        "total_cost_usd": total_cost,
        "arc_outcome": arc_outcome,
        "interrupted": arc_outcome.startswith("dropout"),
        "suicide_risk_profile": suicide_risk,
        "crisis_interrupt": crisis_interrupt,
        "crisis_events_total": n_crisis,
        "memory_provider": mem_block.get("provider", "none"),
        "memory_errors": list(getattr(memory, "errors", []) or []) if memory else [],
        "sessions": session_results,
        "course": {
            "enabled": True,
            "modality": modality,
            "asset_sha256": asset_sha256,
            "think_format": think_format,
            "end_signal": end_signal,
            "directions_to_counselor": directions,
            "aux_model": aux_model,
            "aux_model_config": course.get("aux_model"),
            "aux_thinking": bool(course.get("aux_thinking", False)),
            "aux_usage": dict(aux_usage) if isinstance(aux_usage, dict) else None,
            "prompt_char_budget": prompt_budget,
            "profile_char_budget": profile_budget,
            "context_token_budget": token_budget,
            "compactions": compactions,
            "force_final_consolidation": bool(course.get("force_final_consolidation", False)),
            "stage_gate": stage_gate,
            "degenerate_guard": degenerate_guard,
            "degenerate_sessions": degenerate_sessions,
            "visitor_end_signal": bool(course.get("visitor_end_signal", False)),
            "visitor_end_min_turns": int(course.get("visitor_end_min_turns") or 8),
            "normalize_voice_markup": bool(course.get("normalize_voice_markup", False)),
            "opener": str(course.get("opener") or ""),
            "client_review_model": review_block.get("model") if stateful_client else None,
            "visitor_trajectory": getattr(visitor, "trajectory", None),
            "visitor_carryover": visitor_carryover,
            "session_interval": session_interval if visitor_carryover else None,
            "s1_max_sessions": s1_max_sessions,
            "s3_force_session": s3_force_session,
            "dynamic_goals": course.get("dynamic_goals", False),
            "termination_gate": termination_gate,
            "gate_votes": gate_votes,
            "gate_focus_injection": gate_focus_injection,
            **incomplete,
            "turn_budget": cfg.turn_budget,
            "max_sessions": max_sessions,
            "fixed_sessions": fixed,
            "end_reason": end_reason,
            "stages": [r.get("course_stage") for r in session_results],
            "scaffold_stages": [r.get("scaffold_stage") for r in session_results],
            "stop_reasons": [r.get("stop_reason") for r in session_results],
            "leak_sessions": [r.get("session_index") for r in session_results if r.get("leak")],
            "counselor_system_sha256": system_hashes,
            "course_dir": str(course_dir),
        },
    }
    write_dynamic_meta(run_root, profile.visitor_key(), meta)
    return meta
