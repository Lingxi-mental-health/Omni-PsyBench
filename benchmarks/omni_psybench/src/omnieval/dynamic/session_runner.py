"""One live session: visitor↔counselor → transcript (design §8).

Wires the transport loop to the EventLog and artifact writers. Resume-safe: if
``record_generated.txt`` already exists for the session, it is skipped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from .artifacts import (
    GENERATED_TRANSCRIPT_NAME,
    session_dir,
    session_generated,
    write_session_artifacts,
)
from .events import EventLog
from .profiles.profile_spec import ProfileSpec, SessionPlan
from .protocols import CounselorProvider, SessionContext, SpeechAdapter, VisitorProvider
from .transport import run_dialogue


def _archive_attempt(sdir: Path) -> int:
    """Move a stale ``events.jsonl`` / ``audio`` aside as ``*.aborted-N``; return N."""
    n = 1
    while (sdir / f"events.aborted-{n}.jsonl").exists() or (sdir / f"audio.aborted-{n}").exists():
        n += 1
    (sdir / "events.jsonl").rename(sdir / f"events.aborted-{n}.jsonl")
    audio = sdir / "audio"
    if audio.is_dir() and any(audio.iterdir()):
        audio.rename(sdir / f"audio.aborted-{n}")
    return n


async def run_session(
    counselor: CounselorProvider,
    visitor: VisitorProvider,
    profile: ProfileSpec,
    plan: SessionPlan,
    run_root: Path,
    *,
    modality: str = "text",
    turn_budget: int = 24,
    seed: int = 0,
    cost_budget_usd: Optional[float] = None,
    resume: bool = True,
    overwrite: bool = False,
    speech: Optional[SpeechAdapter] = None,
    voice: str = "",
    crisis_interrupt: bool = False,
    goal_checker: Optional[Any] = None,
    min_counselor_turns: int = 8,
    check_every: int = 2,
    end_on_farewell: bool = False,
    min_farewell_turns: int = 4,
    final_session: bool = False,
    prior_record: str = "",
    min_end_turns: int = 0,
    course_options: Optional[Dict[str, Any]] = None,
    ctx_meta: Optional[Dict[str, Any]] = None,
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    """Generate one session; return a small result dict (index, path, cost…)."""
    visitor_key = profile.visitor_key()
    sidx = plan.session_number
    sdir = session_dir(run_root, visitor_key, sidx)

    # ``force_regenerate``: the transcript exists but the caller has no post-session state for it
    # (the process died between the dialogue and the review), so the session is generated again.
    if resume and not overwrite and not force_regenerate and session_generated(run_root, visitor_key, sidx):
        prior_log = EventLog.load(sdir / "events.jsonl")
        close_events = [e for e in prior_log.events if e.type == "session_close"]
        prior_reason = close_events[-1].text if close_events else ""
        if prior_reason == "provider_error" or not close_events:
            # 失败/中断的 session 也会留下部分 transcript（供 scorer 读），但
            # 不能被 resume 当作已完成——归档旧事件流与音频（见下），走重新生成。
            pass
        else:
            # Preserve the original provider-reported accounting when a
            # completed session is reused. Returning zero here would make a
            # resumed paid run appear cheaper than the artifacts it contains.
            close_meta = close_events[-1].meta or {}
            return {
                "session_index": sidx,
                "transcript": str(sdir / GENERATED_TRANSCRIPT_NAME),
                "skipped": True,
                "cost_usd": prior_log.total_cost_usd(),
                "stop_reason": prior_reason,
                "n_turns": sum(e.type == "counselor_turn" for e in prior_log.events),
                "crisis_events": [dict(e.meta or {}) for e in prior_log.events
                                  if e.type == "crisis_marker"],
                "goal_reached": close_meta.get("goal_reached"),
                "goal_rationale": str(close_meta.get("goal_rationale") or ""),
                "leak_turns": [e.meta.get("turn") for e in prior_log.events
                               if e.type == "counselor_turn" and (e.meta or {}).get("format_leak")],
                "end_token_misplaced": int(close_meta.get("end_token_misplaced") or 0),
                "degenerate": close_meta.get("degenerate"),
                "scaffold_stage": plan.stage,
                "turn_pairs": None,
            }

    events_path = sdir / "events.jsonl"
    if overwrite and events_path.exists():
        events_path.unlink()
    elif events_path.exists():
        # A session that is generated again after a provider error or a hard kill (process killed
        # mid-dialogue: events and audio on disk, no transcript). The event log is append-only, so
        # the stale attempt used to be continued — doubled turn counts, and its audio ended up in
        # the assembled recording. Keep the failed attempt, but out of the live paths.
        _archive_attempt(sdir)
    log = EventLog(events_path)
    ctx = SessionContext(
        profile=profile,
        plan=plan,
        session_index=sidx,
        modality=modality,
        turn_budget=turn_budget,
        seed=seed,
        final_session=final_session,
        prior_record=prior_record,
        meta={
            "run_root": str(run_root),
            "session_dir": str(sdir),
            "audio_dir": str(sdir / "audio"),
        },
    )
    if ctx_meta:
        ctx.meta.update(ctx_meta)
    # Point an active speech adapter at this session's audio sink, if it takes
    # one (noop ignores this). Keeps TTS artifacts beside the transcript.
    if (
        speech is not None
        and hasattr(speech, "audio_dir")
        and not getattr(speech, "_fixed_audio_dir", False)
    ):
        try:
            speech.audio_dir = str(sdir / "audio")  # type: ignore[attr-defined]
        except Exception:
            pass
    try:
        prepare_speech = getattr(speech, "prepare_session", None)
        if callable(prepare_speech):
            await prepare_speech(ctx)
        history, stop_reason = await run_dialogue(
            counselor,
            visitor,
            ctx,
            log,
            cost_budget_usd=cost_budget_usd,
            speech=speech,
            voice=voice,
            crisis_interrupt=crisis_interrupt,
            goal_checker=goal_checker,
            min_counselor_turns=min_counselor_turns,
            check_every=check_every,
            end_on_farewell=end_on_farewell,
            min_farewell_turns=min_farewell_turns,
            min_end_turns=min_end_turns,
            **(course_options or {}),
        )
    except Exception as exc:
        # Keep a scorer-readable partial transcript and a terminal event even
        # when a provider fails mid-turn; the run-level handler will mark failed.
        log.emit("error", "system", text=f"{type(exc).__name__}: {exc}")
        log.emit(
            "session_close",
            "system",
            text="provider_error",
            meta={"close_reason": "provider_error"},
        )
        write_session_artifacts(run_root, visitor_key, sidx, ctx.history)
        raise
    transcript = write_session_artifacts(run_root, visitor_key, sidx, history)
    sent_system = ctx.meta.get("counselor_system_sent")
    if isinstance(sent_system, str) and sent_system:
        # The system prompt exactly as the provider sent it, for the process explorer.
        (sdir / "counselor_system.txt").write_text(sent_system, encoding="utf-8")
    closes = [e for e in log.events if e.type == "session_close"]
    return {
        "degenerate": (closes[-1].meta or {}).get("degenerate") if closes else None,
        "session_index": sidx,
        "transcript": str(transcript),
        "skipped": False,
        "cost_usd": log.total_cost_usd(),
        "stop_reason": stop_reason,
        "n_turns": ctx.turn_count,
        "crisis_events": list(ctx.crisis_events),
        "goal_reached": ctx.goal_reached,
        "goal_rationale": ctx.goal_rationale,
        "leak_turns": list(ctx.meta.get("leak_turns") or []),
        "end_token_misplaced": sum(int((e.meta or {}).get("end_token_misplaced") or 0)
                                   for e in log.events if e.type == "counselor_turn"),
        "scaffold_stage": plan.stage,
        "turn_pairs": [tuple(p) for p in (ctx.meta.get("turn_pairs") or [])],
        "history": history,
    }
