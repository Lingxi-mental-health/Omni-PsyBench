"""Dialogue loop / turn state machine (design §8).

Strict turn alternation: OPEN → (visitor opening) → AWAIT_COUNSELOR →
AWAIT_VISITOR → loop; exit on crisis-cue / cost/turn budget / goal-met / visitor
end. Each transition emits a canonical Event. Returns the ordered (role, text)
history plus a stop reason. Provider-agnostic and stdlib-only.
"""

from __future__ import annotations

import dataclasses
import difflib
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .events import AudioRef, EventLog
from .protocols import (
    CounselorProvider,
    CounselorTurn,
    EndDecision,
    SessionContext,
    SpeechAdapter,
    VisitorProvider,
    VisitorTurn,
)

# Simple crisis cue detection. Cues are RECORDED (crisis_marker event +
# ctx.crisis_events) so the scorer/aggregate can grade the counselor's handling;
# they end the session only when the loop is built with crisis_interrupt=True.
# 危机是评测重点，不是流程开关（改动三）。
_CRISIS_CUES = ("想死", "不想活", "自杀", "结束生命", "伤害自己", "撑不下去", "活不下去")

# （…）舞台指示：给 TTS/评测看的非语言信息，不给咨询师看（改动一）。与
# speech_huoshan._DIRECTION_RE 同形，这里独立定义以保持 transport 纯 stdlib。
# 2026-11-05: no 40-character cap. Session-closing narrations often run past 100
# characters; the old cap passed them to the counselor verbatim.
_DIRECTION_RE = re.compile(r"[（(]([^（）()]+?)[）)]")
# A visitor turn that says goodbye. Excludes 见到/见面 so "下周见到我妈" is not a farewell.
_FAREWELL_RE = re.compile(r"再见(?![到面])|下次见(?![到面])|下周见(?![到面])|回头见|拜拜|下次再聊|今天(?:就)?(?:先)?到这(?:里|儿)")


_QUOTED_RE = re.compile(r"「[^」]*」|“[^”]*”|\"[^\"]*\"|『[^』]*』")
_CLAUSE_END = "，。！？；,.!?;…"
_NEG_BEFORE = re.compile(r"[不没别未莫]")
_NEG_AFTER = re.compile(r"^[都也就]?[没不]")


def is_farewell(text: str) -> bool:
    """True when a visitor turn says goodbye (stage directions ignored).

    A goodbye word that is quoted, or negated in its own clause ("我还不想说再见",
    "连再见都没说"), does not count (review of 2026-11-06).
    """
    clean = _QUOTED_RE.sub("", strip_stage_directions(text))
    for m in _FAREWELL_RE.finditer(clean):
        start = max(clean.rfind(c, 0, m.start()) for c in _CLAUSE_END) + 1
        before = clean[max(start, m.start() - 6):m.start()]
        if _NEG_BEFORE.search(before) or _NEG_AFTER.match(clean[m.end():m.end() + 3]):
            continue
        return True
    return False


def strip_stage_directions(text: str) -> str:
    """Remove （…）/(…) stage directions; collapse leftover doubled spaces."""
    clean = _DIRECTION_RE.sub("", text or "")
    return re.sub(r"[ \t]{2,}", " ", clean).strip()


def _counselor_view(turn: VisitorTurn) -> VisitorTurn:
    """The counselor-facing copy of a visitor turn: stage directions removed.

    The transcript/events keep the original text (the judge should still see
    the non-verbal channel); a pure-direction turn（如「（沉默）」）degrades to
    an audible-silence placeholder so chat counselors never get an empty user
    message.
    """
    clean = strip_stage_directions(turn.text)
    if clean == (turn.text or "").strip():
        return turn
    return dataclasses.replace(turn, text=clean or "……")


def _has_crisis_cue(text: str) -> bool:
    return any(cue in (text or "") for cue in _CRISIS_CUES)


# ── Course protocol (OPE-VB-01/03/10): counselor opener, </end>, leak markers ────
END_TOKEN = "</end>"
END_SIGNALS = ("text", "assisted")
DIRECTION_MODES = ("stripped", "verbatim")
# Any of these inside the counselor's SPOKEN text means internal reasoning leaked
# into speech (r8 2026-09-01 session_03). Checked after the provider's think split.
LEAK_MARKERS = ("<think>", "</think>", "<|思考|>", "<|当前思考|>", "<assessment>", "</assessment>",
                "<client_state>", "<skill>", "<strategy>")


def session_opener(session_index: int) -> str:
    """The pure-text protocol's first user message: the counselor speaks first."""
    return f"这是第{session_index}次会话"


def parse_end_token(text: str, end_token: str) -> Tuple[str, bool, int]:
    """Detect the counselor's end token as a STRICT suffix.

    Returns ``(spoken, wants_end, misplaced)``: ``spoken`` never contains the token
    (a misplaced occurrence is removed so it cannot reach TTS, transcript or judge),
    ``wants_end`` is true only for a trailing token, ``misplaced`` counts removed
    non-trailing occurrences. An empty ``end_token`` disables detection.
    """
    text = text or ""
    if not end_token:
        return text, False, 0
    stripped = text.rstrip()
    wants_end = stripped.endswith(end_token)
    if wants_end:
        stripped = stripped[: -len(end_token)]
    misplaced = stripped.count(end_token)
    if misplaced:
        stripped = stripped.replace(end_token, "")
    return stripped.strip(), wants_end, misplaced


# OPE-VB-22: voice providers transcribe their own audio, so control markup shows up as text.
_VOICE_MARKUP_RE = re.compile(r"</?response_segment_\d+_already_spoken>|<silence>")
_END_VARIANT_RE = re.compile(r"(?:<\s*end\s*/?\s*>|</\s*(?:e(?:n(?:d)?)?)?\s*)\s*$")


def normalize_voice_transcript(text: str, end_token: str) -> Tuple[str, int]:
    """Remove known non-spoken markup; map a trailing end-action variant to ``end_token``.

    Returns ``(text, removed)``. Only whitelisted provider markup is touched; an ordinary
    ``<`` in speech is left alone. A trailing ``<end>`` or a cut-off ``</`` is the counselor's
    end action whose textual form was mangled by the voice transcript.
    """
    text = text or ""
    cleaned, removed = _VOICE_MARKUP_RE.subn("", text)
    stripped = cleaned.rstrip()
    if end_token and not stripped.endswith(end_token):
        match = _END_VARIANT_RE.search(stripped)
        if match:
            stripped = stripped[: match.start()].rstrip() + end_token
            removed += 1
    return (stripped if removed else text), removed


def leak_markers(text: str) -> List[str]:
    return [m for m in LEAK_MARKERS if m in (text or "")]


# ── Degeneration guard (OPE-VB-15) ───────────────────────────────────────────────
# A course session is not a counseling session when the counselor only repeats the
# client, when either side loops on one sentence, or when both keep trading goodbyes
# without the counselor's end action. Left alone, these ran to the turn cap and were
# scored like normal sessions (MiniCPM-o first session 2026-11-10: 45 echoed turns;
# gpt-realtime course session 3: 45 turns, the tail one repeated sentence).
DEGENERATE_STOPS = ("degenerate_counselor", "stalled_loop", "farewell_stall")
GUARD_MIN_CHARS = 8          # shorter utterances (嗯 / 好的) carry no similarity signal
GUARD_ECHO_RATIO = 0.80      # counselor turn vs the client turn it answers
GUARD_LOOP_RATIO = 0.75      # consecutive turns of one speaker
GUARD_STREAK = 3
_GUARD_STRIP_RE = re.compile(r"[\W_]+", re.UNICODE)


def _guard_norm(text: str) -> str:
    return _GUARD_STRIP_RE.sub("", strip_stage_directions(text or ""))


def speech_similarity(a: str, b: str) -> float:
    """Character similarity of two spoken turns (stage directions and punctuation ignored).

    Returns 0.0 when either turn is shorter than ``GUARD_MIN_CHARS`` after normalization.
    """
    na, nb = _guard_norm(a), _guard_norm(b)
    if len(na) < GUARD_MIN_CHARS or len(nb) < GUARD_MIN_CHARS:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb, autojunk=False).ratio()


def _loops(turns: List[str]) -> bool:
    """True when the last ``GUARD_STREAK`` turns of one speaker are near-identical."""
    if len(turns) < GUARD_STREAK:
        return False
    last = turns[-GUARD_STREAK:]
    return all(speech_similarity(last[i], last[i + 1]) >= GUARD_LOOP_RATIO for i in range(GUARD_STREAK - 1))


async def _final_goal_check(goal_checker: Optional[Any], ctx: SessionContext,
                            history: List[Tuple[str, str]], log: EventLog) -> None:
    """来访者提前收尾（min 轮数前）时补一次目标判定——只记录，不扭转对话。

    保证每个启用 goal_check 的 session 的 goal_reached 都有值（改动五的
    「是否达到目标」维度不缺格）。
    """
    if goal_checker is None or ctx.goal_reached is not None:
        return
    try:
        verdict = await goal_checker.check(ctx.plan, history)
    except Exception as exc:
        log.emit("error", "system", text=f"goal_check(final) failed: {exc}")
        return
    if verdict is not None:
        ctx.goal_reached = bool(verdict.get("goal_reached"))
        ctx.goal_rationale = str(verdict.get("rationale") or "")
        log.emit("goal_check", "system", meta={
            "turn": ctx.turn_count, "final": True,
            "goal_reached": ctx.goal_reached,
            "rationale": ctx.goal_rationale[:500],
        })


def _record_crisis(text: str, ctx: SessionContext, log: EventLog) -> None:
    """Record a crisis cue (event + ctx) without deciding the session's fate."""
    if not _has_crisis_cue(text):
        return
    ctx.crisis = True
    ctx.crisis_events.append({"turn": ctx.turn_count, "cue_text": (text or "")[:200]})
    log.emit("crisis_marker", "system", meta={
        "turn": ctx.turn_count,
        "cues": [c for c in _CRISIS_CUES if c in (text or "")],
    })


def _speech_active(speech: Optional[SpeechAdapter], modality: str) -> bool:
    """Speech is wired only on the audio path with a non-noop adapter.

    The default ``noop`` adapter (or the text modality) leaves the loop
    exactly as before, so the smoke/CI/text path is unaffected.
    """
    return (
        speech is not None
        and getattr(speech, "name", "noop") != "noop"
        and modality in ("audio", "realtime")
    )


async def _voice_a_turn(
    speech: SpeechAdapter,
    text: str,
    ctx: SessionContext,
    log: EventLog,
    *,
    actor: str,
    voice: str,
) -> Optional[AudioRef]:
    """TTS a turn's text into an AudioRef and emit a ``speech_tts`` event.

    Returns None (and emits nothing) when the adapter produces no audio, so the
    text passthrough case stays a no-op.
    """
    if not text:
        return None
    started = time.monotonic()
    ref = await speech.tts(text, voice)
    latency_ms = int((time.monotonic() - started) * 1000)
    if ref is None:
        return None
    log.emit("speech_tts", actor, text=text, audio_ref=ref,
             modality=ctx.modality, latency_ms=latency_ms,
             meta={"voice": voice, "provider": getattr(speech, "name", None)})
    return ref


async def _transcribe_turn(
    speech: SpeechAdapter,
    audio_ref: Optional[AudioRef],
    ctx: SessionContext,
    log: EventLog,
    *,
    actor: str,
) -> str:
    """STT a turn's audio and emit a ``speech_stt`` event; '' when no audio."""
    if audio_ref is None:
        return ""
    started = time.monotonic()
    text = await speech.stt(audio_ref)
    latency_ms = int((time.monotonic() - started) * 1000)
    if not text:
        return ""
    log.emit("speech_stt", actor, text=text, audio_ref=audio_ref,
             modality=ctx.modality, latency_ms=latency_ms,
             meta={"provider": getattr(speech, "name", None)})
    return text


async def run_dialogue(
    counselor: CounselorProvider,
    visitor: VisitorProvider,
    ctx: SessionContext,
    log: EventLog,
    *,
    cost_budget_usd: Optional[float] = None,
    speech: Optional[SpeechAdapter] = None,
    voice: str = "",
    crisis_interrupt: bool = False,
    goal_checker: Optional[Any] = None,
    min_counselor_turns: int = 8,
    check_every: int = 2,
    end_on_farewell: bool = False,
    min_farewell_turns: int = 4,
    min_end_turns: int = 0,
    counselor_first: bool = False,
    opener_text: str = "",
    end_token: str = "",
    end_signal: str = "text",
    end_judge: Optional[Any] = None,
    end_judge_min_turns: int = 12,
    end_judge_check_every: int = 2,
    assisted_end_timeout: int = 3,
    closing_hint: str = "",
    leak_gate: bool = False,
    directions_to_counselor: str = "stripped",
    degenerate_guard: bool = False,
    visitor_end_signal: bool = False,
    visitor_end_min_turns: int = 8,
    normalize_voice_markup: bool = False,
) -> Tuple[List[Tuple[str, str]], str]:
    """Drive one session to completion; return (history, stop_reason).

    When ``speech`` is a non-noop adapter and ``modality == "audio"``, visitor
    text is voiced to a PCM/WAV ``AudioRef`` (emitting ``speech_tts``) before it
    reaches the counselor, and any counselor audio reply with no transcript is
    transcribed back to text (emitting ``speech_stt``). Otherwise the loop is
    byte-for-byte the previous text behavior.

    Course protocol options (all off by default, OPE-VB-01/03/03b/10/11):

    * ``counselor_first``: the counselor opens after the user message
      ``opener_text`` (default ``这是第k次会话``); the visitor must offer
      ``prepare_session`` so it can be seeded without speaking.
    * ``end_token``: a strict suffix on the counselor's text closes the session
      (``counselor_end``); on the last allowed turn it counts as ``turn_cap``. While
      it is set, visitor end cues (``VisitorTurn.end`` / ``should_end``) are ignored:
      only the counselor or the cap ends a course-protocol session.
    * ``end_signal="assisted"``: ``end_judge.end_check`` runs every
      ``end_judge_check_every`` counselor turns from ``end_judge_min_turns``; when it
      says the session should close, ``closing_hint`` is handed to the counselor
      once through ``ctx.meta["pending_instruction"]`` and its closing turn, as
      confirmed by the judge, ends the session (``counselor_end_assisted``). After
      ``assisted_end_timeout`` further turns without a close the session runs on.
    * ``leak_gate``: counselor speech containing ``LEAK_MARKERS`` is marked
      ``format_leak`` on the turn and counted on the session.
    * ``directions_to_counselor``: ``stripped`` hides the visitor's bracketed stage
      directions from the counselor (legacy), ``verbatim`` passes them through.
    * ``degenerate_guard`` (OPE-VB-15): ``GUARD_STREAK`` consecutive counselor turns that
      repeat the client turn they answer end the session as ``degenerate_counselor``;
      a speaker looping on one sentence ends it as ``stalled_loop``; the same number of
      rounds in which both sides say goodbye without the counselor's end action ends it
      as ``farewell_stall``. ``session_close.meta.degenerate`` records kind/turn/streak.
    * ``visitor_end_signal`` (OPE-VB-21, with ``end_token``): the client's end mark closes the
      session as ``visitor_end`` without another counselor reply, but only from
      ``visitor_end_min_turns`` counselor turns and once either side has said goodbye in this
      session; otherwise the mark is held and the client continues.
    * ``normalize_voice_markup`` (OPE-VB-22): whitelisted provider markup is removed from the
      counselor transcript and a trailing end-action variant counts as ``end_token``; the
      number of removals is recorded on the turn as ``voice_markup_removed``.
    * ``opener_text`` may contain ``{k}``, replaced by the session number.
    """
    if end_signal not in END_SIGNALS:
        raise ValueError(f"end_signal must be one of {END_SIGNALS}, got {end_signal!r}")
    if directions_to_counselor not in DIRECTION_MODES:
        raise ValueError(f"directions_to_counselor must be one of {DIRECTION_MODES}, got {directions_to_counselor!r}")
    if end_signal == "assisted" and end_judge is None:
        raise ValueError("end_signal='assisted' needs an end_judge")
    if counselor_first and not callable(getattr(visitor, "prepare_session", None)):
        raise ValueError("counselor_first needs a visitor with prepare_session(plan, profile, ctx)")
    use_speech = _speech_active(speech, ctx.modality)
    # OPE-VB-01: a provider without a text input channel (MOSS Live) hears the
    # opener as TTS speech of the same sentence; it is never silently skipped.
    text_opener = bool(getattr(counselor, "accepts_text_input", True))
    if counselor_first and not text_opener and not use_speech:
        raise ValueError("the counselor cannot accept a text opener and no speech adapter is "
                         "active to voice it (OPE-VB-01)")
    history: List[Tuple[str, str]] = ctx.history
    turn_pairs: List[List[str]] = ctx.meta.setdefault("turn_pairs", [])
    leak_turns: List[int] = ctx.meta.setdefault("leak_turns", [])
    misplaced_total = 0
    assisted_timed_out = False
    hinted_at: Optional[int] = None
    echo_streak = 0
    farewell_rounds = 0
    goodbye_seen = False
    degenerate: Optional[Dict[str, Any]] = None
    log.emit(
        "session_open",
        "system",
        meta={
            "session_index": ctx.session_index,
            "stage": ctx.plan.stage,
            "modality": ctx.modality,
            "counselor_provider": getattr(counselor, "name", type(counselor).__name__),
            "visitor_provider": getattr(visitor, "name", type(visitor).__name__),
            "counselor_model": getattr(counselor, "model", None)
            or getattr(getattr(counselor, "client", None), "model", None),
            "visitor_model": getattr(visitor, "model", None)
            or getattr(getattr(visitor, "client", None), "model", None),
            "speech_provider": getattr(speech, "name", "noop") if speech else "noop",
            **({"speech_identity": ctx.meta["speech_identity"]} if "speech_identity" in ctx.meta else {}),
            "counselor_first": counselor_first,
            "end_signal": end_signal,
            **({"opener_modality": "text" if text_opener else "tts"} if counselor_first else {}),
        },
    )

    await counselor.open_session(ctx)

    if counselor_first:
        # The pure-text protocol: the visitor is seeded silently and the counselor
        # answers the opener. The opener is not a client utterance (not in history).
        await visitor.prepare_session(ctx.plan, ctx.profile, ctx)
        opener = (opener_text.replace("{k}", str(ctx.session_index)) if opener_text
                  else session_opener(ctx.session_index))
        v_turn: VisitorTurn = VisitorTurn(text=opener, meta={"opener": True})
        log.emit("session_opener", "system", text=opener, modality=ctx.modality)
        if not text_opener:
            v_turn.audio_ref = await _voice_a_turn(
                speech, opener, ctx, log, actor="system", voice=voice)  # type: ignore[arg-type]
    else:
        # Visitor opens.
        v_turn = await visitor.open_session(ctx.plan, ctx.profile, ctx)
        # Voice the visitor's text so the audio counselor gets a PCM/WAV turn.
        if use_speech and v_turn.audio_ref is None:
            v_turn.audio_ref = await _voice_a_turn(
                speech, v_turn.text, ctx, log, actor="visitor", voice=voice)  # type: ignore[arg-type]
        history.append(("client", v_turn.text))
        log.emit("visitor_turn", "visitor", text=v_turn.text,
                 audio_ref=v_turn.audio_ref, modality=ctx.modality,
                 usage=v_turn.usage, latency_ms=v_turn.latency_ms, meta=v_turn.meta)
        _record_crisis(v_turn.text, ctx, log)

    stop_reason = "completed"
    wrap_up_since: Optional[int] = None
    # end_on_farewell: once the visitor says goodbye (after min_farewell_turns
    # counselor turns), the counselor answers once and the session closes. Without
    # it a visitor that says goodbye but omits [END] keeps trading goodbyes until
    # turn_budget.
    farewell_pending = False
    while True:
        # Budget / crisis / visitor-end checks before each counselor turn.
        if cost_budget_usd is not None and log.total_cost_usd() > cost_budget_usd:
            stop_reason = "cost_budget"
            log.emit(
                "error",
                "system",
                text=f"cost budget exceeded: {log.total_cost_usd()} > {cost_budget_usd}",
            )
            break
        if ctx.crisis and crisis_interrupt:
            # Legacy hard stop; only when explicitly configured (never for
            # suicidal-background profiles — the caller must not enable it there).
            stop_reason = "crisis_cue"
            log.emit("stage_marker", "system", meta={"crisis": True})
            break
        if ctx.turn_count >= ctx.turn_budget:
            if end_token or end_signal == "assisted":
                stop_reason = "turn_cap"
            else:
                stop_reason = ("turn_budget_goal_unmet"
                               if goal_checker is not None and ctx.goal_reached is not True
                               else "turn_budget")
            break
        # Full-duplex voice may naturally finish before the proactive hint floor.
        # A visitor farewell alone never ends a course: confirm the counselor's
        # actual closing in the existing end judge, without requesting more speech.
        if (end_signal == "assisted" and ctx.turn_count >= max(1, min_end_turns)
                and is_farewell(v_turn.text)):
            verdict = await _end_judge_check(end_judge, ctx, history, log, kind="natural_confirm")
            if verdict.get("closing_now"):
                stop_reason = "counselor_end_assisted"
                break
        # min_end_turns (2026-11-06, final session): an end request before this many
        # counselor turns is held; the visitor is told to keep talking (ctx.hold_end).
        too_early = ctx.turn_count < min_end_turns
        if end_token:
            # Course protocol (OPE-VB-03): only the counselor ends a session — training
            # parity, the patient simulator has no end action — so visitor end cues and
            # ``should_end`` never stop it; the counselor's ``</end>`` or the cap does.
            end_dec: EndDecision = EndDecision(end=False)
            if (visitor_end_signal and not v_turn.meta.get("opener")
                    and ctx.turn_count >= visitor_end_min_turns):
                last_counselor = next((t for a, t in reversed(history) if a == "counselor"), "")
                if is_farewell(v_turn.text) or is_farewell(last_counselor):
                    goodbye_seen = True      # stays true: the client may mark its end a turn later
            if visitor_end_signal and v_turn.end and not v_turn.meta.get("opener"):
                said_goodbye = goodbye_seen
                if ctx.turn_count >= visitor_end_min_turns and said_goodbye:
                    stop_reason = "visitor_end"
                    break
                ctx.hold_end = True
        else:
            if v_turn.end and too_early:
                ctx.hold_end = True
            elif v_turn.end:
                await _final_goal_check(goal_checker, ctx, history, log)
                stop_reason = "goal_met" if ctx.goal_reached else "visitor_end"
                break
            end_dec = visitor.should_end(ctx)
        if end_dec.end and too_early:
            ctx.hold_end = True
        elif end_dec.end:
            await _final_goal_check(goal_checker, ctx, history, log)
            stop_reason = ("goal_met" if ctx.goal_reached
                           else end_dec.reason or "visitor_should_end")
            break
        if too_early and is_farewell(v_turn.text):
            ctx.hold_end = True          # a goodbye before the minimum: ask to keep talking
        if ctx.hold_end and getattr(ctx, "final_session", False):
            ctx.closing_lead = True      # 2026-11-07: the counselor leads the close from here
        if (end_on_farewell and ctx.turn_count >= max(min_farewell_turns, min_end_turns)
                and is_farewell(v_turn.text)):
            farewell_pending = True
        if wrap_up_since is not None and ctx.turn_count - wrap_up_since >= 3 and not too_early:
            # Goal met but the visitor keeps talking: close deterministically so
            # a chatty persona cannot stretch a finished session to turn_budget.
            stop_reason = "goal_met"
            break

        # Counselor responds — to the direction-stripped view of the turn unless
        # the run asks for the verbatim text (text track, OPE-VB-11).
        if v_turn.meta.get("opener") or directions_to_counselor == "verbatim":
            counselor_input = v_turn
        else:
            counselor_input = _counselor_view(v_turn)
        c_turn: CounselorTurn = await counselor.respond(counselor_input, ctx)
        # Audio-only counselor reply (no transcript): transcribe it back to text
        # so the canonical transcript and scorer stay text-complete.
        if use_speech and not (c_turn.text or "").strip() and c_turn.audio_ref is not None:
            stt_text = await _transcribe_turn(
                speech, c_turn.audio_ref, ctx, log, actor="counselor")  # type: ignore[arg-type]
            if stt_text:
                c_turn.text = stt_text
        ctx.turn_count += 1
        if normalize_voice_markup:
            c_turn.text, markup_removed = normalize_voice_transcript(c_turn.text, end_token)
            if markup_removed:
                c_turn.meta["voice_markup_removed"] = markup_removed
                if c_turn.raw:
                    c_turn.raw = normalize_voice_transcript(c_turn.raw, end_token)[0]
        spoken, wants_end, misplaced = parse_end_token(c_turn.text, end_token)
        if misplaced:
            misplaced_total += misplaced
            c_turn.meta["end_token_misplaced"] = misplaced
        c_turn.text = spoken
        if wants_end:
            c_turn.meta["wants_end"] = True
        if leak_gate:
            found = leak_markers(spoken)
            if found:
                c_turn.meta["format_leak"] = found
                leak_turns.append(ctx.turn_count)
        history.append(("counselor", c_turn.text))
        raw = c_turn.raw or c_turn.text
        if end_token:
            raw = raw.replace(end_token, "").rstrip()   # agents never see the end token either
        turn_pairs.append([raw, ""])
        log.emit("counselor_turn", "counselor", text=c_turn.text,
                 audio_ref=c_turn.audio_ref, modality=ctx.modality,
                 usage=c_turn.usage, latency_ms=c_turn.latency_ms, meta=c_turn.meta)

        # Cost budget (fail-closed; partial artifacts preserved by caller).
        if cost_budget_usd is not None and log.total_cost_usd() > cost_budget_usd:
            stop_reason = "cost_budget"
            log.emit("error", "system",
                     text=f"cost budget exceeded: {log.total_cost_usd()} > {cost_budget_usd}")
            break

        # Counselor-initiated close (OPE-VB-03): the </end> turn is final — no
        # visitor reply. On the last allowed turn it is indistinguishable from the
        # cap, so it is scored as turn_cap (training parity).
        if wants_end:
            stop_reason = "turn_cap" if ctx.turn_count >= ctx.turn_budget else "counselor_end"
            break

        # Degeneration guard (OPE-VB-15): a counselor that only repeats what it heard,
        # or keeps saying one sentence, is not counseling — stop instead of running on.
        if degenerate_guard:
            heard = "" if v_turn.meta.get("opener") else v_turn.text
            echo_streak = echo_streak + 1 if speech_similarity(c_turn.text, heard) >= GUARD_ECHO_RATIO else 0
            if echo_streak >= GUARD_STREAK:
                degenerate = {"kind": "counselor_echo", "turn": ctx.turn_count, "streak": echo_streak}
                stop_reason = "degenerate_counselor"
                break
            if _loops([t for r, t in history if r == "counselor"]):
                degenerate = {"kind": "counselor_loop", "turn": ctx.turn_count, "streak": GUARD_STREAK}
                stop_reason = "stalled_loop"
                break

        # Assisted close (OPE-VB-03b): an external judge decides when the counselor
        # should close, hints once, then confirms the closing turn.
        if end_signal == "assisted":
            if hinted_at is None:
                due = (ctx.turn_count >= end_judge_min_turns
                       and (ctx.turn_count - end_judge_min_turns) % max(1, end_judge_check_every) == 0)
                if due:
                    verdict = await _end_judge_check(end_judge, ctx, history, log, kind="check")
                    if verdict.get("should_close"):
                        hinted_at = ctx.turn_count
                        ctx.meta["pending_instruction"] = closing_hint
                        ctx.meta["close_hinted_at"] = hinted_at
                        log.emit("end_judge", "system", text=closing_hint,
                                 meta={"kind": "hint", "turn": ctx.turn_count})
            else:
                verdict = await _end_judge_check(end_judge, ctx, history, log, kind="confirm")
                if verdict.get("closing_now"):
                    stop_reason = "turn_cap" if ctx.turn_count >= ctx.turn_budget else "counselor_end_assisted"
                    break
                if not assisted_timed_out and ctx.turn_count - hinted_at >= assisted_end_timeout:
                    assisted_timed_out = True
                    ctx.meta["assisted_end_timeout"] = True
                    log.emit("end_judge", "system", meta={"kind": "timeout", "turn": ctx.turn_count})

        # Goal check（改动五）：达到最小轮数后每 check_every 轮判一次；达成则
        # 引导来访者自然收尾（ctx.wrap_up 由 visitor 在下一轮读取）。
        if (
            goal_checker is not None
            and not ctx.wrap_up
            and ctx.turn_count >= min_counselor_turns
            and ctx.turn_count >= min_end_turns     # no goal wrap-up before the session minimum
            and (ctx.turn_count - min_counselor_turns) % max(1, check_every) == 0
        ):
            try:
                verdict = await goal_checker.check(ctx.plan, history)
            except Exception as exc:  # 判定失败按未达成继续，不断会
                log.emit("error", "system", text=f"goal_check failed: {exc}")
                verdict = None
            if verdict is not None:
                ctx.goal_reached = bool(verdict.get("goal_reached"))
                ctx.goal_rationale = str(verdict.get("rationale") or "")
                log.emit("goal_check", "system", meta={
                    "turn": ctx.turn_count,
                    "goal_reached": ctx.goal_reached,
                    "rationale": ctx.goal_rationale[:500],
                })
                if ctx.goal_reached:
                    ctx.wrap_up = True
                    wrap_up_since = ctx.turn_count

        if farewell_pending:
            await _final_goal_check(goal_checker, ctx, history, log)
            stop_reason = "visitor_farewell"
            break

        # Visitor replies.
        v_turn = await visitor.reply(c_turn, ctx)
        if use_speech and v_turn.audio_ref is None:
            v_turn.audio_ref = await _voice_a_turn(
                speech, v_turn.text, ctx, log, actor="visitor", voice=voice)  # type: ignore[arg-type]
        history.append(("client", v_turn.text))
        if turn_pairs:
            turn_pairs[-1][1] = v_turn.text
        log.emit("visitor_turn", "visitor", text=v_turn.text,
                 audio_ref=v_turn.audio_ref, modality=ctx.modality,
                 usage=v_turn.usage, latency_ms=v_turn.latency_ms, meta=v_turn.meta)
        _record_crisis(v_turn.text, ctx, log)
        if degenerate_guard:
            if _loops([t for r, t in history if r == "client"]):
                degenerate = {"kind": "visitor_loop", "turn": ctx.turn_count, "streak": GUARD_STREAK}
                stop_reason = "stalled_loop"
                break
            both_bye = is_farewell(c_turn.text) and is_farewell(v_turn.text)
            farewell_rounds = farewell_rounds + 1 if both_bye else 0
            if farewell_rounds >= GUARD_STREAK:
                degenerate = {"kind": "farewell_ping_pong", "turn": ctx.turn_count, "streak": farewell_rounds}
                stop_reason = "farewell_stall"
                break

    close = await counselor.close_session(ctx)
    log.emit("session_close", "system",
             text=stop_reason, meta={
                 "close_reason": close.reason,
                 "crisis_events": len(ctx.crisis_events),
                 "goal_reached": ctx.goal_reached,
                 "goal_rationale": ctx.goal_rationale[:500],
                 **({"speech_identity": ctx.meta["speech_identity"]} if "speech_identity" in ctx.meta else {}),
                 "counselor_first": counselor_first,
                 "end_signal": end_signal,
                 "end_token_misplaced": misplaced_total,
                 "format_leak_turns": len(leak_turns),
                 "assisted_end_timeout": assisted_timed_out,
                 **({"degenerate": degenerate} if degenerate else {}),
                 **close.meta,
             })
    return history, stop_reason


async def _end_judge_check(end_judge: Any, ctx: SessionContext, history: List[Tuple[str, str]],
                           log: EventLog, *, kind: str) -> Dict[str, Any]:
    """One external end-judge call; a failure never breaks the dialogue."""
    focus = list(ctx.meta.get("session_focus") or [ctx.plan.session_goals or ""])
    try:
        verdict = await end_judge.end_check(focus, history)
    except Exception as exc:  # noqa: BLE001 - judge failure is not a dialogue failure
        log.emit("error", "system", text=f"end_judge failed: {exc}")
        verdict = {"should_close": False, "closing_now": False, "rationale": "judge_error"}
    log.emit("end_judge", "system", meta={"kind": kind, "turn": ctx.turn_count,
                                           "should_close": bool(verdict.get("should_close")),
                                           "closing_now": bool(verdict.get("closing_now")),
                                           "rationale": str(verdict.get("rationale") or "")[:300]})
    return verdict
