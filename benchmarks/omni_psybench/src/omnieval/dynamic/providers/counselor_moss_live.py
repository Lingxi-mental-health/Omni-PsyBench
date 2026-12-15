"""MOSS Live native WebSocket speech counselor.

Protocol: https://platform.moss.cn/docs/reference/moss-live/
Headless playback consumes output at its real 48 kHz duration before receipts.
No patient profile, hidden reasoning, or canonical visitor text is uploaded.

Course protocol (OPE-VB-01/03b/08): the rendered course template replaces the
default instructions; the service caps cumulative instructions at 16000 Unicode
characters, so a longer template fails before connecting and is never truncated.
MOSS has no text input, so the transport voices the session opener; the assisted
closing hint is added with ``session.instructions.append``.
"""
from __future__ import annotations

import asyncio
from collections import deque
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Optional
import wave

from ..protocols import CounselorTurn, SessionClose, SessionContext, VisitorTurn
from .base import BaseProvider, ProviderError
from .capabilities import END_SIGNALS
from ..closure import closing_lead_note, counselor_session_note
from .counselor_realtime import _DEFAULT_INSTRUCTIONS, _with_model_query

# Service limits (https://platform.moss.cn/docs/reference/moss-live/, read 2026-11-10).
MAX_INSTRUCTION_CHARS = 16000      # cumulative session instructions, Unicode characters
MAX_APPEND_CHARS = 2000            # one session.instructions.append


def _safe_connection_error(exc: BaseException) -> str:
    """Keep handshake status diagnostics without echoing URLs, headers or bodies."""
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    if status is None:
        status = getattr(exc, 'status_code', None)
    suffix = f', status_code={status}' if type(status) is int and 100 <= status <= 599 else ''
    return type(exc).__name__ + suffix


def _socket_is_closed(ws: Any) -> bool:
    """Recognize modern websockets state and legacy connection close signals."""
    state = getattr(ws, 'state', None)
    return (getattr(state, 'name', None) in ('CLOSING', 'CLOSED')
            or getattr(ws, 'closed', False) is True
            or getattr(ws, 'close_code', None) is not None)


class _AbortedResponse(ProviderError):
    """Terminal abort before any completed segment of this visitor turn."""


class MossLiveCounselor(BaseProvider):
    name = "moss_live"
    modality = "realtime"
    output_rate = 48000
    accepts_text_input = False     # audio only: the transport voices the course opener

    def __init__(self, block: Optional[dict[str, Any]] = None, cfg: Any = None) -> None:
        block = block or {}
        self.ws_url = block.get("ws_url") or os.environ.get("MOSS_LIVE_WS_URL") or "wss://api.mosi.cn/v1/realtime"
        self.model = block.get("model") or "moss-live-1.0"
        self.api_key_env = block.get("api_key_env") or "MOSS_API_KEY"
        self.instructions = block.get("instructions") or _DEFAULT_INSTRUCTIONS
        self.turn_timeout = float(block.get("turn_timeout", 120))
        if self.turn_timeout <= 0:
            raise ValueError("moss_live turn_timeout must be positive")
        self.reconnect_interval = float(block.get("reconnect_interval", 0))
        if not math.isfinite(self.reconnect_interval) or self.reconnect_interval < 0:
            raise ValueError("reconnect_interval must be finite and non-negative")
        # A timed-out turn can be asked again on the same server session (restored by its
        # session id) instead of failing the whole session. Opt-in: the service may already
        # have heard the timed-out client audio once, so a retried turn is marked in its meta.
        self.timeout_retries = block.get("timeout_retries", 0)
        if type(self.timeout_retries) is not int or not 0 <= self.timeout_retries <= 5:
            raise ValueError("timeout_retries must be an integer between 0 and 5")
        self.aborted_retries = block.get("aborted_retries", 0)
        if type(self.aborted_retries) is not int or not 0 <= self.aborted_retries <= 5:
            raise ValueError("aborted_retries must be an integer between 0 and 5")
        self.output_idle_timeout = float(block.get("output_idle_timeout", 3))
        if not math.isfinite(self.output_idle_timeout) or self.output_idle_timeout <= 0:
            raise ValueError("output_idle_timeout must be finite and positive")
        self._session_id = None
        self._connected_at = 0.0
        self._reconnect_count = 0
        self.audio_dir = block.get("audio_dir")
        self.end_signal = str(block.get("end_signal") or "text")
        if self.end_signal not in END_SIGNALS:
            raise ValueError(f"end_signal must be one of {END_SIGNALS}, got {self.end_signal!r}")
        self.think_format = str(block.get("think_format") or "none")
        if self.think_format != "none":
            raise ValueError("moss_live has no separate text channel; think_format must be 'none'")
        self._connect = block.get("connect")
        self._ws = None
        self._instruction_chars = 0

    async def _send(self, action, **fields):
        await self._ws.send(json.dumps({"action": action, **fields}, ensure_ascii=False))

    async def _recv(self):
        raw = await self._ws.recv()
        if isinstance(raw, bytes):
            return raw
        msg = json.loads(raw)
        if msg.get("action") == "error":
            # Only surface the code: upstream messages can echo request data.
            code = ((msg.get("data") or {}).get("error") or {}).get("code", "unknown")
            raise ProviderError(f"moss_live service error ({code})")
        return msg

    async def _wait_event(self, action):
        while True:
            msg = await self._recv()
            if isinstance(msg, dict) and msg.get("action") == action:
                return msg.get("data") or {}

    async def open_session(self, ctx: SessionContext) -> None:
        # Never reuse a previous session's memory, even on the same instance.
        await self.aclose()
        # Without a rendered course template the per-session note (stage, goals, final-session
        # brief, earlier records) is appended, as for every other counselor provider.
        instructions = ctx.meta.get("counselor_system") or (self.instructions + counselor_session_note(ctx))
        ctx.meta["counselor_system_sent"] = instructions
        if len(instructions) > MAX_INSTRUCTION_CHARS:
            raise ProviderError(
                f"moss_live instructions are {len(instructions)} characters; the service limit is "
                f"{MAX_INSTRUCTION_CHARS} (the counselor template is never truncated)")
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ProviderError(f"moss_live requires {self.api_key_env}")
        from ._ws import ws_connect

        async def initialize():
            self._ws = await (self._connect or ws_connect)(
                _with_model_query(self.ws_url, self.model), {"Authorization": f"Bearer {key}"})
            await self._send("attach_session", memory_scope="session")
            attached = await self._wait_event("session_attached")
            self._session_id = attached.get("session_id")
            self._connected_at = time.monotonic()
            self._reconnect_count = 0
            await self._send("session.update", session={"instructions": instructions})
            data = await self._wait_event("session.updated")
            if data.get("error"):
                raise ProviderError("moss_live configuration rejected")
            self._instruction_chars = len(instructions)
            await self._send("mic_state", enabled=True)

        try:
            await asyncio.wait_for(initialize(), self.turn_timeout)
        except BaseException as exc:
            await self.aclose()
            if isinstance(exc, asyncio.TimeoutError):
                raise ProviderError("moss_live initialization timed out") from None
            if isinstance(exc, (ProviderError, asyncio.CancelledError)):
                raise
            raise ProviderError(f"moss_live initialization failed ({_safe_connection_error(exc)})") from None

    @staticmethod
    def _input_pcm(ref):
        if ref is None:
            raise ProviderError("moss_live requires visitor audio; configure a 16 kHz speech adapter")
        try:
            pcm = Path(ref.path).read_bytes()
            if ref.format.lower() == "wav":
                with wave.open(io.BytesIO(pcm), "rb") as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
                        raise ProviderError("moss_live requires mono 16 kHz PCM S16LE WAV")
                    pcm = wav.readframes(wav.getnframes())
            elif ref.format.lower() != "pcm" or ref.sample_rate != 16000:
                raise ProviderError("moss_live requires mono 16 kHz PCM S16LE input")
            if not pcm or len(pcm) % 2:
                raise ProviderError("moss_live input PCM is empty or truncated")
            return pcm
        except (OSError, EOFError, wave.Error):
            raise ProviderError("moss_live could not read valid visitor PCM/WAV") from None

    async def _stream_input(self, pcm, input_sent=None):
        # 20 ms frames, followed by continuous silence for server-side VAD.
        offset = 0
        while True:
            frame = pcm[offset:offset + 640] if offset < len(pcm) else b""
            offset += 640
            await self._ws.send(frame.ljust(640, b"\x00"))
            if offset >= len(pcm) and input_sent is not None:
                input_sent.set()
            await asyncio.sleep(0.02)

    async def _collect_turn(self, input_sent=None):
        text = ""
        pcm = bytearray()
        contexts = deque()
        playback = []
        active = {}
        interrupted = {}
        completed = []
        completed_text = []
        completed_audio = bytearray()
        response_active = False
        speech_active = False
        last_event_at = time.monotonic()
        last_completed = {}
        input_completed_at = None
        awaiting_replacement = False

        def result(idle=False):
            return "\n".join(completed_text), bytes(completed_audio), {
                **last_completed, "interrupted_responses": list(interrupted.values()),
                "completed_responses": completed, "completed_after_idle": idle,
            }

        async def play(previous, data, chunk):
            if previous is not None:
                await previous
            active.update(start=time.monotonic(), duration=len(chunk) / 96000)
            await asyncio.sleep(len(chunk) / 96000)
            active.clear()
            await self._send("playback.chunk.completed", **{
                k: data[k] for k in ("chunk_id", "run_id", "turn_id")})

        async def finish_playback_after(previous, data):
            if previous is not None:
                await previous
            await self._send("playback.completed", **{
                k: data[k] for k in ("run_id", "turn_id")})

        try:
            while True:
                if input_sent is not None and input_sent.is_set() and input_completed_at is None:
                    input_completed_at = time.monotonic()
                try:
                    msg = await asyncio.wait_for(self._recv(), 0.05)
                except asyncio.TimeoutError:
                    if awaiting_replacement and input_completed_at is not None and not response_active:
                        grace = min(self.turn_timeout / 2, max(15.0, self.output_idle_timeout))
                        if time.monotonic() - max(last_event_at, input_completed_at) >= grace:
                            if completed:
                                raise ProviderError("moss_live response aborted")
                            raise _AbortedResponse("moss_live response aborted")
                    if (not awaiting_replacement and input_sent is not None and input_sent.is_set() and completed
                            and not response_active and not speech_active and not contexts
                            and input_completed_at is not None
                            and time.monotonic() - max(last_event_at, input_completed_at) >= self.output_idle_timeout):
                        return result(idle=True)
                    continue
                last_event_at = time.monotonic()
                if isinstance(msg, bytes):
                    if not contexts or len(msg) % 2:
                        raise ProviderError("moss_live output audio missing context or truncated")
                    data = contexts.popleft()
                    if data.get("run_id") in interrupted:
                        continue
                    pcm.extend(msg)
                    previous = playback[-1] if playback else None
                    playback.append(asyncio.create_task(play(previous, data, msg)))
                    continue
                action, data = msg.get("action"), msg.get("data") or {}
                if data.get("run_id") in interrupted and action not in ("response.audio.context", "response.audio.stop"):
                    continue
                if action == "input.speech.started":
                    speech_active = True
                elif action == "input.speech.stopped":
                    speech_active = False
                elif action == "response.audio.started":
                    response_active = True
                elif action in ("output.transcript.updated", "output.transcript.done"):
                    text = data.get("text") or ""  # full replacement, never a delta
                elif action == "response.audio.context":
                    response_active = True
                    contexts.append(data)
                elif action == "response.audio.done":
                    # Queue the receipt without blocking the receiving loop.
                    playback.append(asyncio.create_task(finish_playback_after(playback[-1] if playback else None, data)))
                elif action == "response.audio.stop":
                    played_ms = min(time.monotonic() - active["start"], active["duration"]) * 1000 if active else 0
                    for task in playback:
                        task.cancel()
                    await asyncio.gather(*playback, return_exceptions=True)
                    await self._send("playback.stopped", run_id=data["run_id"], turn_id=data["turn_id"], played_audio_ms=int(played_ms))
                    interrupted[data["run_id"]] = {
                        "run_id": data["run_id"], "turn_id": data["turn_id"],
                        "reason": str(data.get("reason") or "unknown"),
                        "played_audio_ms": int(played_ms),
                    }
                    # Server VAD can split a visitor utterance at an internal pause.
                    # The resulting barge-in replaces this response, not the session.
                    playback.clear()
                    active.clear()
                    pcm.clear()
                    text = ""
                    response_active = False
                    continue
                elif action == "response.interrupted":
                    if data.get("run_id") in interrupted:
                        continue
                    raise ProviderError("moss_live response interrupted")
                elif action == "response.ended":
                    if data.get("run_id") in interrupted:
                        continue
                    if (data.get("status") == "aborted" and self.aborted_retries and data.get("run_id")
                            and input_sent is not None and not input_sent.is_set()):
                        # The visitor is still speaking. Wait on this socket for the answer to
                        # the remaining PCM; replay would repeat the visitor's first words.
                        interrupted[data["run_id"]] = {
                            "run_id": data["run_id"], "turn_id": data.get("turn_id"),
                            "reason": "aborted_during_input",
                        }
                        for task in playback:
                            task.cancel()
                        await asyncio.gather(*playback, return_exceptions=True)
                        playback.clear()
                        active.clear()
                        pcm.clear()
                        text = ""
                        response_active = False
                        awaiting_replacement = True
                        continue
                    if (data.get("status") == "aborted" and not completed
                            and input_sent is not None and input_sent.is_set()):
                        raise _AbortedResponse("moss_live response aborted")
                    if data.get("status") != "completed":
                        raise ProviderError(f"moss_live response {data.get('status', 'unknown')}")
                    if playback:
                        await playback[-1]
                    if contexts or (not text.strip() and not pcm):
                        raise ProviderError("moss_live incomplete or empty response")
                    response_active = False
                    last_completed = data
                    completed.append({"run_id": data.get("run_id"), "turn_id": data.get("turn_id"),
                                      "audio_bytes": len(pcm), "text_chars": len(text.strip())})
                    if text.strip():
                        completed_text.append(text.strip())
                    completed_audio.extend(pcm)
                    if input_sent is not None and not input_sent.is_set():
                        # A backchannel is not the answer to the complete visitor turn.
                        # Keep sending the input and preserve all actually completed speech.
                        playback.clear()
                        active.clear()
                        pcm.clear()
                        text = ""
                        continue
                    return result()
        finally:
            for task in playback:
                task.cancel()
            await asyncio.gather(*playback, return_exceptions=True)

    async def _append_instruction(self, content: str) -> None:
        """Add a one-off course instruction (the assisted closing hint) before the turn."""
        if len(content) > MAX_APPEND_CHARS or self._instruction_chars + len(content) > MAX_INSTRUCTION_CHARS:
            raise ProviderError(
                f"moss_live instruction append of {len(content)} characters exceeds the service limit "
                f"({MAX_APPEND_CHARS} per append, {MAX_INSTRUCTION_CHARS} cumulative)")
        await self._send("session.instructions.append", content=content)
        try:
            await asyncio.wait_for(self._wait_event("session.instructions.appended"), self.turn_timeout)
        except asyncio.TimeoutError:
            await self.aclose()
            raise ProviderError("moss_live instruction append timed out") from None
        self._instruction_chars += len(content)

    async def _rotate_connection(self):
        """Restore the same server session only at a visitor-turn boundary."""
        if not self._session_id:
            raise ProviderError("moss_live cannot restore missing session identity")
        from ._ws import ws_connect

        async def restore():
            await self.aclose()
            key = os.environ.get(self.api_key_env)
            if not key:
                raise ProviderError(f"moss_live requires {self.api_key_env}")
            self._ws = await (self._connect or ws_connect)(
                _with_model_query(self.ws_url, self.model), {"Authorization": f"Bearer {key}"})
            await self._send("attach_session", memory_scope="session", session_id=self._session_id)
            data = await self._wait_event("session_attached")
            if data.get("session_id") != self._session_id:
                raise ProviderError("moss_live restored session identity mismatch")
            await self._send("mic_state", enabled=True)
            self._connected_at = time.monotonic()
            self._reconnect_count += 1
        try:
            await asyncio.wait_for(restore(), self.turn_timeout)
        except BaseException as exc:
            await self.aclose()
            if isinstance(exc, asyncio.TimeoutError):
                raise ProviderError("moss_live session restoration timed out") from None
            if isinstance(exc, (ProviderError, asyncio.CancelledError)):
                raise
            raise ProviderError(f"moss_live session restoration failed ({_safe_connection_error(exc)})") from None

    async def respond(self, turn: VisitorTurn, ctx: SessionContext) -> CounselorTurn:
        pcm = self._input_pcm(turn.audio_ref)
        if self._ws is None:
            raise ProviderError("moss_live websocket not connected")
        if (_socket_is_closed(self._ws) or
                (self.reconnect_interval and time.monotonic() - self._connected_at >= self.reconnect_interval)):
            await self._rotate_connection()
        pending = ctx.meta.pop("pending_instruction", None) or closing_lead_note(ctx) or None
        if pending:
            await self._append_instruction(str(pending))
        started = time.monotonic()

        async def exchange():
            input_sent = asyncio.Event()
            sender = asyncio.create_task(self._stream_input(pcm, input_sent))
            receiver = asyncio.create_task(self._collect_turn(input_sent))
            try:
                done, _ = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()  # propagate send/receive failures immediately
                return receiver.result()
            finally:
                sender.cancel()
                receiver.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)

        timeouts = 0
        aborts = 0
        while True:
            try:
                text, output, data = await asyncio.wait_for(exchange(), self.turn_timeout)
                break
            except BaseException as exc:
                await self.aclose()
                if isinstance(exc, _AbortedResponse) and aborts < self.aborted_retries:
                    aborts += 1
                    await self._rotate_connection()
                    continue
                if isinstance(exc, asyncio.TimeoutError):
                    if timeouts < self.timeout_retries:
                        # Continue this session: restore the same server session and ask the
                        # turn again, instead of failing and regenerating the whole session.
                        timeouts += 1
                        await self._rotate_connection()
                        continue
                    raise ProviderError("moss_live turn timed out") from None
                if isinstance(exc, (ProviderError, asyncio.CancelledError)):
                    raise
                raise ProviderError(f"moss_live turn failed ({type(exc).__name__})") from None
        # Reuse only the existing file sink, with MOSS's fixed output rate.
        from .counselor_realtime import RealtimeCounselor
        ref = RealtimeCounselor._persist_audio(self, output, ctx) if output else None
        return CounselorTurn(text=text, audio_ref=ref, latency_ms=int((time.monotonic() - started) * 1000),
                             meta={"run_id": data.get("run_id"), "turn_id": data.get("turn_id"),
                                   "playback_mode": "headless_realtime",
                                   "reconnect_count": self._reconnect_count,
                                   "completed_after_idle": data.get("completed_after_idle", False),
                                   "interrupted_responses": data.get("interrupted_responses", []),
                                   "completed_responses": data.get("completed_responses", []),
                                   "input_audio_ms": len(pcm) / 32,
                                   **({"aborted_retries": aborts} if aborts else {}),
                                   **({"timeout_retries": timeouts} if timeouts else {})})

    async def close_session(self, ctx: SessionContext) -> SessionClose:
        await self.aclose()
        return SessionClose(reason="completed")

    async def aclose(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()
