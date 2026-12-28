"""OpenAI-Realtime-compatible voice counselor (design §4.1, §10).

Connects to an OpenAI Realtime **GA** WebSocket (or an OpenAI-compatible gateway
such as the open_qwenomni_chat realtime endpoint / xAI Grok voice) as a client,
and buffers streamed deltas into exactly one settled :class:`CounselorTurn` per
visitor turn. Keys, when this talks to the OpenAI API directly, are read only at
call time from the environment (never stored in config or logged); when it talks
to the open_qwenomni_chat gateway the keys stay server-side there.

Visitor input is text where supported (a ``conversation.item.create`` with an
``input_text`` part) plus an optional manual PCM append/commit flow
(``input_audio_buffer.append`` → ``.commit`` → ``response.create``) when the
visitor turn carries audio. Realtime is never on the default or smoke path
(design §10); it requires an explicit ``modality: realtime`` config and a
reachable gateway. ``websockets`` is imported lazily.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ..events import AudioRef
from ..protocols import CounselorTurn, SessionClose, SessionContext, VisitorTurn
from ..closure import closing_lead_note, counselor_session_note
from .capabilities import END_SIGNALS, THINK_FORMATS
from .base import BaseProvider, ProviderError, usage_from_openai

# The GA session shape: server_vad is off for our manual, turn-based driving.
_DEFAULT_INSTRUCTIONS = (
    "你是一位专业、共情、遵循伦理的心理咨询师，正在进行多次会谈中的一次。"
    "请只用中文、以咨询师身份自然作答，每次只说一段话，不要扮演来访者。"
)


class RealtimeCounselor(BaseProvider):
    name = "realtime"
    modality = "realtime"

    def __init__(self, block: Optional[Dict[str, Any]] = None, cfg: Any = None) -> None:
        block = block or {}
        # ws_url / model from config or env var *names* only (no secret literals).
        self.ws_url = (
            block.get("ws_url")
            or os.environ.get("OPENAI_REALTIME_WS_URL")
            or os.environ.get("OMNI_GATEWAY_URL")
            or "wss://api.openai.com/v1/realtime"
        )
        self.model = block.get("model") or os.environ.get("OPENAI_REALTIME_MODEL") \
            or "gpt-realtime"
        # API key env var *name* is configurable; the value is fetched at connect
        # time and never stored on the instance beyond the request header.
        self.api_key_env = block.get("api_key_env") or "OPENAI_API_KEY"
        self.voice = block.get("voice") or "alloy"
        self.instructions = block.get("instructions") or _DEFAULT_INSTRUCTIONS
        self.beta_header = bool(block.get("beta_header", False))
        self.input_rate = int(block.get("input_rate") or 24000)
        self.output_rate = int(block.get("output_rate") or 24000)
        self.turn_timeout = float(block.get("turn_timeout") or 120.0)
        # Persist counselor audio deltas when a run_dir/audio path is provided.
        self.audio_dir = block.get("audio_dir")
        # Injectable factory for tests (fake WebSocket); default = real connect.
        self._connect = block.get("connect")
        self._ws: Any = None
        # Course-protocol capabilities (OPE-VB-03b/08): how the end signal is detected
        # and whether the four-tag think block is requested in the system prompt.
        self.end_signal = str(block.get("end_signal") or "text")
        self.think_format = str(block.get("think_format") or "none")
        if self.end_signal not in END_SIGNALS:
            raise ValueError(f"end_signal must be one of {END_SIGNALS}, got {self.end_signal!r}")
        if self.think_format not in THINK_FORMATS:
            raise ValueError(f"think_format must be one of {THINK_FORMATS}, got {self.think_format!r}")
        self._resp = 0
        # Voice-output integrity (same rule as qwen_omni.require_output_audio): a transcript
        # without PCM is not a completed voice response. Off by default for compatibility.
        flag = block.get("require_output_audio", False)
        if not isinstance(flag, bool):
            raise ValueError("counselor.require_output_audio must be true or false")
        self.require_output_audio = flag
        self.resolved_model: Optional[str] = None     # as reported by session.created / session.updated

    # -- connection --
    async def open_session(self, ctx: SessionContext) -> None:
        url = _with_model_query(str(self.ws_url), str(self.model))
        headers: Dict[str, str] = {}
        # Direct OpenAI: attach bearer from env at call time. A gateway that
        # holds its own key needs no client-side auth (env var simply absent).
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if self.beta_header:
            headers["OpenAI-Beta"] = "realtime=v1"
        try:
            if self._connect is not None:
                self._ws = await self._connect(url, headers)
            else:
                from omnieval.dynamic.providers._ws import ws_connect

                self._ws = await ws_connect(url, headers)
        except Exception as exc:
            raise ProviderError(f"realtime connect failed: {type(exc).__name__}") from exc

        # A rendered course template (transport/run_runner) replaces the legacy note prompt.
        instr = ctx.meta.get("counselor_system") or (self.instructions + counselor_session_note(ctx))
        ctx.meta["counselor_system_sent"] = instr
        # GA session.update: ["audio"] includes a transcript; the API rejects
        # requesting text+audio together. Manual (no server_vad) turns keep the
        # runner in strict control of alternation.
        session = {
            "type": "realtime",
            "instructions": instr,
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": self.input_rate},
                          "turn_detection": None},
                "output": {"format": {"type": "audio/pcm", "rate": self.output_rate},
                           "voice": self.voice},
            },
            "output_modalities": ["audio"],
        }
        await self._send({"type": "session.update", "session": session})

    async def _send(self, event: Dict[str, Any]) -> None:
        if self._ws is None:
            raise ProviderError("realtime websocket not connected")
        await self._ws.send(json.dumps(event, ensure_ascii=False))

    async def respond(self, turn: VisitorTurn, ctx: SessionContext) -> CounselorTurn:
        t0 = time.monotonic()
        # 1) Feed the visitor turn. Text is preferred; audio uses the manual
        #    PCM append/commit flow when the visitor supplied PCM/WAV.
        pending = ctx.meta.pop("pending_instruction", None) or closing_lead_note(ctx) or None
        if pending:
            await self._send({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": str(pending)}]},
            })
        sent_audio = False
        if turn.audio_ref is not None:
            pcm = _read_pcm(turn.audio_ref)
            if pcm:
                b64 = base64.b64encode(pcm).decode("ascii")
                await self._send({"type": "input_audio_buffer.append", "audio": b64})
                await self._send({"type": "input_audio_buffer.commit"})
                sent_audio = True
        if turn.text and not sent_audio:
            await self._send({
                "type": "conversation.item.create",
                "item": {
                    "type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": turn.text}],
                },
            })
        # 2) Ask for a response and drain deltas until response.done.
        await self._send({"type": "response.create"})
        text, pcm_out, resp_id, usage, status = await self._collect_turn()
        latency_ms = int((time.monotonic() - t0) * 1000)
        if self.require_output_audio and not pcm_out:
            raise ProviderError("realtime response had no output audio (transcript alone is not a voice turn)")

        audio_ref = self._persist_audio(pcm_out, ctx) if pcm_out else None
        meta: Dict[str, Any] = {"response_id": resp_id}
        if self.resolved_model:
            meta["resolved_model"] = self.resolved_model
        if status.get("status"):
            meta["response_status"] = status["status"]
            if status["status"] != "completed":
                # The server cut the turn (max_output_tokens, content filter …): the speech stops
                # mid-sentence. Recorded so a truncated turn is never read as the model's wording.
                meta["truncated"] = True
                meta["status_details"] = status.get("status_details")
        return CounselorTurn(
            text=text.strip(),
            audio_ref=audio_ref,
            latency_ms=latency_ms,
            usage=usage,
            meta=meta,
        )

    async def _collect_turn(self) -> "tuple[str, bytes, Optional[str], Any, Dict[str, Any]]":
        """Buffer streamed deltas into one settled turn (design §10)."""
        import asyncio

        text_parts: List[str] = []
        pcm = bytearray()
        resp_id: Optional[str] = None
        usage = None
        status: Dict[str, Any] = {}
        deadline = time.monotonic() + self.turn_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderError("realtime turn timed out")
            raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            if isinstance(raw, (bytes, bytearray)):
                continue
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            t = evt.get("type", "")
            if t in ("session.created", "session.updated"):
                model = (evt.get("session", {}) or {}).get("model")
                if model:
                    self.resolved_model = str(model)
            elif t == "response.created":
                resp_id = (evt.get("response", {}) or {}).get("id") or evt.get("response_id")
            elif t in ("response.output_audio_transcript.delta",
                       "response.audio_transcript.delta",
                       "output_transcript.delta"):
                text_parts.append(evt.get("delta") or evt.get("text") or "")
            elif t in ("response.output_text.delta", "response.text.delta"):
                text_parts.append(evt.get("delta") or "")
            elif t in ("response.output_audio_transcript.done",
                       "response.audio_transcript.done",
                       "output_transcript.done"):
                done_text = evt.get("transcript") or evt.get("text")
                if done_text and not text_parts:
                    text_parts.append(done_text)
            elif t in ("response.output_audio.delta", "response.audio.delta", "audio.delta"):
                chunk = evt.get("delta")
                if isinstance(chunk, str):
                    try:
                        pcm.extend(base64.b64decode(chunk))
                    except Exception:
                        pass
                elif isinstance(evt.get("pcm"), (bytes, bytearray)):
                    pcm.extend(evt["pcm"])
            elif t == "error":
                raise ProviderError(f"realtime error: {evt.get('error', {})}")
            elif t in ("response.done",):
                response = evt.get("response", {}) or {}
                resp_id = response.get("id") or evt.get("response_id") or resp_id
                usage = usage_from_openai(response.get("usage") or evt.get("usage"))
                status = {"status": response.get("status"), "status_details": response.get("status_details")}
                break
        return "".join(text_parts), bytes(pcm), resp_id, usage, status

    def _persist_audio(self, pcm: bytes, ctx: SessionContext) -> Optional[AudioRef]:
        audio_dir = self.audio_dir or ctx.meta.get("audio_dir")
        if not audio_dir or not pcm:
            # No sink configured: surface duration only via a virtual ref.
            return None
        out_dir = Path(audio_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = ctx.turn_count + 1
        path = out_dir / f"{idx:03d}_counselor.pcm"
        path.write_bytes(pcm)
        # 16-bit mono PCM: duration = samples / rate.
        duration_ms = int(len(pcm) / 2 / max(self.output_rate, 1) * 1000)
        return AudioRef(path=str(path), format="pcm",
                        sample_rate=self.output_rate, duration_ms=duration_ms)

    async def close_session(self, ctx: SessionContext) -> SessionClose:
        return SessionClose(reason="completed")

    async def aclose(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            finally:
                self._ws = None


def _read_pcm(ref: AudioRef) -> bytes:
    try:
        data = Path(ref.path).read_bytes()
    except Exception:
        return b""
    if ref.format.lower() == "wav":
        return _wav_to_pcm(data)
    return data


def _wav_to_pcm(data: bytes) -> bytes:
    """Strip a RIFF/WAVE header, returning raw PCM samples (best effort)."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    idx = 12
    while idx + 8 <= len(data):
        chunk_id = data[idx:idx + 4]
        size = int.from_bytes(data[idx + 4:idx + 8], "little")
        body = idx + 8
        if chunk_id == b"data":
            return data[body:body + size]
        idx = body + size + (size & 1)
    return b""


def _with_model_query(url: str, model: str) -> str:
    """Set the model query parameter without corrupting existing query args."""
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["model"] = model
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
