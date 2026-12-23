"""Local Qwen-Omni counselor over the open_qwenomni_chat realtime dialect
(design §4.1, §10).

Connects to a local Qwen-Omni ``/v1/realtime`` WebSocket (the dialect wrapped by
``open_qwenomni_chat/backend/app/omni_client.RealtimeUpstream``) as a client and
buffers streamed deltas into one settled :class:`CounselorTurn` per visitor
turn. Two Qwen-specific traits are honored:

* ``session.update`` must carry the served ``model`` id at the top level or the
  upstream rejects it ("Missing required field: model");
* audio may arrive as binary frames (``_binary``) as well as base64 in JSON
  events; both are buffered into the counselor turn's PCM.

Visitor input is text where supported plus the manual PCM append/commit/response
audio path. Local vLLM keys default to empty; any key is read at call time from
the environment (env var *name* only in config) and never logged. Never on the
default/smoke path. ``websockets`` is imported lazily.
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

_DEFAULT_INSTRUCTIONS = (
    "你是一位专业、共情、遵循伦理的心理咨询师，正在进行多次会谈中的一次。"
    "请只用中文、以咨询师身份自然作答，每次只说一段话，不要扮演来访者。"
)


class QwenOmniCounselor(BaseProvider):
    name = "qwen_omni"
    modality = "realtime"

    def __init__(self, block: Optional[Dict[str, Any]] = None, cfg: Any = None) -> None:
        block = block or {}
        self.ws_url = (
            block.get("ws_url")
            or os.environ.get("OMNI_WS_URL")
            or os.environ.get("OMNI_GATEWAY_URL")
            or "ws://127.0.0.1:8901/v1/realtime"
        )
        # Served model id: config wins; else resolved from the env var name.
        self.model = block.get("model") or os.environ.get("OMNI_MODEL_NAME") or "qwen3-omni"
        self.api_key_env = block.get("api_key_env") or "OMNI_API_KEY"
        self.voice = block.get("voice")
        self.instructions = block.get("instructions") or _DEFAULT_INSTRUCTIONS
        self.output_rate = int(block.get("output_rate") or 24000)
        self.turn_timeout = float(block.get("turn_timeout") or 300.0)
        self.audio_dir = block.get("audio_dir")
        self.require_output_audio = block.get("require_output_audio", False)
        if not isinstance(self.require_output_audio, bool):
            raise ValueError("require_output_audio must be a boolean")
        self.accepts_text_input = block.get("accepts_text_input", True)
        if not isinstance(self.accepts_text_input, bool):
            raise ValueError("accepts_text_input must be a boolean")
        # Bounded reconnect-and-resend for a session's first turn only: nothing has been
        # exchanged yet, so a fresh connection loses no dialogue state. Later turns never retry.
        self.opener_audio_retries = block.get("opener_audio_retries", 0)
        if type(self.opener_audio_retries) is not int or not 0 <= self.opener_audio_retries <= 10:
            raise ValueError("opener_audio_retries must be an integer between 0 and 10")
        self._session_turns = 0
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

    async def open_session(self, ctx: SessionContext) -> None:
        url = _with_model_query(str(self.ws_url), str(self.model))
        headers: Dict[str, str] = {}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            if self._connect is not None:
                self._ws = await self._connect(url, headers)
            else:
                from omnieval.dynamic.providers._ws import ws_connect

                self._ws = await ws_connect(url, headers)
        except Exception as exc:
            raise ProviderError(f"qwen_omni connect failed: {type(exc).__name__}") from exc

        # A rendered course template (transport/run_runner) replaces the legacy note prompt.
        instr = ctx.meta.get("counselor_system") or (self.instructions + counselor_session_note(ctx))
        ctx.meta["counselor_system_sent"] = instr
        session: Dict[str, Any] = {"instructions": instr, "modalities": ["text", "audio"]}
        if self.voice:
            session["voice"] = self.voice
        # Qwen-Omni requires the served model id at the top level of session.update;
        # open_qwenomni_chat 网关则从 session.model 路由多 provider（见其
        # session.configure -> resolve_model），两处都带上以兼容两种方言。
        session["model"] = self.model
        await self._send({"type": "session.update", "session": session, "model": self.model})
        self._session_turns = 0

    async def _send(self, event: Dict[str, Any]) -> None:
        if self._ws is None:
            raise ProviderError("qwen_omni websocket not connected")
        await self._ws.send(json.dumps(event, ensure_ascii=False))

    async def respond(self, turn: VisitorTurn, ctx: SessionContext) -> CounselorTurn:
        t0 = time.monotonic()
        # The final-session closing lead reaches a voice counselor the same way as a supervisor
        # hint: one unvoiced text item ahead of the client turn (the text counselor gets it as a
        # system message).
        pending = ctx.meta.pop("pending_instruction", None) or closing_lead_note(ctx) or None
        opener_retries = 0
        while True:
            try:
                text, pcm_out, usage = await self._exchange(turn, pending)
                break
            except ProviderError as exc:
                missing_audio = "missing valid PCM audio" in str(exc) or "missing_audio" in str(exc)
                if self._session_turns or not missing_audio or opener_retries >= self.opener_audio_retries:
                    raise
                opener_retries += 1
                await self.aclose()
                await self.open_session(ctx)
        self._session_turns += 1
        latency_ms = int((time.monotonic() - t0) * 1000)
        audio_ref = self._persist_audio(pcm_out, ctx) if pcm_out else None
        meta = {"provider": self.name, "model": self.model}
        if opener_retries:
            meta["opener_audio_retries"] = opener_retries
        return CounselorTurn(text=text.strip(), audio_ref=audio_ref, latency_ms=latency_ms,
                             usage=usage, meta=meta)

    async def _exchange(self, turn: VisitorTurn, pending: Any) -> "tuple[str, bytes, Any]":
        if pending:
            # Supervisor hint for the assisted close: a text item ahead of the visitor turn,
            # never voiced and never part of the transcript.
            await self._send({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": str(pending)}]},
            })
        sent_audio = False
        if turn.audio_ref is not None:
            pcm = _read_bytes(turn.audio_ref)
            if pcm:
                # 尾部补 1s 静音：云端 realtime（openai/gemini/grok）走服务端 VAD，
                # 音频戛然而止会导致 speech 段不闭合、response 为空；本地网关忽略之。
                rate = int(getattr(turn.audio_ref, "sample_rate", 16000) or 16000)
                pcm = pcm + b"\x00\x00" * rate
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
        await self._send({"type": "response.create"})
        return await self._collect_turn()

    async def _collect_turn(self) -> "tuple[str, bytes, Any]":
        import asyncio

        text_parts: List[str] = []
        pcm = bytearray()
        usage = None
        deadline = time.monotonic() + self.turn_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderError("qwen_omni turn timed out")
            try:
                raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise ProviderError("qwen_omni turn timed out") from exc
            except OSError as exc:
                raise ProviderError(f"qwen_omni connection failed ({type(exc).__name__})") from exc
            except Exception as exc:
                # websockets raises ConnectionClosed (not an OSError) when the gateway drops the
                # socket; the course loop only records ProviderError as a failed session.
                if type(exc).__name__.startswith("ConnectionClosed"):
                    raise ProviderError(f"qwen_omni connection closed ({type(exc).__name__})") from exc
                raise
            if isinstance(raw, (bytes, bytearray)):
                # Some Qwen-Omni servers stream audio as raw binary frames.
                pcm.extend(raw)
                continue
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            t = evt.get("type", "")
            if t in ("response.audio_transcript.delta",
                     "response.output_audio_transcript.delta",
                     "response.text.delta", "response.output_text.delta"):
                text_parts.append(evt.get("delta") or evt.get("text") or "")
            elif t in ("response.audio_transcript.done",
                       "response.output_audio_transcript.done"):
                done_text = evt.get("transcript") or evt.get("text")
                if done_text and not text_parts:
                    text_parts.append(done_text)
            elif t in ("response.audio.delta", "response.output_audio.delta"):
                chunk = evt.get("delta")
                if isinstance(chunk, str):
                    try:
                        pcm.extend(base64.b64decode(chunk))
                    except Exception:
                        pass
            elif t == "_binary":
                data = evt.get("data")
                if isinstance(data, (bytes, bytearray)):
                    pcm.extend(data)
            elif t == "error":
                raise ProviderError(f"qwen_omni error: {evt.get('error', evt)}")
            elif t in ("response.done",):
                response = evt.get("response", {}) or {}
                usage = usage_from_openai(response.get("usage") or evt.get("usage"))
                break
        if self.require_output_audio and (not pcm or len(pcm) % 2):
            raise ProviderError("qwen_omni response missing valid PCM audio")
        return "".join(text_parts), bytes(pcm), usage

    def _persist_audio(self, pcm: bytes, ctx: SessionContext) -> Optional[AudioRef]:
        audio_dir = self.audio_dir or ctx.meta.get("audio_dir")
        if not audio_dir or not pcm:
            return None
        out_dir = Path(audio_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = ctx.turn_count + 1
        path = out_dir / f"{idx:03d}_counselor.pcm"
        path.write_bytes(pcm)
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


def _read_bytes(ref: AudioRef) -> bytes:
    try:
        return Path(ref.path).read_bytes()
    except Exception:
        return b""


def _with_model_query(url: str, model: str) -> str:
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["model"] = model
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
