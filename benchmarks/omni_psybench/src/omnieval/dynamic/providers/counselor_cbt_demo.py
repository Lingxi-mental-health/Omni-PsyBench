"""cbt_agent_demo counselor over WebSocket (design §4.1).

Mirrors ``cbt_agent_demo/src/simulation/cbt_client.py``'s WebSocket contract as
the counselor turn channel — we play the patient (visitor) side and the CBT
agent is the counselor under test:

* connect ``{ws_url}/{user_id}`` then ``init`` → ``session_created`` (the
  service opening is retained as provenance metadata),
* each visitor turn → ``message`` → ``response`` (optionally a trailing
  ``trace`` when debug is on),
* session end → ``request_end`` → ``response`` then ``end`` → ``session_ended``.

REST is used only for the optional ``/api/v1/sessions/{user}/{session}/end``
summary (design §4.1). ``websockets`` and ``httpx`` are imported lazily so
importing this module needs no dependency, key, or network. Config carries env
var names only; secrets are never stored in config or logged.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, Optional

from ..protocols import CounselorTurn, SessionClose, SessionContext, VisitorTurn
from .base import BaseProvider, ProviderError


class CbtDemoCounselor(BaseProvider):
    name = "cbt_demo"
    modality = "text"

    def __init__(self, block: Optional[Dict[str, Any]] = None, cfg: Any = None) -> None:
        block = block or {}
        # Endpoints from config or env var *names* only; never a secret literal.
        self.ws_url = (
            block.get("ws_url")
            or os.environ.get("CBT_DEMO_WS_URL")
            or "ws://127.0.0.1:8000/ws/chat"
        )
        self.base_url = (
            block.get("base_url")
            or os.environ.get("CBT_DEMO_BASE_URL")
            or "http://127.0.0.1:8000"
        )
        self.session_type = str(block.get("session_type") or "assessment")
        self.visitor_name = str(block.get("visitor_name") or "模拟来访者")
        self.response_timeout = float(block.get("response_timeout") or 300.0)
        self.summary_timeout = float(block.get("summary_timeout") or 180.0)
        self.want_summary = bool(block.get("summary", False))
        self.debug = bool(block.get("debug", False))
        # Injectable factory for tests (fake WebSocket); default = real connect.
        self._connect = block.get("connect")
        self._user_id: Optional[str] = None
        self._session_id: Optional[str] = None
        self._ws: Any = None
        self._opening: Optional[str] = None
        self._turn = 0

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def user_id(self) -> Optional[str]:
        return self._user_id

    # -- low-level frame helpers (mirror cbt_client wire format) --
    async def _send(self, msg_type: str, payload: Dict[str, Any]) -> None:
        if self._ws is None:
            raise ProviderError("cbt_demo websocket not connected")
        await self._ws.send(
            json.dumps({"type": msg_type, "payload": payload, "debug": self.debug},
                       ensure_ascii=False)
        )

    async def _recv(self) -> Dict[str, Any]:
        import asyncio

        raw = await asyncio.wait_for(self._ws.recv(), timeout=self.response_timeout)
        return json.loads(raw)

    async def _recv_expect(self, expected: str) -> Dict[str, Any]:
        msg = await self._recv()
        mtype = msg.get("type")
        payload = msg.get("payload", {}) or {}
        if mtype == "error":
            raise ProviderError(f"cbt_demo error: {payload.get('message', msg)}")
        if mtype == "trace" and expected != "trace":
            # Tolerate an interleaved trace frame before the expected reply.
            return await self._recv_expect(expected)
        if mtype != expected:
            raise ProviderError(f"expected {expected!r}, got {mtype!r}: {payload}")
        return payload

    async def _drain_optional_trace(self) -> None:
        """Best-effort consume a trailing trace frame when debug is on."""
        if not self.debug:
            return
        import asyncio

        try:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=5.0)
            json.loads(raw)  # drop the frame; trace is not part of the transcript
        except Exception:
            return

    async def open_session(self, ctx: SessionContext) -> None:
        self._user_id = f"omnieval-{uuid.uuid4().hex[:12]}"
        self._session_id = None
        self._turn = 0
        url = f"{self.ws_url.rstrip('/')}/{self._user_id}"
        try:
            if self._connect is not None:
                self._ws = await self._connect(url)
            else:
                import websockets

                self._ws = await websockets.connect(url, max_size=None)
        except Exception as exc:  # connection failures are unrecoverable here
            raise ProviderError(f"cbt_demo connect failed: {type(exc).__name__}") from exc

        await self._send("init", {
            "session_type": self.session_type,
            "visitor_name": self.visitor_name,
        })
        created = await self._recv_expect("session_created")
        self._session_id = created.get("session_id")
        # Keep the service opening for provenance. The benchmark transport has
        # already emitted a visitor opening, so the first respond() must send
        # that visitor text to the service instead of dropping it.
        self._opening = created.get("opening_message") or None

    async def respond(self, turn: VisitorTurn, ctx: SessionContext) -> CounselorTurn:
        t0 = time.monotonic()
        await self._send("message", {"content": turn.text})
        payload = await self._recv_expect("response")
        await self._drain_optional_trace()
        latency_ms = int((time.monotonic() - t0) * 1000)
        self._turn += 1
        status = payload.get("status", {}) or {}
        meta: Dict[str, Any] = {
            "session_id": self._session_id,
            "turn_number": payload.get("turn_number", self._turn),
            "task_queue_length": status.get("task_queue_length", 0),
            "session_ending": bool(payload.get("session_ending", False)),
        }
        if self._opening:
            meta["opening_message"] = self._opening
            self._opening = None
        return CounselorTurn(text=(payload.get("content") or "").strip(),
                             latency_ms=latency_ms, meta=meta)

    async def close_session(self, ctx: SessionContext) -> SessionClose:
        reason = "completed"
        meta: Dict[str, Any] = {"session_id": self._session_id}
        if self._ws is not None:
            try:
                await self._send("request_end", {})
                end_reply = await self._recv_expect("response")
                await self._drain_optional_trace()
                meta["closing_content"] = (end_reply.get("content") or "").strip()
                await self._send("end", {})
                await self._recv_expect("session_ended")
                reason = "cbt_demo_ended"
            except Exception:
                reason = "cbt_demo_close_error"
        if self.want_summary:
            summary = await self._fetch_summary()
            if summary is not None:
                meta["summary"] = summary
        return SessionClose(reason=reason, meta=meta)

    async def _fetch_summary(self) -> Optional[Dict[str, Any]]:
        if not (self._user_id and self._session_id):
            return None
        import httpx

        url = (f"{self.base_url.rstrip('/')}/api/v1/sessions/"
               f"{self._user_id}/{self._session_id}/end")
        try:
            async with httpx.AsyncClient(timeout=self.summary_timeout) as client:
                resp = await client.post(url)
                resp.raise_for_status()
                return resp.json()
        except Exception:
            return None

    async def aclose(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            finally:
                self._ws = None
