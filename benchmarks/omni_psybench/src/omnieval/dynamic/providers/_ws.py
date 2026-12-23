"""Lazy WebSocket connector shared by the realtime/omni counselor providers.

Mirrors ``open_qwenomni_chat/backend/app/omni_client._ws_connect``: it tolerates
the ``websockets`` library's header-kwarg rename (``additional_headers`` on >=13,
``extra_headers`` on <=12). ``websockets`` is imported lazily so importing a
provider module never forces the optional dependency to be present.
"""

from __future__ import annotations

from typing import Any, Dict


async def ws_connect(url: str, headers: Dict[str, str]) -> Any:
    import websockets

    # ping_timeout 放宽到 120s：网关在云端 realtime 长响应期间可能 >20s 不回 pong
    # （事件循环忙），默认 20s 会以 1011 keepalive ping timeout 撕掉整个 session。
    kw = dict(max_size=None, ping_interval=20, ping_timeout=120)
    try:  # websockets >= 13 (asyncio client)
        return await websockets.connect(url, additional_headers=headers, **kw)
    except TypeError:  # websockets <= 12 (legacy client)
        return await websockets.connect(url, extra_headers=headers, **kw)
