"""质量闸门插件(设计文档 §7):统一接口 check(transcript, ledger, source) -> Verdict。"""
from __future__ import annotations

from typing import Optional, Protocol

from ..contracts import Ledger, Transcript, Verdict


class Gate(Protocol):
    name: str

    async def check(self, t: Transcript, ledger: Ledger,
                    source: Optional[Transcript] = None) -> Verdict: ...
