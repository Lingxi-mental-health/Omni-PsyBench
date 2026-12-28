"""No-op speech adapter (default): text passthrough (design §4.3).

Never touches audio; used on the text/default/smoke path so no TTS/STT dep or
key is required.
"""

from __future__ import annotations

from typing import Optional

from ..events import AudioRef
from .base import BaseProvider


class NoopSpeech(BaseProvider):
    name = "noop"

    async def tts(self, text: str, voice: str) -> Optional[AudioRef]:
        return None  # text stays text

    async def stt(self, audio: AudioRef) -> str:
        return ""  # no audio to transcribe on the text path
