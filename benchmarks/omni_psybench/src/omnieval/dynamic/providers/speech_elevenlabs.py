"""ElevenLabs speech adapter — optional TTS/STT (design §4.3), opt-in and gated.

Opt-in only: constructing this adapter does NOT require a key, but every call is
gated on ``ELEVENLABS_API_KEY`` presence in the process environment, read only at
call time and never stored on the instance or logged. Never invoked in the
smoke/CI/text path (the default speech provider is ``noop``).

Defaults follow the current official docs:
* TTS ``POST /v1/text-to-speech/{voice_id}`` with ``model_id=eleven_flash_v2_5``
  and query ``output_format=pcm_24000`` (PCM S16LE @24 kHz),
* STT ``POST /v1/speech-to-text`` multipart with ``model_id=scribe_v2``.

Auth header is ``xi-api-key``. ``httpx`` is imported lazily so importing this
module needs no dependency, key, or network.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from ..events import AudioRef
from .base import BaseProvider, ProviderError

_API_BASE = "https://api.elevenlabs.io"
# Sample rate implied by the pcm_24000 output format.
_PCM_RATE = 24000


class ElevenLabsSpeech(BaseProvider):
    name = "elevenlabs"

    def __init__(self, block: Optional[Dict[str, Any]] = None, cfg: Any = None) -> None:
        block = block or {}
        self.api_base = str(block.get("api_base") or _API_BASE).rstrip("/")
        # Env var *name* is configurable; the value is fetched only at call time.
        self.api_key_env = str(block.get("api_key_env") or "ELEVENLABS_API_KEY")
        self.tts_model = str(block.get("tts_model") or "eleven_flash_v2_5")
        self.stt_model = str(block.get("stt_model") or "scribe_v2")
        self.output_format = str(block.get("output_format") or "pcm_24000")
        self.default_voice = str(block.get("voice") or "21m00Tcm4TlvDq8ikWAM")
        self.language = block.get("language")  # optional ISO code for STT
        self.timeout = float(block.get("timeout") or 120.0)
        # Where TTS audio files are written (set by the runner for audio runs).
        self.audio_dir = block.get("audio_dir")
        self._fixed_audio_dir = self.audio_dir is not None
        self._sample_rate = _rate_from_format(self.output_format)

    def _require_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            # Gated on presence: fail closed, without echoing anything sensitive.
            raise ProviderError(
                f"elevenlabs speech requires {self.api_key_env} in the environment"
            )
        return key

    async def tts(self, text: str, voice: str) -> Optional[AudioRef]:
        if not text:
            return None
        import httpx

        key = self._require_key()
        voice_id = voice or self.default_voice
        url = f"{self.api_base}/v1/text-to-speech/{voice_id}"
        headers = {"xi-api-key": key, "Content-Type": "application/json"}
        params = {"output_format": self.output_format}
        body = {"text": text, "model_id": self.tts_model}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=headers, params=params, json=body)
                resp.raise_for_status()
                audio = resp.content
        except Exception as exc:
            raise ProviderError(f"elevenlabs tts failed: {type(exc).__name__}") from exc

        out_dir = Path(self.audio_dir) if self.audio_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"tts_{uuid.uuid4().hex[:10]}.pcm"
        path.write_bytes(audio)
        duration_ms = int(len(audio) / 2 / max(self._sample_rate, 1) * 1000)
        return AudioRef(path=str(path), format="pcm",
                        sample_rate=self._sample_rate, duration_ms=duration_ms)

    async def stt(self, audio: AudioRef) -> str:
        if audio is None:
            return ""
        import httpx

        key = self._require_key()
        try:
            data = Path(audio.path).read_bytes()
        except Exception:
            return ""
        url = f"{self.api_base}/v1/speech-to-text"
        headers = {"xi-api-key": key}
        files = {"file": (Path(audio.path).name, data,
                          _mime_for(audio.format))}
        form: Dict[str, str] = {"model_id": self.stt_model}
        if self.language:
            form["language_code"] = str(self.language)
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=headers, data=form, files=files)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            raise ProviderError(f"elevenlabs stt failed: {type(exc).__name__}") from exc
        return str(payload.get("text") or "").strip()


def _rate_from_format(fmt: str) -> int:
    """Extract the sample rate from a ``codec_rate[_bitrate]`` format string."""
    parts = fmt.split("_")
    for p in parts[1:]:
        if p.isdigit():
            return int(p)
    return _PCM_RATE


def _mime_for(fmt: str) -> str:
    f = (fmt or "").lower()
    if f == "wav":
        return "audio/wav"
    if f == "mp3":
        return "audio/mpeg"
    if f.startswith("pcm"):
        return "audio/l16"
    return "application/octet-stream"
