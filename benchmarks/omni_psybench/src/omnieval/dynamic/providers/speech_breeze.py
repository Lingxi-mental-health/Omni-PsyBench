"""Breeze TTS 2: design one profile voice, then clone it without turn directions.

Official multipart API returns mono 24 kHz s16le PCM. Reference assets are
runtime data; manifests contain identities/hashes, never the patient profile.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator, Dict, Optional
from urllib.parse import urlsplit
import uuid

from ..events import AudioRef
from ..profiles.profile_spec import ProfileSpec
from ..protocols import SessionContext
from .base import BaseProvider, ProviderError
from .speech_qwen_local import QwenLocalSpeech, resample_pcm_s16le, wav_bytes_from_pcm

REFERENCE_TEXT = "你好，今天我想慢慢说说最近的生活。我们可以先从一件普通的小事开始，再一起把事情说清楚。"
SCHEMA = "breeze-profile-voice/v1"
_MAX_AUDIO_BYTES = 24000 * 2 * 120


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _encoded(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def voice_description(profile: ProfileSpec) -> str:
    """Only explicit voice traits and age/gender; no clinical or identity text."""
    info = profile.client_info
    traits = info.get("static_traits") or {}
    if not isinstance(traits, dict):
        raise ValueError("profile.static_traits must be an object")
    explicit = traits.get("voice_description") or info.get("voice_description")
    if explicit:
        if not isinstance(explicit, str) or len(explicit) > 500:
            raise ValueError("voice_description must be text of at most 500 characters")
        return explicit.strip()
    age = traits.get("age", info.get("age"))
    # Do not forward arbitrary free-form fields as instructions.
    age_text = f"约{age}岁，" if str(age).isdigit() and 1 <= int(age) <= 120 else "成年，"
    gender = str(traits.get("gender", info.get("gender")) or "").lower()
    gender_text = {"女": "女性", "女性": "女性", "female": "女性", "男": "男性", "男性": "男性", "male": "男性"}.get(gender, "人物")
    return f"{age_text}{gender_text}声音。普通话，清晰自然的日常口语，中性平稳语气，中等语速，不夸张表演。"


def _atomic(path: Path, data: bytes) -> None:
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@asynccontextmanager
async def _lock(path: Path, timeout: float) -> AsyncIterator[None]:
    """POSIX advisory lock, released by the OS even after a killed process."""
    import fcntl

    with path.open("a+b") as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ProviderError("Breeze reference cache lock timed out")
                await asyncio.sleep(0.1)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class BreezeSpeech(BaseProvider):
    name = "breeze"

    def __init__(self, block: Optional[Dict[str, Any]] = None, cfg: Any = None, *, transport: Any = None) -> None:
        self.block = dict(block or {})
        self.tts_url = str(self.block.get("tts_url") or os.getenv("BREEZE_TTS_URL") or "").rstrip("/")
        parsed = urlsplit(self.tts_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Breeze requires speech.tts_url / BREEZE_TTS_URL as an HTTP(S) service URL without credentials")
        self.timeout = float(self.block.get("timeout", 300))
        if not math.isfinite(self.timeout) or not 0 < self.timeout <= 1800:
            raise ValueError("speech.timeout must be in (0, 1800]")
        self.sample_rate = self.block.get("sample_rate", 24000)
        if isinstance(self.sample_rate, bool) or self.sample_rate not in (16000, 24000):
            raise ValueError("Breeze speech.sample_rate must be 16000 or 24000")
        self.voice_seed = self.block.get("voice_seed", 42)
        if not isinstance(self.voice_seed, int) or isinstance(self.voice_seed, bool) or not 0 <= self.voice_seed < 2**31:
            raise ValueError("speech.voice_seed must be an integer in [0, 2**31)")
        self.description = self.block.get("voice_description")
        if self.description is not None and (not isinstance(self.description, str) or not self.description.strip() or len(self.description) > 500):
            raise ValueError("speech.voice_description must be non-empty text up to 500 characters")
        self.audio_dir = self.block.get("audio_dir")
        self._fixed_audio_dir = self.audio_dir is not None
        self._transport = transport
        self._reference: Optional[Path] = None
        self._identity: Optional[Dict[str, Any]] = None

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        import httpx

        async def call() -> Any:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                while True:
                    response = await client.request(method, self.tts_url + path, **kwargs)
                    if response.status_code == 409:
                        await asyncio.sleep(0.5)
                        continue
                    response.raise_for_status()
                    return response
        try:
            return await asyncio.wait_for(call(), timeout=self.timeout)
        except Exception as exc:
            raise ProviderError(f"Breeze {method} {path} failed: {type(exc).__name__}") from exc

    async def _model_digest(self) -> str:
        response = await self._request("GET", "/v1/model")
        try:
            digest = response.json()["model_digest"]
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid digest")
            return digest
        except (ValueError, TypeError, KeyError) as exc:
            raise ProviderError("Breeze /v1/model must report a SHA-256 model_digest") from exc

    async def _synthesize(self, text: str, *, expected_digest: str, instruction: Optional[str] = None, reference: Optional[bytes] = None) -> bytes:
        if await self._model_digest() != expected_digest:
            raise ProviderError("Breeze model changed before synthesis")
        data = {"text": text, "seed": str(self.voice_seed), "cfg_scale": "4" if instruction else "1"}
        files = None
        if instruction:
            data["instruction"] = instruction
        if reference is not None:
            data["ref_text"] = REFERENCE_TEXT
            files = {"ref_audio": ("reference.wav", reference, "audio/wav")}
        response = await self._request("POST", "/v1/audio/speech", data=data, files=files)
        if await self._model_digest() != expected_digest:
            raise ProviderError("Breeze model changed during synthesis")
        pcm = response.content
        if (response.headers.get("X-Sample-Rate") != "24000"
                or response.headers.get("X-Sample-Format") != "s16le"
                or response.headers.get("Content-Type", "").split(";")[0] != "audio/pcm"
                or not pcm or len(pcm) % 2 or len(pcm) > _MAX_AUDIO_BYTES):
            raise ProviderError("Breeze returned invalid or oversized 24 kHz s16le PCM")
        return pcm

    async def prepare_session(self, ctx: SessionContext) -> None:
        """Bind or reuse a hash-verified profile voice before any dialogue audio."""
        self._reference = None
        self._identity = None
        run_root = Path(ctx.meta["run_root"])
        cache_root = Path(self.block.get("voice_cache_root") or os.getenv("BREEZE_VOICE_CACHE_ROOT") or run_root / "voice_cache")
        cache_root.mkdir(parents=True, exist_ok=True)
        bindings = run_root / "voice_bindings"
        bindings.mkdir(parents=True, exist_ok=True)
        profile_hash = _sha(ctx.profile.profile_id.encode("utf-8"))
        description = self.description or voice_description(ctx.profile)
        model_digest = await self._model_digest()
        key = {"schema": SCHEMA, "profile_sha256": profile_hash, "model_digest": model_digest,
               "instruction_sha256": _sha(description.encode("utf-8")),
               "reference_text_sha256": _sha(REFERENCE_TEXT.encode("utf-8")), "voice_seed": self.voice_seed}
        voice_id = _sha(_encoded(key))
        target = cache_root / voice_id
        binding = bindings / (profile_hash + ".json")
        async with _lock(cache_root / (profile_hash + ".lock"), self.timeout):
            try:
                binding_exists = binding.exists()
                previous = json.loads(binding.read_text()) if binding_exists else None
                if binding_exists and not isinstance(previous, dict):
                    raise ProviderError("Breeze reference binding is corrupt")
                if previous is not None and (not isinstance(previous, dict) or previous.get("voice_id") != voice_id):
                    raise ProviderError("Breeze voice identity changed within this run; use a new run directory")
                manifest_path = target / "manifest.json"
                if target.exists():
                    manifest = json.loads(manifest_path.read_text())
                    reference = (target / "reference.wav").read_bytes()
                    transcript = (target / "reference.txt").read_text(encoding="utf-8")
                    if (manifest.get("key") != key or manifest.get("reference_sha256") != _sha(reference)
                            or transcript != REFERENCE_TEXT):
                        raise ProviderError("Breeze cached reference hash or identity mismatch")
                else:
                    if previous is not None:
                        raise ProviderError("Breeze bound reference is missing; refusing to redesign")
                    pcm = await self._synthesize(REFERENCE_TEXT, expected_digest=model_digest, instruction=description)
                    reference = wav_bytes_from_pcm(pcm, 24000)
                    manifest = {"key": key, "reference_sha256": _sha(reference)}
                    # Publish the whole reference directory atomically; interrupted temp dirs are never reused.
                    temporary = cache_root / (voice_id + ".tmp-" + uuid.uuid4().hex)
                    temporary.mkdir()
                    _atomic(temporary / "reference.wav", reference)
                    _atomic(temporary / "reference.txt", REFERENCE_TEXT.encode("utf-8"))
                    _atomic(temporary / "manifest.json", _encoded(manifest))
                    os.replace(temporary, target)
                identity = {"provider": self.name, "voice_id": voice_id, "model_digest": model_digest,
                            "reference_sha256": manifest["reference_sha256"],
                            "reference_path": str((target / "reference.wav").resolve()),
                            "instruction_sha256": key["instruction_sha256"], "per_turn_instruction": False}
                if previous is not None and previous != identity:
                    raise ProviderError("Breeze bound reference metadata changed")
                _atomic(binding, _encoded(identity))
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                raise ProviderError("Breeze reference cache is corrupt or unreadable") from exc
        self._reference, self._identity = target / "reference.wav", identity
        if not self._fixed_audio_dir:
            self.audio_dir = ctx.meta["audio_dir"]
        ctx.meta["speech_identity"] = dict(identity)

    async def tts(self, text: str, voice: str) -> Optional[AudioRef]:
        if self._reference is None or self._identity is None:
            raise ProviderError("Breeze requires prepare_session before TTS")
        # Strip nested stage directions of any length, including an unclosed opener.
        pairs = {"(": ")", "（": "）", "[": "]", "【": "】"}
        stack: list[str] = []
        spoken: list[str] = []
        for char in text or "":
            if char in pairs:
                stack.append(pairs[char])
            elif stack:
                if char == stack[-1]:
                    stack.pop()
            elif char not in pairs.values():
                spoken.append(char)
        clean = "".join(spoken).strip()
        if not clean:
            return None
        if voice:
            raise ProviderError("Breeze uses the profile reference; speech.voice must be empty")
        reference = self._reference.read_bytes()
        if _sha(reference) != self._identity["reference_sha256"]:
            raise ProviderError("Breeze reference changed during the session")
        pcm = await self._synthesize(clean, expected_digest=self._identity["model_digest"], reference=reference)
        pcm = resample_pcm_s16le(pcm, 24000, self.sample_rate)
        out = Path(self.audio_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"breeze_{uuid.uuid4().hex}.wav"
        _atomic(path, wav_bytes_from_pcm(pcm, self.sample_rate))
        return AudioRef(path=str(path), format="wav", sample_rate=self.sample_rate,
                        duration_ms=int(len(pcm) * 1000 / (2 * self.sample_rate)))

    async def stt(self, audio: AudioRef) -> str:
        """Optional ASR fallback; Breeze itself is TTS only."""
        return await QwenLocalSpeech(self.block).stt(audio)
