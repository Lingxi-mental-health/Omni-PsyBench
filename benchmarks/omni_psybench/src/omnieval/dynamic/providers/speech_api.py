"""Hosted Breeze saved profile voices and OpenRouter native transcription.

Remote model aliases are recorded as aliases, never as immutable weight digests.
Cache publication and profile binding use a cross-process POSIX advisory lock.
"""
from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Optional
from urllib.parse import urlsplit
import uuid
import wave

from ..events import AudioRef
from ..protocols import SessionContext
from .base import BaseProvider, ProviderError
from .speech_breeze import REFERENCE_TEXT, _atomic, _encoded, _lock, _sha, voice_description
from .speech_qwen_local import resample_pcm_s16le, wav_bytes_from_pcm

_MAX_BYTES = 24000 * 2 * 180 + 4096


def _url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('speech API URL must be HTTP(S), without credentials, query or fragment')
    return value.rstrip('/')


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,120}', value):
        raise ProviderError('Invalid hosted voice/model identifier')
    return value


def _wav(data: bytes) -> tuple[bytes, int]:
    try:
        if not data or len(data) > _MAX_BYTES:
            raise ValueError('empty or oversized audio')
        with wave.open(io.BytesIO(data), 'rb') as reader:
            rate = reader.getframerate()
            if reader.getnchannels() != 1 or reader.getsampwidth() != 2 or rate not in (16000, 24000, 44100, 48000):
                raise ValueError('expected mono 16-bit WAV')
            frames = reader.getnframes()
            pcm = reader.readframes(frames)
            if not frames or len(pcm) != frames * 2 or frames > rate * 180:
                raise ValueError('truncated or oversized WAV')
            return pcm, rate
    except (ValueError, EOFError, wave.Error) as exc:
        raise ProviderError('Hosted speech returned invalid WAV audio') from exc


def _spoken(text: str) -> str:
    pairs = {'(': ')', '（': '）', '[': ']', '【': '】'}
    stack: list[str] = []
    result: list[str] = []
    for char in text:
        if char in pairs:
            stack.append(pairs[char])
        elif stack:
            # Half/full-width mixes such as "（叹气)" must not swallow the rest of the utterance.
            if char in pairs.values():
                stack.pop()
        elif char not in pairs.values():
            result.append(char)
    return ''.join(result).strip()


class BreezeAPISpeech(BaseProvider):
    name = 'breeze_api'

    def __init__(self, block: Optional[dict[str, Any]] = None, cfg: Any = None, *, transport: Any = None) -> None:
        self.block = dict(block or {})
        self.tts_url = _url(str(self.block.get('tts_url') or 'https://api.breeze.blue'))
        self.stt_url = _url(str(self.block.get('stt_url') or 'https://openrouter.ai/api/v1/audio/transcriptions'))
        self.tts_model = _identifier(self.block.get('tts_model', 'breeze-tts-2'))
        self.stt_model = self.block.get('stt_model', 'qwen/qwen3-asr-1.7b')
        if not isinstance(self.stt_model, str) or not re.fullmatch(r'[A-Za-z0-9_./:-]{1,200}', self.stt_model):
            raise ValueError('Invalid speech.stt_model')
        self.timeout = float(self.block.get('timeout', 180))
        if not math.isfinite(self.timeout) or not 0 < self.timeout <= 1800:
            raise ValueError('speech.timeout must be in (0, 1800]')
        self.sample_rate = self.block.get('sample_rate', 24000)
        if isinstance(self.sample_rate, bool) or self.sample_rate not in (16000, 24000):
            raise ValueError('speech.sample_rate must be 16000 or 24000')
        self.language = self.block.get('language', 'zh')
        if not isinstance(self.language, str) or not re.fullmatch('[a-z]{2}', self.language):
            raise ValueError('speech.language must be an ISO-639-1 code')
        for key in ('tts_api_key_env', 'stt_api_key_env'):
            if key in self.block and not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', str(self.block[key])):
                raise ValueError('speech API key must reference an environment variable')
        if self.block.get('voice') or any(self.block.get(k) for k in ('instructions', 'instruction', 'model_digest', 'api_key')):
            raise ValueError('Hosted speech uses fixed profile voices and env secrets, without turn instructions or weight digests')
        if self.block.get('tts_max_concurrency', 1) != 1:
            raise ValueError('Hosted speech currently supports tts_max_concurrency=1 only')
        # Off by default: hosted speech ignores proxy environment variables.
        # On hosts that reach the speech APIs only through the proxy in .env,
        # set speech.use_env_proxy: true (the route is not part of the identity).
        self.use_env_proxy = self.block.get('use_env_proxy', False)
        if not isinstance(self.use_env_proxy, bool):
            raise ValueError('speech.use_env_proxy must be true or false')
        # Optional per-request deadline for one TTS chunk. A request that stalls
        # past it is abandoned and sent again, still inside speech.timeout for
        # the whole utterance. Unset keeps one request per chunk (old behaviour).
        attempt = self.block.get('tts_attempt_timeout')
        if attempt is not None and (isinstance(attempt, bool) or not isinstance(attempt, (int, float))
                                    or not math.isfinite(attempt) or not 0 < attempt < self.timeout):
            raise ValueError('speech.tts_attempt_timeout must be a number in (0, speech.timeout)')
        self.tts_attempt_timeout = float(attempt) if attempt is not None else None
        self._generation_lock: Optional[Path] = None
        self._transport = transport
        self._identity: Optional[dict[str, Any]] = None
        self.audio_dir = self.block.get('audio_dir')

    async def _request(self, method: str, path: str, *, stt: bool = False,
                       attempt_timeout: Optional[float] = None, **kwargs: Any) -> Any:
        """One hosted speech call under ``speech.timeout``.

        ``attempt_timeout`` bounds a single HTTP exchange (send until the body is read). An
        exchange that stalls past it is abandoned and sent again. Waiting for the shared
        generation lock and a 429 ``Retry-After`` pause are outside that deadline, so a queued
        process keeps its place and the server's backoff is honoured.
        """
        import httpx
        env = self.block.get('stt_api_key_env' if stt else 'tts_api_key_env', 'OPENROUTER_API_KEY' if stt else 'BREEZE_API_KEY')
        key = os.getenv(env)
        if not key:
            raise ProviderError(f'Missing speech API credential environment variable {env}')
        headers = {'Authorization': f'Bearer {key}'} if stt else {'xi-api-key': key}
        generation = not stt and (path.endswith('/design/stream') or path.startswith('/v1/text-to-speech/'))
        last_status: Optional[int] = None
        async def call() -> Any:
            nonlocal last_status
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport, trust_env=self.use_env_proxy) as client:
                async def exchange() -> Any:
                    """The complete response, or the seconds to wait after a 429."""
                    nonlocal last_status
                    async with client.stream(method, (self.stt_url if stt else self.tts_url) + path, headers=headers, **kwargs) as response:
                        last_status = response.status_code
                        if response.status_code == 429 and (generation or stt):
                            retry_after = response.headers.get('retry-after', '1')
                            try:
                                delay = float(retry_after)
                            except ValueError:
                                try:
                                    delay = (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds()
                                except (ValueError, TypeError, OverflowError):
                                    delay = 1.0
                            if not math.isfinite(delay):
                                delay = 1.0
                            return max(0.1, delay)
                        response.raise_for_status()
                        body = bytearray()
                        async for chunk in response.aiter_bytes():
                            body.extend(chunk)
                            if len(body) > _MAX_BYTES:
                                raise ProviderError('Hosted speech response exceeds size limit')
                        return httpx.Response(response.status_code, content=bytes(body), headers={k: v for k, v in response.headers.items() if k not in ('content-encoding', 'content-length')})
                while True:
                    if attempt_timeout is None:
                        outcome = await exchange()
                    else:
                        try:
                            outcome = await asyncio.wait_for(exchange(), attempt_timeout)
                        except asyncio.TimeoutError:
                            continue  # stalled exchange; speech.timeout still bounds the whole call
                    if not isinstance(outcome, float):
                        return outcome
                    # Release the rejected HTTP response, but retain the cross-process
                    # generation lease until success or the overall request deadline.
                    await asyncio.sleep(outcome)
        async def bounded_call() -> Any:
            if generation:
                if self._generation_lock is None:
                    raise ProviderError('Hosted generation requires a shared voice cache lock')
                async with _lock(self._generation_lock, self.timeout):
                    return await call()
            return await call()
        try:
            return await asyncio.wait_for(bounded_call(), self.timeout)
        except ProviderError:
            raise
        except Exception as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', last_status)
            raise ProviderError(f'Hosted speech {method} failed: {type(exc).__name__}, status={status}') from exc

    async def prepare_session(self, ctx: SessionContext) -> None:
        self._identity = None
        run = Path(ctx.meta['run_root'])
        cache = Path(self.block.get('voice_cache_root') or run / 'voice_cache')
        cache.mkdir(parents=True, exist_ok=True)
        self._generation_lock = cache / '.hosted-generation.lock'
        bindings = run / 'voice_bindings'
        bindings.mkdir(parents=True, exist_ok=True)
        profile_hash = _sha(ctx.profile.profile_id.encode())
        description = self.block.get('voice_description') or voice_description(ctx.profile)
        if not isinstance(description, str) or not description.strip() or len(description) > 500:
            raise ValueError('speech.voice_description must contain 1–500 characters')
        key = {'schema': 'breeze-api-profile-voice/v1', 'profile_sha256': profile_hash,
               'tts_url': self.tts_url, 'tts_model': self.tts_model, 'language': self.language,
               'description_sha256': _sha(description.encode()), 'reference_text_sha256': _sha(REFERENCE_TEXT.encode())}
        target = cache / _sha(_encoded(key))
        binding = bindings / (profile_hash + '.json')
        async with _lock(cache / (profile_hash + '.lock'), self.timeout):
            try:
                if target.exists():
                    manifest = json.loads((target / 'manifest.json').read_text())
                    reference = (target / 'reference.wav').read_bytes()
                    if manifest['key'] != key or manifest['reference_sha256'] != _sha(reference):
                        raise ProviderError('Hosted voice cache identity or reference hash changed')
                    _wav(reference)
                else:
                    if binding.exists():
                        raise ProviderError('Bound hosted voice cache missing; refusing to redesign')
                    preview = await self._request('POST', '/v1/voice-previews/design/stream', json={
                        'voice_description': description, 'text': REFERENCE_TEXT,
                        'model_id': self.tts_model, 'guidance_scale': 4.0})
                    generated = _identifier(preview.headers.get('generated-voice-id'))
                    pcm = preview.content
                    if not pcm or len(pcm) % 2 or len(pcm) > _MAX_BYTES or 'audio/' not in preview.headers.get('content-type', ''):
                        raise ProviderError('Invalid hosted voice preview PCM')
                    reference = wav_bytes_from_pcm(pcm, 24000)
                    saved = await self._request('POST', f'/v1/voice-previews/{generated}/save', json={
                        'voice_name': 'Omni-profile-' + profile_hash[:16],
                        'voice_description': description, 'language_code': self.language})
                    voice_id = _identifier(saved.json()['voice_id'])
                    manifest = {'key': key, 'voice_id': voice_id, 'generated_voice_id': generated,
                                'reference_sha256': _sha(reference)}
                    temporary = cache / (target.name + '.tmp-' + uuid.uuid4().hex)
                    temporary.mkdir()
                    _atomic(temporary / 'reference.wav', reference)
                    _atomic(temporary / 'manifest.json', _encoded(manifest))
                    os.replace(temporary, target)
                identity = {'provider': self.name, 'voice_id': _identifier(manifest['voice_id']),
                            'tts_url': self.tts_url, 'tts_model': self.tts_model,
                            'stt_url': self.stt_url, 'stt_model': self.stt_model,
                            'model_identity_kind': 'hosted_alias', 'immutable_weights_verified': False,
                            'reference_sha256': manifest['reference_sha256'],
                            'reference_path': str((target / 'reference.wav').resolve()),
                            'description_sha256': key['description_sha256'], 'per_turn_instruction': False}
                if binding.exists() and json.loads(binding.read_text()) != identity:
                    raise ProviderError('Hosted speech identity changed within run; use a new run directory')
                _atomic(binding, _encoded(identity))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ProviderError('Hosted voice cache or API response is invalid') from exc
        self._identity = identity
        self.audio_dir = self.block.get('audio_dir') or ctx.meta['audio_dir']
        ctx.meta['speech_identity'] = dict(identity)

    async def tts(self, text: str, voice: str) -> Optional[AudioRef]:
        if self._identity is None:
            raise ProviderError('Hosted speech requires prepare_session before TTS')
        if voice:
            raise ProviderError('Hosted speech uses the fixed profile voice')
        if _sha(Path(self._identity['reference_path']).read_bytes()) != self._identity['reference_sha256']:
            raise ProviderError('Hosted voice reference changed during session')
        clean = _spoken(text)
        if not text.strip():
            return None
        if len(clean) > 10000:
            raise ProviderError('Hosted TTS utterance exceeds 10000-character safety limit')

        async def synthesize() -> bytes:
            chunks = bytearray()
            offset = 0
            while offset < len(clean):
                end = min(offset + 400, len(clean))
                if end < len(clean):
                    boundary = max(clean.rfind(mark, offset, end) for mark in '。！？!?；;\n')
                    if boundary >= offset:
                        end = boundary + 1
                result = await self._request('POST', '/v1/text-to-speech/' + self._identity['voice_id'],
                    attempt_timeout=self.tts_attempt_timeout,
                    params={'output_format': 'wav_24000'},
                    json={'text': clean[offset:end], 'model_id': self.tts_model, 'language_code': self.language})
                part, rate = _wav(result.content)
                chunks.extend(resample_pcm_s16le(part, rate, self.sample_rate))
                if len(chunks) > self.sample_rate * 2 * 600:
                    raise ProviderError('Hosted TTS combined audio exceeds 600-second limit')
                offset = end
            return bytes(chunks)

        try:
            # A stage-direction-only visitor turn is intentional silence, not
            # missing TTS audio. Never voice private stage directions or fall
            # back to a text-only request on the audio counselor path.
            pcm = (await asyncio.wait_for(synthesize(), self.timeout)
                   if clean else b"\x00\x00" * self.sample_rate)
        except asyncio.TimeoutError as exc:
            raise ProviderError('Hosted TTS utterance exceeded total timeout') from exc
        out = Path(self.audio_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / ('breeze_api_' + uuid.uuid4().hex + '.wav')
        _atomic(path, wav_bytes_from_pcm(pcm, self.sample_rate))
        return AudioRef(path=str(path), format='wav', sample_rate=self.sample_rate,
                        duration_ms=int(len(pcm) * 1000 / (self.sample_rate * 2)))

    async def stt(self, audio: AudioRef) -> str:
        path = Path(audio.path)
        if path.stat().st_size > _MAX_BYTES:
            raise ProviderError('ASR audio exceeds size limit')
        raw = path.read_bytes()
        if audio.format.lower() in ('pcm', 'pcm16', 's16le'):
            if isinstance(audio.sample_rate, bool) or audio.sample_rate not in (16000, 24000, 44100, 48000) or not raw or len(raw) % 2:
                raise ProviderError('Invalid native PCM audio or sample rate')
            raw = wav_bytes_from_pcm(raw, audio.sample_rate)
        elif audio.format.lower() != 'wav':
            raise ProviderError('Hosted ASR accepts native mono PCM16 or WAV only')
        _wav(raw)
        result = await self._request('POST', '', stt=True, json={
            'model': self.stt_model, 'input_audio': {'data': base64.b64encode(raw).decode('ascii'), 'format': 'wav'},
            'language': self.language})
        try:
            text = result.json()['text']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('missing transcript')
            return text.strip()
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError('OpenRouter returned missing or invalid transcription') from exc
