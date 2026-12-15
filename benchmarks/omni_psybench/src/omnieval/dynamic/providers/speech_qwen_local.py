"""Local Qwen3 speech adapter — TTS + STT，全开源本地部署，评测可复现。

对齐 ``speech_huoshan`` 的 opt-in 模式：构造无需网络/密钥，依赖 ``httpx``
懒加载；端点默认本机，可用 env 覆盖以指向独立语音机（如 server-13）。

* TTS: Qwen3-TTS-12Hz-1.7B-CustomVoice，经 vLLM-Omni OpenAI 风格
  ``POST /v1/audio/speech``。CustomVoice 用**固定内置 speaker**（vivian/serena
  女声、ryan/aiden 男声等 9 个）保证跨轮次/跨 session 的性别与音色一致性；
  ``instructions`` 字段接收自由文本情感提示。
* 括号舞台指示（（哽咽）（沉默了几秒）…）沿用 ``speech_huoshan`` 的剥离逻辑：
  文字绝不读出；情绪类指示映射为 TTS ``instructions`` 情感提示词
  （并附上指示原文），停顿类指示映射为台词前置静音。
* STT: Qwen3-ASR-1.7B，经 vLLM ``POST /v1/chat/completions``（``audio_url``
  content part，16 kHz WAV base64 data URL），回复形如
  ``<asr_lang>Chinese</asr_lang>text`` 或 ``<lang>…</lang>text``，解析后返回纯文本。

Qwen3-TTS 输出 24 kHz；管线（realtime 网关输入）需要 16 kHz PCM S16LE，
在适配器内重采样（numpy 优先，stdlib audioop 兜底）。
"""

from __future__ import annotations

import base64
import io
import os
import re
import struct
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..events import AudioRef
from .base import BaseProvider, ProviderError
from .speech_huoshan import (
    _EMOTION_KEYWORDS,
    _pcm_bytes,
    pause_ms_for_directions,
    split_stage_directions,
)

_DEFAULT_TTS_URL = "http://127.0.0.1:8022"
_DEFAULT_ASR_URL = "http://127.0.0.1:8021"


def _split_urls(value: Any) -> list:
    urls = [u.strip().rstrip("/") for u in str(value).split(",") if u.strip()]
    return urls or [_DEFAULT_TTS_URL]
_DEFAULT_SPEAKER = "vivian"  # 内置年轻女声，匹配来访者画像
_DEFAULT_LANGUAGE = "Chinese"

# 情绪 → CustomVoice instructions 情感提示词（自由文本，见 protocol/audio.py）。
_EMOTION_INSTRUCT = {
    "sad": "带着哽咽、悲伤低落的情绪",
    "angry": "带着生气、激动的情绪",
    "happy": "带着轻松、释然的情绪",
    "fear": "带着紧张、害怕、微微颤抖的情绪",
}
_MAX_INSTRUCT_LEN = 200  # 服务端 max_instructions_length=500，留足余量

# Qwen3-ASR 实测回复形如 ``language Chinese<asr_text>正文``；
# 兼容 <lang>Chinese</lang> 变体：语言标记连内容剥除，零散标签去壳。
_ASR_TEXT_MARK = "<asr_text>"
_ASR_LANG_PREFIX_RE = re.compile(r"^\s*language\s+\w{1,24}\s*", re.IGNORECASE)
_ASR_LANG_PAIR_RE = re.compile(r"<(\w{1,24})>[^<>]{0,32}</\1>")
_ASR_TAG_RE = re.compile(r"<[^<>]{0,24}>")


def instruct_for_directions(directions: List[str]) -> Optional[str]:
    """括号指示 → TTS instructions 情感提示词；无情绪类指示返回 None。

    在情绪短语基础上附带指示原文，让 TTS 尽可能贴合画像的非语言标注
    （性别/音色一致性由固定 speaker 保证，这里只调情感语气）。
    """
    if not directions:
        return None
    joined = "".join(directions)
    emotion = None
    for emo, keywords in _EMOTION_KEYWORDS:
        if any(k in joined for k in keywords):
            emotion = emo
            break
    if emotion is None:
        return None
    base = _EMOTION_INSTRUCT[emotion]
    detail = "；".join(d for d in directions if d)[:80]
    instruct = f"用{base}的语气自然地说这句话（情境：{detail}）"
    return instruct[:_MAX_INSTRUCT_LEN]


def parse_asr_text(content: str) -> str:
    """剥掉 Qwen3-ASR 回复中的 <lang>/<asr_*> 标签，返回纯转写文本。"""
    text = content or ""
    if _ASR_TEXT_MARK in text:
        text = text.split(_ASR_TEXT_MARK, 1)[1]
    else:
        text = _ASR_LANG_PREFIX_RE.sub("", text)
        text = _ASR_LANG_PAIR_RE.sub("", text)
    return _ASR_TAG_RE.sub("", text).strip()


def resample_pcm_s16le(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """PCM S16LE 单声道重采样；numpy 线性插值优先，audioop 兜底。"""
    if src_rate == dst_rate or not pcm:
        return pcm
    try:
        import numpy as np

        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float64)
        n_out = max(1, int(round(len(samples) * dst_rate / src_rate)))
        x_out = np.linspace(0.0, len(samples) - 1.0, num=n_out)
        out = np.interp(x_out, np.arange(len(samples)), samples)
        return np.clip(np.round(out), -32768, 32767).astype("<i2").tobytes()
    except ImportError:
        import audioop

        converted, _ = audioop.ratecv(pcm, 2, 1, src_rate, dst_rate, None)
        return converted


def wav_bytes_from_pcm(pcm: bytes, sample_rate: int) -> bytes:
    """PCM S16LE 单声道 → WAV 容器字节（供 ASR 的 data URL 输入）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _wav_payload_to_pcm(data: bytes) -> tuple[bytes, Optional[int]]:
    """WAV 字节 → (PCM S16LE, sample_rate)；非 RIFF 时原样返回 (data, None)。"""
    if data[:4] != b"RIFF":
        return data, None
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            rate = w.getframerate()
            pcm = w.readframes(w.getnframes())
        return pcm, rate
    except Exception:
        idx = data.find(b"data")
        if idx >= 0:
            (size,) = struct.unpack("<I", data[idx + 4 : idx + 8])
            return data[idx + 8 : idx + 8 + size], None
        return b"", None


class QwenLocalSpeech(BaseProvider):
    name = "qwen_local"

    def __init__(self, block: Optional[Dict[str, Any]] = None, cfg: Any = None) -> None:
        block = block or {}
        # 支持逗号分隔多实例（server-13 部署 2×ASR + 6×TTS），逐调用轮询。
        self._tts_urls = _split_urls(
            block.get("tts_url") or os.environ.get("QWEN_TTS_URL") or _DEFAULT_TTS_URL)
        self._asr_urls = _split_urls(
            block.get("asr_url") or os.environ.get("QWEN_ASR_URL") or _DEFAULT_ASR_URL)
        self._tts_i = 0
        self._asr_i = 0
        self.tts_model = str(block.get("tts_model") or "qwen3-tts")
        self.asr_model = str(block.get("asr_model") or "qwen3-asr")
        self.default_voice = str(block.get("voice") or _DEFAULT_SPEAKER)
        self.language = str(block.get("language") or _DEFAULT_LANGUAGE)
        # 管线（realtime 网关输入）约定 16 kHz PCM S16LE。
        self.output_format = str(block.get("output_format") or "pcm")
        self.sample_rate = int(block.get("sample_rate") or 16000)
        self.timeout = float(block.get("timeout") or 300.0)
        self.audio_dir = block.get("audio_dir")
        self._fixed_audio_dir = self.audio_dir is not None

    @property
    def tts_url(self) -> str:
        url = self._tts_urls[self._tts_i % len(self._tts_urls)]
        self._tts_i += 1
        return url

    @property
    def asr_url(self) -> str:
        url = self._asr_urls[self._asr_i % len(self._asr_urls)]
        self._asr_i += 1
        return url

    async def tts(self, text: str, voice: str) -> Optional[AudioRef]:
        # （…）舞台指示不读出：情绪类 → instructions 提示词；停顿类 → 前置静音。
        clean, directions = split_stage_directions(text or "")
        if not clean:
            return None
        import httpx

        body: Dict[str, Any] = {
            "input": clean,
            "model": self.tts_model,
            "voice": (voice or self.default_voice).lower(),
            "language": self.language,
            "task_type": "CustomVoice",
            "response_format": "wav",
        }
        instruct = instruct_for_directions(directions)
        if instruct:
            body["instructions"] = instruct
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.tts_url}/v1/audio/speech", json=body)
                resp.raise_for_status()
                payload = resp.content
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"qwen_local tts failed: {type(exc).__name__}") from exc
        pcm, src_rate = _wav_payload_to_pcm(payload)
        if not pcm:
            raise ProviderError("qwen_local tts returned no audio")
        pcm = resample_pcm_s16le(pcm, src_rate or 24000, self.sample_rate)

        pause_ms = pause_ms_for_directions(directions)
        if pause_ms:
            pcm = b"\x00\x00" * int(self.sample_rate * pause_ms / 1000) + pcm

        out_dir = Path(self.audio_dir) if self.audio_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"tts_{uuid.uuid4().hex[:10]}.pcm"
        path.write_bytes(pcm)
        duration_ms = int(len(pcm) / 2 / max(self.sample_rate, 1) * 1000)
        return AudioRef(path=str(path), format="pcm",
                        sample_rate=self.sample_rate, duration_ms=duration_ms)

    async def stt(self, audio: AudioRef) -> str:
        if audio is None:
            return ""
        pcm = _pcm_bytes(audio)
        if not pcm:
            return ""
        import httpx

        rate = int(audio.sample_rate or 16000)
        wav = wav_bytes_from_pcm(pcm, rate)
        data_url = "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")
        body = {
            "model": self.asr_model,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [{"type": "audio_url", "audio_url": {"url": data_url}}],
            }],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.asr_url}/v1/chat/completions", json=body)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"] or ""
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"qwen_local stt failed: {type(exc).__name__}") from exc
        return parse_asr_text(content)
