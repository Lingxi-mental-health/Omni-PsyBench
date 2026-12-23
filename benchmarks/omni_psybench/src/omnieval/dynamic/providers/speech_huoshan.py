"""Huoshan (Volcano Engine / ByteDance openspeech) speech adapter — TTS + STT.

Opt-in only, mirroring ``speech_elevenlabs``: constructing the adapter needs no
key, every call gates on the env var at call time, and nothing sensitive is
stored or logged.

* TTS: HTTP ``POST /api/v3/tts/unidirectional`` (大模型语音合成，单向流式).
  Auth header ``x-api-key`` (env ``HUOSHAN_API_KEY``) +
  ``X-Api-Resource-Id: volc.service_type.10029``. The response is a stream of
  JSON lines whose ``data`` fields carry base64 audio; we also accept a single
  JSON body or raw audio bytes so provider-side format drift fails soft.
  Default output ``pcm`` @16 kHz so counselors get gateway-ready PCM S16LE.
* STT: WebSocket ``/api/v3/sauc/bigmodel`` (大模型流式语音识别) with the
  4-byte-header binary dialect (same protocol as
  ``counselor_assistant/therapy_assistant/services/asr/sauc_realtime.py``).
  Auth headers ``X-Api-App-Key`` (env ``SAUC_APP_KEY``) and
  ``X-Api-Access-Key`` (env ``SAUC_ACCESS_KEY``).

``httpx`` / ``websockets`` are imported lazily; importing this module needs no
dependency, key, or network.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import struct
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..events import AudioRef
from .base import BaseProvider, ProviderError

_API_BASE = "https://openspeech.bytedance.com"
_TTS_RESOURCE_ID = "volc.service_type.10029"
_ASR_RESOURCE_ID = "volc.bigasr.sauc.duration"
_DEFAULT_SPEAKER = "zh_female_wanwanxiaohe_moon_bigtts"

# ── 括号舞台指示（meta 信息）解析 ─────────────────────────────────────────────
# 来源侧（visitor LLM / 画像）允许用（…）标注停顿、哭泣等非语言 meta 信息；
# 合成时这些指示只用于辅助 TTS（情绪参数、静音插入），文字本身绝不读出。

_DIRECTION_RE = re.compile(r"[（(]([^（）()]{1,40}?)[）)]")

# 指示关键词 → 火山 bigtts emotion 枚举（仅 *_emo_* 音色支持，其余忽略）
_EMOTION_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("sad", ("哭", "哽咽", "抽泣", "难过", "低落", "委屈", "叹气", "叹了口气")),
    ("angry", ("生气", "愤怒", "恼火", "激动")),
    ("happy", ("笑", "开心", "轻松", "释然")),
    ("fear", ("害怕", "紧张", "颤抖", "慌")),
)

_PAUSE_KEYWORDS = ("沉默", "停顿", "顿了", "沉吟", "深呼吸", "没有说话")
_PAUSE_MS = 1200  # 每个停顿类指示插入的静音时长


def split_stage_directions(text: str) -> Tuple[str, List[str]]:
    """把（…）舞台指示从台词中剥离；返回 (纯台词, 指示列表)。"""
    directions: List[str] = []

    def _capture(m: "re.Match[str]") -> str:
        d = m.group(1).strip()
        if d:
            directions.append(d)
        return ""

    clean = _DIRECTION_RE.sub(_capture, text or "")
    clean = re.sub(r"[ \t]{2,}", " ", clean).strip()
    return clean, directions


def emotion_for_directions(directions: List[str]) -> Optional[str]:
    """从指示关键词映射 TTS emotion；无匹配返回 None。"""
    joined = "".join(directions)
    for emotion, keywords in _EMOTION_KEYWORDS:
        if any(k in joined for k in keywords):
            return emotion
    return None


def pause_ms_for_directions(directions: List[str]) -> int:
    """停顿类指示 → 应插入的静音毫秒数（可叠加）。"""
    return sum(_PAUSE_MS for d in directions
               if any(k in d for k in _PAUSE_KEYWORDS))

# ── SAUC binary protocol (build/parse; pure stdlib, unit-testable offline) ────

_PROTOCOL_VERSION = 0b0001
_HEADER_SIZE = 0b0001
_CLIENT_FULL_REQUEST = 0b0001
_CLIENT_AUDIO_ONLY = 0b0010
_SERVER_FULL_RESPONSE = 0b1001
_SERVER_ERROR_RESPONSE = 0b1111
_POS_SEQUENCE = 0b0001
_NEG_WITH_SEQUENCE = 0b0011
_JSON = 0b0001
_GZIP = 0b0001


def _sauc_header(message_type: int, flags: int) -> bytes:
    return bytes((
        (_PROTOCOL_VERSION << 4) | _HEADER_SIZE,
        (message_type << 4) | flags,
        (_JSON << 4) | _GZIP,
        0x00,
    ))


def build_sauc_full_request(seq: int, sample_rate: int = 16000) -> bytes:
    payload = {
        "user": {"uid": f"omnieval_{uuid.uuid4().hex[:8]}"},
        "audio": {"format": "pcm", "codec": "raw", "rate": sample_rate,
                  "bits": 16, "channel": 1},
        "request": {"model_name": "bigmodel", "enable_itn": True,
                    "enable_punc": True, "enable_ddc": True,
                    "result_type": "single", "show_utterances": True},
    }
    body = gzip.compress(json.dumps(payload).encode("utf-8"))
    out = bytearray(_sauc_header(_CLIENT_FULL_REQUEST, _POS_SEQUENCE))
    out += struct.pack(">i", seq)
    out += struct.pack(">I", len(body))
    out += body
    return bytes(out)


def build_sauc_audio_request(seq: int, segment: bytes, is_last: bool = False) -> bytes:
    flags = _NEG_WITH_SEQUENCE if is_last else _POS_SEQUENCE
    wire_seq = -seq if is_last else seq
    body = gzip.compress(segment or b"\x00\x00")
    out = bytearray(_sauc_header(_CLIENT_AUDIO_ONLY, flags))
    out += struct.pack(">i", wire_seq)
    out += struct.pack(">I", len(body))
    out += body
    return bytes(out)


def parse_sauc_response(msg: bytes) -> Tuple[int, bool, Optional[dict]]:
    """Return (code, is_last_package, payload_msg) from a server binary frame."""
    header_size = msg[0] & 0x0F
    message_type = msg[1] >> 4
    flags = msg[1] & 0x0F
    compression = msg[2] & 0x0F
    payload = msg[header_size * 4:]
    is_last = bool(flags & 0x02)
    if flags & 0x01:
        payload = payload[4:]  # skip sequence
    if message_type == _SERVER_FULL_RESPONSE:
        code = 0
        payload = payload[4:]
    elif message_type == _SERVER_ERROR_RESPONSE:
        code = struct.unpack(">i", payload[:4])[0]
        payload = payload[8:]
    else:
        return 0, is_last, None
    if not payload:
        return code, is_last, None
    if compression == _GZIP:
        try:
            payload = gzip.decompress(payload)
        except Exception:
            return code, is_last, None
    try:
        return code, is_last, json.loads(payload.decode("utf-8"))
    except Exception:
        return code, is_last, None


def collect_tts_audio(body: bytes) -> bytes:
    """Extract audio bytes from a v3 unidirectional TTS response body.

    Accepts (in order): newline-delimited JSON events with base64 ``data``
    fields, one whole-body JSON object, or raw audio bytes as-is.
    """
    import base64

    text = None
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return body
    chunks: List[bytes] = []

    def _data_of(obj: Any) -> Optional[str]:
        if not isinstance(obj, dict):
            return None
        d = obj.get("data")
        if isinstance(d, str) and d:
            return d
        inner = obj.get("result") or obj.get("payload")
        if isinstance(inner, dict) and isinstance(inner.get("data"), str):
            return inner["data"]
        return None

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        code = obj.get("code")
        if code not in (None, 0, 20000000, "0", "20000000") and not _data_of(obj):
            raise ProviderError(f"huoshan tts error event: code={code}")
        d = _data_of(obj)
        if d:
            try:
                chunks.append(base64.b64decode(d))
            except Exception:
                pass
    if chunks:
        return b"".join(chunks)
    # Whole-body JSON fallback.
    try:
        obj = json.loads(text)
        d = _data_of(obj)
        if d:
            return base64.b64decode(d)
    except json.JSONDecodeError:
        pass
    return body


class HuoshanSpeech(BaseProvider):
    name = "huoshan"

    def __init__(self, block: Optional[Dict[str, Any]] = None, cfg: Any = None) -> None:
        block = block or {}
        self.api_base = str(block.get("api_base") or _API_BASE).rstrip("/")
        # Env var *names* are configurable; values are fetched only at call time.
        self.tts_key_env = str(block.get("tts_key_env") or "HUOSHAN_API_KEY")
        self.asr_app_key_env = str(block.get("asr_app_key_env") or "SAUC_APP_KEY")
        self.asr_access_key_env = str(block.get("asr_access_key_env") or "SAUC_ACCESS_KEY")
        self.tts_resource_id = str(block.get("tts_resource_id") or _TTS_RESOURCE_ID)
        self.asr_resource_id = str(block.get("asr_resource_id") or _ASR_RESOURCE_ID)
        self.default_voice = str(block.get("voice") or _DEFAULT_SPEAKER)
        # pcm S16LE mono matches the realtime gateways' 16 kHz input path.
        self.output_format = str(block.get("output_format") or "pcm")
        self.sample_rate = int(block.get("sample_rate") or 16000)
        self.timeout = float(block.get("timeout") or 120.0)
        self.audio_dir = block.get("audio_dir")
        self._fixed_audio_dir = self.audio_dir is not None

    def _require_env(self, env_name: str) -> str:
        val = os.environ.get(env_name)
        if not val:
            raise ProviderError(f"huoshan speech requires {env_name} in the environment")
        return val

    async def tts(self, text: str, voice: str) -> Optional[AudioRef]:
        # （…）舞台指示不读出：剥离为 meta，映射成情绪参数/前置静音辅助合成。
        clean, directions = split_stage_directions(text or "")
        if not clean:
            return None
        import httpx

        key = self._require_env(self.tts_key_env)
        url = f"{self.api_base}/api/v3/tts/unidirectional"
        headers = {
            "x-api-key": key,
            "X-Api-Resource-Id": self.tts_resource_id,
            "Content-Type": "application/json",
        }
        speaker = voice or self.default_voice
        req_params: Dict[str, Any] = {
            "text": clean,
            "speaker": speaker,
            "audio_params": {
                "format": self.output_format,
                "sample_rate": self.sample_rate,
            },
        }
        emotion = emotion_for_directions(directions)
        if emotion and "_emo_" in speaker:
            req_params["additions"] = json.dumps(
                {"enable_emotion": True, "emotion": emotion, "emotion_scale": 4})
        body = {"req_params": req_params}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                audio = collect_tts_audio(resp.content)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"huoshan tts failed: {type(exc).__name__}") from exc
        if not audio:
            raise ProviderError("huoshan tts returned no audio")
        # 停顿类指示 → 台词前插入静音（仅 PCM 可无损拼接）。
        pause_ms = pause_ms_for_directions(directions)
        if pause_ms and self.output_format.startswith("pcm"):
            audio = b"\x00\x00" * int(self.sample_rate * pause_ms / 1000) + audio

        out_dir = Path(self.audio_dir) if self.audio_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = "pcm" if self.output_format.startswith("pcm") else self.output_format
        path = out_dir / f"tts_{uuid.uuid4().hex[:10]}.{ext}"
        path.write_bytes(audio)
        duration_ms = 0
        if ext == "pcm":
            duration_ms = int(len(audio) / 2 / max(self.sample_rate, 1) * 1000)
        return AudioRef(path=str(path), format=ext,
                        sample_rate=self.sample_rate, duration_ms=duration_ms)

    async def stt(self, audio: AudioRef) -> str:
        if audio is None:
            return ""
        pcm = _pcm_bytes(audio)
        if not pcm:
            return ""
        import websockets

        app_key = self._require_env(self.asr_app_key_env)
        access_key = self._require_env(self.asr_access_key_env)
        url = f"{self.api_base.replace('https://', 'wss://', 1)}/api/v3/sauc/bigmodel"
        headers = {
            "X-Api-Resource-Id": self.asr_resource_id,
            "X-Api-Request-Id": str(uuid.uuid4()),
            "X-Api-App-Key": app_key,
            "X-Api-Access-Key": access_key,
        }
        rate = int(audio.sample_rate or 16000)
        # 200 ms per segment @16 kHz S16LE.
        seg = max(1, int(rate * 2 * 0.2))
        try:
            async with websockets.connect(
                url, additional_headers=headers, max_size=10 * 1024 * 1024,
                open_timeout=self.timeout, close_timeout=10,
            ) as ws:
                await ws.send(build_sauc_full_request(1, sample_rate=rate))
                raw = await ws.recv()
                if isinstance(raw, (bytes, bytearray)):
                    code, _, _ = parse_sauc_response(bytes(raw))
                    if code != 0:
                        raise ProviderError(f"huoshan asr handshake rejected: code={code}")

                # 长音频必须边发边收：只发不收会让服务端在中途关连接。
                # result_type=single 下 result.text 是"当前句"的替换语义，
                # 完整转写要按 utterance definite 逐句累积。
                state: Dict[str, Any] = {"final": [], "partial": "", "done": False}

                async def _drain() -> None:
                    while not state["done"]:
                        raw_in = await ws.recv()
                        if not isinstance(raw_in, (bytes, bytearray)):
                            continue
                        code_in, last_in, payload = parse_sauc_response(bytes(raw_in))
                        if code_in != 0:
                            raise ProviderError(f"huoshan asr error: code={code_in}")
                        if payload:
                            result = payload.get("result") or {}
                            utts = result.get("utterances") or []
                            if utts:
                                for u in utts:
                                    text = (u.get("text") or "").strip()
                                    if text and u.get("definite"):
                                        state["final"].append(text)
                                        state["partial"] = ""
                                    elif text:
                                        state["partial"] = text
                            elif result.get("text"):
                                state["partial"] = str(result["text"])
                        if last_in:
                            state["done"] = True

                import asyncio

                reader = asyncio.create_task(_drain())
                try:
                    seq = 2
                    for off in range(0, len(pcm), seg):
                        chunk = pcm[off:off + seg]
                        is_last = off + seg >= len(pcm)
                        await ws.send(build_sauc_audio_request(seq, chunk, is_last=is_last))
                        seq += 1
                        # ~20x 实时的温和节奏，避免触发服务端流控
                        await asyncio.sleep(0.01)
                    await asyncio.wait_for(reader, timeout=self.timeout)
                except BaseException:
                    reader.cancel()
                    raise
                final_text = "".join(state["final"]) or str(state["partial"])
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"huoshan stt failed: {type(exc).__name__}") from exc
        return final_text.strip()


def _pcm_bytes(audio: AudioRef) -> bytes:
    """Read turn audio as raw PCM S16LE; strip the header when given a WAV."""
    try:
        data = Path(audio.path).read_bytes()
    except Exception:
        return b""
    fmt = (audio.format or "").lower()
    if fmt == "wav" or data[:4] == b"RIFF":
        idx = data.find(b"data")
        return data[idx + 8:] if idx >= 0 else b""
    if fmt.startswith("pcm"):
        return data
    # Compressed formats would need transcoding; fail soft with empty audio.
    return b""
