"""Audio preparation and request content encoding."""
from __future__ import annotations

import base64
import functools
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

_log = logging.getLogger("omnieval.audio")


def _ffmpeg_exe() -> Optional[str]:
    """定位 ffmpeg：系统 PATH 优先；缺失时回退 pip 包 imageio-ffmpeg 自带的静态二进制。

    两者都没有 → None（调用方回退原文件）。装 `omnieval[audio]` 即可保证兜底可用。
    """
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except Exception:
        return None


def prepare_audio(src: Path, bitrate_k: Optional[int], cache_dir: Path,
                  sample_rate: Optional[int] = None) -> Path:
    """按需把整段音频转码为 mono/该采样率/该码率 mp3 并缓存，缩小上传体积、统一格式。

    bitrate_k 与 sample_rate 都为空 / ffmpeg 缺失 / 转码失败 → 原样返回 src（不阻塞评测）。
    """
    src = Path(src)
    if not bitrate_k and not sample_rate:
        return src
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        _log.warning("ffmpeg 不可用（系统未装且无 imageio-ffmpeg），跳过转码原样上传 %s", src)
        return src
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sr_tag = f"{sample_rate}hz" if sample_rate else "srorig"
    br_tag = f"{bitrate_k}k" if bitrate_k else "brorig"
    dst = cache_dir / f"{src.parent.parent.name}__{src.parent.name}__{sr_tag}_{br_tag}.mp3"
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    cmd = [ffmpeg, "-y", "-i", str(src), "-ac", "1"]
    if sample_rate:
        cmd += ["-ar", str(sample_rate)]
    if bitrate_k:
        cmd += ["-b:a", f"{bitrate_k}k"]
    cmd.append(str(dst))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        _log.warning("音频转码失败，回退原文件 %s（ffmpeg: %s）", src, proc.stderr[-200:] if proc.stderr else "?")
        return src
    _log.info("音频转码 %s → %s (%d→%d KB, %s/%s mono)", src.name, dst.name,
              src.stat().st_size // 1024, dst.stat().st_size // 1024, sr_tag, br_tag)
    return dst


def _audio_duration_seconds(path: Path) -> Optional[float]:
    """用 ffprobe 读音频时长（秒）；不可用则返回 None。"""
    if shutil.which("ffprobe") is None:
        return None
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float((proc.stdout or "").strip())
    except (TypeError, ValueError):
        return None


def split_audio(src: Path, chunk_seconds: float, cache_dir: Path) -> List[Path]:
    """把音频按 chunk_seconds 切成多块 mp3 并缓存，返回块文件列表（按序）。

    时长 <= chunk_seconds 或 ffmpeg/ffprobe 不可用 → 返回 [src]（不分块）。
    src 通常已是 prepare_audio 转码后的 mono/低码率 mp3，故用流拷贝(-c copy)快速切分。
    """
    src = Path(src)
    ffmpeg = _ffmpeg_exe()
    if not chunk_seconds or chunk_seconds <= 0 or ffmpeg is None:
        return [src]
    dur = _audio_duration_seconds(src)
    if dur is None or dur <= chunk_seconds:
        return [src]
    out_dir = Path(cache_dir) / f"{src.stem}_chunks_{int(chunk_seconds)}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("chunk_*.mp3"))
    if existing:
        return existing
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-f", "segment",
         "-segment_time", str(int(chunk_seconds)), "-c", "copy", "-reset_timestamps", "1",
         str(out_dir / "chunk_%03d.mp3")],
        capture_output=True, text=True,
    )
    chunks = sorted(out_dir.glob("chunk_*.mp3"))
    if proc.returncode != 0 or not chunks:
        _log.warning("音频切分失败，回退整段 %s（ffmpeg: %s）", src, proc.stderr[-200:] if proc.stderr else "?")
        return [src]
    _log.info("音频切分 %s → %d 块（每块≤%ds）", src.name, len(chunks), int(chunk_seconds))
    return chunks


def prepare_audio_chunks(src: Path, bitrate_k: Optional[int], chunk_minutes: float, cache_dir: Path,
                         sample_rate: Optional[int] = None) -> List[Path]:
    """先按 sample_rate/bitrate_k 转码(mono)，再按 chunk_minutes 切块；返回块列表（不满一块则单元素）。"""
    transcoded = prepare_audio(src, bitrate_k, cache_dir, sample_rate=sample_rate)
    return split_audio(transcoded, (chunk_minutes or 0) * 60.0, cache_dir)


@functools.lru_cache(maxsize=8)
def _audio_b64(audio_path: str) -> str:
    """整段音频 → base64（按路径缓存）：同一 session 的几十次指标调用只读盘+编码一次。"""
    return base64.b64encode(Path(audio_path).read_bytes()).decode("ascii")


def audio_content_part(audio_path: str, audio_format: str = "mp3") -> Dict[str, Any]:
    """把音频文件读为 OpenAI ``input_audio`` content-part（base64，按路径缓存 read+encode）。"""
    return {"type": "input_audio", "input_audio": {"data": _audio_b64(str(audio_path)), "format": audio_format}}
