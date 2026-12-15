"""运行配置、模型 spec 解析、YAML 加载。

模型 spec 两种写法：
- 本地 vLLM：``MODEL_NAME@host:port``  → base_url=http://host:port/v1, api_key=EMPTY
- OpenRouter/通用：``vendor/model``     → base_url 取 --api-base-url / 环境变量 / OpenRouter 默认
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # pyyaml 存在则支持 YAML 配置文件
    import yaml
except Exception:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from omnieval.paths import PACKAGE_DIR, project_root, asset_path

PROJECT_DIR = project_root()
PROMPTS_ROOT = asset_path("prompts_cn")
DEFAULT_DATA_ROOT = PROJECT_DIR / "dataset"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "exp" / "runs" / "pipeline"

DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "${EVAL_MODEL}"


@dataclass
class ModelSpec:
    raw: str
    model: str
    base_url: str
    api_key: str
    backend: str  # "vllm" | "openrouter" | "baidu"


def parse_model_spec(
    spec: str,
    *,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ModelSpec:
    """把模型 spec 字符串解析为 ModelSpec。

    含 ``@`` 视为本地 vLLM（``MODEL@host:port`` 或 ``MODEL@http://host:port``）；
    否则视为 OpenRouter/通用 OpenAI 兼容端点。
    """
    spec = (spec or "").strip()
    if not spec:
        raise ValueError("api_model spec 为空")

    if "@" in spec:
        model, hostport = spec.split("@", 1)
        model, hostport = model.strip(), hostport.strip()
        if not model or not hostport:
            raise ValueError(f"非法 vLLM 模型 spec: {spec!r}（应为 MODEL@host:port）")
        if hostport.startswith(("http://", "https://")):
            base = hostport.rstrip("/")
            base = base if base.endswith("/v1") else base + "/v1"
        else:
            base = f"http://{hostport}/v1"
        key = api_key or os.getenv("VLLM_API_KEY") or "EMPTY"
        return ModelSpec(raw=spec, model=model, base_url=base, api_key=key, backend="vllm")

    if spec.startswith("bxai/"):
        # Private OpenAI-compatible gateway route. Base URL and key come from the environment only.
        base = api_base_url or os.getenv("BCE_PINGCE_BASE") or ""
        if not base:
            raise ValueError("model spec 'bxai/...' needs BCE_PINGCE_BASE (gateway base URL)")
        key = api_key or os.getenv("BCE_PINGCE_KEY") or ""
        return ModelSpec(raw=spec, model=spec[len("bxai/"):], base_url=base, api_key=key, backend="bxai")

    if spec.startswith("qianfan/"):
        # 2026-11-19 百度千帆国产模型（DeepSeek-V4-Pro、Kimi-K3）：bce-v3 key + appid 请求头；都只从环境变量读。
        base = api_base_url or os.getenv("QIANFAN_BASE") or "https://qianfan.baidubce.com/v2"
        key = api_key or os.getenv("QIANFAN_KEY") or ""
        return ModelSpec(raw=spec, model=spec[len("qianfan/"):], base_url=base, api_key=key, backend="baidu")

    base = api_base_url or os.getenv("CHAT_API_BASE") or DEFAULT_OPENROUTER_BASE
    # Baidu hosts: Qianfan v2 (deepseek deployments) and the Baidu AI gateway (e.g. gemini-3.1-pro-preview
    # for audio judging). The gateway may use its own token: BAIDU_EXTERNAL_API_KEY
    # wins there; BAIDU_AIGW_API_KEY and BAIDU_API_KEY remain legacy fallbacks. Keys are read from the environment only.
    aigw = "aigw.bce.baidu.com" in base
    backend = "baidu" if ("qianfan.baidubce.com" in base or aigw) else "openrouter"
    if backend == "baidu":
        key = (api_key or ((os.getenv("BAIDU_EXTERNAL_API_KEY") or os.getenv("BAIDU_AIGW_API_KEY")) if aigw else None)
               or os.getenv("BAIDU_API_KEY") or os.getenv("CHAT_API_KEY") or "")
    else:
        key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("CHAT_API_KEY") or ""
    return ModelSpec(raw=spec, model=spec, base_url=base, api_key=key, backend=backend)


@dataclass
class EvalConfig:
    evaluation_release: Optional[str] = None
    modality_profile: Optional[str] = None
    legacy_resume: bool = False

    # 数据 / 输出
    data_root: Path = DEFAULT_DATA_ROOT
    output_root: Path = DEFAULT_OUTPUT_ROOT
    prompts_root: Path = PROMPTS_ROOT
    transcript_filename: str = "record_anonymized.txt"

    # 模型
    api_model: str = DEFAULT_MODEL
    api_base_url: Optional[str] = None
    api_key: Optional[str] = None
    # 脚手架/预处理用模型（intake / 判阶段 / stage1_goals / 角色归一化的 LLM 兜底）。
    # None=与 api_model 同一个。用于「只接受含音频请求」的模型（如 openai/gpt-audio）：
    # 让纯文本预处理走 aux_model，评分调用仍走 api_model（带音频）。
    aux_model: Optional[str] = None
    temperature: float = 0.1   # 略高于 0 以保持稳定输出（避免个别后端 temp=0 的退化）
    timeout: float = 300.0
    enable_thinking: bool = False   # 本地 vLLM 默认关思考（Qwen3 系列）
    reasoning_off: bool = True      # OpenRouter 默认关 reasoning token
    response_format_json: bool = False  # 是否强制 response_format={"type":"json_object"}
    api_stream: bool = False        # 以流式接收评分回复并在客户端拼接（网关非流式正文被改写时使用）
    # 共享上下文：把 intake+对话 放入 system 消息（稳定前缀），同上下文指标顺序请求，
    # 以命中 vLLM/DeepSeek/Gemini 的前缀缓存(prompt cache)，大幅省 input token。
    share_context: bool = True

    # 并发 / 限速（OpenRouter 可开高并发；share_context 下先预热共享前缀再并发）
    # 有效在途请求上限 = api_concurrency（客户端全局信号量）；本地 vLLM 建议调低到 16–48。
    visitor_concurrency: int = 5     # 并行来访者数（=来访者总数即可）
    session_concurrency: int = 8     # 每来访者内并行 session 数（≤0=不限）
    metric_concurrency: int = 20     # 单 session 内并行指标数
    api_concurrency: int = 48        # 全局在途 HTTP 上限（本地 vLLM 友好；OpenRouter 可提到 64+）
    # rps=每秒请求数上限（需 aiolimiter）。本地 vLLM 无外部限速→None；
    # 走 OpenRouter 时**务必设** rps（约 10–15）来防 429：429 会触发指数退避重试，反而更慢且可能丢分。
    rps: Optional[float] = None

    # 输入模态：text=转录文本（默认，完整可用）；audio=把 record.mp3 经 input_audio 接口挂上
    mode: str = "text"
    audio_filename: str = "record.mp3"
    # audio 模态下是否仍把转录文本一并给模型：
    #   True  = 多模态（transcript + audio），转录承载内容、音频承载韵律，内容覆盖有保障；
    #   False = 纯音频（audio-only），去掉转录只留背景信息 intake，强制模型靠听力作答。
    audio_include_transcript: bool = True
    # audio 模态下把音频放进「稳定共享前缀消息」，让各指标调用共用同一段音频前缀，
    # 命中 provider 的 prompt cache，从而把 ~55min 音频的 token 成本摊到整套指标上（强烈建议开）。
    audio_in_prefix: bool = True
    # 上传前把整段音频转码为 mono/该采样率/该码率 mp3（缓存到 run 根/_audio_cache）。
    # 默认 16kHz + 32kbps mono：语音标准采样率，整段体积小（57min≈14MB<20MB）→ 整段一次请求即可，
    # 既保整段语境(holistic)又不撞 provider 内联上限（如 Gemini 约 20MB/次）。
    # 说明：mp3 体积主要由码率决定，单改采样率不缩小；16kHz 覆盖人声+韵律，配 32kbps 语音足够清晰。
    audio_sample_rate: Optional[int] = 16000   # ffmpeg -ar；None=不改采样率
    audio_bitrate_k: Optional[int] = 32        # ffmpeg -b:a(kbps)；None=不改码率。两者都 None=发原文件
    # 音频分块（默认关）：<=0=不分块，**整段一次请求**打分（保整段语境，推荐）。
    # 仅当整段即使降采样/降码率也超过 provider 上限时，才设 >0 作**降级近似**：按此分钟数切块、
    # 每块单独请求再聚合——这会破坏整段语境（同盟/目标/结尾跨块），非必要不要开。
    audio_chunk_minutes: float = 0.0

    # 运行控制
    resume: bool = True
    overwrite: bool = False
    visitor_limit: Optional[int] = None
    session_limit: Optional[int] = None
    metrics: Optional[List[str]] = None  # 指标白名单；None=注册表全部

    # 选择器：指向具体来访者 / 要打分的 session（None=全量）。优先级高于 *_limit。
    visitor_select: Optional[List[str]] = None   # 按 visitor_key / id / name 匹配（子串或精确）
    session_select: Optional[List[int]] = None    # 只对这些 session 号打分（其余仅作上下文/聚合）

    # 运行目录命名：默认在 output_root 下自动建 eval_{model}_{DATE}_{TIME}_{run_id[:8]} 子目录
    run_subdir: bool = True
    run_name: Optional[str] = None       # 显式指定子目录名（便于 resume）；None=自动带时间戳
    run_dir: Optional[Path] = None       # 显式运行根目录（直接当 run 根用，便于增量追加到已有目录）

    # 任务追溯：run_id=该运行目录唯一（复用已有目录时以其台账为准）；task_id=本次调用唯一。None=自动 uuid4
    run_id: Optional[str] = None
    task_id: Optional[str] = None

    def model_spec(self) -> ModelSpec:
        return parse_model_spec(self.api_model, api_base_url=self.api_base_url, api_key=self.api_key)

    def aux_model_spec(self) -> Optional[ModelSpec]:
        if not self.aux_model:
            return None
        return parse_model_spec(self.aux_model, api_base_url=self.api_base_url, api_key=self.api_key)


_PATH_FIELDS = {"data_root", "output_root", "prompts_root", "run_dir"}
VALID_MODES = ("text", "audio")


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> EvalConfig:
    """加载配置：YAML 文件（可选）叠加 CLI overrides。overrides 中值为 None 的键被忽略。"""
    data: Dict[str, Any] = {}
    if path:
        if yaml is None:
            raise RuntimeError("加载 YAML 配置需要 pyyaml")
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    cfg = EvalConfig()
    merged: Dict[str, Any] = {**data, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    valid = {f.name for f in cfg.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    for key, value in merged.items():
        if value is None or key not in valid:
            continue
        if key in _PATH_FIELDS:
            value = Path(value).expanduser()
        setattr(cfg, key, value)
    if cfg.mode not in VALID_MODES:
        raise ValueError(f"非法 mode: {cfg.mode!r}（应为 {' / '.join(VALID_MODES)}）")
    from omnieval.versioning.pipeline import configure_selection
    configure_selection(cfg, set(merged))
    return cfg
