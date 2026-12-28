"""命令行入口：python -m omnieval [options]

示例（真实数据默认走本地 vLLM，隐私安全）：
  # 全体来访者（原行为）
  python -m omnieval --api-model "${EVAL_MODEL}"
  # 单来访者·单 session
  python -m omnieval --api-model <vllm> --visitor 美慧 --session 1
  # 单来访者·多 session 批量
  python -m omnieval --api-model <vllm> --visitor 美慧
  # 增量：前序已评，往已有目录追加新 session（run_id 沿用，追加一条 task）
  python -m omnieval --api-model <vllm> --visitor 美慧 --session 4 --run-dir outputs/eval_..._ab12cd34
  # 音频模态（预留接口：把 record.mp3 挂到评估消息上）
  python -m omnieval --api-model <audio-capable> --mode audio --visitor 美慧 --session 1
  # 仅连通性自检
  python -m omnieval --check --api-model <vllm>
  # OpenRouter（仅脱敏/合成可外发数据）
  OPENROUTER_API_KEY=sk-... python -m omnieval --api-model "deepseek/deepseek-chat"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

from omnieval.modalities.client import ChatClient
from omnieval.config import EvalConfig, load_config
from omnieval.evaluation.orchestrator import run_eval


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="omnieval", description="Lyncia-OmniPsychoEval 文本评测流水线")
    p.add_argument("--evaluation-release", help="Exact versioned evaluation combination")
    p.add_argument("--modality-profile", choices=["text", "audio-only", "audio-text"])
    p.add_argument("--legacy-resume", action="store_true", default=None, help="Explicitly allow unverifiable legacy caches")
    p.add_argument("--config", help="YAML 配置文件路径（可选）")
    p.add_argument("--data-root", dest="data_root")
    p.add_argument("--output-root", dest="output_root")
    p.add_argument("--prompts-root", dest="prompts_root")
    p.add_argument("--transcript", dest="transcript_filename")
    p.add_argument("--api-model", dest="api_model", help="模型 spec：MODEL@host:port 或 vendor/model")
    p.add_argument("--aux-model", dest="aux_model",
                   help="脚手架/预处理用模型(intake/判阶段/goals/角色兜底)；默认与 --api-model 相同。"
                        "用于只收含音频请求的模型(如 openai/gpt-audio)")
    p.add_argument("--api-base-url", dest="api_base_url")
    p.add_argument("--api-key", dest="api_key")
    p.add_argument("--mode", choices=["text", "audio"], dest="mode",
                   help="输入模态：text=转录(默认)；audio=挂 record.mp3 走 input_audio")
    # audio 子选项（仅 mode=audio 生效）：多模态(默认，转录+音频) vs 纯音频(去转录)
    p.add_argument("--audio-only", dest="audio_include_transcript", action="store_const", const=False, default=None,
                   help="mode=audio 时去掉转录、只喂音频(+背景 intake)，强制靠听力打分")
    p.add_argument("--audio-with-transcript", dest="audio_include_transcript", action="store_const", const=True,
                   help="mode=audio 时同时给转录与音频(多模态，默认)")
    p.add_argument("--audio-in-prefix", dest="audio_in_prefix", action="store_const", const=True, default=None,
                   help="把音频放进共享前缀消息以命中 prompt cache(默认开)")
    p.add_argument("--no-audio-in-prefix", dest="audio_in_prefix", action="store_const", const=False)
    p.add_argument("--audio-sample-rate", dest="audio_sample_rate", type=int,
                   help="把音频重采样到该采样率(Hz)mono（默认 16000，语音标准）；设 0 不改采样率")
    p.add_argument("--audio-bitrate-k", dest="audio_bitrate_k", type=int,
                   help="把音频转码为该码率(kbps)mp3（默认 32，配 16kHz 语音足够且整段可一次送入）；设 0 不改码率")
    p.add_argument("--audio-chunk-minutes", dest="audio_chunk_minutes", type=float,
                   help="超过该分钟数则按此长度切块、每块单独请求再聚合（默认 0=不分块，整段一次请求）")
    p.add_argument("--metrics", help="逗号分隔指标白名单，如 WAI,Ethics,Crisis")
    p.add_argument("--visitor", dest="visitor_select", action="append",
                   help="指定来访者(key/id/name，可重复或逗号分隔)；不给=全部")
    p.add_argument("--session", dest="session_select", action="append",
                   help="指定要打分的 session 号(可重复或逗号分隔)；不给=全部")
    p.add_argument("--visitor-limit", dest="visitor_limit", type=int)
    p.add_argument("--session-limit", dest="session_limit", type=int)
    p.add_argument("--visitor-concurrency", dest="visitor_concurrency", type=int)
    p.add_argument("--session-concurrency", dest="session_concurrency", type=int)
    p.add_argument("--metric-concurrency", dest="metric_concurrency", type=int)
    p.add_argument("--api-concurrency", dest="api_concurrency", type=int)
    p.add_argument("--rps", type=float)
    p.add_argument("--temperature", type=float)
    p.add_argument("--timeout", type=float)
    # 三态布尔
    p.add_argument("--enable-thinking", dest="enable_thinking", action="store_const", const=True, default=None)
    p.add_argument("--disable-thinking", dest="enable_thinking", action="store_const", const=False)
    p.add_argument("--reasoning-off", dest="reasoning_off", action="store_const", const=True, default=None)
    p.add_argument("--reasoning-on", dest="reasoning_off", action="store_const", const=False)
    p.add_argument("--json-format", dest="response_format_json", action="store_const", const=True, default=None)
    p.add_argument("--share-context", dest="share_context", action="store_const", const=True, default=None,
                   help="共享输入放入 system 前缀 + 同上下文指标顺序请求(命中 prompt cache, 默认开)")
    p.add_argument("--no-share-context", dest="share_context", action="store_const", const=False)
    p.add_argument("--resume", dest="resume", action="store_const", const=True, default=None)
    p.add_argument("--no-resume", dest="resume", action="store_const", const=False)
    p.add_argument("--overwrite", dest="overwrite", action="store_const", const=True, default=None)
    p.add_argument("--run-name", dest="run_name", help="显式运行子目录名（便于 resume）；默认自动 eval_{model}_{DATE}_{TIME}_{run_id[:8]}")
    p.add_argument("--run-dir", dest="run_dir", help="显式运行根目录（直接当 run 根，用于增量追加到已有目录）")
    p.add_argument("--no-run-subdir", dest="run_subdir", action="store_const", const=False, default=None,
                   help="直接写入 --output-root，不建带时间戳的运行子目录")
    p.add_argument("--check", action="store_true", help="仅做模型连通性自检，不跑评测")
    p.add_argument("--log-level", dest="log_level", default="INFO")
    return p


def _split_csv(values: List[str]) -> List[str]:
    """把 append 得到的字符串列表按逗号再展开、去空白。"""
    out: List[str] = []
    for v in values or []:
        out.extend(x.strip() for x in str(v).split(",") if x.strip())
    return out


def _overrides(args: argparse.Namespace) -> Dict[str, Any]:
    keys = [
        "evaluation_release", "modality_profile", "legacy_resume",
        "data_root", "output_root", "prompts_root", "transcript_filename",
        "api_model", "aux_model", "api_base_url", "api_key", "mode", "audio_include_transcript",
        "audio_in_prefix", "audio_sample_rate", "audio_bitrate_k", "audio_chunk_minutes",
        "visitor_limit", "session_limit",
        "visitor_concurrency", "session_concurrency", "metric_concurrency", "api_concurrency", "rps",
        "temperature", "timeout", "enable_thinking", "reasoning_off",
        "response_format_json", "share_context", "resume", "overwrite", "run_name", "run_dir", "run_subdir",
    ]
    out = {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}
    if getattr(args, "metrics", None):
        out["metrics"] = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if getattr(args, "visitor_select", None):
        out["visitor_select"] = _split_csv(args.visitor_select)
    if getattr(args, "session_select", None):
        out["session_select"] = [int(x) for x in _split_csv(args.session_select)]
    return out


async def check_connectivity(cfg: EvalConfig) -> int:
    spec = cfg.model_spec()
    print(f"[connectivity] backend={spec.backend} model={spec.model} base_url={spec.base_url}")
    async with ChatClient(
        spec, max_concurrency=1, timeout=cfg.timeout,
        enable_thinking=cfg.enable_thinking, reasoning_off=cfg.reasoning_off,
    ) as client:
        try:
            reply = await client.chat_text(
                [{"role": "user", "content": '只回复一个 JSON：{"ok": true}'}],
                temperature=0.0,
            )
            print(f"[connectivity] OK ← {reply[:200]}")
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"[connectivity] FAILED: {exc}")
            return 1


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    cfg = load_config(args.config, _overrides(args))

    if args.check:
        return asyncio.run(check_connectivity(cfg))

    summary = asyncio.run(run_eval(cfg))
    print(json.dumps(
        {k: summary[k] for k in ("run_id", "task_id", "mode", "n_visitors", "completed", "failed", "scored", "run_dir", "model")},
        ensure_ascii=False, indent=2,
    ))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
