"""audio_eval 脚本共用：读取 .env 的 OPENROUTER_API_KEY、模型清单/金标常量、slug 目录名。"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from omnieval.paths import project_root

PROJECT_DIR = project_root()
DATA_ROOT = PROJECT_DIR / "dataset"
OUT_ROOT = PROJECT_DIR / "exp/runs/audio_eval"

# 本次评测的 5 个候选模型（OpenRouter slug）
MODELS: List[str] = [
    "google/gemini-3.5-flash",
    "openai/gpt-audio",
    "xiaomi/mimo-v2.5",
    "google/gemini-3.1-pro-preview",
    "google/gemini-3-flash-preview",
]

# 标注了人工金标的来访者/会话（美慧 S1+S4）
GOLD_VISITOR = "visitor-892576438518022144_美慧"
GOLD_SESSIONS = [1, 4]


def load_env(env_path: Optional[Path] = None) -> Dict[str, str]:
    """极简 .env 解析：KEY=VALUE / KEY="VALUE"，注入 os.environ（不覆盖已存在的）。"""
    env_path = env_path or (PROJECT_DIR / ".env")
    parsed: Dict[str, str] = {}
    if not env_path.exists():
        return parsed
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        parsed[k] = v
        os.environ.setdefault(k, v)
    return parsed


def require_openrouter_key() -> str:
    load_env()
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("CHAT_API_KEY") or ""
    if not key:
        raise SystemExit("未找到 OPENROUTER_API_KEY（.env 或环境变量）")
    return key


def slug_dir(model: str) -> str:
    """模型 slug → 目录名片段（与 orchestrator._sanitize_model 同规则，用于定位 eval_<slug> 运行目录）。"""
    return re.sub(r"[^0-9A-Za-z._-]+", "-", model or "model").strip("-") or "model"
