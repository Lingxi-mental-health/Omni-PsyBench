"""prompts_cn 的 prompt 加载与占位符渲染。

prompts_cn 布局为 ``<category>/<file>.txt``；本模块按相对路径读取原文，并用简单的
``{{key}}`` 文本替换渲染，避免 Jinja2 对正文中花括号的误解析。
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


@lru_cache(maxsize=256)
def load_prompt(prompts_root: str, rel_path: str) -> str:
    """按相对路径读取 prompts_cn 下的 prompt 原文（结果缓存）。"""
    path = Path(prompts_root) / rel_path
    if not path.exists():
        raise FileNotFoundError(f"prompt 不存在: {path}")
    return path.read_text(encoding="utf-8")


def render(template: str, **values: Any) -> str:
    """把模板里的 ``{{key}}`` 替换为 values[key]；未提供的占位符替换为空串。"""

    def _sub(match: "re.Match[str]") -> str:
        key = match.group(1)
        val = values.get(key, "")
        return "" if val is None else str(val)

    return _PLACEHOLDER.sub(_sub, template)


def load_and_render(prompts_root: str, rel_path: str, **values: Any) -> str:
    return render(load_prompt(prompts_root, rel_path), **values)
