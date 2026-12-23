"""Text response normalization, without changing native scoring."""
import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def clean_response(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:  # 只有闭合标签（截断的思考）→ 取其后正文
        text = text.split("</think>")[-1]
    matched = _FENCE.search(text)
    if matched:
        text = matched.group(1)
    return text.strip()
