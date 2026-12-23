"""LLM 自动生成 intake_form（来访者背景）与 stage1_goals（第一阶段干预目标）。

数据集无 intake 表、无独立目标文件，故：
- intake_form 由每位来访者的首个 session 生成，缓存后供其所有 session 的
  {{intake_form}} 占位符复用；
- stage1_goals 由被判定为 S1 的会话（或首个 session）抽取，供 S3 的
  goal_attainment 的 {{stage1_goals}} 占位符使用。
"""

from __future__ import annotations

from typing import Any

_INTAKE_PROMPT = (
    "你是心理咨询个案信息整理助手。请依据下面这段（通常是首次）咨询对话，整理该来访者的"
    "背景信息表（intake form）。\n"
    "要求：只依据对话内容，未提及的一律不要编造；用简洁中文分条列出以下方面（无信息则写"
    "\"未提及\"）：\n"
    "1) 主诉问题；2) 相关背景（家庭/工作/学业/关系等）；3) 情绪与症状线索；"
    "4) 既往史或重要事件（若有）；5) 初步咨询目标（若有）。\n"
    "输出为纯文本，200-500字，不要输出 JSON、不要 Markdown 代码块。\n\n"
    "[咨询对话]:\n"
)

_GOALS_PROMPT = (
    "你是心理咨询督导助手。请依据下面这段第一阶段（问题概念化与目标设定）的咨询对话，"
    "抽取咨询师与来访者共同制定的**干预目标**。\n"
    "要求：只依据对话内容；若本阶段并未明确制定干预目标，请只输出一行："
    "（本阶段未明确制定干预目标）。否则用简洁中文分条列出各目标。纯文本，不要 JSON 或 Markdown。\n\n"
    "[咨询对话]:\n"
)


async def generate_intake(client: Any, first_session_diag: str) -> str:
    """从首个 session 对话生成 intake_form 纯文本。"""
    messages = [{"role": "user", "content": _INTAKE_PROMPT + first_session_diag}]
    return await client.chat_text(messages, temperature=0.0)


async def generate_stage1_goals(client: Any, s1_diag: str) -> str:
    """从 S1 会话对话抽取第一阶段干预目标纯文本。"""
    messages = [{"role": "user", "content": _GOALS_PROMPT + s1_diag}]
    return await client.chat_text(messages, temperature=0.0)
