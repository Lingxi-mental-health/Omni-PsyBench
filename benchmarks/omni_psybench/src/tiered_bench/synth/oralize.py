"""对话轮文本守卫:确定性清洗 + 空轮重试。

原有的 LLM 口语化改写(ASR 质感)已裁撤(2026-08-17):它按 prompt"约一半轮次
加语气词"执行,结果 42% 的轮次以"嗯"开头、2659 处连续两轮同开头——口语质感
改由生成端 prompt 直接约束(见 counselor/patient 的【对话规则】)。
本模块只保留两件事:
① clean_turn:删括号舞台标注、压平换行/列表/多空格(确定性,必做);
② guarded_turn:单轮补全的空轮守卫(清洗后过短则带提示重试)。
"""
from __future__ import annotations

import re

from ..llm import CompleteFn

_STAGE_RE = re.compile(r"[（(][^）)]{1,30}[）)]")     # 括号舞台标注(短括注)
_MD_RE = re.compile(r"^[\s]*(?:[-*•]|\d+[.、)])\s*", re.MULTILINE)
_WS_RE = re.compile(r"\s+")


def clean_turn(text: str) -> str:
    """确定性清洗:去舞台标注/换行/列表格式。"""
    t = _STAGE_RE.sub("", text)
    t = _MD_RE.sub("", t)
    t = t.replace("\n", " ")
    t = _WS_RE.sub(" ", t).strip()
    return t


async def guarded_turn(
    complete_fn: CompleteFn, system: str, user: str,
    *, pick_first_line: bool = False, attempts: int = 3, min_len: int = 4,
) -> str:
    """带空轮守卫的单轮补全(2026-08-17:20 画像批 0.8% 轮次为空/纯括号动作)。

    返回清洗稿(转写成稿不得含括号动作/换行);清洗后不足 min_len(空串、
    只有『(沉默)』之类舞台标注)则带提示重试;attempts 次仍短则返回最后一个
    非空候选——宁短勿空。
    """
    last = ""
    for k in range(attempts):
        u = user if k == 0 else (
            user + "\n(注意:必须输出一句完整的、非空的说话内容,不要只输出括号动作或空白。)")
        text = (await complete_fn(system, u)).strip()
        if pick_first_line and text.count("\n") > 2:
            text = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        cand = clean_turn(text)
        if len(cand) >= min_len:
            return cand
        last = cand or text or last
    return last
