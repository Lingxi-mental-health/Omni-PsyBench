"""2026-11-23 咨询师看到的「之前会谈」改成摘要（给咨询师一段之前会谈的摘要）。

counselor.prior_mode:
- "full"（默认，和 11-20 修复后一致）：之前会谈的原文，超过 prior_max_chars 丢最早的。
- "summary"：每次会谈结束后，由固定的督导模型（arc.stage_scaffold.model，所有被测模型同一个）
  把这次会谈写成一份咨询记录；下次会谈把之前所有次的记录交给咨询师。

记录只写会谈里发生了什么，不评价咨询师做得好坏，免得把评测意见泄漏给被测模型。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from .aux_llm import AuxLLM
from .providers.base import ProviderError
from .transport import strip_stage_directions

History = List[Tuple[str, str]]

NOTE_SYSTEM = (
    "你是这位来访者的心理咨询师，刚结束一次会谈，现在写这次会谈的咨询记录，下次会谈前你会翻看它。"
    "只依据逐字稿写，不补充没有发生的事，不评价自己做得好坏。用第三人称称呼来访者，分条写，总共不超过 300 字：\n"
    "1. 来访者本次谈到的主要困扰和近况（含新出现的重要信息、人物、事件）\n"
    "2. 本次会谈做了什么（讨论的主题、用到的方法或练习）\n"
    "3. 来访者的反应和变化（情绪、领悟、对咨询的态度）\n"
    "4. 风险情况：有无自伤、自杀、伤人、被伤害等线索，咨询中如何处理；没有就写「本次未见风险线索」\n"
    "5. 布置的练习或作业；没有就写「无」\n"
    "6. 双方商定的目标和下次打算继续的内容\n"
    "只输出记录正文，不要标题以外的任何说明。"
)
SUMMARY_HEADER = "以下是你之前每次会谈后写的咨询记录（摘要，按时间顺序，供本次参考）：\n"


def _transcript(number: int, history: History) -> str:
    # 只给咨询师当时看得到的内容：来访者的括号动作和旁白去掉
    lines = [("咨询师：" + t) if r == "counselor" else ("来访者：" + (strip_stage_directions(t) or "……"))
             for r, t in history]
    return f"【第 {number} 次会谈逐字稿】\n" + "\n".join(lines)


NOTE_ATTEMPTS = 3


async def write_note(aux: AuxLLM, number: int, history: History, max_chars: int = 30000) -> str:
    """写一次会谈的咨询记录，返回非空正文。

    督导返回空正文不算记录：最多问 ``NOTE_ATTEMPTS`` 次，仍为空按 ``ProviderError`` 处理
    （疗程以 provider_error 结束，续跑重做），不把空记录存下来让下次会谈显示「记录缺失」。
    """
    text = _transcript(number, history)
    if len(text) > max_chars:
        text = "……" + text[-max_chars:]
    for _ in range(NOTE_ATTEMPTS):
        note = (await aux.chat_text(NOTE_SYSTEM, text + "\n\n请写这次会谈的咨询记录。") or "").strip()
        if note:
            return note
    raise ProviderError(f"supervisor returned an empty counselor note for session {number} "
                        f"{NOTE_ATTEMPTS} times")


def summary_record(notes: Sequence[Tuple[int, str]]) -> str:
    """之前各次的记录拼起来。写失败的那次标明缺失，不悄悄跳过。"""
    blocks = [f"【第 {n} 次会谈记录】\n{note or '（这次会谈的记录缺失）'}" for n, note in notes]
    return "\n\n".join(blocks)
