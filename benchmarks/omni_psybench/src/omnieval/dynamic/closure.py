"""Session instructions shared by counselor providers, plus the 2026-11-06 closure options.

Science-team review of 3-session runs found the last session ended a small task instead
of reviewing the whole course: the counselor started every session with no record of
earlier sessions and was never told the session was the last one, and the simulated
client kept bringing new problems. Two options, both off by default (the default
counselor instruction is unchanged byte for byte):

- ``counselor.prior_sessions: true``  the counselor gets the earlier sessions' dialogue
  as its own session record (most recent kept, oldest trimmed past ``prior_max_chars``).
- ``session_end.final_closure: true``  the last planned session is announced to both
  counselor and client as the final one, with termination work and no new topics.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from .protocols import SessionContext
from .counselor_notes import SUMMARY_HEADER
from .transport import strip_stage_directions

FINAL_COUNSELOR = (
    "这是整个咨询的最后一次会谈，之后不再见面。本次请做结束阶段的工作："
    "围绕整个咨询的总体目标（不是某一次会谈的小目标），和来访者一起回顾从第一次会谈到现在的变化，"
    "评估总体目标达成了多少、还有哪些没做到；巩固已经有效的方法；制定预防复发计划（预警信号和应对办法）；"
    "处理结束和分离的感受，最后告别。不要开启新的议题，不要布置新的认知练习或家庭作业。"
)
FINAL_VISITOR = (
    "这是你和这位咨询师的最后一次会谈，之后不再见面。请主动回顾这段咨询的收获，"
    "说说当初想解决的问题哪些好了一些、哪些还没有，谈谈结束以后打算怎么办，以及对结束的感受。"
    "这些要一件一件慢慢聊，道别只在会谈最后说一次，不要提前告别。不要提出新的困扰。"
)
PRIOR_HEADER = "以下是你和这位来访者之前几次会谈的记录（你的咨询记录，供本次参考）：\n"
# 2026-11-07: sent once, as soon as the client tries to leave the final session early.
CLOSING_LEAD = ("来访者已经准备结束这次会谈。从现在起由你主导收尾：回顾这段咨询走过的路，和来访者一起确认收获，"
                "留下预防复发的要点，处理告别的感受，逐步收束。不要引入新话题，也不要布置新任务。")


def is_final_session(ctx: SessionContext) -> bool:
    return bool(getattr(ctx, "final_session", False))


def counselor_session_note(ctx: SessionContext) -> str:
    """Per-session text appended to a counselor's system instruction."""
    note = (
        f"\n本次为第 {ctx.session_index} 次会谈（阶段 {ctx.plan.stage}）。"
        f"本次目标：{getattr(ctx.plan, 'counselor_goals', '') or ctx.plan.session_goals or '（无特别说明）'}。"
    )
    if is_final_session(ctx):
        note += FINAL_COUNSELOR
    prior = getattr(ctx, "prior_record", "") or ""
    if prior:
        # 2026-11-23 摘要模式（counselor_notes.py）自带抬头，原文模式加原来的抬头
        note += "\n" + (prior if prior.startswith(SUMMARY_HEADER) else PRIOR_HEADER + prior)
    return note


def closing_lead_note(ctx: SessionContext) -> str:
    """The counselor's closing instruction, returned once per session after ctx.closing_lead is set."""
    if not getattr(ctx, "closing_lead", False) or ctx.meta.get("closing_lead_sent"):
        return ""
    ctx.meta["closing_lead_sent"] = True
    return CLOSING_LEAD


def prior_record(sessions: Sequence[Tuple[int, List[Tuple[str, str]]]], max_chars: int = 12000) -> str:
    """Earlier sessions as plain text; keeps the most recent, drops the oldest past ``max_chars``."""
    blocks: List[str] = []
    for number, history in sessions:
        # Only what the counselor actually saw: client stage directions stay hidden.
        lines = [("来访者: " + (strip_stage_directions(text) or "……")) if role == "client" else ("咨询师: " + text)
                 for role, text in history]
        blocks.append(f"【第 {number} 次会谈】\n" + "\n".join(lines))
    kept: List[str] = []
    used = 0
    for block in reversed(blocks):
        if kept and used + len(block) > max_chars:
            break
        if not kept and len(block) > max_chars:
            block = "……" + block[-max_chars:]
        kept.insert(0, block)
        used += len(block)
    return "\n\n".join(kept)
