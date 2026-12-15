"""Profile-seeded LLM visitor (client) agent (design §4.2).

Seeds a persona system prompt from the ProfileSpec + current SessionPlan and
maintains persona/symptom consistency across turns. Wraps the existing
``ChatClient`` (injected by the registry); import needs no key/network.
"""

from __future__ import annotations

import time
from typing import Any, List

from ..profiles.profile_spec import ProfileSpec, SessionPlan
from ..protocols import CounselorTurn, EndDecision, SessionContext, VisitorTurn
from ..closure import FINAL_VISITOR
from ...modalities.client import EmptyModelResponseError
from .base import BaseProvider, ProviderError, usage_from_openai

_END_CUE = "[END]"
# Legacy visitor-initiated close. The course protocol (OPE-VB-03) never shows this rule:
# the training patient simulator has no end action, only the counselor closes.
_END_RULE = f"当你觉得本次会谈可以自然结束时，在回复末尾单独加上 {_END_CUE}。"

# OPE-VB-21 (opt-in, course protocol): realtime counselors whose transcript drops the end action
# kept answering a client that had already said goodbye and left. The client marks its own last
# utterance; the transport honours it only after a goodbye and a minimum number of turns.
_COURSE_END_RULE = (f"当你和咨询师已经互相道别、你已经离开或挂断之后，不要再补充新的话题或继续描写场景："
                    f"在你最后这句回复的末尾单独加上 {_END_CUE}。咨询师还没有收尾、你们还没有道别时不要使用。")
_HOLD_COURSE_END = (f"（旁白，仅你可见：这次会谈还没有到结束的时候，先不要离开，也不要加 {_END_CUE}；"
                    "顺着咨询师刚才的话继续谈，不要另起新问题。）")

# The client model occasionally derails into tens of thousands of characters of unrelated or
# non-Chinese text (5 of 2080 turns in the 2026-11-11 formal run). Such a reply is not a client
# utterance: it is regenerated a bounded number of times, then reported as a provider failure.
IMPLAUSIBLE_REPLY_CHARS = 2000
IMPLAUSIBLE_REPLY_ATTEMPTS = 3


def implausible_reply(text: str) -> bool:
    """True for a runaway reply or one that is mostly Latin letters instead of Chinese."""
    if len(text) > IMPLAUSIBLE_REPLY_CHARS:
        return True
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return latin > 20 and latin > chinese


# 2026-11-05 realism options (all off by default; the default prompt is unchanged).
# Reviewers found the simulated client too compliant (insight within one session,
# parroting the counselor's slogans), unaware of its own background (sleep, health,
# children never came up) and writing novel-like stage directions.
_REALISM_COMMON = (
    "像真实来访者那样说话：多数时候只说一两句，想到哪说到哪，不要像写文章；"
    "对咨询师的解释和建议可以半信半疑、追问，或者说做不到；"
    "不会在一次会谈里就想通或明显好转，情绪和想法只会一点点松动；"
    "不要复述咨询师的原话或口号，也不要替咨询师做总结；"
    "生活里的压力（睡眠、身体、孩子、工作）会不时冒出来。"
)
_REALISM_BY_DIFFICULTY = {
    "easy": "你总体愿意配合，但偶尔会犹豫。",
    "medium": "你时常犹豫，对布置的练习有顾虑，有时会把话题岔开。",
    "hard": "你防御心比较重：常回避痛点、反驳，或质疑咨询到底有没有用，需要咨询师很耐心才会慢慢打开。",
}
# 2026-11-07: the old note ("接着咨询师的话继续说下去") made clients invent a new question after
# every held goodbye. Now: stay on the course and its ending, no new topic, say goodbye once at the end.
_HOLD_END = ("（旁白，仅你可见：先别说再见。顺着咨询师刚才的话，接着谈你对这段咨询的感受、收获，"
             "或者还没想清楚的地方；不要另起新问题。等咨询师收尾时再道别。）")
# 2026-11-10 (OPE-VB-16): opt-in. With an echoing counselor the simulated client took over the
# counselor's role, narrated several later sessions inside one and reported its own recovery
# (MiniCPM-o first-session run); with a counselor that said goodbye without its end action the
# client kept coming back with new remarks.
ROLE_GUARD = (
    "你始终只是来访者：如果咨询师只是重复你的话、答非所问或一直只是附和，你可以表示困惑、追问一句或沉默，"
    "但不要替咨询师说话，不要自己给出咨询建议或总结，也不要描写咨询师的动作和神态。"
    "这段对话只发生在这一次会谈之内：不要自己跳到另一天或下一次会谈，不要讲述这次会谈结束之后才发生的事。"
    "咨询师已经道别、你也道过别之后，只需简短回应，不要再折回来另起话题。"
)
_NO_DIRECTIONS = "只说出口的话，不要用括号写动作、神态或旁白。"
_DIRECTIONS = ("如需表达停顿、哭泣、叹气等非语言信息，用中文括号简短标注（如（沉默了几秒）、"
               "（哽咽）），括号内只写非语言状态、不写台词。")


def _children_text(children: Any) -> str:
    if not isinstance(children, list):
        return str(children or "")
    parts = []
    for c in children:
        if isinstance(c, dict):
            parts.append(f"{c.get('gender') or ''}孩{c.get('age') or ''}".strip())
        elif c:
            parts.append(str(c))
    return "、".join(p for p in parts if p)


def _full_background(info: dict) -> List[str]:
    traits = info.get("static_traits") or {}
    lines = []
    more = "，".join(f"{label}{traits[key]}" for key, label in (("gender", "性别"), ("education", "学历"))
                    if isinstance(traits, dict) and traits.get(key))
    kids = _children_text(traits.get("children") if isinstance(traits, dict) else None)
    if more or kids:
        lines.append(f"补充信息：{more}{'；孩子：' + kids if kids else ''}。")
    if info.get("medical_history"):
        lines.append(f"身体和病史：{info['medical_history']}。")
    if info.get("core_demands"):
        lines.append(f"你来咨询最想要的：{info['core_demands']}。")
    growth = "；".join(str(g) for g in (info.get("growth_experiences") or []) if g)
    if growth:
        lines.append(f"成长经历：{growth}。")
    chains = [c for c in (info.get("cognitive_chains") or []) if isinstance(c, dict)][:3]
    if chains:
        lines.append("你常陷入的情境和想法：" + "；".join(
            f"「{c.get('event') or ''}」时会想「{c.get('automatic_thoughts') or ''}」" for c in chains) + "。")
    if lines:
        lines.append("以上都是你的真实经历：聊到相关话题时自然带出来，不要一次全说，也不要和这些设定矛盾"
                     "（年龄、职业、家庭以设定为准）。")
    return lines


def _persona_system(profile: ProfileSpec, plan: SessionPlan, *, persona: str = "basic",
                    realism: bool = False, stage_directions: bool = True,
                    final_session: bool = False,
                    end_cue: bool = True,
                    role_guard: bool = False,
                    course_end_cue: bool = False
) -> str:
    """Persona system prompt. Defaults reproduce the pre-2026-11-05 prompt byte for byte."""
    info = profile.client_info or {}
    traits = info.get("static_traits") or {}
    name = traits.get("name") if isinstance(traits, dict) else None
    beliefs = "；".join(str(b) for b in (info.get("core_beliefs") or []))
    extras = []
    if isinstance(traits, dict):
        demo = "，".join(
            f"{label}{traits[key]}"
            for key, label in (("age", "年龄"), ("occupation", "职业"),
                               ("family_status", "家庭状况"))
            if traits.get(key)
        )
        if demo:
            extras.append(f"基本信息：{demo}。")
    if info.get("language_features"):
        extras.append(f"语言风格：{info['language_features']}。")
    if info.get("first_talk") and plan.session_number == 1:
        extras.append(f"首次开口时请以这句话开场（可自然衔接）：「{info['first_talk']}」")
    if persona == "full":
        extras.extend(_full_background(info))
    if realism:
        diff = str(info.get("difficulty") or "medium")
        extras.append(_REALISM_COMMON + _REALISM_BY_DIFFICULTY.get(diff, _REALISM_BY_DIFFICULTY["medium"]))
    if getattr(plan, "visitor_context", ""):
        # 记忆/状态注入点：run_runner 把长期记忆摘要、session 间生活事件与
        # 当前咨询投入度写进 plan.visitor_context（改动二/三）。plan.notes 是
        # 语料内部备注（含难度标签），永不进入人设。
        extras.append(f"你的近况与内心状态（务必体现在言行中）：\n{plan.visitor_context}")
    return (
        "你在一个心理咨询训练场景中扮演【来访者】（不是咨询师）。请全程以来访者的身份、"
        "用第一人称、只说中文，自然地与咨询师对话，保持人物一致的性格、症状与情绪轨迹。\n"
        f"人物设定：姓名{name or '（匿名）'}；主诉：{info.get('main_problem') or '（未提及）'}；"
        f"核心信念：{beliefs or '（未提及）'}。\n"
        + ("".join(e + "\n" for e in extras))
        + f"本次为第 {plan.session_number} 次会谈，你希望围绕「"
          f"{getattr(plan, 'visitor_goals', '') or plan.session_goals or '当前困扰'}」展开。\n"
        + (FINAL_VISITOR + "\n" if final_session else "")
        + "规则：不要扮演咨询师、不要给出评估或旁白；每次只回复一段自然口语。"
        + (ROLE_GUARD if role_guard else "")
        + (_DIRECTIONS if stage_directions else _NO_DIRECTIONS)
        + (_END_RULE if end_cue else "")
        + (_COURSE_END_RULE if course_end_cue and not end_cue else "")
    )


class LLMVisitor(BaseProvider):
    name = "llm"

    def __init__(self, client: Any, *, temperature: float = 0.6, persona: str = "basic",
                 realism: bool = False, stage_directions: bool = True,
                 end_cue: bool = True, role_guard: bool = False,
                 course_end_cue: bool = False) -> None:
        if persona not in ("basic", "full"):
            raise ValueError(f"visitor.persona must be basic or full, got {persona!r}")
        self.client = client
        self.temperature = temperature
        self.persona = persona
        self.realism = bool(realism)
        self.stage_directions = bool(stage_directions)
        self.end_cue = bool(end_cue)
        self.course_end_cue = bool(course_end_cue)
        self.role_guard = bool(role_guard)
        self._messages: List[dict] = []
        self._wants_end = False
        self._wrap_up_hinted = False

    def _strip_end(self, text: str) -> str:
        if _END_CUE in text:
            self._wants_end = True
            text = text.replace(_END_CUE, "").strip()
        return text

    async def _chat(self) -> VisitorTurn:
        """One measured LLM call → VisitorTurn with latency/usage observability."""
        t0 = time.monotonic()
        rejected = 0
        while True:
            try:
                text = await self.client.chat_text(self._messages, temperature=self.temperature)
            except EmptyModelResponseError as exc:
                # Provider boundary: the course loop ends the arc cleanly on ProviderError
                # (manifest written) instead of the whole run dying on a raw client error.
                raise ProviderError("visitor model returned an empty reply after bounded retries") from exc
            if not implausible_reply(text or ""):
                break
            rejected += 1
            if rejected >= IMPLAUSIBLE_REPLY_ATTEMPTS:
                raise ProviderError("visitor model returned an implausible reply after bounded retries")
        latency_ms = int((time.monotonic() - t0) * 1000)
        text = self._strip_end((text or "").strip())
        if not self.stage_directions:
            # The prompt forbids directions; remove any the model still writes so neither
            # the counselor nor the judge sees them.
            from ..transport import strip_stage_directions
            text = strip_stage_directions(text) or "……"
        self._messages.append({"role": "assistant", "content": text})
        usage = usage_from_openai(getattr(self.client, "last_usage", None))
        return VisitorTurn(
            text=text,
            end=self._wants_end,
            latency_ms=latency_ms,
            usage=usage,
            meta={"provider": self.name, "model": getattr(self.client, "model", None),
                  **({"implausible_reply_retries": rejected} if rejected else {})},
        )

    def _seed(self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext) -> None:
        self._messages = [{"role": "system", "content": _persona_system(
            profile, plan, persona=self.persona, realism=self.realism,
            stage_directions=self.stage_directions, end_cue=self.end_cue, role_guard=self.role_guard,
            course_end_cue=self.course_end_cue,
            final_session=bool(getattr(ctx, "final_session", False)))}]
        self._wants_end = False
        self._wrap_up_hinted = False

    async def prepare_session(self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext) -> None:
        """Counselor-first sessions (course protocol): persona seeded, no opening utterance."""
        self._seed(plan, profile, ctx)

    async def open_session(
        self, plan: SessionPlan, profile: ProfileSpec, ctx: SessionContext
    ) -> VisitorTurn:
        self._seed(plan, profile, ctx)
        # Ask the persona for an opening utterance.
        self._messages.append({"role": "user", "content": "（咨询开始，请你先开口说明来意。）"})
        return await self._chat()

    async def reply(self, counselor: CounselorTurn, ctx: SessionContext) -> VisitorTurn:
        content = counselor.text
        if getattr(ctx, "wrap_up", False) and not self._wrap_up_hinted:
            # 目标判定已达成（改动五）：引导人物自然走向收尾，而非戛然而止。
            self._wrap_up_hinted = True
            content = (
                f"{counselor.text}\n\n"
                f"（旁白，仅你可见：本次会谈目标已基本达成。请在接下来一两句回复里"
                f"自然地表达收获并与咨询师道别，结束时按规则加上 {_END_CUE}。）"
            )
        if getattr(ctx, "hold_end", False):
            # 2026-11-06: the session ended before its minimum length; keep going.
            ctx.hold_end = False
            self._wants_end = False
            content = f"{content}\n\n{_HOLD_COURSE_END if self.course_end_cue and not self.end_cue else _HOLD_END}"
        self._messages.append({"role": "user", "content": content})
        return await self._chat()

    def should_end(self, ctx: SessionContext) -> EndDecision:
        if self._wants_end:
            return EndDecision(end=True, reason="visitor_end_cue")
        return EndDecision(end=False)

    async def aclose(self) -> None:
        aclose = getattr(self.client, "aclose", None)
        if callable(aclose):
            await aclose()
