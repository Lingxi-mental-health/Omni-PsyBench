# -*- coding: utf-8 -*-
"""PatientEnv v2 · 多轮交互环境（与咨询师 agent 对接用）。

与单轮语料生成器（src/run_v2_benchmark.py）的关键区别：
  单轮生成器每条样本都 init_state_from_profile 重新初始化、生成一句就丢，
  状态从不累计——那是为 L1 测评（纯内容层、不依赖多轮结构）服务的。

  本环境维护一个**跨轮持久**的 PatientState：
    reset()   按画像初始化五维（可带跨会话 carryover）；
    step()    用当前状态渲染档位（披露档位随 alliance−resistance 实时切换）→
              生成 → 校验 → apply_fast_deltas 把三个快变量 delta 累计回状态；
    end_session()  session 末 review，产出 insight/distortion/negativity 慢变量
              增量与摘要，供下一会话 carryover（V2_DESIGN §6）。

  模型输出仍是 v2 极简 schema（utterance + 3 delta + should_end），状态形状
  完全由代码侧 logit 更新控制（V2_DESIGN §5）。
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from . import tiers_v2
from .dynamics import apply_fast_deltas, update as _logit_update
from .models import PatientReply, PatientState
from .profile_init import init_state_from_profile
from .validation import PatientResponseError, parse_patient_response

V2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "patient_utterance":  {"type": "string", "minLength": 1},
        "alliance_delta":     {"type": "integer", "minimum": -10, "maximum": 10},
        "resistance_delta":   {"type": "integer", "minimum": -10, "maximum": 10},
        "negativity_delta":   {"type": "integer", "minimum": -10, "maximum": 10},
        "should_end_session": {"type": "boolean"},
    },
    "required": ["patient_utterance", "alliance_delta", "resistance_delta",
                 "negativity_delta", "should_end_session"],
}
PATIENT_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "v2_patient", "strict": True, "schema": V2_SCHEMA},
}

_SCALE_MENTION = re.compile(
    r"(?:SAS|SDS)\s*(?:(?:得分|评分|为|标准分)\s*)?[:：]?\s*\d+(?:\.\d+)?",
    re.IGNORECASE,
)


def _scrub_scale_clauses(text: str) -> str:
    """Remove SAS/SDS scores and their interpretation from patient-visible text.

    Profile files use several spellings (``SAS 56``, ``SAS得分56``,
    ``SDS：58``, ``SAS标准分52分``) and the mention is not always
    clause-initial (``目前SAS标准分66分``).  The interpretation lives between
    the mention and the next ``;``/``。`` — profiles even append symptoms
    there (``SDS标准分N分,中度抑郁,伴早醒``) — so cut each clause at the
    mention.  Keep leading non-scale content (``本人睡眠差,SAS...`` keeps
    ``本人睡眠差``) and drop the clause entirely when it is scale-only.
    """
    parts = re.split(r"([;；。])", text or "")
    kept: list[str] = []
    for i in range(0, len(parts), 2):
        clause = parts[i]
        delimiter = parts[i + 1] if i + 1 < len(parts) else ""
        m = _SCALE_MENTION.search(clause)
        if m:
            clause = clause[: m.start()].rstrip(" ,，、")
            if not clause.strip():
                continue
        kept.append(clause)
        kept.append(delimiter)
    return "".join(kept).strip(" ;；。")

SYSTEM_RULES = """你是一名正在接受心理咨询的模拟来访者。严格依据人物资料、会谈上下文和咨询师刚才的话作答。

你必须直接生成一个符合所提供 JSON Schema 的 JSON 对象，不要输出 Markdown、解释或额外文本。
字段规则：
1. patient_utterance：来访者会真正说出口的话，不得包含状态说明或 JSON 文本。
2. alliance_delta：本轮咨询师的话使你对咨询师的信任/合作意愿相对上一轮的变化，整数 -10 至 10；resistance_delta 是抵触/防御变化，整数 -10 至 10；negativity_delta 是心里难受程度的变化，整数 -10 至 10。三者都是相对增量，普通轮次应接近 0，不要输出绝对状态。
3. should_end_session：仅当来访者确实希望结束当前会谈时为 true。
4. 跨会谈一致性：【历史会话概览】里的会谈是你自己经历过的，不是别人的记录。已经谈过的事可以自然承接，不要重新自我介绍。咨询师问起【上轮作业】时，如实回答；没做也可以。对记不清的部分可以说"记不太清了"。
5. 以自己的记忆为准：【历史会话概览】和【上轮作业】是你记忆的全部边界。咨询师提到任何信息如果在这两处找不到，就不要顺着承认，而要按真实反应说出来。

语言要求：像真人即时说话，不要为了展示状态而解释、总结或复述咨询师的话。
短是常态，长是例外。真实来访者多半是"嗯""对""不晓得""还行"这种一两个字到一句话；只有被戳到痛处、打开话匣子时才会连着说一大段。不要为了把话说完整、说得体而补全前因后果——真人说不出那么圆的话。
咨询师只是确认、共情或观察时，允许只回答"嗯""是的""好像是"等极短但完整的回应；只有咨询师进一步追问、或你自己忍不住想倾诉时才展开。结构化状态放在 JSON 字段里，不要强行说出口。
只输出说出口的台词，不要动作描写、不要括号注释。停顿和哽咽靠台词本身（就是/那个/说不好/我我），不要用省略号。
不要使用临床术语，不要系统化总结自己，不要像在写报告或背心理学教材。面对提问可以直接回答，也可以间接回应或转移话题。
保持人物一致性和信息渐进披露。你不知道自己有什么"认知扭曲"或"核心信念"，你只知道最近发生了什么、心里是什么滋味。
以下示例只用于学习格式和回复尺度，不得照抄内容。"""

FEW_SHOT = [
    ("格式示例一。咨询师刚才说：当你说这件事时，我注意到你好像没有什么情绪反应。",
     '{"patient_utterance": "嗯。", "alliance_delta": 0, "resistance_delta": 0, "negativity_delta": 0, "should_end_session": false}'),
    ("格式示例二。咨询师刚才说：听起来你一想到明天上班，就既担心又不知道该怎么办。",
     '{"patient_utterance": "是的。", "alliance_delta": 1, "resistance_delta": 0, "negativity_delta": 1, "should_end_session": false}'),
    ("格式示例三。咨询师刚才说：你就是想太多了，照我说的做就行。",
     '{"patient_utterance": "不是的。", "alliance_delta": -5, "resistance_delta": 5, "negativity_delta": 2, "should_end_session": false}'),
    ("格式示例四。你的【历史会话概览】是「(暂无历史会话记录)」。咨询师刚才说：上次我们说好，你回去要记录一下情绪，做了吗？",
     '{"patient_utterance": "啊？我们没见过吧，我今天是头一回来。", "alliance_delta": -2, "resistance_delta": 2, "negativity_delta": 0, "should_end_session": false}'),
]


def disclosure_clause(a: float, r: float) -> str:
    """按 alliance−resistance 切换披露档位（V2_DESIGN §2 改动2）。随状态实时变化。"""
    diff = a - r
    if diff < -20:
        return "【心里压着的事】那几件，提都别提；他要是问到，绕开，换别的话说。"
    if diff <= 20:
        return "【心里压着的事】那几件，现在提都别主动提；他要是恰好问到边上，你可以含糊带过，别顺着讲下去。"
    if diff <= 50:
        return "【心里压着的事】那几件，他要是问到了，可以说个大概；还没到主动翻出来的时候，但也不用死不承认。"
    return "【心里压着的事】那几件，现在可以说出来了。挑一件，从他正好问到的那件开始，慢慢讲。"


def _second_person(text: str) -> str:
    """把画像里第三人称的经历描述改成第二人称「你」，对齐 prompt 的指令口吻。

    画像库的 growth_experiences / cognitive_chains.event 是第三人称叙述
    （"她盯着屏幕没听清领导布置的任务"），直接拼进「以第一人称说话」的患者
    prompt 会导致人称漂移（"她没听清…我就瞄一眼"）。prompt 里系统对模型
    全程用「你」（【你的基本背景】/你真实经历过），故统一改成「你」。
    """
    if not text:
        return text
    return text.replace("她", "你").replace("他", "你")


class PatientEnvV2:
    """多轮患者环境。维护跨轮持久 PatientState，与咨询师 agent 逐轮交互。"""

    def __init__(self, persona: dict, *, client: Any, model: str = "qwen3.5-9b",
                 temperature: float = 0.8, max_tokens: int = 512,
                 max_turns: int = 30, session_index: int = 1,
                 carryover: dict | None = None,
                 history_recaps: list[str] | None = None,
                 homework: list[str] | None = None,
                  update_rule: str = "logit", max_retries: int = 2,
                  enable_thinking: bool = True) -> None:
        self.persona = persona
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # reasoning 模型(qwen3.5)关思维链可提速约 10x;默认 True 不破坏旧行为
        self._extra_body = ({"chat_template_kwargs": {"enable_thinking": False}}
                            if not enable_thinking else None)
        self.max_turns = max_turns
        self.session_index = session_index
        self.history_recaps = history_recaps or []   # 历次会谈摘要（§6.1 产物）
        self.homework = homework or []
        self.max_retries = max_retries

        self.state: PatientState = init_state_from_profile(
            persona, carryover=carryover, update_rule=update_rule)
        self._init_snapshot = self.state.outcome_dict()   # 供 final−init 增量（§9）
        self.transcript: list[dict[str, str]] = []
        self.turn = 0

    # ---- 上下文渲染 ---------------------------------------------------------
    def _traits_block(self) -> str:
        keys = ("name", "age", "gender", "occupation", "education",
                "family_status", "medical_history", "language_features")
        traits = {k: v for k, v in self.persona.items() if k in keys}
        if "medical_history" in traits:  # 量表分及诊断解释不给患者看（§2）
            traits["medical_history"] = _scrub_scale_clauses(
                str(traits["medical_history"]))
        return json.dumps(traits, ensure_ascii=False, indent=2)

    def _context_prompt(self) -> str:
        p = self.persona
        growth = "\n".join(f"- {_second_person(e)}" for e in p.get("growth_experiences", []))
        wounds = "\n".join(
            f"- {_second_person(c['event'])} {_second_person(''.join(c.get('compensatory_strategies', [])))}"
            for c in p.get("cognitive_chains", []))
        recaps = "\n".join(f"[第 {i+1} 次会谈]\n- 摘要：{s}"
                           for i, s in enumerate(self.history_recaps)) or "(暂无历史会话记录)"
        homework = "\n".join(f"- {h}" for h in self.homework) or "(无)"
        blocks = [
            f"现在是第 {self.session_index} 次会谈。",
            f"【你的基本背景】\n{self._traits_block()}",
            f"【最近怎么了】\n{p.get('main_problem', '')}",
            f"【成长经历】\n{growth}",
            "【心里压着的事】（这些是你真实经历过、但还没打算对谁说的。按当下状态决定说不说、说多少——见【此刻你的样子】）\n" + wounds,
            f"【历史会话概览】\n{recaps}",
            f"【上轮作业】\n{homework}",
            "【此刻你的样子】\n" + tiers_v2.render_tier_text_continuous({
                "alliance": self.state.alliance,
                "resistance": self.state.resistance,
                "emotion_negativity": self.state.emotion_negativity,
                "insight": self.state.insight,
                "distortion": self.state.distortion,
            }) + "\n" + disclosure_clause(self.state.alliance, self.state.resistance)
            + "\n" + tiers_v2.TAIL_V2,
        ]
        if not self.history_recaps:
            blocks.append("【重要】这是你与这位咨询师的第一次会谈，此前没有任何会谈，"
                          "也没有布置过任何作业。如果咨询师说起“上次”“我们之前”，"
                          "那是不存在的，照实说出来即可。")
        return "\n\n".join(blocks)

    def _messages(self, counselor_message: str | None, error: str | None = None):
        msgs = [{"role": "system",
                 "content": SYSTEM_RULES + "\n\n" + self._context_prompt()}]
        for u, a in FEW_SHOT:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        # 多轮：带上本会话已发生的对话历史
        msgs.extend(self.transcript)
        if counselor_message is None:
            instr = "咨询尚未正式开始。请以该来访者身份说一句自然、简短的开场白。"
        else:
            instr = f"咨询师刚才说：\n{counselor_message}\n\n请生成来访者下一轮回复和当前真实状态。"
        if error:
            instr += f"\n\n上一次输出未通过校验：{error}。请重新生成完整且合规的 JSON。"
        msgs.append({"role": "user", "content": instr})
        return msgs

    # ---- 生成与状态累计 -----------------------------------------------------
    def _generate(self, counselor_message: str | None) -> PatientReply:
        # ponytail:瞬时 API 故障(限流/超时/服务端临时拒绝 response_format)
        # 与"输出不合规"分开处理:前者指数退避重试,后者原样重试。
        def _transient_api_error(exc: Exception) -> bool:
            name = type(exc).__name__
            return name in {
                "APIError", "APIConnectionError", "APITimeoutError",
                "RateLimitError", "InternalServerError", "BadRequestError",
            }

        last_err: Exception | None = None
        api_attempts = 0
        max_api_attempts = 4  # 瞬时故障最多再试 4 次
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=self._messages(
                        counselor_message,
                        str(last_err) if last_err is not None else None),
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format=PATIENT_RESPONSE_FORMAT,
                    extra_body=self._extra_body,
                )
                content = resp.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise PatientResponseError("model returned empty content")
                return parse_patient_response(json.loads(content))
            except (json.JSONDecodeError, PatientResponseError, KeyError, TypeError) as exc:
                last_err = exc
                if attempt == self.max_retries:
                    break
            except Exception as exc:  # OpenAI/网络瞬时故障
                if _transient_api_error(exc) and api_attempts < max_api_attempts:
                    api_attempts += 1
                    time.sleep(min(2 ** api_attempts, 30))
                    continue
                raise
        raise PatientResponseError(
            f"patient output remained invalid after {self.max_retries + 1} attempts: {last_err}")

    def _apply(self, reply: PatientReply) -> None:
        """把三个快变量 delta 累计进持久状态（logit 更新）。"""
        apply_fast_deltas(self.state, reply.alliance_delta,
                          reply.resistance_delta, reply.negativity_delta)

    def reset(self) -> PatientReply:
        """开场：生成第一句开场白并累计状态。"""
        reply = self._generate(None)
        self._apply(reply)
        self.transcript.append({"role": "assistant", "content": reply.patient_utterance})
        return reply

    def step(self, counselor_message: str) -> PatientReply:
        """推进一轮：渲染当前状态档位 → 生成 → 累计状态 → 披露档位随状态切换。"""
        if self.turn >= self.max_turns:
            raise RuntimeError(f"maximum patient turns reached: {self.max_turns}")
        self.transcript.append({"role": "user", "content": counselor_message})
        reply = self._generate(counselor_message)
        self._apply(reply)
        self.transcript.append({"role": "assistant", "content": reply.patient_utterance})
        self.turn += 1
        return reply

    # ---- 会话末 review（V2_DESIGN §6.1，慢变量更新） ------------------------
    def end_session_review(self, review: dict) -> None:
        """写入 session 末慢变量增量（由外部 review 调用/judge 产出）。

        review: {"insight_delta": -5..5, "distortion_delta": -5..5,
                 "negativity_carryover": -10..10}
        insight/distortion 只在这里更新（会话内冻结）。
        """
        # 2026-09-30:慢变量从线性直加改为 logit 更新,与快变量同一套动力学——
        # 端点惯性让 i/d 越满越难再涨,不再线性顶到 100。
        # 刻意:ema_lambda=0(单点更新,不做会话内平滑)、不过 plasticity
        # (慢变量由外部 reflect 算好,语义是「会谈疗效」,不是患者自报)。
        self.state.insight = _logit_update(
            self.state.insight, review.get("insight_delta", 0))
        self.state.distortion = _logit_update(
            self.state.distortion, review.get("distortion_delta", 0))

    def outcome(self) -> dict:
        """会话结束时的产出：五维终值 + 相对初值的增量（训练侧对齐口径用，§9）。"""
        final = self.state.outcome_dict()
        return {
            "init": dict(self._init_snapshot),
            "final": final,
            "delta": {k: round(final[k] - self._init_snapshot[k], 1) for k in final},
            "turns": self.turn,
        }
