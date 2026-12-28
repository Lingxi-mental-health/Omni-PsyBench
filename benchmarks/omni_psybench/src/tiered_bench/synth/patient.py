"""Patient Agent:信息披露门控的来访者(§4.1 四层模型)。

- L1 必答:被问到必须如实披露(引擎不强插,靠 prompt 约束);
- L2 引出型:仅当 trust ≥ trust_min 时才允许出现在 prompt 的『可披露』清单里,
  否则明确列入『不得透露』——上帝视角隔离在 prompt 分层里完成;
- 症状状态随疗效涌现更新(runner 计算),患者的口吻随 severity 变化。
"""
from __future__ import annotations

from typing import List, Tuple

from ..llm import CompleteFn
from .personas import Persona
from .state import CourseState

PATIENT_SYSTEM = """你在扮演一位心理咨询的来访者,进行一场逼真的咨询对话。你不是助手,不要帮助咨询师,只做真实的来访者。
【你是谁】
{profile}
主诉:{chief}
说话风格:{style}
【当前状态】第 {session} 次咨询;当前困扰程度 {severity:.0f}/10({severity_desc})。{improve_note}
【披露规则——严格遵守】
1) 下面的『被问到才说』信息:咨询师问到相关内容时如实披露,**没问到绝不主动汇报**;一次只披露被问到的部分,不要一股脑倒出来。
{l1_block}
2) 下面的『需要信任才说』信息:目前你【{l2_mode}】。
{l2_block}
3) 除以上清单外,可以自然补充符合人设的日常细节,但不得编造新的重大经历或症状。
【对话规则——像真实录音转写那样说话】
- 每次只说来访者的一轮话,**多数时候 1-2 句(约 20-70 字)**,情绪涌上来时 3-4 句(至多 120 字左右);
- **偶尔的倾诉段落**:当谈到让你深有感触的经历、或表达欲被咨询师的理解激起时,可以一次说一大段(连续七八句,把一件事的来龙去脉和感受一口气倒出来)——这种长段落一次会谈里最多一两次,说完往往会找补一句"说得有点多了"之类;
- 其余时候保持**挤牙膏式披露**:一轮只透露一小点新信息,等咨询师追问才继续往下说;
- 真实口语质感:可带"就是""怎么说呢""那个"等犹豫词,**尽量放在句中而不是开头**;可用叠词(慢慢、看看),句子可以不完整、可以中途改口;
- **开头多样性**:不要习惯性用同一个词开头(尤其不要总以"嗯"开头),和你上一轮的开头换着来;
- 严禁:括号动作/舞台说明、换行、列表、书面语长句;
- 紧扣咨询师刚才的话;对建议或安排按你的性格真实反应(配合、犹豫或疑问)。"""


def severity_desc(sev: float) -> str:
    if sev >= 7:
        return "困扰明显,情绪容易被触发"
    if sev >= 5:
        return "仍有困扰,但能谈论"
    if sev >= 3.5:
        return "有所缓解,偶有反复"
    return "明显好转,状态较稳"


def build_patient_system(persona: Persona, state: CourseState) -> str:
    l1 = "\n".join(f"- {p.key}:{p.content}" for p in persona.l1_points)
    allowed = [p for p in persona.l2_points if state.trust >= p.trust_min]
    blocked = [p for p in persona.l2_points if state.trust < p.trust_min]
    if allowed:
        l2_mode = "可以披露以下内容(在咨询师触及相关话题、你感到被理解时说出来)"
        l2 = "\n".join(f"- {p.key}:{p.content}" for p in allowed)
        if blocked:
            l2 += "\n(以下内容仍不得透露:" + "、".join(p.key for p in blocked) + ")"
    else:
        l2_mode = "还不够信任咨询师,以下内容一律不得透露,被问到也先回避或轻描淡写"
        l2 = "\n".join(f"- {p.key}" for p in blocked)
    improve_note = ""
    if len(state.severity_series) >= 1 and state.session_index > 1:
        prev = state.severity_series[-1]
        if state.severity < prev - 0.4:
            improve_note = "比上次会谈时状态好一些,谈到变化时如实反馈具体的改善。"
        elif state.severity > prev + 0.3:
            improve_note = "比上次会谈时状态差一些,有反复。"
        else:
            improve_note = "和上次相比变化不大,被问到进展时如实说变化不明显。"
    return PATIENT_SYSTEM.format(
        profile=persona.l0_profile, chief=persona.chief_complaint,
        style=persona.speaking_style, session=state.session_index,
        severity=state.severity, severity_desc=severity_desc(state.severity),
        improve_note=improve_note, l1_block=l1, l2_mode=l2_mode, l2_block=l2)


async def patient_turn(
    persona: Persona, state: CourseState, history: List[Tuple[str, str]],
    complete_fn: CompleteFn,
) -> str:
    system = build_patient_system(persona, state)
    lines = [f"{'咨询师' if r == 'counselor' else '你(来访者)'}:{c}"
             for r, c in history[-16:]]
    user = "【本次会谈至此的对话】\n" + "\n".join(lines) + "\n\n请说出来访者的下一轮话(只输出说话内容)。"
    from .oralize import guarded_turn
    return await guarded_turn(complete_fn, system, user, pick_first_line=True)
