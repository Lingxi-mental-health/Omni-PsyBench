"""v2_pro school adaptation: map PsychEval school profiles onto the native v2_tuned prompt profile.

No model calls. The native prompt (``..v2_tuned.env``) renders persona-pool CBT
profiles: eight traits, ``main_problem``, ``growth_experiences`` and
``cognitive_chains``, of which only ``event`` and ``compensatory_strategies``
are shown. Every school (cbt, bt, het, pdt, pmt) maps onto that template; only
the content of 【心里压着的事】 differs between schools.

That block has three layers. Chains (situation, then what the client did) are
what happened and are always shown, as natively. ``surfacing.shallow`` holds what
the client half feels but never put into words (CBT automatic thoughts, BT
payoffs, HET self-talk, PDT affects, PMT resources); ``surfacing.deep`` holds
what needs insight to see (CBT assumptions and core beliefs, BT reasons, PDT
wishes, fears and object relations, PMT reasons for an exception). ``..env``
decides from the patient state which layers appear. Labels, defense mechanisms,
interpretations and theory definitions stay hidden; layer items still carrying
clinical vocabulary are dropped. Always-shown text keeps its facts but loses school
vocabulary: a few words get a plain wording, other clauses using theory terms are
dropped. A layer item that only repeats what the prompt already says is not shown.

Case reports also carry clinician-side material: treatment goals, report
diagnoses, test scores, mental-status findings, counselor scripts and in-session
observations. These are removed, and third-person references to the client become
"你". Every field needs an explicit rule, so new data cannot leak silently.
Design and field tables: user/docs/patient-env/V2_PRO_DESIGN.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ..v2_tuned.env import _scrub_scale_clauses

# Native _traits_block keys -> source keys inside static_traits.
_NATIVE_TRAITS = {
    "name": ("name",), "age": ("age",), "gender": ("gender",), "occupation": ("occupation",),
    "education": ("educational_background", "educitional_background"),
    "family_status": ("family_status",), "medical_history": ("medical_history",),
    "language_features": ("language_features",)}
# The native prompt has no slot for these; persona-pool profiles do not carry them.
_UNRENDERED_TRAITS = frozenset({"marital_status", "social_status"})
# Treatment goals and the case-report topic label are counselor-side.
_COMMON_HIDDEN = frozenset({"core_demands", "topic"})


@dataclass(frozen=True)
class _ChainSource:
    """How one school field becomes native chains: situation first, then the reaction."""

    field: str
    event: Tuple[str, ...]
    reaction: Tuple[str, ...]
    hidden: Tuple[str, ...]  # not on the chain line: hidden, or read by a surfacing layer
    reaction_prefix: str = ""
    skip_rendered: bool = False  # drop list items already shown by an earlier chain
    aside: Optional["re.Pattern[str]"] = None  # list items that are not chain material
    habitual: Optional["re.Pattern[str]"] = None  # situations to word as "遇到……你通常会……"
    dropped: Optional["re.Pattern[str]"] = None  # situations whose whole item is not shown


# Self-talk quoted whole is inner speech (shallow layer), not an event.
_SELF_TALK = re.compile(r"^[“「][^“”「」]+[”」][。！？!?]?$")
# Behaviour the counselor observed in session belongs to the session, not to memory.
_IN_SESSION = re.compile(r"咨询|会谈|面谈|治疗师|初访|初见|一进门|therapist", re.IGNORECASE)
# A reaction tied to a numbered session cannot hold in any other session.
_NUMBERED_SESSION = re.compile(r"第[0-9一二三四五六七八九十]+次(?:咨询|会谈|面谈|治疗)")
_HET_ASIDE = re.compile(_SELF_TALK.pattern + "|" + _IN_SESSION.pattern, re.IGNORECASE)

# Per school: chain sources, top-level fields kept hidden, and top-level fields read only by
# surfacing layers. Chain fields may also feed the layers (CBT thoughts, BT function, ...).
_SCHOOLS: Dict[str, Tuple[Tuple[_ChainSource, ...], frozenset, frozenset]] = {
    "cbt": ((_ChainSource("special_situations", ("event",), ("compensatory_strategies",),
                          ("conditional_assumptions", "automatic_thoughts", "cognitive_pattern")),),
            frozenset(), frozenset({"core_beliefs"})),
    "bt": ((_ChainSource("target_behavior", ("antecedent",), ("behavior", "consequence"),
                         ("core_reason", "function")),),
           frozenset(), frozenset()),
    "het": ((_ChainSource("existentialism_topic", ("manifestations",), ("outcomes",), ("theme",),
                          aside=_HET_ASIDE),
             _ChainSource("contact_model", ("manifestations",), (), ("mode", "definition"),
                          skip_rendered=True, aside=_HET_ASIDE)),
            frozenset(), frozenset()),
    # In-session triggers are reactions to a counselor (transference), worded as habits.
    "pdt": ((_ChainSource("behavioral_response_patterns", ("trigger_condition",), ("response_instruction",),
                          ("interpretation", "defense_mechanism", "defense_definition"),
                          habitual=_IN_SESSION, dropped=_NUMBERED_SESSION),),
            frozenset(), frozenset({"core_conflict", "object_relations"})),
    "pmt": ((_ChainSource("exception_events", ("target_problem",), ("unique_outcome",), ("reason",),
                          reaction_prefix="也有过不一样的时候："),),
            frozenset(), frozenset({"force_field"})),
}
# Sub-keys of layer objects; the ones not rendered are formulation (defense goals,
# negative force-field items restate the problem in clinician terms).
_CORE_CONFLICT_KEYS = frozenset({"wish", "fear", "defense_goal"})
_OBJECT_RELATION_KEYS = frozenset({"self_representation", "object_representation", "linking_affect"})
_FORCE_FIELD_KEYS = frozenset({"positive_force", "negative_force"})

# Same wording for every school; appended inside 【心里压着的事】, so the native disclosure
# clause still governs how much of it the client says.
SHALLOW_HEADER = "（下面这些，你隐约感觉得到，却从没细想过；就算碰到了，也只是半句大白话或一个感觉，不照着字说：）"
DEEP_HEADER = "（下面这些，是你这阵子慢慢回过味来的；真要说，也是用自己的话一点点说，不像在讲道理：）"

_PSYCHOMETRIC = re.compile(
    r"(?<![A-Za-z])(?:SAS|SDS|SCL|EPQ|MMPI|HAM[AD]|PHQ|BDI|TAS|GAD|SBQ|AIS|Y-BOCS)(?![A-Za-z])"
    r"|量表|因子|常模|标准分|粗分|总分|得分|评分|T分|测评|心理测验|心理测试|心理普查|前测|后测|(?<!反)复测|初测|初评")
# Report conclusions and post-treatment results: the rest of the sentence elaborates them.
_ASSESSMENT = re.compile(
    r"评估|评定|初步判断|判断其|心理问题|病与非病|诊断标准|CCMD|DSM|ICD|普查|咨询中(?!心)|会谈中|认知偏差"
    r"|咨询后|治疗后|咨询结束|(?<!药物)治疗结束|终止治疗|结案|后期")
# Mental-status examination findings; neighbouring clauses are usually unrelated facts.
_EXAM_FINDING = re.compile(
    r"自知力|幻觉|妄想|智能障碍|知情意|精神病性|现实检验|感知觉|意识清楚|定向力|人格障碍|神经症|智力正常|韦氏"
    r"|配合度|阻抗|领悟力|咨询范畴")
# Only inside medical_history: unnamed factor scores such as "焦虑4.1" or "其余各项均在3分以上".
_BARE_SCORE = re.compile(r"\d+(?:\.\d+)?\s*分(?![钟手开别居娩配班])"
                         r"|(?<![\dA-Za-z.])\d\.\d+(?!\s*(?:mg|kg|毫克|岁|年|米|万|倍|斤|公斤|小时|个月|天|周))")
# A diagnosis the client received from a doctor is their own history; others are the report's.
_MEDICAL_CONTEXT = re.compile(r"医院|医生|医师|精神科|心理科|门诊|专科|就诊|就医|确诊|被诊断|曾诊断|住院|服药|服用|药物|医嘱")
_COUNSELOR_SCRIPT = re.compile(
    r"(?:承认|肯定|邀请|帮助|引导|协助|允许|标注|强调|鼓励)(?:其(?!他)|她(?!们)|他(?![人们])|来访者)"
    r"|苏格拉底|共情|非评判|避免评判|正常化|保持中立|去灾难化|抱持|点名并解释|验证感受|允许沉默"
    r"|提供选择权|给予选择权|协助将|温和指出")
_CLIENT_NOUN = re.compile(r"来访者|求助者|当事人|该生|案主|(?<![病症征疾])患者")
_FEMALE = re.compile(r"(?<!其)她(?!们)")
_MALE = re.compile(r"(?<![其吉])他(?![人们乡者])")
# Native _second_person rewrites every 她/他 in growth and chain text, including other
# people, "其他" and "他人". After the client's own references become "你", the rest
# is shielded with private-use characters and restored after native rendering.

# Clinical vocabulary that has no everyday reading. Layer items keep everyday words
# such as 压抑, 依恋 or 贬低, lose parentheses that hold this vocabulary, and are dropped
# when it remains in the sentence itself.
_JARGON = re.compile(
    r"投射|移情|理想化|客体|他者|潜意识|无意识|防御|分裂|退行|反向形成|合理化|升华|内化|外化|躯体化|强化|泛化"
    r"|灾难化|认知|核心信念|图式|依恋(?:对象|客体|关系|模式)|安全依恋|二元关系|俄狄浦斯|阉割|力比多|自恋|自体"
    r"|受欢迎的事物|分离焦虑|线索|资源|原型|意象|共生|不合理(?:信念|想法|观念)|自动化?思维|负性|归因|机制|阈限|条件反射|习得"
    r"|成功模型|空椅子")
_PARENTHESIS = re.compile(r"[（(][^（）()]*[）)]")
# Strengths and relations the counselor observed in session (cooperation, motivation, insight,
# projective drawings, the writer's voice) belong to the session, not to the client's memory.
_OBSERVED = re.compile(r"笔者|配合咨询|积极配合|接受咨询并配合|动机|意向|意愿|反思|表达流畅|能倾诉|命名|辨识"
                       r"|房树人|绘画中|沙盘")
_COUNSELOR = re.compile(r"咨询[师员]|治疗师")
# BT function categories: "逃避不受欢迎的事物（被评价）" names what is escaped in brackets.
_FUNCTION_CATEGORY = re.compile(r"(获得|逃避)不?受欢迎的事物(?:[（(]([^（）()]*)[）)]|——|—|[：:])?")
_ACTION_START = re.compile(r"避免|逃避|回避|远离|减少|降低|获得|得到|寻求")
# PMT reasons start with "线索：" and label parts "不同做法——", "情境不同：", "不同支持与关系—".
_EXCEPTION_LABEL = re.compile(
    r"^线索[：:]\s*|[（(][^（）()]*不同[）)]"
    r"|(?:不同的?)?(?:做法|情境|资源|关系|理解|支持)(?:与(?:做法|情境|资源|关系|理解|支持))?(?:不同|变化)?(?:——|—|[：:])")
_LEADING_OTHER = re.compile(r"^(?:他/她|她/他|他们|她们|他|她)(?=是|[（(])")
# School vocabulary in always-shown text. These words have a plain wording (applied to layer
# text too, so a behaviour reads the same in every layer); any other clause that still uses
# theory vocabulary is the report's formulation, not the client's memory, and is dropped.
_PLAIN_WORDING = (
    (re.compile(r"心因性(?:病理)?"), ""),
    (re.compile(r"躯体化(?:症状|表现|反应)"), "身体不适"),
    (re.compile(r"(?:消极|负性)?自动化?思维(?=[（(])"), "念头"),
    (re.compile(r"(?:思维)?反刍"), "反复回想"),
    (re.compile(r"泛化(?=至|到)"), "扩展"),
    (re.compile(r"进一步强化"), "进一步加深"),
    (re.compile(r"负性假设"), "想法"),
    (re.compile(r"负性"), "负面"),
    (re.compile(r"(?<![性件])积极(?=关注)"), ""),  # 条件性/无条件积极关注 stay theory terms
    (re.compile(r"灾难化的?(?=担忧|联想)"), ""),
    (re.compile(r"理想化的?(?=场景|关系)"), "理想中的"),
)
_SCHOOL_TERM = re.compile(
    r"自动化?思维|自动化[的地]|核心信念|中间信念|图式|过度概括|灾难化|认知(?:偏差|歪曲|扭曲|模式|方式)|现实检验"
    r"|价值条件|机体(?:智慧|感受|评价)|异化|自我[与和]经验|条件性积极关注|无条件积极关注|助长条件|自我概念|自我效能"
    r"|共情|理想化|投射|移情(?!别恋)|客体|防御|潜意识|无意识|退行|合理化|理智化|心智化|情感隔离|躯体化|内化|外化|外归"
    r"|条件化|不合理的?(?:认知|信念|想法|观念)|(?:外部|内部)归因|强化|暴露练习|空椅子|回避模式|迎合模式|未完成事件"
    r"|显示其|表明其|反映出其")
_LEADING_CONJUNCTION = re.compile(r"^\s*(?:或者?|并且?|而且?|且|而|但是?|同时)")
# After a dropped clause, a clause continuing it ("并成为了……") goes too; "所谓……" sets up the next.
_CONTINUATION = re.compile(r"^\s*(?:并|而且?|且|从而|进而|以致|其实|实际上)")
_WHOLE_CLAUSE = re.compile(r"显示其|表明其|反映出其|等(?![待候])")
_LABEL = re.compile(r"^([^：:“‘'\"]*[：:])(?!\s*[“‘'\"])\s*(.+)$")  # a label not followed by a quote
_QUOTE_PAIRS = (("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"), ("（", "）"), ("(", ")"))
_SHIELD = {"她": "\ue000", "他": "\ue001"}
_UNSHIELD = str.maketrans({v: k for k, v in _SHIELD.items()})


def restore_pronouns(text: str) -> str:
    """Undo the shield applied to text that native _second_person rewrites."""
    return text.translate(_UNSHIELD)


def _shield(text: str) -> str:
    return text.translate(str.maketrans(_SHIELD))


def _drop_psychometric(text: str) -> str:
    """Drop whole sentences that report test scores (outcomes, consequences, narratives)."""
    sentences = re.split(r"(?<=[。；;])", text)
    return "".join(s for s in sentences if not _PSYCHOMETRIC.search(s))


def _plain_wording(text: str) -> str:
    for pattern, wording in _PLAIN_WORDING:
        text = pattern.sub(wording, text)
    return text


def _split_outside_quotes(text: str, delimiters: str) -> List[str]:
    """Split after each delimiter outside quotes and brackets (quoted speech stays whole)."""
    balanced = (all(text.count(a) == text.count(b) for a, b in _QUOTE_PAIRS)
                and text.count("'") % 2 == 0 and text.count('"') % 2 == 0)
    opening, closing = (frozenset(pair[i] for pair in _QUOTE_PAIRS) for i in (0, 1))
    pieces, start, depth, ascii_open = [], 0, 0, {"'": False, '"': False}
    for i, ch in enumerate(text):
        if balanced and ch in opening:
            depth += 1
        elif balanced and ch in closing:
            depth -= 1
        elif balanced and ch in ascii_open:
            ascii_open[ch] = not ascii_open[ch]
        elif ch in delimiters and depth == 0 and not any(ascii_open.values()):
            pieces.append(text[start:i + 1])
            start = i + 1
    return pieces + ([text[start:]] if start < len(text) else [])


def _clean_clause(part: str) -> str:
    """One comma clause without school vocabulary: a term label or list item goes, else the clause."""
    if not _SCHOOL_TERM.search(part):
        return part
    label = _LABEL.match(part)
    if label and _SCHOOL_TERM.search(label.group(1)) and not _SCHOOL_TERM.search(label.group(2)):
        return part[:label.start(1)] + label.group(2)  # "存在不合理的认知：认为……" keeps what follows
    if _WHOLE_CLAUSE.search(part):
        return ""  # an inference ("显示其……") or "……等不合理信念" governs the whole list
    items = _split_outside_quotes(part, "、")
    kept = [item for item in items if not _SCHOOL_TERM.search(item)]
    if len(items) > 1 and kept:
        text = "".join(kept)
        return text[:-1] + part[-1] if text.endswith("、") and part[-1:] in "，," else text.rstrip("、")
    return ""


def _drop_school_terms(text: str) -> str:
    """Always-shown text without school vocabulary: plain wording, else the clause is dropped."""
    text = _plain_wording(text)
    if not _SCHOOL_TERM.search(text):
        return text
    text = _PARENTHESIS.sub(lambda m: "" if _SCHOOL_TERM.search(m.group()) else m.group(), text)
    kept = []
    for sentence in _split_outside_quotes(text, "。；;！？!?"):
        body = sentence.rstrip("。；;！？!?")
        parts = _split_outside_quotes(body, "，,")
        clean = [_clean_clause(part) for part in parts]
        for i in range(1, len(parts)):
            if not clean[i - 1] and parts[i - 1].strip() and _CONTINUATION.match(parts[i]):
                clean[i] = ""
        for i in range(len(parts) - 1):
            if not clean[i + 1] and parts[i].lstrip().startswith("所谓"):
                clean[i] = ""
        first = next((i for i, part in enumerate(clean) if part), None)
        if first is None:
            continue
        if first > 0 or clean[0] != parts[0]:
            clean[first] = _LEADING_CONJUNCTION.sub("", clean[first])  # its leading clause was dropped
        joined = "".join(clean).rstrip("，、, ")
        if joined.strip():
            kept.append(joined + sentence[len(body):])
    result = "".join(kept).rstrip("；;，, ")
    final = text.rstrip()[-1:]
    return result + final if result and final in "。！？" and result[-1] not in "。！？”’」』" else result


def _bare(text: str) -> str:
    return re.sub(r"\W+", "", restore_pronouns(text))


def _segments(text: str) -> List[str]:
    return [b for b in map(_bare, re.split(r"[，,；;。！？!?、/“”‘’「」]", restore_pronouns(text))) if b]


class _Shown:
    """What the prompt already says. A layer item that only repeats it adds nothing and is not
    shown again: contained in one shown text or 80% of it in runs of 3+ characters; a one- or
    two-character item ("没用") only when a shown text has it as a whole phrase."""

    _SHORT = 3

    def __init__(self, texts: List[str]) -> None:
        self._bare: List[str] = []
        self._phrases: set = set()
        for text in texts:
            self._add(text)

    def _add(self, text: str) -> None:
        if _bare(text):
            self._bare.append(_bare(text))
            self._phrases.update(_segments(text))

    def repeats(self, text: str) -> bool:
        bare = _bare(text)
        if len(bare) < self._SHORT:
            return not bare or bare in self._phrases
        for other in self._bare:
            if bare in other:
                return True
            blocks = SequenceMatcher(None, bare, other, autojunk=False).get_matching_blocks()
            if sum(b.size for b in blocks if b.size >= 3) >= 0.8 * len(bare):
                return True
        return False

    def new(self, text: str) -> bool:
        """Record ``text``; False when it only repeats what is already shown."""
        if self.repeats(text):
            return False
        self._add(text)
        return True


def _scrub_clinical_record(text: str, medical_history: bool) -> str:
    """Remove clinician findings clause by clause; keep the client's own medical history."""
    if re.search(r"SAS|SDS", text, re.IGNORECASE):
        text = _scrub_scale_clauses(text)  # native rule also removes the score's interpretation
    kept = []
    for sentence in re.split(r"(?<=[。；;])", text):
        body = sentence.rstrip("。；;")
        medical = bool(_MEDICAL_CONTEXT.search(body))
        parts = []
        for part in re.split(r"[，,]", body):
            if (_PSYCHOMETRIC.search(part) or _ASSESSMENT.search(part) or ("诊断" in part and not medical)
                    or (medical_history and _BARE_SCORE.search(part))):
                break  # interpretation of the score or conclusion follows in the same sentence
            if part.strip() and not _EXAM_FINDING.search(part):
                parts.append(part)
        if parts:
            kept.append("，".join(parts) + sentence[len(body):])
    return "".join(kept).rstrip("；;，, ")


def _is_counselor_script(text: str) -> bool:
    """Some PDT annotations describe the counselor's intervention instead of the client."""
    ascii_letters = sum(c.isascii() and c.isalpha() for c in text)
    return bool(_COUNSELOR_SCRIPT.search(text)) or ascii_letters * 2 > len(text)


class _SecondPerson:
    """Rewrite case-report references to the client as "你" (gender-aware pronouns)."""

    def __init__(self, traits: Mapping[str, Any]) -> None:
        name = str(traits.get("name", "")).replace("（化名）", "").replace("(化名)", "")
        tokens = sorted({t.strip() for t in re.split(r"[（）()]", name)} - {"", "未提及"}, key=len, reverse=True)
        self.names: List["re.Pattern[str]"] = []
        for token in tokens:
            if token.isascii() and token.isalnum():  # "W", "Terry": never inside "SCL-90" or "A-B-C"
                self.names.append(re.compile(r"(?<![A-Za-z0-9-])" + re.escape(token) + r"(?![A-Za-z0-9-])"))
            elif not token.isascii() and len(token) >= 2:  # one-character names are too ambiguous
                self.names.append(re.compile(re.escape(token)))
        gender = str(traits.get("gender", "")).strip().lower()
        self.pronoun = (_FEMALE if "女" in gender or gender in ("female", "girl", "woman")
                        else _MALE if "男" in gender or gender in ("male", "boy", "man") else None)

    def __call__(self, text: str, first_person: bool = False) -> str:
        """``first_person`` texts speak as the client ("我"); a leading 他/她 there is the other."""
        lead = _LEADING_OTHER.match(text) if first_person else None
        head, text = (lead.group(), text[lead.end():]) if lead else ("", text)
        for name in self.names:
            text = name.sub("你", text)
        text = _CLIENT_NOUN.sub("你", text)
        if self.pronoun is not None:
            text = self.pronoun.sub("你", text)
        if first_person:
            text = re.sub(r"(?<!自)我", "你", text)
        return re.sub("你{2,}", "你", head + text)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError("patient profile field " + field + " must contain text")
    if any(c in value for c in _SHIELD.values()) or "【历史会话概览】" in value:
        # Shield characters are restored after rendering; the history header locates the layers.
        raise ValueError("patient profile field " + field + " contains reserved characters")
    return value


def _bracket(match: "re.Match[str]") -> str:
    """Drop bracketed clinical terms, example quotes, English tags and the counselor as an example."""
    inner = match.group()[1:-1]
    if _JARGON.search(inner) or inner.startswith("如“") or inner.isascii():
        return ""
    if _COUNSELOR.search(inner):
        kept = [p for p in re.split(r"[/、，,]", re.sub(r"^例如", "", inner)) if not _COUNSELOR.search(p)]
        return "（" + "、".join(kept) + "）" if kept else ""
    return match.group()


def _plain(text: str) -> str:
    """Everyday wording of a formulation item, or "" if it is clinician-side material."""
    text = re.sub(r"重要他者", "重要的人", text)
    text = re.sub(r"(?<=[的”])(?:他者|客体)", "人", text).replace("支持资源", "支持")
    text = re.sub(r"[（(]\s*[）)]", "", _PARENTHESIS.sub(_bracket, text)).strip().rstrip("。；;，, ")
    english = sum(c.isascii() and c.isalpha() for c in text) * 2 > len(text)
    clinician = (_JARGON.search(text) or _OBSERVED.search(text) or _EXAM_FINDING.search(text)
                 or _ASSESSMENT.search(text) or _COUNSELOR.search(text))
    return "" if english or clinician else text


def _function_wording(match: "re.Match[str]") -> str:
    detail = match.group(2)
    if not detail:
        return ""
    return detail if _ACTION_START.match(detail) else ("得到" if match.group(1) == "获得" else "躲开") + detail


def _join(pieces: List[str]) -> str:
    pieces = [p for p in pieces if p.strip()]
    return pieces[0] if len(pieces) == 1 else "；".join(p.rstrip("。；; ") for p in pieces)


class _Projector:
    """Clean and rewrite one profile's text into the native prompt profile."""

    def __init__(self, traits: Mapping[str, Any]) -> None:
        self.person = _SecondPerson(traits)

    def record(self, value: Any, field: str) -> str:
        """Case-report fields carry diagnoses and examination findings."""
        text = _drop_school_terms(_scrub_clinical_record(_text(value, field), field == "medical_history"))
        return self.person(text) if text.strip() else ""

    def narrative(self, value: Any, field: str) -> str:
        """Narrative fields lose only test-score sentences; native _second_person runs on them."""
        text = _drop_school_terms(_drop_psychometric(_text(value, field)))
        return _shield(self.person(text)) if text.strip() else ""

    def narratives(self, value: Any, field: str) -> List[str]:
        values = value if isinstance(value, list) else [value]
        return [t for t in (self.narrative(v, field) for v in values) if t]

    def plain(self, value: Any, field: str, first_person: bool = False) -> str:
        """Layer text: everyday wording in the second person, rendered outside native code."""
        text = _plain_wording(_plain(_drop_psychometric(_text(value, field))))
        return self.person(text, first_person) if text else ""

    @staticmethod
    def quote(value: Any, field: str) -> str:
        """Inner speech in the client's own first-person words; "" if it is clinician-side."""
        text = _drop_psychometric(_text(value, field)).strip().rstrip("。；;，, ")
        text = re.sub(r"^[“「](.*)[”」]$", r"\1", text).strip().rstrip("。；;，, ")
        english = sum(c.isascii() and c.isalpha() for c in text) * 2 > len(text)
        if not text or english or _JARGON.search(text) or _COUNSELOR.search(text) or _CLIENT_NOUN.search(text):
            return ""
        return "“" + text + "”"

    def chains(self, source: _ChainSource, value: Any, rendered: set) -> List[Dict[str, str]]:
        chains = []
        for item in _items(value, source):
            instruction = item.get("response_instruction")
            if isinstance(instruction, str) and _is_counselor_script(instruction):
                continue
            situation = " ".join(text for _, text in _texts(item, source.event, source.field))
            if source.dropped and source.dropped.search(situation):
                continue
            habitual = bool(source.habitual and source.habitual.search(situation))
            event = self._pieces(source, item, source.event, rendered, _habit_situation if habitual else None)
            reaction = self._pieces(source, item, source.reaction, rendered)
            rendered.update(event + reaction)
            if not event and (not reaction or _SCHOOL_TERM.search(_plain_wording(situation))):
                continue
            reaction_text = _join(reaction)
            prefix = "你通常会：" if habitual else source.reaction_prefix
            chains.append({"event": _join(event),
                           "compensatory_strategies": prefix + reaction_text if reaction_text else ""})
        return chains

    def _pieces(self, source: _ChainSource, item: Mapping[str, Any], keys: Tuple[str, ...], rendered: set,
                reword: Optional[Callable[[str], str]] = None) -> List[str]:
        pieces = []
        for field, text in _texts(item, keys, source.field):
            if source.aside and source.aside.search(text):
                continue
            piece = self.narrative(reword(text) if reword else text, field)
            if piece and not (source.skip_rendered and piece in rendered):
                pieces.append(piece)
        return pieces


def _items(value: Any, source: _ChainSource) -> List[Mapping[str, Any]]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError("patient profile field " + source.field + " must be a list of objects")
    for item in value:
        unknown = set(item) - {*source.event, *source.reaction, *source.hidden}
        if unknown:
            raise ValueError("patient profile field " + source.field + " has no visibility rule for "
                             + ", ".join(sorted(unknown)))
    return value


def _texts(item: Mapping[str, Any], keys: Tuple[str, ...], field: str) -> List[Tuple[str, str]]:
    """(field path, text) for each string under ``keys``; values may be one string or a list."""
    pairs = []
    for key in keys:
        if key in item:
            for value in item[key] if isinstance(item[key], list) else [item[key]]:
                pairs.append((field + "." + key, _text(value, field + "." + key)))
    return pairs


def _habit_situation(text: str) -> str:
    """"当咨询师……时" becomes "遇到咨询师……", the situation of a habitual reaction."""
    return "遇到" + re.sub(r"时(?:候)?[。.]?$", "", re.sub(r"^当", "", text.strip()))


def _object(value: Any, field: str, keys: frozenset) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("patient profile field " + field + " must be an object")
    if set(value) - keys:
        raise ValueError("patient profile field " + field + " has no visibility rule for "
                         + ", ".join(sorted(set(value) - keys)))
    return value


def _objects(value: Any, field: str, keys: frozenset) -> List[Mapping[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("patient profile field " + field + " must be a list of objects")
    return [_object(item, field, keys) for item in value]


_Layers = Tuple[List[str], List[str]]  # (shallow, deep)


def _cbt_layers(project: _Projector, fields: Mapping[str, Any], shown: _Shown) -> _Layers:
    situations = fields.get("special_situations", [])
    shallow = []
    for item in situations:
        thought = project.quote(item.get("automatic_thoughts", ""), "special_situations.automatic_thoughts")
        if thought and shown.new(thought):  # a thought that restates its event adds nothing
            event = project.narrative(item.get("event", ""), "special_situations.event")
            shallow.append((event + "——" if event else "") + "心里冒出来的：" + thought)
    beliefs = fields.get("core_beliefs", [])
    if not isinstance(beliefs, list):
        raise ValueError("patient profile field core_beliefs must be a list")
    rules = [project.quote(item.get("conditional_assumptions", ""), "special_situations.conditional_assumptions")
             for item in situations]
    deep = [text for text in rules + [project.quote(b, "core_beliefs") for b in beliefs] if text and shown.new(text)]
    return shallow, deep


def _bt_layers(project: _Projector, fields: Mapping[str, Any], shown: _Shown) -> _Layers:
    rows = []
    for item in fields.get("target_behavior", []):
        behavior = project.plain(item.get("behavior", ""), "target_behavior.behavior")
        if not behavior:
            continue
        function = _FUNCTION_CATEGORY.sub(_function_wording, _PARENTHESIS.sub(
            lambda m: "" if _JARGON.search(m.group()) else m.group(), _text(item.get("function", ""), "function")))
        rows.append((behavior, project.plain(function, "target_behavior.function"),
                     project.plain(item.get("core_reason", ""), "target_behavior.core_reason")))
    shallow = [b + "——对你的用处：" + payoff for b, payoff, _ in rows if payoff and shown.new(payoff)]
    deep = [b + "——说到底是因为：" + reason for b, _, reason in rows if reason and shown.new(reason)]
    return shallow, deep


def _het_layers(project: _Projector, fields: Mapping[str, Any], shown: _Shown) -> _Layers:
    shallow: List[str] = []
    for field in ("existentialism_topic", "contact_model"):
        for item in fields.get(field, []):
            for path, text in _texts(item, ("manifestations",), field):
                said = project.quote(text, path) if _SELF_TALK.search(text) else ""
                if said and shown.new(said):  # self-talk the narrative already quotes stays there
                    shallow.append(said)
    return shallow, []  # theme is a one-word label; HET has no deep material


def _pdt_layers(project: _Projector, fields: Mapping[str, Any], shown: _Shown) -> _Layers:
    conflict = _object(fields.get("core_conflict", {}), "core_conflict", _CORE_CONFLICT_KEYS)
    deep = []  # (line, content)
    for key, label in (("wish", "心底一直想要的："), ("fear", "最怕的：")):
        text = project.plain(conflict[key], "core_conflict." + key) if key in conflict else ""
        if text:
            deep.append((label + text, text))
    affects = []
    for item in _objects(fields.get("object_relations", []), "object_relations", _OBJECT_RELATION_KEYS):
        if _COUNSELOR.match(str(item.get("object_representation", ""))):
            continue  # the relation with this counselor has to grow in session, not come from the report
        self_view = re.sub(r"^我是", "", _text(item.get("self_representation", ""), "self_representation"))
        parts = [(label, text) for label, text in (
            ("你眼里的自己：", project.plain(self_view, "self_representation", first_person=True)),
            ("眼里的对方：", project.plain(item.get("object_representation", ""), "object_representation",
                                         first_person=True))) if text]
        if parts:
            deep.append(("跟人走近时，" + "；".join(label + text for label, text in parts),
                         "；".join(text for _, text in parts)))
        affect = project.plain(item.get("linking_affect", ""), "linking_affect")
        if affect and affect not in affects:
            affects.append(affect)
    shallow = ["跟人走近时，心里常泛起的滋味：" + "；".join(affects)] if affects else []
    return shallow, [line for line, content in deep if shown.new(content)]


def _anchor(event: str, length: int = 12) -> str:
    """A long exception event is referred to by its opening clauses, not repeated in full."""
    head = ""
    for clause in _split_outside_quotes(event, "，,；;。！？!?"):
        head += clause
        if len(head) >= length:
            break
    head = head.rstrip("，,；;。！？!? ")
    return event + "——" if head == event else head + "……"


def _pmt_layers(project: _Projector, fields: Mapping[str, Any], shown: _Shown) -> _Layers:
    forces = _object(fields.get("force_field", {}), "force_field", _FORCE_FIELD_KEYS)
    support = forces.get("positive_force", [])
    if not isinstance(support, list):
        raise ValueError("patient profile field force_field.positive_force must be a list")
    resources = [t for t in (project.plain(v, "force_field.positive_force", first_person=True) for v in support)
                 if t and shown.new(t)]
    shallow = ["撑着你的东西（平时很少当回事）：" + "；".join(resources)] if resources else []
    deep = []
    for item in fields.get("exception_events", []):
        reason = _EXCEPTION_LABEL.sub("", _text(item.get("reason", ""), "exception_events.reason"))
        why = project.plain(reason, "exception_events.reason")
        outcome = project.plain(item.get("unique_outcome", ""), "exception_events.unique_outcome")
        # The event itself is already in 【心里压着的事】; reasons that only restate it add nothing.
        why = "；".join(piece for piece in re.split(r"[；;]", why) if piece.strip() and shown.new(piece))
        if why and outcome:
            deep.append(_anchor(outcome) + "那次能做到，跟这些有关：" + why)
    return shallow, deep


_LAYERS: Dict[str, Callable[[_Projector, Mapping[str, Any], _Shown], _Layers]] = {
    "cbt": _cbt_layers, "bt": _bt_layers, "het": _het_layers, "pdt": _pdt_layers, "pmt": _pmt_layers}


def render_surfacing(layers: Mapping[str, List[str]], *, shallow: bool, deep: bool) -> str:
    """Lines appended inside 【心里压着的事】 for the layers that have surfaced; "" if none."""
    blocks = [header + "\n" + "\n".join("- " + line for line in layers.get(key, []))
              for header, key, shown in ((SHALLOW_HEADER, "shallow", shallow), (DEEP_HEADER, "deep", deep))
              if shown and layers.get(key)]
    return "\n".join(blocks)


def native_profile(modality: str, fields: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the patient-visible profile in the native v2_tuned persona shape.

    ``surfacing`` (``shallow``/``deep`` lines) is ignored by native rendering; the
    environment (``..env.PatientEnvV2Pro``) appends the layers that have surfaced with :func:`render_surfacing`.
    """
    if modality not in _SCHOOLS:
        raise ValueError("patient profile modality has no visibility rules: " + str(modality))
    sources, school_hidden, layer_fields = _SCHOOLS[modality]
    by_field = {s.field: s for s in sources}
    traits = fields.get("static_traits")
    if not isinstance(traits, dict):
        raise ValueError("patient profile requires static_traits")
    known_traits = {k for keys in _NATIVE_TRAITS.values() for k in keys} | _UNRENDERED_TRAITS
    if set(traits) - known_traits:
        raise ValueError("patient static_traits has fields without visibility rules")
    allowed = {"static_traits", "main_problem", "growth_experiences", *_COMMON_HIDDEN, *school_hidden,
               *layer_fields, *by_field}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError("patient profile field " + ", ".join(sorted(unknown))
                         + " has no visibility rule for " + modality)

    project = _Projector(traits)
    profile: Dict[str, Any] = {}
    for native_key, source_keys in _NATIVE_TRAITS.items():
        key = next((k for k in source_keys if k in traits), None)
        if key is None:
            continue
        profile[native_key] = (_text(traits[key], "static_traits." + key) if native_key == "name"
                               else project.record(traits[key], native_key))
    if "main_problem" in fields:
        profile["main_problem"] = project.record(fields["main_problem"], "main_problem")
    profile["growth_experiences"] = project.narratives(fields.get("growth_experiences", []),
                                                       "growth_experiences")
    rendered: set = set()
    profile["cognitive_chains"] = [chain for source in sources if source.field in fields
                                   for chain in project.chains(source, fields[source.field], rendered)]
    shown = [v for k, v in profile.items() if k != "name"] + profile["growth_experiences"] + [
        text for chain in profile["cognitive_chains"] for text in chain.values()]
    shallow, deep = _LAYERS[modality](project, fields, _Shown([t for t in shown if isinstance(t, str)]))
    profile["surfacing"] = {"shallow": shallow, "deep": deep}
    return profile


def cbt_distortion_types(fields: Mapping[str, Any]) -> List[str]:
    """Persona-pool profiles list every chain's cognitive_pattern as distortion_types."""
    situations = fields.get("special_situations", [])
    if not isinstance(situations, list):
        raise ValueError("patient special_situations must be a list")
    patterns = [s.get("cognitive_pattern") for s in situations if isinstance(s, dict)]
    return [p for p in patterns if isinstance(p, str) and p.strip()]
