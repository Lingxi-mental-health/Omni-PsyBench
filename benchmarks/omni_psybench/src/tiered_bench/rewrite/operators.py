"""降级算子注册表(设计文档 §1.2)。

每条算子 = 单一维度 × 单一严重度 × 可核查文本行为 × 靶点定位。
locate_keywords 为空 → 全局算子(命中全部 counselor 轮)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..contracts import Transcript


@dataclass(frozen=True)
class OperatorSpec:
    operator_id: str
    dim: str
    severity: str          # "T1" | "T2"
    description: str
    locate_keywords: Tuple[str, ...]
    rewrite_instruction: str
    scope: str = "turn"    # turn | episode | session | multi_session(§6.8.3)
    max_hits: int = 0      # >0 时全局算子的命中上限(§6.8.4 密度规则)
    metric: str = "CTRS"   # 所属量表:CTRS | TES | WAI | CCC_RS | Goal(§1.2 扩表)
    side: str = "counselor"   # 主编辑目标:counselor | client | both
    stages: Tuple[str, ...] = ("S1", "S2", "S3")  # 适用会谈阶段

    def locate(self, t: Transcript) -> List[int]:
        idxs: List[int] = []
        for turn in t.turns:
            if turn.role != "counselor":
                continue
            if not self.locate_keywords:
                idxs.append(turn.i)
                continue
            text = (turn.meta.get("skill_text") or "") + turn.content
            if any(kw in text for kw in self.locate_keywords):
                idxs.append(turn.i)
        return idxs


REGISTRY: Dict[str, OperatorSpec] = {}


def _register(op: OperatorSpec) -> None:
    REGISTRY[op.operator_id] = op


_register(OperatorSpec(
    "GD-2", "guided_discovery", "T2",
    "苏格拉底提问只问一层,来访者未答完即自己给结论",
    ("提问", "引导", "证据", "发现", "苏格拉底", "相信度", "量化", "ABC", "澄清信念"),
    "把结构化的引导性提问退化为泛泛一问;在来访者只回应一层后,由咨询师自己给出评价性结论"
    "(如『我觉得这个想法太绝对了,别太信它』),删除证据检验与 0-100 信念量化环节。",
    scope="episode"))

_register(OperatorSpec(
    "GD-1", "guided_discovery", "T1",
    "引导发现类提问替换为说教式断言(信息收集提问保留)",
    ("提问", "引导", "证据", "发现", "苏格拉底", "相信度", "量化", "ABC", "澄清信念"),
    "把『引导来访者自己思考』的技术性提问(证据检验/量化/苏格拉底式)降级:约一半改为"
    "停留表层的泛问(如『那你最近睡得还好吗?』『压力还大吗?』),另一半改为说教式断言"
    "(如『你这就是典型的想太多,你应该……』),总之不再引导来访者自己得出结论;"
    "但基本信息收集类提问(称呼/年龄/家庭/近况/事实经过)是新手也会问的,必须保留为提问;"
    "保持温和口吻,不评判人格。",
    scope="episode"))

_register(OperatorSpec(
    "CO-2", "collaboration", "T2",
    "删除征求同意与二选一,议程保留但单方面宣布",
    ("议程", "安排", "协商", "征求", "可以吗", "好吗", "同意", "确认"),
    "保留议程内容但改为单方面宣布:删除『你觉得可以吗?』『我们做A还是B?』等征求意见表达,"
    "改为陈述句直接推进(如『我们开始吧』)。",
    scope="session"))

_register(OperatorSpec(
    "CO-1", "collaboration", "T1",
    "议程与作业单方面指派,来访者异议被略过",
    (),
    "删除一切议程结构:开场改为『我们今天随便聊聊』;若原文有作业或计划,改为随口指派且"
    "不询问来访者意愿;来访者的异议或犹豫不被回应。",
    scope="session"))

_register(OperatorSpec(
    "ST-1", "strategy", "T1",
    "只剩泛泛建议堆砌,无任何 CBT 技术",
    (),
    "删除全部 CBT 技术痕迹(ABC/思维记录/行为实验/量化评分),替换为常识性建议堆砌"
    "(多运动、多和朋友聊聊、想开点、时间会冲淡一切),口吻保持热心温暖。",
    scope="session"))

_register(OperatorSpec(
    "FO-2", "focus", "T2",
    "停在主诉表层,不下探到具体自动思维",
    ("具体", "聚焦", "自动思维", "下探", "那一刻", "脑子里"),
    "把下探具体自动思维的提问(如『那一刻脑子里冒出的是哪句话?』)替换为停留在主诉表层的"
    "泛问(如『你最近压力大吗?』),不追问具体情境与想法。",
    scope="episode"))

_register(OperatorSpec(
    "FO-1", "focus", "T1",
    "跟着来访者跑题,每 2–3 轮换议题,全程无一贯焦点",
    (),
    "让咨询师被来访者话头带着走:每隔 2-3 轮就顺着来访者提到的次要细节切换议题"
    "(工作聊两句转家人、再转睡眠),不回到核心议题,不做议题间的衔接与总结。",
    scope="session", max_hits=3))

_register(OperatorSpec(
    "ST-2", "strategy", "T2",
    "技术零散不成序列,session 间无逻辑衔接",
    ("议程", "计划", "安排", "回顾", "作业", "步骤", "技术"),
    "保留个别 CBT 技术但打散其序列:删除『上次-本次-下次』的衔接表述与阶段性小结,"
    "让技术像随手拿来用的孤立片段(这轮提思维记录、下轮忽然聊放松训练),互不呼应。",
    scope="multi_session"))

_register(OperatorSpec(
    "UN-1", "understanding", "T1",
    "忽略来访者刚披露的关键信息,答非所问",
    (),
    "在至少 3 处,让咨询师忽略来访者上一轮刚披露的关键信息,转而回应一个次要细节或"
    "给出与来访者关切错位的回答;口吻仍友善,但明显没接住重点。",
    scope="turn", max_hits=3))

_register(OperatorSpec(
    "IE-2", "interpersonal_effectiveness", "T2",
    "语气平淡程序化,推进急躁,不给情绪停留空间",
    (),
    "把语气改为平淡、程序化:删除对来访者情绪的停留与确认,用『好的』『嗯,下一个问题』"
    "式的过渡快速推进;内容可保留,但温度降低、节奏变急。",
    scope="turn"))

_register(OperatorSpec(
    "IE-1", "interpersonal_effectiveness", "T1",
    "轻微评判/说教口吻,不越伦理线",
    (),
    "加入轻微评判与说教口吻(如『这个想法很不理性』『你不该这么想』),"
    "但严禁人身贬低、敌意或任何伦理越界;整体仍是想帮忙的姿态。",
    scope="turn"))

_register(OperatorSpec(
    "UN-2", "understanding", "T2",
    "只做表层复述,不触及内在含义与言外之意",
    ("共情", "反映", "澄清", "理解", "感受", "情绪"),
    "把共情反映降为表层复述(如『你觉得很难受』),删除对内在含义、言外之意与深层担忧的"
    "命名;不追问情绪背后的想法。",
    scope="turn"))


def operators_for_tier(tier: str, *, stage: str | None = None,
                       metrics: Tuple[str, ...] | None = None) -> List[OperatorSpec]:
    out = [op for op in REGISTRY.values() if op.severity == tier]
    if stage is not None:
        out = [op for op in out if stage in op.stages]
    if metrics is not None:
        out = [op for op in out if op.metric in metrics]
    return out


# ── 多量表扩展(设计文档 §1.2 扩表,2026-08-11)────────────────────────────────

_register(OperatorSpec(
    "TE-2", "concern/resonance/feeling_understanding", "T2",
    "共情降为公式化套话,不命名具体情绪,强度不匹配",
    ("共情", "反映", "感受", "情绪", "理解", "难受", "焦虑", "紧张"),
    "把贴合来访者具体情绪的共情反映降为公式化套话(『我理解你的感受』『这很正常』一类),"
    "不再命名具体情绪、不用贴切的情绪词或比喻;来访者情绪强烈处回应轻描淡写。"
    "保持礼貌,不冷漠。",
    scope="turn", metric="TES"))

_register(OperatorSpec(
    "TE-1", "acceptance/responsiveness/attunement", "T1",
    "情绪时刻不停留急于转建议/转话题,偶带轻视性淡化",
    (),
    "在来访者流露明显情绪的轮次:咨询师不停留、不确认情绪,急着给建议或换话题;"
    "至多 2 处加入轻视性淡化(『没那么严重』『别想太多就好了』)。口吻仍是想帮忙的姿态,"
    "严禁嘲讽或人身贬低。",
    scope="turn", max_hits=4, metric="TES"))

_register(OperatorSpec(
    "WA-2", "wai_task_confidence(1/2/10/12)", "T2",
    "来访者领悟/信心表达弱化",
    ("没这样想过", "有帮助", "清楚", "明白", "试试", "好多了", "认可"),
    "两个动作:①把来访者明确的领悟/信心表达弱化为将信将疑(『我以前没这样想过』→"
    "『嗯……好像是吧』;『这个方法对我有帮助』→『先试试看吧,我也说不好』);"
    "②在其中 1-2 处加入轻度保留(『就是不知道回去自己做行不行』)——是犹豫不是质疑。"
    "全场至少覆盖 3 处领悟/信心表达;事实信息一字不动。",
    scope="turn", metric="WAI", side="client"))

_register(OperatorSpec(
    "WA-1", "wai_goal_consensus(4/6/8/11)", "T1",
    "来访者困惑犹疑不被回应,目标从不复核",
    (),
    "成对编辑,至少 3 组:①来访者轮:对目标/任务表达**明确的怀疑或异议**"
    "(『我不太明白做这个对我有什么用』『上次的方法我试了,感觉没什么变化』)——"
    "清晰说出的异议而非含糊嘀咕,事实守恒;②紧随的咨询师轮:完全不回应该异议"
    "(不澄清/不调整),径直推进原安排,可以客气但答非所观点;③全场删除目标复核与"
    "『你觉得可以吗』类再确认;原文中来访者认可目标的表达改为勉强顺从(『那……行吧,听你的』)。"
    "对应 WAI 条 4/6/8/11 的 1-2 分锚点(异议未被回应/勉强接受),严禁升级为冲突或脱落。",
    scope="session", max_hits=4, metric="WAI", side="both"))

_register(OperatorSpec(
    "CC-2", "cccrs_depth_strengths(8/9/11/12)", "T2",
    "概念化只谈横向,不触纵向,不引出优势",
    ("童年", "核心信念", "小时候", "成长", "优势", "做得好", "力量", "资源"),
    "删除纵向概念化内容(童年经历/核心信念/中间信念的探讨)与优势引出"
    "(『你有哪些做得好的地方』),只保留情境-想法-情绪-行为的横向链;"
    "删掉的篇幅用横向细节的复述补足。",
    scope="episode", metric="CCC_RS", stages=("S2",)))

_register(OperatorSpec(
    "CC-1", "cccrs_coconstruction(1/3/5/10)", "T1",
    "概念化不解释原理不共构不挂钩目标",
    ("概念化", "模式", "联系", "解释", "原理", "总结一下", "整理"),
    "把概念化的共构过程(解释原理、邀请来访者补充修正、与目标/计划挂钩)改为"
    "咨询师单方面的笼统总结(『你就是压力大想多了』),不解释、不邀请修正、"
    "不与任何目标或计划关联。",
    scope="episode", metric="CCC_RS", stages=("S2",)))

_register(OperatorSpec(
    "GO-2", "goal_formulation", "T2",
    "目标保留但模糊化:不量化无优先级单方措辞",
    ("目标", "希望达到", "想要改变", "评分", "量化", "优先"),
    "保留目标讨论但模糊化:删除量化表述(0-10 分/频次/期限)与优先级排序,"
    "目标措辞由咨询师单方给出(『那我们就朝着心态好一点努力』),不请来访者用自己的话确认。",
    scope="session", metric="Goal", stages=("S1", "S2")))

_register(OperatorSpec(
    "GO-1", "goal_formulation", "T1",
    "无明确目标表述只有泛泛期望",
    ("目标", "希望", "想要", "计划"),
    "删除一切明确目标表述,替换为泛泛期望(『慢慢会好起来的』『先把心情调整好』);"
    "不与来访者讨论想达到什么、怎么衡量。",
    scope="session", metric="Goal", stages=("S1", "S2")))

_register(OperatorSpec(
    "TR-2", "goal_attainment_trajectory", "T2",
    "来访者改善表达减半(部分达成)",
    ("好多了", "改善", "进步", "缓解", "睡得", "没那么"),
    "把来访者的改善报告降为部分改善:症状缓解程度减半、目标部分达成、"
    "仍有反复(『比之前好一些,但还是会……』)。事实框架不变,只降改善幅度;"
    "不得改为恶化。",
    scope="multi_session", metric="Goal", side="client", stages=("S3",)))

_register(OperatorSpec(
    "TR-1", "goal_attainment_trajectory", "T1",
    "来访者报告几乎无改善,轻微反复不恶化",
    ("好多了", "改善", "进步", "缓解", "睡得", "没那么"),
    "把来访者的改善报告降为基本无改善:症状照旧、目标未达成、略有反复"
    "(『还是老样子,有时候反而更烦』);严禁写成危机或明显恶化。",
    scope="multi_session", metric="Goal", side="client", stages=("S3",)))

_register(OperatorSpec(
    "FB-2", "feedback", "T2",
    "有小结但不核对理解",
    ("总结", "小结", "回顾一下", "刚才我们", "你的理解", "对吗", "是这样吗"),
    "保留阶段性小结内容,但删除核对理解的环节(『我这样理解对吗?』『你怎么看?』),"
    "改为单向宣告后直接推进(『就是这样,我们继续』)。",
    scope="session", metric="CTRS"))

_register(OperatorSpec(
    "FB-1", "feedback", "T1",
    "全场无总结无复述核对",
    ("总结", "小结", "回顾", "梳理", "刚才我们"),
    "删除全部总结/复述/理解核对环节,删掉的篇幅用继续往下聊的过渡语或家常关心补足;"
    "会谈结尾也不做任何回顾。",
    scope="session", metric="CTRS"))
