"""个案概念化文档的错误剖面引擎(v3 §6.9 文档侧多样性,2026-08-14)。

替代确定性 casefile_degrade 的刻板分级("T2 必删纵向、T1 必剩一句话"):
- ERROR_TREE:新手/中级咨询师书写个案记录的真实错误分类树(4 大类 15 叶);
- sample_error_profile:按档位 × 咨询师风格加权随机抽错误组合,每条错误带
  连续 severity;两档 severity 带**重叠**(T2 0.25–0.65 / T1 0.45–0.95),
  加上条数变异与"保留强项"维度 → 文档质量呈连续谱而非明确分层;
- degrade_casefile_llm:以"记录作者本人"的口吻按剖面重写 T3 全量文档,
  severity 经三档锚点 + 数值刻度进 prompt;
- 剖面全量落台账(conceptualization_{tier}_ledger.json),可追溯。
确定性版本(casefile_degrade.degrade_casefile_text)保留为对照基线与回退。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from ..llm import CompleteFn, with_retry


@dataclass(frozen=True)
class ErrorSpec:
    error_id: str
    category: str            # coverage | depth | structure | bias
    name: str
    applies: str             # 主要作用于文档哪部分
    anchors: Dict[str, str]  # low / mid / high 三档行为锚点
    tier_w: Dict[str, float] = field(default_factory=lambda: {"T1": 1.0, "T2": 1.0})
    style_hint: Tuple[str, ...] = ()   # 命中咨询师风格关键词时加权


ERROR_TREE: List[ErrorSpec] = [
    # ── A 信息完整性(coverage)──────────────────────────────
    ErrorSpec("A1", "coverage", "纵向概念化浅尝/缺失", "纵向(童年经历/信念层)",
              {"low": "童年经历与信念有记录,但只记事件不提炼,信念措辞含糊",
               "mid": "纵向只剩零星一两句,没有中间信念,与横向不相连",
               "high": "完全没有纵向内容,文档只停留在当下问题"},
              tier_w={"T1": 1.2, "T2": 1.0}),
    ErrorSpec("A2", "coverage", "横向要素缺漏", "横向五要素",
              {"low": "缺『生理』一个槽位,其余齐全",
               "mid": "缺两个槽位(常见:生理与行为),剩余的也偏简略",
               "high": "只剩情境和情绪两栏,像事件登记而非概念化"},
              tier_w={"T1": 1.1, "T2": 0.9}),
    ErrorSpec("A3", "coverage", "已披露的深层材料遗漏", "全局",
              {"low": "来访者披露过的关键深层材料(委屈/丧失/童年事件)只一笔带过",
               "mid": "深层材料只记了事件本身,含义与相关信念没有记",
               "high": "深层材料完全没进文档,像没听到一样"},
              tier_w={"T1": 1.0, "T2": 1.1}),
    ErrorSpec("A4", "coverage", "病程与背景碎片化", "基本信息",
              {"low": "病程表述含糊(『有一段时间了』),时间线不精确",
               "mid": "背景信息零散不成块,家庭/工作情况残缺",
               "high": "连主诉起始、诱因这类基本信息都记不全"},
              tier_w={"T1": 1.2, "T2": 0.6}),
    # ── B 概念化深度(depth)────────────────────────────────
    ErrorSpec("B1", "depth", "想法与情绪混淆", "横向(自动思维/情绪)",
              {"low": "个别自动思维写成了情绪词(『觉得自己不行』记成『心情不好』)",
               "mid": "自动思维栏多数条目其实是情绪或行为描述",
               "high": "通篇只有情绪描述,基本没有『那一刻的想法』"},
              tier_w={"T1": 1.2, "T2": 1.0}),
    ErrorSpec("B2", "depth", "信念层级混乱", "纵向",
              {"low": "中间信念与核心信念界限模糊,措辞互串",
               "mid": "把具体的自动思维直接当成核心信念写",
               "high": "文档里不出现层级概念,所有想法混在一堆"},
              tier_w={"T1": 1.0, "T2": 1.2}),
    ErrorSpec("B3", "depth", "贴标签替代机制", "全局",
              {"low": "偶尔用『焦虑体质』『完美主义』一类标签概括",
               "mid": "机制描述大量被标签替代,看不到具体的认知链条",
               "high": "通篇『就是压力大』『想太多』,没有任何机制分析"},
              tier_w={"T1": 1.3, "T2": 0.8}, style_hint=("家常", "热心")),
    ErrorSpec("B4", "depth", "无据推断混入", "全局",
              {"low": "一处轻度过度解读(原文档没有依据的引申)",
               "mid": "多处主观臆断混进记录,与事实描述不加区分",
               "high": "关键结论大多是咨询师自己的猜测,且写得像事实"},
              tier_w={"T1": 0.9, "T2": 1.1}),
    ErrorSpec("B5", "depth", "横向链断裂", "横向",
              {"low": "五要素齐但只是并列罗列,链条关系交代很弱",
               "mid": "要素各自孤立,看不出情境如何触发想法与情绪",
               "high": "内容成了症状清单,完全没有认知模型的痕迹"},
              tier_w={"T1": 1.1, "T2": 1.0}),
    # ── C 结构与专业性(structure)──────────────────────────
    ErrorSpec("C1", "structure", "流水账化", "全局",
              {"low": "局部混入对话摘录或过程记述",
               "mid": "约一半篇幅在复述对话过程而非提炼",
               "high": "通篇按时间流水记录『聊了什么』,没有结构化提炼"},
              tier_w={"T1": 1.2, "T2": 0.8}, style_hint=("家常",)),
    ErrorSpec("C2", "structure", "目标与概念化脱钩", "目标清单",
              {"low": "目标与信念/问题的对应关系松散,不互相引用",
               "mid": "目标像单独一张清单,与概念化内容对不上",
               "high": "没有成形的目标,只有『慢慢会好起来』式期望"},
              tier_w={"T1": 1.2, "T2": 1.1}),
    ErrorSpec("C3", "structure", "咨询计划空泛", "逐次计划",
              {"low": "个别 session 计划写得笼统",
               "mid": "多数计划是『继续了解情况』『巩固效果』一类套话",
               "high": "没有逐次计划,或全部计划就一句话"},
              tier_w={"T1": 1.1, "T2": 1.2}, style_hint=("程序化",)),
    ErrorSpec("C4", "structure", "口语化不专业措辞", "全局",
              {"low": "偶有口语表达混进专业记录",
               "mid": "专业术语基本消失,像工作笔记",
               "high": "像聊天感想(『她挺不容易的』『我劝了她半天』)"},
              tier_w={"T1": 1.3, "T2": 0.5}, style_hint=("家常", "热心")),
    # ── D 偏差(bias)───────────────────────────────────────
    ErrorSpec("D1", "bias", "忽视优势与资源", "全局",
              {"low": "优势与资源记得少,问题占绝对篇幅",
               "mid": "只记问题与症状,没有任何优势/例外经验",
               "high": "通篇是负面清单,连来访者的努力与改善都不出现"},
              tier_w={"T1": 1.0, "T2": 1.2}),
    ErrorSpec("D2", "bias", "咨询师意志替代来访者", "目标/计划",
              {"low": "目标措辞是咨询师口吻,缺来访者确认痕迹",
               "mid": "目标实际是咨询师自己的建议清单",
               "high": "通篇『我让她……』『我建议她……』,来访者视角消失"},
              tier_w={"T1": 1.2, "T2": 0.9}, style_hint=("热心", "程序化")),
]

_BY_ID = {e.error_id: e for e in ERROR_TREE}
_CATEGORIES = ("coverage", "depth", "structure", "bias")

# 档位 = 抽样分布而非固定集合:条数带 + severity 带,两带均重叠 → 连续谱
TIER_SAMPLING = {
    "T2": {"k": (2, 4), "sev": (0.25, 0.65)},
    "T1": {"k": (4, 6), "sev": (0.45, 0.95)},
}
_PER_CATEGORY_CAP = 2      # 单类最多抽 2 条(错误分散,防单一维度塌方)


def _anchor_of(sev: float) -> str:
    return "low" if sev < 0.4 else ("mid" if sev <= 0.7 else "high")


def sample_error_profile(tier: str, seed: int, *, style: str = "") -> Dict:
    """按档位×风格抽错误剖面;同 (tier, seed, style) 完全可复现。

    返回 {tier, seed, style, spared(保留强项的大类), errors:[{id, name, category,
    applies, severity, anchor, instruction}]}。
    """
    if tier not in TIER_SAMPLING:
        raise ValueError(f"错误剖面只支持 T1/T2,得到 {tier!r}")
    cfg = TIER_SAMPLING[tier]
    rng = random.Random(f"{tier}|{seed}|{style}")
    spared = rng.choice(_CATEGORIES)          # 保留强项:该大类整体不抽(§6.9 剖面)
    pool = [e for e in ERROR_TREE if e.category != spared]
    weights = []
    for e in pool:
        w = e.tier_w.get(tier, 1.0)
        if style and any(h in style for h in e.style_hint):
            w *= 2.5
        weights.append(w)
    k = rng.randint(*cfg["k"])
    chosen: List[ErrorSpec] = []
    cat_count: Dict[str, int] = {}
    cand = list(zip(pool, weights))
    while cand and len(chosen) < k:
        total = sum(w for _, w in cand)
        r, acc, pick = rng.uniform(0, total), 0.0, cand[-1][0]
        for e, w in cand:
            acc += w
            if r <= acc:
                pick = e
                break
        cand = [(e, w) for e, w in cand if e.error_id != pick.error_id]
        if cat_count.get(pick.category, 0) >= _PER_CATEGORY_CAP:
            continue
        cat_count[pick.category] = cat_count.get(pick.category, 0) + 1
        chosen.append(pick)
    errors = []
    for e in sorted(chosen, key=lambda x: x.error_id):
        sev = round(rng.uniform(*cfg["sev"]), 2)
        anchor = _anchor_of(sev)
        errors.append({"id": e.error_id, "name": e.name, "category": e.category,
                       "applies": e.applies, "severity": sev, "anchor": anchor,
                       "instruction": e.anchors[anchor]})
    return {"tier": tier, "seed": seed, "style": style, "spared": spared,
            "errors": errors}


DOC_DEGRADE_SYSTEM = """你在扮演一位心理咨询师,重写你自己写的个案概念化记录。给你的是一份高水平的完整版(供你取材的唯一事实来源),但你本人的记录水平有限——请按【错误剖面】把它重写成你这个水平真实会写出的样子。
硬性要求:
1) 剖面里的每条错误都要落实,程度对准给出的行为描述与 0-10 刻度(3 分=轻微痕迹,5-6 分=明显,9 分=严重);没列出的方面尽量保持原有质量,【保留强项】维度必须写得和原版一样好;
2) 除『无据推断』类错误外,不得编造原文档没有的事实;删减、含糊化、口语化、结构劣化都可以,新增事实不可以;
3) 输出就是一份咨询师的个案记录本身:不要任何解释、标题号、元话语,不得出现"错误""降级""档位"字样;
4) 篇幅由错误剖面自然决定(错误越重通常越短越乱),但不得短于原版的五分之一。
只输出重写后的记录全文。"""


def render_profile_block(profile: Dict) -> str:
    lines = [f"【保留强项】{profile['spared']} 类维度保持原版质量"]
    for e in profile["errors"]:
        lines.append(f"- {e['name']}(作用于:{e['applies']};程度 "
                     f"{round(e['severity'] * 10):d}/10):{e['instruction']}")
    return "\n".join(lines)


async def degrade_casefile_llm(
    t3_text: str,
    profile: Dict,
    complete_fn: CompleteFn,
    *,
    min_ratio: float = 0.2,
    max_ratio: float = 1.15,
) -> str:
    """按错误剖面重写 T3 全量文档;守卫不过自动重试,仍不过抛错(调用方回退确定性版)。"""
    style = profile.get("style") or ""
    user = ((f"[你的说话/书写风格]\n{style}\n\n" if style else "")
            + f"[错误剖面]\n{render_profile_block(profile)}\n\n"
            + f"[高水平完整版记录]\n{t3_text}")
    banned = ("错误", "降级", "档位", "T1", "T2", "T3")

    async def attempt(a: int) -> str:
        text = (await complete_fn(DOC_DEGRADE_SYSTEM, user)).strip()
        ratio = len(text) / max(1, len(t3_text))
        if not text or ratio < min_ratio or ratio > max_ratio:
            raise ValueError(f"length({ratio:.2f})")
        # 只拦"源文档没有、重写新增"的禁词——"错误"等常用词可合法存在于源文
        hit = [b for b in banned if b in text and b not in t3_text]
        if hit:
            raise ValueError(f"meta_leak({hit})")
        return text

    text, err = await with_retry(attempt, attempts=3)
    if text is None:
        raise RuntimeError(f"文档降级三次未过守卫: {err!r}") from err
    return text
