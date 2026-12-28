# -*- coding: utf-8 -*-
"""PatientEnv v2 专属的三维状态档位渲染（替代 state_tiers/tiers.py）。

与旧版（state_tiers.tiers）的两点本质区别：

1. 通用化。旧版文案是按特定画像的口吻写的（"娃儿""收工""社区填表"），
   换了画像就出戏。本版只写**与画像无关的通用说话状态**——话多话少、
   碎不碎、绕不绕，具体生活细节一律不出现，交给画像自己的【成长经历】
   【心里压着的事】去提供。

2. 状态档位与长度/形态强绑定（对齐真人分布）。旧版只描述行为倾向、
   从不约束长度，导致各档位输出都偏长、档间无分化（v2_first 实测
   easy/medium/hard 中位 30/31/27，几乎无差别）。真人 gelou 参照是
   中位 7 字、≤10 字占 55%、≤2 字占 36% 的强左偏 U 形——短答是**常态**。
   本版把"此刻该说多少、说多碎"直接写进档位文案，让 alliance 低 /
   resistance 高 / negativity 高 这些状态**真正转化成短、断、少**。

渲染纪律（沿用 ab_disclosure_wording 验证过的）：只描述说话的状态和
分寸，不命名情绪名词，不评判关系，不把档位说出口。档位名仅为内部索引。
"""
from __future__ import annotations

# 三维快变量的档位阈值与文案。
# band: "low" 低于 low_max，"high" 高于等于 high_min，其余 "mid"。
# 阈值与 V2_DESIGN §3 的画像初值配套（见 run_v2_experiment.init_state_from_profile）。
#
# 设计原则：每个维度独立描述一类"话语形态"，且至少有一个档位明确把话**压短**，
# 让三个维度叠加后能稳定产出真人的 U 形短答分布。
STATE_TIERS_V2: dict[str, dict] = {
    # ---- 联盟：决定"愿不愿意为他多说" ----------------------------------------
    # 低联盟 → 应付式短答（真人大头）；高联盟 → 才愿意展开说一段。
    "alliance": {
        "low_max": 38, "high_min": 55,
        "bands": {
            "low": (
                "你跟他没什么可说的。他问一句，你答一句，答完就停，"
                "多是两三句话打发——“还行”“就那样”“没什么”。"
                "不主动补充，也不解释为什么不讲。"
            ),
            "mid": (
                "你会回答他问的，但不会主动多说。他问到哪儿你说到哪儿，"
                "一般一两句话；他想多听，你才再多给一点。"
            ),
            "high": (
                "你愿意跟他多说了。他一问，你能连着说上三四句，"
                "把事情的来龙去脉、当时的细节都带出来，不用他一句句挤。"
            ),
        },
    },
    # ---- 阻抗：决定"卡壳、绕开、口是心非" ------------------------------------
    # 高阻抗 → 极短 + 回避套话；这是 ≤2 字超短答（嗯/不晓得/忘了）的主要来源。
    "resistance": {
        "low_max": 28, "high_min": 40,
        "bands": {
            "low": (
                "他问什么你接什么，不绕。让你不舒服的地方你也照实说，"
                "顶回去也是直接顶，不含糊。"
            ),
            "mid": (
                "大部分能答。个别地方你不想碰，就用“说不好”“也说不清楚”"
                "一句话带过去，或者把话岔到别的事上。"
            ),
            "high": (
                "你不太想开口。多半是“嗯”“不晓得”“忘了”“没啥”这么一两个字，"
                "问急了顶一句“问这个干啥”。他讲得再对，你也只是“哦”“好的”，"
                "应完心里并不打算照做。"
            ),
        },
    },
    # ---- 负性情绪：决定"稳不稳、碎不碎" --------------------------------------
    # 高负性 → 话断、重复、说不上来；情绪上来时人反而说不出长句。
    "emotion_negativity": {
        "low_max": 55, "high_min": 72,
        "bands": {
            "low": (
                "你心里还算平。说话顺，一件能说完，中间不打磕绊。"
            ),
            "mid": (
                "心里那点事一直压着。说起它，话会变快、会重复；"
                "不说它的时候，还能正常应付。"
            ),
            "high": (
                "你心里堵得慌，话到嘴边说不出来。说得短、说一半就停，"
                "“就是”“说不好”“我我”这么卡着；身上先有反应——心口堵、"
                "嗓子发紧。情绪一上来，反而更说不出整话。"
            ),
        },
    },
    # ---- 领悟：能不能把事“串起来”、看到自己身上的模式 ------------------------
    # 低领悟 → 只会说“不晓得为什么”；高领悟 → 能自己把因果连起来。
    "insight": {
        "low_max": 28, "high_min": 40,
        "bands": {
            "low": (
                "为什么会这样，你说不上来，也没往那想过。问就是“不晓得”"
                "“就是命不好”“习惯了”。事情在你这儿是一件一件堆着的，"
                "串不成线。"
            ),
            "mid": (
                "偶尔话说到一半，你会自己愣一下——好像那一瞬间看到自己"
                "是怎么回事了。但这念头留不住，得他正好问到，你才递得出半句。"
            ),
            "high": (
                "有些事你自己已经连上了：对谁最容易急、急之前哪儿先紧。"
                "能说出“我冲他这样，其实是怕……”这种话，说完自己也怔一下。"
            ),
        },
    },
    # ---- 认知扭曲：认死理的程度 ----------------------------------------------
    # 低扭曲 → 摆事实能听进去；高扭曲 → 事一定性，别的说法都像借口。
    "distortion": {
        "low_max": 60, "high_min": 78,
        "bands": {
            "low": (
                "事情是什么样，你大致认成什么样。偶尔往坏处想，"
                "别人摆两个事实，你能听得回来。"
            ),
            "mid": (
                "有些弯你天天走：一件小事能看到最坏的结果，一句平常话"
                "能听出嫌弃。人家劝，你嘴上应，心里那条道照走。"
            ),
            "high": (
                "事一定性，后面再有别的说法都像借口。他摆事实，"
                "你能找出几个“可是”。你不是不信他，是那个想法长在你身上了，"
                "松了它你不知道拿什么顶着。"
            ),
        },
    },
}

# 只渲染这三维快变量（V2_DESIGN §7：insight/distortion 会话内冻结、不进逐轮渲染，
# 它们的画像差异体现在【成长经历】【心里压着的事】的叙事里）。
RENDER_ORDER_V2 = ("alliance", "resistance", "emotion_negativity", "insight", "distortion")

TAIL_V2 = (
    "以上是你此刻说话的状态，体现在话多话少、顺不顺上，"
    "不是要你说出口的心情，也不要复述给咨询师。人物设定和已经发生的事不受影响。"
)


def tier_name_v2(dim: str, value: float) -> str:
    t = STATE_TIERS_V2[dim]
    if value < t["low_max"]:
        return "low"
    if value >= t["high_min"]:
        return "high"
    return "mid"


def render_tier_text_v2(state: dict) -> str:
    """把三维快变量渲染成一段「此刻你的样子」通用文案（不含标题，标题由外层加）。

    state: {"alliance":.., "resistance":.., "emotion_negativity":.., ...}
    返回三维文案的拼接（每维一行）。
    """
    parts = []
    for dim in RENDER_ORDER_V2:
        band = tier_name_v2(dim, state[dim])
        parts.append(STATE_TIERS_V2[dim]["bands"][band])
    return "\n".join(parts)


# ============================================================
# 连续化渲染：3 段锚点文案不动，叠加「档内位置修饰 + 临界点提示」，
# 把分辨率从「3 档」扩展为「档 × 档内相对位置」的连续谱，prompt 只多半句。
# ============================================================

# 档内位置的程度修饰：low/mid/high 三档各自的「靠下沿 / 居中 / 靠上沿」口吻。
# 只描述「程度深浅」，不改变行为描述本身，避免文案膨胀。
_POS_MODIFIER = {
    "alliance": {
        "low":  ("完全不想多说", "不太想多说", "稍微愿意搭一句话"),
        "mid":  ("刚能聊几句", "能一问一答", "已经比较愿意说了"),
        "high": ("愿意主动讲了", "很愿意跟他讲", "几乎什么都愿意跟他说"),
    },
    "resistance": {
        "low":  ("基本不设防", "不太设防", "偶尔会绕一下"),
        "mid":  ("有点提防", "有几处不愿碰", "明显在躲某些话题"),
        "high": ("一直防着", "防得很紧", "几乎是拒不配合"),
    },
    "emotion_negativity": {
        "low":  ("心里还算松", "比较平静", "几乎不难受"),
        "mid":  ("有点堵", "压着事", "堵得明显"),
        "high": ("堵得难受", "快绷不住了", "满到要溢出来"),
    },
    "insight": {
        "low":  ("完全没想过为什么", "很少想为什么", "偶尔才想一下"),
        "mid":  ("偶尔能意识到一点", "有时能串起来一点", "隐隐能看出些门道"),
        "high": ("常能看到自己的模式", "很能看清自己", "几乎一下就明白自己在做什么"),
    },
    "distortion": {
        "low":  ("不怎么认死理", "想得还算开", "基本能就事论事"),
        "mid":  ("有点爱往坏处想", "容易往死胡同里钻", "明显爱钻牛角尖"),
        "high": ("很认死理", "认定了就拉不回来", "油盐不进"),
    },
}

# 临界点提示：逼近下一档边界时的心理状态。
_EDGE_HINT = {
    ("alliance", "high"): "再多一点信任，你就快愿意把心里话掏出来了。",
    ("alliance", "low"):  "再冷淡一点，你就快连话都不想回了。",
    ("resistance", "high"): "再被逼近一步，你就快把人顶回去了。",
    ("resistance", "low"):  "再放松一点，你就快不设防了。",
    ("emotion_negativity", "high"): "再压一下，你就快当着他的面绷不住了。",
    ("emotion_negativity", "low"):  "再松一点，你这口气就快缓过来了。",
    ("insight", "high"): "再往前想一步，你就快自己把这事儿看穿了。",
    ("insight", "low"):  "再糊涂一点，你就快完全说不上是为什么了。",
    ("distortion", "high"): "再认死理一点，谁劝你你都听不进去了。",
    ("distortion", "low"):  "再想得开一点，你就快能被事实说服了。",
}


def _band_span(dim: str, band: str) -> tuple[float, float]:
    """返回某档的值域 [lo, hi]。"""
    t = STATE_TIERS_V2[dim]
    lo_max, hi_min = t["low_max"], t["high_min"]
    if band == "low":
        return 0.0, lo_max
    if band == "high":
        return hi_min, 100.0
    return lo_max, hi_min


def render_dim_continuous(dim: str, value: float, edge_margin: float = 4.0) -> str:
    """连续渲染单个维度：档内位置修饰 + 临界点提示 + 锚点文案。

    value: 当前连续状态（0-100）。
    edge_margin: 距档边界多少格内算「临界」，触发提示。
    """
    t = STATE_TIERS_V2[dim]
    band = tier_name_v2(dim, value)
    lo, hi = _band_span(dim, band)
    # 档内相对位置 0..1
    frac = 0.5 if hi <= lo else (value - lo) / (hi - lo)
    pos_idx = 0 if frac < 0.33 else (2 if frac > 0.67 else 1)
    modifier = _POS_MODIFIER[dim][band][pos_idx]

    # 临界提示：靠近上沿→往更高档，靠近下沿→往更低档
    hint = ""
    if hi - value <= edge_margin and band != "high":
        nxt = "high" if band == "mid" else "mid"
        # 仅在更高档有对应提示时给（mid→high 用 high 提示，low→mid 不给，避免冗余）
        if (dim, nxt) in _EDGE_HINT and band == "mid":
            hint = _EDGE_HINT[(dim, nxt)]
    elif value - lo <= edge_margin and band != "low":
        prv = "low" if band == "mid" else "mid"
        if (dim, prv) in _EDGE_HINT and band == "mid":
            hint = _EDGE_HINT[(dim, prv)]

    base = t["bands"][band]
    parts = [f"（{modifier}）", base]
    if hint:
        parts.append(hint)
    return "".join(parts)


def render_tier_text_continuous(state: dict, edge_margin: float = 4.0) -> str:
    """连续版整段渲染（三维）。"""
    return "\n".join(render_dim_continuous(d, state[d], edge_margin)
                     for d in RENDER_ORDER_V2)
