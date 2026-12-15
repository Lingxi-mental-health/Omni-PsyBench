# -*- coding: utf-8 -*-
"""画像初始化与跨会话机制（V2_DESIGN §3、§6）。

v1 全员恒定初值（a40/r30/n60/i20/d50），v2 改为每个画像五维起点不同——
init_state_from_profile 纯代码、无模型调用，把画像字段映射到五维初值。

阈值（±2/±3/±4）与 difficulty 基线都是启发式、未经校准（V2_DESIGN §3 ponytail），
是让「画像决定初值」的最小可行版本，系数后续用真人语料或环外校准（§5.3）拟合。
"""
from __future__ import annotations

import re

from .dynamics import _clip
from .models import PatientState

# (alliance, resistance, insight, distortion)——标注者对治疗难度的整体判断。
DIFFICULTY_BASE: dict[str, tuple[float, float, float, float]] = {
    "easy":   (45, 25, 35, 45),
    "medium": (40, 32, 28, 55),
    "hard":   (32, 45, 18, 68),
}

# 难度 → 可塑性因子（V2_DESIGN §5.4）：患者自报 delta 进环境累计时按此缩放。
# 同时实现两件事：① 整体降速（此前全画像 1.0，T3 下 12 场内 alliance/negativity
# 双双顶/触底，变化过快）；② 难度分化——hard 来访者人格更僵化，同样的共情/
# 面质状态移动更小。系数为启发式，与 DIFFICULTY_BASE 同级别，校准路径同 §5.3。
DIFFICULTY_PLASTICITY: dict[str, float] = {
    "easy": 0.70, "medium": 0.45, "hard": 0.25,
}

# 核心信念绝对化词（「必须」「随时」「都是」每条 +2 distortion）。
_ABS_MARKERS = ("必须", "随时", "都是", "不能", "只有", "一旦")


def parse_score(text: str, name: str) -> int | None:
    r"""从 medical_history 文本里解析量表分。

    兼容写法：'SAS 62'、'SAS62'、'SAS得分52'、'SAS 得分 52'、'SDS47分'、
    'SAS标准分52分' 等。（此前正则 `SAS\s*(\d+)` 无法匹配 'SAS得分52'，
    导致全部画像 negativity 落到兜底 60 ——这是修复前 negativity
    画像间无差异的真正原因；'标准分' 写法同病，约 42 个画像中招。）
    """
    m = re.search(
        rf"{name}\s*(?:(?:得分|评分|为|标准分)\s*)?[:：]?\s*(\d+)",
        text or "",
    )
    return int(m.group(1)) if m else None


def init_state_from_profile(p: dict, carryover: dict | None = None,
                            update_rule: str = "logit") -> PatientState:
    """按画像推导五维初值；carryover 为历次会话累计的慢变量（V2_DESIGN §6.2）。"""
    alliance, resistance, insight, distortion = DIFFICULTY_BASE[p["difficulty"]]

    abs_count = sum(any(m in b for m in _ABS_MARKERS)
                    for b in p.get("core_beliefs", []))
    distortion += 2 * abs_count + 3 * len(p.get("distortion_types", []))

    if any(("意识到" in e or "明白" in e or "懂得" in e)
           for e in p.get("growth_experiences", [])):
        insight += 4

    # negativity（负性情绪）= 焦虑与抑郁的复合，取 (SAS+SDS)/2。
    # 仅 SAS 时区分度不足（全挤 50~60）；组合后 easy~48-50 / medium~54-57 / hard~59-62，
    # 且与难度单调一致（V2_TUNED_DESIGN §8.1 修复项）。
    mh = p.get("medical_history", "")
    sas = parse_score(mh, "SAS")
    sds = parse_score(mh, "SDS")
    if sas is not None and sds is not None:
        negativity = (sas + sds) / 2.0
    elif sas is not None:
        negativity = float(sas)
    else:
        negativity = 60.0

    if carryover:  # 跨会话累计（insight/distortion/negativity 在画像基线上累加）
        insight += carryover.get("insight", 0)
        distortion += carryover.get("distortion", 0)
        negativity += carryover.get("negativity", 0)

    return PatientState(
        alliance=alliance, resistance=resistance,
        emotion_negativity=_clip(negativity),
        insight=_clip(insight), distortion=_clip(distortion),
        update_rule=update_rule,
        plasticity=DIFFICULTY_PLASTICITY.get(p["difficulty"], 1.0),
    )


def cross_session_init(trait_base: float, prev_end: float,
                       gap_weeks: float = 1, half_life: float = 3) -> float:
    """alliance / resistance 的跨会话残留（V2_DESIGN §6.3）。

    bond 有记忆但随时间淡忘：指数衰减 + 画像基线回拉。上次聊崩（prev_end<base）
    这次起点偏低；反之进门就暖。half_life=3 周是拍的（无纵向数据校准），留作超参。
    """
    residual = (prev_end - trait_base) * 0.5 ** (gap_weeks / half_life)
    return _clip(trait_base + residual)
