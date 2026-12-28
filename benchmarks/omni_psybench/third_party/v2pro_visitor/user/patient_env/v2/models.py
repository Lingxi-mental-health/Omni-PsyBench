# -*- coding: utf-8 -*-
"""PatientEnv v2 的状态对象（V2_DESIGN §0/§4/§9）。

相对 v1（patient_env/models.py）的变化：
- 删 emotions / patient_crisis_flags / counselor_crisis 字段（训练时由 reward
  模型事后打标，患者模型不做自我标注）；
- 加 update_rule 开关："logit"（V2_DESIGN §5.2，默认）/ "linear"（旧行为，A/B 用）；
- alliance / resistance / emotion_negativity 是轮级快变量（模型每轮报 delta）；
- insight / distortion 会话内冻结（临床时间尺度，§9.4/§9.5），只在 session 末
  review 时更新；它们仍保留在状态里供 outcome_dict / 画像初值 / 跨会话 carryover。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PatientState:
    """五维累积状态。初值由 profile_init.init_state_from_profile 按画像给定。"""

    alliance: float = 40.0
    resistance: float = 30.0
    emotion_negativity: float = 60.0
    insight: float = 20.0
    distortion: float = 50.0
    update_rule: str = "logit"          # "logit"（默认）| "linear"（A/B 对照）
    ema_lambda: float = 0.0             # 步长系数(0=直接累加);2026-09-30 默认关,与 SCALE=25 配平
    # 可塑性因子：患者自报 delta 进环境累计时按此缩放（<1 变慢、>1 变快）。
    # 由 init_state_from_profile 按难度/初值推导，刻画"人格僵化程度"——
    # hard 来访者同样的共情/面质，状态移动就是比 easy 小（V2_DESIGN §5.4）。
    plasticity: float = 1.0

    # 环外标注留位：危机/情绪由 reward 模型事后打，患者侧不维护，仅在此留槽。
    notes: list[str] = field(default_factory=list)

    def outcome_dict(self) -> dict[str, float]:
        """五维字段（供 score_session / reward）。注意 v2 初值与动力学已变，
        绝对值与 v1 不可直接比——训练侧用 final − init 对齐口径（V2_DESIGN §9）。"""
        return {
            "alliance": self.alliance,
            "resistance": self.resistance,
            "emotion_negativity": self.emotion_negativity,
            "insight": self.insight,
            "distortion": self.distortion,
        }

    def as_dict(self) -> dict[str, float]:
        return self.outcome_dict()

    def full_dict(self) -> dict[str, Any]:
        return {**self.outcome_dict(), "update_rule": self.update_rule,
                "ema_lambda": self.ema_lambda, "plasticity": self.plasticity}


@dataclass(frozen=True)
class PatientReply:
    """v2 的极简输出（V2_DESIGN §1.1）：一句话 + 三个 delta + 结束标记。"""

    patient_utterance: str
    alliance_delta: int
    resistance_delta: int
    negativity_delta: int
    should_end_session: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "patient_utterance": self.patient_utterance,
            "alliance_delta": self.alliance_delta,
            "resistance_delta": self.resistance_delta,
            "negativity_delta": self.negativity_delta,
            "should_end_session": self.should_end_session,
        }
