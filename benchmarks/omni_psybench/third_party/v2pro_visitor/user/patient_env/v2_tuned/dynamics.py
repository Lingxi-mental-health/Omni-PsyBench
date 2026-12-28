# -*- coding: utf-8 -*-
"""状态累计规则（V2_DESIGN §5）：logit 非线性 + 方向不对称增益。

为什么不用线性 += delta：线性累计在 50 附近和 90 附近无差别放大同样 delta，
导致状态挤中段。临床上同样的干预在不同状态位置效果不同——联盟 30→50 靠几次
好共情，80→90 要持续稳定表现；高位一次失配就掉一截。

logit 空间：50 附近近乎线性，越靠近端点同样 delta 位移越小——自动获得
「越极端越难推」的惯性。方向不对称：信任建得慢、崩得快（alliance k_down>k_up）。
模型端无感：schema 不变，形状完全由代码侧控制。
"""
from __future__ import annotations

import math

# 各维度的不对称增益（V2_DESIGN §5.2，启发式初值，后续环外校准拟合）。
# k_up   = delta>0 时的增益；k_down = delta<0 时的增益。
# alliance：建得慢(1.0)、崩得快(1.4)；resistance：升得快(1.4)、降得慢(1.0)；
# negativity：升得快(1.2)、降得慢(1.0)（戳中痛点升起来容易、安抚下去慢）。
# 2026-09-30 调参(见 STATE_UPDATE_WALKTHROUGH [3] 末节):
# - k_down(alliance) 1.4→1.8、k_up(resistance) 1.4→1.6:加大「崩/升」不对称,
#   联盟更难建更易崩、阻抗更易升。
DIM_GAINS: dict[str, tuple[float, float]] = {
    "alliance":           (1.0, 1.8),
    "resistance":         (1.6, 1.0),
    "emotion_negativity": (1.2, 1.2),  # k_down 1.0→1.2：允许“说开了回落”，避免锁死高档
}

# 2026-09-30: 12→25,配合 ema_lambda 默认 0(原 0.5)——关掉 EMA 双旋钮,
# 单旋钮让中段(state≈50)放大倍率≈1:1(25/25),端点惯性仍由 logit 自带。
SCALE = 25.0


def _clip(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def update(state: float, delta: float, *, scale: float = SCALE,
           k_up: float = 1.0, k_down: float = 1.4,
           ema_lambda: float = 0.0) -> float:
    """logit 空间更新一个维度。state∈[0,100]，delta∈[-10,10]。

    ema_lambda>0 时按 EMA 向「目标 z」收敛而非直接累加:
        z_target = z + eff*delta/scale
        z2 = (1-λ)·z + λ·z_target
    效果:持续同向 delta 的长期值收敛到 δ/(λ·scale) 而非线性漂走;
    λ=0 保持旧行为(直接累加)。临床对应:单轮互动边际效应递减。
    """
    z = _logit(state / 100.0)
    eff = k_up if delta >= 0 else k_down
    z_target = z + eff * delta / scale
    if ema_lambda > 0.0:
        z2 = (1.0 - ema_lambda) * z + ema_lambda * z_target
    else:
        z2 = z_target
    return round(100.0 / (1.0 + math.exp(-z2)))


def update_linear(state: float, delta: float) -> float:
    """旧行为（线性 += 后 clip），保留做 A/B。"""
    return _clip(state + delta)


def apply_fast_deltas(state, alliance_delta: int, resistance_delta: int,
                      negativity_delta: int) -> None:
    """把本轮三个快变量 delta 累计进 state（按 state.update_rule 选规则）。

    患者自报 delta 在进入环境累计前先乘 state.plasticity（V2_DESIGN §5.4）——
    可塑性低的来访者同样的干预状态移动更小，plasticity 由画像难度推导。
    insight / distortion 会话内冻结，不在这里更新（V2_DESIGN §9.4/§9.5）。
    """
    p = getattr(state, "plasticity", None)
    p = 1.0 if p is None else float(p)
    alliance_delta, resistance_delta, negativity_delta = (
        alliance_delta * p, resistance_delta * p, negativity_delta * p)
    rule = getattr(state, "update_rule", "logit")
    if rule == "linear":
        state.alliance = update_linear(state.alliance, alliance_delta)
        state.resistance = update_linear(state.resistance, resistance_delta)
        state.emotion_negativity = update_linear(state.emotion_negativity, negativity_delta)
        return
    ema = float(getattr(state, "ema_lambda", 0.0) or 0.0)
    for dim, d in (("alliance", alliance_delta),
                   ("resistance", resistance_delta),
                   ("emotion_negativity", negativity_delta)):
        k_up, k_down = DIM_GAINS[dim]
        cur = getattr(state, dim)
        setattr(state, dim, update(cur, d, k_up=k_up, k_down=k_down,
                                   ema_lambda=ema))
