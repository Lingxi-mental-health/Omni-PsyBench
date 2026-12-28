# -*- coding: utf-8 -*-
"""PatientCourse:一个来访者 × 整个疗程的跨 session 编排器。

patient_env_v2.PatientEnvV2 只管**单次会谈**(reset/step/end_session_review);
会谈之间它自己不留任何东西——history_recaps / homework / carryover 都是
调用方传进去的构造参数。本类就是那个"调用方":

  for session in 1..N:
      env = PatientEnvV2(persona, session_index=i,
                         carryover=self.carryover,          # 慢变量累计
                         history_recaps=self.recaps,        # 历次会谈摘要
                         homework=self.homework,            # 上轮作业
                         ...)
      ... 跑对话 ...
      self.end_session(recap=..., review=...)   # 写入慢变量,收 recap/homework

慢变量(insight/distortion/negativity)的跨 session 增量**不由患者模型自评**——
由外部(tiered_bench 的 counselor reflect,方案 A)算好 review dict 经
end_session() 喂进来,本类只负责累计与传递。

alliance/resistance 的跨会话残留:profile_init.cross_session_init
(指数衰减 + 画像基线回拉)。env 里 init_state_from_profile 不做这一步
(它的 carryover 只加在 i/d/n 上),所以 a/r 在上次会话的 env 结束时
由本类算出 next-session 初值,下个 env 构造后直接覆盖(构造时
init_state_from_profile 给的是画像基线,a/r 残留要在此基础上替换)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .. import PatientEnvV2
from ..profile_init import cross_session_init

MAX_TURNS_PER_SESSION = 30

# Per-session slow-variable updates are deliberately bounded separately from
# the cumulative carryover cap in bridge.py.  Without this boundary, a target
# crossing from one side of the cumulative cap to the other can create a
# single-session jump of 20--40 points even though each cumulative value is
# individually valid.
REVIEW_DELTA_LIMITS = {
    "insight_delta": 5.0,
    "distortion_delta": 5.0,
    "negativity_carryover": 10.0,
}


def clip_session_review(review: dict | None) -> dict:
    """Return a defensive copy with every per-session delta in contract.

    Keep unknown diagnostic fields intact, but normalize the three state
    updates to floats and clip them at the PatientEnvV2 review boundary.
    """
    out = dict(review or {})
    for key, limit in REVIEW_DELTA_LIMITS.items():
        value = float(out.get(key, 0.0) or 0.0)
        out[key] = max(-limit, min(limit, value))
    return out


@dataclass
class Recap:
    """一次会谈结束后沉淀下来、要带进下一次的东西。"""
    session_index: int
    recap: str                              # 给【历史会话概览】的一段摘要
    homework: list[str] = field(default_factory=list)  # 给【上轮作业】
    review: dict = field(default_factory=dict)          # insight/distortion/negativity 增量


class PatientCourse:
    """跨 session 患者。persona 是 patient_env_v2 期望的画像 dict。"""

    def __init__(self, persona: dict, *, client: Any, model: str = "qwen3.5-9b",
                 temperature: float = 0.8, max_tokens: int = 512,
                 max_turns: int = MAX_TURNS_PER_SESSION,
                 gap_weeks: float = 1.0, update_rule: str = "logit") -> None:
        self.persona = persona
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.gap_weeks = gap_weeks          # 距上次会谈几周(cross_session_init 用)
        self.update_rule = update_rule

        self.session_index = 0
        self.recaps: list[str] = []         # 历次会谈摘要,顺序 = session 顺序
        self.homework: list[str] = []       # 最近一次会谈布置的作业
        self.carryover: dict[str, float] = {"insight": 0.0, "distortion": 0.0,
                                            "negativity": 0.0}
        # 上一次会谈结束时 a/r,供 cross_session_init;None = 第一次会谈
        self._prev_end: tuple[float, float] | None = None
        self.env: PatientEnvV2 | None = None

    # ---- 生命周期 ----------------------------------------------------------
    def begin_session(self) -> PatientEnvV2:
        """开新一次会谈。按 carryover/recaps/homework 初始化 env。"""
        self.session_index += 1
        self.env = PatientEnvV2(
            self.persona, client=self.client, model=self.model,
            temperature=self.temperature, max_tokens=self.max_tokens,
            max_turns=self.max_turns, session_index=self.session_index,
            carryover=dict(self.carryover),
            history_recaps=list(self.recaps),
            homework=list(self.homework),
            update_rule=self.update_rule)
        if self._prev_end is not None:
            # 把画像基线 a/r 换成带残留衰减的起点(§6.3)
            base_a = self.env.state.alliance
            base_r = self.env.state.resistance
            self.env.state.alliance = cross_session_init(
                base_a, self._prev_end[0], self.gap_weeks)
            self.env.state.resistance = cross_session_init(
                base_r, self._prev_end[1], self.gap_weeks)
            # 残留改动后进 env 的 _init_snapshot 才算准
            self.env._init_snapshot = self.env.state.outcome_dict()
        return self.env

    def end_session(self, recap: Recap) -> dict:
        """会谈结束:写入慢变量增量、收 recap/homework,记下 a/r 供下次残留。

        recap.review = {"insight_delta","distortion_delta","negativity_carryover"},
        语义同 PatientEnvV2.end_session_review(慢变量由外部算好)。
        返回 env.outcome() 的增量视图(init/final/delta/turns)。
        """
        assert self.env is not None, "begin_session() first"
        # Enforce the documented single-session contract at the state boundary,
        # not merely at one producer.  Mutating the Recap keeps truth.json and
        # raw audit output aligned with the values that were actually applied.
        recap.review = clip_session_review(recap.review)
        outcome = self.env.outcome()
        self.env.end_session_review(recap.review)
        final = self.env.state.outcome_dict()
        self._prev_end = (final["alliance"], final["resistance"])
        # 慢变量增量累计进跨会话 carryover(下一会话画像基线之上叠加)
        self.carryover["insight"] += recap.review.get("insight_delta", 0)
        self.carryover["distortion"] += recap.review.get("distortion_delta", 0)
        self.carryover["negativity"] += recap.review.get("negativity_carryover", 0)
        self.recaps.append(recap.recap)
        self.homework = list(recap.homework)
        self.env = None
        return outcome

    # ---- 便利视图 ----------------------------------------------------------
    def trajectory(self) -> dict:
        """疗程级快照,落盘/对账用。"""
        return {"session_index": self.session_index,
                "carryover": dict(self.carryover),
                "n_recaps": len(self.recaps),
                "homework": list(self.homework),
                "prev_end": self._prev_end}
