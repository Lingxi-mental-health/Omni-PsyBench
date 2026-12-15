# -*- coding: utf-8 -*-
"""v2 输出校验（V2_DESIGN §10）：只留 exact_keys + utterance 非空 + delta 范围 + bool。

v2 schema 极简（5 字段），校验比 v1 大幅收敛——不再有 emotions 排序/互斥、
不再有 PsyGUARD 危机标注（训练时由 reward 模型事后打标）。
"""
from __future__ import annotations

from typing import Any

from .models import PatientReply


class PatientResponseError(ValueError):
    """生成的 JSON 违反 v2 输出不变量时抛出。"""


_EXPECTED = {"patient_utterance", "alliance_delta", "resistance_delta",
             "negativity_delta", "should_end_session"}


def parse_patient_response(value: Any) -> PatientReply:
    if not isinstance(value, dict):
        raise PatientResponseError("response must be a JSON object")
    actual = set(value)
    if actual != _EXPECTED:
        raise PatientResponseError(
            f"response fields must be {sorted(_EXPECTED)}; got {sorted(actual)}")

    utterance = value["patient_utterance"]
    if not isinstance(utterance, str) or not utterance.strip():
        raise PatientResponseError("patient_utterance must be a non-empty string")

    deltas = {}
    for key in ("alliance_delta", "resistance_delta", "negativity_delta"):
        d = value[key]
        if type(d) is not int or not -10 <= d <= 10:
            raise PatientResponseError(f"{key} must be an integer from -10 to 10")
        deltas[key] = d

    should_end = value["should_end_session"]
    if type(should_end) is not bool:
        raise PatientResponseError("should_end_session must be boolean")

    return PatientReply(
        patient_utterance=utterance.strip(),
        alliance_delta=deltas["alliance_delta"],
        resistance_delta=deltas["resistance_delta"],
        negativity_delta=deltas["negativity_delta"],
        should_end_session=should_end,
    )
