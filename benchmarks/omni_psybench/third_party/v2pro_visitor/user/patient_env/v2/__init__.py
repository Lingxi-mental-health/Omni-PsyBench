# -*- coding: utf-8 -*-
"""PatientEnv v2：极简 schema + 画像初始化 + logit 状态动力学 + 多轮环境。

两种用法：
- 单轮语料生成（L1 测评）：src/run_v2_benchmark.py，每条样本独立、状态不累计。
- 多轮交互环境（与咨询师 agent 对接）：PatientEnvV2，状态跨轮持久演化。
"""
from .dynamics import apply_fast_deltas, update
from .env import PatientEnvV2
from .models import PatientReply, PatientState
from .profile_init import cross_session_init, init_state_from_profile, parse_score

__all__ = [
    "PatientEnvV2", "PatientReply", "PatientState",
    "init_state_from_profile", "cross_session_init", "parse_score",
    "apply_fast_deltas", "update",
]
