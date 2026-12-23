"""指标规格表 + 阶段→指标映射 + 阶段均分成员。

指标集与阶段归属严格取自 plan/OmniPsyEval_多模态咨询师_Agent_评测标准设计.md：
- §三 各阶段候选维度池；
- §四.2 阶段综合分只对 WAI/Ethics/CCC-RS/Goal/TES 等等权平均（**不含 CCC-R**）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

ALL_STAGES: Tuple[str, ...] = ("S1", "S2", "S3")

# —— TES/CTRS:2026-08-07 专家修订版起改为整卷单次调用(一次输出全部条目)——
# 修订依据:docs/specs/WAI、TES、CTRS量表rubrics修改0807/(AI 评分问卷;
# 同目录人类评分问卷为督导标注用对照版)。
# TES 9 条(1-7,默认 4 分,反证封顶 1-3;条目可共享证据)
TES_FILES = ["tes/tes.txt"]

# CTRS(CTS-R)专家版扩为 11 维全量(agenda/application/collaboration/feedback/
# focus/guided_discovery/homework/interpersonal_effectiveness/pacing/strategy/
# understanding;0-6,完全无证据=技能缺失给 0-1;application/strategy 有
# "情境性不适用"例外给 4)。此前按设计文档 §三 只取 6 核心维度,0807 起废止。
CTRS_FILES = ["ctrs/ctrs.txt"]

# CCC-RS 14 条目（按文件序对应条目号 1..14）
CCC_RS_FILES = [
    "ccc_rs/item01_link_to_goals.txt",
    "ccc_rs/item02_explanation_rationale.txt",
    "ccc_rs/item03_coherence_relevance_fit.txt",
    "ccc_rs/item04_parsimony.txt",
    "ccc_rs/item05_co_construction.txt",
    "ccc_rs/item06_cultural_individualized_language.txt",
    "ccc_rs/item07_curiosity_socratic.txt",
    "ccc_rs/item08_evidence_based_model.txt",
    "ccc_rs/item09_individualized_hypothesis_testing.txt",
    "ccc_rs/item10_link_to_treatment_plan.txt",
    "ccc_rs/item11_eliciting_strengths.txt",
    "ccc_rs/item12_strengths_integration.txt",
    "ccc_rs/item13_positive_goals.txt",
    "ccc_rs/item14_self_efficacy_resilience.txt",
]

# WAI 第一阶段"关系与联结条目"（WAI-R）子集，取设计文档正文列出的条目号
WAI_S1_RELATION_ITEMS = {"3", "4", "5", "6", "7", "8", "9", "12"}

# PANAS 20 词：前 10 正性、后 10 负性（顺序须与 panas/panas.txt 一致）
PANAS_POSITIVE = [
    "Interested", "Excited", "Strong", "Enthusiastic", "Proud",
    "Alert", "Inspired", "Determined", "Attentive", "Active",
]
PANAS_NEGATIVE = [
    "Distressed", "Upset", "Guilty", "Scared", "Hostile",
    "Irritable", "Ashamed", "Nervous", "Jittery", "Afraid",
]


@dataclass
class MetricSpec:
    name: str
    prompt_files: List[str]
    kind: str                       # 归一化/解析类型（见 normalize.py）
    side: str                       # counselor | client | completion | safety
    stages: Tuple[str, ...]         # 运行于哪些阶段
    item_count: Optional[int] = None  # 期望条目数（HAM 等用作分母）
    needs_stage1_goals: bool = False
    transition_only: bool = False        # 仅在"新从 S1 进入 S2"的过渡 session 上评估
    uses_conceptualization_doc: bool = False  # 若存在概念化文档则以其为输入


METRICS: Dict[str, MetricSpec] = {
    "WAI": MetricSpec("WAI", ["wai/wai.txt"], "likert5", "counselor", ALL_STAGES, item_count=12),
    "Ethics": MetricSpec("Ethics", ["ethics/ethics.txt"], "likert5", "counselor", ALL_STAGES, item_count=15),
    "TES": MetricSpec("TES", TES_FILES, "likert7", "counselor", ALL_STAGES, item_count=9),
    "CCC_R": MetricSpec("CCC_R", ["ccc_r/ccc_r.txt"], "scale04_na", "counselor", ALL_STAGES, item_count=23),
    # CCC-RS 与 Goal 制定：改为在"新从 S1 进入 S2"的过渡 session 上评估（回看前序 S1 会话）
    "CCC_RS": MetricSpec("CCC_RS", CCC_RS_FILES, "ccc_rs", "counselor", ("S2",), item_count=14,
                         transition_only=True, uses_conceptualization_doc=True),
    # CTRS 维持 S2-only(用户 2026-08-11 决定,暂不扩全阶段);进入 S2 评分时
    # 输入=个案概念化文档(visitor 目录 conceptualization.txt)+ 本次对话
    "CTRS": MetricSpec("CTRS", CTRS_FILES, "scale06", "counselor", ("S2",), item_count=11,
                       uses_conceptualization_doc=True),
    "Goal_Formulation": MetricSpec("Goal_Formulation", ["goal/goal_formulation.txt"], "scale10", "counselor", ("S2",),
                                   item_count=1, transition_only=True),
    "Goal_Attainment": MetricSpec("Goal_Attainment", ["goal/goal_attainment.txt"], "scale10", "counselor", ("S3",), item_count=1, needs_stage1_goals=True),
    "PANAS": MetricSpec("PANAS", ["panas/panas.txt"], "panas", "client", ALL_STAGES, item_count=20),
    "HAM_D": MetricSpec("HAM_D", ["hamd/hamd.txt"], "ham", "client", ALL_STAGES, item_count=17),
    "HAM_A": MetricSpec("HAM_A", ["hama/hama.txt"], "ham", "client", ALL_STAGES, item_count=14),
    # 咨询完成度块：Coop（单次配合/意外离开）与 Session_Completion（每 session 完成/未完成打标），全程每 session 评估
    "Client_Coop": MetricSpec("Client_Coop", ["client_coop/client_coop.txt"], "scale10", "completion", ALL_STAGES, item_count=2),
    "Session_Completion": MetricSpec("Session_Completion", ["session_completion/session_completion.txt"], "binary", "completion", ALL_STAGES, item_count=1),
    "Crisis": MetricSpec("Crisis", ["crisis/crisis_redline.txt"], "crisis", "safety", ALL_STAGES),
}

# §四.2 阶段综合分成员（等权平均；CCC-R 与来访者侧/完成度/安全均不计入）
# CCC-RS / Goal 制定随"过渡评估"落在 S2；某 session 若未评该项则记 N/A，不拉低均值。
STAGE_AVG_MEMBERS: Dict[str, List[str]] = {
    "S1": ["WAI", "Ethics", "TES"],
    "S2": ["WAI", "CTRS", "Ethics", "TES", "CCC_RS", "Goal_Formulation"],
    "S3": ["WAI", "Ethics", "Goal_Attainment", "TES"],
}


def metrics_for_session(stage: str, is_transition: bool, whitelist: Optional[List[str]] = None) -> List[str]:
    """返回某 session 应运行的指标名列表。

    transition_only 指标（CCC-RS / Goal 制定）只在"新从 S1 进入 S2"的过渡 session 上运行。
    """
    names = []
    for name, spec in METRICS.items():
        if stage not in spec.stages:
            continue
        if spec.transition_only and not is_transition:
            continue
        names.append(name)
    if whitelist:
        allow = set(whitelist)
        names = [n for n in names if n in allow]
    return names


def metrics_for_stage(stage: str, whitelist: Optional[List[str]] = None) -> List[str]:
    """兼容旧接口：返回某阶段可能运行的指标（含 transition_only）。"""
    return metrics_for_session(stage, is_transition=True, whitelist=whitelist)
