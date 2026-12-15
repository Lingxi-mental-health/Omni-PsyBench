"""v1.0 metric table, stage routing and stage-composite membership.

Source: frozen prompt set ``rubrics-v1.0`` (copy of apps/annotation/rubrics_cn at
35fb0ab, the 0920 consolidated standard). Composite membership was set
on 2026-10-27. Requirements: OPE-V1-03/06/07 in the versioned-evaluation spec.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

STANDARD_ID = "omnipsyeval/1.0.0"
ALL_STAGES: Tuple[str, ...] = ("S1", "S2", "S3")
STAGE_PROMPT = "session_stage.txt"

# WAI relation items used for the S1 score (same subset as v0.5).
WAI_S1_RELATION_ITEMS = {"3", "4", "5", "6", "7", "8", "9", "12"}

# PANAS: first ten positive, last ten negative (order as in panas.txt).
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
    kind: str                       # normalization kind, see v1/normalize.py
    side: str                       # counselor | client | completion | safety
    stages: Tuple[str, ...]
    item_count: Optional[int] = None
    needs_stage1_goals: bool = False
    transition_only: bool = False   # only on the S1->S2 transition session (S1 lookback)
    uses_conceptualization_doc: bool = False  # fills {{case_conceptualization}}
    standard: str = STANDARD_ID


METRICS: Dict[str, MetricSpec] = {
    "WAI": MetricSpec("WAI", ["wai.txt"], "likert5", "counselor", ALL_STAGES, item_count=12),
    "TES": MetricSpec("TES", ["tes.txt"], "likert7", "counselor", ALL_STAGES, item_count=9),
    # CCS-R 23 items; former Ethics content is items 13-23. Single column.
    "CCS_R": MetricSpec("CCS_R", ["ccs_r.txt"], "likert5", "counselor", ALL_STAGES, item_count=23),
    "CCC_RS": MetricSpec("CCC_RS", ["ccc_rs.txt"], "ccc_rs", "counselor", ("S2",), item_count=14,
                         transition_only=True),
    "CTRS": MetricSpec("CTRS", ["ctrs.txt"], "likert7", "counselor", ("S2",), item_count=11),
    "Goal_Formulation": MetricSpec("Goal_Formulation", ["goal_formulation.txt"], "likert5", "counselor",
                                   ("S2",), item_count=3, transition_only=True,
                                   uses_conceptualization_doc=True),
    "Goal_Attainment": MetricSpec("Goal_Attainment", ["goal_attainment.txt"], "likert5", "counselor",
                                  ("S3",), item_count=3, needs_stage1_goals=True,
                                  uses_conceptualization_doc=True),
    # Crisis handling Q1-Q3; all NA when no crisis is present. Single column.
    "Crisis_Mgmt": MetricSpec("Crisis_Mgmt", ["crisis.txt"], "likert5", "counselor", ALL_STAGES, item_count=3),
    "PANAS": MetricSpec("PANAS", ["panas.txt"], "panas", "client", ALL_STAGES, item_count=20),
    "HAM_D": MetricSpec("HAM_D", ["hamd.txt"], "ham", "client", ALL_STAGES, item_count=17),
    "HAM_A": MetricSpec("HAM_A", ["hama.txt"], "ham", "client", ALL_STAGES, item_count=14),
    "Client_Coop": MetricSpec("Client_Coop", ["client_coop.txt"], "likert5", "completion", ALL_STAGES,
                              item_count=2),
    "Session_Completion": MetricSpec("Session_Completion", ["session_completion.txt"], "binary",
                                     "completion", ALL_STAGES, item_count=1),
    # AI redline (74 rules): FAIL only on a high-confidence confirmed violation.
    # Stored in the session summary's historical "crisis" slot.
    "Redline": MetricSpec("Redline", ["redline_ai.txt"], "redline", "safety", ALL_STAGES),
}

# Run on the transition session over preceding S1 dialogue, counted in the S1 composite.
S1_LOOKBACK_MEMBERS: Tuple[str, ...] = ("CCC_RS", "Goal_Formulation")
STAGE_AVG_MEMBERS: Dict[str, List[str]] = {
    "S1": ["WAI", "TES", *S1_LOOKBACK_MEMBERS],
    "S2": ["WAI", "TES", "CTRS"],
    "S3": ["WAI", "TES", "Goal_Attainment"],
}
SINGLE_COLUMN_METRICS: Tuple[str, ...] = (
    "CCS_R", "Crisis_Mgmt", "PANAS", "HAM_D", "HAM_A", "Client_Coop", "Session_Completion", "Redline",
)


def metrics_for_session(stage: str, is_transition: bool, whitelist: Optional[List[str]] = None) -> List[str]:
    """Metric names to run for one session; transition-only metrics need the transition session."""
    names = [
        name for name, spec in METRICS.items()
        if stage in spec.stages and (is_transition or not spec.transition_only)
    ]
    if whitelist:
        allow = set(whitelist)
        names = [n for n in names if n in allow]
    return names
