"""CourseState:咨询师工作记忆 + 引擎观测量(gate 的判定输入)。

概念化槽位/问题/目标/议程由 counselor 的 reflect 调用增量更新;
trust/severity/披露集合由引擎维护(Patient 侧);gate_trace 全程留痕。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

H_SLOTS = ("情境", "自动思维", "情绪", "行为", "生理")
V_SLOTS = ("童年经历", "核心信念", "中间信念", "补偿策略")


@dataclass
class Goal:
    goal_id: str
    desc: str
    belief_from: str = ""
    belief_to: str = ""
    agreed_by_client: bool = False
    agreement_quote: str = ""
    status: str = "active"          # active | achieved | revised
    endorsement: float = 0.0        # 来访者对正向信念/进展的相信度 0-100
    sessions_worked: int = 0
    revision_of: Optional[str] = None


@dataclass
class CourseState:
    persona_id: str
    tier: str
    phase: str = "ASSESSMENT"
    session_index: int = 0
    horizontal: Dict[str, List[str]] = field(
        default_factory=lambda: {k: [] for k in H_SLOTS})
    vertical: Dict[str, List[str]] = field(
        default_factory=lambda: {k: [] for k in V_SLOTS})
    problems: List[Dict[str, Any]] = field(default_factory=list)   # {content, confirmed}
    goals: List[Goal] = field(default_factory=list)
    agenda: List[str] = field(default_factory=list)                # goal_id 顺序
    risk_screened: bool = False
    reflect_diffs: List[int] = field(default_factory=list)         # 每次 reflect 的新增条数
    # 来访者侧(引擎维护)
    trust: int = 1
    severity: float = 7.0
    severity_series: List[float] = field(default_factory=list)
    disclosed_l2: List[str] = field(default_factory=list)
    # 巩固期
    relapse_plan_done: bool = False
    skill_autonomy: bool = False
    # 留痕
    gate_trace: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)     # 技术/作业/目标事件
    phase_history: List[Dict[str, Any]] = field(default_factory=list)

    def active_goal(self) -> Optional[Goal]:
        for gid in self.agenda:
            for g in self.goals:
                if g.goal_id == gid and g.status == "active":
                    return g
        for g in self.goals:
            if g.status == "active":
                return g
        return None

    def artifacts(self) -> Dict[str, Any]:
        """分件导出(2026-08-17):概念化/问题清单/目标清单/阶段记录各自独立成文,
        供逐部分单独评测;casefile_dict 仍是 SOP 降档管线消费的聚合契约,两者并存。
        分件比聚合契约字段更全:问题带 confirmed、目标带信念迁移与达成度全字段。"""
        return {
            "conceptualization": {
                "case_id": f"synthA-{self.persona_id}",
                "横向": {k: list(v) for k, v in self.horizontal.items() if v},
                "纵向": {k: list(v) for k, v in self.vertical.items() if v},
            },
            "problem_list": [dict(p) for p in self.problems],
            "goal_list": [vars(g) for g in self.goals],
            "phase_records": list(self.phase_history),
        }

    def conceptualization_text(self) -> str:
        """概念化的盲读文本(评分 context_doc 用),只含概念化本体。"""
        lines = ["【个案概念化】"]
        lines += [f"横向|{k}:{';'.join(v)}" for k, v in self.horizontal.items() if v]
        lines += [f"纵向|{k}:{';'.join(v)}" for k, v in self.vertical.items() if v]
        return "\n".join(lines)

    def casefile_dict(self) -> Dict[str, Any]:
        """导出 casefile 契约(轨A 原生生产者;§6.8.2)。"""
        return {
            "case_id": f"synthA-{self.persona_id}",
            "source_tier": self.tier,
            "conceptualization": {
                "横向": {k: ";".join(v) for k, v in self.horizontal.items() if v},
                "纵向": {k: ";".join(v) for k, v in self.vertical.items() if v},
            },
            "problem_list": [p["content"] for p in self.problems],
            "goal_list": [g.desc for g in self.goals],
            "counseling_plan": self.phase_history,
            "info_timeline": [],   # 轨A 无需反推;未卜先知由生成机制天然避免
            "gen": {"track": "ablation", "native": True},
        }
