"""trunk 切分(v0 确定性规则)。

轨B 的 psycheval 原文无 agent trace,由本模块基于 stage+skill 标注切分;
轨A 记录的 trunk_id 由 agent trace 直接携带。下游只认 meta.trunk_id(§6.7)。
"""
from __future__ import annotations

from ..contracts import Transcript


def segment(t: Transcript) -> Transcript:
    out = t.clone()
    k = 0
    last_stage: str | None = None
    last_skills: set[str] = set()
    current = None
    for turn in out.turns:
        if turn.role == "counselor":
            stage = turn.meta.get("stage")
            skills = set(turn.meta.get("skill_ids") or [])
            new = (
                current is None
                or (stage is not None and last_stage is not None and stage != last_stage)
                or (bool(skills) and bool(last_skills) and skills.isdisjoint(last_skills))
            )
            if new:
                k += 1
                current = f"tr-{out.session_index:02d}-{k:02d}"
            if stage is not None:
                last_stage = stage
            if skills:
                last_skills = skills
        turn.meta["trunk_id"] = current
    return out
