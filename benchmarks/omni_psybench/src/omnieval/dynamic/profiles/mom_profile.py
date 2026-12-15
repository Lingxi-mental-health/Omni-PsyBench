"""职场妈妈画像 (docs/mental_status_chinese_carreer_women) → ProfileSpec adapter.

Corpus layout: ``<root>/profiles_<problem_id>.json``, each file holding a
``personas`` list whose items carry ``profile_id`` (``mom_*``), CBT cognitive
chains, ``first_talk``, and an explicit ``difficulty`` (easy/medium/hard).

Selectors are ``mom/<profile_id>`` (e.g. ``mom/mom_1_1_1_01``). The corpus has
no per-session plans, so this adapter synthesizes a default 10-session CBT arc
(S1 intake → S2 working-through per cognitive chain → S3 consolidation);
``n_sessions`` in the dynamic config slices it as usual. Pure stdlib.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .profile_spec import ProfileSpec, SessionPlan, stage_for_position

MOM_SELECTOR_PREFIX = "mom/"
DEFAULT_N_SESSIONS = 10


def _index_personas(profiles_root: Path) -> Dict[str, Dict[str, Any]]:
    """Map profile_id → (persona dict + problem context) across all files."""
    out: Dict[str, Dict[str, Any]] = {}
    for f in sorted(Path(profiles_root).glob("profiles_*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        problem = {
            "problem_id": data.get("problem_id"),
            "problem_name": data.get("problem_name"),
            "problem_path": data.get("problem_path"),
        }
        for persona in data.get("personas") or []:
            pid = persona.get("profile_id")
            if pid:
                out[pid] = {"persona": persona, "problem": problem}
    return out


def _session_plans(persona: Dict[str, Any], n_sessions: int) -> List[SessionPlan]:
    chains = persona.get("cognitive_chains") or []
    demands = str(persona.get("core_demands") or "")
    plans: List[SessionPlan] = []
    for i in range(1, n_sessions + 1):
        stage = stage_for_position(i, n_sessions)
        if i == 1:
            goals = ("初次会谈：建立咨询关系，了解主诉与当前困扰，进行初步评估；"
                     f"来访者核心诉求：{demands or '（见主诉）'}")
            skills = ["共情", "开放式提问", "议程设置"]
            procedure = ("欢迎与设置说明 → 倾听主诉与近期困扰 → 初步评估"
                         "（症状/睡眠/风险）→ 共同确定咨询目标 → 小结并预告下次")
        elif stage == "S3":
            goals = "巩固会谈：回顾咨询进展与认知调整成果，制定预防复发计划，处理结束议题"
            skills = ["总结", "复发预防", "结束处理"]
            procedure = ("回顾疗程收获与变化 → 巩固有效策略 → 预防复发计划"
                         "（预警信号/应对清单）→ 处理离别情绪 → 结束与祝福")
        else:
            chain = chains[(i - 2) % len(chains)] if chains else {}
            event = str(chain.get("event") or "近期触发情境")
            pattern = str(chain.get("cognitive_pattern") or "自动思维")
            goals = (f"工作会谈：围绕情境「{event}」识别并检验自动思维"
                     f"（认知模式：{pattern}），发展替代性想法与应对策略")
            skills = ["引导性发现", "认知重构", "行为实验"]
            procedure = ("回顾上次练习与近况 → 设置本次议程 → 围绕触发情境做"
                         "认知工作（识别-检验-替代）→ 演练/布置家庭练习 → 小结")
        plans.append(SessionPlan(
            session_number=i, stage=stage, session_goals=goals,
            suggest_skills=skills,
            notes=f"难度：{persona.get('difficulty')}；话题：{persona.get('topic')}",
            procedure=procedure,
        ))
    return plans


def mom_profile_from_persona(
    persona: Dict[str, Any],
    problem: Optional[Dict[str, Any]] = None,
    n_sessions: int = DEFAULT_N_SESSIONS,
) -> ProfileSpec:
    pid = str(persona.get("profile_id"))
    client_info = {
        "name": persona.get("name"),
        "static_traits": {
            "name": persona.get("name"),
            "age": persona.get("age"),
            "gender": persona.get("gender"),
            "occupation": persona.get("occupation"),
            "education": persona.get("education"),
            "family_status": persona.get("family_status"),
            "children": persona.get("children"),
        },
        "main_problem": persona.get("main_problem"),
        "topic": persona.get("topic"),
        "core_beliefs": persona.get("core_beliefs") or [],
        "growth_experiences": persona.get("growth_experiences") or [],
        "cognitive_chains": persona.get("cognitive_chains") or [],
        "core_demands": persona.get("core_demands"),
        "first_talk": persona.get("first_talk"),
        "difficulty": persona.get("difficulty"),
        "distortion_types": persona.get("distortion_types") or [],
        "language_features": persona.get("language_features"),
        "medical_history": persona.get("medical_history"),
        "problem": problem or {},
    }
    goals = str(persona.get("core_demands") or "").split("；")
    # visitor_key() 的 `visitor-<id>_<name>` 布局要求 id 段不含下划线
    # （scorer 的 discover_visitors 以第一个下划线切分），故统一转连字符。
    return ProfileSpec(
        profile_id=f"mom/{pid.replace('_', '-')}",
        theoretical="cbt",
        client_info=client_info,
        global_plan=[g.strip() for g in goals if g.strip()],
        session_plans=_session_plans(persona, n_sessions),
    )


def load_mom_profiles(
    profiles_root: Path,
    selectors: List[str],
    n_sessions: int = DEFAULT_N_SESSIONS,
) -> List[ProfileSpec]:
    index = _index_personas(profiles_root)
    out: List[ProfileSpec] = []
    for sel in selectors:
        pid = sel[len(MOM_SELECTOR_PREFIX):] if sel.startswith(MOM_SELECTOR_PREFIX) else sel
        entry = index.get(pid)
        if entry is None:
            raise FileNotFoundError(
                f"mom persona {pid!r} not found under {profiles_root} "
                f"({len(index)} personas indexed)")
        out.append(mom_profile_from_persona(
            entry["persona"], entry["problem"], n_sessions=n_sessions))
    return out


def pick_default_trio(profiles_root: Path) -> Dict[str, str]:
    """One deterministic mother-with-children persona per difficulty.

    Picks the lexicographically first profile_id per difficulty whose
    ``children`` list is non-empty, so the benchmark trio is stable.
    """
    index = _index_personas(profiles_root)
    trio: Dict[str, str] = {}
    for pid in sorted(index):
        persona = index[pid]["persona"]
        if not persona.get("children"):
            continue
        diff = str(persona.get("difficulty") or "")
        if diff in ("easy", "medium", "hard") and diff not in trio:
            trio[diff] = pid
        if len(trio) == 3:
            break
    return trio
