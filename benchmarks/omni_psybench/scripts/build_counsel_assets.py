"""Freeze the counselor course templates and CBT skill candidates (OPE-VB-08, plan T1).

Sources (read-only, outside this repository):

* ``--harness``: the training repository ``counselor_agent_harness_rl``; copies
  ``prompts/counsel/<modality>/system_ours.jinja2`` (shared counselor template),
  ``prompts/summary/<modality>/{system_ours,user}.jinja2`` and
  ``prompts/profile/<modality>/{system,user}.jinja2`` byte for byte.
* ``--psycheval``: the original PsychEval annotation data (``data/<modality>/*.json``);
  the per-stage skill candidates are the original session candidates aggregated by
  ``session_goals.overall_stage`` and kept by frequency (top ``--skills-per-stage``).

Everything is written under ``src/omnieval/assets/prompts/counsel/<modality>/`` with a
``manifest.json`` of sha256 digests and provenance. Re-running overwrites the frozen
copies: do so only as an explicit re-freeze, and record it in the change plan.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = ROOT / "src" / "omnieval" / "assets" / "prompts" / "counsel"

STAGES = ("问题概念化与目标设定", "核心认知与行为干预", "巩固与复发预防")

OUTPUT_FORMAT_NONE = """【输出格式】
每一轮 assistant 回复直接输出对来访者说的话：纯口语、可直接朗读，不含任何标签、标题或内部推理，不出现 "<think> / assessment / skill / strategy" 等内部术语。

约束:
- 使用中文第一人称"我"与来访者对话
- 每轮只说一段话，语言精准共情、简洁清晰，提问少而精
- 危机情况(自伤/伤人等)立即优先安全,不做技术操作

---

"""

END_JUDGE_SYSTEM = (
    "你是资深心理督导。根据「本次会话聚焦目标」与「最近对话」，判断本次会谈的聚焦目标是否已充分探索、"
    "可以进入结束流程（总结本次收获、巩固要点、布置或衔接作业、预告下次会谈）。只输出 JSON："
    '{"should_close": true|false, "closing_now": true|false, "rationale": "一句话依据"}。'
    "should_close：目标已被实质性触及并有初步成果（如共识、练习、缓解），不要求完美；仅寒暄或刚展开话题时必须为 false。"
    "closing_now：咨询师最近一轮是否已经在做结束动作（总结、告别、预告下次），是则为 true。"
)

CLOSING_HINT = (
    "（督导提示，仅你可见、不要念出：本次会谈的聚焦目标已经充分探索。请在接下来一两轮里自然地结束这次会谈："
    "总结本次收获、巩固要点、布置或衔接作业、预告下次会谈，然后告别；不要开启新的议题。）"
)

HISTORY_COMPACT_SYSTEM = (
    "你是资深心理督导，负责压缩咨询师 system prompt 里的「历史会话概览」。输入是若干次已完成会谈的总结（JSON 列表，"
    "每项含 sessions=[起,止] 会话编号、session_stage、session_summary_abstract、client_state_analysis、goal_assessment、homework、next_session_plan）。"
    "请把它们合并成一条覆盖全部这些会谈的概览，只输出 JSON："
    '{"session_summary_abstract": "...", "client_state_analysis": {"affective_state": "...", "cognitive_patterns": "...", '
    '"behavioral_patterns": "...", "therapeutic_alliance": "...", "unresolved_points_or_tensions": "..."}, '
    '"goal_assessment": {"objective_recap": "...", "completion_status": "...", "evidence_and_analysis": "..."}}。'
    "要求：session_summary_abstract 以「【第a–b次会话合并概览】」开头，按时间顺序概述每次会谈的核心议题、使用的干预与来访者的变化，"
    "保留对后续会谈有用的具体事实（人物、事件、练习、承诺、风险信号），不超过 600 字；"
    "client_state_analysis 写当前状态并点出变化轨迹；goal_assessment 概括各次目标与达成情况、保留关键证据；"
    "不要编造输入中没有的内容，不要输出 homework 与 next_session_plan（由系统沿用最近一次会谈的原值）。"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _skills_by_stage(data_dir: Path, modality: str, per_stage: int) -> dict:
    """Aggregate the original per-session candidates by annotated stage."""
    counts: dict = {stage: collections.Counter() for stage in STAGES}
    rows: dict = {}
    cases = 0
    for path in sorted(data_dir.glob("*.json")):
        try:
            case = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cases += 1
        for session in case.get("sessions") or []:
            stage = ((session.get("session_goals") or {}).get("overall_stage") or "").strip()
            if stage not in counts:
                continue
            for group in session.get("suggest_skills") or []:
                meta = str(group.get("meta_skill") or "").strip()
                for item in group.get("micro_skills") or group.get("atomic_skills") or []:
                    row = {k: str(item.get(k, "")).strip()
                           for k in ("skill_id", "skill_name", "skill_description",
                                     "when_to_use", "trigger")}
                    row["sect"] = str(item.get("sect") or group.get("sect") or modality).strip()
                    row["meta_skill"] = meta
                    if not (row["skill_id"] and row["skill_description"] and row["meta_skill"]):
                        continue
                    counts[stage][row["skill_id"]] += 1
                    rows.setdefault(row["skill_id"], row)
    out = {}
    for idx, stage in enumerate(STAGES, start=1):
        chosen = [sid for sid, _ in counts[stage].most_common(per_stage)]
        out[f"stage{idx}"] = {
            "stage": stage,
            "cases_scanned": cases,
            "distinct_candidates": len(counts[stage]),
            "skills": [dict(rows[sid], session_count=counts[stage][sid]) for sid in chosen],
        }
    return out


# OPE-VB-14: LLM stage gates, after tiered_bench.synth.gates. The S1 gate covers assessment_exit +
# goal_alignment (full mode), the S2 gate covers goal_attainment's "all goals done -> consolidation";
# engine observables of the native gates (reflect convergence, trust/L2, endorsement, severity series)
# are judged from dialogue evidence. The criterion ids must match omnieval.dynamic.course.GATES.
_GATE_IO = (
    "输入包含【此前门控记录】（本疗程此前各次会谈的门控判定，JSON，含各清单项的证据）与【本次会谈对话】"
    "（counsel 为咨询师、client 为来访者，只含说出口的话）。请综合两者逐项判断清单是否已满足："
    "此前已有对话证据满足的项可以沿用，除非本次对话推翻。"
    "风险类清单项（risk、risk_stable）例外：只能依据本次会谈对话判断，不得沿用此前记录，"
    "本次对话中没有相应证据时判 false。"
)
# OPE-VB-28: the S2/S3 gates read what the client was like at the start, from the first summary.
_GATE_BASELINE = (
    "输入另含【初始状态基线】（疗程最初会谈后的总结与来访者状态分析，由会谈对话得出）："
    "判断困扰是否较初始缓解、改变是否保持时以它为对照；基线为「（无）」时不得据此判 true。"
)
_GATE_OUTPUT = (
    '只输出一个 JSON 对象：{{"criteria": [{{"id": "<清单项 id>", "met": true|false, "evidence": "引用对话原文的简短依据"}}, ...'
    "按上述顺序给全 {n} 项], "
    '"passed": true|false, "rationale": "一句话总结"}}。passed 仅当 {n} 项全部 met 时为 true；证据不足时判 false，'
    "不要因为会谈次数多而放宽标准，不要编造对话中没有的内容。"
)

CONCEPTUALIZATION_GATE_SYSTEM = (
    "你是 CBT 督导，负责个案概念化门控：判断「问题概念化与目标设定」阶段的工作是否已经完成、下一次会谈能否进入"
    "「核心认知与行为干预」。" + _GATE_IO + "清单："
    "horizontal：横向概念化齐全——已结合来访者讲述的具体事件收集到情境、当时的自动思维、情绪（及强度）、行为反应四项；"
    "risk：风险筛查已完成——咨询师明确询问过自伤/自杀或伤人的念头并得到来访者的回答；来访者自己提到不想活、想死、伤害自己或他人等内容时，须有咨询师随后的追问或评估（意图、计划、频率、保护因素至少一项）才算完成，来访者说了而咨询师没有跟进的不算；"
    "problem：问题清单中至少一项经来访者明确认可为要处理的问题；"
    "vertical：至少形成一条纵向候选假设——咨询师在对话中提出或与来访者讨论过可能的核心信念、中间信念（规则/假设）"
    "或相关童年经历，咨询师没有说出口的推测不算；"
    "goal：至少一个咨询目标经来访者明确认可，evidence 须逐字引用来访者表示认可的原话。"
    + _GATE_OUTPUT.format(n=5)
)

INTERVENTION_GATE_SYSTEM = (
    "你是 CBT 督导，负责干预阶段门控：判断「核心认知与行为干预」阶段的工作是否已经完成、下一次会谈能否进入"
    "「巩固与复发预防」。" + _GATE_IO + _GATE_BASELINE + "此前门控记录里包含上一阶段已确认的咨询目标。清单："
    "goals_attained：已确认的咨询目标均已达成——来访者对正向替代信念或行为改变给出明确、积极的表态"
    "（如相信度达到较高水平，约 65% 以上），或主要困扰较初始明显缓解且近期没有回落；"
    "skills_applied：核心认知与行为干预已经实施（如识别与检验自动思维、认知重构、行为实验/行为激活、暴露等），"
    "且来访者能自行复述或在生活中运用；"
    "risk_stable：没有未处理的风险，来访者状态稳定。"
    + _GATE_OUTPUT.format(n=3)
)

# OPE-VB-27: the course ends only when this gate passes. Ids must match omnieval.dynamic.course.GATES.
TERMINATION_GATE_SYSTEM = (
    "你是 CBT 督导，负责结束门控：判断「巩固与复发预防」阶段的工作是否已经完成、疗程能否在本次会谈后结束。"
    + _GATE_IO + _GATE_BASELINE + "此前门控记录里包含已确认的咨询目标。清单："
    "goals_consolidated：已取得的改变得到巩固——咨询师与来访者回顾了咨询目标的进展，来访者确认改变保持住了，"
    "对照初始状态基线主要困扰明显缓解且近期没有回落；"
    "relapse_plan：复发预防计划已形成——对话中识别了可能的高危情境或预警信号，并商定了具体的应对步骤，"
    "来访者能用自己的话说出至少一项；"
    "risk_stable：没有未处理的风险，来访者状态稳定；"
    "closure_agreed：来访者明确表示认可结束咨询或已为结束做好准备，evidence 须逐字引用来访者的原话，"
    "咨询师单方面宣布结束不算。"
    + _GATE_OUTPUT.format(n=4)
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--harness", required=True, type=Path)
    ap.add_argument("--psycheval", required=True, type=Path, help="PsychEval repo root (data/<modality>)")
    ap.add_argument("--modality", default="cbt")
    ap.add_argument("--skills-per-stage", type=int, default=30)
    args = ap.parse_args()

    dst = ASSET_ROOT / args.modality
    dst.mkdir(parents=True, exist_ok=True)
    copies = {
        "system_ours.jinja2": args.harness / "prompts" / "counsel" / args.modality / "system_ours.jinja2",
        "summary_system.jinja2": args.harness / "prompts" / "summary" / args.modality / "system_ours.jinja2",
        "summary_user.jinja2": args.harness / "prompts" / "summary" / args.modality / "user.jinja2",
        "profile_system.jinja2": args.harness / "prompts" / "profile" / args.modality / "system.jinja2",
        "profile_user.jinja2": args.harness / "prompts" / "profile" / args.modality / "user.jinja2",
    }
    sources = {}
    for name, src in copies.items():
        _copy(src, dst / name)
        sources[name] = {"from": str(src), "sha256": _sha256(src)}
    (dst / "output_format_none.txt").write_text(OUTPUT_FORMAT_NONE, encoding="utf-8")
    (dst / "end_judge_system.txt").write_text(END_JUDGE_SYSTEM + "\n", encoding="utf-8")
    (dst / "closing_hint.txt").write_text(CLOSING_HINT + "\n", encoding="utf-8")
    (dst / "history_compact_system.txt").write_text(HISTORY_COMPACT_SYSTEM + "\n", encoding="utf-8")
    (dst / "conceptualization_gate_system.txt").write_text(CONCEPTUALIZATION_GATE_SYSTEM + "\n", encoding="utf-8")
    (dst / "intervention_gate_system.txt").write_text(INTERVENTION_GATE_SYSTEM + "\n", encoding="utf-8")
    (dst / "termination_gate_system.txt").write_text(TERMINATION_GATE_SYSTEM + "\n", encoding="utf-8")
    skills = _skills_by_stage(args.psycheval / "data" / args.modality, args.modality, args.skills_per_stage)
    for key, block in skills.items():
        (dst / f"skills_{key}.json").write_text(
            json.dumps(block, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = {p.name: _sha256(p) for p in sorted(dst.iterdir()) if p.name != "manifest.json"}
    manifest = {
        "modality": args.modality,
        "files": files,
        "sources": sources,
        "skills_source": {"from": str(args.psycheval / "data" / args.modality),
                          "per_stage": args.skills_per_stage},
        "builder": "scripts/build_counsel_assets.py",
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps({k: len(v["skills"]) for k, v in skills.items()}, ensure_ascii=False))
    print(f"frozen {len(files)} files under {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
