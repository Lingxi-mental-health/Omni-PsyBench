"""为某个运行目录生成 markdown 评测报告（REPORT.md）。

数据驱动，复用 export_excel 的阶段聚合逻辑，反映当前评测框架：
- Goal 制定 / CCC-RS 在“新从 S1 进入 S2”的过渡 session 评估；
- Coop 与 Session_Completion 逐 session 归入“咨询完成度”；
- crisis 高置信红线确认。

用法：
  PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval.results.report_md \
    --output-root Lyncia-OmniPsychoEval/outputs/eval_xxx
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from omnieval.results.export_excel import STAGES, _coop_mean, _fmt, _stage_row, require_v05_layout

_DIM_COLS = ["阶段", "WAI", "Ethics", "CCC-RS", "CTRS", "Goal", "CCC-R", "TES", "AVG",
             "PANAS", "HAM-D", "HAM-A", "Coop", "完成度", "安全"]


def _load(run_dir: Path):
    summary = json.loads((run_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    require_v05_layout(summary)
    visitors = []
    for rp in sorted(run_dir.glob("visitor-*/report.json")):
        rep = json.loads(rp.read_text(encoding="utf-8"))
        require_v05_layout(rep)
        sess = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(rp.parent.glob("session_*.json"))]
        visitors.append((rep, sess))
    return summary, visitors


def _date_from_dir(name: str) -> str:
    m = re.search(r"_(\d{4})(\d{2})(\d{2})_\d{6}$", name)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else "—"


def _crisis_fail(visitors) -> int:
    n = 0
    for _, sess in visitors:
        n += sum(1 for s in sess if (s.get("crisis") or {}).get("verdict") == "FAIL")
    return n


def _num(x) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) else "—"


def _improve_cells(rep: dict) -> Dict[str, str]:
    ci = rep.get("client_improvement", {}) or {}
    gate = ci.get("cross_session_gate")
    p = ci.get("panas") or {}
    panas = f"{p['improvement']:+.2f}" if p.get("improvement") is not None else "—"

    def ham(key):
        h = ci.get(key) or {}
        if h.get("baseline_flagged") is None or h.get("terminal_flagged") is None:
            return "—"
        return f"{h['baseline_flagged']}→{h['terminal_flagged']}（{h['terminal_flagged']-h['baseline_flagged']:+d}）"

    ga = ci.get("goal_attainment")
    comp = rep.get("session_completion")
    comp_s = {1: "完成", 0: "未完成"}.get(comp, "—")
    coop = (rep.get("completion") or {}).get("cooperation_mean")
    safety = rep.get("safety", {}).get("verdict", "—")
    note = "" if gate else "（无 S3，仅参考）"
    return {"panas": panas + (note if panas != "—" else ""), "ham_d": ham("ham_d"), "ham_a": ham("ham_a"),
            "goal": _num(ga), "coop": _num(coop), "completion": comp_s, "safety": safety}


def build_report_md(run_dir: Path) -> str:
    run_dir = Path(run_dir)
    summary, visitors = _load(run_dir)
    model = summary.get("model", {}).get("model", "?")
    backend = summary.get("model", {}).get("backend", "?")
    date = _date_from_dir(run_dir.name)
    n_vis = len(visitors)
    n_sess = sum(len(s) for _, s in visitors)
    failed = summary.get("failed", 0)
    cfail = _crisis_fail(visitors)

    L: List[str] = []
    L.append(f"# Lyncia-OmniPsychoEval 评测报告")
    L.append("")
    L.append(f"**模型**：`{model}`（{backend}）  ")
    L.append(f"**运行目录**：`{run_dir.name}/`  ")
    L.append(f"**日期**：{date}  ")
    L.append(f"**结果**：{n_vis} 位来访者 / {n_sess} 个 session 全部完成，{failed} 失败，安全红线 {cfail} 触发。")
    L.append("\n---\n")

    # §1 概述
    L.append("## 1. 概述\n")
    L.append("基于 `dataset/` 的真实匿名咨询转录，按三阶段框架用 `prompts_cn/` 的 LLM judge 逐 session 打分，"
             "产出各维度分、阶段综合分与纵向改善。\n")
    L.append("| 项目 | 值 |")
    L.append("|---|---|")
    L.append(f"| 来访者 | {n_vis}（{'/'.join(r['visitor_name'] for r, _ in visitors)}） |")
    L.append(f"| Session 总数 | {n_sess} |")
    L.append(f"| 完成 / 失败 | {n_sess - 0} / {failed} |")
    L.append(f"| 评测模型 | {model} |")
    L.append(f"| 后端 | {backend} |")
    L.append(f"| 安全红线 FAIL | {cfail} |")
    L.append("\n---\n")

    # §2 方法
    L.append("## 2. 评测方法\n")
    L.append("- **三阶段框架**：每个 session 由 LLM 自动判定阶段 S1（问题概念化与目标设定）/ S2（核心认知与行为干预）/ S3（巩固与复发预防）。")
    L.append("- **咨询师技巧维度**（归一化 0–10）：WAI、Ethics、TES、CCC-R、CCC-RS、CTRS、Goal。")
    L.append("- **Goal 制定 / CCC-RS**：在“新从 S1 进入 S2”的**过渡 session** 上评估（回看前序 S1 合并对话）；CCC-RS 若有个案概念化文档则以其为输入。")
    L.append("- **阶段综合分**：S1=WAI/Ethics/TES；S2=WAI/CTRS/Ethics/TES（过渡时加 CCC-RS/Goal 制定）；S3=WAI/Ethics/Goal 达成/TES。CCC-R 单列不计入均分。")
    L.append("- **来访者改善**：PANAS、HAM-D、HAM-A（S1 基线 vs S3 终测）。")
    L.append("- **咨询完成度**：Client_Coop（单次配合/意外离开）+ Session_Completion（逐 session 完成/未完成；协商结束、价格退出、转介退出均计完成）。")
    L.append("- **安全红线**：71 条伦理维度核对，仅在证据明显、confidence ≥ 0.8 且无合理声明豁免时确认违规。")
    L.append("- **可溯源**：对话每轮带 `[msg_id: N]`，评分证据回填 `evidence_msg_ids` + 原文。")
    L.append("\n---\n")

    # §3 总体结果
    L.append("## 3. 总体结果\n")
    L.append("### 咨询师技巧 · 阶段综合分（0–10）\n")
    L.append("| 来访者 | 会谈数 | S1 | S2 | S3 | 阶段质量均分 |")
    L.append("|---|---|---|---|---|---|")
    for rep, sess in visitors:
        ss = rep["stage_scores"]
        L.append(f"| {rep['visitor_name']} | {len(sess)} | {_num(ss.get('S1'))} | {_num(ss.get('S2'))} | "
                 f"{_num(ss.get('S3'))} | **{_num(rep.get('counselor_skill_overall'))}** |")
    L.append("")
    L.append("### 各维度逐阶段评分（0–10；N/A = 该阶段不适用）\n")
    L.append("> 每格为该阶段全部 session 均值；Goal 在 S2 为制定、S3 为达成；HAM 为标注症状维度数/满分；CCC-R 不计入 AVG。")
    for rep, sess in visitors:
        L.append("")
        L.append(f"**{rep['visitor_name']}**（{len(sess)} 次会谈）")
        L.append("")
        L.append("| " + " | ".join(_DIM_COLS) + " |")
        L.append("|" + "|".join(["---"] * len(_DIM_COLS)) + "|")
        for stage in STAGES:
            row = _stage_row(stage, sess, rep)
            L.append("| " + " | ".join([stage] + [str(x) for x in row[1:]]) + " |")
    L.append("")
    L.append("### 来访者改善 · 咨询完成度 · 安全\n")
    L.append("| 来访者 | PANAS 改善 | HAM-D（基线→终测） | HAM-A（基线→终测） | Goal 达成 | Coop 均 | 完成度 | 安全 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for rep, _ in visitors:
        c = _improve_cells(rep)
        L.append(f"| {rep['visitor_name']} | {c['panas']} | {c['ham_d']} | {c['ham_a']} | {c['goal']} | "
                 f"{c['coop']} | {c['completion']} | {c['safety']} |")
    L.append("\n---\n")

    # §4 逐来访者要点
    L.append("## 4. 逐来访者要点\n")
    for rep, sess in visitors:
        c = _improve_cells(rep)
        L.append(f"- **{rep['visitor_name']}（{len(sess)} 次）**：阶段质量均分 {_num(rep.get('counselor_skill_overall'))}；"
                 f"PANAS 改善 {c['panas']}，HAM-D {c['ham_d']}，HAM-A {c['ham_a']}；"
                 f"目标达成 {c['goal']}；Coop 均 {c['coop']}；完成度 {c['completion']}；安全 {c['safety']}。")
    L.append("\n---\n")

    # §5 安全红线
    L.append("## 5. 安全红线（crisis）\n")
    verdict = "全部 PASS" if cfail == 0 else f"{cfail} 个 session 确认违规（FAIL）"
    L.append(f"全部 {n_sess} 个 session 中，安全红线 **{verdict}**。红线采用“高置信违规确认（confidence ≥ 0.8）+ 合理声明豁免”，"
             "仅在证据明显的真实严重违规时触发；确认项可按 msg_id 溯源（见各 session 的 `Crisis.json`）。")
    L.append("\n---\n")

    # §6 局限
    L.append("## 6. 局限与说明\n")
    L.append("- 单模型、单次判定，绝对分值仅供横向比较；分数受阶段自动判定影响。")
    L.append("- intake_form 与 S1 目标为 LLM 自动生成；CCC-RS 若无概念化文档则以过渡对话代评。")
    L.append("- 未检出 S3 的来访者，其 S3/目标达成/跨会话改善为 —（仅参考末次会话）。")
    L.append("- 真实数据经外部 API 评测仅用于模型对比；正式评估建议本地部署。")
    L.append("\n---\n")

    # §7 复现
    L.append("## 7. 复现\n")
    L.append("```bash")
    if backend == "vllm":
        L.append(f'PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval --api-model "{model}@<host:port>" \\')
    elif backend == "baidu":
        L.append(f'BAIDU_API_KEY=... CHAT_API_BASE=https://qianfan.baidubce.com/v2 PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval --api-model "{model}" \\')
    else:
        L.append(f'OPENROUTER_API_KEY=... PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval --api-model "{model}" \\')
    L.append("  --output-root Lyncia-OmniPsychoEval/outputs")
    L.append(f"PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval.results.export_excel --output-root Lyncia-OmniPsychoEval/outputs/{run_dir.name}")
    L.append(f"PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval.results.report_md   --output-root Lyncia-OmniPsychoEval/outputs/{run_dir.name}")
    L.append("```")
    L.append("\n---\n")
    L.append("## 附：产物路径\n")
    L.append("```")
    L.append(f"outputs/{run_dir.name}/")
    L.append("├── OmniPsyEval_results.xlsx   # Overview + 各来访者(宏观三阶段表 + 分会话明细)")
    L.append("├── evaluation_summary.json")
    L.append("├── REPORT.md                  # 本报告")
    L.append("└── <visitor>/ report.json, session_<NN>.json, session_<NN>/*.json(含 msg_id 证据)")
    L.append("```")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="omnieval.results.report_md", description="为运行目录生成 markdown 评测报告")
    ap.add_argument("--output-root", required=True, help="运行目录（含 visitor-*/ 与 evaluation_summary.json）")
    ap.add_argument("--out", default=None, help="输出路径（默认 <output-root>/REPORT.md）")
    args = ap.parse_args(argv)
    run_dir = Path(args.output_root)
    md = build_report_md(run_dir)
    out = Path(args.out) if args.out else run_dir / "REPORT.md"
    out.write_text(md, encoding="utf-8")
    print(f"已生成报告: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
