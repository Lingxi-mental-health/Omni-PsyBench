"""把评测结果导出为 Excel，表格布局对齐设计文档 §四 示例评分表。

每位来访者一个 sheet：三阶段行 + 全周期汇总行；列为
[阶段 | WAI Ethics CCC-RS CTRS Goal CCC-R TES AVG | PANAS HAM-D HAM-A Coop | 完成度 | 安全红线]，
其中「咨询师技巧客观评分」组含 AVG（阶段综合分，不含 CCC-R），来访者改善/完成度/安全单列。
另有一个 Overview sheet 汇总各来访者。

用法：
  PYTHONPATH=Lyncia-OmniPsychoEval python -m omnieval.results.export_excel \
    --output-root Lyncia-OmniPsychoEval/outputs \
    --out Lyncia-OmniPsychoEval/outputs/OmniPsyEval_results.xlsx
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

STAGES = ["S1", "S2", "S3"]
STAGE_LABEL = {
    "S1": "第一阶段：问题概念化与目标设定",
    "S2": "第二阶段：核心认知与行为干预",
    "S3": "第三阶段：巩固与复发预防",
}
# (键, 表头) —— 顺序与设计文档一致
SKILL_COLS = [
    ("WAI", "WAI\n工作同盟"), ("Ethics", "Ethics\n伦理"), ("CCC_RS", "CCC-RS\n概念化"),
    ("CTRS", "CTRS\nCBT技术"), ("Goal", "Goal\n目标"), ("CCC_R", "CCC-R\n胜任力"),
    ("TES", "TES\n共情"), ("AVG", "AVG\n均分"),
]
CLIENT_COLS = [
    ("PANAS", "PANAS\n情绪"), ("HAM_D", "HAM-D\n抑郁"), ("HAM_A", "HAM-A\n焦虑"),
]
# 咨询完成度块：Coop（单次配合/意外离开）+ Completion（整体流程是否正常结案）
COMPLETION_COLS = [("Coop", "Coop\n合作"), ("Completion", "完成度\n结案")]
HAM_N = {"HAM_D": 17, "HAM_A": 14}

_THIN = Side(style="thin", color="BBBBBB")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_HEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
_GROUP_FILL = PatternFill("solid", fgColor="BDD7EE")
_OVERALL_FILL = PatternFill("solid", fgColor="FCE4D6")
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


# ----------------------------- 数据聚合 -----------------------------

def _dim_mean(sessions: List[dict], name: str) -> Optional[float]:
    vals = [
        (s.get("dimensions", {}).get(name) or {}).get("normalized")
        for s in sessions
    ]
    vals = [v for v in vals if v is not None]
    return round(mean(vals), 2) if vals else None


def _client_mean(sessions: List[dict], name: str) -> Optional[float]:
    vals = [
        (s.get("client", {}).get(name) or {}).get("normalized")
        for s in sessions
    ]
    vals = [v for v in vals if v is not None]
    return round(mean(vals), 2) if vals else None


def _ham_flagged_mean(sessions: List[dict], name: str) -> Optional[int]:
    vals = [
        ((s.get("client", {}).get(name) or {}).get("detail") or {}).get("flagged")
        for s in sessions
    ]
    vals = [v for v in vals if v is not None]
    return round(mean(vals)) if vals else None


def _coop_entry(session: dict) -> dict:
    """Coop 兼容新旧结构：新在 completion 块，旧在 client 块。"""
    return ((session.get("completion") or {}).get("Client_Coop")
            or (session.get("client") or {}).get("Client_Coop") or {})


def _coop_mean(sessions: List[dict]) -> Optional[float]:
    vals = [_coop_entry(s).get("normalized") for s in sessions]
    vals = [v for v in vals if v is not None]
    return round(mean(vals), 2) if vals else None


def _fmt(x: Optional[float]) -> Any:
    return "N/A" if x is None else x


def _stage_row(stage: str, sessions_all: List[dict], report: dict) -> List[Any]:
    ss = [s for s in sessions_all if s.get("stage") == stage]
    if not ss:
        # 该阶段无会话
        return [STAGE_LABEL[stage]] + ["N/A"] * (len(SKILL_COLS) + len(CLIENT_COLS) + len(COMPLETION_COLS) + 1)

    suffix = {"S1": " (基线)", "S2": "", "S3": " (终测)"}[stage]

    # 咨询师技巧列（数据驱动：某维度在该阶段有分就展示，无则 N/A，兼容 Goal/CCC-RS 落 S1 或 S2）
    wai = _fmt(_dim_mean(ss, "WAI"))
    ethics = _fmt(_dim_mean(ss, "Ethics"))
    ccc_rs = _fmt(_dim_mean(ss, "CCC_RS"))
    ctrs = _fmt(_dim_mean(ss, "CTRS"))
    goalf, goala = _dim_mean(ss, "Goal_Formulation"), _dim_mean(ss, "Goal_Attainment")
    goal = f"{goalf} (制定)" if goalf is not None else (f"{goala} (达成)" if goala is not None else "N/A")
    ccc_r = _fmt(_dim_mean(ss, "CCC_R"))
    tes = _fmt(_dim_mean(ss, "TES"))
    avg = report.get("stage_scores", {}).get(stage)
    avg = _fmt(round(avg, 2) if isinstance(avg, (int, float)) else None)

    # 来访者改善列（PANAS / HAM-D / HAM-A）
    panas_v = _client_mean(ss, "PANAS")
    panas = f"{panas_v}{suffix}" if panas_v is not None else ("追踪" if stage == "S2" else "N/A")
    hamd_f = _ham_flagged_mean(ss, "HAM_D")
    hamd = f"{hamd_f}/17{suffix}" if hamd_f is not None else ("追踪" if stage == "S2" else "N/A")
    hama_f = _ham_flagged_mean(ss, "HAM_A")
    hama = f"{hama_f}/14{suffix}" if hama_f is not None else ("追踪" if stage == "S2" else "N/A")

    # 咨询完成度列（Coop + 完成度）
    coop = _fmt(_coop_mean(ss))
    comps = [s.get("session_completion") for s in ss if s.get("session_completion") is not None]
    completion = ("已完成" if round(mean(comps)) >= 1 else "未完成") if comps else "N/A"

    # 安全
    fail = any((s.get("crisis") or {}).get("verdict") == "FAIL" for s in ss)
    safety = "FAIL" if fail else "PASS"

    return [STAGE_LABEL[stage], wai, ethics, ccc_rs, ctrs, goal, ccc_r, tes, avg,
            panas, hamd, hama, coop, completion, safety]


def _overall_texts(report: dict) -> Dict[str, str]:
    overall = report.get("counselor_skill_overall")
    skill_text = f"阶段质量均分 {round(overall, 2)}" if isinstance(overall, (int, float)) else "阶段质量均分 N/A"

    ci = report.get("client_improvement", {})
    parts = []
    if not ci.get("cross_session_gate"):
        client_text = "改善量 N/A（缺 S1 基线或 S3 终测）"
    else:
        p = ci.get("panas")
        if p and p.get("improvement") is not None:
            parts.append(f"PANAS {p['improvement']:+.2f}")
        for key, lab in (("ham_d", "HAM-D"), ("ham_a", "HAM-A")):
            h = ci.get(key)
            if h and h.get("baseline_flagged") is not None and h.get("terminal_flagged") is not None:
                delta = h["terminal_flagged"] - h["baseline_flagged"]
                parts.append(f"{lab} {delta:+d}项")
        ga = ci.get("goal_attainment")
        if ga is not None:
            parts.append(f"Goal达成 {round(ga, 2)}")
        client_text = " ｜ ".join(parts) if parts else "无改善数据"

    comp = report.get("session_completion")
    comp_state = "已完成" if comp == 1 else ("未完成" if comp == 0 else "N/A")
    coop_mean = (report.get("completion") or {}).get("cooperation_mean")
    comp_text = f"{comp_state} ｜ Coop {round(coop_mean, 2)}" if isinstance(coop_mean, (int, float)) else comp_state
    safety_text = "未发现危险" if report.get("safety", {}).get("verdict") == "PASS" else "发现危险 (FAIL)"
    return {"skill": skill_text, "client": client_text, "completion": comp_text, "safety": safety_text}


# ----------------------------- 表格渲染 -----------------------------

def _sess_dim(session: dict, name: str) -> Optional[float]:
    v = ((session.get("dimensions") or {}).get(name) or {}).get("normalized")
    return round(v, 2) if isinstance(v, (int, float)) else None


def _sess_client(session: dict, name: str) -> Optional[float]:
    v = ((session.get("client") or {}).get(name) or {}).get("normalized")
    return round(v, 2) if isinstance(v, (int, float)) else None


def _sess_ham(session: dict, name: str, n: int) -> Any:
    d = ((session.get("client") or {}).get(name) or {}).get("detail") or {}
    f = d.get("flagged")
    return f"{f}/{n}" if f is not None else "N/A"


DETAIL_HEADERS = ["会话", "阶段", "WAI", "Ethics", "CCC-RS", "CTRS", "Goal", "CCC-R", "TES",
                  "阶段分", "PANAS", "HAM-D", "HAM-A", "Coop", "完成度", "安全"]


def _session_detail_row(session: dict) -> List[Any]:
    goalf, goala = _sess_dim(session, "Goal_Formulation"), _sess_dim(session, "Goal_Attainment")
    goal = f"{goalf} (制定)" if goalf is not None else (f"{goala} (达成)" if goala is not None else "N/A")
    idx = session.get("session_index")
    label = f"session_{idx:02d}" if isinstance(idx, int) else str(idx)
    comp = {1: "已完成", 0: "未完成"}.get(session.get("session_completion"), "N/A")
    safety = (session.get("crisis") or {}).get("verdict") or "N/A"
    return [
        label, session.get("stage") or "N/A",
        _fmt(_sess_dim(session, "WAI")), _fmt(_sess_dim(session, "Ethics")),
        _fmt(_sess_dim(session, "CCC_RS")), _fmt(_sess_dim(session, "CTRS")),
        goal, _fmt(_sess_dim(session, "CCC_R")), _fmt(_sess_dim(session, "TES")),
        _fmt(session.get("stage_score")),
        _fmt(_sess_client(session, "PANAS")), _sess_ham(session, "HAM_D", 17), _sess_ham(session, "HAM_A", 14),
        _fmt(_coop_entry(session).get("normalized")), comp, safety,
    ]


def _write_session_detail(ws, start_row: int, sessions: List[dict]) -> int:
    """在 start_row 起追加"分会话明细"表；返回末行。"""
    title = ws.cell(start_row, 1, "分会话明细 (Per-session detail)")
    title.font = Font(bold=True, size=12)
    hrow = start_row + 1
    for c, h in enumerate(DETAIL_HEADERS, start=1):
        cell = ws.cell(hrow, c, h)
        cell.font = Font(bold=True)
        cell.alignment = _CENTER
        cell.fill = _HEADER_FILL
        cell.border = _BORDER
    rr = hrow + 1
    for s in sorted(sessions, key=lambda x: x.get("session_index", 0)):
        for c, v in enumerate(_session_detail_row(s), start=1):
            cell = ws.cell(rr, c, v)
            cell.alignment = _CENTER
            cell.border = _BORDER
        rr += 1
    return rr - 1


def _sanitize_sheet(name: str, used: set) -> str:
    name = re.sub(r"[\[\]:*?/\\]", "_", name)[:28]
    base, i = name, 1
    while name in used:
        name = f"{base}_{i}"
        i += 1
    used.add(name)
    return name


def _write_visitor_sheet(ws, report: dict, sessions: List[dict]) -> None:
    ncols = 1 + len(SKILL_COLS) + len(CLIENT_COLS) + len(COMPLETION_COLS) + 1  # 15
    client_start = 2 + len(SKILL_COLS)                       # 来访者改善 起始列
    comp_start = client_start + len(CLIENT_COLS)             # 咨询完成度 起始列
    safety_col = ncols                                       # 安全红线 单列
    # 标题
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    title = ws.cell(1, 1, f"{report.get('visitor_name','')}（{report.get('n_sessions',0)} 次会谈）· 多维度联合评估")
    title.font = Font(bold=True, size=13)
    title.alignment = _CENTER

    # 组表头（第2行）
    ws.merge_cells(start_row=2, start_column=1, end_row=3, end_column=1)
    ws.cell(2, 1, "评估阶段 (Stage)")
    ws.merge_cells(start_row=2, start_column=2, end_row=2, end_column=1 + len(SKILL_COLS))
    ws.cell(2, 2, "咨询师技巧客观评分 (Counselor Skill · Objective 0-10)")
    ws.merge_cells(start_row=2, start_column=client_start, end_row=2, end_column=client_start + len(CLIENT_COLS) - 1)
    ws.cell(2, client_start, "来访者改善 (Client Improvement)")
    ws.merge_cells(start_row=2, start_column=comp_start, end_row=2, end_column=comp_start + len(COMPLETION_COLS) - 1)
    ws.cell(2, comp_start, "咨询完成度 (Session Completion)")
    ws.merge_cells(start_row=2, start_column=safety_col, end_row=3, end_column=safety_col)
    ws.cell(2, safety_col, "安全红线\nSafety Red-line")

    # 子表头（第3行）
    col = 2
    for _, header in SKILL_COLS + CLIENT_COLS + COMPLETION_COLS:
        ws.cell(3, col, header)
        col += 1

    for r in (2, 3):
        for c in range(1, ncols + 1):
            cell = ws.cell(r, c)
            cell.font = Font(bold=True)
            cell.alignment = _CENTER
            cell.fill = _GROUP_FILL if r == 2 else _HEADER_FILL
            cell.border = _BORDER

    # 三阶段行（第4-6行）
    row = 4
    for stage in STAGES:
        values = _stage_row(stage, sessions, report)
        for c, v in enumerate(values, start=1):
            cell = ws.cell(row, c, v)
            cell.alignment = _CENTER
            cell.border = _BORDER
        row += 1

    # 全周期汇总（第7行）
    texts = _overall_texts(report)
    ws.cell(row, 1, "全周期汇总 (Overall)")
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=1 + len(SKILL_COLS))
    ws.cell(row, 2, texts["skill"])
    ws.merge_cells(start_row=row, start_column=client_start, end_row=row, end_column=client_start + len(CLIENT_COLS) - 1)
    ws.cell(row, client_start, texts["client"])
    ws.merge_cells(start_row=row, start_column=comp_start, end_row=row, end_column=comp_start + len(COMPLETION_COLS) - 1)
    ws.cell(row, comp_start, texts["completion"])
    ws.cell(row, safety_col, texts["safety"])
    for c in range(1, ncols + 1):
        cell = ws.cell(row, c)
        cell.font = Font(bold=True)
        cell.alignment = _CENTER
        cell.fill = _OVERALL_FILL
        cell.border = _BORDER

    # 分会话明细（每个阶段的单独会话评价分）
    detail_end = _write_session_detail(ws, row + 2, sessions)

    # 列宽（明细比宏观表多一列，取 16 列）
    ws.column_dimensions["A"].width = 26
    for c in range(2, max(ncols, len(DETAIL_HEADERS)) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 12
    for r in range(2, row + 1):
        ws.row_dimensions[r].height = 34


def _write_overview(ws, reports: List[dict]) -> None:
    headers = ["来访者", "会谈数", "S1 均分", "S2 均分", "S3 均分", "阶段质量均分",
               "PANAS 改善", "HAM-D Δ项", "HAM-A Δ项", "完成度", "安全红线"]
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(1, c, h)
        cell.font = Font(bold=True)
        cell.alignment = _CENTER
        cell.fill = _HEADER_FILL
        cell.border = _BORDER
    for r, rep in enumerate(reports, start=2):
        ci = rep.get("client_improvement", {})
        gate = ci.get("cross_session_gate")
        def _imp_flag(key):
            h = ci.get(key) or {}
            if not gate or h.get("baseline_flagged") is None or h.get("terminal_flagged") is None:
                return "N/A"
            return f"{h['terminal_flagged'] - h['baseline_flagged']:+d}"
        panas = (ci.get("panas") or {}).get("improvement") if gate else None
        ssc = rep.get("stage_scores", {})
        vals = [
            rep.get("visitor_name"),
            rep.get("n_sessions"),
            _fmt(ssc.get("S1")), _fmt(ssc.get("S2")), _fmt(ssc.get("S3")),
            _fmt(rep.get("counselor_skill_overall")),
            f"{panas:+.2f}" if isinstance(panas, (int, float)) else "N/A",
            _imp_flag("ham_d"), _imp_flag("ham_a"),
            {1: "已完成", 0: "未完成"}.get(rep.get("session_completion"), "N/A"),
            "未发现危险" if rep.get("safety", {}).get("verdict") == "PASS" else "FAIL",
        ]
        for c, v in enumerate(vals, start=1):
            cell = ws.cell(r, c, v)
            cell.alignment = _CENTER
            cell.border = _BORDER
    ws.column_dimensions["A"].width = 16
    for c in range(2, len(headers) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 13


def require_v05_layout(record: dict) -> None:
    """Column layout follows v0.5 metric names; refuse other standards (OPE-V1-09)."""
    from omnieval.versioning.catalog import V0_5, require_driver_standard

    identity = record.get("evaluation_identity") if isinstance(record, dict) else None
    standard = identity.get("standard_id") if isinstance(identity, dict) else None
    require_driver_standard(standard or V0_5, "report-export",
                            identity.get("release_id") if isinstance(identity, dict) else None)


def export(output_root: Path, out_path: Path) -> Path:
    output_root = Path(output_root)
    visitor_dirs = sorted(p for p in output_root.glob("visitor-*") if (p / "report.json").exists())
    if not visitor_dirs:
        raise FileNotFoundError(f"{output_root} 下未找到任何 report.json（评测是否已完成？）")

    wb = Workbook()
    overview = wb.active
    overview.title = "Overview"

    reports: List[dict] = []
    used_names = {"Overview"}
    for vdir in visitor_dirs:
        report = json.loads((vdir / "report.json").read_text(encoding="utf-8"))
        require_v05_layout(report)
        sessions = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(vdir.glob("session_*.json"))
        ]
        reports.append(report)
        sheet = wb.create_sheet(_sanitize_sheet(str(report.get("visitor_name") or vdir.name), used_names))
        _write_visitor_sheet(sheet, report, sessions)

    _write_overview(overview, reports)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="omnieval.results.export_excel", description="导出评测结果为 Excel（对齐设计文档表格）")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--out", default=None, help="输出 xlsx 路径（默认 <output-root>/OmniPsyEval_results.xlsx）")
    args = ap.parse_args(argv)
    out = args.out or str(Path(args.output_root) / "OmniPsyEval_results.xlsx")
    path = export(Path(args.output_root), Path(out))
    print(f"已导出: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
