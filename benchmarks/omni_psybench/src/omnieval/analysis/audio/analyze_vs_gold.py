#!/usr/bin/env python3
"""音频评测 · 各模型 vs 咨询师金标一致性（美慧 S1+S4）。

读取 omnieval 的 session_NN.json（dimensions/client/completion 里的 normalized），
维度总分用于原始MAE / 松紧bias / 校正MAE；可可靠对齐的细项目用于 Pearson / Spearman。
方法与 exp/2026-10-28_legacy-evaluation/harness/analyze_agent.py 完全一致，只是数据源换成 omnieval 输出。

同时把已有的**文本(单模态)**评测作为参照行（若存在），便于看"加音频后是否更/更不贴专家"。

输出：
  exp/runs/audio_eval/audio_consistency_report.md
  exp/runs/audio_eval/audio_consistency.json

用法：
  python -m omnieval.analysis.audio.analyze_vs_gold
"""
from __future__ import annotations

import functools
import glob
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ._env import GOLD_VISITOR, OUT_ROOT, PROJECT_DIR  # noqa: E402
from .item_correlation import EXCLUDED_DIMS, ITEM_DIMS, collect_item_pairs  # noqa: E402

SESS = {"S1": "session_01", "S4": "session_04"}
S1_DIMS = ["WAI", "Ethics", "TES", "CCC_R", "Client_Coop", "PANAS", "HAM_D", "HAM_A"]
S4_DIMS = ["WAI", "Ethics", "TES", "CTRS", "CCC_R", "Client_Coop", "PANAS", "HAM_D", "HAM_A"]
POINTS: List[Tuple[str, str]] = [("S1", d) for d in S1_DIMS] + [("S4", d) for d in S4_DIMS]

# 金标：咨询师(明聪)对美慧 S1+S4 的逐条人工评分，按管线公式归一化 0–10。
# 取自 exp/2026-10-28_legacy-evaluation/harness/analyze_agent.py（与 model_selection_vs_gold.md 一致）。
GOLD: Dict[Tuple[str, str], float] = {
    ("S1", "WAI"): 8.57, ("S1", "Ethics"): 6.82, ("S1", "TES"): 8.50, ("S1", "CCC_R"): 6.67,
    ("S1", "Client_Coop"): 8.50, ("S1", "PANAS"): 5.25, ("S1", "HAM_D"): 8.82, ("S1", "HAM_A"): 8.57,
    ("S4", "WAI"): 7.71, ("S4", "Ethics"): 7.29, ("S4", "TES"): 8.70, ("S4", "CTRS"): 8.06,
    ("S4", "CCC_R"): 8.17, ("S4", "Client_Coop"): 8.00, ("S4", "PANAS"): 5.00, ("S4", "HAM_D"): 8.24,
    ("S4", "HAM_A"): 8.57,
}


# —— 统计（无 scipy 依赖，与 analyze_agent.py 同实现）——
def rankdata(a):
    a = np.asarray(a, float); idx = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[idx[j + 1]] == a[idx[i]]:
            j += 1
        for k in range(i, j + 1):
            r[idx[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def pear(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else float("nan")


def spear(x, y):
    return pear(rankdata(x), rankdata(y)) if len(x) > 1 else float("nan")


@functools.lru_cache(maxsize=256)
def _cache_load(path: Path):
    """读并解析 session JSON，按路径缓存——同一文件在 agree()/per_dim_table() 里会被取多次。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def dim_value(run_dir: Path, st: str, dim: str) -> Optional[float]:
    """取某维度的 normalized(0–10)。自动识别两种布局：
    - pipeline：<run>/<visitor>/session_NN.json（dimensions/client/completion[.normalized]）
    - agent   ：<run>/<visitor>/session_NN/result.json（normalized_preview[dim].normalized_0_10）
    找不到返回 None。"""
    vdir = Path(run_dir) / GOLD_VISITOR
    d = _cache_load(vdir / f"{SESS[st]}.json")
    if d:
        for block in ("dimensions", "client", "completion"):
            entry = (d.get(block) or {}).get(dim)
            if isinstance(entry, dict) and entry.get("normalized") is not None:
                try:
                    return float(entry["normalized"])
                except (TypeError, ValueError):
                    return None
        return None
    a = _cache_load(vdir / SESS[st] / "result.json")
    if a:
        if a.get("output_mode") == "agent_native_panel":
            contract = ((a.get("panel_audit") or {}).get("contract") or {})
            if a.get("modality") != "audio+text" or contract.get("valid") is not True:
                return None
        v = (a.get("normalized_preview") or {}).get(dim)
        x = v.get("normalized_0_10") if isinstance(v, dict) else None
        try:
            return None if x is None else float(x)
        except (TypeError, ValueError):
            return None
    return None


def agree(run_dir: Path) -> Optional[dict]:
    g, m, per = [], [], {}
    for (st, dim) in POINTS:
        mv = dim_value(run_dir, st, dim)
        per[f"{dim}·{st}"] = mv
        if mv is None:
            continue
        g.append(GOLD[(st, dim)]); m.append(mv)
    if len(g) < 2:
        return {"n": len(g), "per": per}
    g, m = np.array(g), np.array(m); resid = m - g; bias = float(resid.mean())
    item_g, item_m, item_counts = collect_item_pairs(Path(run_dir), GOLD_VISITOR)
    item_g_arr, item_m_arr = np.asarray(item_g, float), np.asarray(item_m, float)
    item_resid = item_m_arr - item_g_arr
    item_bias = float(item_resid.mean()) if len(item_resid) else float("nan")
    return {
        "n": len(g), "raw": float(np.abs(resid).mean()), "bias": bias,
        "cmae": float(np.abs(resid - bias).mean()),
        "within1_corrected": float(np.mean(np.abs(resid - bias) <= 1.0)),
        "item_n": len(item_g),
        "item_raw": float(np.abs(item_resid).mean()), "item_bias": item_bias,
        "item_cmae": float(np.abs(item_resid - item_bias).mean()),
        "item_within1_corrected": float(np.mean(np.abs(item_resid - item_bias) <= 1.0)),
        "pearson": pear(item_m, item_g), "spearman": spear(item_m, item_g),
        "item_counts": item_counts, "per": per,
    }


def discover(modality_dir: Path) -> List[Tuple[str, Path]]:
    """返回 [(display, run_dir)]；run_dir 下须有 GOLD_VISITOR。"""
    out = []
    for p in sorted(glob.glob(str(modality_dir / "eval_*"))):
        rd = Path(p)
        if (rd / GOLD_VISITOR).exists():
            disp = rd.name[len("eval_"):] if rd.name.startswith("eval_") else rd.name
            out.append((disp, rd))
    return out


def discover_agent(sub: str = "agent") -> List[Tuple[str, Path]]:
    """agent(audio+text) 运行：exp/runs/audio_eval/<sub>/_agent/<model>/<visitor>/session_NN/result.json。
    sub='agent'（v1）或 'agent_v2'（证据驱动版）。run_dir=模型目录（dim_value 自动走 result.json 分支）；
    display 归一为与 pipeline slug 同形（便于跨模态对齐）。"""
    out = []
    for p in sorted(glob.glob(str(OUT_ROOT / sub / "_agent" / "*"))):
        rd = Path(p)
        if (rd / GOLD_VISITOR).exists():
            out.append((rd.name.replace("_", "-"), rd))
    return out


def text_reference() -> List[Tuple[str, Path]]:
    """文本(单模态)参照：优先用本任务下的干净文本基线 exp/runs/audio_eval/pipeline/text/eval_*，
    （其目录名与音频组一致，便于跨模态对齐）；没有则回退到历史 outputs/eval_* 运行。"""
    runs = discover(OUT_ROOT / "pipeline" / "text")
    if runs:
        return runs
    out = []
    for p in sorted(glob.glob(str(PROJECT_DIR / "outputs" / "eval_*"))):
        rd = Path(p)
        if (rd / GOLD_VISITOR).exists():
            disp = rd.name[len("eval_"):] if rd.name.startswith("eval_") else rd.name
            out.append((disp, rd))
    return out


def fmt_row(disp: str, a: dict) -> str:
    if a.get("cmae") is None:
        return f"| {disp} | {a['n']}/17 | — | {a.get('item_n', 0)} | — | — | — | — | — |"
    return (f"| {disp} | {a['n']}/17 | {a['cmae']:.2f} | {a['item_n']} | "
            f"{a['item_raw']:.2f} | {a['item_bias']:+.2f} | **{a['item_cmae']:.2f}** | "
            f"{a['pearson']:.2f} | {a['spearman']:.2f} |")


def section(title: str, runs: List[Tuple[str, Path]]) -> Tuple[str, List[dict]]:
    rows = []
    for disp, rd in runs:
        a = agree(rd)
        if a is None:
            continue
        rows.append((disp, a))
    rows.sort(key=lambda r: (r[1].get("item_cmae") if r[1].get("item_cmae") is not None else 9e9))
    lines = [f"### {title}", "",
             "| 模型 | 维度 n/17 | 维度 cMAE↓ | item n | item raw MAE | item bias | item 校正cMAE↓ | item Pearson r↑ | item Spearman ρ↑ |",
             "|---|---|---|---|---|---|---|---|---|"]
    payload = []
    for disp, a in rows:
        lines.append(fmt_row(disp, a))
        payload.append({"model": disp, **{k: v for k, v in a.items() if k != "per"}, "per_point": a["per"]})
    lines.append("")
    return "\n".join(lines), payload


def per_dim_table(runs_by_group: Dict[str, List[Tuple[str, Path]]]) -> str:
    """逐维度·逐会话：金标 vs 每个(模态-模型) 的 normalized。"""
    cols = []  # (label, run_dir)
    for grp, runs in runs_by_group.items():
        for disp, rd in runs:
            cols.append((f"{grp}:{disp}", rd))
    head = "| 维度·会话 | 金标 | " + " | ".join(lbl for lbl, _ in cols) + " |"
    sep = "|" + "---|" * (2 + len(cols))
    lines = ["### 逐维度对照（normalized 0–10）", "", head, sep]
    for (st, dim) in POINTS:
        cells = [f"{dim}·{st}", f"**{GOLD[(st, dim)]:.2f}**"]
        for _, rd in cols:
            v = dim_value(rd, st, dim)
            cells.append("—" if v is None else f"{v:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def base_name(disp: str) -> str:
    """去掉运行目录尾部时间戳，便于跨模态匹配同一模型。"""
    return re.sub(r"_\d{8}_\d{6}$", "", disp)


def synthesis(payload: Dict[str, List[dict]]) -> str:
    lines = ["## 结论（synthesis）", ""]

    # 1) 每模态最贴专家的模型
    lines.append("**各形态×模态最贴金标（item 校正 cMAE 最小、其次看 item Spearman）：**")
    lines.append("")
    for grp in ("multimodal", "audio_only", "agent", "agent_v2", "agent_v3", "agent_v4", "panel", "text"):
        rows = [r for r in (payload.get(grp) or []) if r.get("cmae") is not None]
        if not rows:
            continue
        best_c = min(rows, key=lambda r: r["item_cmae"])
        best_s = max(rows, key=lambda r: (r["spearman"] if r["spearman"] == r["spearman"] else -9))
        lines.append(f"- **{grp}**：item 校正cMAE 最小 = `{best_c['model']}`（item cMAE={best_c['item_cmae']:.2f}, "
                     f"细项目ρ={best_c['spearman']:.2f}）；细项目排序最贴 = `{best_s['model']}`（ρ={best_s['spearman']:.2f}）")
    lines.append("")

    # 2) 同一模型 跨形态×模态对照（text → pipeline-multimodal → pipeline-audio_only → agent-audio+text）
    idx: Dict[str, Dict[str, dict]] = {}
    for grp in ("text", "multimodal", "audio_only", "agent", "agent_v2", "agent_v3", "agent_v4", "panel"):
        for r in payload.get(grp) or []:
            slot = idx.setdefault(base_name(r["model"]), {})
            prev = slot.get(grp)
            # 同一模型同一组有多次运行时，保留 item cMAE 更小的一次
            if prev is None or (r.get("item_cmae") is not None and
                                (prev.get("item_cmae") is None or r["item_cmae"] < prev["item_cmae"])):
                slot[grp] = r
    lines += ["**同一模型 · pipeline vs agent(v1/v2/v3/v4)、加音频前后（item 校正 cMAE / Pearson r / Spearman ρ）：**", "",
              "| 模型 | text (pipe) | multimodal (pipe) | audio_only (pipe) | agent v1 | agent v2 | agent v3 | agent v4 | panel |",
              "|---|---|---|---|---|---|---|---|---|"]

    def cell(r: Optional[dict]) -> str:
        if not r or r.get("cmae") is None:
            return "—"
        return (f"{r['item_cmae']:.2f} / {r['pearson']:.2f} / {r['spearman']:.2f} "
                f"(维度n={r['n']}, item n={r.get('item_n', 0)})")

    for bn, per in sorted(idx.items()):
        if sum(1 for g in ("text", "multimodal", "audio_only", "agent", "agent_v2", "agent_v3", "agent_v4", "panel") if g in per) < 2:
            continue
        lines.append(f"| {bn} | {cell(per.get('text'))} | {cell(per.get('multimodal'))} | "
                     f"{cell(per.get('audio_only'))} | {cell(per.get('agent'))} | {cell(per.get('agent_v2'))} | "
                     f"{cell(per.get('agent_v3'))} | {cell(per.get('agent_v4'))} | {cell(per.get('panel'))} |")
    lines.append("")

    # 3) 覆盖率提醒
    partial = []
    for grp in ("multimodal", "audio_only", "agent", "agent_v2", "agent_v3", "agent_v4", "panel"):
        for r in payload.get(grp) or []:
            if r.get("n", 0) < 17:
                partial.append(f"{grp}:{r['model']}({r['n']}/17)")
    if partial:
        lines.append("**⚠️ 覆盖不足（部分指标调用失败，其一致性数字基于较少点，谨慎解读）：** " + "；".join(partial))
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    groups = {
        "multimodal": discover(OUT_ROOT / "pipeline" / "multimodal"),
        "audio_only": discover(OUT_ROOT / "pipeline" / "audio_only"),
        "agent": discover_agent("agent"),
        "agent_v2": discover_agent("agent_v2"),
        "agent_v3": discover_agent("agent_v3"),
        "agent_v4": discover_agent("agent_v4"),
        "panel": discover_agent("panel"),
    }
    text_runs = text_reference()

    md = ["# 音频评测 · 模型 vs 咨询师金标 一致性报告", "",
          "- **金标**：咨询师(明聪)对 **美慧 S1+S4** 的逐条人工评分，按管线公式归一化 0–10。",
          "- **CORE 维度**：WAI / Ethics / TES / CTRS(仅S4) / CCC_R / Client_Coop / PANAS / HAM_D / HAM_A。",
          "- **误差口径**：同时报告 17 个维度总分 cMAE（历史参照）与细项目 raw MAE / bias / 校正 cMAE；跨模型主比较使用细项目校正 cMAE。",
          "- **相关性口径（已更正）**：不在多个维度总分之间计算相关性；将每个可对齐细项目作为一个观测点，统一归一化到 0–10 且高=好后，池化计算 Pearson / Spearman。",
          f"- **细项目范围**：{' / '.join(ITEM_DIMS)}；{' / '.join(EXCLUDED_DIMS)} 因人工标注与当前 rubric 无法可靠逐项对齐而排除。",
          "- **形态 × 模态**：`pipeline` 直连流水线逐指标打分 / `agent` opencode 自主评测；"
          "`multimodal`=转录+音频、`audio_only`=仅音频、`text`=纯转录(参照)。`agent` 组为 **audio+text**。",
          "- CCC-RS / Goal 为 transition-only，不落 S1/S4，未纳入。",
          ""]

    payload = {}
    for grp in ("multimodal", "audio_only"):
        sec, pl = section(f"pipeline · {grp}（音频模态）", groups[grp])
        md.append(sec)
        payload[grp] = pl
    if groups["agent"]:
        sec, pl = section("agent · audio+text（opencode 自主 agent v1，听录音+读转录）", groups["agent"])
        md.append(sec)
        payload["agent"] = pl
    if groups["agent_v2"]:
        sec, pl = section("agent_v2 · audio+text（证据驱动：逐条目取证+计数+推理再打分）", groups["agent_v2"])
        md.append(sec)
        payload["agent_v2"] = pl
    if groups["agent_v3"]:
        sec, pl = section("agent_v3 · audio+text（目标内置+紧凑清单+直出 JSON，先证据后打分）", groups["agent_v3"])
        md.append(sec)
        payload["agent_v3"] = pl
    if groups["agent_v4"]:
        sec, pl = section("agent_v4 · audio+text（同 v3 直出，提示词重构为分节结构：角色/目标/编排/注意/输出格式）", groups["agent_v4"])
        md.append(sec)
        payload["agent_v4"] = pl
    if groups["panel"]:
        sec, pl = section("panel · audio+text（lead 听录音+读转录，N 个 critic 对抗复核后多数决定稿）", groups["panel"])
        md.append(sec)
        payload["panel"] = pl
    if text_runs:
        sec, pl = section("pipeline · text（单模态文本 · 参照）", text_runs)
        md.append(sec)
        payload["text"] = pl

    # 逐维度对照（把三组都放进去便于横比）
    all_groups = {"MM": groups["multimodal"], "AO": groups["audio_only"]}
    if groups["agent"]:
        all_groups["AGENT"] = groups["agent"]
    if groups["agent_v2"]:
        all_groups["AGENTv2"] = groups["agent_v2"]
    if groups["agent_v3"]:
        all_groups["AGENTv3"] = groups["agent_v3"]
    if groups["agent_v4"]:
        all_groups["AGENTv4"] = groups["agent_v4"]
    if groups["panel"]:
        all_groups["PANEL"] = groups["panel"]
    if text_runs:
        all_groups["TXT"] = text_runs
    md.append(per_dim_table(all_groups))
    md.append(synthesis(payload))

    md += ["## 读法", "",
           "- **item 校正cMAE 越小** = 每个细项目扣掉模型整体松紧后越贴专家；**Spearman/Pearson 越大** = 细项目评分模式越贴专家。",
           "- `multimodal` vs `text` 同一模型对比 → 加音频是否改变与专家的一致性。",
           "- ⚠️ 金标仅 2 段、单一来访者；细项目并非独立来访者样本，相关系数仍需谨慎解释。", ""]

    report = OUT_ROOT / "audio_consistency_report.md"
    report.write_text("\n".join(md), encoding="utf-8")
    (OUT_ROOT / "audio_consistency.json").write_text(
        json.dumps({
            "methodology": {
                "error_scope": "17 normalized dimension aggregates",
                "correlation_scope": "pooled aligned fine-grained items",
                "item_dimensions": list(ITEM_DIMS),
                "excluded_item_dimensions": list(EXCLUDED_DIMS),
            },
            "gold": {f"{s}:{d}": v for (s, d), v in GOLD.items()}, "results": payload},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # 终端摘要
    for grp in ("multimodal", "audio_only", "agent", "agent_v2", "agent_v3", "agent_v4", "panel", "text"):
        rows = payload.get(grp) or []
        if not rows:
            continue
        print(f"\n== {grp} ==")
        for r in rows:
            if r.get("cmae") is None:
                print(f"  {r['model']:<34} n={r['n']}/17 (点数不足)")
            else:
                print(f"  {r['model']:<34} dim_n={r['n']}/17 item_n={r['item_n']} cMAE={r['cmae']:.2f} "
                      f"item_cMAE={r['item_cmae']:.2f} item_ρ={r['spearman']:.2f} "
                      f"item_r={r['pearson']:.2f} item_bias={r['item_bias']:+.2f}")
    print(f"\n报告: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
