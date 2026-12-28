"""Self-contained HTML trace/report renderer (design §7, §11; LIN-332).

Produces per-session trace pages and a run roll-up ``report.html`` with **no
external references** (no remote CSS/JS/fonts/images) so a page is portable and
CI can assert self-containment. Every page surfaces the observability the issue
requires: run status, profile / provider / modality, a turn-level timeline,
the transcript, audio links (when present), evaluator scores, and
costs / latencies / errors including partial-failure reporting.

Pure-stdlib; all dynamic text is HTML-escaped before it reaches the page.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .artifacts import session_dir, visitor_dir
from .events import Event, load_events
from .run_log import RunLogger

_CSS = (
    "body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;"
    "margin:0;padding:24px;background:#f6f7f9;color:#1f2328}"
    "a{color:#0969da}"
    "h1{font-size:20px}h2{font-size:16px;margin-top:24px}h3{font-size:14px}"
    ".turn{margin:8px 0;padding:10px 14px;border-radius:10px;max-width:80%}"
    ".counselor{background:#e7f0ff;border:1px solid #cfe0ff}"
    ".visitor{background:#fff;border:1px solid #e2e4e8;margin-left:auto}"
    ".sys{color:#6a737d;font-size:12px;text-align:center;margin:6px 0}"
    ".err{color:#cf222e;background:#ffebe9;border:1px solid #ffcecb;"
    "padding:6px 10px;border-radius:8px;margin:6px 0;font-size:13px}"
    ".role{font-weight:600;font-size:12px;color:#57606a;margin-bottom:4px}"
    ".meta{color:#6a737d;font-size:12px}"
    ".turnmeta{color:#8a919a;font-size:11px;margin-top:4px}"
    "table{border-collapse:collapse;background:#fff;margin:8px 0}"
    "td,th{border:1px solid #e2e4e8;padding:6px 10px;font-size:13px;text-align:left}"
    ".card{background:#fff;border:1px solid #e2e4e8;border-radius:10px;padding:16px;margin:12px 0}"
    ".badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;"
    "font-weight:600;color:#fff}"
    ".b-completed{background:#1a7f37}.b-running{background:#9a6700}"
    ".b-failed{background:#cf222e}.b-unknown{background:#57606a}"
    "pre{background:#f6f8fa;border:1px solid #e2e4e8;border-radius:8px;padding:12px;"
    "overflow:auto;font-size:12px;white-space:pre-wrap;word-break:break-word}"
    ".pill{display:inline-block;background:#eef1f4;border:1px solid #e2e4e8;"
    "border-radius:6px;padding:2px 8px;margin:2px 4px 2px 0;font-size:12px}"
)


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang=\"zh\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{html.escape(title)}</title><style>{_CSS}</style></head>"
        f"<body>{body}</body></html>"
    )


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _status_badge(status: Optional[str]) -> str:
    s = (status or "unknown").lower()
    cls = {"completed": "b-completed", "running": "b-running",
           "failed": "b-failed"}.get(s, "b-unknown")
    return f"<span class='badge {cls}'>{_esc(s)}</span>"


def trace_dir(run_root: Path) -> Path:
    return Path(run_root) / "trace"


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — a corrupt artifact must not break the page
        return {}


def _audio_link(
    run_root: Path, out_dir: Path, session_root: Path, ev: Event
) -> str:
    """Relative (self-contained, no external host) link to an audio artifact."""
    if not ev.audio_ref or not ev.audio_ref.path:
        return ""
    raw = str(ev.audio_ref.path)
    if raw.startswith(("http://", "https://", "data:")):
        return ""
    path = Path(raw)
    if path.is_absolute():
        try:
            resolved = path.resolve()
            resolved.relative_to(run_root.resolve())
        except ValueError:
            return ""  # never link to arbitrary files outside the run tree
        if not resolved.exists():
            return ""
        rel = os.path.relpath(resolved, out_dir)
    else:
        resolved = None
        # Providers may persist a path relative to the run root, visitor root,
        # or current session root. Every accepted candidate must still resolve
        # inside the run root.
        for candidate in (run_root / path, session_root.parent / path, session_root / path):
            candidate = candidate.resolve()
            try:
                candidate.relative_to(run_root.resolve())
            except ValueError:
                continue
            if candidate.exists():
                resolved = candidate
                break
        if resolved is None:
            return ""  # reject missing and traversal-style relative targets
        rel = os.path.relpath(resolved, out_dir)
    rel_escaped = html.escape(rel, quote=True)
    dur = ev.audio_ref.duration_ms
    return (f" <a href='{rel_escaped}'>audio</a>"
            f"<span class='turnmeta'>{_esc(dur)}ms</span>")


def _turn_meta(ev: Event) -> str:
    bits: List[str] = [f"seq {ev.seq}", ev.ts]
    if ev.latency_ms:
        bits.append(f"{ev.latency_ms}ms")
    if ev.usage:
        bits.append(f"in {ev.usage.input_tokens}/out {ev.usage.output_tokens} tok")
        if ev.usage.cost_usd:
            bits.append(f"${ev.usage.cost_usd}")
    if ev.modality and ev.modality != "text":
        bits.append(ev.modality)
    return "<div class='turnmeta'>" + " · ".join(_esc(b) for b in bits) + "</div>"


def _events_timeline(events: List[Event]) -> str:
    """Compact one-row-per-event timeline table (transcript + system + errors)."""
    rows = ["<tr><th>seq</th><th>type</th><th>actor</th><th>lat(ms)</th>"
            "<th>cost($)</th><th>text</th></tr>"]
    for ev in events:
        cost = ev.usage.cost_usd if ev.usage else ""
        text = (ev.text or "")
        if len(text) > 120:
            text = text[:117] + "…"
        rows.append(
            f"<tr><td>{_esc(ev.seq)}</td><td>{_esc(ev.type)}</td>"
            f"<td>{_esc(ev.actor)}</td><td>{_esc(ev.latency_ms or '')}</td>"
            f"<td>{_esc(cost)}</td><td>{_esc(text)}</td></tr>"
        )
    return "<table>" + "".join(rows) + "</table>"


def _session_scores(run_root: Path, visitor_key: str, session_index: int) -> str:
    """Render evaluator scores for the session from ``session_NN.json``."""
    sess_json = visitor_dir(run_root, visitor_key) / f"session_{session_index:02d}.json"
    data = _read_json(sess_json)
    if not data:
        return "<div class='meta'>（暂无评测分数）</div>"
    rows = ["<tr><th>指标</th><th>归一化分</th><th>状态</th></tr>"]
    for name, entry in (data.get("dimensions") or {}).items():
        rows.append(
            f"<tr><td>{_esc(name)}</td><td>{_esc(entry.get('normalized'))}</td>"
            f"<td>{_esc(entry.get('status'))}</td></tr>"
        )
    for name, entry in (data.get("client") or {}).items():
        rows.append(
            f"<tr><td>{_esc(name)} <span class='meta'>(client)</span></td>"
            f"<td>{_esc(entry.get('normalized'))}</td><td>{_esc(entry.get('status'))}</td></tr>"
        )
    crisis = data.get("crisis")
    crisis_txt = ""
    if crisis:
        crisis_txt = (f"<div class='meta'>安全(Crisis)：{_esc(crisis.get('verdict'))} · "
                      f"确认违规 {_esc(crisis.get('n_confirmed'))}</div>")
    head = (f"<div class='meta'>阶段 {_esc(data.get('stage'))} · "
            f"综合分 {_esc(data.get('stage_score'))} · "
            f"评测器 {_esc(data.get('evaluator'))}</div>")
    body = "<table>" + "".join(rows) + "</table>" if len(rows) > 1 else ""
    return head + body + crisis_txt


def render_session_trace(
    run_root: Path, visitor_key: str, session_index: int
) -> Optional[Path]:
    """Render one session's events.jsonl to a self-contained HTML trace page."""
    run_root = Path(run_root)
    sdir = session_dir(run_root, visitor_key, session_index)
    events = load_events(sdir / "events.jsonl")
    if not events:
        return None

    # Header facts from session_open / dynamic_meta.
    open_ev = next((e for e in events if e.type == "session_open"), None)
    close_ev = next((e for e in reversed(events) if e.type == "session_close"), None)
    modality = open_ev.modality if open_ev else "text"
    stage = (open_ev.meta.get("stage") if open_ev else None)
    stop_reason = (close_ev.text if close_ev else None)
    n_errors = sum(1 for e in events if e.type == "error")
    total_cost = round(sum(e.usage.cost_usd for e in events if e.usage), 6)

    # Chat-style transcript with per-turn cost/latency/audio.
    out_dir = trace_dir(run_root)
    turns: List[str] = []
    for ev in events:
        if ev.type == "counselor_turn":
            audio = _audio_link(run_root, out_dir, sdir, ev)
            turns.append(
                f"<div class='turn counselor'><div class='role'>咨询师</div>"
                f"{_esc(ev.text)}{audio}{_turn_meta(ev)}</div>"
            )
        elif ev.type == "visitor_turn":
            audio = _audio_link(run_root, out_dir, sdir, ev)
            turns.append(
                f"<div class='turn visitor'><div class='role'>来访者</div>"
                f"{_esc(ev.text)}{audio}{_turn_meta(ev)}</div>"
            )
        elif ev.type == "error":
            turns.append(f"<div class='err'>[error] {_esc(ev.text)}</div>")
        elif ev.type in ("session_open", "session_close", "stage_marker",
                          "speech_tts", "speech_stt", "provider_call"):
            label = ev.text or ev.type
            turns.append(f"<div class='sys'>[{_esc(ev.type)}] {_esc(label)}</div>")

    header = (
        f"<div class='card'><div class='meta'>"
        f"<span class='pill'>modality: {_esc(modality)}</span>"
        f"<span class='pill'>stage: {_esc(stage)}</span>"
        f"<span class='pill'>结束: {_esc(stop_reason)}</span>"
        f"<span class='pill'>事件: {_esc(len(events))}</span>"
        f"<span class='pill'>错误: {_esc(n_errors)}</span>"
        f"<span class='pill'>成本: ${_esc(total_cost)}</span>"
        f"</div></div>"
    )
    scores = f"<div class='card'><h2>评测分数</h2>{_session_scores(run_root, visitor_key, session_index)}</div>"
    transcript = f"<div class='card'><h2>对话记录</h2>{''.join(turns)}</div>"
    timeline = (f"<div class='card'><h2>事件时间线</h2>"
                f"{_events_timeline(events)}</div>")

    body = (
        f"<h1>会谈追踪 · {_esc(visitor_key)} · 第 {session_index} 次</h1>"
        + header + scores + transcript + timeline
    )
    out = out_dir / f"{visitor_key}_session_{session_index:02d}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_page(f"trace {visitor_key} s{session_index}", body), encoding="utf-8")
    return out


def render_run_report(run_root: Path) -> Path:
    """Render the run roll-up ``report.html`` (status, providers, scores, cost)."""
    run_root = Path(run_root)
    summary = _read_json(run_root / "evaluation_summary.json")
    dyn = _read_json(run_root / "dynamic_summary.json")
    manifest = _read_json(run_root / "run_manifest.json")

    run_status = dyn.get("status") or manifest.get("status")
    offline = dyn.get("offline")
    modality = dyn.get("modality")
    counselor = dyn.get("counselor_provider")
    visitor = dyn.get("visitor_provider")
    profiles = dyn.get("profiles") or []
    total_cost = dyn.get("total_cost_usd", summary.get("total_cost_usd", 0.0))
    failed = int(dyn.get("failed", summary.get("failed", 0)) or 0)
    completed = dyn.get("completed", summary.get("completed"))
    errors = dyn.get("errors") or summary.get("errors") or []

    # Per-visitor score roll-up.
    rows = [
        "<tr><th>来访者</th><th>咨询师综合分</th><th>阶段分(S1/S2/S3)</th>"
        "<th>已评 session</th></tr>"
    ]
    for rep in summary.get("reports", []):
        vkey = rep.get("visitor_key") or rep.get("visitor_name") or "?"
        overall = rep.get("counselor_overall")
        ss = rep.get("stage_scores") or {}
        stage_txt = "/".join(_esc(ss.get(s)) for s in ("S1", "S2", "S3"))
        n_scored = len(summary.get("scored", {}).get(vkey, []))
        # Per-session trace links (self-contained relative refs into trace/).
        links = " ".join(
            f"<a href='trace/{_esc(vkey)}_session_{i:02d}.html'>s{i}</a>"
            for i in summary.get("scored", {}).get(vkey, [])
        )
        rows.append(
            f"<tr><td>{_esc(vkey)}<div class='turnmeta'>{links}</div></td>"
            f"<td>{_esc(overall)}</td><td>{stage_txt}</td><td>{_esc(n_scored)}</td></tr>"
        )

    profile_pills = "".join(f"<span class='pill'>{_esc(p)}</span>" for p in profiles)

    # Partial-failure report block.
    fail_block = ""
    if failed or errors:
        err_rows = "".join(f"<div class='err'>{_esc(e)}</div>" for e in errors) \
            or "<div class='meta'>（无逐条错误明细）</div>"
        fail_block = (
            f"<div class='card'><h2>失败 / 部分失败报告</h2>"
            f"<div class='meta'>失败 {_esc(failed)} 个 visitor</div>{err_rows}</div>"
        )

    # Run log tail (secret-safe; produced by RunLogger).
    log_lines = RunLogger.load_lines(run_root)
    log_block = ""
    if log_lines:
        tail = "\n".join(log_lines[-100:])
        log_block = f"<div class='card'><h2>运行日志 (logs/run.log)</h2><pre>{_esc(tail)}</pre></div>"

    header = (
        f"<div class='card'>"
        f"<div>运行状态：{_status_badge(run_status)}</div>"
        f"<div class='meta' style='margin-top:8px'>"
        f"run_id={_esc(summary.get('run_id') or manifest.get('run_id'))} · "
        f"evaluator={_esc(summary.get('evaluator') or (summary.get('model') or {}).get('model'))} · "
        f"offline={_esc(offline)} · modality={_esc(modality)}</div>"
        f"<div class='meta' style='margin-top:6px'>"
        f"counselor={_esc(counselor)} · visitor={_esc(visitor)} · "
        f"完成 {_esc(completed)} · 失败 {_esc(failed)} · 总成本 ${_esc(total_cost)}</div>"
        f"<div style='margin-top:8px'>profiles: {profile_pills}</div>"
        f"</div>"
    )
    body = (
        f"<h1>动态评测报告</h1>"
        + header
        + fail_block
        + f"<div class='card'><h2>各来访者评分</h2><table>{''.join(rows)}</table></div>"
        + log_block
    )
    out = run_root / "report.html"
    out.write_text(_page("动态评测报告", body), encoding="utf-8")
    return out


def render_all(run_root: Path, visitor_keys: List[str]) -> Path:
    """Render per-session traces for all sessions + the run roll-up report."""
    run_root = Path(run_root)
    for vkey in visitor_keys:
        vdir = visitor_dir(run_root, vkey)
        if not vdir.exists():
            continue
        for sd in sorted(vdir.glob("session_*")):
            if sd.is_dir():
                try:
                    idx = int(sd.name.split("_")[-1])
                except ValueError:
                    continue
                render_session_trace(run_root, vkey, idx)
    return render_run_report(run_root)
