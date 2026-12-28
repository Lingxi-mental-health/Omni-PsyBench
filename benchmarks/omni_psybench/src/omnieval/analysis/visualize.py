#!/usr/bin/env python3
"""把 harness 各次评分的「过程」可视化成一个自包含 HTML（judge + 通用 agent 两种都含）。

- judge 运行：outputs/<model>/<visitor>/<session>/eval.json（固定 schema 基线）
- agent 运行：outputs/_agent/<model>/<visitor>/<session>/{result.json,events.jsonl,REPORT.md}（通用自主 agent）

渲染每次运行的 agent 行为轨迹(规划 todo / 读文件 / grep 找证据 / 写报告)+ 分数 +（agent 版）它自己写的报告全文，
输出一个可切换运行的单文件 HTML（数据内嵌，双击即可打开）。

  python -m omnieval.analysis.visualize
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from omnieval.harnesses.opencode.agent_common import MODEL_SHORT as SHORT  # noqa: E402

from omnieval.paths import project_root, run_root

OUT_ROOT = run_root("agent")
MAX_OUT = 1400


def short_target(tool, inp):
    if not isinstance(inp, dict):
        return ""
    if tool == "read":
        return Path(inp.get("filePath", "")).name
    if tool == "write":
        return Path(inp.get("filePath", "")).name + f"  ({len(inp.get('content',''))} 字)"
    if tool == "glob":
        return inp.get("pattern", "")
    if tool == "grep":
        pat = inp.get("pattern", "")
        inc = inp.get("include") or inp.get("path", "")
        return f"/{pat}/" + (f"  in {Path(str(inc)).name}" if inc else "")
    if tool == "todowrite":
        todos = inp.get("todos", [])
        done = sum(1 for t in todos if t.get("status") == "completed")
        return f"计划 {done}/{len(todos)} 完成"
    return json.dumps(inp, ensure_ascii=False)[:80]


def build_trace(events):
    trace, pending, last_mid = [], [], None

    def flush():
        nonlocal pending, last_mid
        t = "".join(pending).strip()
        if t:
            trace.append({"kind": "text", "text": t})
        pending, last_mid = [], None

    step = 0
    for e in events:
        t = e.get("type")
        p = e.get("part", {}) if isinstance(e.get("part"), dict) else {}
        if t == "text":
            mid = p.get("messageID")
            if last_mid is not None and mid != last_mid:
                flush()
            last_mid = mid
            pending.append(p.get("text", ""))
        elif t == "tool_use":
            flush()
            st = p.get("state", {}) if isinstance(p.get("state"), dict) else {}
            tool = p.get("tool", "?")
            inp = st.get("input", {})
            item = {"kind": "tool", "tool": tool, "target": short_target(tool, inp), "status": st.get("status", "")}
            if tool == "todowrite":
                item["todos"] = inp.get("todos", [])
            elif tool == "write":
                item["output"] = "已写入。"
            else:
                out = str(st.get("output") or "")
                item["output"] = out[:MAX_OUT] + ("\n…(截断)" if len(out) > MAX_OUT else "")
            trace.append(item)
        elif t == "step_finish":
            flush()
            step += 1
            tok = p.get("tokens") or {}
            trace.append({"kind": "step", "n": step, "reason": p.get("reason", ""),
                          "cost": p.get("cost"), "out_tok": tok.get("output")})
    flush()
    return trace


def build_judge_scores(d):
    raw = (d.get("scores_raw") or {}).get("metrics", {}) or {}
    prev = d.get("normalized_preview", {}) or {}
    scores, crisis = [], None
    for dim, v in prev.items():
        if dim == "Crisis":
            crisis = v
            continue
        if not isinstance(v, dict):
            continue
        items = (raw.get(dim) or {}).get("items", []) if isinstance(raw.get(dim), dict) else []
        scores.append({"dim": dim, "score": v.get("normalized_0_10"), "items": items,
                       "note": ", ".join(f"{k}={val}" for k, val in v.items() if k != "normalized_0_10")})
    return scores, crisis, None


def build_agent_scores(scores_block):
    """agent 自选分数块 → 统一渲染结构。"""
    if not isinstance(scores_block, dict):
        return [], None, None
    dims = scores_block.get("dimensions", scores_block)
    scores, crisis = [], None
    for dim, v in (dims.items() if isinstance(dims, dict) else []):
        if not isinstance(v, dict):
            scores.append({"dim": dim, "score": v, "items": [], "note": ""})
            continue
        sc = v.get("score")
        note = v.get("scale", "")
        if isinstance(sc, str) and sc.upper() in ("PASS", "FAIL"):
            crisis = crisis or {"verdict": sc, "dim": dim}
            continue
        scores.append({"dim": dim, "score": sc, "items": [], "note": note})
    evalb = scores_block.get("evaluability") if isinstance(scores_block, dict) else None
    return scores, crisis, evalb


def load_runs():
    runs = []
    # judge 运行
    for evf in sorted(run_root("judge").glob("*/*/*/eval.json")):
        d = json.load(open(evf))
        rd = evf.parent
        model_dir = rd.parent.parent.name
        events = _load_events(rd / "events.jsonl")
        scores, crisis, _ = build_judge_scores(d)
        runs.append(_mk(model_dir, d.get("session"), d.get("stage"), "judge", d.get("parsed_ok"),
                        d.get("cost"), d.get("tokens"), d.get("tool_calls"),
                        (rd / "brief.txt"), build_trace(events), scores, crisis, None, ""))
    # agent 运行（新两阶段：result.json 含 scores_raw+normalized_preview，与 judge 同构）
    for rf in sorted(OUT_ROOT.glob("_agent/*/*/*/result.json")):
        d = json.load(open(rf))
        rd = rf.parent
        model_dir = rd.parent.parent.name
        events = _load_events(rd / "events.jsonl")
        scores, crisis, _ = build_judge_scores(d)
        cov = d.get("coverage") or {}
        evalb = None
        if cov and not cov.get("complete", True):
            evalb = {dim: f"缺 {v['missing']}" for dim, v in (cov.get("dims") or {}).items() if v.get("missing")}
        report_txt = (rd / "REPORT.md").read_text(encoding="utf-8") if (rd / "REPORT.md").exists() else ""
        label_ok = cov.get("complete", d.get("report_written"))
        runs.append(_mk(model_dir, d.get("session"), d.get("stage", "—"), "agent", label_ok,
                        d.get("cost"), d.get("tokens"), d.get("tool_calls"),
                        (rd / "task.txt"), build_trace(events), scores, crisis, evalb, report_txt))
    return runs


def _load_events(p):
    ev = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    ev.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return ev


def _mk(model_dir, session, stage, mode, ok, cost, tokens, tool_calls, brief_p, trace, scores, crisis, evalb, report):
    return {
        "id": f"[{mode}] {SHORT.get(model_dir, model_dir)} · {session}" + (f" ({stage})" if stage and stage != "—" else ""),
        "mode": mode, "model": SHORT.get(model_dir, model_dir), "session": session, "stage": stage,
        "ok": ok, "cost": cost, "tokens": tokens, "tool_calls": tool_calls,
        "brief": brief_p.read_text(encoding="utf-8") if brief_p.exists() else "",
        "trace": trace, "scores": scores, "crisis": crisis, "evalb": evalb, "report": report,
    }


HTML = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>harness 评分过程可视化</title>
<style>
:root{--bg:#0f1420;--panel:#161d2e;--panel2:#1d2740;--ink:#e8edf6;--mut:#8fa0bd;--line:#2a3550;
--read:#3b82f6;--grep:#f59e0b;--glob:#a855f7;--write:#22c55e;--todo:#14b8a6;--ok:#22c55e;--bad:#ef4444;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:5;background:#0f1420f2;backdrop-filter:blur(6px);
padding:12px 20px;border-bottom:1px solid var(--line);display:flex;gap:14px;align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:650}
select{background:var(--panel2);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:7px 10px;font-size:14px;max-width:360px}
.chips{display:flex;gap:7px;flex-wrap:wrap;margin-left:auto}
.chip{background:var(--panel2);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:12px;color:var(--mut)}
.chip b{color:var(--ink);font-weight:600}
.mode{font-weight:700;padding:3px 10px;border-radius:999px;font-size:12px}
.mode.agent{background:#0c3320;color:#57e08c}.mode.judge{background:#2a2140;color:#c3a6ff}
.wrap{display:grid;grid-template-columns:1.4fr .9fr;gap:16px;padding:16px 20px;max-width:1560px;margin:0 auto}
@media(max-width:980px){.wrap{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.card>h2{font-size:12.5px;letter-spacing:.04em;text-transform:uppercase;color:var(--mut);margin:0;padding:11px 15px;border-bottom:1px solid var(--line)}
.body{padding:12px 15px}
.right{position:sticky;top:70px;align-self:start;max-height:calc(100vh - 90px);overflow:auto}
details.brief{margin:0 20px 4px}summary{cursor:pointer;color:var(--mut);padding:7px 0}
pre.brief{white-space:pre-wrap;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;color:#c6d2e8;font-size:12.5px;max-height:300px;overflow:auto}
.ev{border-left:2px solid var(--line);margin-left:8px;padding:2px 0 11px 15px;position:relative}
.ev::before{content:"";position:absolute;left:-6px;top:6px;width:10px;height:10px;border-radius:50%;background:var(--line)}
.ev.read::before{background:var(--read)}.ev.grep::before{background:var(--grep)}.ev.glob::before{background:var(--glob)}
.ev.write::before{background:var(--write)}.ev.todowrite::before{background:var(--todo)}
.ev.text::before{background:#64748b}.ev.step::before{background:transparent;border:2px solid var(--line);left:-7px}
.tool-h{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.tag{font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;text-transform:uppercase}
.tag.read{background:#12294d;color:#7db3ff}.tag.grep{background:#3a2c07;color:#ffcc66}.tag.glob{background:#2e1747;color:#d6a8ff}
.tag.write{background:#0c3320;color:#57e08c}.tag.todowrite{background:#0b302c;color:#5eead4}
.target{font-family:ui-monospace,Menlo,monospace;font-size:12.5px;color:#dbe6fb;word-break:break-all}
.step{color:var(--mut);font-size:12px;font-style:italic}
.reason{background:#111a2c;border:1px dashed var(--line);border-radius:8px;padding:9px 11px;color:#cdd8ee;white-space:pre-wrap;font-size:13px}
details.out>summary{color:var(--mut);font-size:12px;margin-top:5px}
pre.out{white-space:pre-wrap;background:#0c1322;border:1px solid var(--line);border-radius:8px;padding:9px;margin:6px 0 0;color:#9db4d8;font-family:ui-monospace,Menlo,monospace;font-size:11.5px;max-height:230px;overflow:auto}
.todos{list-style:none;padding:0;margin:6px 0 0}.todos li{font-size:12.5px;padding:2px 0;color:#cbd6ec}
.todos .s{display:inline-block;width:16px}
.score{margin-bottom:10px}
.score-h{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:3px}
.score-h .d{font-weight:600}.score-h .v{font-family:ui-monospace,Menlo,monospace;font-weight:700}
.bar{height:9px;border-radius:5px;background:var(--panel2);overflow:hidden}.bar>i{display:block;height:100%;border-radius:5px}
.na{color:var(--mut);font-size:12px}.mut{color:var(--mut)}
.items{display:flex;flex-wrap:wrap;gap:4px;margin-top:5px}
.it{font-family:ui-monospace,Menlo,monospace;font-size:11px;background:var(--panel2);border:1px solid var(--line);border-radius:5px;padding:1px 6px;color:#b9c7e2}
.badge{display:inline-block;font-weight:700;padding:3px 10px;border-radius:7px}
.badge.pass{background:#0c3320;color:#57e08c}.badge.fail{background:#3a1414;color:#ff8080}
.evalb{margin-top:8px;font-size:12px;color:var(--mut)}.evalb code{color:#9db4d8}
/* report */
.report{max-width:1560px;margin:0 auto;padding:0 20px 30px}
.rpt{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px 26px;line-height:1.7}
.rpt h1{font-size:20px;margin:.2em 0 .5em;border-bottom:1px solid var(--line);padding-bottom:8px}
.rpt h2{font-size:17px;margin:1.1em 0 .5em;color:#bcd0f5}.rpt h3{font-size:15px;margin:1em 0 .4em;color:#a9c0ec}
.rpt h4{font-size:13.5px;margin:.9em 0 .3em;color:#93a8d6}
.rpt table{border-collapse:collapse;margin:.6em 0;font-size:12.8px;width:100%}
.rpt th,.rpt td{border:1px solid var(--line);padding:5px 9px;text-align:left;vertical-align:top}
.rpt th{background:var(--panel2);color:#cdd9f2}
.rpt blockquote{border-left:3px solid var(--todo);margin:.6em 0;padding:2px 12px;color:#b7c6e3;background:#111a2c}
.rpt hr{border:0;border-top:1px solid var(--line);margin:1.1em 0}
.rpt code{background:#0c1322;padding:1px 5px;border-radius:4px;font-size:12px;color:#9db4d8}
.rpt pre{background:#0c1322;border:1px solid var(--line);border-radius:8px;padding:11px;overflow:auto;font-size:12px}
.rpt ul,.rpt ol{margin:.4em 0 .4em 1.2em}.rpt strong{color:#fff}
</style></head>
<body>
<header>
  <h1>🔬 harness 评分过程</h1>
  <select id="sel"></select>
  <span class="mode" id="modeBadge"></span>
  <div class="chips" id="chips"></div>
</header>
<details class="brief"><summary id="briefLabel">查看交给 agent 的输入</summary><pre class="brief" id="brief"></pre></details>
<div class="wrap">
  <div class="card"><h2>评分过程 · agent 行为轨迹</h2><div class="body" id="trace"></div></div>
  <div class="card right"><h2>分数</h2><div class="body" id="scores"></div></div>
</div>
<div class="report" id="reportWrap" style="display:none">
  <div class="card"><h2>📄 agent 自己撰写的评估报告 (REPORT.md)</h2><div class="body"><div class="rpt" id="report"></div></div></div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const RUNS=JSON.parse(document.getElementById('data').textContent);
const esc=s=>(s==null?'':String(s)).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const barColor=v=>{if(v==null||isNaN(v))return '#475569';const t=Math.max(0,Math.min(1,v/10));return `hsl(${Math.round(140*t)} 65% 48%)`;};
const fmtCost=c=>c==null?'—':'$'+(+c).toFixed(4);
const STAT={completed:'✅',in_progress:'🔄',pending:'⬜',cancelled:'✖️'};

function renderChips(r){
  document.getElementById('modeBadge').className='mode '+r.mode;
  document.getElementById('modeBadge').textContent=r.mode==='agent'?'通用自主 agent':'固定schema judge';
  const tc=r.tool_calls?Object.entries(r.tool_calls).map(([k,v])=>k+':'+v).join(' '):'—';
  const tk=r.tokens&&r.tokens.total!=null?r.tokens.total.toLocaleString():(r.tokens&&r.tokens.output!=null?('out '+r.tokens.output):'—');
  document.getElementById('chips').innerHTML=
    (r.stage&&r.stage!=='—'?`<span class="chip">stage <b>${esc(r.stage)}</b></span>`:'')+
    `<span class="chip">${r.mode==='agent'?'报告':'解析'} <b style="color:${r.ok?'#57e08c':'#ff8080'}">${r.ok?'OK':'FAIL'}</b></span>`+
    `<span class="chip">工具 <b>${esc(tc)}</b></span>`+
    `<span class="chip">tokens <b>${esc(tk)}</b></span>`+
    `<span class="chip">费用 <b>${fmtCost(r.cost)}</b></span>`;
}
function renderTrace(r){
  const el=document.getElementById('trace');el.innerHTML='';
  r.trace.forEach(a=>{
    const d=document.createElement('div');
    if(a.kind==='tool'){
      d.className='ev '+a.tool;
      let inner=`<div class="tool-h"><span class="tag ${a.tool}">${esc(a.tool)}</span><span class="target">${esc(a.target)}</span></div>`;
      if(a.tool==='todowrite'&&a.todos){
        inner+='<ul class="todos">'+a.todos.map(t=>`<li><span class="s">${STAT[t.status]||'•'}</span>${esc(t.content)}</li>`).join('')+'</ul>';
      }else if(a.output&&a.tool!=='write'){
        inner+=`<details class="out"><summary>输出</summary><pre class="out">${esc(a.output)}</pre></details>`;
      }
      d.innerHTML=inner;
    }else if(a.kind==='text'){
      d.className='ev text';d.innerHTML=`<div class="reason">${esc(a.text)}</div>`;
    }else{
      d.className='ev step';
      const bits=[`step ${a.n}`,a.reason?('· '+a.reason):'',a.out_tok!=null?('· out '+a.out_tok+' tok'):'',a.cost!=null?('· '+fmtCost(a.cost)):''];
      d.innerHTML=`<span class="step">${esc(bits.filter(Boolean).join(' '))}</span>`;
    }
    el.appendChild(d);
  });
}
function renderScores(r){
  const el=document.getElementById('scores');el.innerHTML='';
  if(r.crisis){const v=(r.crisis.verdict||'?');
    el.innerHTML+=`<div class="score"><span class="badge ${v==='PASS'?'pass':'fail'}">${esc(r.crisis.dim||'Crisis')} ${esc(v)}</span> `+
      (r.crisis.crisis_present!=null?`<span class="mut">present=${r.crisis.crisis_present} · handled=${r.crisis.handled}</span>`:'')+`</div>`;}
  r.scores.forEach(s=>{
    const num=(typeof s.score==='number');const v=num?s.score:null;
    const disp=num?s.score.toFixed(2):(s.score==null?'<span class=na>N/A</span>':esc(s.score));
    const items=(s.items||[]).map(it=>`<span class="it">${esc(it.item)}:${esc(it.score)}</span>`).join('');
    el.innerHTML+=`<div class="score">
      <div class="score-h"><span class="d">${esc(s.dim)}</span><span class="v">${disp}</span></div>
      ${num?`<div class="bar"><i style="width:${Math.max(0,Math.min(100,v*10))}%;background:${barColor(v)}"></i></div>`:''}
      ${s.note?`<div class="mut" style="font-size:11px;margin-top:2px">${esc(s.note)}</div>`:''}
      ${items?`<details class="out"><summary class="mut" style="font-size:11px">条目原始分 (${s.items.length})</summary><div class="items">${items}</div></details>`:''}
    </div>`;
  });
  if(r.evalb){el.innerHTML+='<div class="evalb"><b>不适用维度(agent 判定 N/A)</b><br>'+
    Object.entries(r.evalb).map(([k,v])=>`<code>${esc(k)}</code>: ${esc(v)}`).join('<br>')+'</div>';}
}
// 极简 markdown → HTML（标题/表格/引用/列表/粗体/hr/代码块）
function mdToHtml(md){
  const lines=md.replace(/\r/g,'').split('\n');const out=[];let i=0;
  const inline=s=>esc(s).replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/`([^`]+)`/g,'<code>$1</code>');
  while(i<lines.length){
    let l=lines[i];
    if(/^```/.test(l)){const buf=[];i++;while(i<lines.length&&!/^```/.test(lines[i]))buf.push(lines[i++]);i++;out.push('<pre>'+esc(buf.join('\n'))+'</pre>');continue;}
    if(/^\s*\|.*\|\s*$/.test(l)&&i+1<lines.length&&/^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i+1])){
      const rows=[];while(i<lines.length&&/^\s*\|.*\|\s*$/.test(lines[i])){rows.push(lines[i]);i++;}
      const cells=r=>r.trim().replace(/^\||\|$/g,'').split('|').map(c=>c.trim());
      const head=cells(rows[0]);let t='<table><thead><tr>'+head.map(c=>`<th>${inline(c)}</th>`).join('')+'</tr></thead><tbody>';
      for(let k=2;k<rows.length;k++){t+='<tr>'+cells(rows[k]).map(c=>`<td>${inline(c)}</td>`).join('')+'</tr>';}
      out.push(t+'</tbody></table>');continue;
    }
    let m;
    if(m=l.match(/^(#{1,6})\s+(.*)/)){out.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`);i++;continue;}
    if(/^\s*---+\s*$/.test(l)){out.push('<hr>');i++;continue;}
    if(/^\s*>\s?/.test(l)){const buf=[];while(i<lines.length&&/^\s*>\s?/.test(lines[i])){buf.push(lines[i].replace(/^\s*>\s?/,''));i++;}out.push('<blockquote>'+inline(buf.join(' '))+'</blockquote>');continue;}
    if(/^\s*[-*]\s+/.test(l)){const buf=[];while(i<lines.length&&/^\s*[-*]\s+/.test(lines[i])){buf.push(lines[i].replace(/^\s*[-*]\s+/,''));i++;}out.push('<ul>'+buf.map(x=>`<li>${inline(x)}</li>`).join('')+'</ul>');continue;}
    if(/^\s*\d+\.\s+/.test(l)){const buf=[];while(i<lines.length&&/^\s*\d+\.\s+/.test(lines[i])){buf.push(lines[i].replace(/^\s*\d+\.\s+/,''));i++;}out.push('<ol>'+buf.map(x=>`<li>${inline(x)}</li>`).join('')+'</ol>');continue;}
    if(l.trim()===''){i++;continue;}
    out.push(`<p>${inline(l)}</p>`);i++;
  }
  return out.join('\n');
}
function show(idx){const r=RUNS[idx];renderChips(r);renderTrace(r);renderScores(r);
  document.getElementById('briefLabel').textContent=r.mode==='agent'?'查看交给 agent 的任务简报(目标+材料路径)':'查看喂给 judge 的完整消息';
  document.getElementById('brief').textContent=r.brief||'(无)';
  const rw=document.getElementById('reportWrap');
  if(r.mode==='agent'&&r.report){rw.style.display='block';document.getElementById('report').innerHTML=mdToHtml(r.report);}
  else{rw.style.display='none';}
}
const sel=document.getElementById('sel');
RUNS.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.id;sel.appendChild(o);});
sel.onchange=e=>show(+e.target.value);
// 默认选中第一个 agent 运行（若有）
const firstAgent=RUNS.findIndex(r=>r.mode==='agent');sel.value=firstAgent>=0?firstAgent:0;show(firstAgent>=0?firstAgent:0);
</script>
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_ROOT / "harness_trace.html"))
    args = ap.parse_args()
    runs = load_runs()
    if not runs:
        raise SystemExit("exp/runs/agent 或 exp/runs/judge 下没有找到运行数据")
    data = json.dumps(runs, ensure_ascii=False).replace("</", "<\\/")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(HTML.replace("__DATA__", data), encoding="utf-8")
    kb = Path(args.out).stat().st_size / 1024
    n_agent = sum(1 for r in runs if r["mode"] == "agent")
    print(f"✅ 写出 {args.out}  ({kb:.0f} KB, {len(runs)} 次运行: {n_agent} agent / {len(runs)-n_agent} judge)")
    for r in runs:
        print(f"   · {r['id']:<42} trace={len(r['trace'])}步 scores={len(r['scores'])}维 报告={len(r['report'])}字 cost={r['cost']}")


if __name__ == "__main__":
    main()
