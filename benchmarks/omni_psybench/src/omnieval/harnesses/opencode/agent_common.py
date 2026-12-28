"""harness 各脚本共用工具：opencode 运行+事件解析、JSON 抽取、来访者定位、模型名映射、带缓存读 JSON。"""
from __future__ import annotations

import functools
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from omnieval.paths import project_root, asset_path

PROJECT_DIR = project_root()

DATA_ROOT = PROJECT_DIR / "dataset"

# OpenRouter 模型目录名(slug) → 展示短名
MODEL_SHORT: Dict[str, str] = {
    "google_gemini-3-flash-preview": "gemini-3-flash",
    "anthropic_claude-sonnet-5": "claude-sonnet-5",
    "openai_gpt-5.4-mini": "gpt-5.4-mini",
    "deepseek_deepseek-v4-pro": "deepseek-v4-pro",
    "anthropic_claude-fable-5": "claude-fable-5",
}


def _run_oc_once(agent: str, message: str, model: str, run_dir: Path, timeout: float,
                 files: Optional[List[str]] = None) -> Dict[str, Any]:
    model_ref = model if model.startswith("openrouter/") else f"openrouter/{model}"
    from .launcher import command

    cmd = ["run", "--model", model_ref, "--agent", agent,
           "--format", "json", "--dir", str(Path(run_dir).resolve())]
    for f in (files or []):  # 多模态附件（如整段录音）：走 opencode 的 --file（本地已 patch 为按真 mime 内联）
        cmd += ["--file", str(f)]
    cmd, env = command("agent", cmd)
    proc = subprocess.run(cmd, env=env, input=message, capture_output=True, text=True, timeout=timeout)

    events: List[Dict[str, Any]] = []
    text_by_msg: Dict[str, List[str]] = {}
    order: List[str] = []
    tools: Counter = Counter()
    tokens: Optional[Dict[str, Any]] = None
    cost: Optional[float] = None
    provider_error: Optional[str] = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        events.append(ev)
        etype = ev.get("type")
        part = ev.get("part", {}) if isinstance(ev.get("part"), dict) else {}
        if etype == "text":
            mid = part.get("messageID", "?")
            if mid not in text_by_msg:
                text_by_msg[mid] = []
                order.append(mid)
            text_by_msg[mid].append(part.get("text", ""))
        elif etype == "tool_use":
            if part.get("tool"):
                tools[part["tool"]] += 1
        elif etype == "step_finish":
            tokens = part.get("tokens", tokens)
            cost = part.get("cost", cost)
        elif etype == "error" or ev.get("error"):
            provider_error = str(ev.get("error"))[:300]
    return {
        "events": events,
        "final_text": "".join(text_by_msg[order[-1]]).strip() if order else "",
        "tool_calls": dict(tools),
        "tokens": tokens,
        "cost": cost,
        "rc": proc.returncode,
        "stderr": proc.stderr[-2000:],
        "provider_error": provider_error,
    }


def run_oc(agent: str, message: str, model: str, run_dir: Path, timeout: float = 900.0,
           retries: int = 2, files: Optional[List[str]] = None) -> Dict[str, Any]:
    """跑一个 opencode agent（经 bin/oc），解析 --format json 事件流。

    返回 {events, final_text, tool_calls, tokens, cost, rc, stderr, provider_error, attempts}。
    provider 侧报错(如 OpenRouter 400/5xx)或非零退出会自动重试至多 retries 次(指数退避)。
    final_text = 最后一条 assistant 消息（按 messageID 归并）。
    files：多模态附件路径（如整段录音），经 --file 挂到消息上（audio+text 的 agent 模式）。
    """
    res: Dict[str, Any] = {}
    for attempt in range(retries + 1):
        try:
            res = _run_oc_once(agent, message, model, run_dir, timeout, files=files)
        except subprocess.TimeoutExpired:
            res = {"events": [], "final_text": "", "tool_calls": {}, "tokens": None,
                   "cost": None, "rc": 124, "stderr": f"timeout after {timeout}s", "provider_error": "timeout"}
        res["attempts"] = attempt + 1
        failed = res["rc"] != 0 or res["provider_error"] is not None
        if not failed or attempt == retries:
            return res
        time.sleep(3 * (attempt + 1))  # 3s, 6s 退避
    return res


def extract_json(text: str, *, last: bool = False) -> Optional[Dict[str, Any]]:
    """从模型输出里抽 JSON 对象。

    last=False：取首个 ``{`` 到末个 ``}``（复用 omnieval.jsonutil 口径）。
    last=True ：取最后一个 ```json``` 代码块（用于报告结尾的分数块）。
    """
    if not text:
        return None
    if last:
        for block in reversed(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)):
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                continue
        return None
    from omnieval.jsonutil import extract_json_object
    try:
        obj = json.loads(extract_json_object(text))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def resolve_visitor(spec: str) -> Path:
    """在 dataset/ 下按子串定位唯一来访者目录。"""
    matches = [d for d in DATA_ROOT.iterdir() if d.is_dir() and spec in d.name]
    if not matches:
        avail = [d.name for d in DATA_ROOT.iterdir() if d.is_dir()]
        raise SystemExit(f"找不到来访者目录含 '{spec}'，候选: {avail}")
    if len(matches) > 1:
        raise SystemExit(f"'{spec}' 匹配到多个: {[d.name for d in matches]}，请更精确")
    return matches[0]


# —— 每个 session 应覆盖的维度与逐条目清单（单一真源；与 17 点金标口径一致）——
_TES_KEYS = ["concern", "understanding_feelings", "expressiveness", "resonate_capture", "warmth",
             "understanding_cognitive_framework", "attuned_inner_world", "acceptance_of_feelings", "responsiveness"]
_CTRS_KEYS = ["collaboration", "guided_discovery", "strategy", "focus", "understanding", "interpersonal_effectiveness"]

STAGE_DIMS = {
    "S1": ["WAI", "Ethics", "TES", "CCC_R", "Client_Coop", "PANAS", "HAM_D", "HAM_A"],
    "S2": ["WAI", "Ethics", "TES", "CTRS", "CCC_R", "Client_Coop", "PANAS", "HAM_D", "HAM_A"],
}


def item_keys(dim: str) -> List[str]:
    """某维度应覆盖的全部条目键（原始量表口径）。"""
    from omnieval.evaluation.metrics.registry import PANAS_POSITIVE, PANAS_NEGATIVE
    if dim == "TES":
        return list(_TES_KEYS)
    if dim == "CTRS":
        return list(_CTRS_KEYS)
    if dim == "PANAS":
        return list(PANAS_POSITIVE) + list(PANAS_NEGATIVE)
    if dim == "Client_Coop":
        return ["1", "2"]
    counts = {"WAI": 12, "Ethics": 15, "CCC_R": 23, "CCC_RS": 14, "HAM_D": 17, "HAM_A": 14}
    if dim in counts:
        return [str(i) for i in range(1, counts[dim] + 1)]
    if dim in ("Goal_Formulation", "Goal_Attainment"):
        return ["goal"]
    return []


SCALE_LABEL = {"WAI": "1-5", "Ethics": "1-5", "TES": "1-7", "CTRS": "0-6", "CCC_R": "0-4(-1=拒评/NA)",
               "PANAS": "1-5", "HAM_D": "0-4", "HAM_A": "0-4", "Client_Coop": "0-10"}


def required_manifest(stage: str) -> Dict[str, List[str]]:
    return {d: item_keys(d) for d in STAGE_DIMS.get(stage, STAGE_DIMS["S1"])}


def format_manifest(stage: str) -> str:
    """人类可读的"必须覆盖"清单，用于喂给 agent / extractor。"""
    lines = []
    for d, keys in required_manifest(stage).items():
        lines.append(f"- `{d}`（量表 {SCALE_LABEL.get(d,'?')}，共 {len(keys)} 项）：{', '.join(keys)}")
    return "\n".join(lines)


def check_coverage(raw: Optional[Dict[str, Any]], stage: str) -> Dict[str, Any]:
    """核对 scores.json 是否每个应评条目都在（拒评=score 为 null 也算"在"，只要键出现）。

    返回 {complete, dims:{dim:{need,have,missing:[...]}}, missing_total}。
    """
    metrics = (raw or {}).get("metrics", {}) if isinstance(raw, dict) else {}
    out: Dict[str, Any] = {"dims": {}, "missing_total": 0}
    for dim, need_keys in required_manifest(stage).items():
        have = set()
        for it in (metrics.get(dim, {}) or {}).get("items", []) if isinstance(metrics.get(dim), dict) else []:
            if isinstance(it, dict) and "item" in it:
                have.add(str(it["item"]))
        missing = [k for k in need_keys if k not in have]
        out["dims"][dim] = {"need": len(need_keys), "have": len(need_keys) - len(missing), "missing": missing}
        out["missing_total"] += len(missing)
    out["complete"] = out["missing_total"] == 0
    return out


def normalize_preview(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """把 judge-schema 的 {metrics:{DIM:{items:[{item,score}]}}, Crisis} 逐维度归一化到 0-10。

    复用 omnieval.evaluation.normalize（与 pipeline/judge 同口径），保证可比。
    """
    from omnieval.evaluation.metrics.registry import METRICS
    from omnieval.evaluation.normalize import normalize_metric
    stage = parsed.get("session_stage", "S1")
    out: Dict[str, Any] = {}
    for name, payload in (parsed.get("metrics") or {}).items():
        if name == "Crisis":
            out["Crisis"] = payload
            continue
        if name not in METRICS:
            continue
        items = payload.get("items", []) if isinstance(payload, dict) else []
        try:
            score, detail = normalize_metric(METRICS[name], items, stage)
            out[name] = {"normalized_0_10": None if score is None else round(score, 3), **detail}
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": str(e)}
    return out


@functools.lru_cache(maxsize=None)
def load_json(path: str) -> Optional[Dict[str, Any]]:
    """带缓存读 JSON（同一路径只解析一次）；不存在返回 None。"""
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
