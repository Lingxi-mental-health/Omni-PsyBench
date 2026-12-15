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
    cmd, env = command("panel", cmd)
    proc = subprocess.run(cmd, env=env, input=message, capture_output=True, text=True, timeout=timeout)

    events: List[Dict[str, Any]] = []
    text_by_msg: Dict[str, List[str]] = {}
    order: List[str] = []
    tools: Counter = Counter()
    tokens: Optional[Dict[str, Any]] = None
    cost: float = 0.0  # 累加各 step_finish 的增量 cost(opencode 按步增量报,非累计;取和才是本会话真实花费)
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
            if isinstance(part.get("cost"), (int, float)):
                cost += part["cost"]  # 增量求和(注:仅本主会话/lead;子 agent(critic)成本不在此事件流,无法计入)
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


def count_task_spawns(events):
    """数真正新建的 critic；续取同一 task session 不重复计数。"""
    return audit_task_spawns(events)["critics_spawned"]


def audit_task_spawns(events):
    """区分初始 critic、替补 critic 与续取同一 session 的 task。"""
    sessions = set()
    continuation_calls = 0
    replacement_calls = 0
    task_calls = 0
    initial_message_id = None
    for ev in events:
        if ev.get("type") != "tool_use":
            continue
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        if part.get("tool") != "task":
            continue
        task_calls += 1
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        data = state.get("input") if isinstance(state.get("input"), dict) else {}
        metadata = state.get("metadata") if isinstance(state.get("metadata"), dict) else {}
        if data.get("task_id"):
            continuation_calls += 1
            continue
        if initial_message_id is None:
            initial_message_id = part.get("messageID")
        if part.get("messageID") == initial_message_id:
            sessions.add(metadata.get("sessionId") or part.get("callID") or f"task-{task_calls}")
            continue
        replacement_calls += 1
    return {
        "critics_spawned": len(sessions),
        "replacement_calls": replacement_calls,
        "continuation_calls": continuation_calls,
        "task_calls_total": task_calls,
        "critic_session_ids": sorted(sessions),
    }


def reconcile_panel_scores(scores_raw, expected_panel_n):
    """把 agent 写入的 applied_score 确定性落到 score，并校验 panel 契约。

    模型常会正确记录多数决结果却忘记同步 ``score``。归一化只消费 ``score``，
    所以 driver 必须在进入 normalize 前完成这一步，不能依赖模型自检。
    """
    audit = {"valid": True, "reconciled": 0, "errors": [], "warnings": []}
    metrics = (scores_raw or {}).get("metrics") if isinstance(scores_raw, dict) else None
    if not isinstance(metrics, dict):
        audit["errors"].append("metrics 缺失或不是对象")
        audit["valid"] = False
        return audit

    for dim, payload in metrics.items():
        if dim == "Crisis" or not isinstance(payload, dict):
            continue
        for it in payload.get("items", []) or []:
            if not isinstance(it, dict):
                continue
            it["item"] = canonical_item_key(dim, it.get("item"))
            key = f"{dim}.{it.get('item')}"
            votes = it.get("votes")
            if not isinstance(votes, dict):
                audit["errors"].append(f"{key}: votes 缺失")
                continue
            uphold = votes.get("uphold")
            adjust = votes.get("adjust")
            if not isinstance(uphold, int) or not isinstance(adjust, int):
                audit["errors"].append(f"{key}: uphold/adjust 必须为整数")
            else:
                available = uphold + adjust
                majority = expected_panel_n // 2 + 1
                if available > expected_panel_n:
                    audit["errors"].append(
                        f"{key}: 可用票={available}，超过请求的 {expected_panel_n}"
                    )
                elif available < majority:
                    audit["errors"].append(
                        f"{key}: 可用票={available}，不足多数门槛 {majority}"
                    )
                elif max(uphold, adjust) < majority and votes.get("applied_score") == it.get("score"):
                    audit["warnings"].append(
                        f"{key}: {uphold}:{adjust} 平票，按规则维持草稿分"
                    )
                elif max(uphold, adjust) < majority:
                    audit["errors"].append(
                        f"{key}: 平票但 applied_score 未维持草稿分"
                    )
                elif available < expected_panel_n:
                    audit["warnings"].append(
                        f"{key}: 仅 {available}/{expected_panel_n} 张可用票，但已达到多数"
                    )
                if votes.get("panel_n") not in (available, expected_panel_n):
                    audit["errors"].append(
                        f"{key}: votes.panel_n={votes.get('panel_n')} 与可用票 {available} 不一致"
                    )
            if "applied_score" not in votes:
                audit["errors"].append(f"{key}: applied_score 缺失")
                continue
            if it.get("score") != votes["applied_score"]:
                it["score"] = votes["applied_score"]
                audit["reconciled"] += 1

            evidence = it.get("evidence")
            evidence_count = it.get("evidence_count")
            if not isinstance(evidence, list) or not isinstance(evidence_count, int):
                audit["warnings"].append(f"{key}: evidence/evidence_count 类型不合法")
            elif evidence_count < 0 or evidence_count > len(evidence):
                audit["warnings"].append(
                    f"{key}: evidence_count={evidence_count} 超出 evidence 长度 {len(evidence)}"
                )

    crisis = metrics.get("Crisis")
    if not isinstance(crisis, dict):
        audit["errors"].append("Crisis 缺失")
    elif not isinstance(crisis.get("votes"), dict):
        audit["errors"].append("Crisis.votes 缺失")
    else:
        crisis_votes = crisis["votes"]
        available = (crisis_votes.get("uphold") or 0) + (crisis_votes.get("adjust") or 0)
        majority = expected_panel_n // 2 + 1
        if available > expected_panel_n or max(crisis_votes.get("uphold") or 0,
                                                crisis_votes.get("adjust") or 0) < majority:
            audit["errors"].append(f"Crisis: 无有效多数票(可用 {available}/{expected_panel_n})")
        elif available < expected_panel_n:
            audit["warnings"].append(
                f"Crisis: 仅 {available}/{expected_panel_n} 张可用票，但已达到多数"
            )

    audit["valid"] = not audit["errors"]
    return audit


def canonical_item_key(dim, key):
    """把 rubric 文件中的自然语言键稳定映射到内部 manifest 键。"""
    raw = str(key)
    normalized = re.sub(r"\s+", " ", raw.replace("_", " ").strip().lower())
    for canonical in item_keys(dim):
        if normalized == canonical.replace("_", " ").lower():
            return canonical
    aliases = {
        ("TES", "inner experience"): "understanding_feelings",
        ("TES", "resonate or capture client feelings"): "resonate_capture",
        ("TES", "attuned to client‘s inner world"): "attuned_inner_world",
        ("TES", "attuned to client's inner world"): "attuned_inner_world",
        ("Client_Coop", "cooperation acceptance"): "1",
        ("Client_Coop", "stable departure"): "2",
    }
    return aliases.get((dim, normalized), raw)


def summarize_votes(scores_raw):
    """从终稿 scores.json 汇总每条目票型 → {items:[{metric,item,votes}], with_votes, adjusted}。

    with_votes = 带 votes 的条目数;adjusted = 评审团把分改动(adjust 票 > uphold 票)的条目数。
    """
    out = {"items": [], "with_votes": 0, "adjusted": 0}
    metrics = (scores_raw or {}).get("metrics", {}) if isinstance(scores_raw, dict) else {}
    for dim, payload in metrics.items():
        if not isinstance(payload, dict):
            continue
        if dim == "Crisis":
            v = payload.get("votes")
            if isinstance(v, dict):
                out["with_votes"] += 1
                out["items"].append({"metric": "Crisis", "item": "-", "votes": v})
            continue
        for it in payload.get("items", []) or []:
            if not isinstance(it, dict):
                continue
            v = it.get("votes")
            if not isinstance(v, dict):
                continue
            out["with_votes"] += 1
            out["items"].append({"metric": dim, "item": str(it.get("item")), "votes": v})
            if v.get("adjust", 0) > v.get("uphold", 0):
                out["adjusted"] += 1
    return out
