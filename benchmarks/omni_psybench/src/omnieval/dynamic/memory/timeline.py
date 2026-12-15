"""疗程固定事件时间线（改动二）。

由画像背景 + seed 一次性生成整个疗程 session 间隔的生活事件（好坏参半），落盘
``timeline.json`` 后**永不改变**——来访者的感受与应对不影响事件走向，只影响
心理反应。重跑/续跑读同一份文件，保证可追溯与可复现。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..aux_llm import AuxLLM
from ..profiles.profile_spec import ProfileSpec

_SYSTEM = (
    "你是心理咨询研究中的生活事件设计者。给定来访者背景，为其两次咨询之间的"
    "生活设计固定事件。要求：好坏参半（正负事件大致均衡）、贴合人物处境、"
    "具体可感（谁/何事/程度），单条 ≤50 字。只输出 JSON："
    '{"gaps": [{"after_session": <int>, "events": ['
    '{"desc": "...", "valence": "positive|negative|neutral"}]}]}。'
    "事件是客观发生的外部事实，不包含人物的感受或应对。"
)

# LLM 不可用/解析失败时的兜底事件库（按 profile hash 轮转，保证确定性）。
_FALLBACK_EVENTS = [
    {"desc": "孩子学校组织了亲子活动，老师当面表扬了孩子", "valence": "positive"},
    {"desc": "家里老人身体不适，需要额外照顾几天", "valence": "negative"},
    {"desc": "配偶工作安排有变，回家时间比原计划推迟", "valence": "negative"},
    {"desc": "邻居/同事主动帮了一个小忙，缓解了一次接送冲突", "valence": "positive"},
    {"desc": "单位调整排班，本月收入比预期略多", "valence": "positive"},
    {"desc": "孩子夜里发了一次低烧，第二天恢复", "valence": "negative"},
]


def _fallback_timeline(profile_id: str, n_sessions: int,
                       events_per_gap: int) -> Dict[str, Any]:
    h = int(hashlib.sha256(profile_id.encode("utf-8")).hexdigest(), 16)
    gaps = []
    k = h % len(_FALLBACK_EVENTS)
    for s in range(1, n_sessions):
        events = []
        for _ in range(events_per_gap):
            events.append(dict(_FALLBACK_EVENTS[k % len(_FALLBACK_EVENTS)]))
            k += 1
        gaps.append({"after_session": s, "events": events})
    return {"gaps": gaps, "source": "fallback"}


def _background_digest(profile: ProfileSpec, max_chars: int = 1200) -> str:
    info = profile.client_info or {}
    parts = []
    traits = info.get("static_traits") or {}
    if isinstance(traits, dict):
        parts.append("，".join(f"{k}:{v}" for k, v in traits.items()
                               if isinstance(v, str)))
    for key in ("main_problem", "family_status", "growth_experiences"):
        v = info.get(key)
        if v:
            parts.append(str(v))
    return "；".join(parts)[:max_chars]


async def load_or_generate_timeline(
    aux: Optional[AuxLLM],
    profile: ProfileSpec,
    n_sessions: int,
    *,
    events_per_gap: int = 2,
    seed: int = 0,
    path: Path,
) -> Dict[str, Any]:
    """Load ``path`` if present（固定不变）; otherwise generate once and save."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    timeline: Optional[Dict[str, Any]] = None
    if aux is not None and n_sessions > 1:
        user = (
            f"来访者背景：{_background_digest(profile)}\n"
            f"疗程共 {n_sessions} 次会谈，请为每个间隔（after_session=1.."
            f"{n_sessions - 1}）各设计 {events_per_gap} 件事件。随机种子 {seed}。"
        )
        try:
            d = await aux.chat_json(_SYSTEM, user)
        except Exception:
            d = None
        if d and isinstance(d.get("gaps"), list) and d["gaps"]:
            gaps = []
            for g in d["gaps"]:
                events = [
                    {"desc": str(e.get("desc") or "")[:80],
                     "valence": str(e.get("valence") or "neutral")}
                    for e in (g.get("events") or []) if e.get("desc")
                ]
                if events:
                    gaps.append({"after_session": int(g.get("after_session") or 0),
                                 "events": events})
            if gaps:
                timeline = {"gaps": gaps, "source": "llm", "seed": seed}
    if timeline is None:
        timeline = _fallback_timeline(profile.profile_id, n_sessions, events_per_gap)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return timeline


def events_after(timeline: Dict[str, Any], session_number: int) -> List[Dict[str, Any]]:
    """Events that happened in the gap right after ``session_number``."""
    for g in timeline.get("gaps") or []:
        if int(g.get("after_session") or 0) == session_number:
            return list(g.get("events") or [])
    return []
