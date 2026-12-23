"""数据集发现、转录解析与角色归一化。

关键约束：record_anonymized.txt 的「咨询师/来访者」标签在不同来访者间不可信
（小鸡 session_01 标签颠倒，明雨 session_01 正确）。因此本模块**不信任标签**，
而是通过咨询师开场脚本启发式 + LLM 兜底，重新判定哪一路说话人是咨询师。
"""

from __future__ import annotations

import re
import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omnieval.jsonutil import call_json

# 逐行解析：仅接受已知说话人标签，避免把正文中的冒号误判为标签
_TURN_RE = re.compile(r"^\s*(说话人[A-Za-z0-9]+|咨询师|来访者|客户|访客)\s*[:：]\s*(.*)$")

_VISITOR_RE = re.compile(r"^visitor-([^_]+)_(.+)$")
_SESSION_RE = re.compile(r"session[_-]?(\d+)", re.IGNORECASE)

# 咨询师开场/程序性脚本标志（强判据）
COUNSELOR_MARKERS = [
    "阁楼的咨询师",
    "我是咨询师",
    "为你保密",
    "泄露你的隐私",
    "专业的督导",
    "认知行为疗法和存在人本疗法",
    "知情同意",
    "首次咨询",
]

ROLE_COUNSELOR = "counselor"
ROLE_CLIENT = "client"
_ROLE_LABEL = {ROLE_COUNSELOR: "咨询师", ROLE_CLIENT: "来访者"}


@dataclass
class Session:
    visitor_key: str          # 目录名，如 visitor-..._小鸡
    visitor_id: str
    visitor_name: str
    session_index: int
    directory: Path
    transcript_path: Path
    audio_path: Optional[Path]
    raw_text: str
    turns: List[Tuple[str, str]] = field(default_factory=list)  # [(原始标签, 内容)]
    declared_roles: Optional[Dict[str, str]] = None  # Hash-bound C4 input, otherwise legacy inference.

    @property
    def session_name(self) -> str:
        return f"session_{self.session_index:02d}"


def parse_turns(text: str) -> List[Tuple[str, str]]:
    """把转录逐行解析为 [(标签, 内容)]；无标签行并入上一轮。"""
    turns: List[Tuple[str, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _TURN_RE.match(line)
        if m:
            turns.append((m.group(1), m.group(2).strip()))
        elif turns:  # 续行
            prev_label, prev_text = turns[-1]
            turns[-1] = (prev_label, (prev_text + " " + line.strip()).strip())
    return turns


def distinct_speakers(turns: List[Tuple[str, str]]) -> List[str]:
    seen: List[str] = []
    for label, _ in turns:
        if label not in seen:
            seen.append(label)
    return seen


def _marker_scores(turns: List[Tuple[str, str]], speakers: List[str], head: int = 80) -> Dict[str, int]:
    scores = {s: 0 for s in speakers}
    for label, content in turns[:head]:
        if label not in scores:
            continue
        scores[label] += sum(content.count(mk) for mk in COUNSELOR_MARKERS)
    return scores


async def _llm_pick_counselor(
    client: Any,
    turns: List[Tuple[str, str]],
    speakers: List[str],
    head: int = 24,
) -> Optional[str]:
    """LLM 兜底：用中性代号展示开头节选，判定哪一路是咨询师。返回原始标签或 None。"""
    if client is None or len(speakers) < 2:
        return None
    alias = {speakers[0]: "甲", speakers[1]: "乙"}
    lines = []
    for label, content in turns[:head]:
        if label in alias:
            lines.append(f"说话人{alias[label]}: {content}")
    snippet = "\n".join(lines)
    prompt = (
        "下面是一段心理咨询对话的开头节选，有两位说话人：说话人甲 与 说话人乙。\n"
        "请判断哪一位是【咨询师】（另一位是来访者）。咨询师通常会自我介绍、说明保密与督导、"
        "引导议程、提出探索性问题。\n"
        '只输出 JSON：{"counselor": "甲"} 或 {"counselor": "乙"}，不要任何多余文本。\n\n'
        f"[对话节选]\n{snippet}"
    )
    try:
        obj, _ = await call_json(client, [{"role": "user", "content": prompt}])
    except Exception:
        return None
    pick = str(obj.get("counselor", "")).strip()
    rev = {v: k for k, v in alias.items()}
    return rev.get(pick)


async def resolve_roles(
    turns: List[Tuple[str, str]],
    client: Any = None,
    *,
    declared_roles: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, str], str]:
    """判定每个原始说话人标签的角色。返回 (标签->角色, 判定方法)。

    优先用咨询师开场脚本启发式；不确定时用 LLM 兜底；再不行退化为
    「话最多者=咨询师」（首次咨询咨询师发言占比高）。
    """
    speakers = distinct_speakers(turns)
    if declared_roles is not None:
        if (not speakers or not isinstance(declared_roles, dict) or not declared_roles or not set(speakers) <= set(declared_roles)
                or any(role not in {ROLE_CLIENT, ROLE_COUNSELOR} for role in declared_roles.values())):
            raise ValueError("Invalid explicit public transcript role mapping")
        return dict(declared_roles), "public_contract"
    if not speakers:
        return {}, "empty"
    if len(speakers) == 1:
        return {speakers[0]: ROLE_CLIENT}, "single_speaker"

    # 只取前两个主要说话人（数据集恒为 2 路）
    speakers = speakers[:2]

    scores = _marker_scores(turns, speakers)
    ranked = sorted(speakers, key=lambda s: scores[s], reverse=True)
    if scores[ranked[0]] > 0 and scores[ranked[0]] != scores[ranked[1]]:
        counselor = ranked[0]
        method = "heuristic_markers"
    else:
        counselor = await _llm_pick_counselor(client, turns, speakers)
        method = "llm_fallback"
        if counselor is None:  # 最终退化：发言字数最多者判为咨询师
            char_counts = {s: 0 for s in speakers}
            for label, content in turns:
                if label in char_counts:
                    char_counts[label] += len(content)
            counselor = max(speakers, key=lambda s: char_counts[s])
            method = "verbosity_fallback"

    role_map = {s: (ROLE_COUNSELOR if s == counselor else ROLE_CLIENT) for s in speakers}
    return role_map, method


def build_diag(turns: List[Tuple[str, str]], role_map: Dict[str, str]) -> str:
    """按归一化角色渲染对话文本，供 {{diag}} 使用。未知标签跳过。"""
    lines = []
    for label, content in turns:
        role = role_map.get(label)
        if role is None:
            continue
        lines.append(f"{_ROLE_LABEL[role]}: {content}")
    return "\n".join(lines)


def build_diag_with_ids(
    turns: List[Tuple[str, str]],
    role_map: Dict[str, str],
) -> Tuple[str, Dict[int, Dict[str, str]]]:
    """给每一轮编号 [msg_id: N] 后渲染对话，并返回 msg_id→{role,text} 映射，供评分溯源。"""
    lines: List[str] = []
    id_map: Dict[int, Dict[str, str]] = {}
    mid = 0
    for label, content in turns:
        role = role_map.get(label)
        if role is None:
            continue
        mid += 1
        role_label = _ROLE_LABEL[role]
        lines.append(f"[msg_id: {mid}] {role_label}: {content}")
        id_map[mid] = {"role": role_label, "text": content}
    return "\n".join(lines), id_map


def resolve_evidence(
    msg_ids: Any,
    id_map: Dict[int, Dict[str, str]],
) -> List[Dict[str, Any]]:
    """把模型给出的 evidence_msg_ids 解析回对话原文；未知编号保留并标注。"""
    out: List[Dict[str, Any]] = []
    if not isinstance(msg_ids, (list, tuple)):
        return out
    for raw in msg_ids:
        try:
            key = int(raw)
        except (TypeError, ValueError):
            continue
        turn = id_map.get(key)
        if turn:
            out.append({"msg_id": key, "role": turn["role"], "text": turn["text"]})
        else:
            out.append({"msg_id": key, "role": None, "text": None, "note": "未在对话中找到该编号"})
    return out


def _parse_visitor(dir_name: str) -> Tuple[str, str]:
    m = _VISITOR_RE.match(dir_name)
    if m:
        return m.group(1), m.group(2)
    return dir_name, dir_name


def _session_index(dir_name: str) -> Optional[int]:
    m = _SESSION_RE.search(dir_name)
    return int(m.group(1)) if m else None


def discover_visitors(
    data_root: Path,
    transcript_filename: str = "record_anonymized.txt",
    audio_filename: str = "record.mp3",
) -> Dict[str, List[Session]]:
    """扫描 data_root/visitor-*/session_*/，返回 {visitor_key: [Session,...]}（按 session 序）。"""
    data_root = Path(data_root)
    visitors: Dict[str, List[Session]] = {}
    if not data_root.exists():
        raise FileNotFoundError(f"数据根目录不存在: {data_root}")

    declared = {}
    for sidecar in sorted((data_root / "_provenance").glob("*.json")):
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != "counselor.mapping/v1" or metadata.get("benchmark") != "OmniPsychoEval":
            continue
        for item in metadata["sessions"]:
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts or item["path"] in declared:
                raise ValueError("Ambiguous or external public transcript mapping")
            transcript = data_root / relative
            if hashlib.sha256(transcript.read_bytes()).hexdigest() != item["transcript_sha256"]:
                raise ValueError("Public transcript differs from its provenance fingerprint")
            if not isinstance(item["role_map"], dict) or not item["role_map"]:
                raise ValueError("Public transcript requires explicit role mapping")
            declared[item["path"]] = item["role_map"]

    for visitor_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        vid, vname = _parse_visitor(visitor_dir.name)
        sessions: List[Session] = []
        for session_dir in sorted(p for p in visitor_dir.iterdir() if p.is_dir()):
            idx = _session_index(session_dir.name)
            if idx is None:
                continue
            transcript = session_dir / transcript_filename
            if not transcript.exists():
                continue
            # OPE-VB-15: keep the transcript for audit/resume, but never submit
            # an explicitly rejected dynamic session to either scoring path.
            events_path = session_dir / "events.jsonl"
            if transcript_filename == "record_generated.txt" and events_path.is_file():
                stop_reason = None
                for line in events_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError(f"Invalid dynamic event in {events_path}")
                    if event.get("type") == "session_close":
                        stop_reason = event.get("text")
                if stop_reason == "degenerate_counselor":
                    continue
            audio = session_dir / audio_filename
            text = transcript.read_text(encoding="utf-8", errors="replace")
            sessions.append(
                Session(
                    visitor_key=visitor_dir.name,
                    visitor_id=vid,
                    visitor_name=vname,
                    session_index=idx,
                    directory=session_dir,
                    transcript_path=transcript,
                    audio_path=audio if audio.exists() else None,
                    raw_text=text,
                    turns=parse_turns(text),
                    declared_roles=declared.get(transcript.relative_to(data_root).as_posix()),
                )
            )
        if sessions:
            sessions.sort(key=lambda s: s.session_index)
            visitors[visitor_dir.name] = sessions
    return visitors


def select_visitors(
    visitors: Dict[str, List[Session]],
    selectors: Optional[List[str]],
) -> Dict[str, List[Session]]:
    """按 selector 过滤来访者：命中 visitor_key / visitor_id / visitor_name 的精确或子串匹配。

    selectors 为 None/空 → 原样返回。保留 visitors 原有顺序。
    """
    if not selectors:
        return visitors
    wanted = [s.strip() for s in selectors if s and s.strip()]
    if not wanted:
        return visitors
    out: Dict[str, List[Session]] = {}
    for key, sess in visitors.items():
        s0 = sess[0]
        fields = (key, s0.visitor_id, s0.visitor_name)
        if any(sel == f or sel in f for sel in wanted for f in fields):
            out[key] = sess
    return out
