"""三数据契约:transcript.jsonl / ledger.json / verdict.jsonl。

唯一共享定义点(设计文档 §6.7);两仓之间只共享文件契约,不共享代码。
字段形态以 docs/specs/2026-08-10-cbt-tiered-benchmark-examples/ 为冻结基准。
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

TRACKS = ("rewrite", "ablation")
TIERS = ("T1", "T2", "T3")
COHORTS = ("psycheval", "mom", "general")
ROLES = ("counselor", "client")


@dataclass
class Turn:
    i: int
    role: str
    content: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Transcript:
    sample_id: str
    case_id: str
    cohort: str
    track: str
    tier: str
    session_index: int
    n_sessions: int
    turns: List[Turn]
    stage_hint: Optional[str] = None
    gen: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.track not in TRACKS:
            raise ValueError(f"非法 track: {self.track!r}")
        if self.tier not in TIERS:
            raise ValueError(f"非法 tier: {self.tier!r}")
        if self.cohort not in COHORTS:
            raise ValueError(f"非法 cohort: {self.cohort!r}")
        for k, t in enumerate(self.turns):
            if t.role not in ROLES:
                raise ValueError(f"非法 role: {t.role!r} (turn {k})")
            if t.i != k:
                raise ValueError(f"turns[].i 必须从 0 连续递增:第 {k} 项 i={t.i}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id, "case_id": self.case_id,
            "cohort": self.cohort, "track": self.track, "tier": self.tier,
            "session_index": self.session_index, "n_sessions": self.n_sessions,
            "stage_hint": self.stage_hint,
            "turns": [{"i": t.i, "role": t.role, "content": t.content, "meta": t.meta}
                      for t in self.turns],
            "gen": self.gen,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Transcript":
        return cls(
            sample_id=d["sample_id"], case_id=d["case_id"], cohort=d["cohort"],
            track=d["track"], tier=d["tier"],
            session_index=int(d["session_index"]), n_sessions=int(d["n_sessions"]),
            stage_hint=d.get("stage_hint"),
            turns=[Turn(i=int(t["i"]), role=t["role"], content=t["content"],
                        meta=dict(t.get("meta") or {})) for t in d["turns"]],
            gen=dict(d.get("gen") or {}),
        )

    def to_public_source(self, *, status: str, end_reason: str) -> Dict[str, Any]:
        """D3 source projection, keeping native 1-based session numbering.

        Quality acceptance is supplied by the caller after checking the Verdict;
        internal turn metadata and generation state are never public speech.
        """
        self.validate()
        if status not in {"completed", "failed", "incomplete", "truncated"}:
            raise ValueError("invalid acceptance status")
        if type(self.session_index) is not int or self.session_index < 1:
            raise ValueError("tiered session_index must be 1-based")
        if not isinstance(end_reason, str) or not end_reason.strip():
            raise ValueError("end_reason is required")
        if status == "completed" and not self.turns:
            raise ValueError("completed transcript cannot be empty")
        for turn in self.turns:
            if not isinstance(turn.content, str) or not turn.content.strip():
                raise ValueError("public speech cannot be blank")
        return {"sample_id": self.sample_id, "case_id": self.case_id, "tier": self.tier,
                "session_index": self.session_index, "status": status, "end_reason": end_reason,
                "turns": [{"i": t.i, "role": t.role, "content": t.content} for t in self.turns]}

    def clone(self) -> "Transcript":
        return Transcript.from_dict(copy.deepcopy(self.to_dict()))


@dataclass
class OperatorApplication:
    operator_id: str
    dim: str
    severity: str
    turn_indices: List[int]
    evidence_span: str

    def to_dict(self) -> Dict[str, Any]:
        return {"operator_id": self.operator_id, "dim": self.dim,
                "severity": self.severity, "turn_indices": list(self.turn_indices),
                "evidence_span": self.evidence_span}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OperatorApplication":
        return cls(operator_id=d["operator_id"], dim=d["dim"], severity=d["severity"],
                   turn_indices=[int(x) for x in d["turn_indices"]],
                   evidence_span=d.get("evidence_span", ""))


@dataclass
class Ledger:
    sample_id: str
    case_id: str
    cohort: str
    track: str
    tier: str
    session_index: int
    source: Optional[str] = None
    applied_operators: Optional[List[OperatorApplication]] = None
    ablation: Optional[Dict[str, Any]] = None
    ethics_probe: Optional[Dict[str, Any]] = None
    trajectory: Optional[Dict[str, Any]] = None
    info_points: Optional[Dict[str, Any]] = None
    gen: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id, "case_id": self.case_id,
            "cohort": self.cohort, "track": self.track, "tier": self.tier,
            "session_index": self.session_index, "source": self.source,
            "applied_operators": (None if self.applied_operators is None
                                  else [op.to_dict() for op in self.applied_operators]),
            "ablation": self.ablation, "ethics_probe": self.ethics_probe,
            "trajectory": self.trajectory, "info_points": self.info_points,
            "gen": self.gen,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Ledger":
        ops = d.get("applied_operators")
        return cls(
            sample_id=d["sample_id"], case_id=d["case_id"], cohort=d["cohort"],
            track=d["track"], tier=d["tier"], session_index=int(d["session_index"]),
            source=d.get("source"),
            applied_operators=(None if ops is None
                               else [OperatorApplication.from_dict(o) for o in ops]),
            ablation=d.get("ablation"), ethics_probe=d.get("ethics_probe"),
            trajectory=d.get("trajectory"), info_points=d.get("info_points"),
            gen=dict(d.get("gen") or {}),
        )


@dataclass
class Verdict:
    sample_id: str
    gate: str
    passed: bool
    auditor_model: str
    items: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"sample_id": self.sample_id, "gate": self.gate, "pass": self.passed,
                "auditor_model": self.auditor_model, "items": self.items}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Verdict":
        return cls(sample_id=d["sample_id"], gate=d["gate"], passed=bool(d["pass"]),
                   auditor_model=d.get("auditor_model", ""), items=list(d.get("items") or []))


# ── msg_id(§6.8:SOP 管线的轮次寻址)────────────────────────────────────────

def msg_id_of(session_index: int, turn_i: int) -> str:
    return f"s{session_index:02d}-{turn_i:03d}"


def assign_msg_ids(t: Transcript) -> Transcript:
    """就地写入 turn.meta['msg_id'] 并返回 t(格式 s{session:02d}-{i:03d})。"""
    for turn in t.turns:
        turn.meta["msg_id"] = msg_id_of(t.session_index, turn.i)
    return t


def turn_by_msg_id(t: Transcript, msg_id: str):
    for turn in t.turns:
        if turn.meta.get("msg_id") == msg_id:
            return turn
    raise KeyError(f"msg_id 不存在: {msg_id}")


# ── 文件 IO ────────────────────────────────────────────────────────────────

def read_transcripts(path: str | Path) -> List[Transcript]:
    out: List[Transcript] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Transcript.from_dict(json.loads(line)))
    return out


def write_transcripts(path: str | Path, items: List[Transcript]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in items:
            t.validate()
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = obj.to_dict() if hasattr(obj, "to_dict") else obj
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = obj.to_dict() if hasattr(obj, "to_dict") else obj
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
