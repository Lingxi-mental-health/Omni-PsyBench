"""Canonical Event dataclasses + JSON(L) (de)serialization (design §5.1).

One append-only ``events.jsonl`` per session. Events are provider-agnostic and
carry the canonical transcript text plus optional audio/usage/latency metadata.
Pure-stdlib: importing this module never needs keys or network.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Canonical event types (design §5.1).
EVENT_TYPES = (
    "session_open",
    "visitor_turn",
    "counselor_turn",
    "speech_tts",
    "speech_stt",
    "provider_call",
    "stage_marker",
    "crisis_marker",   # 危机线索被记录（不中断流程，改动三）
    "goal_check",      # 目标达成判定结果（改动五）
    "session_opener",  # 咨询师先开口时的开场 user 消息（课程协议，不是来访者发言）
    "end_judge",       # 外部结束判定器：check / hint / confirm / timeout（OPE-VB-03b）
    "error",
    "session_close",
)

ACTORS = ("visitor", "counselor", "system")
MODALITIES = ("text", "audio", "realtime")


@dataclass
class AudioRef:
    path: str
    format: str = "mp3"
    sample_rate: int = 16000
    duration_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "Optional[AudioRef]":
        if not d:
            return None
        return cls(
            path=str(d["path"]),
            format=str(d.get("format") or "mp3"),
            sample_rate=int(d.get("sample_rate") or 16000),
            duration_ms=int(d.get("duration_ms") or 0),
        )


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "Optional[Usage]":
        if d is None:
            return None
        return cls(
            input_tokens=int(d.get("input_tokens") or 0),
            output_tokens=int(d.get("output_tokens") or 0),
            cost_usd=float(d.get("cost_usd") or 0.0),
        )


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Event:
    seq: int
    type: str
    actor: str
    text: Optional[str] = None
    ts: str = field(default_factory=_utcnow)
    audio_ref: Optional[AudioRef] = None
    modality: str = "text"
    usage: Optional[Usage] = None
    latency_ms: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {self.type!r}")
        if self.actor not in ACTORS:
            raise ValueError(f"unknown actor: {self.actor!r}")
        if self.modality not in MODALITIES:
            raise ValueError(f"unknown modality: {self.modality!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "type": self.type,
            "actor": self.actor,
            "text": self.text,
            "audio_ref": self.audio_ref.to_dict() if self.audio_ref else None,
            "modality": self.modality,
            "usage": self.usage.to_dict() if self.usage else None,
            "latency_ms": self.latency_ms,
            "meta": self.meta,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Event":
        return cls(
            seq=int(d["seq"]),
            type=str(d["type"]),
            actor=str(d["actor"]),
            text=d.get("text"),
            ts=str(d.get("ts") or _utcnow()),
            audio_ref=AudioRef.from_dict(d.get("audio_ref")),
            modality=str(d.get("modality") or "text"),
            usage=Usage.from_dict(d.get("usage")),
            latency_ms=int(d.get("latency_ms") or 0),
            meta=dict(d.get("meta") or {}),
        )

    @classmethod
    def from_json(cls, line: str) -> "Event":
        return cls.from_dict(json.loads(line))


class EventLog:
    """Append-only, monotonic-seq event log persisted to ``events.jsonl``."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self.events: List[Event] = []
        self._seq = 0

    def emit(
        self,
        type: str,
        actor: str,
        *,
        text: Optional[str] = None,
        audio_ref: Optional[AudioRef] = None,
        modality: str = "text",
        usage: Optional[Usage] = None,
        latency_ms: int = 0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Event:
        self._seq += 1
        ev = Event(
            seq=self._seq,
            type=type,
            actor=actor,
            text=text,
            audio_ref=audio_ref,
            modality=modality,
            usage=usage,
            latency_ms=latency_ms,
            meta=meta or {},
        )
        self.events.append(ev)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(ev.to_json() + "\n")
        return ev

    def total_cost_usd(self) -> float:
        return round(sum(e.usage.cost_usd for e in self.events if e.usage), 6)

    @classmethod
    def load(cls, path: Path) -> "EventLog":
        log = cls(path)
        for ev in load_events(path):
            log.events.append(ev)
            log._seq = max(log._seq, ev.seq)
        return log


def dump_events(events: Iterable[Event], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.to_json() + "\n")


def load_events(path: Path) -> List[Event]:
    path = Path(path)
    out: List[Event] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(Event.from_json(line))
    return out
