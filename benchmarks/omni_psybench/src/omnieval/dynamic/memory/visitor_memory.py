"""EverOS 驱动的来访者跨 session 记忆（改动二）。

流程（全本地：EverOS 服务 + qwen3.5-9b，均不出外网）：

* session 结束后：qwen3.5-9b 生成「来访者视角会谈简介」→ 结合该间隔的固定事件
  （timeline.py，事件走向不受感受影响）生成「心理反应」记忆条目 → 写入本地
  markdown（``<run>/visitor-*/memory/session_XX.md``，可读可 diff）→ 推送 EverOS
  ``/memory/add`` + ``/flush``。
* 下一 session 开始前：``/memory/search`` 检索相关记忆 + 该间隔固定事件 →
  组装 ``plan.visitor_context`` 注入人设。

EverOS 服务不可达时 fail-open：记忆条目仍写本地 markdown，检索退化为「最近
2 个 session 的本地条目」，不会中断跑批（错误记入 meta 供排查）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..aux_llm import AuxLLM
from ..profiles.profile_spec import ProfileSpec, SessionPlan
from .timeline import events_after, load_or_generate_timeline

_BRIEF_SYSTEM = (
    "你是来访者本人。用第一人称、3-5 句话总结这次心理咨询：谈了什么、咨询师"
    "说了什么让你印象深的话、你带走了什么（练习/观点/感受）。口语化，不写评价术语。"
)

_REACTION_SYSTEM = (
    "你是来访者本人。给定「上次咨询的记忆」和「之后实际发生的事」，写出你对这些"
    "事的心理反应记忆条目。要求：第一人称；每条 ≤60 字；共 2-4 条；体现咨询"
    "（若有帮助）如何影响了你看待事情的方式，或咨询没帮上忙时的失望；"
    "事件本身的结果不因你的感受而改变。只输出 JSON："
    '{"entries": ["...", "..."]}'
)


def _fmt_events(events: List[Dict[str, Any]]) -> str:
    if not events:
        return "（这段时间没有特别的事发生）"
    return "\n".join(f"- {e.get('desc')}" for e in events)


class EverOSVisitorMemory:
    """One profile-arc's memory: local markdown + EverOS index."""

    def __init__(
        self,
        *,
        base_url: str,
        aux: AuxLLM,
        memory_dir: Path,
        user_id: str,
        top_k: int = 6,
        events_per_gap: int = 2,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.aux = aux
        self.memory_dir = Path(memory_dir)
        self.user_id = user_id
        self.top_k = top_k
        self.events_per_gap = events_per_gap
        # trust_env=False：本机/pod 端点绝不能走代理隧道（httpx 不认 CIDR no_proxy）。
        self._http = httpx.AsyncClient(timeout=timeout, trust_env=False)
        self._timeline: Optional[Dict[str, Any]] = None
        self.errors: List[str] = []

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def prepare(self, profile: ProfileSpec, n_sessions: int, seed: int) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._timeline = await load_or_generate_timeline(
            self.aux, profile, n_sessions,
            events_per_gap=self.events_per_gap, seed=seed,
            path=self.memory_dir / "timeline.json",
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    # ── EverOS HTTP (fail-open) ──────────────────────────────────────────────
    async def _post(self, path: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            r = await self._http.post(self.base_url + path, json=payload)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            self.errors.append(f"{path}: {type(exc).__name__}: {exc}")
            return None

    async def _add_and_flush(self, session_id: str, texts: List[str],
                             base_ts_ms: int) -> None:
        messages = [
            {"sender_id": self.user_id, "role": "user",
             "timestamp": base_ts_ms + i * 1000, "content": t}
            for i, t in enumerate(texts) if t.strip()
        ]
        if not messages:
            return
        ok = await self._post("/api/v1/memory/add",
                              {"session_id": session_id, "messages": messages})
        if ok is not None:
            await self._post("/api/v1/memory/flush", {"session_id": session_id})

    # ── after a session ──────────────────────────────────────────────────────
    async def after_session(
        self,
        profile: ProfileSpec,
        session_number: int,
        history: List[Tuple[str, str]],
        *,
        stop_reason: str,
        engagement: Optional[int] = None,
        base_ts_ms: int = 0,
    ) -> Dict[str, Any]:
        """Summarize the session, react to the gap's fixed events, persist."""
        dialogue = "\n".join(
            f"{'咨询师' if r == 'counselor' else '我'}：{t}" for r, t in history
        )[-6000:]
        try:
            brief = await self.aux.chat_text(
                _BRIEF_SYSTEM, f"这次咨询的完整对话：\n{dialogue}\n\n请总结。")
        except Exception as exc:
            self.errors.append(f"brief: {exc}")
            brief = ""

        events = events_after(self._timeline or {}, session_number)
        entries: List[str] = []
        if events or brief:
            user = (
                f"上次咨询的记忆：{brief or '（记不清了）'}\n\n"
                f"之后实际发生的事：\n{_fmt_events(events)}\n\n请写记忆条目。"
            )
            try:
                d = await self.aux.chat_json(_REACTION_SYSTEM, user)
            except Exception as exc:
                self.errors.append(f"reaction: {exc}")
                d = None
            if d and isinstance(d.get("entries"), list):
                entries = [str(e)[:120] for e in d["entries"] if str(e).strip()][:4]

        record = {
            "session_number": session_number,
            "stop_reason": stop_reason,
            "engagement": engagement,
            "brief": brief,
            "gap_events": events,
            "reactions": entries,
        }
        md = self.memory_dir / f"session_{session_number:02d}.md"
        md.write_text(
            f"# session {session_number} 记忆\n\n"
            f"- stop_reason: {stop_reason}\n- engagement: {engagement}\n\n"
            f"## 会谈简介（来访者视角）\n\n{brief or '（生成失败）'}\n\n"
            f"## 间隔期固定事件\n\n{_fmt_events(events)}\n\n"
            f"## 心理反应记忆\n\n"
            + ("\n".join(f"- {e}" for e in entries) or "（无）") + "\n",
            encoding="utf-8",
        )
        (self.memory_dir / f"session_{session_number:02d}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

        texts = ([f"这次咨询（第{session_number}次）：{brief}"] if brief else [])
        texts += [f"最近发生：{e.get('desc')}" for e in events]
        texts += entries
        await self._add_and_flush(
            f"{self.user_id}-s{session_number:02d}", texts,
            base_ts_ms or (1_700_000_000_000 + session_number * 86_400_000))
        return record

    # ── before the next session ──────────────────────────────────────────────
    async def before_session(self, plan: SessionPlan) -> str:
        """Assemble the visitor_context block for this session."""
        prev = plan.session_number - 1
        if prev < 1:
            return ""
        parts: List[str] = []
        events = events_after(self._timeline or {}, prev)
        if events:
            parts.append("距上次咨询期间发生的事：\n" + _fmt_events(events))

        # 上一 session 的本地记录必含（EverOS cascade 索引有秒级延迟，紧邻的
        # 下一 session 可能检索不到刚写入的记忆）；EverOS 负责更早的语义召回。
        hits: List[str] = []
        p = self.memory_dir / f"session_{prev:02d}.json"
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("brief"):
                hits.append(str(rec["brief"]))
            hits += [str(e) for e in rec.get("reactions") or []]

        resp = await self._post("/api/v1/memory/search", {
            "user_id": self.user_id,
            "query": f"上次咨询的感受和收获；{plan.session_goals[:120]}",
            "top_k": self.top_k,
        })
        if resp:
            for ep in ((resp.get("data") or {}).get("episodes") or [])[: self.top_k]:
                for fact in ep.get("atomic_facts") or []:
                    c = str(fact.get("content") or "").strip()
                    if c and c not in hits:
                        hits.append(c)
                if not ep.get("atomic_facts") and ep.get("summary"):
                    s = str(ep["summary"]).strip()
                    if s not in hits:
                        hits.append(s)
        if not hits:
            # fail-open：EverOS 不可达且无上一 session 记录时读更早的本地文件
            for n in range(prev - 1, max(prev - 3, 0), -1):
                q = self.memory_dir / f"session_{n:02d}.json"
                if q.exists():
                    rec = json.loads(q.read_text(encoding="utf-8"))
                    hits += rec.get("reactions") or []
                    if rec.get("brief"):
                        hits.append(rec["brief"])
        if hits:
            parts.append("你记得的相关内容：\n" + "\n".join(f"- {h}" for h in hits[:10]))
        return "\n\n".join(parts)


def build_visitor_memory(
    memory_block: Dict[str, Any],
    aux: Optional[AuxLLM],
    *,
    memory_dir: Path,
    user_id: str,
) -> Optional[EverOSVisitorMemory]:
    if (memory_block or {}).get("provider") != "everos":
        return None
    if aux is None:
        raise ValueError("memory.provider=everos 需要配置 memory.llm_model（本地小模型）")
    url = memory_block.get("everos_url") or "http://127.0.0.1:8040"
    return EverOSVisitorMemory(
        base_url=url,
        aux=aux,
        memory_dir=memory_dir,
        user_id=user_id,
        top_k=int(memory_block.get("top_k") or 6),
        events_per_gap=int(memory_block.get("events_per_gap") or 2),
    )
