"""PatientEnvV2Pro: the native v2_tuned single-session environment for any PsychEval school.

Everything native stays: requests, JSON schema and retries, few-shot, dynamics,
tier texts, disclosure clause, session review and the context template. v2_pro
changes three things, all in the system message:

1. School adaptation. The prompt profile is :func:`.profile.native_profile` of the
   case (see :mod:`.persona`), so every school renders through the native template
   and only 【心里压着的事】 differs between schools.
2. Content surfacing. 【心里压着的事】 always lists what happened; the shallow layer
   (half-felt thoughts, affects, payoffs, resources) is appended once the client has
   felt safe in this session, the deep layer (beliefs, wishes, fears, reasons) once
   insight reaches the high band. Thresholds are native band edges, see :meth:`surfaced`.
3. Two native rule sentences change for every school: the opening "模拟来访者" becomes
   "来访者" (the client is not told it is simulated), and the CBT-specific "你不知道自己有什么
   “认知扭曲”或“核心信念”" is dropped; school constructs reach the client only through the layers.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..v2_tuned.env import SYSTEM_RULES as NATIVE_SYSTEM_RULES
from ..v2_tuned.env import PatientEnvV2
from ..v2_tuned.tiers_v2 import STATE_TIERS_V2
from .persona import INIT_KEYS, validate
from .profile import render_surfacing, restore_pronouns

# (native text, v2_pro text); each native sentence must occur exactly once.
RULE_EDITS = (("你是一名正在接受心理咨询的模拟来访者。", "你是一名正在接受心理咨询的来访者。"),
              ('你不知道自己有什么"认知扭曲"或"核心信念"，', ""))


def _adapt_rules(rules: str) -> str:
    for native, adapted in RULE_EDITS:
        if rules.count(native) != 1:
            raise RuntimeError("native patient rules changed; review the v2_pro rule adaptation")
        rules = rules.replace(native, adapted)
    return rules


SYSTEM_RULES = _adapt_rules(NATIVE_SYSTEM_RULES)

# Shallow material needs the mid insight band and, once in the session, the disclosure band
# above 20 ("问到了可以说个大概"); deep material needs the high insight band. Insight moves
# only at the session review, so the deep layer is either there for a whole session or not.
SHALLOW_INSIGHT = STATE_TIERS_V2["insight"]["low_max"]
DEEP_INSIGHT = STATE_TIERS_V2["insight"]["high_min"]
SHALLOW_OPENNESS = 20
_HISTORY_HEADER = "\n\n【历史会话概览】\n"


class PatientEnvV2Pro(PatientEnvV2):
    """Native environment; numeric init reads the persona's init view, the prompt its cleaned profile."""

    def __init__(self, persona: Dict[str, Any], **kwargs: Any) -> None:
        profile = validate(persona)
        super().__init__({key: persona[key] for key in INIT_KEYS}, **kwargs)
        self.persona = profile  # native _traits_block/_context_prompt read only self.persona
        self.modality: str = persona["modality"]
        # What surfaced this session is not forgotten when trust drops; a new session starts over.
        self.opened = False
        self.first_turn: Dict[str, Optional[int]] = {"shallow": None, "deep": None}  # 1-based patient turn

    def surfaced(self) -> Tuple[bool, bool]:
        """(shallow, deep) layers visible to the client at the current state."""
        state = self.state
        if state.alliance - state.resistance > SHALLOW_OPENNESS:
            self.opened = True
        deep = state.insight >= DEEP_INSIGHT
        # Whoever has seen the deep layer also feels the shallow one.
        return deep or (state.insight >= SHALLOW_INSIGHT and self.opened), deep

    def surfacing_record(self) -> Dict[str, Any]:
        """What this session could surface and from which patient turn it did (no profile text)."""
        layers: Dict[str, List[str]] = self.persona.get("surfacing", {})
        return {"session_index": self.session_index, "insight": round(self.state.insight, 2),
                "items": {key: len(layers.get(key, [])) for key in ("shallow", "deep")},
                "first_turn": dict(self.first_turn)}

    def _context_prompt(self) -> str:
        context = super()._context_prompt()
        shallow, deep = self.surfaced()
        for key, shown in (("shallow", shallow), ("deep", deep)):
            if shown and self.first_turn[key] is None and self.persona.get("surfacing", {}).get(key):
                self.first_turn[key] = self.turn + 1
        layers = render_surfacing(self.persona.get("surfacing", {}), shallow=shallow, deep=deep)
        if layers:
            # Profile text precedes the history header, so its first occurrence is the native one.
            head, header, tail = context.partition(_HISTORY_HEADER)
            if not header:
                raise RuntimeError("native patient context has no history block")
            context = head + ("" if head.endswith("\n") else "\n") + layers + header + tail
        return restore_pronouns(context)

    def _messages(self, counselor_message: Optional[str], error: Optional[str] = None) -> List[Dict[str, str]]:
        messages = super()._messages(counselor_message, error)
        system = messages[0]["content"]
        if not system.startswith(NATIVE_SYSTEM_RULES):
            raise RuntimeError("native patient system message no longer starts with its rules")
        messages[0] = {"role": "system", "content": SYSTEM_RULES + system[len(NATIVE_SYSTEM_RULES):]}
        return messages
