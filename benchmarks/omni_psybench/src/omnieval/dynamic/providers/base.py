"""Shared provider helpers/mixins.

Text/omni live providers reuse the existing ``omnieval.modalities.client.ChatClient``;
this module only holds small, import-light shared pieces so that importing a
provider never forces a network client to be constructed. Heavy/optional deps
(openai, aiolimiter, websockets) are imported lazily inside the live providers.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..events import Usage


class ProviderError(RuntimeError):
    """Raised by a provider on an unrecoverable turn/connection failure."""


def usage_from_openai(raw: Any, cost_usd: Optional[float] = None) -> Optional[Usage]:
    """Best-effort map an OpenAI-style usage object/dict to our Usage.

    Providers without usage reporting return None; the runner then relies on the
    hard ``turn_budget`` for cost bounding (design §11).
    """
    if raw is None:
        return None
    if isinstance(raw, dict):
        data = raw
    else:  # pydantic / SDK object (including provider-specific extra fields)
        dump = getattr(raw, "model_dump", None)
        data = dump() if callable(dump) else {
            "prompt_tokens": getattr(raw, "prompt_tokens", 0),
            "input_tokens": getattr(raw, "input_tokens", 0),
            "completion_tokens": getattr(raw, "completion_tokens", 0),
            "output_tokens": getattr(raw, "output_tokens", 0),
            "cost": getattr(raw, "cost", 0),
        }
    in_tok = data.get("prompt_tokens") or data.get("input_tokens") or 0
    out_tok = data.get("completion_tokens") or data.get("output_tokens") or 0
    reported_cost = data.get("cost") or data.get("cost_usd") or 0.0
    return Usage(
        input_tokens=int(in_tok),
        output_tokens=int(out_tok),
        cost_usd=float(reported_cost if cost_usd is None else cost_usd),
    )


class BaseProvider:
    """Common no-op lifecycle so providers only override what they need."""

    name: str = "base"

    async def aclose(self) -> None:  # pragma: no cover - trivial
        return None
