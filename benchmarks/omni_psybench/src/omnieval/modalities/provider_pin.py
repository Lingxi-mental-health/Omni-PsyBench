"""OpenRouter provider pinning, shared by the chat client and the run identity.

OpenRouter routes each request to any provider serving the model unless told
otherwise; unpinned, 3 consecutive deepseek/deepseek-v4-pro calls landed on 3
providers (fp8 and fp4 builds). Judge models are pinned by default, without
fallback. Other models (e.g. external counselors) keep normal routing, since a
provider pin would fail for models that provider does not serve.

Default is GMICloud: Baidu, the first choice, rate-limited a 12-way v1.0 batch
(over 2,000 HTTP 429s; 19 of 50 jobs failed at 8-way) on 2026-11-05. Pure stdlib,
no network: ``versioning`` imports it to record the provider in run identities.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

DEFAULT_OPENROUTER_PROVIDERS: Dict[str, str] = {"deepseek/deepseek-v4-pro": "gmicloud"}


def pinned_provider(model: Optional[str]) -> Optional[str]:
    """Provider to pin for an OpenRouter model, or None for normal routing.

    ``OMNI_OR_PROVIDER=<provider>`` pins every OpenRouter call to that provider;
    ``OMNI_OR_PROVIDER=none`` disables pinning, including the defaults.
    """
    override = os.environ.get("OMNI_OR_PROVIDER", "").strip()
    if override:
        return None if override.lower() == "none" else override
    return DEFAULT_OPENROUTER_PROVIDERS.get(model or "")
