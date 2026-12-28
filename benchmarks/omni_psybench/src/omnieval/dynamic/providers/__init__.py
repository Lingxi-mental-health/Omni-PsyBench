"""Provider implementations.

Only import-light providers (replay, noop speech) are re-exported eagerly. Live
providers (openai text, llm visitor, realtime/qwen_omni/cbt_demo counselors and
the ElevenLabs speech adapter) are imported lazily by the registry so CLI help
and offline smoke need no keys, network, or optional deps.
"""

from .counselor_replay import ReplayCounselor
from .speech_noop import NoopSpeech
from .visitor_replay import ReplayVisitor

__all__ = ["ReplayCounselor", "ReplayVisitor", "NoopSpeech"]
