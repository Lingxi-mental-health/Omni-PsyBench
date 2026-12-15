"""Select metric tables and normalizers by the resolved scoring standard.

v0.5 keeps its hash-pinned registry/normalizer modules; v1.0 lives in
``omnieval.evaluation.v1``. Callers pass the standard id from the resolved
evaluation release; there is no implicit fallback for unknown ids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

V0_5 = "omnipsyeval/0.5.0"
V1_0 = "omnipsyeval/1.0.0"
DEFAULT_STANDARD = V0_5


@dataclass(frozen=True)
class ScoringStandard:
    """Executable view of one scoring standard."""

    id: str
    metrics: Mapping[str, Any]
    stage_avg_members: Mapping[str, Sequence[str]]
    s1_lookback_members: Tuple[str, ...]
    stage_prompt: str
    metrics_for_session: Callable[..., List[str]]
    normalize_metric: Callable[[Any, List[Dict[str, Any]], str], Tuple[Optional[float], Dict[str, Any]]]


def get_standard(standard_id: Optional[str] = None) -> ScoringStandard:
    """Return the executable standard; ``None`` means the historical v0.5 default."""
    standard_id = standard_id or DEFAULT_STANDARD
    if standard_id == V0_5:
        from omnieval.evaluation import normalize as v05_normalize
        from omnieval.evaluation import stage_router
        from omnieval.evaluation.metrics import registry as v05

        return ScoringStandard(
            id=V0_5,
            metrics=v05.METRICS,
            stage_avg_members=v05.STAGE_AVG_MEMBERS,
            s1_lookback_members=(),
            stage_prompt=stage_router.STAGE_PROMPT,
            metrics_for_session=v05.metrics_for_session,
            normalize_metric=v05_normalize.normalize_metric,
        )
    if standard_id == V1_0:
        from omnieval.evaluation.v1 import normalize as v1_normalize
        from omnieval.evaluation.v1 import registry as v1

        return ScoringStandard(
            id=V1_0,
            metrics=v1.METRICS,
            stage_avg_members=v1.STAGE_AVG_MEMBERS,
            s1_lookback_members=v1.S1_LOOKBACK_MEMBERS,
            stage_prompt=v1.STAGE_PROMPT,
            metrics_for_session=v1.metrics_for_session,
            normalize_metric=v1_normalize.normalize_metric,
        )
    raise ValueError(f"No scorer implementation for scoring standard {standard_id!r}")


def standard_of(spec: Any) -> str:
    """Standard that owns a metric spec; v0.5 specs predate the field."""
    return getattr(spec, "standard", DEFAULT_STANDARD)
