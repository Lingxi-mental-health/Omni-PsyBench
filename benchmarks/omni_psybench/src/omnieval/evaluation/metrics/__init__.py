"""指标注册表与执行引擎。"""

from omnieval.evaluation.metrics.registry import (  # noqa: F401
    METRICS,
    MetricSpec,
    STAGE_AVG_MEMBERS,
    metrics_for_session,
    metrics_for_stage,
)
from omnieval.evaluation.metrics.base import MetricResult, run_metric  # noqa: F401
