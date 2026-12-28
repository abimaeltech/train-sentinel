"""train-sentinel: real-time PyTorch training stability monitoring."""

from train_sentinel.config import SentinelConfig
from train_sentinel.sentinel import TrainingSentinel
from train_sentinel.types import (
    Alert,
    AlertKind,
    CheckpointRecord,
    RollbackRecommendation,
    Severity,
    StabilityReport,
    StepResult,
)

__all__ = [
    "Alert",
    "AlertKind",
    "CheckpointRecord",
    "RollbackRecommendation",
    "SentinelConfig",
    "Severity",
    "StabilityReport",
    "StepResult",
    "TrainingSentinel",
    "__version__",
]

__version__ = "0.1.0"
