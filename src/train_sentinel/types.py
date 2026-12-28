"""Shared data types for alerts, checkpoints, and stability reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    """Alert severity used by the aggregation and rollback engine."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertKind(StrEnum):
    """Canonical alert categories emitted by detectors."""

    LOSS_SPIKE_ZSCORE = "loss_spike_zscore"
    LOSS_SPIKE_EMA = "loss_spike_ema"
    EXPLODING_GRADIENT = "exploding_gradient"
    VANISHING_GRADIENT = "vanishing_gradient"
    NAN_INF_LOSS = "nan_inf_loss"
    NAN_INF_GRAD = "nan_inf_grad"
    NAN_INF_PARAM = "nan_inf_param"
    DEAD_NEURONS = "dead_neurons"
    MISSING_GRADIENTS = "missing_gradients"


@dataclass(frozen=True, slots=True)
class Alert:
    """A single stability finding produced during a training step."""

    kind: AlertKind
    severity: Severity
    step: int
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        payload["severity"] = self.severity.value
        return payload


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """A checkpoint registered with the sentinel for rollback decisions."""

    name: str
    step: int
    healthy: bool
    path: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RollbackRecommendation:
    """Actionable recovery advice after a critical stability failure."""

    checkpoint_name: str | None
    checkpoint_step: int | None
    reason: str
    remediations: tuple[str, ...]
    triggering_kinds: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_name": self.checkpoint_name,
            "checkpoint_step": self.checkpoint_step,
            "reason": self.reason,
            "remediations": list(self.remediations),
            "triggering_kinds": list(self.triggering_kinds),
        }


@dataclass(slots=True)
class StepResult:
    """Outcome of monitoring a single optimizer step."""

    step: int
    loss: float | None
    healthy: bool
    alerts: list[Alert]
    global_grad_norm: float | None = None
    layer_grad_norms: dict[str, float] = field(default_factory=dict)
    dead_neuron_fractions: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "loss": self.loss,
            "healthy": self.healthy,
            "alerts": [alert.to_dict() for alert in self.alerts],
            "global_grad_norm": self.global_grad_norm,
            "layer_grad_norms": dict(self.layer_grad_norms),
            "dead_neuron_fractions": dict(self.dead_neuron_fractions),
        }


@dataclass(slots=True)
class StabilityReport:
    """Aggregated view of a monitored training run."""

    steps: int
    healthy: bool
    alerts: list[Alert]
    counts_by_severity: dict[str, int]
    counts_by_kind: dict[str, int]
    checkpoints: list[CheckpointRecord]
    rollback: RollbackRecommendation | None
    last_healthy_step: int | None
    scenario: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "steps": self.steps,
            "healthy": self.healthy,
            "last_healthy_step": self.last_healthy_step,
            "counts_by_severity": dict(self.counts_by_severity),
            "counts_by_kind": dict(self.counts_by_kind),
            "alerts": [alert.to_dict() for alert in self.alerts],
            "checkpoints": [ckpt.to_dict() for ckpt in self.checkpoints],
            "rollback": None if self.rollback is None else self.rollback.to_dict(),
        }
