"""Checkpoint registry and rollback recommendation engine."""

from __future__ import annotations

from train_sentinel.types import (
    Alert,
    AlertKind,
    CheckpointRecord,
    RollbackRecommendation,
    Severity,
)

_REMEDIATIONS: dict[AlertKind, tuple[str, ...]] = {
    AlertKind.LOSS_SPIKE_ZSCORE: (
        "Reduce the learning rate (for example by 2-10x) before resuming.",
        "Inspect the offending batch for corrupt labels or extreme inputs.",
        "Enable or tighten gradient clipping if the spike coincides with a grad surge.",
    ),
    AlertKind.LOSS_SPIKE_EMA: (
        "Reduce the learning rate and resume from the last healthy checkpoint.",
        "Check the data pipeline for a distribution shift at the spike step.",
    ),
    AlertKind.EXPLODING_GRADIENT: (
        "Enable gradient clipping (for example max-norm 1.0).",
        "Lower the learning rate and re-check weight initialization.",
        "Add or restore normalization layers if activations are unbounded.",
    ),
    AlertKind.VANISHING_GRADIENT: (
        "Inspect saturated activations and consider ReLU/GELU instead of deep sigmoids.",
        "Use residual connections or better initialization (Xavier/Kaiming).",
        "Raise the learning rate only after confirming gradients are finite and non-zero.",
    ),
    AlertKind.NAN_INF_LOSS: (
        "Roll back immediately; do not continue from NaN/Inf weights.",
        "Lower the learning rate and disable unstable fused kernels if used.",
        "Scan the last batch for non-finite inputs or targets.",
    ),
    AlertKind.NAN_INF_GRAD: (
        "Roll back to the last healthy checkpoint.",
        "Clip gradients and reduce the learning rate.",
        "Check for division by zero, log(0), or overflow in the loss.",
    ),
    AlertKind.NAN_INF_PARAM: (
        "Discard the current weights and restore the last healthy checkpoint.",
        "Re-run the failing step with anomaly detection enabled.",
    ),
    AlertKind.DEAD_NEURONS: (
        "Re-initialize the affected layers or switch to a leaky activation.",
        "Lower the learning rate if a large update collapsed ReLU units.",
        "Verify input normalization so pre-activations are not stuck negative.",
    ),
    AlertKind.MISSING_GRADIENTS: (
        "Confirm backward() ran and that monitored parameters require grad.",
    ),
}


class CheckpointAdvisor:
    """Track step health, saved checkpoints, and rollback advice."""

    def __init__(self) -> None:
        self._checkpoints: list[CheckpointRecord] = []
        self._step_healthy: dict[int, bool] = {}
        self._alerts: list[Alert] = []
        self._last_healthy_step: int | None = None

    @property
    def checkpoints(self) -> tuple[CheckpointRecord, ...]:
        return tuple(self._checkpoints)

    @property
    def last_healthy_step(self) -> int | None:
        return self._last_healthy_step

    def record_alerts(self, alerts: list[Alert]) -> None:
        self._alerts.extend(alerts)

    def mark_step(self, step: int, alerts: list[Alert]) -> bool:
        critical = any(alert.severity is Severity.CRITICAL for alert in alerts)
        healthy = not critical
        self._step_healthy[step] = healthy
        if healthy:
            self._last_healthy_step = step
        return healthy

    def register(
        self,
        name: str,
        step: int,
        *,
        path: str | None = None,
        metrics: dict[str, object] | None = None,
        healthy: bool | None = None,
    ) -> CheckpointRecord:
        if healthy is None:
            healthy = self._step_healthy.get(step, True)
        record = CheckpointRecord(
            name=name,
            step=step,
            healthy=bool(healthy),
            path=path,
            metrics=dict(metrics or {}),
        )
        self._checkpoints.append(record)
        return record

    def recommend(self) -> RollbackRecommendation | None:
        critical = [alert for alert in self._alerts if alert.severity is Severity.CRITICAL]
        if not critical:
            return None

        first_critical_step = min(alert.step for alert in critical)
        healthy_before = [
            ckpt for ckpt in self._checkpoints if ckpt.healthy and ckpt.step < first_critical_step
        ]
        chosen = max(healthy_before, key=lambda ckpt: ckpt.step) if healthy_before else None

        kinds = tuple(dict.fromkeys(alert.kind.value for alert in critical))
        remediations: list[str] = []
        for alert in critical:
            for item in _REMEDIATIONS.get(alert.kind, ()):
                if item not in remediations:
                    remediations.append(item)

        if chosen is None:
            reason = (
                f"Critical alerts began at step {first_critical_step}, but no healthy "
                "checkpoint was registered before that step. Save checkpoints more "
                "frequently and restart from a known-good initialization if needed."
            )
            return RollbackRecommendation(
                checkpoint_name=None,
                checkpoint_step=None,
                reason=reason,
                remediations=tuple(remediations),
                triggering_kinds=kinds,
            )

        reason = (
            f"Critical alerts began at step {first_critical_step}. "
            f"Roll back to healthy checkpoint '{chosen.name}' saved at step {chosen.step}."
        )
        return RollbackRecommendation(
            checkpoint_name=chosen.name,
            checkpoint_step=chosen.step,
            reason=reason,
            remediations=tuple(remediations),
            triggering_kinds=kinds,
        )
