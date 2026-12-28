"""Primary training-loop API for stability monitoring."""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
from torch import nn

from train_sentinel.checkpoints import CheckpointAdvisor
from train_sentinel.config import SentinelConfig
from train_sentinel.dead_neurons import DeadNeuronMonitor
from train_sentinel.gradients import GradientMonitor
from train_sentinel.loss import LossSpikeDetector
from train_sentinel.numerics import NumericGuard
from train_sentinel.types import Alert, CheckpointRecord, Severity, StabilityReport, StepResult


def _loss_to_float(loss: float | torch.Tensor) -> float:
    if isinstance(loss, torch.Tensor):
        if loss.numel() == 1:
            return float(loss.detach().item())
        return float(loss.detach().float().mean().item())
    return float(loss)


class TrainingSentinel:
    """Monitor a PyTorch training loop for common stability failures.

    Typical use::

        sentinel = TrainingSentinel(model)
        sentinel.attach()
        try:
            for step, (xb, yb) in enumerate(loader):
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                sentinel.observe_loss(loss, step)
                loss.backward()
                sentinel.observe_gradients(step)
                optimizer.step()
                sentinel.observe_parameters(step)
                result = sentinel.step_end(step, loss=loss)
                if step % 10 == 0:
                    sentinel.register_checkpoint(f"ckpt-{step}", step)
        finally:
            sentinel.detach()
    """

    def __init__(
        self,
        model: nn.Module,
        config: SentinelConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or SentinelConfig()
        self._loss = LossSpikeDetector(self.config)
        self._grads = GradientMonitor(self.config)
        self._numerics = NumericGuard()
        self._dead = DeadNeuronMonitor(self.config)
        self._advisor = CheckpointAdvisor()
        self._pending: list[Alert] = []
        self._history: list[StepResult] = []
        self._attached = False
        self._last_loss: float | None = None

    @property
    def attached(self) -> bool:
        return self._attached

    @property
    def hook_handles(self) -> tuple[object, ...]:
        return self._dead.handles

    def attach(self) -> TrainingSentinel:
        if not self._attached:
            self._dead.attach(self.model)
            self._attached = True
        return self

    def detach(self) -> None:
        self._dead.detach()
        self._attached = False

    def __enter__(self) -> TrainingSentinel:
        return self.attach()

    def __exit__(self, *exc: object) -> None:
        self.detach()

    def observe_loss(self, loss: float | torch.Tensor, step: int) -> list[Alert]:
        value = _loss_to_float(loss)
        self._last_loss = value
        alerts = self._numerics.inspect_loss(loss, step)
        alerts.extend(self._loss.update(value, step))
        self._pending.extend(alerts)
        return alerts

    def observe_gradients(self, step: int) -> list[Alert]:
        alerts: list[Alert] = []
        if self.config.inspect_gradients:
            alerts.extend(self._numerics.inspect_gradients(self.model, step))
        alerts.extend(self._grads.observe(self.model, step))
        self._pending.extend(alerts)
        return alerts

    def observe_parameters(self, step: int) -> list[Alert]:
        if not self.config.inspect_parameters:
            return []
        alerts = self._numerics.inspect_parameters(self.model, step)
        self._pending.extend(alerts)
        return alerts

    def step_end(self, step: int, loss: float | torch.Tensor | None = None) -> StepResult:
        if loss is not None and self._last_loss is None:
            self.observe_loss(loss, step)
        alerts = list(self._pending)
        alerts.extend(self._dead.evaluate(step))
        self._pending.clear()
        healthy = self._advisor.mark_step(step, alerts)
        self._advisor.record_alerts(alerts)
        result = StepResult(
            step=step,
            loss=self._last_loss if loss is None else _loss_to_float(loss),
            healthy=healthy,
            alerts=alerts,
            global_grad_norm=self._grads.last_global_norm,
            layer_grad_norms=dict(self._grads.last_layer_norms),
            dead_neuron_fractions=self._dead.last_fractions,
        )
        self._history.append(result)
        self._last_loss = None
        return result

    def observe(
        self,
        *,
        loss: float | torch.Tensor,
        step: int,
        after_backward: bool = True,
        after_step: bool = True,
    ) -> StepResult:
        """Convenience path: inspect loss, then grads/params, then close the step."""

        self.observe_loss(loss, step)
        if after_backward:
            self.observe_gradients(step)
        if after_step:
            self.observe_parameters(step)
        return self.step_end(step, loss=loss)

    def register_checkpoint(
        self,
        name: str,
        step: int,
        *,
        path: str | None = None,
        metrics: dict[str, Any] | None = None,
        healthy: bool | None = None,
    ) -> CheckpointRecord:
        return self._advisor.register(
            name,
            step,
            path=path,
            metrics=metrics,
            healthy=healthy,
        )

    def report(self, scenario: str | None = None) -> StabilityReport:
        alerts = [alert for result in self._history for alert in result.alerts]
        severity_counts = Counter(alert.severity.value for alert in alerts)
        kind_counts = Counter(alert.kind.value for alert in alerts)
        rollback = self._advisor.recommend()
        healthy = not any(alert.severity is Severity.CRITICAL for alert in alerts)
        return StabilityReport(
            steps=len(self._history),
            healthy=healthy,
            alerts=alerts,
            counts_by_severity={
                "info": severity_counts.get("info", 0),
                "warning": severity_counts.get("warning", 0),
                "critical": severity_counts.get("critical", 0),
            },
            counts_by_kind=dict(kind_counts),
            checkpoints=list(self._advisor.checkpoints),
            rollback=rollback,
            last_healthy_step=self._advisor.last_healthy_step,
            scenario=scenario,
        )
