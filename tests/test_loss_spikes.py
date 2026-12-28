"""Loss spike detection with real training losses plus injected spikes."""

from __future__ import annotations

import torch
from torch import nn

from tests.conftest import make_mlp, make_regression_batch, train_steps
from train_sentinel import SentinelConfig, TrainingSentinel
from train_sentinel.loss import LossSpikeDetector
from train_sentinel.types import AlertKind, Severity


def test_healthy_training_does_not_emit_critical_loss_alerts() -> None:
    features, targets = make_regression_batch()
    model = make_mlp()
    sentinel = TrainingSentinel(model, SentinelConfig(warmup_steps=6, zscore_window=8))
    sentinel.attach()
    try:
        train_steps(model, features, targets, sentinel, steps=20, lr=5e-2)
    finally:
        sentinel.detach()

    report = sentinel.report()
    assert report.counts_by_severity["critical"] == 0
    assert all(
        alert.kind not in {AlertKind.LOSS_SPIKE_ZSCORE, AlertKind.LOSS_SPIKE_EMA}
        or alert.severity is not Severity.CRITICAL
        for alert in report.alerts
    )


def test_injected_loss_spike_triggers_zscore_and_ema() -> None:
    features, targets = make_regression_batch(seed=1)
    model = make_mlp()
    config = SentinelConfig(
        warmup_steps=6,
        zscore_window=8,
        zscore_threshold=3.0,
        ema_relative_threshold=0.8,
        ema_alpha=0.3,
    )
    sentinel = TrainingSentinel(model, config)
    sentinel.attach()

    def spike(step: int, yb: torch.Tensor) -> torch.Tensor:
        if step == 14:
            return yb + 200.0
        return yb

    try:
        results = train_steps(
            model,
            features,
            targets,
            sentinel,
            steps=18,
            lr=5e-2,
            target_transform=spike,
        )
    finally:
        sentinel.detach()

    spike_alerts = [
        alert
        for result in results
        for alert in result.alerts
        if alert.kind in {AlertKind.LOSS_SPIKE_ZSCORE, AlertKind.LOSS_SPIKE_EMA}
    ]
    kinds = {alert.kind for alert in spike_alerts}
    assert AlertKind.LOSS_SPIKE_ZSCORE in kinds
    assert AlertKind.LOSS_SPIKE_EMA in kinds
    assert any(alert.step == 14 for alert in spike_alerts)


def test_zscore_detector_uses_real_forward_losses_then_spike() -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    features = torch.randn(32, 4)
    targets = torch.randn(32, 1)
    criterion = nn.MSELoss()
    detector = LossSpikeDetector(
        SentinelConfig(
            warmup_steps=5,
            zscore_window=6,
            zscore_threshold=3.0,
            ema_relative_threshold=50.0,
        )
    )

    alerts = []
    for step in range(10):
        loss = criterion(model(features), targets)
        alerts.extend(detector.update(float(loss.item()), step))
        loss.backward()
        with torch.no_grad():
            for param in model.parameters():
                param -= 0.05 * param.grad
                param.grad.zero_()

    spiked = criterion(model(features), targets + 80.0)
    spike_alerts = detector.update(float(spiked.item()), 10)
    assert any(alert.kind is AlertKind.LOSS_SPIKE_ZSCORE for alert in spike_alerts)


def test_ema_detector_flags_relative_jump_from_real_loss() -> None:
    torch.manual_seed(2)
    model = nn.Linear(4, 1)
    features = torch.randn(16, 4)
    targets = torch.zeros(16, 1)
    criterion = nn.MSELoss()
    detector = LossSpikeDetector(
        SentinelConfig(
            warmup_steps=4,
            zscore_window=8,
            zscore_threshold=100.0,
            ema_alpha=0.4,
            ema_relative_threshold=0.75,
        )
    )
    for step in range(8):
        loss = criterion(model(features), targets)
        detector.update(float(loss.item()), step)

    jumped = criterion(model(features), targets + 25.0)
    alerts = detector.update(float(jumped.item()), 8)
    assert any(alert.kind is AlertKind.LOSS_SPIKE_EMA for alert in alerts)


def test_warmup_suppresses_spike_alerts() -> None:
    detector = LossSpikeDetector(SentinelConfig(warmup_steps=6, zscore_threshold=2.0))
    model = nn.Linear(3, 1)
    features = torch.ones(8, 3)
    criterion = nn.MSELoss()
    alerts = []
    for step in range(5):
        loss = criterion(model(features), torch.zeros(8, 1))
        alerts.extend(detector.update(float(loss.item()), step))
    huge = criterion(model(features), torch.full((8, 1), 100.0))
    alerts.extend(detector.update(float(huge.item()), 5))
    assert alerts == []
