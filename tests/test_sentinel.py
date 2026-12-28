"""End-to-end TrainingSentinel behavior on real CPU training loops."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from tests.conftest import make_mlp, make_regression_batch, train_steps
from train_sentinel import SentinelConfig, TrainingSentinel
from train_sentinel.types import AlertKind


def test_healthy_training_produces_no_critical_alerts() -> None:
    features, targets = make_regression_batch(seed=12)
    model = make_mlp()
    sentinel = TrainingSentinel(model)
    sentinel.attach()
    try:
        results = train_steps(model, features, targets, sentinel, steps=18, lr=5e-2)
        sentinel.register_checkpoint("final", 17)
    finally:
        sentinel.detach()

    report = sentinel.report()
    assert report.steps == 18
    assert report.healthy is True
    assert report.counts_by_severity["critical"] == 0
    assert report.rollback is None
    assert all(
        result.loss is not None and torch.isfinite(torch.tensor(result.loss)) for result in results
    )
    assert sentinel.hook_handles == ()


def test_missing_backward_emits_warning() -> None:
    model = make_mlp()
    sentinel = TrainingSentinel(model)
    sentinel.attach()
    try:
        loss = model(torch.randn(4, 6)).pow(2).mean()
        sentinel.observe_loss(loss, 0)
        alerts = sentinel.observe_gradients(0)
        sentinel.step_end(0, loss=loss)
    finally:
        sentinel.detach()
    assert any(alert.kind is AlertKind.MISSING_GRADIENTS for alert in alerts)


def test_config_validation_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        SentinelConfig(zscore_window=1)
    with pytest.raises(ValueError):
        SentinelConfig(ema_alpha=0.0)
    with pytest.raises(ValueError):
        SentinelConfig(dead_neuron_threshold=0.0)


def test_observe_convenience_path_runs_real_step() -> None:
    model = nn.Linear(4, 1)
    features = torch.randn(8, 4)
    targets = torch.randn(8, 1)
    sentinel = TrainingSentinel(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sentinel.attach()
    try:
        optimizer.zero_grad(set_to_none=True)
        loss = nn.MSELoss()(model(features), targets)
        loss.backward()
        optimizer.step()
        result = sentinel.observe(loss=loss, step=0)
    finally:
        sentinel.detach()
    assert result.step == 0
    assert result.global_grad_norm is not None
    assert result.global_grad_norm > 0


def test_report_aggregates_alert_counts() -> None:
    model = make_mlp()
    sentinel = TrainingSentinel(model)
    sentinel.attach()
    try:
        features, targets = make_regression_batch(seed=13)
        train_steps(model, features, targets, sentinel, steps=4, lr=5e-2)
        with torch.no_grad():
            model[0].weight[0, 0] = float("inf")
        sentinel.observe_parameters(4)
        sentinel.step_end(4)
    finally:
        sentinel.detach()
    report = sentinel.report()
    payload = report.to_dict()
    assert payload["counts_by_severity"]["critical"] >= 1
    assert payload["healthy"] is False
    assert "nan_inf_param" in payload["counts_by_kind"]
