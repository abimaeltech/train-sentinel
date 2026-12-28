"""NaN/Inf guards over real tensors produced by PyTorch modules."""

from __future__ import annotations

import torch
from torch import nn

from tests.conftest import make_mlp, make_regression_batch
from train_sentinel import SentinelConfig, TrainingSentinel
from train_sentinel.numerics import NumericGuard
from train_sentinel.types import AlertKind, Severity


def test_nan_loss_from_poisoned_forward_is_critical() -> None:
    model = make_mlp()
    features, targets = make_regression_batch()
    sentinel = TrainingSentinel(model)
    sentinel.attach()
    try:
        prediction = model(features)
        loss = nn.MSELoss()(prediction, targets) * torch.tensor(float("nan"))
        alerts = sentinel.observe_loss(loss, 0)
        sentinel.step_end(0, loss=loss)
    finally:
        sentinel.detach()

    assert alerts
    assert alerts[0].kind is AlertKind.NAN_INF_LOSS
    assert alerts[0].severity is Severity.CRITICAL
    report = sentinel.report()
    assert report.healthy is False
    assert report.rollback is not None


def test_inf_gradients_are_reported_with_parameter_names() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
    features = torch.randn(6, 4)
    loss = model(features).sum()
    loss.backward()
    with torch.no_grad():
        model[0].weight.grad[0, 0] = float("inf")

    alerts = NumericGuard().inspect_gradients(model, step=3)
    assert len(alerts) == 1
    assert alerts[0].kind is AlertKind.NAN_INF_GRAD
    offenders = alerts[0].details["offenders"]
    assert any(item["parameter"] == "0.weight" for item in offenders)
    assert offenders[0]["inf_count"] >= 1


def test_nan_parameters_are_reported_after_optimizer_corruption() -> None:
    model = make_mlp()
    features, targets = make_regression_batch(seed=7)
    sentinel = TrainingSentinel(model, SentinelConfig())
    sentinel.attach()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    try:
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            sentinel.observe_loss(loss, step)
            loss.backward()
            sentinel.observe_gradients(step)
            optimizer.step()
            if step == 2:
                with torch.no_grad():
                    model[0].bias[1] = float("nan")
            param_alerts = sentinel.observe_parameters(step)
            sentinel.step_end(step, loss=loss)
    finally:
        sentinel.detach()

    assert any(alert.kind is AlertKind.NAN_INF_PARAM for alert in param_alerts)
    report = sentinel.report()
    assert report.counts_by_severity["critical"] >= 1
    names = [
        item["parameter"]
        for alert in report.alerts
        if alert.kind is AlertKind.NAN_INF_PARAM
        for item in alert.details["offenders"]
    ]
    assert "0.bias" in names


def test_finite_training_emits_no_numeric_alerts() -> None:
    model = make_mlp()
    features, targets = make_regression_batch(seed=8)
    guard = NumericGuard()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    criterion = nn.MSELoss()
    for step in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features), targets)
        assert guard.inspect_loss(loss, step) == []
        loss.backward()
        assert guard.inspect_gradients(model, step) == []
        optimizer.step()
        assert guard.inspect_parameters(model, step) == []
