"""Dead-neuron detection through real forward hooks."""

from __future__ import annotations

import torch
from torch import nn

from tests.conftest import make_mlp, make_regression_batch, train_steps
from train_sentinel import SentinelConfig, TrainingSentinel
from train_sentinel.dead_neurons import DeadNeuronMonitor
from train_sentinel.types import AlertKind


def test_hooks_attach_to_relu_and_linear_and_cleanup() -> None:
    model = make_mlp()
    monitor = DeadNeuronMonitor(SentinelConfig())
    monitor.attach(model)
    assert monitor.handles
    assert any("ReLU" in name or name.endswith("1") for name in monitor.hooked_modules)
    features = torch.randn(8, 6)
    model(features)
    assert monitor._streaks
    monitor.detach()
    assert monitor.handles == ()
    assert monitor.hooked_modules == ()
    before = dict(monitor._streaks)
    model(features)
    assert dict(monitor._streaks) == before


def test_sentinel_detach_removes_hooks() -> None:
    model = make_mlp()
    sentinel = TrainingSentinel(model)
    sentinel.attach()
    assert sentinel.attached
    assert sentinel.hook_handles
    sentinel.detach()
    assert not sentinel.attached
    assert sentinel.hook_handles == ()


def test_forced_dead_relu_units_raise_alert() -> None:
    torch.manual_seed(5)
    features = torch.randn(32, 6)
    targets = torch.randn(32, 1)
    model = nn.Sequential(nn.Linear(6, 20), nn.ReLU(), nn.Linear(20, 1))
    with torch.no_grad():
        model[0].weight.normal_(std=0.02)
        model[0].bias.fill_(-30.0)

    config = SentinelConfig(
        dead_neuron_patience=3,
        dead_neuron_threshold=0.5,
        hook_linear_layers=False,
        warmup_steps=20,
    )
    sentinel = TrainingSentinel(model, config)
    sentinel.attach()
    try:
        train_steps(model, features, targets, sentinel, steps=6, lr=1e-4)
    finally:
        sentinel.detach()

    report = sentinel.report()
    dead = [alert for alert in report.alerts if alert.kind is AlertKind.DEAD_NEURONS]
    assert dead
    assert dead[-1].details["dead_fraction"] >= 0.5
    assert dead[-1].details["module"]


def test_healthy_relu_network_does_not_flag_majority_dead() -> None:
    features, targets = make_regression_batch(seed=9)
    model = make_mlp()
    sentinel = TrainingSentinel(
        model,
        SentinelConfig(
            dead_neuron_patience=3,
            dead_neuron_threshold=0.85,
            hook_linear_layers=False,
        ),
    )
    sentinel.attach()
    try:
        train_steps(model, features, targets, sentinel, steps=10, lr=5e-2)
    finally:
        sentinel.detach()

    report = sentinel.report()
    dead = [alert for alert in report.alerts if alert.kind is AlertKind.DEAD_NEURONS]
    assert dead == []


def test_context_manager_cleans_up_hooks() -> None:
    model = make_mlp()
    with TrainingSentinel(model) as sentinel:
        assert sentinel.hook_handles
        model(torch.randn(4, 6))
    assert sentinel.hook_handles == ()
