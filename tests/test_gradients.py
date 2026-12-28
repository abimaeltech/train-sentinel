"""Exploding and vanishing gradient detection on real backward passes."""

from __future__ import annotations

import torch
from torch import nn

from tests.conftest import make_mlp, make_regression_batch, train_steps
from train_sentinel import SentinelConfig, TrainingSentinel
from train_sentinel.gradients import GradientMonitor, compute_gradient_norms
from train_sentinel.types import AlertKind


def test_compute_gradient_norms_matches_manual_l2() -> None:
    model = nn.Linear(4, 3)
    features = torch.randn(10, 4)
    loss = model(features).pow(2).mean()
    loss.backward()

    global_norm, layer_norms, saw_grad = compute_gradient_norms(model)
    manual = torch.linalg.vector_norm(
        torch.cat([param.grad.detach().reshape(-1) for param in model.parameters()])
    )
    assert saw_grad is True
    assert global_norm is not None
    assert abs(global_norm - float(manual)) < 1e-5
    assert set(layer_norms) == {"weight", "bias"}
    assert layer_norms["weight"] > 0


def test_exploding_gradients_from_scaled_real_loss() -> None:
    features, targets = make_regression_batch(seed=2)
    model = make_mlp()
    for param in model.parameters():
        nn.init.normal_(param, std=3.0)
    config = SentinelConfig(exploding_grad_threshold=5.0, exploding_sustained_steps=1)
    sentinel = TrainingSentinel(model, config)
    sentinel.attach()
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    try:
        for step in range(4):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets * 50.0) * 20.0
            sentinel.observe_loss(loss, step)
            loss.backward()
            sentinel.observe_gradients(step)
            optimizer.step()
            sentinel.observe_parameters(step)
            sentinel.step_end(step, loss=loss)
    finally:
        sentinel.detach()

    report = sentinel.report()
    exploding = [alert for alert in report.alerts if alert.kind is AlertKind.EXPLODING_GRADIENT]
    assert exploding
    assert exploding[0].details["global_norm"] >= 5.0
    assert exploding[0].details["layer_norms"]


def test_vanishing_gradients_on_deep_sigmoid_net() -> None:
    torch.manual_seed(3)
    features = torch.randn(24, 4)
    targets = torch.randn(24, 1)
    layers: list[nn.Module] = []
    for _ in range(8):
        linear = nn.Linear(4, 4)
        nn.init.normal_(linear.weight, std=0.01)
        nn.init.zeros_(linear.bias)
        layers.extend([linear, nn.Sigmoid()])
    head = nn.Linear(4, 1)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    layers.append(head)
    model = nn.Sequential(*layers)

    config = SentinelConfig(
        vanishing_grad_threshold=1e-6,
        vanishing_sustained_steps=3,
        exploding_grad_threshold=1e6,
        hook_linear_layers=False,
        dead_neuron_threshold=0.99,
    )
    sentinel = TrainingSentinel(model, config)
    sentinel.attach()
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    try:
        for step in range(6):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            sentinel.observe_loss(loss, step)
            loss.backward()
            sentinel.observe_gradients(step)
            optimizer.step()
            sentinel.observe_parameters(step)
            sentinel.step_end(step, loss=loss)
    finally:
        sentinel.detach()

    report = sentinel.report()
    vanishing = [alert for alert in report.alerts if alert.kind is AlertKind.VANISHING_GRADIENT]
    assert vanishing
    assert vanishing[0].details["sustained_steps"] >= 3
    assert vanishing[0].details["vanishing_layers"]
    assert min(vanishing[0].details["vanishing_layers"].values()) <= 1e-6


def test_vanishing_requires_sustained_steps() -> None:
    model = nn.Linear(3, 1)
    monitor = GradientMonitor(
        SentinelConfig(vanishing_grad_threshold=1e-4, vanishing_sustained_steps=3)
    )
    features = torch.randn(5, 3)
    alerts = []
    for step in range(2):
        model.zero_grad(set_to_none=True)
        loss = (model(features) * 0.0).sum() + model(features).mean() * 1e-8
        loss.backward()
        alerts.extend(monitor.observe(model, step))
    assert all(alert.kind is not AlertKind.VANISHING_GRADIENT for alert in alerts)

    model.zero_grad(set_to_none=True)
    loss = (model(features) * 0.0).sum() + model(features).mean() * 1e-8
    loss.backward()
    alerts.extend(monitor.observe(model, 2))
    assert any(alert.kind is AlertKind.VANISHING_GRADIENT for alert in alerts)


def test_healthy_training_has_finite_moderate_gradients() -> None:
    features, targets = make_regression_batch(seed=4)
    model = make_mlp()
    sentinel = TrainingSentinel(
        model,
        SentinelConfig(exploding_grad_threshold=1e3, vanishing_grad_threshold=1e-12),
    )
    sentinel.attach()
    try:
        results = train_steps(model, features, targets, sentinel, steps=8, lr=5e-2)
    finally:
        sentinel.detach()

    assert all(result.global_grad_norm is not None for result in results)
    assert all(result.global_grad_norm > 0 for result in results)
    kinds = {alert.kind for result in results for alert in result.alerts}
    assert AlertKind.EXPLODING_GRADIENT not in kinds
    assert AlertKind.VANISHING_GRADIENT not in kinds
