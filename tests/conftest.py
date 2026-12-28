"""Shared fixtures for real CPU PyTorch training tests."""

from __future__ import annotations

import pytest
import torch
from torch import nn


@pytest.fixture(autouse=True)
def _seed_cpu() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(1)


def make_regression_batch(
    n: int = 48,
    din: int = 6,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(n, din, generator=generator)
    weights = torch.randn(din, 1, generator=generator)
    targets = features @ weights
    return features, targets


def make_mlp(din: int = 6, hidden: int = 12, dout: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(din, hidden),
        nn.ReLU(),
        nn.Linear(hidden, dout),
    )


def train_steps(
    model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    sentinel,
    *,
    steps: int,
    lr: float = 1e-2,
    target_transform=None,
    after_backward=None,
    before_forward=None,
) -> list:
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    results = []
    for step in range(steps):
        yb = targets if target_transform is None else target_transform(step, targets)
        if before_forward is not None:
            before_forward(step, model)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(features)
        loss = criterion(prediction, yb)
        sentinel.observe_loss(loss, step)
        loss.backward()
        sentinel.observe_gradients(step)
        if after_backward is not None:
            after_backward(step, model)
        optimizer.step()
        sentinel.observe_parameters(step)
        results.append(sentinel.step_end(step, loss=loss))
    return results
