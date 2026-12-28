"""Checkpoint registration and rollback recommendations."""

from __future__ import annotations

import torch
from torch import nn

from tests.conftest import make_mlp, make_regression_batch
from train_sentinel import TrainingSentinel
from train_sentinel.checkpoints import CheckpointAdvisor
from train_sentinel.types import Alert, AlertKind, Severity


def test_rollback_recommends_last_healthy_checkpoint_before_critical() -> None:
    advisor = CheckpointAdvisor()
    advisor.mark_step(0, [])
    advisor.register("ckpt-0", 0, path="/tmp/ckpt-0.pt")
    advisor.mark_step(4, [])
    advisor.register("ckpt-4", 4, path="/tmp/ckpt-4.pt")
    critical = Alert(
        kind=AlertKind.NAN_INF_LOSS,
        severity=Severity.CRITICAL,
        step=7,
        message="nan",
        details={},
    )
    advisor.mark_step(7, [critical])
    advisor.record_alerts([critical])
    advisor.register("ckpt-7", 7, healthy=False)

    recommendation = advisor.recommend()
    assert recommendation is not None
    assert recommendation.checkpoint_name == "ckpt-4"
    assert recommendation.checkpoint_step == 4
    assert "ckpt-4" in recommendation.reason
    assert recommendation.remediations
    assert "nan_inf_loss" in recommendation.triggering_kinds


def test_rollback_without_prior_checkpoint_still_gives_remediation() -> None:
    advisor = CheckpointAdvisor()
    critical = Alert(
        kind=AlertKind.EXPLODING_GRADIENT,
        severity=Severity.CRITICAL,
        step=1,
        message="explode",
        details={},
    )
    advisor.mark_step(1, [critical])
    advisor.record_alerts([critical])
    recommendation = advisor.recommend()
    assert recommendation is not None
    assert recommendation.checkpoint_name is None
    assert any("clip" in item.lower() for item in recommendation.remediations)


def test_healthy_run_has_no_rollback() -> None:
    advisor = CheckpointAdvisor()
    advisor.mark_step(0, [])
    advisor.register("ckpt-0", 0)
    assert advisor.recommend() is None


def test_sentinel_rollback_after_real_nan_poisoning() -> None:
    features, targets = make_regression_batch(seed=11)
    model = make_mlp()
    sentinel = TrainingSentinel(model)
    sentinel.attach()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    criterion = nn.MSELoss()
    try:
        for step in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            sentinel.observe_loss(loss, step)
            loss.backward()
            sentinel.observe_gradients(step)
            optimizer.step()
            if step == 5:
                sentinel.register_checkpoint(
                    "healthy-5",
                    step,
                    metrics={"loss": float(loss.item())},
                )
            if step == 6:
                with torch.no_grad():
                    next(model.parameters()).view(-1)[0] = float("nan")
            sentinel.observe_parameters(step)
            sentinel.step_end(step, loss=loss)
            if step == 6:
                sentinel.register_checkpoint("poisoned-6", step, healthy=False)
    finally:
        sentinel.detach()

    report = sentinel.report()
    assert report.healthy is False
    assert report.rollback is not None
    assert report.rollback.checkpoint_name == "healthy-5"
    assert report.rollback.checkpoint_step == 5
    assert report.rollback.remediations
    names = {ckpt.name: ckpt.healthy for ckpt in report.checkpoints}
    assert names["healthy-5"] is True
