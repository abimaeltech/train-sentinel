"""Edge cases around non-finite handling, empty grads, and report rendering."""

from __future__ import annotations

import math

import torch
from torch import nn

from train_sentinel.config import SentinelConfig
from train_sentinel.loss import LossSpikeDetector
from train_sentinel.numerics import NumericGuard
from train_sentinel.report import format_report, report_to_json
from train_sentinel.sentinel import TrainingSentinel
from train_sentinel.types import AlertKind


def test_nonfinite_loss_is_ignored_by_spike_detector() -> None:
    detector = LossSpikeDetector(SentinelConfig(warmup_steps=0))
    assert detector.update(math.nan, 0) == []
    assert detector.update(math.inf, 1) == []
    assert detector.history == ()


def test_inf_loss_guard_reports_inf_kind() -> None:
    alerts = NumericGuard().inspect_loss(torch.tensor(float("inf")), 2)
    assert alerts[0].kind is AlertKind.NAN_INF_LOSS
    assert alerts[0].details["nonfinite_kind"] == "inf"


def test_frozen_parameters_do_not_count_as_missing_when_others_have_grads() -> None:
    model = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 1))
    for param in model[0].parameters():
        param.requires_grad = False
    loss = model(torch.randn(4, 3)).sum()
    loss.backward()
    sentinel = TrainingSentinel(model)
    alerts = sentinel.observe_gradients(0)
    assert all(alert.kind is not AlertKind.MISSING_GRADIENTS for alert in alerts)


def test_report_renderers_include_rollback_section() -> None:
    model = nn.Linear(2, 1)
    sentinel = TrainingSentinel(model)
    sentinel.attach()
    try:
        loss = torch.tensor(float("nan"))
        sentinel.observe_loss(loss, 0)
        sentinel.register_checkpoint("init", 0, healthy=True)
        sentinel.step_end(0, loss=loss)
    finally:
        sentinel.detach()
    report = sentinel.report(scenario="edge")
    text = format_report(report)
    payload = report_to_json(report)
    assert "rollback:" in text
    assert "nan_inf_loss" in payload
    assert '"healthy": false' in payload
