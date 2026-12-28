"""CLI smoke tests against the real console entrypoint and scenarios."""

from __future__ import annotations

import json
import subprocess
import sys

from train_sentinel.cli import main
from train_sentinel.scenarios import run_scenario
from train_sentinel.types import AlertKind


def test_cli_help_exits_cleanly(capsys) -> None:
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    captured = capsys.readouterr()
    assert "train-sentinel" in captured.out
    assert "run" in captured.out


def test_cli_scenarios_lists_real_cases(capsys) -> None:
    assert main(["scenarios"]) == 0
    captured = capsys.readouterr()
    for name in (
        "healthy",
        "loss-spike",
        "exploding-grad",
        "vanishing-grad",
        "nan-inf",
        "dead-neurons",
    ):
        assert name in captured.out


def test_cli_healthy_scenario_text_report(capsys) -> None:
    assert main(["run", "--scenario", "healthy", "--steps", "16"]) == 0
    captured = capsys.readouterr()
    assert "stability report [healthy]" in captured.out
    assert "rollback: none" in captured.out
    assert "critical=0" in captured.out


def test_cli_json_loss_spike_contains_real_alerts(capsys) -> None:
    assert main(["run", "--scenario", "loss-spike", "--steps", "20", "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    kinds = {alert["kind"] for alert in payload["alerts"]}
    assert "loss_spike_zscore" in kinds or "loss_spike_ema" in kinds
    assert payload["scenario"] == "loss-spike"


def test_module_entrypoint_help() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "train_sentinel", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "Monitor PyTorch training stability" in completed.stdout


def test_console_script_help() -> None:
    completed = subprocess.run(
        ["train-sentinel", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "usage: train-sentinel" in completed.stdout


def test_scenario_nan_inf_emits_critical_and_rollback() -> None:
    report = run_scenario("nan-inf", steps=14)
    kinds = {alert.kind for alert in report.alerts}
    assert AlertKind.NAN_INF_PARAM in kinds or AlertKind.NAN_INF_LOSS in kinds
    assert report.healthy is False
    assert report.rollback is not None
    assert report.rollback.remediations


def test_scenario_exploding_and_vanishing_and_dead_neurons() -> None:
    exploding = run_scenario("exploding-grad", steps=8)
    vanishing = run_scenario("vanishing-grad", steps=10)
    dead = run_scenario("dead-neurons", steps=10)
    assert any(alert.kind is AlertKind.EXPLODING_GRADIENT for alert in exploding.alerts)
    assert any(alert.kind is AlertKind.VANISHING_GRADIENT for alert in vanishing.alerts)
    assert any(alert.kind is AlertKind.DEAD_NEURONS for alert in dead.alerts)
