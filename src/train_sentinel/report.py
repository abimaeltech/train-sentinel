"""Human-readable and JSON rendering of stability reports."""

from __future__ import annotations

import json

from train_sentinel.types import StabilityReport


def format_report(report: StabilityReport) -> str:
    """Render a compact text report suitable for CLI output."""

    lines: list[str] = []
    title = "train-sentinel stability report"
    if report.scenario:
        title = f"{title} [{report.scenario}]"
    lines.append(title)
    lines.append("=" * len(title))
    lines.append(f"steps: {report.steps}")
    lines.append(f"healthy: {str(report.healthy).lower()}")
    last_healthy = "none" if report.last_healthy_step is None else str(report.last_healthy_step)
    lines.append(f"last_healthy_step: {last_healthy}")
    lines.append(
        "alerts: "
        f"info={report.counts_by_severity.get('info', 0)} "
        f"warning={report.counts_by_severity.get('warning', 0)} "
        f"critical={report.counts_by_severity.get('critical', 0)}"
    )
    if report.counts_by_kind:
        kinds = ", ".join(
            f"{kind}={count}" for kind, count in sorted(report.counts_by_kind.items())
        )
        lines.append(f"kinds: {kinds}")
    else:
        lines.append("kinds: none")

    if report.alerts:
        lines.append("findings:")
        for alert in report.alerts:
            lines.append(
                f"  - [{alert.severity.value}] step {alert.step} "
                f"{alert.kind.value}: {alert.message}"
            )
    else:
        lines.append("findings: none")

    if report.checkpoints:
        lines.append("checkpoints:")
        for ckpt in report.checkpoints:
            flag = "healthy" if ckpt.healthy else "unhealthy"
            path = f" path={ckpt.path}" if ckpt.path else ""
            lines.append(f"  - {ckpt.name} @ step {ckpt.step} ({flag}){path}")
    else:
        lines.append("checkpoints: none")

    if report.rollback is None:
        lines.append("rollback: none")
    else:
        rec = report.rollback
        target = (
            "none registered"
            if rec.checkpoint_name is None
            else f"{rec.checkpoint_name} @ step {rec.checkpoint_step}"
        )
        lines.append(f"rollback: {target}")
        lines.append(f"  reason: {rec.reason}")
        if rec.remediations:
            lines.append("  remediations:")
            for item in rec.remediations:
                lines.append(f"    - {item}")
    return "\n".join(lines)


def report_to_json(report: StabilityReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True)
