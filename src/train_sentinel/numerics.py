"""NaN / Inf inspection for loss, gradients, and parameters."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from train_sentinel.types import Alert, AlertKind, Severity


def _tensor_nonfinite_stats(tensor: torch.Tensor) -> dict[str, Any] | None:
    detached = tensor.detach()
    finite = torch.isfinite(detached)
    if bool(finite.all()):
        return None
    nan_count = int(torch.isnan(detached).sum().item())
    inf_count = int(torch.isinf(detached).sum().item())
    return {
        "nan_count": nan_count,
        "inf_count": inf_count,
        "numel": int(detached.numel()),
        "shape": list(detached.shape),
    }


class NumericGuard:
    """Emit critical alerts as soon as NaN or Inf values appear."""

    def inspect_loss(self, loss: float | torch.Tensor, step: int) -> list[Alert]:
        if isinstance(loss, torch.Tensor):
            if loss.numel() != 1:
                value = float(loss.detach().float().mean().item())
            else:
                value = float(loss.detach().item())
        else:
            value = float(loss)

        if math.isfinite(value):
            return []

        kind = "nan" if math.isnan(value) else "inf"
        return [
            Alert(
                kind=AlertKind.NAN_INF_LOSS,
                severity=Severity.CRITICAL,
                step=step,
                message=f"Non-finite loss at step {step}: {kind} ({value})",
                details={"loss": value, "nonfinite_kind": kind},
            )
        ]

    def inspect_gradients(self, model: nn.Module, step: int) -> list[Alert]:
        offenders: list[dict[str, Any]] = []
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            stats = _tensor_nonfinite_stats(param.grad)
            if stats is None:
                continue
            offenders.append({"parameter": name, **stats})

        if not offenders:
            return []

        names = ", ".join(item["parameter"] for item in offenders)
        return [
            Alert(
                kind=AlertKind.NAN_INF_GRAD,
                severity=Severity.CRITICAL,
                step=step,
                message=f"Non-finite gradients at step {step} in: {names}",
                details={"offenders": offenders},
            )
        ]

    def inspect_parameters(self, model: nn.Module, step: int) -> list[Alert]:
        offenders: list[dict[str, Any]] = []
        for name, param in model.named_parameters():
            stats = _tensor_nonfinite_stats(param.data)
            if stats is None:
                continue
            offenders.append({"parameter": name, **stats})

        if not offenders:
            return []

        names = ", ".join(item["parameter"] for item in offenders)
        return [
            Alert(
                kind=AlertKind.NAN_INF_PARAM,
                severity=Severity.CRITICAL,
                step=step,
                message=f"Non-finite parameters at step {step} in: {names}",
                details={"offenders": offenders},
            )
        ]
