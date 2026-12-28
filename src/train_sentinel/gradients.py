"""Exploding and vanishing gradient detection from real parameter gradients."""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch import nn

from train_sentinel.config import SentinelConfig
from train_sentinel.types import Alert, AlertKind, Severity


def _param_owner_name(model: nn.Module, param_name: str) -> str:
    if "." not in param_name:
        return param_name
    return param_name.rsplit(".", 1)[0]


def gradients_are_finite(model: nn.Module) -> bool:
    for param in model.parameters():
        if param.grad is None:
            continue
        if not bool(torch.isfinite(param.grad.detach()).all()):
            return False
    return True


def compute_gradient_norms(model: nn.Module) -> tuple[float | None, dict[str, float], bool]:
    """Return global L2 norm, per-layer L2 norms, and whether any grad exists.

    Parameters whose ``.grad`` is ``None`` (frozen or unused) are skipped.
    Non-finite values are excluded from the norms so the numeric guard can
    report them separately without poisoning the magnitude statistics.
    """

    total_sq = 0.0
    layer_sq: dict[str, float] = defaultdict(float)
    saw_grad = False

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        saw_grad = True
        grad = param.grad.detach()
        finite = torch.isfinite(grad)
        if not bool(finite.any()):
            continue
        safe = torch.where(finite, grad, torch.zeros_like(grad))
        sq = float(safe.float().pow(2).sum().item())
        total_sq += sq
        layer_sq[_param_owner_name(model, name)] += sq

    if not saw_grad:
        return None, {}, False

    global_norm = math.sqrt(total_sq)
    layer_norms = {layer: math.sqrt(value) for layer, value in sorted(layer_sq.items())}
    return global_norm, layer_norms, True


class GradientMonitor:
    """Flag exploding and vanishing gradients after ``backward()``."""

    def __init__(self, config: SentinelConfig) -> None:
        self._config = config
        self._exploding_streak = 0
        self._vanishing_streak = 0
        self.last_global_norm: float | None = None
        self.last_layer_norms: dict[str, float] = {}

    def observe(self, model: nn.Module, step: int) -> list[Alert]:
        global_norm, layer_norms, saw_grad = compute_gradient_norms(model)
        self.last_global_norm = global_norm
        self.last_layer_norms = layer_norms
        alerts: list[Alert] = []

        if not saw_grad:
            alerts.append(
                Alert(
                    kind=AlertKind.MISSING_GRADIENTS,
                    severity=Severity.WARNING,
                    step=step,
                    message=(
                        f"No parameter gradients were present at step {step}; "
                        "call observe_gradients() after backward()"
                    ),
                    details={},
                )
            )
            return alerts

        if not gradients_are_finite(model):
            # Magnitude statistics are unreliable once NaN/Inf values appear.
            self._exploding_streak = 0
            self._vanishing_streak = 0
            return alerts

        assert global_norm is not None
        exploding_layers = {
            layer: norm
            for layer, norm in layer_norms.items()
            if norm >= self._config.exploding_grad_threshold
        }
        exploding = global_norm >= self._config.exploding_grad_threshold or bool(exploding_layers)
        if exploding:
            self._exploding_streak += 1
        else:
            self._exploding_streak = 0

        if exploding and self._exploding_streak >= self._config.exploding_sustained_steps:
            alerts.append(
                Alert(
                    kind=AlertKind.EXPLODING_GRADIENT,
                    severity=Severity.CRITICAL,
                    step=step,
                    message=(
                        f"Exploding gradients at step {step}: global L2={global_norm:.6g}, "
                        f"threshold={self._config.exploding_grad_threshold:.6g}"
                    ),
                    details={
                        "global_norm": global_norm,
                        "threshold": self._config.exploding_grad_threshold,
                        "sustained_steps": self._exploding_streak,
                        "layer_norms": layer_norms,
                        "exploding_layers": exploding_layers,
                    },
                )
            )

        vanishing_layers = {
            layer: norm
            for layer, norm in layer_norms.items()
            if norm <= self._config.vanishing_grad_threshold
        }
        vanishing = global_norm <= self._config.vanishing_grad_threshold or bool(vanishing_layers)
        if vanishing:
            self._vanishing_streak += 1
        else:
            self._vanishing_streak = 0

        if vanishing and self._vanishing_streak >= self._config.vanishing_sustained_steps:
            scope = (
                "global" if global_norm <= self._config.vanishing_grad_threshold else "per-layer"
            )
            alerts.append(
                Alert(
                    kind=AlertKind.VANISHING_GRADIENT,
                    severity=Severity.WARNING,
                    step=step,
                    message=(
                        f"Vanishing {scope} gradients at step {step}: global L2={global_norm:.6g} "
                        f"held for {self._vanishing_streak} steps "
                        f"(threshold={self._config.vanishing_grad_threshold:.6g})"
                    ),
                    details={
                        "global_norm": global_norm,
                        "threshold": self._config.vanishing_grad_threshold,
                        "sustained_steps": self._vanishing_streak,
                        "layer_norms": layer_norms,
                        "vanishing_layers": vanishing_layers,
                        "scope": scope,
                    },
                )
            )

        return alerts
