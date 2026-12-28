"""Dead-neuron detection via real PyTorch forward hooks."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from train_sentinel.config import SentinelConfig
from train_sentinel.types import Alert, AlertKind, Severity

_ACTIVATION_TYPES: tuple[type[nn.Module], ...] = (
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.GELU,
    nn.SiLU,
    nn.ELU,
    nn.SELU,
    nn.Tanh,
    nn.Sigmoid,
)
_LINEAR_TYPES: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)


def _inactive_mask(output: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Return a 1-D boolean mask of units inactive across the whole batch."""

    tensor = output.detach()
    if tensor.ndim == 0:
        return (tensor.abs() <= epsilon).reshape(1)
    if tensor.ndim == 1:
        return tensor.abs() <= epsilon

    # Channels-first conv activations: (N, C, ...)
    if tensor.ndim >= 3:
        reduce_dims = (0, *range(2, tensor.ndim))
        reduced = tensor.abs().amax(dim=reduce_dims)
        return reduced <= epsilon

    # (N, F) linear / activation outputs
    return tensor.abs().amax(dim=0) <= epsilon


class DeadNeuronMonitor:
    """Measure persistently inactive units on hooked activation and linear layers."""

    def __init__(self, config: SentinelConfig) -> None:
        self._config = config
        self._handles: list[RemovableHandle] = []
        self._streaks: dict[str, torch.Tensor] = {}
        self._last_fractions: dict[str, float] = {}
        self._hooked_modules: list[str] = []

    @property
    def handles(self) -> tuple[RemovableHandle, ...]:
        return tuple(self._handles)

    @property
    def hooked_modules(self) -> tuple[str, ...]:
        return tuple(self._hooked_modules)

    @property
    def last_fractions(self) -> dict[str, float]:
        return dict(self._last_fractions)

    def attach(self, model: nn.Module) -> None:
        self.detach()
        for name, module in model.named_modules():
            if not name:
                continue
            if self._should_hook(module):
                handle = module.register_forward_hook(self._make_hook(name))
                self._handles.append(handle)
                self._hooked_modules.append(name)

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._hooked_modules.clear()
        self._streaks.clear()
        self._last_fractions.clear()

    def evaluate(self, step: int) -> list[Alert]:
        alerts: list[Alert] = []
        fractions: dict[str, float] = {}
        for name, streak in self._streaks.items():
            dead = streak >= self._config.dead_neuron_patience
            fraction = float(dead.float().mean().item()) if dead.numel() else 0.0
            fractions[name] = fraction
            if fraction >= self._config.dead_neuron_threshold:
                alerts.append(
                    Alert(
                        kind=AlertKind.DEAD_NEURONS,
                        severity=Severity.WARNING if fraction < 0.9 else Severity.CRITICAL,
                        step=step,
                        message=(
                            f"Dead neurons at step {step} in '{name}': "
                            f"{fraction:.1%} persistently inactive "
                            f"(threshold={self._config.dead_neuron_threshold:.1%})"
                        ),
                        details={
                            "module": name,
                            "dead_fraction": fraction,
                            "threshold": self._config.dead_neuron_threshold,
                            "patience": self._config.dead_neuron_patience,
                            "units": int(dead.numel()),
                            "dead_units": int(dead.sum().item()),
                        },
                    )
                )
        self._last_fractions = fractions
        return alerts

    def _should_hook(self, module: nn.Module) -> bool:
        if self._config.hook_activations and isinstance(module, _ACTIVATION_TYPES):
            return True
        return bool(self._config.hook_linear_layers and isinstance(module, _LINEAR_TYPES))

    def _make_hook(self, name: str) -> Callable[[nn.Module, tuple[object, ...], object], None]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> None:
            tensor = _as_tensor(output)
            if tensor is None:
                return
            inactive = _inactive_mask(tensor, self._config.dead_neuron_epsilon).to(
                dtype=torch.int32
            )
            previous = self._streaks.get(name)
            if previous is None or previous.shape != inactive.shape:
                self._streaks[name] = inactive.clone()
                return
            updated = torch.where(inactive.bool(), previous + 1, torch.zeros_like(previous))
            self._streaks[name] = updated

        return hook


def _as_tensor(output: object) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    return None
