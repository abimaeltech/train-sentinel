"""Configuration for detectors, hooks, and the alert engine."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SentinelConfig:
    """Runtime thresholds for :class:`~train_sentinel.sentinel.TrainingSentinel`.

    Defaults are tuned for small CPU models used in tests and CLI scenarios.
    Production runs should raise ``warmup_steps`` and the z-score window so
    early-training noise does not dominate the baseline.
    """

    warmup_steps: int = 8
    zscore_window: int = 16
    zscore_threshold: float = 3.5
    ema_alpha: float = 0.2
    ema_relative_threshold: float = 1.5
    exploding_grad_threshold: float = 50.0
    exploding_sustained_steps: int = 1
    vanishing_grad_threshold: float = 1e-8
    vanishing_sustained_steps: int = 4
    dead_neuron_threshold: float = 0.5
    dead_neuron_patience: int = 4
    dead_neuron_epsilon: float = 1e-6
    inspect_parameters: bool = True
    inspect_gradients: bool = True
    hook_linear_layers: bool = True
    hook_activations: bool = True

    def __post_init__(self) -> None:
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if self.zscore_window < 2:
            raise ValueError("zscore_window must be >= 2")
        if self.zscore_threshold <= 0:
            raise ValueError("zscore_threshold must be > 0")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.ema_relative_threshold <= 0:
            raise ValueError("ema_relative_threshold must be > 0")
        if self.exploding_grad_threshold <= 0:
            raise ValueError("exploding_grad_threshold must be > 0")
        if self.exploding_sustained_steps < 1:
            raise ValueError("exploding_sustained_steps must be >= 1")
        if self.vanishing_grad_threshold < 0:
            raise ValueError("vanishing_grad_threshold must be >= 0")
        if self.vanishing_sustained_steps < 1:
            raise ValueError("vanishing_sustained_steps must be >= 1")
        if not 0.0 < self.dead_neuron_threshold <= 1.0:
            raise ValueError("dead_neuron_threshold must be in (0, 1]")
        if self.dead_neuron_patience < 1:
            raise ValueError("dead_neuron_patience must be >= 1")
        if self.dead_neuron_epsilon < 0:
            raise ValueError("dead_neuron_epsilon must be >= 0")
