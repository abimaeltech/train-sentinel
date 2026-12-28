"""Loss spike detection using a rolling z-score and EMA deviation."""

from __future__ import annotations

import math
from collections import deque

from train_sentinel.config import SentinelConfig
from train_sentinel.types import Alert, AlertKind, Severity


class LossSpikeDetector:
    """Track scalar training loss and flag anomalous upward spikes.

    Two independent tests run after warmup:

    * **Rolling z-score** — compare the current loss against the mean and
      population standard deviation of the previous ``zscore_window`` finite
      losses.
    * **EMA deviation** — compare the current loss against an exponential
      moving average maintained from the first finite observation.

    Non-finite losses are ignored here; :class:`NumericGuard` owns NaN/Inf.
    """

    def __init__(self, config: SentinelConfig) -> None:
        self._config = config
        self._history: deque[float] = deque(maxlen=max(config.zscore_window, 1))
        self._ema: float | None = None
        self._finite_steps = 0

    @property
    def ema(self) -> float | None:
        return self._ema

    @property
    def history(self) -> tuple[float, ...]:
        return tuple(self._history)

    def update(self, loss: float, step: int) -> list[Alert]:
        if not math.isfinite(loss):
            return []

        alerts: list[Alert] = []
        warmed_up = self._finite_steps >= self._config.warmup_steps

        if warmed_up and len(self._history) >= 2:
            z_alert = self._zscore_alert(loss, step)
            if z_alert is not None:
                alerts.append(z_alert)

        if warmed_up and self._ema is not None:
            ema_alert = self._ema_alert(loss, step)
            if ema_alert is not None:
                alerts.append(ema_alert)

        self._history.append(loss)
        if self._ema is None:
            self._ema = loss
        else:
            alpha = self._config.ema_alpha
            self._ema = alpha * loss + (1.0 - alpha) * self._ema
        self._finite_steps += 1
        return alerts

    def _zscore_alert(self, loss: float, step: int) -> Alert | None:
        window = list(self._history)
        mean = sum(window) / len(window)
        variance = sum((value - mean) ** 2 for value in window) / len(window)
        std = math.sqrt(variance)
        if std <= 1e-12:
            # A perfectly flat baseline still needs a spike test: treat any
            # relative jump above the z-score threshold as anomalous.
            baseline = max(abs(mean), 1e-12)
            relative = (loss - mean) / baseline
            if relative < self._config.zscore_threshold:
                return None
            zscore = relative
        else:
            zscore = (loss - mean) / std
            if zscore < self._config.zscore_threshold:
                return None

        severity = (
            Severity.CRITICAL if zscore >= self._config.zscore_threshold * 2 else Severity.WARNING
        )
        return Alert(
            kind=AlertKind.LOSS_SPIKE_ZSCORE,
            severity=severity,
            step=step,
            message=(
                f"Loss spike detected by rolling z-score at step {step}: "
                f"loss={loss:.6g}, z={zscore:.3f}, threshold={self._config.zscore_threshold:.3f}"
            ),
            details={
                "loss": loss,
                "zscore": zscore,
                "window_mean": mean,
                "window_std": std,
                "window_size": len(window),
                "threshold": self._config.zscore_threshold,
            },
        )

    def _ema_alert(self, loss: float, step: int) -> Alert | None:
        assert self._ema is not None
        baseline = max(abs(self._ema), 1e-12)
        relative = (loss - self._ema) / baseline
        if relative < self._config.ema_relative_threshold:
            return None
        severity = (
            Severity.CRITICAL
            if relative >= self._config.ema_relative_threshold * 2
            else Severity.WARNING
        )
        return Alert(
            kind=AlertKind.LOSS_SPIKE_EMA,
            severity=severity,
            step=step,
            message=(
                f"Loss spike detected by EMA deviation at step {step}: "
                f"loss={loss:.6g}, ema={self._ema:.6g}, relative={relative:.3f}, "
                f"threshold={self._config.ema_relative_threshold:.3f}"
            ),
            details={
                "loss": loss,
                "ema": self._ema,
                "relative_deviation": relative,
                "threshold": self._config.ema_relative_threshold,
                "alpha": self._config.ema_alpha,
            },
        )
