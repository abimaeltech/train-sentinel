"""Real CPU PyTorch training scenarios used by the CLI and smoke tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from train_sentinel.config import SentinelConfig
from train_sentinel.sentinel import TrainingSentinel
from train_sentinel.types import StabilityReport

ScenarioFn = Callable[[int], StabilityReport]


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    name: str
    description: str
    runner: ScenarioFn


def _regression_batch(
    n: int = 64,
    din: int = 8,
    *,
    seed: int = 0,
    target_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(n, din, generator=generator)
    weights = torch.randn(din, 1, generator=generator)
    noise = 0.05 * torch.randn(n, 1, generator=generator)
    targets = (features @ weights + noise) * target_scale
    return features, targets


def _mlp(din: int = 8, hidden: int = 16, dout: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(din, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, dout),
    )


def _train_loop(
    model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    steps: int,
    lr: float,
    config: SentinelConfig,
    scenario: str,
    checkpoint_every: int = 4,
    on_step: Callable[[int, nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    loss_scale: float = 1.0,
) -> StabilityReport:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    sentinel = TrainingSentinel(model, config)
    sentinel.attach()
    sentinel.register_checkpoint(
        f"{scenario}-ckpt-init",
        -1,
        healthy=True,
        metrics={"phase": "init"},
    )
    try:
        for step in range(steps):
            xb, yb = features, targets
            if on_step is not None:
                yb = on_step(step, model, xb, yb)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = criterion(prediction, yb) * loss_scale
            sentinel.observe_loss(loss, step)
            loss.backward()
            sentinel.observe_gradients(step)
            optimizer.step()
            sentinel.observe_parameters(step)
            sentinel.step_end(step, loss=loss)
            if step % checkpoint_every == 0:
                sentinel.register_checkpoint(
                    f"{scenario}-ckpt-{step}",
                    step,
                    metrics={"loss": float(loss.detach().item()) if torch.isfinite(loss) else None},
                )
    finally:
        sentinel.detach()
    return sentinel.report(scenario=scenario)


def run_healthy(steps: int = 24) -> StabilityReport:
    torch.manual_seed(0)
    features, targets = _regression_batch(seed=0)
    model = _mlp()
    config = SentinelConfig()
    return _train_loop(
        model,
        features,
        targets,
        steps=steps,
        lr=1e-2,
        config=config,
        scenario="healthy",
    )


def run_loss_spike(steps: int = 24) -> StabilityReport:
    torch.manual_seed(1)
    features, targets = _regression_batch(seed=1)
    model = _mlp()
    spike_at = max(steps // 2, 12)

    def inject(step: int, _model: nn.Module, _xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        if step == spike_at:
            return yb + 250.0
        return yb

    return _train_loop(
        model,
        features,
        targets,
        steps=steps,
        lr=1e-2,
        config=SentinelConfig(),
        scenario="loss-spike",
        on_step=inject,
    )


def run_exploding_grad(steps: int = 16) -> StabilityReport:
    torch.manual_seed(2)
    features, targets = _regression_batch(seed=2, target_scale=80.0)
    model = _mlp()
    for param in model.parameters():
        nn.init.normal_(param, mean=0.0, std=2.5)
    config = SentinelConfig(exploding_grad_threshold=20.0)
    return _train_loop(
        model,
        features,
        targets,
        steps=steps,
        lr=5e-2,
        config=config,
        scenario="exploding-grad",
        loss_scale=25.0,
    )


def run_vanishing_grad(steps: int = 16) -> StabilityReport:
    torch.manual_seed(3)
    features, targets = _regression_batch(seed=3)
    layers: list[nn.Module] = [nn.Linear(8, 8), nn.Sigmoid()]
    for _ in range(7):
        layers.extend([nn.Linear(8, 8), nn.Sigmoid()])
    layers.append(nn.Linear(8, 1))
    model = nn.Sequential(*layers)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            nn.init.zeros_(module.bias)
    config = SentinelConfig(
        vanishing_grad_threshold=1e-6,
        vanishing_sustained_steps=3,
        hook_activations=True,
        hook_linear_layers=False,
        dead_neuron_threshold=0.99,
    )
    return _train_loop(
        model,
        features,
        targets,
        steps=steps,
        lr=1e-3,
        config=config,
        scenario="vanishing-grad",
    )


def run_nan_inf(steps: int = 16) -> StabilityReport:
    torch.manual_seed(4)
    features, targets = _regression_batch(seed=4)
    model = _mlp()
    poison_at = max(steps // 2, 8)

    def inject(step: int, module: nn.Module, _xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        if step == poison_at:
            with torch.no_grad():
                first = next(module.parameters())
                first.view(-1)[0] = float("nan")
        return yb

    return _train_loop(
        model,
        features,
        targets,
        steps=steps,
        lr=1e-2,
        config=SentinelConfig(),
        scenario="nan-inf",
        on_step=inject,
    )


def run_dead_neurons(steps: int = 16) -> StabilityReport:
    torch.manual_seed(5)
    features, targets = _regression_batch(seed=5)
    model = nn.Sequential(
        nn.Linear(8, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    with torch.no_grad():
        model[0].weight.normal_(mean=0.0, std=0.05)
        model[0].bias.fill_(-25.0)
        model[2].weight.normal_(mean=0.0, std=0.05)
        model[2].bias.zero_()
    config = SentinelConfig(
        dead_neuron_threshold=0.5,
        dead_neuron_patience=3,
        hook_linear_layers=False,
    )
    return _train_loop(
        model,
        features,
        targets,
        steps=steps,
        lr=1e-3,
        config=config,
        scenario="dead-neurons",
    )


SCENARIOS: dict[str, ScenarioSpec] = {
    "healthy": ScenarioSpec(
        name="healthy",
        description="Stable MLP regression on CPU; expect no critical alerts.",
        runner=run_healthy,
    ),
    "loss-spike": ScenarioSpec(
        name="loss-spike",
        description="Inject a sudden target shift that produces a real loss spike.",
        runner=run_loss_spike,
    ),
    "exploding-grad": ScenarioSpec(
        name="exploding-grad",
        description="Train with large weights, targets, and loss scale to explode gradients.",
        runner=run_exploding_grad,
    ),
    "vanishing-grad": ScenarioSpec(
        name="vanishing-grad",
        description="Deep sigmoid MLP with tiny initialization to vanish gradients.",
        runner=run_vanishing_grad,
    ),
    "nan-inf": ScenarioSpec(
        name="nan-inf",
        description="Poison a weight with NaN mid-run and emit critical numeric alerts.",
        runner=run_nan_inf,
    ),
    "dead-neurons": ScenarioSpec(
        name="dead-neurons",
        description="Force ReLU units into a persistently inactive regime via large negative bias.",
        runner=run_dead_neurons,
    ),
}


def run_scenario(name: str, steps: int | None = None) -> StabilityReport:
    if name not in SCENARIOS:
        known = ", ".join(SCENARIOS)
        raise KeyError(f"Unknown scenario '{name}'. Choose one of: {known}")
    spec = SCENARIOS[name]
    if steps is None:
        return spec.runner()
    return spec.runner(steps)


def run_all_scenarios(steps: int | None = None) -> list[StabilityReport]:
    return [run_scenario(name, steps=steps) for name in SCENARIOS]
