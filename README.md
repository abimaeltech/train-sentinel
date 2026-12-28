# train-sentinel

Real-time stability monitoring for PyTorch training loops. `train-sentinel` watches loss, gradients, parameters, and activations on every step, then turns failures into severity-ranked alerts and a concrete checkpoint rollback recommendation.

Use it when a run can silently degrade: a sudden loss spike, exploding or vanishing gradients, NaN/Inf contamination, or ReLU units that stop firing. The library attaches to a live `nn.Module`, inspects real tensors after `forward()` / `backward()`, and reports what broke, where it broke, and which healthy checkpoint to restore.

## Architecture

```mermaid
flowchart LR
    Loop[Training loop] --> Sentinel[TrainingSentinel]
    Model[nn.Module] --> Hooks[Forward hooks]
    Hooks --> Dead[Dead neuron monitor]
    Sentinel --> Loss[Loss spike detector]
    Sentinel --> Grad[Gradient monitor]
    Sentinel --> Num[NaN / Inf guard]
    Sentinel --> Dead
    Loss --> Engine[Alert engine]
    Grad --> Engine
    Num --> Engine
    Dead --> Engine
    Engine --> Ckpt[Checkpoint advisor]
    Ckpt --> Report[Stability report]
    CLI[train-sentinel CLI] --> Scenarios[CPU scenarios]
    Scenarios --> Sentinel
```

`TrainingSentinel` is the integration point. Loss values are scored with a rolling z-score and an EMA deviation test. After `backward()`, global and per-layer gradient L2 norms are compared with exploding and vanishing thresholds. A numeric guard inspects loss, gradients, and weights for NaN/Inf. Forward hooks measure persistently inactive units on activation and linear layers. The alert engine aggregates findings and the checkpoint advisor recommends the latest healthy snapshot plus remediations such as learning-rate reduction or gradient clipping.

## Features

- **Loss spike detection** with configurable warmup, rolling z-score, and EMA relative deviation.
- **Exploding and vanishing gradients** from real post-`backward()` L2 norms, globally and per layer, with sustained-step rules.
- **NaN / Inf guard** that emits critical alerts naming the offending parameter or gradient tensors.
- **Dead neuron detection** via real PyTorch forward hooks on ReLU-like activations and linear/conv layers.
- **Checkpoint rollback advice** that tracks registered healthy checkpoints and returns the restore target, reason, and remediations.
- **CLI scenarios** that run actual CPU training: healthy, loss spike, exploding gradients, vanishing gradients, NaN/Inf, and dead neurons.

## Installation

Requires Python 3.11+ and PyTorch 2.1+.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

From a clone of this repository:

```bash
git clone https://github.com/abimaeltech/train-sentinel.git
cd train-sentinel
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

## Python API

```python
import torch
from torch import nn

from train_sentinel import SentinelConfig, TrainingSentinel

torch.manual_seed(0)
features = torch.randn(64, 8)
targets = features @ torch.randn(8, 1)
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
criterion = nn.MSELoss()

sentinel = TrainingSentinel(model, SentinelConfig(warmup_steps=8))
sentinel.attach()
try:
    for step in range(24):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features), targets)
        sentinel.observe_loss(loss, step)
        loss.backward()
        sentinel.observe_gradients(step)
        optimizer.step()
        sentinel.observe_parameters(step)
        result = sentinel.step_end(step, loss=loss)
        if step % 4 == 0:
            sentinel.register_checkpoint(f"ckpt-{step}", step, metrics={"loss": result.loss})
        if not result.healthy:
            break
finally:
    sentinel.detach()

report = sentinel.report()
print(report.healthy, report.rollback)
```

`TrainingSentinel` is also a context manager, so hooks are removed even if the loop raises:

```python
with TrainingSentinel(model) as sentinel:
    ...
```

## CLI

```bash
train-sentinel --help
train-sentinel scenarios
train-sentinel run --scenario healthy
train-sentinel run --scenario loss-spike --json
train-sentinel run --all
```

Each `run` command executes a real CPU PyTorch training loop. Nothing in the scenario path is mocked: losses, gradients, NaNs, and dead ReLU units come from actual `forward()` / `backward()` / `optimizer.step()` calls.

## CPU verification

The outputs below were captured from this repository on CPU with PyTorch 2.16.0.

### Healthy run

```text
$ train-sentinel run --scenario healthy
train-sentinel stability report [healthy]
=========================================
steps: 24
healthy: true
last_healthy_step: 23
alerts: info=0 warning=0 critical=0
kinds: none
findings: none
checkpoints:
  - healthy-ckpt-init @ step -1 (healthy)
  - healthy-ckpt-0 @ step 0 (healthy)
  - healthy-ckpt-4 @ step 4 (healthy)
  - healthy-ckpt-8 @ step 8 (healthy)
  - healthy-ckpt-12 @ step 12 (healthy)
  - healthy-ckpt-16 @ step 16 (healthy)
  - healthy-ckpt-20 @ step 20 (healthy)
rollback: none
```

### Injected loss spike

A mid-run target shift produced a real loss of `62379.7`. Both detectors fired, gradients exploded on the same step, and the advisor recommended the last healthy checkpoint before the spike.

```text
$ train-sentinel run --scenario loss-spike
train-sentinel stability report [loss-spike]
============================================
steps: 24
healthy: false
last_healthy_step: 23
alerts: info=0 warning=0 critical=3
kinds: exploding_gradient=1, loss_spike_ema=1, loss_spike_zscore=1
findings:
  - [critical] step 12 loss_spike_zscore: Loss spike detected by rolling z-score at step 12: loss=62379.7, z=40980.766, threshold=3.500
  - [critical] step 12 loss_spike_ema: Loss spike detected by EMA deviation at step 12: loss=62379.7, ema=9.75085, relative=6396.355, threshold=1.500
  - [critical] step 12 exploding_gradient: Exploding gradients at step 12: global L2=1110.62, threshold=50
...
rollback: loss-spike-ckpt-8 @ step 8
  reason: Critical alerts began at step 12. Roll back to healthy checkpoint 'loss-spike-ckpt-8' saved at step 8.
```

### Exploding gradients

```text
$ train-sentinel run --scenario exploding-grad
alerts: info=0 warning=0 critical=16
kinds: exploding_gradient=16
  - [critical] step 0 exploding_gradient: Exploding gradients at step 0: global L2=1.44219e+06, threshold=20
rollback: exploding-grad-ckpt-init @ step -1
  reason: Critical alerts began at step 0. Roll back to healthy checkpoint 'exploding-grad-ckpt-init' saved at step -1.
    - Enable gradient clipping (for example max-norm 1.0).
    - Lower the learning rate and re-check weight initialization.
```

### Vanishing gradients

A deep sigmoid MLP with tiny initialization kept early-layer L2 norms below `1e-6` while the global norm stayed moderate. The monitor flagged the per-layer collapse after the sustained-step window.

```text
$ train-sentinel run --scenario vanishing-grad
healthy: true
alerts: info=0 warning=14 critical=0
kinds: vanishing_gradient=14
  - [warning] step 2 vanishing_gradient: Vanishing per-layer gradients at step 2: global L2=0.705867 held for 3 steps (threshold=1e-06)
rollback: none
```

Vanishing-gradient findings are warnings, so the run is not marked unhealthy unless a critical alert also appears.

### NaN / Inf

A weight was poisoned with NaN at step 8. The guard reported non-finite loss, gradients, and parameters, naming layers `0.weight`, `0.bias`, `2.weight`, `2.bias`, `4.weight`, and `4.bias`.

```text
$ train-sentinel run --scenario nan-inf
healthy: false
last_healthy_step: 7
alerts: info=0 warning=0 critical=24
kinds: nan_inf_grad=8, nan_inf_loss=8, nan_inf_param=8
  - [critical] step 8 nan_inf_loss: Non-finite loss at step 8: nan (nan)
  - [critical] step 8 nan_inf_grad: Non-finite gradients at step 8 in: 0.weight, 0.bias, 2.weight, 2.bias, 4.weight, 4.bias
  - [critical] step 8 nan_inf_param: Non-finite parameters at step 8 in: 0.weight, 0.bias, 2.weight, 2.bias, 4.weight, 4.bias
rollback: nan-inf-ckpt-4 @ step 4
  reason: Critical alerts began at step 8. Roll back to healthy checkpoint 'nan-inf-ckpt-4' saved at step 4.
```

### Dead neurons

A ReLU layer with a large negative bias stayed 100% inactive. Hooks measured that persistence and the advisor recommended rolling back.

```text
$ train-sentinel run --scenario dead-neurons
healthy: false
alerts: info=0 warning=13 critical=14
kinds: dead_neurons=14, vanishing_gradient=13
  - [critical] step 2 dead_neurons: Dead neurons at step 2 in '1': 100.0% persistently inactive (threshold=50.0%)
rollback: dead-neurons-ckpt-0 @ step 0
  reason: Critical alerts began at step 2. Roll back to healthy checkpoint 'dead-neurons-ckpt-0' saved at step 0.
    - Re-initialize the affected layers or switch to a leaky activation.
```

Fully inactive ReLU units also starve the preceding linear layer of gradient, so the same run reports vanishing per-layer gradients.

## Project structure

```text
train-sentinel/
├── LICENSE
├── README.md
├── pyproject.toml
├── src/train_sentinel/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── sentinel.py
│   ├── loss.py
│   ├── gradients.py
│   ├── numerics.py
│   ├── dead_neurons.py
│   ├── checkpoints.py
│   ├── report.py
│   ├── scenarios.py
│   └── types.py
└── tests/
    ├── test_loss_spikes.py
    ├── test_gradients.py
    ├── test_nan_inf.py
    ├── test_dead_neurons.py
    ├── test_checkpoints.py
    ├── test_sentinel.py
    ├── test_cli.py
    └── test_edge_cases.py
```

## Development

```bash
pytest -q
ruff check .
ruff format --check .
```

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Abimael Silva.
