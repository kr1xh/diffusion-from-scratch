"""Time one training step: noise, forward, loss, backward, AdamW, EMA.

The noise schedule arrives later, so the step uses random timesteps, an epsilon target
and a mean squared error on the DiT output. The cost is what matters here, not the loss.
"""

import argparse
import json
import os
import platform
import statistics
import time

import numpy as np
from scratchgpt.optim import AdamW
from scratchgpt.tensor import Tensor

from scratchdiff.ema import EMA
from scratchdiff.nn import DiT, DiTConfig


def measure(cfg: DiTConfig, batch: int, steps: int, repeats: int, seed: int = 0) -> dict:
    if steps < 1 or repeats < 1 or batch < 1:
        raise ValueError("batch, steps and repeats must be at least 1")
    rng = np.random.default_rng(seed)
    model = DiT(cfg, rng=rng)
    params = [p for _, p in model.named_parameters()]
    opt = AdamW(params, lr=1e-4)
    ema = EMA(model)
    shape = (batch, cfg.channels, cfg.image_size, cfg.image_size)

    def step() -> None:
        x = rng.standard_normal(shape).astype(np.float32)
        eps = rng.standard_normal(shape).astype(np.float32)
        t = rng.integers(0, 1000, batch).astype(np.float64)
        y = rng.integers(0, cfg.n_classes + 1, batch)
        opt.zero_grad()
        out = model(x + eps, t, y)
        diff = out - Tensor(eps)
        (diff * diff).mean().backward()
        opt.step()
        ema.update()

    step()  # warm-up: allocations, first-touch and optimizer state
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(steps):
            step()
        times.append((time.perf_counter() - start) / steps * 1000)
    return {
        "ms_per_step": min(times),
        "median_ms_per_step": statistics.median(times),
        "params": model.num_parameters(),
        "tokens": (cfg.image_size // cfg.patch) ** 2,
        "batch": batch,
    }


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu": platform.processor(),
        "logical_cores": os.cpu_count(),
        "blas_threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    cfg = DiTConfig(d_model=a.d_model, n_layer=a.n_layer, n_head=a.n_head)
    print(json.dumps({"config": a.__dict__, **measure(cfg, a.batch, a.steps, a.repeats), "env": environment()}, indent=2))


if __name__ == "__main__":
    main()
