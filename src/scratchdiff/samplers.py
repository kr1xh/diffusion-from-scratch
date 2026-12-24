"""DDIM and ancestral samplers for a noise-predicting model.

A model is any function fn(x, t, y) -> eps, with x a float32 batch (B, C, H, W), t the (B,) integer schedule
indices and y the (B,) integer labels. Time runs from index T - 1 (noise) down to 0 (data); index -1 stands for
the clean image, where alpha_bar is 1.
"""

import math
from collections.abc import Callable

import numpy as np

from scratchdiff.process import eps_from_x0, posterior, x0_from_eps
from scratchdiff.schedule import Schedule

ModelFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def ddim_timesteps(T: int, steps: int, kind: str = "linear") -> np.ndarray:
    """Ascending unique schedule indices in [0, T - 1], `steps` of them, ending at T - 1.

    The DDIM paper leaves the spacing open, so these two recipes are this project's own choice.
    """
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1 or steps > T:
        raise ValueError(f"steps must be an integer in 1..{T}, got {steps!r}")
    if kind not in ("linear", "quadratic"):
        raise ValueError(f"unknown timestep spacing {kind!r}, use 'linear' or 'quadratic'")
    if steps == 1:
        return np.array([T - 1], dtype=np.int64)
    grid = np.linspace(0, T - 1, steps) if kind == "linear" else np.linspace(0, np.sqrt(T - 1), steps) ** 2
    ts = np.rint(grid).astype(np.int64)
    if np.any(np.diff(ts) <= 0):
        raise ValueError(f"{steps} {kind} steps out of {T} repeat a timestep after rounding")
    return ts


def ddim_sigma(s: Schedule, t, t_prev, eta: float):
    """DDIM Eq. 16. eta = 0 is deterministic and eta = 1 has the DDPM posterior variance."""
    t, t_prev = np.asarray(t), np.asarray(t_prev)
    if not (np.issubdtype(t.dtype, np.integer) and np.issubdtype(t_prev.dtype, np.integer)):
        raise ValueError("timesteps must be integers")
    if np.any(t < 0) or np.any(t >= s.T) or np.any(t_prev < -1) or np.any(t_prev >= t):
        raise ValueError(f"need 0 <= t < {s.T} and -1 <= t_prev < t")
    if not 0 <= eta <= 1:
        raise ValueError(f"eta must lie in [0, 1], got {eta}")
    ab = s.alpha_bar[t]
    ab_prev = np.where(t_prev < 0, 1.0, s.alpha_bar[np.maximum(t_prev, 0)])  # index -1 would wrap around
    return eta * np.sqrt((1 - ab_prev) / (1 - ab)) * np.sqrt(1 - ab / ab_prev)


def ddim_step(s: Schedule, x_t, eps, t: int, t_prev: int, eta: float, noise, clip: bool):
    """One DDIM update (Eq. 12) from schedule index t to t_prev, the same for the whole batch."""
    sigma = float(ddim_sigma(s, t, t_prev, eta))
    ab_prev = 1.0 if t_prev < 0 else float(s.alpha_bar[t_prev])
    steps = np.full(len(x_t), t, dtype=np.int64)
    x0 = x0_from_eps(s, x_t, steps, eps)
    if clip:
        x0 = np.clip(x0, -1.0, 1.0)
        eps = eps_from_x0(s, x_t, steps, x0)
    direction = math.sqrt(max(1 - ab_prev - sigma**2, 0.0))  # python floats keep a float32 batch float32
    return math.sqrt(ab_prev) * x0 + direction * eps + sigma * noise


def _labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"labels must be a 1-D integer array with one entry per sample ({n}), got {y.dtype} {y.shape}")
    return y


def _start(shape, y, rng):
    shape = tuple(shape)
    if len(shape) < 1 or any(d < 1 for d in shape):
        raise ValueError(f"shape must be a batch shape with positive sizes, got {shape}")
    rng = np.random.default_rng() if rng is None else rng
    return _labels(y, shape[0]), rng.standard_normal(shape).astype(np.float32), rng


def _predict(model_fn, x, t, y):
    eps = np.asarray(model_fn(x, np.full(len(x), t, dtype=np.int64), y))
    if eps.shape != x.shape:
        raise ValueError(f"model output has shape {eps.shape}, expected {x.shape}")
    if not np.all(np.isfinite(eps)):
        raise FloatingPointError(f"model returned non-finite values at step {t}")
    return eps


def sample_ddim(model_fn: ModelFn, s: Schedule, shape, y, steps: int, eta: float = 0.0, rng=None, clip: bool = True,
                kind: str = "linear") -> np.ndarray:
    if not 0 <= eta <= 1:  # fail before the first model call; also false for NaN
        raise ValueError(f"eta must lie in [0, 1], got {eta}")
    ts = ddim_timesteps(s.T, steps, kind)
    y, x, rng = _start(shape, y, rng)
    for i in range(steps - 1, -1, -1):
        t, t_prev = int(ts[i]), int(ts[i - 1]) if i > 0 else -1
        eps = _predict(model_fn, x, t, y)
        noise = rng.standard_normal(x.shape).astype(np.float32) if eta > 0 and t_prev >= 0 else 0.0
        x = ddim_step(s, x, eps, t, t_prev, eta, noise, clip).astype(np.float32)
    return x


def sample_ancestral(model_fn: ModelFn, s: Schedule, shape, y, rng, clip: bool = True) -> np.ndarray:
    """DDPM sampling over all T steps, with the posterior mean and variance and no noise on the last step."""
    y, x, rng = _start(shape, y, rng)
    for t in range(s.T - 1, -1, -1):
        steps = np.full(len(x), t, dtype=np.int64)
        x0 = x0_from_eps(s, x, steps, _predict(model_fn, x, t, y))
        if clip:
            x0 = np.clip(x0, -1.0, 1.0)
        mean, var = posterior(s, x0, x, steps)
        if t > 0:
            mean = mean + np.sqrt(var) * rng.standard_normal(x.shape).astype(np.float32)
        x = mean.astype(np.float32)
    return x
