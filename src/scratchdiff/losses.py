"""Training batches for the two objectives, and the loss.

Noise is drawn in the dtype of the images (float64 for integer images, so it is never truncated).
"""

import numpy as np

from scratchdiff.process import TIME_SCALE, flow_path, flow_target, q_sample
from scratchdiff.schedule import Schedule
from scratchgpt.tensor import Tensor


def _batch(x, name):
    x = np.asarray(x)
    if x.ndim < 1 or len(x) == 0:
        raise ValueError(f"{name} must be a non-empty batch (B, ...), got shape {x.shape}")
    return x


def _noise(rng, x):
    return rng.standard_normal(x.shape).astype(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64)


def eps_batch(s: Schedule, x0, rng):
    """(x_t, t, noise) with one uniform schedule index in [0, T) per image; the model learns to predict `noise`."""
    x0 = _batch(x0, "x0")
    t = rng.integers(0, s.T, size=len(x0))
    noise = _noise(rng, x0)
    return q_sample(s, x0, t, noise), t, noise


def flow_batch(x_data, rng):
    """(x_t, t_scaled, target) with t ~ U[0, 1) per image and t_scaled = t * TIME_SCALE; target = data - noise."""
    x = _batch(x_data, "x_data")
    t = rng.random(len(x))
    noise = _noise(rng, x)
    return flow_path(noise, x, t), t * TIME_SCALE, flow_target(noise, x)


def mse(pred: Tensor, target: np.ndarray) -> Tensor:
    """Mean over all elements. Shapes must match, so a (B, 1) target cannot broadcast against (B, N)."""
    target = np.asarray(target)
    if pred.data.shape != target.shape:
        raise ValueError(f"mse needs matching shapes, got {pred.data.shape} and {target.shape}")
    return ((pred - target) ** 2).mean()
