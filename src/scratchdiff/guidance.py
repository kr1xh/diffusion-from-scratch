"""Classifier-free guidance and the label dropout that trains for it.

`scale` is the DiT convention, eps_uncond + scale * (eps_cond - eps_uncond). The CFG paper's weight w (its Eq. 6,
(1 + w) * eps_cond - w * eps_uncond) is the same function with scale = 1 + w, so scale 1 means no guidance.
The null label is the extra class index n_classes; valid labels run from 0 to `null` inclusive.
"""

import math

import numpy as np

from scratchdiff.samplers import ModelFn


def _check_null(null) -> int:
    if isinstance(null, bool) or not isinstance(null, (int, np.integer)) or not 0 <= null <= np.iinfo(np.int64).max:
        raise ValueError(f"null must be a non-negative integer that fits int64, got {null!r}")
    return int(null)  # a NumPy unsigned null would turn the labels into float64


def _check_number(value, name, upper=math.inf) -> float:
    ok = not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))
    try:
        number = float(value) if ok else math.nan
    except OverflowError:  # an int too big for a float
        number = math.nan
    if not (math.isfinite(number) and 0 <= number <= upper):  # also false for NaN
        raise ValueError(f"{name} must be a finite number from 0 to {upper}, got {value!r}")
    return number  # a plain float, so a float32 batch is not widened by a NumPy float64


def _check_labels(y, null) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"labels must be a 1-D integer array, got shape {y.shape} and dtype {y.dtype}")
    if y.size and (y.min() < 0 or y.max() > null):
        raise ValueError(f"labels must lie in 0..{null}")
    return y.astype(np.int64)


def guided(model_fn: ModelFn, scale: float, null: int) -> ModelFn:
    """One batched model call of 2B rows: the real labels, then the null label for the same x and t."""
    null = _check_null(null)
    scale = _check_number(scale, "scale")
    if scale == 1:
        return model_fn

    def fn(x, t, y):
        x, t, y = np.asarray(x), np.asarray(t), _check_labels(y, null)
        n = len(x)
        if len(y) != n:
            raise ValueError(f"labels must hold one label per sample ({n}), got {len(y)}")
        if t.shape != (n,):
            raise ValueError(f"timesteps must hold one value per sample ({n},), got shape {t.shape}")
        out = np.asarray(model_fn(np.concatenate([x, x]), np.concatenate([t, t]),
                                  np.concatenate([y, np.full(n, null, dtype=np.int64)])))
        if out.shape != (2 * n,) + x.shape[1:]:
            raise ValueError(f"guided model output has shape {out.shape}, expected {(2 * n,) + x.shape[1:]}")
        cond, uncond = out[:n], out[n:]
        return uncond + scale * (cond - uncond)

    return fn


def drop_labels(y, p_uncond: float, null: int, rng) -> np.ndarray:
    """A new int64 array where each label is replaced by `null` with probability p_uncond."""
    null = _check_null(null)
    p_uncond = _check_number(p_uncond, "p_uncond", upper=1)
    y = _check_labels(y, null)
    return np.where(rng.random(len(y)) < p_uncond, null, y)
