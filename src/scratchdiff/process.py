"""Forward process, noise and data conversions, and the straight flow path.

Timesteps are integer arrays of shape (B,) holding schedule indices 0 to T - 1.
Arrays are batches (B, ...); every per-sample coefficient is reshaped to (B, 1, ...).
"""

import numpy as np

from scratchdiff.schedule import Schedule

TIME_SCALE = 1000.0  # flow time in [0, 1] is multiplied by this before the timestep embedder, matching T = 1000


def _arrays(*xs):
    xs = [np.asarray(x) for x in xs]
    if xs[0].ndim < 1:
        raise ValueError("expected a batch of arrays, got a scalar")
    if any(x.shape != xs[0].shape for x in xs):
        raise ValueError(f"arrays must have the same shape, got {[x.shape for x in xs]}")
    dtype = np.result_type(*xs)
    return xs, dtype if np.issubdtype(dtype, np.floating) else np.float64


def _setup(s: Schedule, t, *xs):
    xs, dtype = _arrays(*xs)
    t = np.asarray(t)
    if not np.issubdtype(t.dtype, np.integer):
        raise ValueError(f"timesteps must be integers, got dtype {t.dtype}")
    if t.shape != (len(xs[0]),):
        raise ValueError(f"expected one timestep per sample in the batch {(len(xs[0]),)}, got shape {t.shape}")
    if t.size and (t.min() < 0 or t.max() >= s.T):
        raise ValueError(f"timesteps must lie in the range [0, {s.T - 1}]")
    shape = (-1,) + (1,) * (xs[0].ndim - 1)

    def coef(a):
        return a[t].astype(dtype).reshape(shape)

    return coef, xs


def q_sample(s: Schedule, x0, t, noise):
    """x_t = sqrt(ab) x0 + sqrt(1 - ab) noise."""
    c, (x0, noise) = _setup(s, t, x0, noise)
    return c(s.sqrt_ab) * x0 + c(s.sqrt_1m_ab) * noise


def eps_from_x0(s: Schedule, x_t, t, x0):
    c, (x_t, x0) = _setup(s, t, x_t, x0)
    return (x_t - c(s.sqrt_ab) * x0) / c(s.sqrt_1m_ab)


def x0_from_eps(s: Schedule, x_t, t, eps):
    c, (x_t, eps) = _setup(s, t, x_t, eps)
    return (x_t - c(s.sqrt_1m_ab) * eps) / c(s.sqrt_ab)


def posterior(s: Schedule, x0, x_t, t):
    """Mean and variance of q(x_{t-1} | x_t, x0). The variance has shape (B, 1, ...)."""
    c, (x0, x_t) = _setup(s, t, x0, x_t)
    return c(s.posterior_coef_x0) * x0 + c(s.posterior_coef_xt) * x_t, c(s.posterior_variance)


def flow_path(x_noise, x_data, t):
    """(1 - t) noise + t data, with t in [0, 1] per sample: t = 0 is the noise and t = 1 is the data."""
    (x_noise, x_data), dtype = _arrays(x_noise, x_data)
    t = np.asarray(t)
    if not np.issubdtype(t.dtype, np.number):
        raise ValueError(f"flow times must be numbers, got dtype {t.dtype}")
    t = t.astype(np.float64)
    if t.shape != (len(x_noise),):
        raise ValueError(f"expected one time per sample in the batch {(len(x_noise),)}, got shape {t.shape}")
    if not np.all((t >= 0) & (t <= 1)):  # also false for NaN
        raise ValueError("flow times must be between 0 and 1")
    t = t.astype(dtype).reshape((-1,) + (1,) * (x_noise.ndim - 1))
    return (1 - t) * x_noise + t * x_data


def flow_target(x_noise, x_data):
    """The velocity the model learns: the straight line from noise to data."""
    (x_noise, x_data), dtype = _arrays(x_noise, x_data)
    return x_data.astype(dtype) - x_noise.astype(dtype)  # unsigned images would wrap around otherwise
