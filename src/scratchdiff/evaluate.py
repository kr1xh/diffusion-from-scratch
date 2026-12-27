"""Scores: the Fréchet distance between feature statistics (FID-M) and bits per dimension from the DDPM bound.

NumPy only. The matrix square root of a symmetric matrix comes from `numpy.linalg.eigh`, so a singular covariance
(fewer samples than feature dimensions) gives a finite result.
"""

import math

import numpy as np

from scratchdiff.process import posterior, q_sample, x0_from_eps
from scratchdiff.schedule import Schedule


def _finite(a, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def gaussian_stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean (D,) and unbiased covariance (D, D) of features of shape (N, D). Needs N >= 2 and D >= 1."""
    feats = _finite(feats, "feats")
    if feats.ndim != 2 or feats.shape[0] < 2 or feats.shape[1] < 1:
        raise ValueError(f"feats must have shape (N, D) with N >= 2 and D >= 1, got {feats.shape}")
    mu = feats.mean(axis=0)
    centred = feats - mu
    return mu, centred.T @ centred / (len(feats) - 1)


def _sqrt_psd(m: np.ndarray) -> np.ndarray:
    """Square root of a symmetric positive semi-definite matrix; eigenvalues that rounding left below 0 count as 0."""
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def frechet_distance(mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray) -> float:
    """|mu1 - mu2|^2 + tr(cov1) + tr(cov2) - 2 tr((cov1^(1/2) cov2 cov1^(1/2))^(1/2)), never below 0."""
    mu1, cov1, mu2, cov2 = (_finite(a, n) for a, n in ((mu1, "mu1"), (cov1, "cov1"), (mu2, "mu2"), (cov2, "cov2")))
    d = mu1.shape[0] if mu1.ndim == 1 else -1
    if not (mu1.shape == mu2.shape == (d,) and cov1.shape == cov2.shape == (d, d)):
        raise ValueError(f"expected mean vectors (D,) and covariances (D, D), got shapes {mu1.shape}, {cov1.shape}, {mu2.shape}, {cov2.shape}")
    root = _sqrt_psd(cov1)
    inner = root @ cov2 @ root  # symmetric and positive semi-definite; its square root's trace is the cross term
    cross = np.sqrt(np.clip(np.linalg.eigvalsh((inner + inner.T) / 2), 0.0, None)).sum()
    return float(max(0.0, np.sum((mu1 - mu2) ** 2) + np.trace(cov1) + np.trace(cov2) - 2.0 * cross))


def fid_m(feats_a: np.ndarray, feats_b: np.ndarray) -> float:
    """Fréchet distance between Gaussians fitted to two feature sets of shape (N, D) and (M, D)."""
    a, b = np.asarray(feats_a), np.asarray(feats_b)
    if a.ndim == 2 and b.ndim == 2 and a.shape[1] != b.shape[1]:
        raise ValueError(f"the feature sets must have the same width, got {a.shape[1]} and {b.shape[1]}")
    return frechet_distance(*gaussian_stats(a), *gaussian_stats(b))

# ---- bits per dimension: the DDPM variational bound with the discrete decoder ----

LN2 = math.log(2.0)
_HALF_BIN = 1.0 / 255.0  # the 256 levels sit 2/255 apart on [-1, 1]
_P_FLOOR = 1e-12  # a probability below this counts as this, so a bin far in a tail cannot give an infinite loss
_erf = np.vectorize(math.erf, otypes=[np.float64])


def _cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(z / math.sqrt(2.0)))


def gaussian_kl(mean1, logvar1, mean2, logvar2) -> np.ndarray:
    """KL(N(mean1, e^logvar1) || N(mean2, e^logvar2)) in nats, elementwise."""
    mean1, logvar1, mean2, logvar2 = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (mean1, logvar1, mean2, logvar2)))
    return 0.5 * (logvar2 - logvar1 + np.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * np.exp(-logvar2) - 1.0)


def discretized_gaussian_nll(x, mean, log_scale) -> np.ndarray:
    """-log of the probability that N(mean, e^(2 log_scale)) puts in the bin of width 2/255 around each level `x` of the grid.

    The two end bins are open: the one at -1 takes everything below it and the one at 1 everything above.
    """
    x, mean, log_scale = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (x, mean, log_scale)))
    inv = np.exp(-log_scale)
    centred = x - mean
    upper, lower = _cdf((centred + _HALF_BIN) * inv), _cdf((centred - _HALF_BIN) * inv)
    p = np.where(x < -0.999, upper, np.where(x > 0.999, _cdf(-(centred - _HALF_BIN) * inv), upper - lower))
    return -np.log(np.maximum(p, _P_FLOOR))


def _check_grid(x0: np.ndarray) -> None:
    k = (x0 + 1.0) * 127.5
    on_grid = np.isfinite(k) & (np.abs(x0 - (np.round(k) / 127.5 - 1.0)) <= 1e-4) & (np.round(k) >= 0) & (np.round(k) <= 255)
    if not np.all(on_grid):
        raise ValueError("x0 must lie on the 256-level grid k / 127.5 - 1 (k = 0 to 255) to within 1e-4")


def _model_mean(model_fn, s: Schedule, x_t, t, y) -> np.ndarray:
    """Mean of p(x_{t-1} | x_t): the posterior mean with the data estimated from the model's noise estimate."""
    eps = np.asarray(model_fn(x_t, t, y), dtype=np.float64)
    if eps.shape != x_t.shape:
        raise ValueError(f"the model must return noise of shape {x_t.shape}, got {eps.shape}")
    return posterior(s, x0_from_eps(s, x_t, t, eps), x_t, t)[0]


def vlb_terms(model_fn, s: Schedule, x0, y, rng, t_per_image: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The terms of the bound for each image, in nats summed over pixels: (prior (B,), decoder (B,), intermediate (B, t_per_image)).

    The decoder is the t = 0 step. Each image draws `t_per_image` of the schedule indices 1 .. T - 1 without replacement for
    the intermediate terms, with the variance fixed to `s.posterior_log_variance`. `model_fn(x_t, t, y)` returns the noise estimate.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    y = np.asarray(y)
    if x0.ndim < 2 or len(x0) == 0:
        raise ValueError(f"x0 must be a non-empty batch of images (B, ...), got shape {x0.shape}")
    if y.shape != (len(x0),):
        raise ValueError(f"expected one label per image, {len(x0)} labels, got shape {y.shape}")
    if not 1 <= t_per_image <= s.T - 1:
        raise ValueError(f"t_per_image must lie between 1 and T - 1 = {s.T - 1}, got {t_per_image}")
    _check_grid(x0)
    b, pixels = len(x0), tuple(range(1, x0.ndim))
    ab = s.alpha_bar[-1]
    prior = gaussian_kl(np.sqrt(ab) * x0, np.log(1.0 - ab), 0.0, 0.0).sum(axis=pixels)
    t0 = np.zeros(b, dtype=np.int64)
    x_t = q_sample(s, x0, t0, rng.standard_normal(x0.shape))
    mean0 = _model_mean(model_fn, s, x_t, t0, y)
    decoder = discretized_gaussian_nll(x0, mean0, 0.5 * s.posterior_log_variance[0]).sum(axis=pixels)
    steps = np.stack([rng.permutation(s.T - 1)[:t_per_image] for _ in range(b)]) + 1
    kl = np.empty((b, t_per_image))
    for j in range(t_per_image):
        t = steps[:, j]
        x_t = q_sample(s, x0, t, rng.standard_normal(x0.shape))
        log_var = s.posterior_log_variance[t].reshape((-1,) + (1,) * (x0.ndim - 1))
        kl[:, j] = gaussian_kl(posterior(s, x0, x_t, t)[0], log_var, _model_mean(model_fn, s, x_t, t, y), log_var).sum(axis=pixels)
    return prior, decoder, kl


def bits_per_dim(model_fn, s: Schedule, x0, y, rng, t_per_image: int = 20) -> float:
    """Bits per dimension of `x0` (images on the 256-level grid, labels `y`) under the bound, for a noise-prediction model.

    prior + decoder + (T - 1) / t_per_image times the sampled intermediate terms, averaged over images and divided by the
    number of dimensions and by ln 2. `model_fn` gets float64 noisy images and casts them to its own dtype. Score
    held-out images only, and the same images and count every time models are compared.
    """
    prior, decoder, kl = vlb_terms(model_fn, s, x0, y, rng, t_per_image)
    dims = np.asarray(x0)[0].size
    return float(np.mean(prior + decoder + (s.T - 1) / t_per_image * kl.sum(axis=1)) / (dims * LN2))

# ---- nearest-neighbour distance ----


def _as_rows(a, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim < 2 or len(a) == 0:
        raise ValueError(f"{name} must be a non-empty batch of images or vectors (N, ...), got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a.reshape(len(a), -1)


def nearest_distance(queries, reference, chunk: int = 256) -> np.ndarray:
    """Euclidean distance from each flattened query to its nearest reference row, as a float64 vector (len(queries),).

    Queries go through in blocks of `chunk` rows, so memory holds one (chunk, len(reference)) matrix of scores at a time
    (about 123 MB at chunk 256 against 60000 rows). The nearest row is found with a squared-norm shortcut and its distance is then recomputed from the difference, so a
    query that is a row of the reference gets exactly 0.
    """
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError(f"chunk must be an integer of at least 1, got {chunk!r}")
    q, r = _as_rows(queries, "queries"), _as_rows(reference, "reference")
    if q.shape[1] != r.shape[1]:
        raise ValueError(f"queries and reference must have the same width, got {q.shape[1]} and {r.shape[1]}")
    r_sq = np.einsum("ij,ij->i", r, r)
    out = np.empty(len(q))
    buf = np.empty((min(chunk, len(q)), len(r)))  # the one block of scores that is ever held
    for i in range(0, len(q), chunk):
        block = q[i:i + chunk]
        scores = buf[:len(block)]
        np.matmul(block, r.T, out=scores)
        scores *= -2.0
        scores += r_sq  # the query's own squared norm is the same for every row, so it is left out
        nearest = scores.argmin(axis=1)
        out[i:i + chunk] = np.linalg.norm(block - r[nearest], axis=1)
    return out


def nn_report(samples, train, test) -> dict[str, float]:
    """How close samples sit to the training set against how close real test images do.

    `share_below_test_p1` is the share of samples nearer to the training set than the first percentile of the test
    images' own nearest distances. About 0.01 means samples are as far from training images as new real ones are.
    	est_p1 is that threshold. At 0 the strict comparison finds nothing, so the share says nothing.
    """
    d_samples, d_test = nearest_distance(samples, train), nearest_distance(test, train)
    p1 = float(np.percentile(d_test, 1))
    return {
        "median_samples": float(np.median(d_samples)),
        "median_test": float(np.median(d_test)),
        "share_below_test_p1": float(np.mean(d_samples < p1)),
        "test_p1": p1,
    }
