"""Scores for generated images: the Fréchet distance between feature statistics (FID-M).

NumPy only. The matrix square root of a symmetric matrix comes from `numpy.linalg.eigh`, so a singular covariance
(fewer samples than feature dimensions) gives a finite result.
"""

import numpy as np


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
