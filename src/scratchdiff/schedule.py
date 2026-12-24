"""Noise schedules and the coefficients derived from them.

Index i stands for the paper's step t = i + 1, so arrays have length T and entry 0 is the first noising step.
"""

from dataclasses import dataclass

import numpy as np


def linear_betas(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    if T < 1:
        raise ValueError(f"T must be at least 1, got {T}")
    return np.linspace(beta_start, beta_end, T, dtype=np.float64)


def cosine_betas(T: int = 1000, s: float = 0.008, max_beta: float = 0.999) -> np.ndarray:
    if T < 1:
        raise ValueError(f"T must be at least 1, got {T}")

    def f(u):
        return np.cos((u + s) / (1 + s) * np.pi / 2) ** 2

    i = np.arange(T)
    return np.minimum(1 - f((i + 1) / T) / f(i / T), max_beta)


@dataclass(frozen=True)
class Schedule:
    betas: np.ndarray
    alphas: np.ndarray
    alpha_bar: np.ndarray
    alpha_bar_prev: np.ndarray
    sqrt_ab: np.ndarray
    sqrt_1m_ab: np.ndarray
    posterior_variance: np.ndarray
    posterior_log_variance: np.ndarray
    posterior_coef_x0: np.ndarray
    posterior_coef_xt: np.ndarray

    @property
    def T(self) -> int:
        return len(self.betas)


def make_schedule(betas: np.ndarray) -> Schedule:
    betas = np.array(betas, dtype=np.float64)  # a copy, so later edits to the caller's array do not reach us
    if betas.ndim != 1 or len(betas) < 2:
        raise ValueError("betas must be a 1-D array with at least 2 entries")
    if not np.all(np.isfinite(betas)) or betas.min() <= 0 or betas.max() >= 1:
        raise ValueError("every beta must lie strictly between 0 and 1")
    alphas = 1.0 - betas
    if alphas.max() >= 1.0:  # a beta below about 1e-16 rounds away and would make 1 - alpha_bar exactly 0
        raise ValueError("a beta is too small to register in float64")
    ab = np.cumprod(alphas)
    ab_prev = np.concatenate([[1.0], ab[:-1]])
    var = (1.0 - ab_prev) / (1.0 - ab) * betas
    log_var = np.log(np.concatenate([[var[1]], var[1:]]))  # entry 0 is exactly 0, so borrow entry 1
    fields = dict(
        betas=betas,
        alphas=alphas,
        alpha_bar=ab,
        alpha_bar_prev=ab_prev,
        sqrt_ab=np.sqrt(ab),
        sqrt_1m_ab=np.sqrt(1.0 - ab),
        posterior_variance=var,
        posterior_log_variance=log_var,
        posterior_coef_x0=np.sqrt(ab_prev) * betas / (1.0 - ab),
        posterior_coef_xt=np.sqrt(alphas) * (1.0 - ab_prev) / (1.0 - ab),
    )
    for a in fields.values():
        a.flags.writeable = False
    return Schedule(**fields)
