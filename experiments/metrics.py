"""The scoring every study shares, so every arm is scored the same way.

Samples are 14 by 14 digits (N, 1, 14, 14). The metric classifier reads blocky 28 by 28 versions of them, and its 128
hidden features give FID-M. A fixed class-balanced reference of real test digits is the other side of FID-M, and the
real-versus-real floor says how low FID-M can go at a given sample count. Pixels are clipped to [-1, 1] once, first, so
no arm is scored on out-of-range values another arm never produces.
"""

from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from experiments.mnist_classifier import class_accuracy
from experiments.small import to_classifier_input
from scratchdiff.evaluate import fid_m, nn_report
from scratchdiff.sample import generate
from scratchdiff.train import load_run

N_CLASSES = 10


class ScoringData(NamedTuple):
    train14: np.ndarray  # the whole training set, for the nearest-neighbour check and the floor
    y_train: np.ndarray
    ref14: np.ndarray  # the fixed FID reference: real test digits, the same number of each class
    y_ref: np.ndarray


def _check14(x, name: str) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 4 or x.shape[1:] != (1, 14, 14):
        raise ValueError(f"{name} must have shape (N, 1, 14, 14), got {x.shape}; 28 by 28 images belong to the classifier only")
    if len(x) == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return x


def _check_n(n) -> None:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < N_CLASSES or n % N_CLASSES:
        raise ValueError(f"n must be a positive multiple of {N_CLASSES} so every class gets the same share, got {n!r}")


def features(net, x28: np.ndarray, batch: int = 500) -> np.ndarray:
    """The classifier's 128 hidden features of blocky 28 by 28 images, as float32 (N, 128). No clipping happens here."""
    x28 = np.asarray(x28)
    if x28.ndim != 4 or x28.shape[1:] != (1, 28, 28):
        raise ValueError(f"x28 must have shape (N, 1, 28, 28), got {x28.shape}; make 14 by 14 digits blocky with to_classifier_input")
    if len(x28) == 0:
        raise ValueError("x28 is empty")
    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            parts = [net.features(torch.as_tensor(x28[i:i + batch], dtype=torch.float32)).numpy() for i in range(0, len(x28), batch)]
    finally:
        net.train(was_training)
    return np.concatenate(parts)


def class_balanced(x: np.ndarray, y: np.ndarray, per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """`per_class` images of each of the ten classes, drawn without repeats, grouped by class."""
    x, y = np.asarray(x), np.asarray(y)
    if isinstance(per_class, bool) or not isinstance(per_class, (int, np.integer)) or per_class < 1:
        raise ValueError(f"per_class must be a positive integer, got {per_class!r}")
    if y.shape != (len(x),):
        raise ValueError(f"labels must be one per image, got {y.shape} for {len(x)} images")
    rng = np.random.default_rng(seed)
    picks = []
    for c in range(N_CLASSES):
        pool = np.flatnonzero(y == c)
        if len(pool) < per_class:
            raise ValueError(f"class {c} has {len(pool)} images, fewer than the {per_class} asked for")
        picks.append(rng.choice(pool, per_class, replace=False))
    idx = np.concatenate(picks)
    return x[idx], y[idx]


def make_data(x_train14, y_train, x_test14, y_test, per_class: int = 300, seed: int = 0) -> ScoringData:
    """The training set and a FID reference of `per_class` test digits of each class (3000 by default)."""
    train, test = _check14(x_train14, "x_train14"), _check14(x_test14, "x_test14")
    ref, y_ref = class_balanced(test, y_test, per_class, seed)
    return ScoringData(train, np.asarray(y_train), ref, y_ref)


def score_samples(net, samples14, labels, ref14, train14) -> dict:
    """FID-M against the reference, class accuracy, and the nearest-neighbour numbers, for samples with the labels asked for."""
    samples = np.clip(_check14(samples14, "samples14"), -1.0, 1.0)
    labels = np.asarray(labels)
    if labels.shape != (len(samples),):
        raise ValueError(f"labels must be one per sample, got {labels.shape} for {len(samples)} samples")
    ref, train = _check14(ref14, "ref14"), _check14(train14, "train14")
    blocky = to_classifier_input(samples)
    accuracy = class_accuracy(net, blocky, labels)
    nn = nn_report(samples, train, ref)
    return {
        "fid_m": float(fid_m(features(net, to_classifier_input(ref)), features(net, blocky))),
        "class_accuracy": float(accuracy),
        "nn_median": nn["median_samples"],
        "nn_median_test": nn["median_test"],
        "nn_share_below_p1": nn["share_below_test_p1"],
        "nn_p1_threshold": nn["test_p1"],
    }


def real_floor(net, train14, y_train, ref14, n: int, seed: int) -> float:
    """FID-M of `n` real training digits (the same number of each class) against the reference: the best a sampler can do."""
    _check_n(n)
    train, ref = _check14(train14, "train14"), _check14(ref14, "ref14")
    x, _ = class_balanced(train, y_train, n // N_CLASSES, seed)
    return float(fid_m(features(net, to_classifier_input(ref)), features(net, to_classifier_input(x))))


def score_run(run_dir: Path, ema: float | None, net, *, n: int, steps: int, sampler: str, eta: float, guidance: float,
              seed: int, data: ScoringData) -> dict:
    """Draw `n` class-balanced samples from a finished run's EMA weights (`ema` None for the raw weights) and score them."""
    _check_n(n)
    run = load_run(Path(run_dir), require_complete=True)
    m = run.config.model
    if (m.channels, m.image_size, m.n_classes) != (1, 14, N_CLASSES):
        raise ValueError(f"the run makes {m.channels} by {m.image_size} by {m.image_size} images with {m.n_classes} classes; "
                         "scoring needs one-channel 14 by 14 digits, and 28 by 28 images belong to the classifier only")
    if ema is not None and ema not in run.emas:
        raise ValueError(f"this run has no EMA with decay {ema}: it has {sorted(run.emas)}, or use None for the raw weights")
    with run.emas[ema].applied(run.model) if ema is not None else nullcontext():
        samples = generate(run.config, run.model, n=n, steps=steps, guidance=guidance, sampler=sampler, eta=eta, seed=seed)
    scores = score_samples(net, samples, np.arange(n) % N_CLASSES, data.ref14, data.train14)
    return {**scores, "n": n, "steps": steps, "sampler": sampler, "eta": eta, "guidance": guidance, "seed": seed, "ema": ema}
