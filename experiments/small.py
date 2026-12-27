"""The model and data every Phase 4 study shares: width 96, 4 blocks, 14 by 14 images on the 256 grey levels."""

from pathlib import Path

import numpy as np

from scratchdiff.data import load_mnist, to_small, upsample_2x
from scratchdiff.nn import DiTConfig

SMALL = DiTConfig(image_size=14, patch=2, d_model=96, n_layer=4)  # 723,844 parameters, the model that passed the pilot gate


def load_small(root: Path, *, synthetic: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """x_train, y_train, x_test, y_test: images (N, 1, 14, 14) float32 on the 256 levels, labels int64.

    `synthetic` swaps MNIST for small random digits, for tests."""
    if synthetic:
        rng = np.random.default_rng(0)
        digits = lambda n: rng.integers(0, 256, (n, 28, 28), dtype=np.uint8)
        x_train, x_test = digits(64), digits(16)
        y_train, y_test = rng.integers(0, SMALL.n_classes, 64), rng.integers(0, SMALL.n_classes, 16)
    else:
        m = load_mnist(root)
        x_train, y_train, x_test, y_test = m.x_train, m.y_train, m.x_test, m.y_test
    return to_small(x_train), y_train.astype(np.int64), to_small(x_test), y_test.astype(np.int64)


def to_classifier_input(x14: np.ndarray) -> np.ndarray:
    """(N, 1, 14, 14) images to the (N, 1, 28, 28) blocky images the metric classifier reads."""
    return upsample_2x(x14)
