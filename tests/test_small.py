from pathlib import Path

import numpy as np

from experiments import small
from experiments.small import SMALL, load_small, to_classifier_input
from scratchdiff.data import Mnist, to_unit_range
from scratchdiff.nn import DiT

LEVELS = to_unit_range(np.arange(256, dtype=np.uint8).reshape(1, 16, 16)).ravel()


def test_small_config_has_723844_parameters():
    assert DiT(SMALL, rng=np.random.default_rng(0)).num_parameters() == 723_844  # the count in the pilot gate record


def test_small_config_is_the_14_by_14_96_wide_4_block_model():
    assert (SMALL.image_size, SMALL.patch, SMALL.d_model, SMALL.n_layer, SMALL.n_head) == (14, 2, 96, 4, 4)


def test_load_small_synthetic_shapes_and_grid():
    x, y, xt, yt = load_small(Path("unused"), synthetic=True)
    for images, labels in ((x, y), (xt, yt)):
        assert images.shape[1:] == (1, 14, 14) and images.dtype == np.float32
        assert np.isin(images, LEVELS).all()
        assert labels.shape == (len(images),) and labels.dtype == np.int64 and labels.min() >= 0 and labels.max() < SMALL.n_classes


def test_load_small_synthetic_is_deterministic():
    a, b = load_small(Path("unused"), synthetic=True), load_small(Path("unused"), synthetic=True)
    for p, q in zip(a, b):
        np.testing.assert_array_equal(p, q)


def test_load_small_pools_and_rounds_the_real_loader_output(monkeypatch):
    rng = np.random.default_rng(1)
    fake = Mnist(rng.integers(0, 256, (5, 28, 28), dtype=np.uint8), np.arange(5, dtype=np.uint8),
                 rng.integers(0, 256, (3, 28, 28), dtype=np.uint8), np.arange(3, dtype=np.uint8))
    monkeypatch.setattr(small, "load_mnist", lambda root: fake)
    x, y, xt, yt = load_small(Path("data"))
    assert x.shape == (5, 1, 14, 14) and xt.shape == (3, 1, 14, 14)
    assert y.dtype == np.int64 and yt.dtype == np.int64
    assert np.isin(x, LEVELS).all() and np.isin(xt, LEVELS).all()


def test_classifier_input_is_28_by_28_and_blocky():
    x, *_ = load_small(Path("unused"), synthetic=True)
    out = to_classifier_input(x)
    assert out.shape == (len(x), 1, 28, 28)
    blocks = out.reshape(len(x), 1, 14, 2, 14, 2)
    assert (blocks == blocks[:, :, :, :1, :, :1]).all()
    np.testing.assert_array_equal(out[:, :, ::2, ::2], x)
