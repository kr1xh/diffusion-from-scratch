import math

import numpy as np
import pytest
import torch
from hypothesis import given, strategies as st

from experiments import torch_dit as tdit
from helpers import as_float64, module_vs_torch, randomize
from scratchdiff.embed import LabelEmbedder, TimestepEmbedder, sincos_pos_embed_2d, timestep_embedding

RNG = np.random.default_rng(3)


def loop_embedding(t, dim):
    """Written with powers and loops, so it shares no code path with the vectorised exp/log version."""
    half = dim // 2
    out = np.zeros((len(t), dim))
    for b, tb in enumerate(t):
        for i in range(half):
            f = 10000.0 ** (-i / half)
            out[b, i], out[b, half + i] = math.cos(tb * f), math.sin(tb * f)
    return out


# timestep_embedding

def test_timestep_embedding_matches_an_independent_loop_formula():
    t = np.array([0.0, 1.0, 500.0, 999.5])
    np.testing.assert_allclose(timestep_embedding(t, 256), loop_embedding(t, 256), atol=1e-10)


@pytest.mark.parametrize("t", [np.array([3, 7]), np.array([3.0, 7.0], dtype=np.float32), np.array([3.0, 7.0])])
def test_timestep_embedding_is_float64_whatever_the_input_dtype(t):
    out = timestep_embedding(t, 16)
    assert out.dtype == np.float64 and out.shape == (2, 16)


def test_timestep_embedding_at_zero_is_ones_then_zeros():
    out = timestep_embedding(np.array([0.0]), 8)
    np.testing.assert_array_equal(out, [[1, 1, 1, 1, 0, 0, 0, 0]])


def test_an_odd_width_appends_one_zero_column():
    odd, even = timestep_embedding(np.array([5.0, 9.0]), 5), timestep_embedding(np.array([5.0, 9.0]), 4)
    assert odd.shape == (2, 5)
    np.testing.assert_array_equal(odd[:, :4], even)
    np.testing.assert_array_equal(odd[:, 4], 0)


finite_times = st.lists(st.floats(0.0, 1000.0), min_size=1, max_size=6)


@given(times=finite_times, dim=st.integers(2, 64))
def test_every_cos_sin_pair_has_unit_length(times, dim):
    out = timestep_embedding(np.array(times), dim)
    half = dim // 2
    np.testing.assert_allclose(out[:, :half] ** 2 + out[:, half:2 * half] ** 2, 1.0, atol=1e-12)


@given(times=finite_times, dim=st.integers(2, 64))
def test_each_row_depends_only_on_its_own_timestep(times, dim):
    together = timestep_embedding(np.array(times), dim)
    alone = np.concatenate([timestep_embedding(np.array([x]), dim) for x in times])
    np.testing.assert_array_equal(together, alone)


@pytest.mark.parametrize("t", [np.array([0.0]), np.array([999.0]), np.array([0.0, 999.0])])
def test_extreme_timesteps_and_a_batch_of_one_stay_finite(t):
    out = timestep_embedding(t, 256)
    assert out.shape == (len(t), 256) and np.isfinite(out).all() and np.abs(out).max() <= 1.0


@pytest.mark.parametrize("t,dim", [(np.zeros((2, 2)), 8), (np.array([np.nan]), 8), (np.array([np.inf]), 8),
                                   (np.array([1.0]), 1), (np.array([1.0]), 0)])
def test_timestep_embedding_rejects_bad_input(t, dim):
    with pytest.raises(ValueError):
        timestep_embedding(t, dim)


# sincos_pos_embed_2d

def test_position_embedding_shape_dtype_and_range():
    pos = sincos_pos_embed_2d(128, 7)
    assert pos.shape == (49, 128) and pos.dtype == np.float64 and np.abs(pos).max() <= 1.0


def test_one_token_matches_a_hand_computed_row():
    pos = sincos_pos_embed_2d(8, 3)  # dim 8: 4 channels for the row, 4 for the column, omega = 1, 0.01
    row, col = 2.0, 1.0
    expected = [math.sin(row), math.sin(row * 0.01), math.cos(row), math.cos(row * 0.01),
                math.sin(col), math.sin(col * 0.01), math.cos(col), math.cos(col * 0.01)]
    np.testing.assert_allclose(pos[2 * 3 + 1], expected, atol=1e-12)


def test_every_position_gets_a_different_vector():
    pos = sincos_pos_embed_2d(128, 7)
    assert len({tuple(row) for row in pos.round(12)}) == 49


def test_the_first_half_follows_the_row_and_the_second_half_the_column():
    pos, g = sincos_pos_embed_2d(128, 7).reshape(7, 7, 128), 7
    for r in range(g):
        assert np.all(pos[r, :, :64] == pos[r, 0, :64])
    for c in range(g):
        assert np.all(pos[:, c, 64:] == pos[0, c, 64:])


@pytest.mark.parametrize("dim,grid", [(6, 7), (130, 7), (0, 7), (128, 0), (128, -1)])
def test_position_embedding_rejects_bad_sizes(dim, grid):
    with pytest.raises(ValueError):
        sincos_pos_embed_2d(dim, grid)


# LabelEmbedder

def test_label_embedder_keeps_one_extra_row_for_the_null_label():
    m = LabelEmbedder(10, 16, rng=RNG)
    assert m.table.weight.shape == (11, 16) and m.null == 10


def test_label_lookup_returns_the_table_rows_including_the_null_row():
    m = LabelEmbedder(10, 16, rng=RNG)
    out = m(np.array([0, 3, 10]))
    np.testing.assert_array_equal(out.data, m.table.weight.data[[0, 3, 10]])


@pytest.mark.parametrize("bad", [[-1], [11], [0, 11], [3, -5]])
def test_label_embedder_rejects_labels_outside_the_classes_and_the_null(bad):
    with pytest.raises(ValueError):  # a negative index would otherwise wrap around to the last class
        LabelEmbedder(10, 16, rng=RNG)(np.array(bad))


@pytest.mark.parametrize("bad", [np.array([1.0, 2.0]), np.array([[1, 2]]), np.array(3)])
def test_label_embedder_rejects_non_integer_or_non_vector_labels(bad):
    with pytest.raises(ValueError):
        LabelEmbedder(10, 16, rng=RNG)(bad)


def test_label_embedder_matches_torch_in_float64():
    m, y = as_float64(LabelEmbedder(10, 16, rng=RNG)), np.array([2, 10, 2])
    module_vs_torch(m, lambda P: P["table.weight"][torch.as_tensor(y)], forward=lambda: m(y))


# TimestepEmbedder

def test_timestep_embedder_starts_with_small_normal_weights_and_zero_biases():
    m = TimestepEmbedder(128, rng=np.random.default_rng(0))
    assert m.fc1.weight.shape == (256, 128) and m.fc2.weight.shape == (128, 128)
    assert abs(m.fc1.weight.data.std() - 0.02) < 0.002 and not m.fc1.bias.data.any() and not m.fc2.bias.data.any()


@pytest.mark.parametrize("t", [np.array([3.0, 700.0]), np.array([999.0]), np.array([0, 1, 2])])
def test_timestep_embedder_matches_torch_in_float64(t):
    m = randomize(as_float64(TimestepEmbedder(16, freq_dim=32, rng=np.random.default_rng(4))), RNG)
    module_vs_torch(m, lambda P: tdit.timestep_embedder(P, "", t, 32), forward=lambda: m(t))


def test_timestep_embedder_keeps_the_parameter_dtype():
    m = TimestepEmbedder(16, freq_dim=32, rng=RNG)
    assert m(np.array([5.0])).data.dtype == np.float32
