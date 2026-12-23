import numpy as np
import pytest
from hypothesis import given, strategies as st

from gradcheck import check, rand
from scratchdiff.patch import patchify, unpatchify
from scratchgpt.tensor import Tensor


def torch_patchify(x, p=4):
    B, C, H, _ = x.shape
    g = H // p
    return x.reshape(B, C, g, p, g, p).permute(0, 2, 4, 3, 5, 1).reshape(B, g * g, p * p * C)


def torch_unpatchify(x, p=4, C=3, size=8):
    B, g = x.shape[0], size // p
    return x.reshape(B, g, g, p, p, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, size, size)


def test_shape_for_mnist_with_patch_4():
    assert patchify(Tensor(rand(2, 1, 28, 28)), 4).shape == (2, 49, 16)


def test_each_token_is_one_patch_laid_out_row_major_with_channels_last():
    x, p, g = rand(1, 3, 12, 12), 4, 3
    out = patchify(Tensor(x), p).data
    for r in range(g):
        for c in range(g):
            patch = x[0, :, p * r:p * r + p, p * c:p * c + p].transpose(1, 2, 0)  # (p, p, C)
            np.testing.assert_array_equal(out[0, r * g + c], patch.reshape(-1))


def test_patchify_gradient_matches_torch_and_finite_differences():
    check(lambda x: patchify(x, 4), torch_patchify, rand(2, 3, 8, 8))


def test_unpatchify_gradient_matches_torch_and_finite_differences():
    check(lambda x: unpatchify(x, 4, 3, 8), torch_unpatchify, rand(2, 4, 48))


@given(p=st.sampled_from([1, 2, 4]), grid=st.sampled_from([1, 2, 3, 7]), channels=st.sampled_from([1, 3]),
       batch=st.sampled_from([1, 2]), seed=st.integers(0, 2**32 - 1))
def test_unpatchify_undoes_patchify_exactly(p, grid, channels, batch, seed):
    size = p * grid
    x = np.random.default_rng(seed).standard_normal((batch, channels, size, size))
    back = unpatchify(patchify(Tensor(x), p), p, channels, size)
    np.testing.assert_array_equal(back.data, x)


@pytest.mark.parametrize("shape,p", [((1, 1, 28, 28), 5), ((1, 1, 10, 10), 4), ((1, 1, 4, 8), 4)])
def test_patchify_rejects_sizes_that_do_not_tile_or_are_not_square(shape, p):
    with pytest.raises(ValueError):
        patchify(Tensor(np.zeros(shape)), p)


@pytest.mark.parametrize("p", [0, -4])
def test_a_patch_size_below_one_raises_value_error_in_both_directions(p):
    with pytest.raises(ValueError):
        patchify(Tensor(np.zeros((1, 1, 28, 28))), p)
    with pytest.raises(ValueError):
        unpatchify(Tensor(np.zeros((1, 49, 16))), p, 1, 28)


def test_patchify_rejects_a_batch_of_the_wrong_rank():
    with pytest.raises(ValueError):
        patchify(Tensor(np.zeros((28, 28))), 4)


@pytest.mark.parametrize("tokens,dim", [(48, 16), (49, 15), (50, 16)])
def test_unpatchify_rejects_tokens_that_do_not_match_the_requested_image(tokens, dim):
    with pytest.raises(ValueError):
        unpatchify(Tensor(np.zeros((1, tokens, dim))), 4, 1, 28)


def test_unpatchify_rejects_a_size_the_patch_does_not_divide():
    with pytest.raises(ValueError):
        unpatchify(Tensor(np.zeros((1, 49, 16))), 4, 1, 30)
