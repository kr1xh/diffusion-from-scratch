import numpy as np
import pytest
import torch.nn.functional as F

from experiments import torch_dit as tdit
from gradcheck import check, rand
from helpers import as_float64, module_vs_torch, randomize
from scratchdiff.nn import Attention, layer_norm_na, modulate
from scratchgpt.tensor import Tensor

RNG = np.random.default_rng(5)


def attention(d=16, heads=4, seed=6):
    return randomize(as_float64(Attention(d, heads, rng=np.random.default_rng(seed))), RNG)


# layer_norm_na. mutation that must turn these red: eps 1e-6 -> 1e-3, or mean(axis=-1) -> mean(axis=0)

def test_layer_norm_na_matches_torch_values_and_gradients():
    check(layer_norm_na, lambda x: F.layer_norm(x, (8,), None, None, 1e-6), rand(2, 5, 8))


def test_layer_norm_na_gives_each_token_zero_mean_and_unit_variance():
    out = layer_norm_na(Tensor(rand(3, 4, 32) * 7 + 3)).data
    np.testing.assert_allclose(out.mean(-1), 0, atol=1e-9)
    np.testing.assert_allclose(out.var(-1), 1, atol=1e-4)


def test_the_torch_twins_of_layer_norm_and_modulate_agree_with_the_engine():
    check(layer_norm_na, tdit.layer_norm_na, rand(2, 5, 8))
    check(modulate, tdit.modulate, rand(2, 5, 8), rand(2, 8), rand(2, 8))


# modulate. mutation: x*(1+scale) -> x*scale, or swap shift and scale

def test_modulate_matches_torch_values_and_gradients():
    check(modulate, lambda x, s, c: x * (1 + c[:, None, :]) + s[:, None, :], rand(2, 5, 8), rand(2, 8), rand(2, 8))


def test_zero_shift_and_scale_leave_the_input_unchanged():
    x = rand(2, 5, 8)
    np.testing.assert_array_equal(modulate(Tensor(x), Tensor(np.zeros((2, 8))), Tensor(np.zeros((2, 8)))).data, x)


# Attention. mutation: reshape to (B, T, 3H, hs) -> (B, T, H, 3*hs), or add a causal mask

def test_attention_matches_torch_in_float64_including_parameter_gradients():
    module_vs_torch(attention(), lambda P, x: tdit.attention(P, "", x, 4), rand(2, 5, 16))


def test_attention_on_a_batch_of_one_matches_torch():
    module_vs_torch(attention(), lambda P, x: tdit.attention(P, "", x, 4), rand(1, 7, 16))


def test_every_token_sees_every_other_token():
    m, x = attention(), rand(1, 6, 16)
    moved = x.copy()
    moved[0, -1] += 1.0  # change only the last token
    before, after = m(Tensor(x)).data, m(Tensor(moved)).data
    assert np.abs(before[0, 0] - after[0, 0]).max() > 1e-6


def test_attention_keeps_the_input_shape():
    assert Attention(16, 4, rng=RNG)(Tensor(rand(3, 49, 16).astype(np.float32))).shape == (3, 49, 16)


@pytest.mark.parametrize("d,heads", [(10, 4), (16, 0), (16, -2)])
def test_attention_rejects_a_head_count_that_does_not_divide_the_width(d, heads):
    with pytest.raises(ValueError):
        Attention(d, heads)
