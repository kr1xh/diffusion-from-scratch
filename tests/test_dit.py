import numpy as np
import pytest

from experiments import torch_dit as tdit
from gradcheck import rand
from helpers import as_float64, module_vs_torch, randomize
from scratchdiff.nn import DiT, DiTConfig
from scratchgpt.tensor import Tensor

RNG = np.random.default_rng(11)
SMALL = DiTConfig(image_size=8, patch=4, channels=1, d_model=16, n_layer=2, n_head=2, n_classes=3)


def small(seed=1):
    return randomize(as_float64(DiT(SMALL, rng=np.random.default_rng(seed))), RNG)


# mutation targets: final layer not zero, position embedding left out, label embedding left out,
# timestep embedding left out, patch layout wrong in unpatchify, a block skipped

def test_the_output_is_exactly_zero_at_init():
    out = DiT(DiTConfig(), rng=RNG)(rand(2, 1, 28, 28).astype(np.float32), np.array([5.0, 900.0]), np.array([1, 10]))
    assert out.shape == (2, 1, 28, 28) and out.data.dtype == np.float32 and np.all(out.data == 0)


@pytest.mark.parametrize("t,y", [(np.array([3.0, 700.0]), np.array([0, 3])), (np.array([999.0]), np.array([3]))])
def test_the_model_matches_torch_in_float64_with_everything_open(t, y):
    m, x = small(), rand(len(t), 1, 8, 8)
    module_vs_torch(m, lambda P: tdit.dit_forward(P, SMALL, x, t, y), forward=lambda: m(x, t, y))


def test_the_default_size_has_between_1_7m_and_2_0m_parameters():
    assert 1_700_000 < DiT(DiTConfig(), rng=RNG).num_parameters() < 2_000_000


@pytest.mark.parametrize("t", [0.0, 999.0])
def test_a_batch_of_one_with_extreme_timesteps_and_the_null_label_is_finite(t):
    out = small()(rand(1, 1, 8, 8), np.array([t]), np.array([SMALL.n_classes]))
    assert out.shape == (1, 1, 8, 8) and np.isfinite(out.data).all() and np.abs(out.data).max() > 0


def test_a_numpy_array_and_a_tensor_give_the_same_output():
    m = DiT(SMALL, rng=np.random.default_rng(2))
    randomize(m, RNG)
    x, t, y = rand(2, 1, 8, 8).astype(np.float32), np.array([1.0, 2.0]), np.array([0, 1])
    np.testing.assert_array_equal(m(x, t, y).data, m(Tensor(x), t, y).data)


def test_a_tensor_with_the_right_dtype_keeps_its_graph():
    m = small()
    x = Tensor(rand(1, 1, 8, 8), requires_grad=True)
    m(x, np.array([5.0]), np.array([1])).sum().backward()
    assert x.grad is not None and np.abs(x.grad).max() > 0


@pytest.mark.parametrize("shape", [(1, 1, 9, 9), (1, 1, 8, 4), (1, 3, 8, 8), (1, 8, 8), (2, 1, 8, 8)])
def test_a_wrong_image_shape_or_batch_mismatch_raises(shape):
    with pytest.raises(ValueError, match="expected an image batch"):  # our own check, not an accident downstream
        small()(np.zeros(shape), np.array([1.0]), np.array([0]))


def test_an_invalid_label_raises():
    with pytest.raises(ValueError):
        small()(np.zeros((1, 1, 8, 8)), np.array([1.0]), np.array([SMALL.n_classes + 1]))


def test_the_state_dict_round_trips():
    a = DiT(SMALL, rng=np.random.default_rng(3))
    randomize(a, RNG)
    b = DiT(SMALL, rng=np.random.default_rng(4))
    b.load_state_dict(a.state_dict())
    x, t, y = rand(2, 1, 8, 8).astype(np.float32), np.array([4.0, 40.0]), np.array([2, 3])
    np.testing.assert_array_equal(a(x, t, y).data, b(x, t, y).data)
    assert len(a.state_dict()) == len(list(a.named_parameters()))


@pytest.mark.parametrize("kwargs", [{"patch": 5}, {"n_head": 5}, {"d_model": 6, "n_head": 2}, {"patch": 0},
                                    {"n_layer": 0}, {"n_classes": 0}])
def test_an_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        DiTConfig(**kwargs)


def test_the_patch_embedding_is_xavier_uniform_with_a_zero_bias():
    layer = DiT(DiTConfig(), rng=np.random.default_rng(0)).patch_embed
    n_in, n_out = layer.weight.shape
    assert abs(layer.weight.data.std() - np.sqrt(2 / (n_in + n_out))) < 0.1 * np.sqrt(2 / (n_in + n_out))
    assert np.abs(layer.weight.data).max() <= np.sqrt(6 / (n_in + n_out)) and not layer.bias.data.any()


def test_the_default_config_is_the_design_size():
    c = DiTConfig()
    assert (c.image_size, c.patch, c.d_model, c.n_layer, c.n_head, c.mlp_ratio, c.n_classes) == (28, 4, 128, 6, 4, 4, 10)
