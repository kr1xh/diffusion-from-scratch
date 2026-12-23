import numpy as np
import pytest
import torch

from gradcheck import rand
from helpers import as_float64, module_vs_torch, randomize, torch_params
from scratchgpt.nn import Linear
from scratchgpt.tensor import Tensor

RNG = np.random.default_rng(1)


def linear():
    return as_float64(Linear(4, 3, rng=np.random.default_rng(2)))


def test_as_float64_casts_every_parameter():
    model = Linear(4, 3, rng=np.random.default_rng(2))
    assert all(p.data.dtype == np.float32 for p in model.parameters())
    assert all(p.data.dtype == np.float64 for p in as_float64(model).parameters())


def test_torch_params_copies_values_and_is_keyed_by_name():
    model = linear()
    params = torch_params(model)
    assert set(params) == {"weight", "bias"}
    np.testing.assert_array_equal(params["weight"].detach().numpy(), model.weight.data)
    params["weight"].data.zero_()
    assert model.weight.data.any()  # a copy, not a view


def test_module_vs_torch_passes_for_a_linear_layer():
    module_vs_torch(linear(), lambda P, x: x @ P["weight"] + P["bias"], rand(2, 4))


def test_module_vs_torch_catches_a_wrong_output():
    with pytest.raises(AssertionError):
        module_vs_torch(linear(), lambda P, x: x @ P["weight"], rand(2, 4))


def test_module_vs_torch_catches_a_wrong_parameter_gradient():
    with pytest.raises(AssertionError):  # same output, but torch never sees the weight gradient
        module_vs_torch(linear(), lambda P, x: x @ P["weight"].detach() + P["bias"], rand(2, 4))


def test_module_vs_torch_catches_a_wrong_input_gradient():
    with pytest.raises(AssertionError):
        module_vs_torch(linear(), lambda P, x: x.detach() @ P["weight"] + P["bias"], rand(2, 4))


def test_module_vs_torch_refuses_a_float32_model():
    with pytest.raises(ValueError, match="float64"):
        module_vs_torch(Linear(4, 3, rng=np.random.default_rng(2)), lambda P, x: x @ P["weight"] + P["bias"], rand(2, 4))


def test_module_vs_torch_accepts_a_forward_with_extra_arguments():
    model, t = linear(), np.array([3.0, 5.0])
    module_vs_torch(model, lambda P, x: (x @ P["weight"] + P["bias"]) * torch.as_tensor(t)[:, None], rand(2, 4),
                    forward=lambda x: model(x) * Tensor(t[:, None]))


def test_randomize_replaces_only_zero_parameters():
    model = linear()
    model.bias.data[:] = 0.0
    weight_before = model.weight.data.copy()
    randomize(model, RNG)
    assert model.bias.data.any()
    np.testing.assert_array_equal(model.weight.data, weight_before)
    assert model.bias.data.dtype == np.float64
