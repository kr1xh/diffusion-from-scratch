"""Parity helpers: a Module against a pure PyTorch function over the same float64 parameters."""
import numpy as np
import torch

from gradcheck import RNG
from scratchgpt.tensor import Tensor


def as_float64(model):
    for p in model.parameters():
        p.data = p.data.astype(np.float64)
    return model


def randomize(model, rng, scale: float = 0.05):
    """Fill every all-zero parameter with noise, so layers that start at zero (adaLN-Zero) carry a signal."""
    for p in model.parameters():
        if not p.data.any():
            p.data = rng.normal(0.0, scale, p.data.shape).astype(p.data.dtype)
    return model


def torch_params(model) -> dict[str, torch.Tensor]:
    return {n: torch.tensor(p.data, dtype=torch.float64, requires_grad=True) for n, p in model.named_parameters()}


def _grad(g, shape) -> np.ndarray:
    return np.zeros(shape) if g is None else np.asarray(g)


def module_vs_torch(model, torch_fn, *arrays, forward=None, rtol: float = 1e-8) -> None:
    """The model and `torch_fn(P, *inputs)` must agree on the output (1e-10) and on every gradient (rtol).

    `forward` stands in for the model call when the model takes arguments that carry no gradient (timesteps, labels).
    """
    params = dict(model.named_parameters())
    wrong = [n for n, p in params.items() if p.data.dtype != np.float64]
    if wrong:
        raise ValueError(f"parity needs a float64 model (see as_float64); float32: {', '.join(wrong)}")
    model.zero_grad()
    inputs = [Tensor(a, requires_grad=True) for a in arrays]
    out = (forward or model)(*inputs)
    weights = RNG.standard_normal(out.data.shape)  # a random direction tests the whole Jacobian
    (out * weights).sum().backward()

    P = torch_params(model)
    t_inputs = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in arrays]
    t_out = torch_fn(P, *t_inputs)
    (t_out * torch.tensor(weights)).sum().backward()

    np.testing.assert_allclose(out.data, t_out.detach().numpy(), rtol=1e-10, atol=1e-12, err_msg="output")
    for name, p in params.items():
        theirs = None if P[name].grad is None else P[name].grad.numpy()
        np.testing.assert_allclose(_grad(p.grad, p.shape), _grad(theirs, p.shape), rtol=rtol, atol=1e-10,
                                   err_msg=f"gradient of parameter {name}")
    for i, (t, tt) in enumerate(zip(inputs, t_inputs)):
        theirs = None if tt.grad is None else tt.grad.numpy()
        np.testing.assert_allclose(_grad(t.grad, t.shape), _grad(theirs, t.shape), rtol=rtol, atol=1e-10,
                                   err_msg=f"gradient of input {i}")
