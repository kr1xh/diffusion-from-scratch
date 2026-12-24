import numpy as np
import pytest
import torch
from gradcheck import check, rand

from scratchdiff.losses import eps_batch, flow_batch, mse
from scratchdiff.process import TIME_SCALE, q_sample
from scratchdiff.schedule import linear_betas, make_schedule
from scratchgpt.tensor import Tensor

S10 = make_schedule(linear_betas(10))


def images(n=4, dtype=np.float32, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, size=(n, 1, 6, 6)).astype(dtype)


def test_eps_batch_is_consistent_with_q_sample():
    x0 = images()
    x_t, t, noise = eps_batch(S10, x0, np.random.default_rng(0))
    assert t.shape == (4,) and t.dtype == np.int64 and t.min() >= 0 and t.max() < S10.T
    assert noise.shape == x0.shape and noise.dtype == np.float32
    np.testing.assert_allclose(x_t, q_sample(S10, x0, t, noise), rtol=1e-6, atol=1e-6)


def test_eps_batch_draws_every_timestep_including_both_ends_and_unit_noise():
    x0 = np.zeros((40_000, 1, 2, 2), dtype=np.float32)
    _, t, noise = eps_batch(S10, x0, np.random.default_rng(1))
    counts = np.bincount(t, minlength=S10.T)
    assert len(counts) == S10.T and counts.min() > 0.08 * len(t)  # each of the 10 values near 10 percent
    assert abs(float(noise.mean())) < 0.02 and abs(float(noise.std()) - 1) < 0.02


def test_eps_batch_is_deterministic_given_the_rng_and_keeps_the_dtype():
    x0 = images(dtype=np.float64)
    a = eps_batch(S10, x0, np.random.default_rng(5))
    b = eps_batch(S10, x0, np.random.default_rng(5))
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    assert a[0].dtype == np.float64 and a[2].dtype == np.float64
    assert not np.array_equal(a[2], eps_batch(S10, x0, np.random.default_rng(6))[2])


def test_eps_batch_with_a_batch_of_one_and_with_integer_images():
    x_t, t, noise = eps_batch(S10, images(1), np.random.default_rng(0))
    assert x_t.shape == (1, 1, 6, 6) and t.shape == (1,)
    x8 = np.full((2, 1, 3, 3), 200, dtype=np.uint8)
    x_t, _, noise = eps_batch(S10, x8, np.random.default_rng(0))
    assert noise.dtype == np.float64 and x_t.dtype == np.float64  # noise is never truncated to an integer
    assert np.unique(noise).size > 4


@pytest.mark.parametrize("bad", [np.float32(1.0), np.zeros((0, 1, 2, 2), dtype=np.float32)])
def test_eps_batch_rejects_a_scalar_and_an_empty_batch(bad):
    with pytest.raises(ValueError, match="batch"):
        eps_batch(S10, bad, np.random.default_rng(0))


def test_flow_batch_matches_the_path_and_scales_time():
    x = images()
    x_t, t_scaled, target = flow_batch(x, np.random.default_rng(0))
    assert t_scaled.shape == (4,) and t_scaled.dtype == np.float64
    assert t_scaled.min() >= 0 and t_scaled.max() < TIME_SCALE
    t = (t_scaled / TIME_SCALE).reshape(-1, 1, 1, 1)
    noise = x - target  # the target is data minus noise
    np.testing.assert_allclose(x_t, (1 - t) * noise + t * x, rtol=1e-5, atol=1e-5)
    assert x_t.dtype == np.float32 and target.dtype == np.float32


def test_flow_batch_noise_and_time_are_uniform_and_unit():
    x = np.zeros((40_000, 1, 2, 2), dtype=np.float32)
    _, t_scaled, target = flow_batch(x, np.random.default_rng(2))
    t = t_scaled / TIME_SCALE
    assert abs(t.mean() - 0.5) < 0.01 and t.min() < 0.001 and t.max() > 0.999
    assert abs(float((-target).mean())) < 0.02 and abs(float(target.std()) - 1) < 0.02  # x is 0, so target = -noise


def test_flow_batch_is_deterministic_and_handles_a_batch_of_one():
    x = images(1, np.float64)
    a, b = (flow_batch(x, np.random.default_rng(7)) for _ in range(2))
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    assert a[0].shape == x.shape and a[1].shape == (1,) and a[0].dtype == np.float64


@pytest.mark.parametrize("bad", [np.float32(1.0), np.zeros((0, 1, 2, 2), dtype=np.float32)])
def test_flow_batch_rejects_a_scalar_and_an_empty_batch(bad):
    with pytest.raises(ValueError, match="batch"):
        flow_batch(bad, np.random.default_rng(0))


def test_mse_value_and_gradient():
    target = rand(2, 3)
    check(lambda p: mse(p, target), lambda p: ((p - torch.tensor(target)) ** 2).mean(), rand(2, 3))


def test_mse_is_the_mean_over_all_elements_and_the_gradient_is_two_over_n():
    pred_data, target = rand(2, 3, 4), rand(2, 3, 4)
    p = Tensor(pred_data, requires_grad=True)
    loss = mse(p, target)
    assert loss.data.shape == () and float(loss.data) == pytest.approx(float(np.mean((pred_data - target) ** 2)))
    loss.backward()
    np.testing.assert_allclose(p.grad, 2 * (pred_data - target) / pred_data.size, rtol=1e-10)


def test_mse_refuses_a_shape_that_would_broadcast_silently():
    with pytest.raises(ValueError, match="mse needs"):
        mse(Tensor(np.zeros((4, 5))), np.zeros((4, 1)))
    with pytest.raises(ValueError, match="mse needs"):
        mse(Tensor(np.zeros((4, 5))), np.zeros(5))


def test_mse_keeps_float32():
    out = mse(Tensor(rand(3, 4).astype(np.float32)), rand(3, 4).astype(np.float32))
    assert out.data.dtype == np.float32


def test_a_float64_target_does_not_widen_a_float32_prediction():
    p = Tensor(rand(3, 4).astype(np.float32), requires_grad=True)
    loss = mse(p, rand(3, 4))
    loss.backward()
    assert loss.data.dtype == np.float32 and p.grad.dtype == np.float32


def test_flow_batch_with_unsigned_images_does_not_wrap_or_truncate():
    x = np.full((50, 1, 3, 3), 200, dtype=np.uint8)
    x_t, t_scaled, target = flow_batch(x, np.random.default_rng(0))
    assert x_t.dtype == np.float64 and target.dtype == np.float64
    noise = x - target
    assert noise.min() > -6 and noise.max() < 6 and np.unique(noise).size > 100  # 200 minus noise, never wrapped
