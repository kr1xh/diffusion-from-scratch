import warnings

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from scratchdiff.process import (
    TIME_SCALE,
    eps_from_x0,
    flow_path,
    flow_target,
    posterior,
    q_sample,
    x0_from_eps,
)
from scratchdiff.schedule import cosine_betas, linear_betas, make_schedule

LINEAR = make_schedule(linear_betas())
COSINE = make_schedule(cosine_betas())
RNG = np.random.default_rng(0)


def batch(n=4, shape=(1, 6, 6)):
    return RNG.standard_normal((n, *shape)), RNG.standard_normal((n, *shape))


def test_q_sample_matches_the_closed_form():
    x0, noise = batch()
    t = np.array([0, 10, 500, 999])
    out = q_sample(LINEAR, x0, t, noise)
    for k, i in enumerate(t):
        expected = np.sqrt(LINEAR.alpha_bar[i]) * x0[k] + np.sqrt(1 - LINEAR.alpha_bar[i]) * noise[k]
        np.testing.assert_allclose(out[k], expected, rtol=1e-12)
    assert out.shape == x0.shape and out.dtype == np.float64


@pytest.mark.parametrize("i", [0, 500, 999])
def test_q_sample_preserves_unit_variance(i):
    rng = np.random.default_rng(1)
    n = 200_000
    x0, noise = rng.standard_normal((n, 1, 1, 1)), rng.standard_normal((n, 1, 1, 1))
    x_t = q_sample(LINEAR, x0, np.full(n, i), noise)
    assert abs(x_t.var() - 1) < 0.02


def test_eps_and_x0_round_trip():
    x0, noise = batch()
    t = np.array([0, 3, 400, 999])
    x_t = q_sample(LINEAR, x0, t, noise)
    np.testing.assert_allclose(eps_from_x0(LINEAR, x_t, t, x0), noise, atol=1e-10)
    np.testing.assert_allclose(x0_from_eps(LINEAR, x_t, t, noise), x0, atol=1e-8)


def test_the_last_cosine_step_stays_finite_and_round_trips():
    x0, noise = batch()
    t = np.full(4, COSINE.T - 1)
    x_t = q_sample(COSINE, x0, t, noise)
    assert np.all(np.isfinite(x_t))
    np.testing.assert_allclose(x0_from_eps(COSINE, x_t, t, noise), x0, atol=1e-6)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.integers(0, 999), min_size=1, max_size=8), st.integers(0, 2**32 - 1))
def test_round_trip_property(ts, seed):
    rng = np.random.default_rng(seed)
    x0, noise = rng.standard_normal((len(ts), 2, 3, 3)), rng.standard_normal((len(ts), 2, 3, 3))
    t = np.array(ts)
    x_t = q_sample(LINEAR, x0, t, noise)
    np.testing.assert_allclose(x0_from_eps(LINEAR, x_t, t, noise), x0, atol=1e-8)
    np.testing.assert_allclose(eps_from_x0(LINEAR, x_t, t, x0), noise, atol=1e-8)


def test_a_batch_of_one_works():
    x0, noise = batch(1)
    t = np.array([7])
    x_t = q_sample(LINEAR, x0, t, noise)
    assert x_t.shape == x0.shape
    mean, var = posterior(LINEAR, x0, x_t, t)
    assert mean.shape == x0.shape and var.shape == (1, 1, 1, 1)


def test_posterior_returns_the_schedule_coefficients():
    x0, x_t = batch()
    t = np.array([0, 1, 500, 999])
    mean, var = posterior(LINEAR, x0, x_t, t)
    for k, i in enumerate(t):
        expected = LINEAR.posterior_coef_x0[i] * x0[k] + LINEAR.posterior_coef_xt[i] * x_t[k]
        np.testing.assert_allclose(mean[k], expected, rtol=1e-12)
        assert var[k].item() == LINEAR.posterior_variance[i]
    assert var.shape == (4, 1, 1, 1)


def test_posterior_mean_equals_the_epsilon_form_of_the_paper():
    # DDPM Eq. 11: mean = (x_t - beta / sqrt(1 - ab) * eps) / sqrt(alpha), the same mean written with the noise
    x0, noise = batch()
    t = np.array([1, 20, 600, 999])
    x_t = q_sample(LINEAR, x0, t, noise)
    mean, _ = posterior(LINEAR, x0, x_t, t)
    shape = (-1, 1, 1, 1)
    beta, ab, alpha = (a[t].reshape(shape) for a in (LINEAR.betas, LINEAR.alpha_bar, LINEAR.alphas))
    np.testing.assert_allclose(mean, (x_t - beta / np.sqrt(1 - ab) * noise) / np.sqrt(alpha), atol=1e-9)


def test_the_first_step_posterior_is_the_data():
    x0, x_t = batch()
    mean, var = posterior(LINEAR, x0, x_t, np.zeros(4, dtype=int))
    np.testing.assert_allclose(mean, x0)
    assert np.all(var == 0)


def test_float32_inputs_stay_float32():
    x0, noise = (a.astype(np.float32) for a in batch())
    t = np.array([5, 50, 500, 900])
    x_t = q_sample(LINEAR, x0, t, noise)
    assert x_t.dtype == np.float32
    assert eps_from_x0(LINEAR, x_t, t, x0).dtype == np.float32
    assert posterior(LINEAR, x0, x_t, t)[0].dtype == np.float32


def test_integer_inputs_give_float_output():
    x0 = np.arange(8).reshape(2, 1, 2, 2)
    noise = np.ones_like(x0)
    out = q_sample(LINEAR, x0, np.array([3, 4]), noise)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out[0], np.sqrt(LINEAR.alpha_bar[3]) * x0[0] + np.sqrt(1 - LINEAR.alpha_bar[3]))
    assert flow_target(x0, noise).dtype == np.float64


def test_unsigned_images_do_not_wrap_around():
    noise, data = np.full((1, 2), 5, np.uint8), np.zeros((1, 2), np.uint8)
    np.testing.assert_array_equal(flow_target(noise, data), [[-5.0, -5.0]])
    np.testing.assert_allclose(flow_path(noise, data, np.array([0.5])), [[2.5, 2.5]])
    assert q_sample(LINEAR, noise, np.array([0]), data).dtype == np.float64


@pytest.mark.parametrize("bad", [np.array([True, False, True, False]), np.array(["0.5"] * 4)])
def test_flow_times_must_be_numbers(bad):
    noise, data = batch()
    with pytest.raises(ValueError, match="numbers"):
        flow_path(noise, data, bad)


def test_an_empty_batch_passes_through():
    empty = np.zeros((0, 1, 4, 4))
    t = np.array([], dtype=int)
    assert q_sample(LINEAR, empty, t, empty).shape == empty.shape
    assert flow_path(empty, empty, np.zeros(0)).shape == empty.shape


def test_flow_path_keeps_float32():
    noise, data = (a.astype(np.float32) for a in batch())
    assert flow_path(noise, data, np.full(4, 0.5)).dtype == np.float32


def test_flow_path_endpoints():
    noise, data = batch()
    np.testing.assert_array_equal(flow_path(noise, data, np.zeros(4)), noise)
    np.testing.assert_array_equal(flow_path(noise, data, np.ones(4)), data)


def test_flow_path_slope_is_the_target():
    noise, data = batch()
    t, h = np.array([0.1, 0.4, 0.7, 0.9]), 1e-4
    slope = (flow_path(noise, data, t + h) - flow_path(noise, data, t)) / h
    np.testing.assert_allclose(slope, flow_target(noise, data), atol=1e-8)
    np.testing.assert_array_equal(flow_target(noise, data), data - noise)


def test_flow_path_is_a_per_sample_blend():
    noise, data = batch()
    t = np.array([0.0, 0.25, 0.5, 1.0])
    out = flow_path(noise, data, t)
    for k in range(4):
        np.testing.assert_allclose(out[k], (1 - t[k]) * noise[k] + t[k] * data[k])


def test_time_scale_matches_the_default_diffusion_range():
    assert TIME_SCALE == LINEAR.T == 1000.0


@pytest.mark.parametrize("bad", [np.array([1.5, 2.5, 3.5, 4.5]), np.array([1.0, 2.0, 3.0, 4.0]), np.array([True] * 4)])
def test_float_or_bool_timesteps_are_rejected(bad):
    x0, noise = batch()
    for call in (
        lambda: q_sample(LINEAR, x0, bad, noise),
        lambda: eps_from_x0(LINEAR, x0, bad, noise),
        lambda: x0_from_eps(LINEAR, x0, bad, noise),
        lambda: posterior(LINEAR, x0, noise, bad),
    ):
        with pytest.raises(ValueError, match="integer"):
            call()


@pytest.mark.parametrize("bad", [np.array([-1, 0, 1, 2]), np.array([0, 1, 2, 1000]), np.array([0, 1, 2, 10**6])])
def test_timesteps_outside_the_schedule_are_rejected(bad):
    # a negative index would silently wrap around to the other end of the schedule
    x0, noise = batch()
    with pytest.raises(ValueError, match=r"range \[0, 999\]"):
        q_sample(LINEAR, x0, bad, noise)
    with pytest.raises(ValueError, match=r"range \[0, 999\]"):
        posterior(LINEAR, x0, noise, bad)


def test_timesteps_must_match_the_batch():
    x0, noise = batch()
    # too few, too many, an extra axis on either side and a scalar; some of these would broadcast silently
    for t in (np.array([1, 2, 3]), np.arange(5), np.array([[1, 2, 3, 4]]), np.arange(4).reshape(4, 1), np.array(5)):
        with pytest.raises(ValueError, match="batch"):
            q_sample(LINEAR, x0, t, noise)


def test_array_shapes_must_match():
    # each odd shape broadcasts against the batch, so only an explicit check can refuse it
    x0, noise = batch()
    t = np.zeros(4, dtype=int)
    with pytest.raises(ValueError, match="same shape"):
        q_sample(LINEAR, x0, t, noise[:, :, :1])
    with pytest.raises(ValueError, match="same shape"):
        posterior(LINEAR, x0, noise[:1], t)
    with pytest.raises(ValueError, match="same shape"):
        flow_path(noise, x0[:, :, :1], np.zeros(4))
    with pytest.raises(ValueError, match="same shape"):
        flow_target(noise, x0[:1])


def test_array_shapes_must_match_in_either_order():
    # the check must not depend on which of the two arrays is the larger one
    x0, noise = batch()
    t = np.zeros(4, dtype=int)
    with pytest.raises(ValueError, match="same shape"):
        q_sample(LINEAR, noise[:, :, :1], t, x0)
    with pytest.raises(ValueError, match="same shape"):
        posterior(LINEAR, x0[:1], noise, t)
    with pytest.raises(ValueError, match="same shape"):
        flow_path(x0[:, :, :1], noise, np.zeros(4))
    with pytest.raises(ValueError, match="same shape"):
        flow_target(x0[:1], noise)


def test_scalars_are_not_a_batch():
    with pytest.raises(ValueError, match="batch of arrays"):
        q_sample(LINEAR, np.float64(1.0), np.array([0]), np.float64(1.0))
    with pytest.raises(ValueError, match="batch of arrays"):
        flow_target(1.0, 2.0)
    # a scalar in front is refused as a scalar, not as a shape mismatch with the array behind it
    with pytest.raises(ValueError, match="batch of arrays"):
        q_sample(LINEAR, np.float64(1.0), np.array([0]), np.ones(3))
    with pytest.raises(ValueError, match="batch of arrays"):
        flow_target(1.0, np.ones(3))


def test_one_number_per_sample_is_a_valid_batch():
    rng = np.random.default_rng(1)
    x0, noise = rng.standard_normal(4), rng.standard_normal(4)
    t = np.array([0, 10, 500, 999])
    expected = np.sqrt(LINEAR.alpha_bar[t]) * x0 + np.sqrt(1 - LINEAR.alpha_bar[t]) * noise
    np.testing.assert_allclose(q_sample(LINEAR, x0, t, noise), expected, rtol=1e-12)
    s = np.array([0.0, 0.25, 0.5, 1.0])
    out = flow_path(noise, x0, s)
    np.testing.assert_allclose(out, (1 - s) * noise + s * x0, rtol=1e-12)
    assert out.shape == (4,)


@pytest.mark.parametrize("bad", [np.array([-0.1, 0, 0, 0]), np.array([0, 0, 0, 1.1]), np.array([np.nan, 0, 0, 0])])
def test_flow_times_outside_the_unit_interval_are_rejected(bad):
    noise, data = batch()
    with pytest.raises(ValueError, match="between 0 and 1"):
        flow_path(noise, data, bad)


def test_flow_times_must_match_the_batch():
    noise, data = batch()
    # too few, too many, an extra axis on either side and a scalar; some of these would broadcast silently
    for bad in (np.zeros(3), np.zeros(5), np.zeros((4, 1)), np.zeros((1, 4)), np.array(0.5)):
        with pytest.raises(ValueError, match="batch"):
            flow_path(noise, data, bad)


def test_refusing_flow_times_raises_no_warnings():
    noise, data = batch()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="between 0 and 1"):
            flow_path(noise, data, np.array([0.0, 0.5, 1.5, 0.2]))
