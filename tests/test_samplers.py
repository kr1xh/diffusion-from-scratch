import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from scratchdiff.process import TIME_SCALE, posterior, x0_from_eps
from scratchdiff.samplers import (
    ddim_sigma,
    ddim_step,
    ddim_timesteps,
    sample_ancestral,
    sample_ddim,
    sample_euler,
    sample_midpoint,
)
from scratchdiff.schedule import cosine_betas, linear_betas, make_schedule

S100 = make_schedule(linear_betas(100))
COSINE = make_schedule(cosine_betas())


def oracle(s, x0):
    """The exact noise predictor for data x0: eps = (x - sqrt(ab) x0) / sqrt(1 - ab)."""

    def fn(x, t, y):
        ab = s.alpha_bar[t].reshape(-1, 1, 1, 1)
        return ((x - np.sqrt(ab) * x0) / np.sqrt(1 - ab)).astype(np.float32)

    return fn


def x0_batch(n=3, shape=(1, 8, 8)):
    return np.random.default_rng(0).uniform(-1, 1, (n, *shape)).astype(np.float32)


# timesteps


def test_timesteps_basic():
    np.testing.assert_array_equal(ddim_timesteps(1000, 1), [999])
    np.testing.assert_array_equal(ddim_timesteps(1000, 2), [0, 999])
    np.testing.assert_array_equal(ddim_timesteps(10, 10), np.arange(10))
    np.testing.assert_array_equal(ddim_timesteps(1000, 1, "quadratic"), [999])
    assert ddim_timesteps(1000, 50).dtype.kind == "i"


@pytest.mark.parametrize("name", ["linear", "quadratic"])
def test_the_spacing_name_is_compared_by_value(name):
    # a name built at run time, as a command-line argument is, is a different string object from the literal
    built = "".join(list(name))
    np.testing.assert_array_equal(ddim_timesteps(100, 5, built), ddim_timesteps(100, 5, name))
    assert not np.array_equal(ddim_timesteps(100, 5, "linear"), ddim_timesteps(100, 5, "quadratic"))


@pytest.mark.parametrize(
    "T,steps,kind", [(1000, 0, "linear"), (1000, -3, "linear"), (10, 11, "linear"), (1000, 1000, "quadratic"), (10, 5, "cubic")]
)
def test_timesteps_rejects_degenerate_requests(T, steps, kind):
    with pytest.raises(ValueError):
        ddim_timesteps(T, steps, kind)


@settings(max_examples=200, deadline=None)
@given(st.integers(2, 300).flatmap(lambda T: st.tuples(st.just(T), st.integers(1, T))))
def test_linear_timesteps_are_strictly_increasing_unique_and_end_at_T_minus_1(args):
    T, steps = args
    ts = ddim_timesteps(T, steps)
    assert len(ts) == steps and ts[-1] == T - 1 and ts[0] >= 0
    assert np.all(np.diff(ts) > 0)


def test_quadratic_spacing_refuses_step_counts_that_would_repeat_a_timestep():
    # the first gap is (T - 1) / (steps - 1) ** 2, which rounds to 0 once it drops below 0.5, at 46 steps for T = 1000
    assert len(ddim_timesteps(1000, 45, "quadratic")) == 45
    with pytest.raises(ValueError, match="repeat"):
        ddim_timesteps(1000, 46, "quadratic")


@pytest.mark.parametrize("steps", [2, 5, 10, 30])
def test_quadratic_timesteps_are_valid_and_denser_near_the_data(steps):
    ts = ddim_timesteps(1000, steps, "quadratic")
    assert len(ts) == steps and ts[0] == 0 and ts[-1] == 999 and np.all(np.diff(ts) > 0)
    if steps > 2:
        assert np.diff(ts)[0] < np.diff(ts)[-1]


# sigma and single step


def test_ddim_sigma_at_eta_1_equals_the_ddpm_posterior_variance():
    s = COSINE
    for t in list(range(s.T))[::37] + [s.T - 1]:
        np.testing.assert_allclose(ddim_sigma(s, t, t - 1, 1.0) ** 2, s.posterior_variance[t], rtol=1e-9, atol=1e-15)
    assert ddim_sigma(s, 0, -1, 1.0) == 0


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_ddim_sigma_is_zero_on_the_last_step_from_any_timestep(eta):
    # t_prev = -1 is the clean image, where alpha_bar is 1 and no noise is left to add
    np.testing.assert_array_equal(ddim_sigma(S100, np.array([1, 50, 99]), np.array([-1, -1, -1]), eta), 0.0)


def test_ddim_sigma_is_zero_at_eta_0_and_scales_with_eta():
    assert ddim_sigma(S100, 50, 49, 0.0) == 0
    np.testing.assert_allclose(ddim_sigma(S100, 50, 20, 0.5), 0.5 * ddim_sigma(S100, 50, 20, 1.0))


def test_more_timesteps_than_the_schedule_names_the_limit():
    with pytest.raises(ValueError, match="integer in 1..10, got 11"):
        ddim_timesteps(10, 11)


@pytest.mark.parametrize("t,t_prev,eta", [(5.0, 3, 1.0), (5, 3.0, 1.0), (5, 5, 1.0), (5, 6, 1.0), (5, -2, 1.0), (100, 3, 1.0), (150, 3, 1.0), (-1, -1, 1.0), (5, 3, -0.1), (5, 3, 1.5)])
def test_ddim_sigma_rejects_bad_arguments(t, t_prev, eta):
    with pytest.raises(ValueError):
        ddim_sigma(S100, t, t_prev, eta)


def test_ddim_step_mean_at_eta_1_equals_the_ddpm_posterior_mean():
    rng = np.random.default_rng(3)
    x_t, eps = rng.standard_normal((2, 4, 1, 4, 4))
    for t in (0, 1, 30, 99):
        out = ddim_step(S100, x_t, eps, t, t - 1, 1.0, np.zeros_like(x_t), clip=False)
        x0 = x0_from_eps(S100, x_t, np.full(4, t), eps)
        mean, _ = posterior(S100, x0, x_t, np.full(4, t))
        np.testing.assert_allclose(out, mean, atol=1e-9)


def test_ddim_step_adds_sigma_times_the_noise():
    rng = np.random.default_rng(4)
    x_t, eps, noise = rng.standard_normal((3, 2, 1, 4, 4))
    base = ddim_step(S100, x_t, eps, 60, 40, 0.7, np.zeros_like(x_t), clip=False)
    noisy = ddim_step(S100, x_t, eps, 60, 40, 0.7, noise, clip=False)
    np.testing.assert_allclose(noisy - base, ddim_sigma(S100, 60, 40, 0.7) * noise, atol=1e-12)


def test_ddim_step_clipping_recomputes_the_noise_estimate():
    x_t = np.full((1, 1, 2, 2), 0.5)
    eps = np.full_like(x_t, 50.0)  # x0 estimate is far below -1, so it clips to -1
    out = ddim_step(S100, x_t, eps, 50, 49, 0.0, np.zeros_like(x_t), clip=True)
    x0 = -np.ones_like(x_t)
    eps_clipped = (x_t - np.sqrt(S100.alpha_bar[50]) * x0) / np.sqrt(1 - S100.alpha_bar[50])
    expected = np.sqrt(S100.alpha_bar[49]) * x0 + np.sqrt(1 - S100.alpha_bar[49]) * eps_clipped
    np.testing.assert_allclose(out, expected, atol=1e-12)


# full samplers


@pytest.mark.parametrize("steps,kind", [(1, "linear"), (5, "linear"), (10, "quadratic"), (100, "linear")])
def test_ddim_with_an_oracle_recovers_x0(steps, kind):
    x0 = x0_batch()
    out = sample_ddim(oracle(S100, x0), S100, x0.shape, np.zeros(3, dtype=int), steps, rng=np.random.default_rng(1), kind=kind)
    assert out.dtype == np.float32 and out.shape == x0.shape
    np.testing.assert_allclose(out, x0, atol=1e-4)


def test_ddim_with_eta_1_and_an_oracle_also_recovers_x0():
    x0 = x0_batch()
    out = sample_ddim(oracle(S100, x0), S100, x0.shape, np.zeros(3, dtype=int), 20, eta=1.0, rng=np.random.default_rng(2))
    np.testing.assert_allclose(out, x0, atol=1e-3)


def test_ancestral_with_an_oracle_returns_x0():
    x0 = x0_batch()
    out = sample_ancestral(oracle(S100, x0), S100, x0.shape, np.zeros(3, dtype=int), np.random.default_rng(1))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, x0, atol=1e-4)


def test_the_model_sees_float32_images_integer_steps_and_labels():
    seen = []

    def fn(x, t, y):
        seen.append((x.dtype, x.shape, t.dtype, t.shape, y.dtype))
        return np.zeros(x.shape, dtype=np.float64)  # a float64 answer must not widen the next input

    y = np.array([3, 4])
    out = sample_ddim(fn, S100, (2, 1, 4, 4), y, 3, rng=np.random.default_rng(0))
    assert all(r == (np.float32, (2, 1, 4, 4), np.int64, (2,), y.dtype) for r in seen) and len(seen) == 3
    assert out.dtype == np.float32
    assert sample_ancestral(fn, S100, (2, 1, 4, 4), y, np.random.default_rng(0)).dtype == np.float32
    assert seen[-1][0] == np.float32


class CountingRng:
    """A generator wrapper that counts draws and can replace them by ones or by a constant."""

    def __init__(self, ones=False, fill=None):
        self.inner, self.draws, self.ones, self.fill = np.random.default_rng(0), 0, ones, fill

    def standard_normal(self, shape):
        self.draws += 1
        if self.fill is not None:
            return np.full(shape, self.fill)
        return np.ones(shape) if self.ones else self.inner.standard_normal(shape)


@pytest.mark.parametrize("eta,steps,draws", [(0.0, 5, 1), (1.0, 5, 5), (0.5, 1, 1)])
def test_ddim_draws_noise_only_when_it_uses_it(eta, steps, draws):
    rng = CountingRng()
    sample_ddim(lambda x, t, y: 0.1 * x, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), steps, eta=eta, rng=rng)
    assert rng.draws == draws  # one for the start, one per step except the last


def test_ancestral_draws_one_noise_per_step_except_the_last():
    rng = CountingRng()
    sample_ancestral(lambda x, t, y: 0.1 * x, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), rng)
    assert rng.draws == S100.T


@pytest.mark.parametrize("c", [1.0, 2.0, -0.5])
def test_ancestral_noise_is_scaled_by_the_posterior_standard_deviation(c):
    s = make_schedule(linear_betas(3))
    out = sample_ancestral(lambda x, t, y: np.zeros_like(x), s, (1, 1, 2, 2), np.zeros(1, dtype=int), CountingRng(fill=c), clip=False)
    x = np.full((1, 1, 2, 2), c)  # the start, since the stub returns c everywhere
    for t in (2, 1, 0):
        mean, var = posterior(s, x0_from_eps(s, x, np.array([t]), np.zeros_like(x)), x, np.array([t]))
        x = mean + (c * np.sqrt(var) if t > 0 else 0)
    np.testing.assert_allclose(out, x, atol=1e-5)


@pytest.mark.parametrize("shape", [(), (0, 1, 4, 4), (2, 0, 4, 4)])
def test_a_degenerate_shape_is_rejected(shape):
    with pytest.raises(ValueError, match="shape"):
        sample_ddim(lambda x, t, y: x, S100, shape, np.zeros(2, dtype=int), 3, rng=np.random.default_rng(0))


def test_ddim_calls_the_model_once_per_step_and_ancestral_once_per_schedule_step():
    calls = []

    def fn(x, t, y):
        calls.append(int(t[0]))
        return np.zeros_like(x)

    sample_ddim(fn, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), 7, rng=np.random.default_rng(0))
    assert len(calls) == 7 and calls == sorted(calls, reverse=True) and calls[0] == 99 and calls[-1] == 0
    calls.clear()
    sample_ancestral(fn, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), np.random.default_rng(0))
    assert calls == list(range(99, -1, -1))


@pytest.mark.parametrize("scale", [1e6, -1e6])
def test_clipping_bounds_the_output(scale):
    # the two signs push the clean-image estimate far below and far above the data range
    huge = lambda x, t, y: np.full_like(x, scale)  # noqa: E731
    y = np.zeros(2, dtype=int)
    for out in (
        sample_ddim(huge, S100, (2, 1, 4, 4), y, 10, eta=1.0, rng=np.random.default_rng(0)),
        sample_ancestral(huge, S100, (2, 1, 4, 4), y, np.random.default_rng(0)),
    ):
        assert np.all(np.isfinite(out)) and out.min() >= -1 and out.max() <= 1


def test_cosine_first_step_is_finite():
    # one step from t = 999: the x0 estimate divides by sqrt(alpha_bar) of about 5e-5
    rng = np.random.default_rng(5)
    fn = lambda x, t, y: rng.standard_normal(x.shape).astype(np.float32)  # noqa: E731
    out = sample_ddim(fn, COSINE, (4, 1, 8, 8), np.zeros(4, dtype=int), 1, rng=np.random.default_rng(0))
    assert np.all(np.isfinite(out)) and out.min() >= -1 and out.max() <= 1


def test_same_rng_seed_gives_identical_samples_and_the_seed_matters():
    fn = lambda x, t, y: 0.1 * x  # noqa: E731
    y = np.zeros(2, dtype=int)

    def run(seed, eta):
        return sample_ddim(fn, S100, (2, 1, 4, 4), y, 10, eta=eta, rng=np.random.default_rng(seed))

    for eta in (0.0, 1.0):
        np.testing.assert_array_equal(run(7, eta), run(7, eta))
        assert not np.array_equal(run(7, eta), run(8, eta))
    assert not np.allclose(run(7, 0.0), run(7, 1.0))  # the step noise changes the result for the same seed


def test_batch_of_one():
    x0 = x0_batch(1)
    out = sample_ddim(oracle(S100, x0), S100, x0.shape, np.zeros(1, dtype=int), 5, rng=np.random.default_rng(1))
    assert out.shape == (1, 1, 8, 8)
    np.testing.assert_allclose(out, x0, atol=1e-4)


def test_labels_must_be_one_integer_per_sample():
    fn = lambda x, t, y: np.zeros_like(x)  # noqa: E731
    wrong = (
        np.zeros(3, dtype=int), np.zeros(1, dtype=int), np.array(0), np.zeros((2, 1), dtype=int), np.zeros(2), np.array([True, False]),
    )
    for y in wrong:
        with pytest.raises(ValueError, match="labels"):
            sample_ddim(fn, S100, (2, 1, 4, 4), y, 3, rng=np.random.default_rng(0))
        with pytest.raises(ValueError, match="labels"):
            sample_ancestral(fn, S100, (2, 1, 4, 4), y, np.random.default_rng(0))


def test_more_steps_than_the_schedule_is_rejected():
    fn = lambda x, t, y: np.zeros_like(x)  # noqa: E731
    with pytest.raises(ValueError):
        sample_ddim(fn, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), 101, rng=np.random.default_rng(0))


@pytest.mark.parametrize("wrong", [(1, 1, 4, 4), (3, 1, 4, 4), (2, 1, 4, 3), (2, 1, 4, 5), (2, 1, 4, 4, 1)])
def test_a_model_with_the_wrong_output_shape_is_rejected(wrong):
    # smaller, larger and with an extra axis, so the check cannot depend on how the shapes compare
    fn = lambda x, t, y: np.zeros(wrong, dtype=np.float32)  # noqa: E731
    with pytest.raises(ValueError, match="model output"):
        sample_ddim(fn, S100, (2, 1, 4, 4), np.zeros(2, dtype=int), 3, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="model output"):
        sample_ancestral(fn, S100, (2, 1, 4, 4), np.zeros(2, dtype=int), np.random.default_rng(0))


def test_a_batch_of_plain_numbers_can_be_sampled():
    # shape (B,): one number per sample, with no channel or pixel axes
    y = np.zeros(3, dtype=int)
    fn = lambda x, t, y: np.zeros_like(x)  # noqa: E731
    assert sample_ddim(fn, S100, (3,), y, 4, rng=np.random.default_rng(0)).shape == (3,)
    assert sample_ancestral(fn, S100, (3,), y, np.random.default_rng(0)).shape == (3,)
    assert sample_euler(fn, (3,), y, 4, np.random.default_rng(0)).shape == (3,)


def test_a_model_that_returns_nan_stops_the_sampler():
    fn = lambda x, t, y: np.full_like(x, np.nan)  # noqa: E731
    with pytest.raises(FloatingPointError, match="non-finite"):
        sample_ddim(fn, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), 3, rng=np.random.default_rng(0))
    with pytest.raises(FloatingPointError, match="non-finite"):
        sample_ancestral(fn, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), np.random.default_rng(0))


# added after review: tests that pin the intermediate steps, not only the last one


def test_the_deterministic_ddim_path_follows_the_forward_process():
    # with eta = 0 every intermediate x is q_sample(x0, t, eps_T), whatever the spacing of the steps
    for s, steps in ((S100, 7), (COSINE, 10)):
        x0, seen = x0_batch(), []
        base = oracle(s, x0)

        def fn(x, t, y):
            seen.append((int(t[0]), x.copy()))
            return base(x, t, y)

        sample_ddim(fn, s, x0.shape, np.zeros(3, dtype=int), steps, rng=np.random.default_rng(1), kind="linear")
        t_first, x_T = seen[0]
        eps_T = (x_T - np.sqrt(s.alpha_bar[t_first]) * x0) / np.sqrt(1 - s.alpha_bar[t_first])
        assert len(seen) == steps
        for t, x in seen:
            expected = np.sqrt(s.alpha_bar[t]) * x0 + np.sqrt(1 - s.alpha_bar[t]) * eps_T
            np.testing.assert_allclose(x, expected, atol=2e-3)


@pytest.mark.parametrize("s", [S100, COSINE], ids=["linear", "cosine"])
def test_a_ddim_step_between_distant_steps_lands_on_the_forward_process(s):
    rng = np.random.default_rng(6)
    x0 = rng.uniform(-1, 1, (3, 1, 4, 4))
    noise = rng.standard_normal(x0.shape)
    for t, t_prev in ((60, 20), (99, 0), (30, 29), (50, -1)):
        x_t = np.sqrt(s.alpha_bar[t]) * x0 + np.sqrt(1 - s.alpha_bar[t]) * noise
        want = x0 if t_prev < 0 else np.sqrt(s.alpha_bar[t_prev]) * x0 + np.sqrt(1 - s.alpha_bar[t_prev]) * noise
        for clip in (False, True):
            np.testing.assert_allclose(ddim_step(s, x_t, noise, t, t_prev, 0.0, 0.0, clip), want, atol=1e-9)


def test_ddim_sigma_matches_a_hand_computed_value_between_distant_steps():
    ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 100))  # built here, not taken from the Schedule
    assert 0.7 * np.sqrt((1 - ab[20]) / (1 - ab[50])) * np.sqrt(1 - ab[50] / ab[20]) == pytest.approx(0.1343515450318031, rel=1e-12)
    np.testing.assert_allclose(ddim_sigma(S100, 50, 20, 0.7), 0.1343515450318031, rtol=1e-9)
    assert ddim_sigma(S100, 50, 20, 0.7) != ddim_sigma(S100, 50, 49, 0.7)


def test_ddim_step_keeps_float32():
    x_t, eps = (np.random.default_rng(7).standard_normal((2, 2, 1, 4, 4)).astype(np.float32)[i] for i in range(2))
    noise = np.ones_like(x_t)
    assert ddim_step(S100, x_t, eps, 60, 20, 0.5, noise, clip=True).dtype == np.float32
    assert ddim_step(S100, x_t, eps, 60, -1, 0.0, noise, clip=False).dtype == np.float32


def test_exact_timesteps_are_pinned():
    np.testing.assert_array_equal(ddim_timesteps(1000, 5), [0, 250, 500, 749, 999])
    np.testing.assert_array_equal(ddim_timesteps(1000, 5, "quadratic"), [0, 62, 250, 562, 999])
    assert ddim_timesteps(1000, 1).dtype == np.int64 and ddim_timesteps(1000, 5).dtype == np.int64


@pytest.mark.parametrize("steps", [5.0, True, "3", None])
def test_steps_must_be_an_integer(steps):
    with pytest.raises(ValueError, match="integer"):
        ddim_timesteps(1000, steps)


def test_zero_steps_name_the_limit():
    with pytest.raises(ValueError, match="must be an integer in 1..1000"):
        ddim_timesteps(1000, 0)


@pytest.mark.parametrize("eta", [2.0, -0.5, float("nan")])
def test_a_bad_eta_fails_before_any_model_call_or_noise_draw(eta):
    calls, rng = [], CountingRng()
    with pytest.raises(ValueError, match="eta"):
        sample_ddim(lambda x, t, y: calls.append(1) or np.zeros_like(x), S100, (1, 1, 4, 4), np.zeros(1, dtype=int), 3, eta=eta, rng=rng)
    assert calls == [] and rng.draws == 0


def test_the_model_receives_int64_steps():
    seen = []
    sample_ddim(lambda x, t, y: seen.append(t.dtype) or np.zeros_like(x), S100, (1, 1, 4, 4), np.zeros(1, dtype=int), 3, rng=np.random.default_rng(0))
    assert set(seen) == {np.dtype(np.int64)}


def test_cosine_ancestral_with_an_oracle_returns_x0():
    x0 = x0_batch(2)
    out = sample_ancestral(oracle(COSINE, x0), COSINE, x0.shape, np.zeros(2, dtype=int), np.random.default_rng(1))
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, x0, atol=2e-3)


def test_without_clipping_a_one_step_cosine_run_stays_finite():
    rng = np.random.default_rng(5)
    fn = lambda x, t, y: rng.standard_normal(x.shape).astype(np.float32)  # noqa: E731
    out = sample_ddim(fn, COSINE, (2, 1, 8, 8), np.zeros(2, dtype=int), 1, rng=np.random.default_rng(0), clip=False)
    assert np.all(np.isfinite(out)) and np.abs(out).max() > 1  # the amplification that clipping removes


def test_rng_none_draws_fresh_noise():
    fn = lambda x, t, y: np.zeros_like(x)  # noqa: E731
    a = sample_ddim(fn, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), 2)
    b = sample_ddim(fn, S100, (1, 1, 4, 4), np.zeros(1, dtype=int), 2)
    assert a.shape == (1, 1, 4, 4) and not np.array_equal(a, b)


# flow samplers: time 0 is noise, time 1 is data, the model sees t * TIME_SCALE


def flow_oracle(x_data):
    """The exact velocity of the straight path to x_data: (x_data - x) / (1 - t)."""

    def fn(x, t, y):
        return ((x_data - x) / (1 - t / TIME_SCALE).reshape(-1, 1, 1, 1)).astype(np.float32)

    return fn


@pytest.mark.parametrize("sampler", [sample_euler, sample_midpoint])
@pytest.mark.parametrize("steps", [1, 4, 50])
def test_flow_samplers_with_the_oracle_velocity_are_exact(sampler, steps):
    x_data = x0_batch()
    out = sampler(flow_oracle(x_data), x_data.shape, np.zeros(3, dtype=int), steps, np.random.default_rng(1))
    assert out.dtype == np.float32 and out.shape == x_data.shape
    np.testing.assert_allclose(out, x_data, atol=1e-4)


@pytest.mark.parametrize("sampler,per_step", [(sample_euler, 1), (sample_midpoint, 2)])
def test_flow_call_counts_and_times(sampler, per_step):
    seen = []

    def fn(x, t, y):
        seen.append((t.copy(), x.dtype, y.copy()))
        return np.zeros_like(x)

    y = np.array([1, 2])
    sampler(fn, (2, 1, 4, 4), y, 5, np.random.default_rng(0))
    assert len(seen) == 5 * per_step
    h = 1 / 5
    expected = [k * h for k in range(5)] if per_step == 1 else [k * h + o for k in range(5) for o in (0, h / 2)]
    for (t, dtype, labels), want in zip(seen, expected):
        assert t.shape == (2,) and t.dtype == np.float64 and dtype == np.float32
        np.testing.assert_allclose(t, want * TIME_SCALE)
        np.testing.assert_array_equal(labels, y)


def test_midpoint_is_more_accurate_than_euler_on_a_curved_flow():
    # v(x, t) = x from x = 1 over [0, 1] ends at e
    grow = lambda x, t, y: x  # noqa: E731
    args = ((1, 1, 1, 1), np.zeros(1, dtype=int), 20)
    euler = sample_euler(grow, *args, CountingRng(ones=True)).item()
    mid = sample_midpoint(grow, *args, CountingRng(ones=True)).item()
    assert euler == pytest.approx((1 + 1 / 20) ** 20, rel=1e-5)
    assert mid == pytest.approx((1 + 1 / 20 + 1 / 800) ** 20, rel=1e-5)
    assert abs(mid - np.e) < abs(euler - np.e) / 10


@pytest.mark.parametrize("sampler", [sample_euler, sample_midpoint])
def test_flow_samplers_start_from_the_rng_noise_and_are_seeded(sampler):
    fn = lambda x, t, y: -x  # noqa: E731
    run = lambda seed: sampler(fn, (2, 1, 4, 4), np.zeros(2, dtype=int), 6, np.random.default_rng(seed))  # noqa: E731
    np.testing.assert_array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))
    rng = CountingRng()
    sampler(fn, (2, 1, 4, 4), np.zeros(2, dtype=int), 6, rng)
    assert rng.draws == 1  # no noise is injected during the flow


@pytest.mark.parametrize("sampler", [sample_euler, sample_midpoint])
@pytest.mark.parametrize("steps", [0, -1, 1.0, True, None])
def test_flow_samplers_reject_bad_step_counts(sampler, steps):
    with pytest.raises(ValueError, match="steps"):
        sampler(lambda x, t, y: x, (1, 1, 4, 4), np.zeros(1, dtype=int), steps, np.random.default_rng(0))


@pytest.mark.parametrize("sampler", [sample_euler, sample_midpoint])
def test_flow_samplers_validate_labels_shape_and_model_output(sampler):
    rng, ok = np.random.default_rng(0), lambda x, t, y: np.zeros_like(x)  # noqa: E731
    for y in (np.zeros(3, dtype=int), np.zeros(2), np.array([True, False])):
        with pytest.raises(ValueError, match="labels"):
            sampler(ok, (2, 1, 4, 4), y, 3, rng)
    with pytest.raises(ValueError, match="shape"):
        sampler(ok, (0, 1, 4, 4), np.zeros(0, dtype=int), 3, rng)
    with pytest.raises(ValueError, match="model output"):
        sampler(lambda x, t, y: np.zeros((1, 1, 4, 4)), (2, 1, 4, 4), np.zeros(2, dtype=int), 3, rng)
    with pytest.raises(FloatingPointError, match="non-finite"):
        sampler(lambda x, t, y: np.full_like(x, np.inf), (1, 1, 4, 4), np.zeros(1, dtype=int), 3, rng)


@pytest.mark.parametrize("sampler", [sample_euler, sample_midpoint])
def test_flow_samplers_keep_float32_when_the_model_answers_in_float64(sampler):
    seen = []

    def fn(x, t, y):
        seen.append(x.dtype)
        return np.ones(x.shape)  # float64

    out = sampler(fn, (1, 1, 4, 4), np.zeros(1, dtype=int), 3, np.random.default_rng(0))
    assert out.dtype == np.float32 and set(seen) == {np.dtype(np.float32)}


@pytest.mark.parametrize("sampler", [sample_euler, sample_midpoint])
def test_a_batch_of_one_and_a_single_step(sampler):
    x_data = x0_batch(1)
    out = sampler(flow_oracle(x_data), x_data.shape, np.zeros(1, dtype=int), 1, np.random.default_rng(2))
    assert out.shape == (1, 1, 8, 8)
    np.testing.assert_allclose(out, x_data, atol=1e-4)


@pytest.mark.parametrize("steps", [1, 4, 7])
def test_flow_samplers_match_closed_forms_for_a_time_only_velocity(steps):
    # v = t^2 does not depend on x, so each scheme's sum is known: this pins the time grid and the midpoint formula
    n, start = steps, np.ones((1, 1, 1, 1), dtype=np.float32)
    rng = CountingRng(ones=True)
    square = lambda x, t, y: np.full_like(x, (t[0] / TIME_SCALE) ** 2)  # noqa: E731
    euler = sample_euler(square, start.shape, np.zeros(1, dtype=int), n, rng).item() - 1
    mid = sample_midpoint(square, start.shape, np.zeros(1, dtype=int), n, CountingRng(ones=True)).item() - 1
    assert euler == pytest.approx((n - 1) * (2 * n - 1) / (6 * n**2), abs=1e-6)
    assert mid == pytest.approx(1 / 3 - 1 / (12 * n**2), abs=1e-6)  # trapezoid (Heun) would give 1/3 + 1/(6 n^2)


@pytest.mark.parametrize("sampler", [sample_euler, sample_midpoint])
def test_a_numpy_integer_step_count_gives_the_same_samples_as_an_int(sampler):
    fn = lambda x, t, y: 0.3 * x + 0.1  # noqa: E731
    run = lambda steps: sampler(fn, (2, 1, 4, 4), np.zeros(2, dtype=int), steps, np.random.default_rng(5))  # noqa: E731
    np.testing.assert_array_equal(run(np.int64(50)), run(50))


def test_a_model_that_edits_its_timesteps_in_place_cannot_corrupt_the_samplers():
    def mutate(x, t, y):
        t += 1
        return np.zeros_like(x)

    s = make_schedule(linear_betas(10))
    y = np.zeros(1, dtype=int)
    sample_ancestral(mutate, s, (1, 1, 4, 4), y, np.random.default_rng(0))
    sample_ddim(mutate, s, (1, 1, 4, 4), y, 5, eta=1.0, rng=np.random.default_rng(0))
    sample_euler(mutate, (1, 1, 4, 4), y, 3, np.random.default_rng(0))
    sample_midpoint(mutate, (1, 1, 4, 4), y, 3, np.random.default_rng(0))
