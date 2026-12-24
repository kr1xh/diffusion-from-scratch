import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from scratchdiff.schedule import Schedule, cosine_betas, linear_betas, make_schedule


def f(u, s=0.008):
    return np.cos((u + s) / (1 + s) * np.pi / 2) ** 2


def test_linear_endpoints_and_length():
    b = linear_betas()
    assert len(b) == 1000 and b.dtype == np.float64
    assert b[0] == pytest.approx(1e-4) and b[-1] == pytest.approx(0.02)
    assert np.all(np.diff(b) > 0)


def test_linear_with_a_single_step_is_the_start_value():
    np.testing.assert_array_equal(linear_betas(1), [1e-4])


def test_cosine_matches_the_closed_form():
    T = 1000
    b = cosine_betas(T)
    ab = np.cumprod(1 - b)
    i = np.arange(T - 1)  # the last beta is clipped, so the closed form stops one short
    np.testing.assert_allclose(ab[i], f((i + 1) / T) / f(0), rtol=1e-10)


def test_cosine_last_beta_is_clipped():
    b = cosine_betas(1000)
    assert b[-1] == 0.999 and b.max() <= 0.999 and b.min() > 0


def test_cosine_max_beta_is_respected():
    assert cosine_betas(100, max_beta=0.5).max() == 0.5


@pytest.mark.parametrize("make", [linear_betas, cosine_betas])
def test_a_schedule_needs_at_least_one_step(make):
    with pytest.raises(ValueError):
        make(0)


def test_alpha_bar_is_decreasing_in_the_unit_interval():
    for betas in (linear_betas(), cosine_betas()):
        ab = make_schedule(betas).alpha_bar
        assert np.all(np.diff(ab) < 0) and ab[0] < 1 and ab[-1] > 0


def test_posterior_matches_brute_force_gaussian_conditioning():
    rng = np.random.default_rng(0)
    betas = rng.uniform(0.01, 0.3, 6)
    s = make_schedule(betas)
    x0, x_t = 0.7, -0.4
    for i in range(1, 6):
        # x_{t-1} | x0 ~ N(sqrt(ab_prev) x0, 1 - ab_prev); x_t = sqrt(alpha) x_{t-1} + sqrt(beta) e. Condition the joint on x_t.
        c11 = 1 - s.alpha_bar_prev[i]
        c12 = np.sqrt(s.alphas[i]) * c11
        c22 = s.alphas[i] * c11 + betas[i]
        assert c22 == pytest.approx(1 - s.alpha_bar[i])
        mean = np.sqrt(s.alpha_bar_prev[i]) * x0 + c12 / c22 * (x_t - np.sqrt(s.alpha_bar[i]) * x0)
        var = c11 - c12**2 / c22
        assert s.posterior_variance[i] == pytest.approx(var, rel=1e-10)
        assert s.posterior_coef_x0[i] * x0 + s.posterior_coef_xt[i] * x_t == pytest.approx(mean, rel=1e-10)
    assert s.posterior_variance[0] == 0
    assert s.posterior_coef_x0[0] == pytest.approx(1) and s.posterior_coef_xt[0] == 0


def test_posterior_log_variance_is_finite():
    for betas in (linear_betas(), cosine_betas()):
        s = make_schedule(betas)
        assert np.all(np.isfinite(s.posterior_log_variance))
        assert s.posterior_log_variance[0] == np.log(s.posterior_variance[1])
        np.testing.assert_allclose(s.posterior_log_variance[1:], np.log(s.posterior_variance[1:]))


def test_sqrt_fields_and_the_step_count():
    s = make_schedule(linear_betas(50))
    assert s.T == 50
    np.testing.assert_allclose(s.sqrt_ab**2 + s.sqrt_1m_ab**2, 1.0, rtol=1e-12)
    np.testing.assert_allclose(s.alphas, 1 - s.betas)
    assert all(a.dtype == np.float64 for a in (s.betas, s.alpha_bar, s.posterior_coef_xt))


def test_the_schedule_is_immutable():
    s = make_schedule(linear_betas(10))
    with pytest.raises(ValueError):
        s.betas[0] = 0.5
    with pytest.raises(AttributeError):
        s.betas = np.ones(10)


def test_make_schedule_does_not_alias_the_input():
    betas = linear_betas(10)
    s = make_schedule(betas)
    betas[0] = 0.5
    assert s.betas[0] == pytest.approx(1e-4)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.array([0.1]), "1-D array with at least 2"),
        (np.array([]), "1-D array with at least 2"),
        (np.array(0.5), "1-D array with at least 2"),
        (np.ones((2, 2)) * 0.1, "1-D array with at least 2"),
        (np.array([0.1, 0.0]), "strictly between 0 and 1"),
        (np.array([0.1, 1.0]), "strictly between 0 and 1"),
        (np.array([0.1, 1.5]), "strictly between 0 and 1"),
        (np.array([0.1, -0.2]), "strictly between 0 and 1"),
        (np.array([0.1, np.nan]), "strictly between 0 and 1"),
    ],
    ids=["one-step", "empty", "zero-d", "2d", "zero", "one", "above-one", "negative", "nan"],
)
def test_make_schedule_rejects_bad_betas(bad, message):
    with pytest.raises(ValueError, match=message):
        make_schedule(bad)


def test_the_default_schedules_have_one_thousand_steps():
    assert len(linear_betas()) == 1000 and len(cosine_betas()) == 1000


def test_a_one_step_cosine_schedule_is_the_clipped_maximum():
    np.testing.assert_array_equal(cosine_betas(1), [0.999])


@pytest.mark.parametrize("make", [linear_betas, cosine_betas])
def test_sqrt_fields_hold_over_the_whole_default_schedule(make):
    s = make_schedule(make())
    np.testing.assert_allclose(s.sqrt_ab**2 + s.sqrt_1m_ab**2, 1.0, rtol=1e-12)


@pytest.mark.parametrize("make", [linear_betas, cosine_betas])
def test_posterior_coefficients_match_the_ddim_form_over_the_whole_schedule(make):
    # With e = (x_t - sqrt(ab) x0) / sqrt(1 - ab) the posterior mean is sqrt(ab_prev) x0 + sqrt(1 - ab_prev - var) e.
    s = make_schedule(make())
    k = np.sqrt(1 - s.alpha_bar_prev - s.posterior_variance)
    root = np.sqrt(1 - s.alpha_bar)
    np.testing.assert_allclose(s.posterior_coef_xt[1:], (k / root)[1:], rtol=1e-8)
    np.testing.assert_allclose(s.posterior_coef_x0[1:], (np.sqrt(s.alpha_bar_prev) - k * s.sqrt_ab / root)[1:], rtol=1e-8)


def test_a_beta_too_small_for_float64_is_rejected():
    with pytest.raises(ValueError, match="too small"):
        make_schedule(np.array([1e-17, 0.1]))


def test_a_two_step_schedule_has_the_hand_computed_values():
    s = make_schedule(np.array([0.1, 0.2]))
    np.testing.assert_allclose(s.alpha_bar, [0.9, 0.72])
    np.testing.assert_allclose(s.alpha_bar_prev, [1.0, 0.9])
    np.testing.assert_allclose(s.posterior_variance, [0.0, 0.1 / 0.28 * 0.2])
    np.testing.assert_allclose(s.posterior_coef_x0, [1.0, np.sqrt(0.9) * 0.2 / 0.28])
    np.testing.assert_allclose(s.posterior_coef_xt, [0.0, np.sqrt(0.8) * 0.1 / 0.28])
    np.testing.assert_allclose(s.posterior_log_variance, np.log([0.1 / 0.28 * 0.2] * 2))


@pytest.mark.parametrize("offset", [0.0, 0.008, 0.05])
def test_cosine_closed_form_for_other_offsets(offset):
    T = 200
    b = cosine_betas(T, s=offset)
    i = np.arange(T - 1)
    np.testing.assert_allclose(np.cumprod(1 - b)[i], f((i + 1) / T, offset) / f(0, offset), rtol=1e-10)


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(1e-5, 0.5), min_size=2, max_size=50))
def test_schedule_invariants(betas):
    s = make_schedule(np.array(betas))
    assert isinstance(s, Schedule)
    assert s.alpha_bar_prev[0] == 1
    np.testing.assert_array_equal(s.alpha_bar_prev[1:], s.alpha_bar[:-1])
    assert np.all(s.posterior_variance >= 0)
    assert np.all(s.posterior_variance <= s.betas * (1 + 1e-12))
    assert np.all(np.isfinite(s.posterior_log_variance))
    np.testing.assert_allclose(s.posterior_coef_x0[0], 1.0)
