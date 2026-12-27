import math
import tracemalloc

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from scratchdiff.evaluate import (
    bits_per_dim,
    discretized_gaussian_nll,
    fid_m,
    frechet_distance,
    gaussian_kl,
    gaussian_stats,
    nearest_distance,
    nn_report,
    vlb_terms,
)
from scratchdiff.nn import DiT, DiTConfig
from scratchdiff.predict import model_fn_from
from scratchdiff.process import eps_from_x0
from scratchdiff.schedule import cosine_betas, linear_betas, make_schedule


def random_psd(rng, d, rank=None):
    a = rng.standard_normal((d, rank or d))
    return a @ a.T / d


def test_stats_are_the_mean_and_the_unbiased_covariance():
    x = np.random.default_rng(0).standard_normal((50, 4))
    mu, cov = gaussian_stats(x)
    assert mu.shape == (4,) and cov.shape == (4, 4)
    assert np.allclose(mu, x.mean(axis=0))
    assert np.allclose(cov, np.cov(x, rowvar=False, ddof=1))


def test_stats_of_two_samples_divide_by_one_not_two():
    mu, cov = gaussian_stats(np.array([[0.0], [2.0]]))
    assert mu.tolist() == [1.0] and cov.tolist() == [[2.0]]  # variance 2 with ddof 1, 1 with ddof 0


def test_stats_of_float32_features_are_float64():
    mu, cov = gaussian_stats(np.ones((5, 3), dtype=np.float32) * np.arange(3, dtype=np.float32))
    assert mu.dtype == np.float64 and cov.dtype == np.float64


def test_identical_statistics_give_zero():
    rng = np.random.default_rng(1)
    mu, cov = rng.standard_normal(6), random_psd(rng, 6)
    assert abs(frechet_distance(mu, cov, mu, cov)) < 1e-9


def test_same_covariance_gives_the_squared_mean_gap():
    rng = np.random.default_rng(2)
    mu1, mu2, cov = rng.standard_normal(5), rng.standard_normal(5), random_psd(rng, 5)
    assert frechet_distance(mu1, cov, mu2, cov) == pytest.approx(np.sum((mu1 - mu2) ** 2), abs=1e-9)


def test_one_dimension_matches_the_hand_value():
    # N(0, 1) against N(3, 4): 3^2 + (1 + 4 - 2 * sqrt(1 * 4)) = 10
    assert frechet_distance(np.array([0.0]), np.array([[1.0]]), np.array([3.0]), np.array([[4.0]])) == pytest.approx(10.0)


def test_commuting_diagonal_covariances_match_the_closed_form():
    a, b = np.array([1.0, 4.0, 0.25]), np.array([9.0, 1.0, 0.0])
    mu1, mu2 = np.array([1.0, 0.0, 2.0]), np.array([0.0, 0.0, -1.0])
    expected = np.sum((mu1 - mu2) ** 2) + np.sum((np.sqrt(a) - np.sqrt(b)) ** 2)
    assert frechet_distance(mu1, np.diag(a), mu2, np.diag(b)) == pytest.approx(expected, abs=1e-9)


def test_matches_an_independent_eigenvalue_route():
    # tr((C1^(1/2) C2 C1^(1/2))^(1/2)) is the sum of the square roots of the eigenvalues of C1 C2
    rng = np.random.default_rng(3)
    for d in (3, 7):
        c1, c2 = random_psd(rng, d), random_psd(rng, d)
        mu1, mu2 = rng.standard_normal(d), rng.standard_normal(d)
        eig = np.linalg.eigvals(c1 @ c2)
        assert np.abs(eig.imag).max() < 1e-9
        other = np.sum((mu1 - mu2) ** 2) + np.trace(c1) + np.trace(c2) - 2 * np.sqrt(np.clip(eig.real, 0, None)).sum()
        assert frechet_distance(mu1, c1, mu2, c2) == pytest.approx(other, abs=1e-8)


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 8), st.integers(1, 8), st.integers(1, 8))
def test_is_symmetric_and_non_negative(seed, d, rank1, rank2):
    rng = np.random.default_rng(seed)
    mu1, mu2 = rng.standard_normal(d), rng.standard_normal(d)
    c1, c2 = random_psd(rng, d, rank1), random_psd(rng, d, rank2)  # a low rank makes the matrix singular
    ab, ba = frechet_distance(mu1, c1, mu2, c2), frechet_distance(mu2, c2, mu1, c1)
    assert ab >= 0.0 and ba >= 0.0
    assert ab == pytest.approx(ba, rel=1e-7, abs=1e-7)


def test_fewer_samples_than_dimensions_still_works():
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((5, 20)), rng.standard_normal((6, 20)) + 1.0  # covariance rank 4 and 5 in 20 dimensions
    d = fid_m(a, b)
    assert np.isfinite(d) and d > 0.0
    assert fid_m(a, a) == pytest.approx(0.0, abs=1e-9)


def test_fid_m_of_a_shifted_copy_is_the_squared_shift():
    x = np.random.default_rng(5).standard_normal((40, 6))
    assert fid_m(x, x + 0.5) == pytest.approx(6 * 0.25, abs=1e-9)


def test_fid_m_grows_with_the_gap_between_the_sets():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((200, 5))
    near, far = rng.standard_normal((200, 5)) + 0.2, rng.standard_normal((200, 5)) * 2.0 + 1.0
    assert fid_m(x, x[::-1].copy()) == pytest.approx(0.0, abs=1e-9)  # the same rows in another order
    assert 0.0 < fid_m(x, near) < fid_m(x, far)


@pytest.mark.parametrize("bad", [np.zeros((1, 4)), np.zeros(4), np.zeros((2, 3, 4)), np.zeros((0, 4)), np.zeros((4, 0))])
def test_stats_refuse_one_sample_and_other_shapes(bad):
    with pytest.raises(ValueError):
        gaussian_stats(bad)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_stats_refuse_non_finite_values(value):
    x = np.random.default_rng(7).standard_normal((10, 3))
    x[4, 1] = value
    with pytest.raises(ValueError, match="finite"):
        gaussian_stats(x)


def test_fid_m_refuses_a_width_mismatch():
    with pytest.raises(ValueError, match="width"):
        fid_m(np.zeros((5, 3)) + np.arange(3), np.zeros((5, 4)) + np.arange(4))


def test_frechet_distance_refuses_inconsistent_shapes_and_non_finite_input():
    mu, cov = np.zeros(3), np.eye(3)
    with pytest.raises(ValueError, match="shape"):
        frechet_distance(mu, cov, np.zeros(4), np.eye(4))
    with pytest.raises(ValueError, match="shape"):
        frechet_distance(mu, np.eye(2), mu, cov)
    with pytest.raises(ValueError, match="shape"):
        frechet_distance(mu, np.ones((3, 4)), mu, cov)
    with pytest.raises(ValueError, match="finite"):
        frechet_distance(mu, cov * np.nan, mu, cov)

# ---- bits per dimension ----

LEVELS = np.arange(256) / 127.5 - 1.0


def grid_images(rng, n, shape=(1, 4, 4)):
    return rng.integers(0, 256, (n, *shape)) / 127.5 - 1.0


def oracle(s, x0, offset=0.0):
    """A noise estimate that knows the data: the true noise, plus a constant when `offset` is not 0."""
    return lambda x_t, t, y: eps_from_x0(s, x_t, t, x0) + offset


REAL = make_schedule(linear_betas())
COSINE = make_schedule(cosine_betas())
BOTH = pytest.mark.parametrize("s", [REAL, COSINE], ids=["linear", "cosine"])


@settings(max_examples=80, deadline=None)
@given(st.floats(-2.0, 2.0), st.floats(-6.0, 1.0))
def test_decoder_probabilities_sum_to_one(mean, log_scale):
    p = np.exp(-discretized_gaussian_nll(LEVELS, mean, log_scale))
    assert abs(p.sum() - 1.0) < 1e-6


def test_decoder_matches_the_hand_value_inside_and_at_the_open_ends():
    sigma = 0.01
    inside = LEVELS[100]
    assert discretized_gaussian_nll(inside, inside, math.log(sigma)) == pytest.approx(-math.log(math.erf(1 / 255 / (sigma * math.sqrt(2)))))
    end = 0.5 * (1 + math.erf(1 / 255 / (sigma * math.sqrt(2))))
    assert 0.5 < end < 1.0  # the end bin holds half the bin around the level plus the whole tail beyond it
    assert discretized_gaussian_nll(-1.0, -1.0, math.log(sigma)) == pytest.approx(-math.log(end))
    assert discretized_gaussian_nll(1.0, 1.0, math.log(sigma)) == pytest.approx(-math.log(end))


def test_decoder_is_finite_far_from_the_data():
    nll = discretized_gaussian_nll(np.array([-1.0, 0.0, 1.0]), np.array([5.0, -5.0, -3.0]), math.log(0.001))
    assert np.allclose(nll, -math.log(1e-12))  # a bin that holds none of the mass costs the floor, not infinity
    assert discretized_gaussian_nll(1.0, 3.0, math.log(0.001)) == pytest.approx(0.0, abs=1e-12)  # the open top bin holds everything above


def test_kl_of_identical_gaussians_is_zero():
    m, lv = np.array([0.3, -2.0]), np.array([-1.0, 0.5])
    assert np.allclose(gaussian_kl(m, lv, m, lv), 0.0, atol=1e-15)


def test_kl_matches_a_numerical_integral():
    m1, lv1, m2, lv2 = 0.3, 2 * math.log(0.5), -0.2, 2 * math.log(0.9)
    x = np.linspace(-8.0, 8.0, 200_001)

    def logpdf(m, lv):
        return -0.5 * (math.log(2 * math.pi) + lv + (x - m) ** 2 * math.exp(-lv))

    f = np.exp(logpdf(m1, lv1)) * (logpdf(m1, lv1) - logpdf(m2, lv2))
    integral = np.sum((f[1:] + f[:-1]) / 2 * np.diff(x))
    assert gaussian_kl(m1, lv1, m2, lv2) == pytest.approx(integral, abs=1e-8)


@BOTH
def test_an_oracle_noise_estimate_makes_every_intermediate_term_zero(s):
    rng = np.random.default_rng(0)
    x0 = grid_images(rng, 8)
    _, _, kl = vlb_terms(oracle(s, x0), s, x0, np.arange(8) % 10, rng)
    assert kl.shape == (8, 20) and np.abs(kl).max() < 1e-9


@BOTH
def test_the_oracle_scores_the_hand_value(s):
    # prior term in closed form plus the decoder with the borrowed variance, on levels away from the two open ends
    rng = np.random.default_rng(1)
    x0 = rng.integers(10, 246, (6, 1, 4, 4)) / 127.5 - 1.0
    ab = s.alpha_bar[-1]
    prior = 0.5 * (-math.log(1 - ab) + (1 - ab) + ab * x0**2 - 1).sum(axis=(1, 2, 3))
    sigma = math.exp(0.5 * s.posterior_log_variance[0])
    assert math.exp(s.posterior_log_variance[0]) == pytest.approx(s.posterior_variance[1], rel=1e-12)  # entry 0 borrows entry 1
    decoder = -math.log(math.erf(1 / 255 / (sigma * math.sqrt(2)))) * 16
    expected = (prior.mean() + decoder) / (16 * math.log(2))
    assert bits_per_dim(oracle(s, x0), s, x0, np.zeros(6, dtype=int), rng) == pytest.approx(expected, abs=1e-6)


def test_the_prior_term_is_the_kl_of_the_last_noisy_image_from_standard_normal():
    rng = np.random.default_rng(2)
    x0 = grid_images(rng, 5)
    prior, _, _ = vlb_terms(oracle(REAL, x0), REAL, x0, np.zeros(5, dtype=int), rng)
    ab = REAL.alpha_bar[-1]
    expected = gaussian_kl(math.sqrt(ab) * x0, math.log(1 - ab), 0.0, 0.0).sum(axis=(1, 2, 3))
    assert np.allclose(prior, expected) and np.all(prior > 0)


def test_refuses_data_off_the_grid():
    rng = np.random.default_rng(3)
    x0 = grid_images(rng, 4)
    for bad in (x0 + 0.01, np.full_like(x0, 1.0 + 2 / 255), np.full_like(x0, -1.0 - 2 / 255)):  # off the grid, a level above the top, a level below the bottom
        with pytest.raises(ValueError, match="256"):
            bits_per_dim(oracle(REAL, x0), REAL, bad, np.zeros(4, dtype=int), rng)
    nan = x0.copy()
    nan[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="256"):
        bits_per_dim(oracle(REAL, x0), REAL, nan, np.zeros(4, dtype=int), rng)


def test_data_within_a_hundredth_of_a_level_is_accepted():
    rng = np.random.default_rng(4)
    x0 = grid_images(rng, 4)
    nudged = x0 + 5e-5  # float32 images of the grid sit this close
    assert np.isfinite(bits_per_dim(oracle(REAL, x0), REAL, nudged, np.zeros(4, dtype=int), rng))


def test_is_deterministic_for_a_seed():
    x0 = grid_images(np.random.default_rng(5), 6)
    model = oracle(REAL, x0, offset=0.3)
    y = np.zeros(6, dtype=int)
    a = bits_per_dim(model, REAL, x0, y, np.random.default_rng(7))
    b = bits_per_dim(model, REAL, x0, y, np.random.default_rng(7))
    c = bits_per_dim(model, REAL, x0, y, np.random.default_rng(8))
    assert a == b and a != c


def test_a_worse_model_scores_more_bits():
    x0 = grid_images(np.random.default_rng(6), 8)
    y = np.zeros(8, dtype=int)
    good = bits_per_dim(oracle(REAL, x0), REAL, x0, y, np.random.default_rng(1))
    worse = bits_per_dim(oracle(REAL, x0, offset=0.2), REAL, x0, y, np.random.default_rng(1))
    worst = bits_per_dim(oracle(REAL, x0, offset=1.0), REAL, x0, y, np.random.default_rng(1))
    assert good < worse < worst


@BOTH
def test_the_t_zero_term_is_finite_with_the_real_schedules(s):
    rng = np.random.default_rng(7)
    x0 = grid_images(rng, 6)
    prior, decoder, kl = vlb_terms(lambda x_t, t, y: np.zeros_like(x_t), s, x0, np.zeros(6, dtype=int), rng)
    assert np.all(np.isfinite(prior)) and np.all(np.isfinite(decoder)) and np.all(np.isfinite(kl))
    assert np.all(decoder > 0)


def test_the_bound_is_prior_plus_decoder_plus_scaled_intermediate_terms_in_bits_per_pixel():
    x0 = grid_images(np.random.default_rng(8), 5)
    model, y = oracle(REAL, x0, offset=0.4), np.zeros(5, dtype=int)
    prior, decoder, kl = vlb_terms(model, REAL, x0, y, np.random.default_rng(3), t_per_image=10)
    nats = prior + decoder + (REAL.T - 1) / 10 * kl.sum(axis=1)
    assert bits_per_dim(model, REAL, x0, y, np.random.default_rng(3), t_per_image=10) == pytest.approx(nats.mean() / (16 * math.log(2)))


S6 = make_schedule(linear_betas(T=6, beta_start=0.05, beta_end=0.4))


def offset_kl(s, t, offset, pixels):
    """KL of one intermediate term when the noise estimate is off by a constant: it does not depend on the noise drawn."""
    shift = s.posterior_coef_x0[t] * s.sqrt_1m_ab[t] / s.sqrt_ab[t] * offset
    return pixels * 0.5 * shift**2 / s.posterior_variance[t]


def test_with_every_step_drawn_the_intermediate_terms_are_all_of_them_once():
    rng = np.random.default_rng(9)
    x0 = grid_images(rng, 7, (1, 2, 2))
    _, _, kl = vlb_terms(oracle(S6, x0, 0.5), S6, x0, np.zeros(7, dtype=int), rng, t_per_image=S6.T - 1)
    total = sum(offset_kl(S6, t, 0.5, 4) for t in range(1, S6.T))
    assert kl.shape == (7, 5) and np.allclose(kl.sum(axis=1), total)


def test_scaling_is_t_minus_one_over_k():
    rng = np.random.default_rng(10)
    x0 = grid_images(rng, 600, (1, 2, 2))
    _, _, kl = vlb_terms(oracle(S6, x0, 0.5), S6, x0, np.zeros(600, dtype=int), rng, t_per_image=2)
    total = sum(offset_kl(S6, t, 0.5, 4) for t in range(1, S6.T))
    assert kl.shape == (600, 2)
    assert ((S6.T - 1) / 2 * kl.sum(axis=1)).mean() == pytest.approx(total, rel=0.1)  # unbiased: each image draws 2 of the 5 steps


def test_each_image_draws_its_steps_without_replacement():
    rng = np.random.default_rng(11)
    x0 = grid_images(rng, 40, (1, 2, 2))
    seen = []

    def model(x_t, t, y):
        seen.append(t.copy())
        return eps_from_x0(S6, x_t, t, x0)

    vlb_terms(model, S6, x0, np.zeros(40, dtype=int), rng, t_per_image=4)
    assert len(seen) == 5  # the t = 0 decoder call and four intermediate calls
    assert np.all(seen[0] == 0)
    steps = np.stack(seen[1:], axis=1)
    assert steps.min() >= 1 and steps.max() <= S6.T - 1
    assert all(len(set(row)) == 4 for row in steps)


def test_the_model_gets_integer_timesteps_images_of_the_batch_shape_and_the_labels():
    rng = np.random.default_rng(12)
    x0 = grid_images(rng, 6)
    y = np.arange(6)
    calls = []

    def model(x_t, t, labels):
        calls.append((x_t.shape, t.dtype.kind, labels))
        return eps_from_x0(REAL, x_t, t, x0)

    vlb_terms(model, REAL, x0, y, rng, t_per_image=3)
    assert len(calls) == 4
    assert all(shape == x0.shape and kind == "i" and np.array_equal(labels, y) for shape, kind, labels in calls)


@pytest.mark.parametrize("k", [0, -1, 1000, 2000])
def test_refuses_a_step_count_outside_one_to_t_minus_one(k):
    x0 = grid_images(np.random.default_rng(13), 3)
    with pytest.raises(ValueError, match="t_per_image"):
        bits_per_dim(oracle(REAL, x0), REAL, x0, np.zeros(3, dtype=int), np.random.default_rng(0), t_per_image=k)


def test_refuses_labels_that_do_not_match_the_images_and_a_model_of_the_wrong_shape():
    x0 = grid_images(np.random.default_rng(14), 3)
    with pytest.raises(ValueError, match="label"):
        bits_per_dim(oracle(REAL, x0), REAL, x0, np.zeros(4, dtype=int), np.random.default_rng(0))
    with pytest.raises(ValueError, match="the model must return noise"):
        bits_per_dim(lambda x_t, t, y: np.zeros(3), REAL, x0, np.zeros(3, dtype=int), np.random.default_rng(0))

def test_a_real_model_goes_through_the_bound_and_a_fresh_one_predicts_zero_noise():
    cfg = DiTConfig(image_size=4, patch=2, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=3)
    model = DiT(cfg, rng=np.random.default_rng(0))
    x0, y = grid_images(np.random.default_rng(15), 6), np.array([0, 1, 2, 0, 1, 2])
    fresh = bits_per_dim(model_fn_from(model), REAL, x0, y, np.random.default_rng(4), t_per_image=5)
    zero = bits_per_dim(lambda x_t, t, labels: np.zeros_like(x_t), REAL, x0, y, np.random.default_rng(4), t_per_image=5)
    assert np.isfinite(fresh) and fresh == pytest.approx(zero, rel=1e-5)  # the output layer starts at zero

# ---- nearest-neighbour distance ----


def brute_force(queries, reference):
    q, r = queries.reshape(len(queries), -1), reference.reshape(len(reference), -1)
    return np.array([min(math.sqrt(sum((a - b) ** 2 for a, b in zip(row, ref))) for ref in r) for row in q])


def test_matches_a_brute_force_double_loop():
    rng = np.random.default_rng(20)
    q, r = rng.standard_normal((7, 1, 3, 3)), rng.standard_normal((11, 1, 3, 3))
    assert np.allclose(nearest_distance(q, r), brute_force(q, r), rtol=0, atol=1e-12)


@pytest.mark.parametrize("chunk", [1, 2, 5, 7, 8, 256])
def test_chunk_size_does_not_change_the_answer(chunk):
    rng = np.random.default_rng(21)
    q, r = rng.standard_normal((7, 5)), rng.standard_normal((30, 5))
    assert np.allclose(nearest_distance(q, r, chunk=chunk), nearest_distance(q, r, chunk=256), rtol=0, atol=1e-12)


def test_a_row_present_in_the_reference_has_distance_zero():
    r = np.random.default_rng(22).standard_normal((40, 196)) * 1000.0 + 5000.0  # wide rows far from the origin, where a squared-norm shortcut loses digits
    assert np.all(nearest_distance(r[[3, 0, 39]], r) == 0.0)


def test_images_are_flattened_and_the_result_is_one_float64_per_query():
    rng = np.random.default_rng(23)
    q, r = rng.standard_normal((4, 1, 4, 4)).astype(np.float32), rng.standard_normal((9, 1, 4, 4)).astype(np.float32)
    d = nearest_distance(q, r)
    assert d.shape == (4,) and d.dtype == np.float64
    assert np.allclose(d, nearest_distance(q.reshape(4, 16), r.reshape(9, 16)))


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 6), st.integers(1, 6), st.integers(1, 4), st.integers(0, 2**31 - 1))
def test_the_distance_lies_between_zero_and_the_distance_to_any_one_row(nq, nr, d, seed):
    rng = np.random.default_rng(seed)
    q, r = rng.standard_normal((nq, d)), rng.standard_normal((nr, d))
    dist = nearest_distance(q, r)
    assert np.all(dist >= 0) and np.all(dist <= np.linalg.norm(q - r[0], axis=1) + 1e-12)


def test_memory_stays_flat_in_the_number_of_queries():
    rng = np.random.default_rng(24)
    q, r = rng.standard_normal((3000, 4)), rng.standard_normal((3000, 4))
    tracemalloc.start()
    nearest_distance(q, r, chunk=64)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.5 * 64 * len(r) * 8  # one block of scores, where a full 3000 by 3000 matrix of float64 is 72 MB


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "8"])
def test_refuses_a_chunk_that_is_not_a_positive_integer(bad):
    x = np.zeros((3, 2))
    with pytest.raises(ValueError, match="chunk"):
        nearest_distance(x, x, chunk=bad)


def test_refuses_shape_mismatch_and_non_finite():
    good = np.zeros((3, 4))
    with pytest.raises(ValueError, match="same width"):
        nearest_distance(good, np.zeros((3, 5)))
    for bad in (np.array([[0.0, np.nan, 0.0, 0.0]]), np.array([[0.0, np.inf, 0.0, 0.0]])):
        with pytest.raises(ValueError, match="queries must be finite"):
            nearest_distance(bad, good)
        with pytest.raises(ValueError, match="reference must be finite"):
            nearest_distance(good, bad)
    for empty_or_flat in (np.zeros((0, 4)), np.zeros(4)):
        with pytest.raises(ValueError, match="queries must be"):
            nearest_distance(empty_or_flat, good)
        with pytest.raises(ValueError, match="reference must be"):
            nearest_distance(good, empty_or_flat)


def test_report_flags_exact_copies():
    rng = np.random.default_rng(25)
    train, test = rng.standard_normal((200, 1, 4, 4)), rng.standard_normal((100, 1, 4, 4))
    report = nn_report(train[:50], train, test)
    assert report["share_below_test_p1"] == 1.0 and report["median_samples"] == 0.0 and report["median_test"] > 0.0


def test_report_does_not_flag_samples_far_from_the_training_set():
    rng = np.random.default_rng(26)
    train, test = rng.standard_normal((200, 8)), rng.standard_normal((100, 8))
    report = nn_report(test + 100.0, train, test)
    assert report["share_below_test_p1"] == 0.0 and report["median_samples"] > report["median_test"]


def test_report_hand_values():
    train, test = np.array([[0.0], [10.0]]), np.array([[1.0], [9.0], [3.0], [7.0]])  # test distances 1, 1, 3, 3: first percentile 1, median 2
    samples = np.array([[0.5], [5.5], [10.0], [1.0]])  # sample distances 0.5, 4.5, 0 and exactly 1, which is not below the percentile
    report = nn_report(samples, train, test)
    assert set(report) == {"median_samples", "median_test", "share_below_test_p1", "test_p1"}
    assert report["test_p1"] == 1.0  # the threshold itself, so a value of 0 (a blind check) shows in the numbers
    assert report["median_samples"] == 0.75 and report["median_test"] == 2.0
    assert report["share_below_test_p1"] == 0.5
    assert all(type(v) is float for v in report.values())
