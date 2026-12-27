import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from scratchdiff.evaluate import fid_m, frechet_distance, gaussian_stats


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
