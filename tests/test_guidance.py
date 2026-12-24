import numpy as np
import pytest
from hypothesis import given, strategies as st

from scratchdiff.guidance import drop_labels, guided
from scratchdiff.samplers import sample_ddim, sample_euler
from scratchdiff.schedule import linear_betas, make_schedule

NULL = 10


def linear_fn(x, t, y):
    """Depends on x, on t and linearly on the label, so any mix-up between the two halves shows."""
    shape = (-1,) + (1,) * (x.ndim - 1)
    return (0.5 * x + 0.01 * y.reshape(shape) + 0.001 * t.reshape(shape)).astype(np.float32)


class Recorder:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def __call__(self, x, t, y):
        self.calls.append((x.copy(), t.copy(), y.copy()))
        return self.fn(x, t, y)


def batch(n=3, seed=0, t_dtype=np.int64):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 1, 4, 4)).astype(np.float32)
    t = np.arange(n, dtype=t_dtype) * 7
    y = np.arange(n) % 10
    return x, t, y


def test_scale_one_returns_the_model_itself():
    assert guided(linear_fn, 1.0, NULL) is linear_fn
    assert guided(linear_fn, 1, NULL) is linear_fn


@pytest.mark.parametrize("scale", [0.0, 0.5, 2.0, 7.5])
@pytest.mark.parametrize("t_dtype", [np.int64, np.float64])
def test_guidance_batches_both_passes_in_one_call(scale, t_dtype):
    x, t, y = batch(t_dtype=t_dtype)
    rec = Recorder(linear_fn)
    out = guided(rec, scale, NULL)(x, t, y)
    assert len(rec.calls) == 1
    (xx, tt, yy) = rec.calls[0]
    n = len(x)
    assert xx.shape == (2 * n, 1, 4, 4) and tt.shape == (2 * n,) and yy.shape == (2 * n,)
    np.testing.assert_array_equal(xx[:n], x)
    np.testing.assert_array_equal(xx[n:], x)
    np.testing.assert_array_equal(tt[:n], t)
    np.testing.assert_array_equal(tt[n:], t)
    assert tt.dtype == t.dtype
    np.testing.assert_array_equal(yy[:n], y)
    np.testing.assert_array_equal(yy[n:], np.full(n, NULL))
    cond, uncond = linear_fn(x, t, y), linear_fn(x, t, np.full(n, NULL))
    np.testing.assert_allclose(out, uncond + scale * (cond - uncond), rtol=1e-5, atol=1e-6)


def test_scale_zero_is_the_unconditional_output_and_scale_two_overshoots():
    x, t, y = batch()
    cond, uncond = linear_fn(x, t, y), linear_fn(x, t, np.full(len(x), NULL))
    np.testing.assert_allclose(guided(linear_fn, 0.0, NULL)(x, t, y), uncond, rtol=1e-5)
    np.testing.assert_allclose(guided(linear_fn, 2.0, NULL)(x, t, y), 2 * cond - uncond, rtol=1e-5, atol=1e-6)


def test_the_scale_is_the_dit_one_so_a_cfg_paper_weight_w_is_scale_one_plus_w():
    x, t, y = batch()
    cond, uncond = linear_fn(x, t, y), linear_fn(x, t, np.full(len(x), NULL))
    w = 1.5  # CFG paper Eq. 6: (1 + w) * eps_cond - w * eps_uncond
    np.testing.assert_allclose(guided(linear_fn, 1 + w, NULL)(x, t, y), (1 + w) * cond - w * uncond, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("scale", [0.0, 0.5, 2.0, 7.0])
def test_null_labels_give_the_unconditional_output_at_any_scale(scale):
    x, t, _ = batch()
    y = np.full(len(x), NULL)
    np.testing.assert_allclose(guided(linear_fn, scale, NULL)(x, t, y), linear_fn(x, t, y), rtol=1e-5, atol=1e-6)


def test_guidance_with_a_batch_of_one():
    x, t, y = batch(1)
    rec = Recorder(linear_fn)
    out = guided(rec, 3.0, NULL)(x, t, y)
    assert rec.calls[0][0].shape[0] == 2 and out.shape == x.shape
    cond, uncond = linear_fn(x, t, y), linear_fn(x, t, np.array([NULL]))
    np.testing.assert_allclose(out, uncond + 3.0 * (cond - uncond), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("scale", [2.0, np.float64(2.0), 2])
def test_a_float32_batch_stays_float32(scale):
    x, t, y = batch()
    assert guided(linear_fn, scale, NULL)(x, t, y).dtype == np.float32


def test_labels_may_be_the_null_index_and_any_integer_dtype():
    x, t, _ = batch()
    for y in (np.array([0, 5, NULL]), np.array([0, 5, NULL], dtype=np.uint8), np.array([0, 5, NULL], dtype=np.int32)):
        assert guided(linear_fn, 2.0, NULL)(x, t, y).shape == x.shape


@pytest.mark.parametrize("y", [np.array([-1, 0, 0]), np.array([0, 0, NULL + 1]), np.array([0.0, 1.0, 2.0]),
                               np.array([True, False, True]), np.zeros((3, 1), dtype=int), np.zeros(2, dtype=int)])
def test_invalid_labels_are_refused_before_any_model_call(y):
    x, t, _ = batch()
    rec = Recorder(linear_fn)
    with pytest.raises(ValueError, match="labels"):
        guided(rec, 2.0, NULL)(x, t, y)
    assert not rec.calls


@pytest.mark.parametrize("scale", [-0.5, float("nan"), float("inf"), True, None, "2"])
def test_a_bad_scale_is_refused_when_the_wrapper_is_built(scale):
    with pytest.raises(ValueError, match="scale"):
        guided(linear_fn, scale, NULL)


@pytest.mark.parametrize("null", [-1, 1.5, True, None, "10"])
def test_a_bad_null_index_is_refused(null):
    with pytest.raises(ValueError, match="null"):
        guided(linear_fn, 2.0, null)
    with pytest.raises(ValueError, match="null"):
        guided(linear_fn, 1.0, null)  # also on the pass-through path


def test_a_model_that_answers_with_the_wrong_batch_is_refused():
    x, t, y = batch()
    with pytest.raises(ValueError, match="model output"):
        guided(lambda a, b, c: np.zeros(x.shape, np.float32), 2.0, NULL)(x, t, y)


def test_guidance_works_inside_the_samplers_with_int_and_float_times():
    s = make_schedule(linear_betas(20))
    y = np.array([1, 2])
    eps = lambda x, t, y: 0.1 * x  # noqa: E731  label independent: cond == uncond, so guidance changes nothing
    a = sample_ddim(eps, s, (2, 1, 4, 4), y, 5, rng=np.random.default_rng(1))
    b = sample_ddim(guided(eps, 3.0, NULL), s, (2, 1, 4, 4), y, 5, rng=np.random.default_rng(1))
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    v = lambda x, t, y: -x  # noqa: E731
    c = sample_euler(v, (2, 1, 4, 4), y, 4, np.random.default_rng(2))
    d = sample_euler(guided(v, 3.0, NULL), (2, 1, 4, 4), y, 4, np.random.default_rng(2))
    np.testing.assert_allclose(c, d, rtol=1e-5, atol=1e-6)


# drop_labels


def test_drop_labels_rate():
    y = np.random.default_rng(0).integers(0, 10, size=100_000)
    out = drop_labels(y, 0.1, NULL, np.random.default_rng(1))
    assert abs((out == NULL).mean() - 0.1) < 0.01
    kept = out != NULL
    np.testing.assert_array_equal(out[kept], y[kept])  # nothing else is changed


def test_drop_labels_edges_and_a_new_array():
    y = np.arange(50) % 10
    before = y.copy()
    none = drop_labels(y, 0.0, NULL, np.random.default_rng(0))
    everything = drop_labels(y, 1.0, NULL, np.random.default_rng(0))
    np.testing.assert_array_equal(none, y)
    assert (everything == NULL).all()
    assert not np.shares_memory(none, y) and none is not y
    np.testing.assert_array_equal(y, before)  # the input is never changed
    assert none.dtype == np.int64 and everything.dtype == np.int64


@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.int64])
def test_drop_labels_returns_int64_whatever_the_input_dtype(dtype):
    y = (np.arange(30) % 10).astype(dtype)
    out = drop_labels(y, 0.5, NULL, np.random.default_rng(0))
    assert out.dtype == np.int64 and y.dtype == dtype


def test_drop_labels_is_deterministic_given_the_rng():
    y = np.arange(200) % 10
    a, b = (drop_labels(y, 0.5, NULL, np.random.default_rng(3)) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, drop_labels(y, 0.5, NULL, np.random.default_rng(4)))


def test_drop_labels_keeps_labels_that_are_already_null_and_handles_empty_input():
    y = np.array([NULL, 3, NULL])
    np.testing.assert_array_equal(drop_labels(y, 0.0, NULL, np.random.default_rng(0)), y)
    assert drop_labels(np.zeros(0, dtype=int), 0.5, NULL, np.random.default_rng(0)).shape == (0,)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), float("inf"), None, "0.1", True])
def test_drop_labels_rejects_a_bad_probability(p):
    with pytest.raises(ValueError, match="p_uncond"):
        drop_labels(np.zeros(3, dtype=int), p, NULL, np.random.default_rng(0))


@pytest.mark.parametrize("y", [np.array([-1, 0]), np.array([0, NULL + 1]), np.array([0.5, 1.0]), np.zeros((2, 2), dtype=int),
                               np.array([True, False])])
def test_drop_labels_rejects_invalid_labels(y):
    with pytest.raises(ValueError, match="labels"):
        drop_labels(y, 0.5, NULL, np.random.default_rng(0))


@pytest.mark.parametrize("null", [-1, 2.5, True, None])
def test_drop_labels_rejects_a_bad_null_index(null):
    with pytest.raises(ValueError, match="null"):
        drop_labels(np.zeros(3, dtype=int), 0.5, null, np.random.default_rng(0))


@given(st.lists(st.integers(0, NULL), max_size=40), st.floats(0.0, 1.0), st.integers(0, 99))
def test_drop_labels_only_ever_replaces_a_label_by_the_null_index(labels, p, seed):
    y = np.array(labels, dtype=np.int64)
    out = drop_labels(y, p, NULL, np.random.default_rng(seed))
    assert out.shape == y.shape
    assert np.all((out == y) | (out == NULL))


@pytest.mark.parametrize("null", [np.int64(10), np.uint64(10), np.uint8(10), np.int32(10)])
def test_a_numpy_integer_null_index_works_and_gives_int64_labels(null):
    y = np.arange(20) % 10
    out = drop_labels(y, 1.0, null, np.random.default_rng(0))
    assert out.dtype == np.int64 and (out == 10).all()
    x, t, _ = batch()
    rec = Recorder(linear_fn)
    guided(rec, 2.0, null)(x, t, y[:3])
    assert rec.calls[0][2].dtype == np.int64 and (rec.calls[0][2][3:] == 10).all()


def test_numbers_too_big_for_a_float_or_an_int64_raise_value_error():
    with pytest.raises(ValueError, match="scale"):
        guided(linear_fn, 10**400, NULL)
    with pytest.raises(ValueError, match="null"):
        guided(linear_fn, 2.0, 2**63)
    with pytest.raises(ValueError, match="null"):
        drop_labels(np.zeros(3, dtype=int), 0.5, 2**63, np.random.default_rng(0))
    with pytest.raises(ValueError, match="p_uncond"):
        drop_labels(np.zeros(3, dtype=int), 10**400, NULL, np.random.default_rng(0))


def test_drop_labels_accepts_a_numpy_float_probability():
    out = drop_labels(np.zeros(10, dtype=int), np.float64(1.0), NULL, np.random.default_rng(0))
    assert (out == NULL).all()


@pytest.mark.parametrize("t", [np.array([3]), np.zeros((3, 1), dtype=np.int64), np.int64(3)])
def test_guided_needs_one_timestep_per_sample(t):
    x, _, y = batch()
    rec = Recorder(linear_fn)
    with pytest.raises(ValueError, match="timesteps"):
        guided(rec, 2.0, NULL)(x, t, y)
    assert not rec.calls


def test_a_model_that_edits_its_inputs_cannot_change_the_callers_arrays():
    def vandal(x, t, y):
        x += 1
        t += 1
        y += 1
        return np.zeros_like(x)

    x, t, y = batch()
    before = (x.copy(), t.copy(), y.copy())
    guided(vandal, 2.0, NULL)(x, t, y)
    for got, want in zip((x, t, y), before):
        np.testing.assert_array_equal(got, want)
