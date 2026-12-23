import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from scratchdiff.ema import EMA
from scratchgpt.nn import Module
from scratchgpt.tensor import Tensor


class Tiny(Module):
    def __init__(self, value=1.0):
        self.w = Tensor(np.array([value], dtype=np.float64), requires_grad=True)
        self.b = Tensor(np.array([[value, -value]], dtype=np.float64), requires_grad=True)


def set_all(model, value):
    model.w.data = np.array([value], dtype=np.float64)
    model.b.data = np.array([[value, -value]], dtype=np.float64)


def test_the_first_update_uses_the_warmup_decay():
    m = Tiny(1.0)
    ema = EMA(m)
    set_all(m, 3.0)
    ema.update()
    d = 2 / 11
    np.testing.assert_allclose(ema.shadow["w"], d * 1.0 + (1 - d) * 3.0, rtol=1e-12)
    assert ema.n == 1


def test_the_decay_is_capped_at_decay_max():
    m = Tiny(0.0)
    ema = EMA(m, decay_max=0.9)
    for _ in range(200):  # the warm-up decay reaches 0.9 at n = 80
        ema.update()
    set_all(m, 1.0)
    ema.update()
    np.testing.assert_allclose(ema.shadow["w"], [0.1], rtol=1e-12)  # (1 - 0.9) * 1 on top of a shadow of 0


def test_the_shadow_converges_to_a_constant_parameter():
    m = Tiny(5.0)
    ema = EMA(m)
    set_all(m, 2.0)
    for _ in range(5000):
        ema.update()
    np.testing.assert_allclose(ema.shadow["w"], [2.0], atol=1e-6)
    np.testing.assert_allclose(ema.shadow["b"], [[2.0, -2.0]], atol=1e-6)


def test_the_shadow_starts_as_an_independent_copy_of_the_parameters():
    m = Tiny(1.0)
    ema = EMA(m)
    m.w.data[0] = 9.0  # in-place write on the live array
    assert ema.shadow["w"][0] == 1.0


def test_applied_swaps_the_shadow_in_and_restores_the_weights():
    m = Tiny(1.0)
    ema = EMA(m)
    set_all(m, 3.0)
    ema.update()
    shadow = ema.shadow["w"].copy()
    with ema.applied(m):
        np.testing.assert_array_equal(m.w.data, shadow)
    np.testing.assert_array_equal(m.w.data, [3.0])
    np.testing.assert_array_equal(m.b.data, [[3.0, -3.0]])


def test_applied_restores_the_weights_when_the_body_raises():
    m = Tiny(1.0)
    ema = EMA(m)
    set_all(m, 3.0)
    ema.update()
    with pytest.raises(RuntimeError):
        with ema.applied(m):
            raise RuntimeError("sampling failed")
    np.testing.assert_array_equal(m.w.data, [3.0])


def test_copy_to_writes_the_shadow_into_the_model():
    m = Tiny(1.0)
    ema = EMA(m)
    set_all(m, 3.0)
    ema.update()
    other = Tiny(7.0)
    ema.copy_to(other)
    np.testing.assert_array_equal(other.w.data, ema.shadow["w"])
    assert other.w.data is not ema.shadow["w"]


def test_the_state_round_trips_and_the_next_update_is_identical():
    m = Tiny(1.0)
    a = EMA(m)
    for v in (2.0, 3.0, 5.0):
        set_all(m, v)
        a.update()
    b = EMA(m)
    b.load(a.state())
    set_all(m, 8.0)
    a.update()
    b.update()
    assert a.n == b.n == 4
    for k in a.shadow:
        np.testing.assert_array_equal(a.shadow[k], b.shadow[k])


def test_the_saved_state_is_a_snapshot_and_load_copies_it():
    m = Tiny(1.0)
    ema = EMA(m)
    saved = ema.state()
    set_all(m, 4.0)
    ema.update()
    assert saved["n"] == 0 and saved["shadow"]["w"][0] == 1.0  # later updates do not reach the snapshot
    other = EMA(m)
    other.load(saved)
    other.update()
    assert saved["shadow"]["w"][0] == 1.0  # nor do updates after load


def test_load_rejects_a_state_for_a_different_model():
    m = Tiny(1.0)
    ema = EMA(m)
    with pytest.raises(ValueError):
        ema.load({"n": 3, "shadow": {"w": np.zeros(1)}})
    with pytest.raises(ValueError):
        ema.load({"n": 3, "shadow": {"w": np.zeros(5), "b": np.zeros((1, 2))}})


@pytest.mark.parametrize("decay", [-0.1, 1.5, float("nan")])
def test_a_decay_max_outside_zero_to_one_raises(decay):
    with pytest.raises(ValueError):
        EMA(Tiny(), decay_max=decay)


def test_copy_to_rejects_a_model_with_different_parameters():
    class Other(Module):
        def __init__(self):
            self.v = Tensor(np.zeros(1), requires_grad=True)

    with pytest.raises(ValueError):
        EMA(Tiny()).copy_to(Other())


values = st.floats(-10, 10)


@settings(max_examples=60, deadline=None)
@given(start=values, path=st.lists(values, min_size=1, max_size=40), decay_max=st.floats(0.0, 0.999))
def test_the_shadow_stays_between_the_values_it_has_seen(start, path, decay_max):
    m = Tiny(start)
    ema = EMA(m, decay_max=decay_max)
    seen = [start]
    for v in path:
        set_all(m, v)
        seen.append(v)
        ema.update()
        assert min(seen) - 1e-9 <= ema.shadow["w"][0] <= max(seen) + 1e-9


@settings(max_examples=60, deadline=None)
@given(start=values, value=values, steps=st.integers(1, 60))
def test_a_parameter_that_never_changes_never_moves_the_shadow(start, value, steps):
    m = Tiny(value)
    ema = EMA(m)
    for _ in range(steps):
        ema.update()
    np.testing.assert_allclose(ema.shadow["w"], [value], atol=1e-9)
