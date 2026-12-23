import numpy as np
import pytest

from bench.step_time import measure
from scratchdiff.nn import DiT, DiTConfig

TINY = DiTConfig(image_size=8, patch=4, channels=1, d_model=16, n_layer=2, n_head=2, n_classes=3)


def test_measure_returns_the_documented_keys():
    r = measure(TINY, batch=2, steps=2, repeats=2)
    assert {"ms_per_step", "params", "tokens", "batch"} <= r.keys()
    assert r["ms_per_step"] > 0
    assert r["params"] == DiT(TINY, rng=np.random.default_rng(0)).num_parameters()
    assert r["tokens"] == 4 and r["batch"] == 2


def test_the_reported_minimum_is_not_above_the_median():
    r = measure(TINY, batch=2, steps=1, repeats=3)
    assert r["ms_per_step"] <= r["median_ms_per_step"]


def test_the_time_is_per_step_in_milliseconds_and_the_minimum_over_repeats(monkeypatch):
    clock = iter([0.0, 8.0, 8.0, 12.0])  # repeat 1 takes 8 s, repeat 2 takes 4 s, 4 steps each
    monkeypatch.setattr("bench.step_time.time.perf_counter", lambda: next(clock))
    r = measure(TINY, batch=2, steps=4, repeats=2)
    assert r["ms_per_step"] == pytest.approx(1000.0)
    assert r["median_ms_per_step"] == pytest.approx(1500.0)


@pytest.mark.parametrize("kw", [{"steps": 0}, {"repeats": 0}])
def test_a_zero_count_is_rejected(kw):
    with pytest.raises(ValueError):
        measure(TINY, batch=2, **{"steps": 1, "repeats": 1, **kw})
