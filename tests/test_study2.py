import json
from pathlib import Path

import numpy as np
import pytest
from test_metrics import digits
from test_study1 import png_size

from experiments import study2_metric as s2
from experiments.metrics import make_data
from experiments.mnist_classifier import train_classifier
from experiments.small import to_classifier_input
from experiments.study2_metric import KINDS, LEVELS, corrupt, decide, main, run

FLOORS = [8.0, 8.5, 8.0, 9.0, 8.2]


def result_of(floors=FLOORS, step=10.0, accuracy=0.9847):
    """A result where every level adds `step` to the floor, so every rule holds unless a test breaks it."""
    fid = {k: [[f + step * lv for f in floors] for lv in range(len(LEVELS[k]))] for k in KINDS}
    return {"n": 3000, "seeds": list(range(len(floors))), "levels": {k: list(v) for k, v in LEVELS.items()}, "fid": fid,
            "floors": {"500": floors, "1000": floors, "3000": floors}, "test_accuracy": accuracy}


@pytest.fixture(scope="module")
def world():
    x_tr, y_tr = digits(30, seed=1)
    x_te, y_te = digits(10, seed=2)
    net = train_classifier(to_classifier_input(x_tr), y_tr, epochs=2)
    return net, x_tr, y_tr, x_te, y_te


SMALL_RUN = dict(n=100, floor_ns=(30, 60, 100), seeds=(0, 1))


def test_the_levels_are_the_ones_fixed_in_the_issue():
    assert LEVELS == {"blur": (0, 1, 2, 3, 4), "noise": (0.0, 0.05, 0.1, 0.2, 0.4, 0.8), "mask": (0.0, 0.05, 0.1, 0.2, 0.4, 0.6)}
    assert KINDS == ("blur", "noise", "mask")


@pytest.mark.parametrize("kind", KINDS)
def test_level_zero_leaves_the_images_unchanged(kind):
    x, _ = digits(5)
    before = x.copy()
    out = corrupt(x, kind, 0, seed=3)
    assert np.array_equal(out, x) and out is not x
    assert np.array_equal(x, before)


@pytest.mark.parametrize("kind", KINDS)
def test_each_kind_changes_the_images_more_at_each_level(kind):
    x, _ = digits(20)
    change = [float(np.abs(corrupt(x, kind, lv, seed=1) - x).mean()) for lv in range(len(LEVELS[kind]))]
    assert change[0] == 0.0 and all(a < b for a, b in zip(change, change[1:])), change


@pytest.mark.parametrize("kind", ["noise", "mask"])
def test_corrupt_is_deterministic_for_a_seed_and_follows_it(kind):
    x, _ = digits(5)
    a, b, c = (corrupt(x, kind, 2, seed=s) for s in (4, 4, 5))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_blur_does_not_depend_on_the_seed():
    x, _ = digits(5)
    assert np.array_equal(corrupt(x, "blur", 2, seed=0), corrupt(x, "blur", 2, seed=9))


@pytest.mark.parametrize("kind", KINDS)
def test_corrupt_keeps_the_range_the_shape_and_the_dtype(kind):
    x = np.random.default_rng(0).uniform(-1, 1, (7, 1, 14, 14)).astype(np.float32)
    for lv in range(len(LEVELS[kind])):
        out = corrupt(x, kind, lv, seed=0)
        assert out.shape == x.shape and out.dtype == np.float32 and out.min() >= -1.0 and out.max() <= 1.0


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_blur_keeps_a_flat_image_flat(level):
    x = np.full((2, 1, 14, 14), 0.5, dtype=np.float32)
    assert np.allclose(corrupt(x, "blur", level, seed=0), 0.5)  # edge pixels are repeated, not padded with -1


def test_blur_of_radius_one_averages_three_by_three():
    x = np.full((1, 1, 14, 14), -1.0, dtype=np.float32)
    x[0, 0, 7, 7] = 1.0
    out = corrupt(x, "blur", 1, seed=0)[0, 0]
    assert np.allclose(out[6:9, 6:9], -1.0 + 2.0 / 9.0) and (out[:6] == -1.0).all() and (out[9:] == -1.0).all()


@pytest.mark.parametrize("level,count", [(1, 10), (2, 20), (3, 39), (4, 78), (5, 118)])
def test_mask_sets_an_exact_count_of_pixels_to_minus_one(level, count):
    x = np.ones((50, 1, 14, 14), dtype=np.float32)
    out = corrupt(x, "mask", level, seed=2)
    assert ((out == -1.0).reshape(50, -1).sum(axis=1) == count).all()


def test_mask_picks_different_pixels_in_different_images():
    out = corrupt(np.ones((50, 1, 14, 14), dtype=np.float32), "mask", 3, seed=2)
    assert len({tuple(np.flatnonzero(m)) for m in (out == -1.0).reshape(50, -1)}) > 40


@pytest.mark.parametrize("level,sigma", [(1, 0.05), (2, 0.1)])
def test_noise_has_the_stated_sigma(level, sigma):
    out = corrupt(np.zeros((500, 1, 14, 14), dtype=np.float32), "noise", level, seed=0)
    assert out.std() == pytest.approx(sigma, rel=0.03) and abs(out.mean()) < 0.002


def test_strong_noise_is_clipped_to_the_range():
    out = corrupt(np.zeros((100, 1, 14, 14), dtype=np.float32), "noise", 5, seed=0)
    assert out.min() == -1.0 and out.max() == 1.0


@pytest.mark.parametrize("kind,level", [("sharpen", 1), ("blur", -1), ("blur", 5), ("noise", 6), ("mask", 6), ("blur", 1.0), ("blur", True)])
def test_corrupt_refuses_an_unknown_kind_or_level(kind, level):
    with pytest.raises(ValueError, match="kind|level"):
        corrupt(np.zeros((2, 1, 14, 14), dtype=np.float32), kind, level, seed=0)


@pytest.mark.parametrize("shape", [(2, 1, 28, 28), (2, 14, 14), (2, 3, 14, 14)])
def test_corrupt_refuses_the_wrong_shape(shape):
    with pytest.raises(ValueError, match="classifier only|shape"):
        corrupt(np.zeros(shape, dtype=np.float32), "blur", 1, seed=0)


def test_a_clean_result_is_usable():
    d = decide(result_of())
    assert d["usable"] is True and all(d["passed"].values())
    assert d["floor_mean"] == pytest.approx(np.mean(FLOORS)) and d["floor_spread"] == pytest.approx(1.0)
    assert d["draws_monotone"] == {k: len(FLOORS) for k in KINDS}


def test_rule_a_needs_a_strict_rise_and_names_the_kind():
    r = result_of()
    r["fid"]["noise"][3] = r["fid"]["noise"][2]  # a flat step
    d = decide(r)
    assert d["a"] == {"blur": True, "noise": False, "mask": True} and d["usable"] is False
    assert d["passed"] == {"a": False, "b": True, "c": True, "d": True}


def test_rule_a_counts_single_draws_that_do_not_rise():
    r = result_of()
    r["fid"]["mask"][2][0] = r["fid"]["mask"][1][0] - 1.0  # one draw dips, the mean still rises
    d = decide(r)
    assert d["a"]["mask"] is True and d["draws_monotone"]["mask"] == len(FLOORS) - 1


def test_rule_b_wants_the_floor_below_half_of_the_mildest_level():
    flat = [8.0] * 5
    assert decide(result_of(flat, step=8.0))["b"] == {k: False for k in KINDS}  # exactly half is not below
    d = decide(result_of(flat, step=8.01))
    assert d["b"] == {k: True for k in KINDS} and d["passed"]["b"]


def test_rule_c_wants_the_spread_below_half_of_the_first_gap():
    floors = [1.0, 3.0, 1.0, 1.0, 1.0]
    at = decide(result_of(floors, step=4.0))
    assert at["c"] == {k: False for k in KINDS} and at["passed"] == {"a": True, "b": True, "c": False, "d": True}
    assert decide(result_of(floors, step=4.01))["passed"]["c"]


def test_rule_d_wants_an_accuracy_of_at_least_098():
    assert decide(result_of(accuracy=0.98))["d"] is True
    d = decide(result_of(accuracy=0.9799))
    assert d["d"] is False and d["usable"] is False


def test_rules_b_and_c_read_the_floor_at_the_stated_n():
    r = result_of()
    r["floors"]["500"] = [50.0, 1.0, 30.0, 2.0, 9.0]  # a bad floor at another n changes nothing
    assert decide(r)["usable"] is True
    r["floors"]["3000"] = [50.0, 1.0, 30.0, 2.0, 9.0]
    assert decide(r)["usable"] is False


def test_run_reports_every_number(world):
    net, x_tr, y_tr, x_te, y_te = world
    data = make_data(x_tr, y_tr, x_te, y_te, per_class=5, seed=0)
    r = run(net, data, x_te, y_te, **SMALL_RUN)
    assert r["n"] == 100 and r["seeds"] == [0, 1] and set(r["fid"]) == set(KINDS) == set(r["levels"])
    assert {k: (len(v), len(v[0])) for k, v in r["fid"].items()} == {k: (len(LEVELS[k]), 2) for k in KINDS}
    assert set(r["floors"]) == {"30", "60", "100"} and all(len(v) == 2 for v in r["floors"].values())
    assert r["test_accuracy"] >= 0.9  # the classifier is scored on the real test digits, with their labels
    for k in KINDS:  # level 0 is the same class-matched draw the floor scores
        assert r["fid"][k][0] == pytest.approx(r["floors"]["100"], abs=1e-9)
    json.dumps(r)


def test_run_is_repeatable_and_the_seed_list_matters(world):
    net, x_tr, y_tr, x_te, y_te = world
    data = make_data(x_tr, y_tr, x_te, y_te, per_class=5, seed=0)
    a, b = (run(net, data, x_te, y_te, **SMALL_RUN) for _ in range(2))
    assert a == b
    assert run(net, data, x_te, y_te, **{**SMALL_RUN, "seeds": (2, 3)})["floors"]["100"] != a["floors"]["100"]


def test_run_corrupts_each_draw_with_the_seed_of_its_draw(world, monkeypatch):
    net, x_tr, y_tr, x_te, y_te = world
    data = make_data(x_tr, y_tr, x_te, y_te, per_class=5, seed=0)
    seen, real = [], s2.corrupt
    monkeypatch.setattr(s2, "corrupt", lambda x, kind, level, seed: seen.append(seed) or real(x, kind, level, seed))
    run(net, data, x_te, y_te, **SMALL_RUN)
    assert sorted(set(seen)) == [0, 1] and len(seen) == 2 * sum(len(v) for v in LEVELS.values())


def test_run_needs_the_floor_list_to_hold_n(world):
    net, x_tr, y_tr, x_te, y_te = world
    data = make_data(x_tr, y_tr, x_te, y_te, per_class=5, seed=0)
    with pytest.raises(ValueError, match="floor_ns"):
        run(net, data, x_te, y_te, **{**SMALL_RUN, "floor_ns": (30, 60)})
    with pytest.raises(ValueError, match="multiple of 10"):
        run(net, data, x_te, y_te, **{**SMALL_RUN, "n": 95, "floor_ns": (95,)})


def test_main_writes_the_result_and_refuses_to_overwrite_it(world, tmp_path, capsys):
    net, x_tr, y_tr, x_te, y_te = world
    out = tmp_path / "results" / "study2.json"
    argv = ["--out", str(out), "--n", "100", "--floor-ns", "30,60,100", "--seeds", "0,1", "--ref-per-class", "5"]
    assert main(argv, data=(x_tr, y_tr, x_te, y_te), net=net) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert {"n", "seeds", "levels", "fid", "floors", "test_accuracy", "decision", "seconds", "peak_rss_mb"} <= set(saved)
    assert saved["n"] == 100 and saved["seeds"] == [0, 1] and set(saved["floors"]) == {"30", "60", "100"}
    assert saved["decision"] == decide(saved) and "usable" in capsys.readouterr().out
    before = out.read_bytes()
    assert main(argv, data=(x_tr, y_tr, x_te, y_te), net=net) == 1
    assert out.read_bytes() == before and "--force" in capsys.readouterr().err
    assert main([*argv, "--force"], data=(x_tr, y_tr, x_te, y_te), net=net) == 0


@pytest.mark.parametrize("kind", KINDS)
def test_corrupt_does_not_change_its_input_at_any_level(kind):
    x, _ = digits(5)
    before = x.copy()
    for lv in range(len(LEVELS[kind])):
        corrupt(x, kind, lv, seed=1)
        assert np.array_equal(x, before)


def test_the_command_defaults_are_the_ones_fixed_in_the_issue():
    args = s2._parser().parse_args([])
    assert (args.n, args.floor_ns, args.seeds, args.ref_per_class) == (3000, (500, 1000, 3000), (0, 1, 2, 3, 4), 300)
    assert str(args.out).replace("\\", "/") == "results/study2.json" and args.force is False


@pytest.mark.parametrize("i", [1, 2, 3, 4, 5])
def test_rule_a_checks_every_step_of_the_ladder(i):
    r = result_of()
    r["fid"]["noise"][i] = r["fid"]["noise"][i - 1]
    d = decide(r)
    assert d["a"]["noise"] is False and d["a"]["blur"] is True


@pytest.mark.parametrize("rule", ["b", "c"])
def test_a_rule_passes_only_when_every_kind_meets_it(rule):
    r = result_of()
    r["fid"]["noise"][1] = [f + 1.0 for f in FLOORS]  # noise barely moves at its first level
    d = decide(r)
    assert d[rule]["noise"] is False and d[rule]["blur"] is True and d["passed"][rule] is False


def test_run_checks_n_before_it_does_any_work(world, monkeypatch):
    net, x_tr, y_tr, x_te, y_te = world
    data = make_data(x_tr, y_tr, x_te, y_te, per_class=5, seed=0)
    monkeypatch.setattr(s2, "features", lambda *a, **k: pytest.fail("scored before n was checked"))
    with pytest.raises(ValueError, match="multiple of 10"):
        run(net, data, x_te, y_te, **{**SMALL_RUN, "n": 95, "floor_ns": (95,)})


def test_main_loads_the_data_and_the_classifier_it_was_told_to(world, tmp_path, monkeypatch):
    net, x_tr, y_tr, x_te, y_te = world
    seen = {}

    def fake_small(root):
        seen["root"] = root
        return x_tr, y_tr, x_te, y_te

    def fake_load(path):
        seen["classifier"] = path
        return net

    monkeypatch.setattr(s2, "load_small", fake_small)
    monkeypatch.setattr(s2, "load", fake_load)
    argv = ["--out", str(tmp_path / "o.json"), "--n", "100", "--floor-ns", "100", "--seeds", "0", "--ref-per-class", "5",
            "--data-root", "somewhere", "--classifier", "clf.pt"]
    assert main(argv) == 0
    assert seen == {"root": Path("somewhere"), "classifier": Path("clf.pt")}
    saved = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    assert saved["seeds"] == [0] and set(saved["floors"]) == {"100"}


def test_the_figure_is_880_wide_and_of_a_sensible_height(tmp_path):
    s2.plot(result_of(), tmp_path / "f.png")
    w, h = png_size(tmp_path / "f.png")
    assert w == 880 and 350 <= h <= 500


def test_the_figure_command_reads_the_saved_result(tmp_path):
    saved = tmp_path / "s.json"
    saved.write_text(json.dumps(result_of()), encoding="utf-8")
    fig = tmp_path / "sub" / "f.png"
    assert main(["--plot", str(fig), "--out", str(saved)]) == 0
    assert png_size(fig)[0] == 880


def test_the_figure_command_says_so_when_there_is_no_result(tmp_path, capsys):
    assert main(["--plot", str(tmp_path / "f.png"), "--out", str(tmp_path / "missing.json")]) == 1
    assert "missing.json" in capsys.readouterr().err and not (tmp_path / "f.png").exists()
