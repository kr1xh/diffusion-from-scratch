import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import study1_parity as study
from experiments import torch_dit as tdit
from scratchdiff.nn import DiT, DiTConfig
from scratchdiff.train import TrainConfig, train

TINY = TrainConfig(
    model=DiTConfig(image_size=8, patch=4, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=3),
    steps=15, batch_size=4, warmup=3, lr=2e-3, clip=0.5,
)


def problem(n=32, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    x = rng.uniform(-1, 1, (n, 1, 8, 8)).astype(np.float32)
    return x, y


KEYS = {"dtype", "steps", "loss_engine", "loss_torch", "max_loss_gap", "param_gap", "seconds_engine", "seconds_torch", "slowdown"}


def test_study1_matches_in_float64_on_a_tiny_config():
    r = study.run(TINY, "float64", data=problem())
    assert KEYS <= set(r)
    assert len(r["loss_engine"]) == len(r["loss_torch"]) == 15
    assert r["max_loss_gap"] < 1e-9 and r["param_gap"] < 1e-9
    assert r["slowdown"] > 0 and study.passed(r)


def test_study1_float32_stays_inside_its_rule_on_a_tiny_config():
    r = study.run(TINY, "float32", data=problem())
    assert r["max_loss_gap"] < 1e-5 and study.passed(r)


def test_the_loss_actually_moves_so_the_comparison_is_not_trivial():
    r = study.run(replace(TINY, steps=30, lr=5e-3), "float64", data=problem())
    assert r["loss_engine"][0] != r["loss_engine"][-1]
    assert r["param_gap"] < 1e-9  # the weights differ from their start by far more than that


def test_the_thread_settings_are_recorded(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    r = study.run(replace(TINY, steps=2), "float64", data=problem())
    assert r["blas_threads_env"]["OPENBLAS_NUM_THREADS"] == "4" and r["torch_threads"] >= 1


def test_the_loss_gap_is_the_largest_over_every_step():
    r = study.run(TINY, "float32", data=problem())
    assert r["max_loss_gap"] == max(abs(a - b) for a, b in zip(r["loss_engine"], r["loss_torch"]))
    assert r["max_loss_gap"] > 0  # float32 on two implementations is never bit-equal


def test_a_wrong_twin_is_caught_by_both_gaps(monkeypatch):
    real = tdit.dit_forward
    monkeypatch.setattr(study, "dit_forward", lambda *a: real(*a) * 1.01)
    r = study.run(TINY, "float64", data=problem())
    assert r["max_loss_gap"] > 1e-4 and r["param_gap"] > 1e-6 and not study.passed(r)


CONTROL_KEYS = {"dtype", "steps", "loss_base", "loss_perturbed", "max_loss_gaps", "perturbation", "seeds"}


def test_the_control_nudges_the_twin_and_reports_how_far_the_losses_drift():
    r = study.control(TINY, "float32", data=problem(), seeds=(1, 2))
    assert CONTROL_KEYS <= set(r) and len(r["loss_base"]) == 15
    assert len(r["loss_perturbed"]) == len(r["max_loss_gaps"]) == 2 and all(len(c) == 15 for c in r["loss_perturbed"])
    assert all(g > 0 for g in r["max_loss_gaps"])  # a nudge that changes nothing would make the control worthless
    assert r["perturbation"] == pytest.approx(2**-24)  # half the float32 epsilon


def test_a_nudge_is_reproducible_from_its_seed_and_differs_between_seeds():
    _, _, _, model, opt = study._setup(TINY, "float32", problem())
    twin = lambda seed: study.TorchSide(model, TINY, torch.float32, opt, 2**-24, seed)  # noqa: E731
    a, again, b = twin(1), twin(1), twin(2)
    assert all(torch.equal(a.params[n], again.params[n]) for n in a.params)
    assert any(not torch.equal(a.params[n], b.params[n]) for n in a.params)


def test_the_control_gives_each_copy_its_own_seed():
    # a rounding-size nudge moves the tiny model's loss by one unit in the last place, the same for any seed, so
    # this uses a large nudge to make the seeds visible in the losses
    a, b = study.control(TINY, "float32", data=problem(), scale=1e-2, seeds=(1, 2))["loss_perturbed"]
    assert a != b


def test_the_control_nudge_scales_with_the_dtype():
    assert study.control(replace(TINY, steps=2), "float64", data=problem())["perturbation"] == pytest.approx(2**-53)


def test_the_unnudged_twin_is_the_twin_the_study_uses():
    base = study.control(TINY, "float32", data=problem())["loss_base"]
    assert base == study.run(TINY, "float32", data=problem())["loss_torch"]


def test_a_control_with_no_nudge_repeats_the_run_bit_for_bit():
    r = study.control(TINY, "float32", data=problem(), scale=0.0)
    assert r["loss_perturbed"] == [r["loss_base"]] and r["max_loss_gaps"] == [0.0]


def test_the_figure_can_carry_the_control(tmp_path):
    rs = {"float32": fake("float32", [1e-7] * 30)}
    ctrl = {"loss_base": [1.0] * 30, "loss_perturbed": [[1.0 + 2e-7] * 30, [1.0 + 5e-7] * 30], "perturbation": 6e-8}
    study.plot(rs, tmp_path / "f.png", control=ctrl)
    assert png_size(tmp_path / "f.png")[0] == 880


def test_the_command_runs_the_control(tmp_path):
    out = tmp_path / "c.json"
    rc = study.main(["--steps", "4", "--dtype", "float32", "--control", "--nudges", "2", "--out", str(out)], cfg=TINY, data=problem())
    saved = json.loads(out.read_text())
    assert rc == 0 and CONTROL_KEYS <= set(saved) and saved["steps"] == 4 and saved["seeds"] == [1, 2]


def test_the_engine_side_equals_the_trainer_bit_for_bit(tmp_path):
    x, y = problem()
    losses = []
    train(replace(TINY, ckpt_every=100), x, y, tmp_path, on_step=lambda i, loss: losses.append(loss))
    r = study.run(TINY, "float32", data=(x, y))
    assert r["loss_engine"] == losses


@pytest.mark.parametrize("dtype,bad_gap,ok", [("float64", 2e-9, False), ("float64", 1e-9, True), ("float32", 2e-5, False), ("float32", 1e-5, True)])
def test_the_pass_rule_is_fixed_in_advance(dtype, bad_gap, ok):
    assert study.passed({"dtype": dtype, "max_loss_gap": bad_gap}) is ok


def test_a_nan_gap_never_passes():
    assert study.passed({"dtype": "float64", "max_loss_gap": float("nan")}) is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_loss_makes_the_gap_nan(bad):
    assert math.isnan(study._max_gap([1.0, bad], [1.0, 1.0]))
    assert study._max_gap([1.0, 2.0], [1.5, 2.0]) == 0.5


def test_an_unknown_dtype_is_refused():
    with pytest.raises(ValueError, match="dtype"):
        study.run(TINY, "float16", data=problem())


def test_the_torch_twin_keeps_the_parameter_dtype():
    m = DiT(TINY.model, rng=np.random.default_rng(0))
    for p in m.parameters():
        p.data = p.data + 0.01  # so every layer carries a signal
    P = {n: torch.tensor(p.data) for n, p in m.named_parameters()}
    out = tdit.dit_forward(P, TINY.model, np.zeros((2, 1, 8, 8), np.float32), np.array([3, 40]), np.array([0, 3]))
    assert out.dtype == torch.float32 and out.shape == (2, 1, 8, 8)


def fake(dtype, gaps):
    base = [1.0 - 0.01 * i for i in range(len(gaps))]
    return {"dtype": dtype, "steps": len(gaps), "loss_engine": base, "loss_torch": [b + g for b, g in zip(base, gaps)],
            "rule": study.RULES[dtype]}


def png_size(path):
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")


def test_the_figure_is_an_880_px_wide_png(tmp_path):
    rs = {"float32": fake("float32", [1e-7 * (1 + i % 3) for i in range(40)]), "float64": fake("float64", [1e-16 * (i % 4) for i in range(40)])}
    study.plot(rs, tmp_path / "f.png")
    w, h = png_size(tmp_path / "f.png")
    assert w == 880 and 400 <= h <= 600


def test_the_figure_survives_runs_with_no_gap_at_all(tmp_path):
    study.plot({"float64": fake("float64", [0.0] * 10)}, tmp_path / "f.png")
    assert png_size(tmp_path / "f.png")[0] == 880


def test_the_figure_needs_at_least_one_result(tmp_path):
    with pytest.raises(ValueError, match="result"):
        study.plot({}, tmp_path / "f.png")


def test_the_figure_command_reads_the_saved_results(tmp_path):
    for d in ("float32", "float64"):
        (tmp_path / f"study1_{d}.json").write_text(json.dumps(fake(d, [1e-8] * 5)))
    out = tmp_path / "fig.png"
    assert study.main(["--plot", str(out), "--results-dir", str(tmp_path)]) == 0
    assert png_size(out)[0] == 880


def test_the_command_writes_the_result_file(tmp_path):
    out = tmp_path / "r.json"
    rc = study.main(["--steps", "4", "--dtype", "float64", "--out", str(out)], cfg=TINY, data=problem())
    assert rc == 0
    saved = json.loads(out.read_text())
    assert KEYS <= set(saved) and saved["steps"] == 4 and len(saved["loss_engine"]) == 4


def test_the_command_exits_non_zero_when_the_rule_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "passed", lambda r: False)
    rc = study.main(["--steps", "2", "--dtype", "float64", "--out", str(tmp_path / "r.json")], cfg=TINY, data=problem())
    assert rc == 1
