import argparse
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import torch

from experiments import concurrency as cc
from experiments import mnist_classifier as mc
from experiments import pilot
from experiments.small import SMALL
from scratchdiff.data import avg_pool_2x, round_to_levels, upsample_2x
from scratchdiff.nn import DiT, DiTConfig
from scratchdiff.schedule import linear_betas, make_schedule
from scratchdiff.train import load_run, train

TINY = DiTConfig(image_size=8, patch=4, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=3)
S = make_schedule(linear_betas())


@pytest.fixture(autouse=True)
def plenty_of_ram(monkeypatch):
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 8000.0)  # a sweep checks free memory first; tests must not depend on this machine


def images(n=48, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (n, 1, 8, 8)).astype(np.float32), rng.integers(0, 3, n)


def result(lr, ema, loss):
    return {"lr": lr, "ema_decay": ema, "loss": loss}


class Zeros:
    """A stand-in denoiser that predicts zero noise and remembers the timesteps and labels it was given."""

    def __init__(self):
        self.t, self.y = [], []

    def __call__(self, x, t, y):
        self.t.append(np.asarray(t))
        self.y.append(np.asarray(y))

        class Out:
            data = np.zeros_like(np.asarray(x), dtype=np.float32)

        return Out


def test_steps_for_budget():
    assert pilot.steps_for_budget(2400, 1.2) == 2000
    assert pilot.steps_for_budget(10, 5, minimum=100) == 100
    assert pilot.steps_for_budget(4800, 2.45) == 1959  # rounds down: the run must fit the budget
    assert pilot.steps_for_budget(110, 3, minimum=1) == 36  # 36.67 does not round up


@pytest.mark.parametrize("seconds,step", [(0, 1.0), (-5, 1.0), (10, 0.0), (10, -1.0), (10, float("nan")), (10, float("inf")),
                                          (float("inf"), 1.0), (float("nan"), 1.0)])
def test_steps_for_budget_refuses_nonsense(seconds, step):
    with pytest.raises(ValueError):
        pilot.steps_for_budget(seconds, step)


def test_eval_loss_is_deterministic_and_about_one_for_an_untrained_model():
    x, y = images()
    model = DiT(TINY, rng=np.random.default_rng(0))  # the final layer starts at zero, so it predicts no noise
    a = pilot.eval_loss(model, S, x, y, n=32, seed=3)
    assert a == pilot.eval_loss(model, S, x, y, n=32, seed=3)
    assert a != pilot.eval_loss(model, S, x, y, n=32, seed=4)
    assert a == pytest.approx(1.0, rel=0.05)  # the target is unit noise, so predicting zero costs its mean power


def test_eval_loss_uses_evenly_spaced_timesteps_and_the_real_labels():
    x, y = images(40)
    stub = Zeros()
    pilot.eval_loss(stub, S, x, y, n=40)
    t, seen = np.concatenate(stub.t), np.concatenate(stub.y)
    assert np.array_equal(seen, y[:40]) and seen.max() < 3  # never the null label
    assert t.min() == 0 and S.T - 1 - t.max() <= S.T / 40 and np.all(np.diff(t) > 0)
    assert np.all(np.diff(t) <= math.ceil(S.T / 40))


def test_eval_loss_takes_the_first_n_images():
    x, y = images(20)
    stub = Zeros()
    pilot.eval_loss(stub, S, x, y, n=8)
    assert len(np.concatenate(stub.t)) == 8 and np.array_equal(np.concatenate(stub.y), y[:8])


@pytest.mark.parametrize("n", [0, -1, 100, True])  # True would pass for 1 image
def test_eval_loss_refuses_a_bad_size(n):
    x, y = images(20)
    with pytest.raises(ValueError, match="n must"):
        pilot.eval_loss(Zeros(), S, x, y, n=n)


def test_eval_loss_refuses_mismatched_labels():
    x, y = images(20)
    with pytest.raises(ValueError, match="label"):
        pilot.eval_loss(Zeros(), S, x, y[:10], n=8)


def test_choose_prefers_the_lowest_loss():
    got = pilot.choose([result(1e-3, 0.99, 0.050), result(2e-3, 0.99, 0.040), result(5e-4, 0.99, 0.060)])
    assert got["lr"] == 2e-3


def test_choose_breaks_a_two_percent_tie_toward_the_lower_learning_rate():
    got = pilot.choose([result(2e-3, 0.99, 0.0400), result(1e-3, 0.99, 0.0407), result(5e-4, 0.99, 0.0450)])
    assert got["lr"] == 1e-3  # within 2 percent of the best, and the lower of the two
    assert pilot.choose([result(2e-3, 0.99, 0.0400), result(1e-3, 0.99, 0.0409)])["lr"] == 2e-3  # 2.25 percent is outside


def test_choose_counts_exactly_two_percent_as_a_tie():
    assert pilot.choose([result(2e-3, 0.99, 1.0), result(1e-3, 0.99, 1.02)])["lr"] == 1e-3


def test_choose_breaks_a_full_tie_toward_the_larger_ema_decay():
    got = pilot.choose([result(1e-3, 0.99, 0.04), result(1e-3, 0.999, 0.04), result(1e-3, 0.995, 0.04)])
    assert got["ema_decay"] == 0.999


def test_choose_never_picks_a_non_finite_loss():
    got = pilot.choose([result(1e-3, 0.99, float("nan")), result(2e-3, 0.99, 0.5), result(5e-4, 0.99, float("inf"))])
    assert got["lr"] == 2e-3


@pytest.mark.parametrize("rows", [[], [result(1e-3, 0.99, float("nan"))]])
def test_choose_needs_a_finite_result(rows):
    with pytest.raises(ValueError, match="finite"):
        pilot.choose(rows)


def test_choose_returns_a_copy():
    rows = [result(1e-3, 0.99, 0.04)]
    got = pilot.choose(rows)
    got["loss"] = 9.0
    assert rows[0]["loss"] == 0.04


@pytest.mark.parametrize("free,asked,expect", [(5000, 3, 3), (4700, 3, 3), (4699, 3, 2), (3300, 3, 2), (3299, 3, 1), (1900, 3, 1),
                                               (1899, 3, 0), (9000, 2, 2), (900, 3, 0), (499, 3, 0), (100, 3, 0), (0, 3, 0)])  # 1400 MB a job, 500 MB floor; under it is 0, never negative
def test_jobs_that_fit_leave_the_ram_floor_free(free, asked, expect):
    assert pilot.jobs_that_fit(free, asked) == expect


def test_peak_memory_counts_megabytes():
    code = "import numpy as np; from experiments import pilot; a = np.ones(26_214_400); print(pilot.peak_rss_mb())"  # 200 MB, touched
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=Path(__file__).parent.parent)
    assert 230 < float(out.stdout) < 700


def test_keep_awake_asks_for_the_system_and_gives_it_back():
    calls = []
    with pilot.keep_awake(calls.append):
        assert calls == [0x80000001]  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    assert calls == [0x80000001, 0x80000000]  # ES_CONTINUOUS alone clears the request


def test_keep_awake_gives_it_back_after_an_error():
    calls = []
    with pytest.raises(RuntimeError):
        with pilot.keep_awake(calls.append):
            raise RuntimeError("boom")
    assert calls[-1] == 0x80000000


def test_one_run_trains_scores_every_shadow_and_writes_its_result(tmp_path):
    x, y = images(32)
    r = pilot.run_one(2e-3, 12, tmp_path / "lr", (0.5, 0.9), TINY, (x, y, x, y), batch_size=4)
    assert r["lr"] == 2e-3 and r["steps"] == 12
    assert set(r["ema_losses"]) == {"0.5", "0.9"} and all(math.isfinite(v) for v in [r["raw_loss"], *r["ema_losses"].values()])
    assert r["peak_rss_mb"] > 0 and r["seconds"] > 0
    assert json.loads((tmp_path / "lr" / "result.json").read_text()) == r
    assert (tmp_path / "lr" / "ckpt.npz").exists() and (tmp_path / "lr" / "log.jsonl").exists()


def test_a_shadow_that_averages_more_gives_a_different_score_after_warm_up(tmp_path):
    x, y = images(32)
    r = pilot.run_one(2e-3, 30, tmp_path / "lr", (0.5, 0.99), TINY, (x, y, x, y), batch_size=4)
    assert r["ema_losses"]["0.5"] != r["ema_losses"]["0.99"]


def test_every_run_uses_the_planned_training_settings():
    cfg = pilot._train_config(1e-3, 1959, (0.99, 0.995, 0.999), TINY, 64)
    assert (cfg.objective, cfg.schedule, cfg.p_uncond, cfg.seed, cfg.batch_size) == ("eps", "linear", 0.1, 0, 64)
    assert (cfg.warmup, cfg.ckpt_every, cfg.log_every, cfg.ema_decays) == (100, 200, 10, (0.99, 0.995, 0.999))
    short = pilot._train_config(1e-3, 12, (0.5,), TINY, 4)
    assert (short.warmup, short.ckpt_every, short.log_every) == (1, 12, 10)  # a short run still warms up, and checkpoints at its end


def test_the_test_images_are_capped_at_1024_for_scoring(tmp_path, monkeypatch):
    sizes = []
    monkeypatch.setattr(pilot, "eval_loss", lambda model, s, x, y, n=1024, seed=0: sizes.append(n) or 1.0)
    x, y = images(1100)
    pilot.run_one(1e-3, 4, tmp_path / "lr", (0.5,), TINY, (x[:32], y[:32], x, y), batch_size=4)
    assert sizes == [1024, 1024]  # one for the shadow, one for the raw weights


def test_the_step_count_comes_from_the_slowest_job_under_load(monkeypatch):
    seen = {}

    def fake_measure(jobs, steps, cfg, threads=None, *, synthetic=False):
        seen.update(jobs=jobs, steps=steps, synthetic=synthetic)
        return {"seconds_per_step_each": [2.0, 2.5, 2.25], "threads": 1}

    steps, secs = pilot.steps_under_load(4800, 3, TINY, measure=fake_measure, synthetic=True)
    assert (steps, secs) == (1920, 2.5) and seen == {"jobs": 3, "steps": 10, "synthetic": True}


def run_sweep(tmp_path, *extra):
    argv = ["sweep", "--steps", "8", "--lrs", "1e-3", "2e-3", "--emas", "0.5", "0.9", "--parallel", "2", "--out-dir", str(tmp_path),
            "--synthetic", "--batch-size", "4", *extra]
    return pilot.main(argv, cfg=TINY)


def test_the_sweep_runs_every_learning_rate_and_chooses_one(tmp_path):
    assert run_sweep(tmp_path) == 0
    saved = json.loads((tmp_path / "sweep.json").read_text())
    assert saved["steps"] == 8 and [r["lr"] for r in saved["runs"]] == [1e-3, 2e-3]
    assert len(saved["results"]) == 4 and {r["ema_decay"] for r in saved["results"]} == {0.5, 0.9}
    assert saved["chosen"] in saved["results"] and saved["jobs"] == 2 and saved["threads"] == 2
    assert all(r["peak_rss_mb"] > 0 for r in saved["runs"])
    assert (tmp_path / "lr_0.001" / "result.json").exists() and (tmp_path / "lr_0.002" / "result.json").exists()


def test_the_sweep_never_runs_more_jobs_than_learning_rates(tmp_path):
    assert run_sweep(tmp_path, "--parallel", "5") == 0
    assert json.loads((tmp_path / "sweep.json").read_text())["jobs"] == 2


def test_the_sweep_keeps_the_machine_awake_while_it_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pilot, "_set_execution_state", calls.append)
    run_sweep(tmp_path)
    assert calls == [0x80000001, 0x80000000]


def test_the_chosen_setting_is_what_choose_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "choose", lambda rows: dict(rows[-1]))
    run_sweep(tmp_path)
    saved = json.loads((tmp_path / "sweep.json").read_text())
    assert saved["chosen"] == saved["results"][-1] and saved["chosen"] != saved["results"][0]


def test_a_finished_run_is_not_trained_again(tmp_path):
    run_sweep(tmp_path)
    first = (tmp_path / "lr_0.001" / "result.json").stat().st_mtime_ns
    run_sweep(tmp_path)
    assert (tmp_path / "lr_0.001" / "result.json").stat().st_mtime_ns == first


def test_a_worker_that_dies_stops_the_sweep(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "WORKER", ["-c", "import sys; sys.exit(3)"])
    with pytest.raises(RuntimeError, match="worker"):
        run_sweep(tmp_path)
    assert not (tmp_path / "sweep.json").exists()


@pytest.mark.parametrize("free", [800.0, 100.0])
def test_the_sweep_refuses_to_start_without_memory_for_one_job(tmp_path, monkeypatch, free):
    def no_waiting(_):
        raise AssertionError("the sweep went on without a job to run")

    monkeypatch.setattr(cc, "free_ram_mb", lambda: free)
    monkeypatch.setattr(pilot.time, "sleep", no_waiting)  # a sweep that did not stop would loop here for ever
    with pytest.raises(RuntimeError, match="memory"):
        run_sweep(tmp_path)


def test_the_sweep_never_has_more_workers_alive_than_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 2000.0)  # room for one job
    real, started, alive_at_launch = pilot._launch, [], []

    def watching(*args, **kwargs):
        alive_at_launch.append(sum(p.poll() is None for p, _ in started))
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(pilot, "_launch", watching)
    run_sweep(tmp_path)
    assert len(started) == 2 and alive_at_launch == [0, 0]


def test_the_sweep_runs_fewer_jobs_when_memory_is_short(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 2000.0)  # room for one job above the floor
    assert run_sweep(tmp_path) == 0
    assert json.loads((tmp_path / "sweep.json").read_text())["jobs"] == 1


def test_the_figure_is_an_880_px_wide_png(tmp_path):
    for lr, scale in ((1e-3, 1.0), (2e-3, 0.8)):
        d = tmp_path / f"lr_{lr}"
        d.mkdir()
        rows = [{"step": i * 10, "loss": scale * (0.5 / (1 + i * 0.1)), "lr": lr, "grad_norm": 1.0, "seconds": i} for i in range(30)]
        (d / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (d / "result.json").write_text(json.dumps({"lr": lr, "steps": 300}))
    pilot.plot(tmp_path, tmp_path / "pilot_loss.png")
    raw = (tmp_path / "pilot_loss.png").read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and int.from_bytes(raw[16:20], "big") == 880


def test_finished_runs_load_in_learning_rate_order_not_folder_name_order(tmp_path):
    for lr in (1e-4, 1e-5):  # "lr_0.0001" sorts before "lr_1e-05" as text
        d = tmp_path / f"lr_{lr}"
        d.mkdir()
        (d / "log.jsonl").write_text(json.dumps({"step": 0, "loss": 1.0, "lr": lr, "grad_norm": 1.0, "seconds": 0.0}) + "\n")
        (d / "result.json").write_text(json.dumps({"lr": lr, "steps": 10}))
    running = tmp_path / "lr_0.5"  # still training: it has a log but no result yet, so it is left out
    running.mkdir()
    (running / "log.jsonl").write_text(json.dumps({"step": 0, "loss": 1.0, "lr": 0.5, "grad_norm": 1.0, "seconds": 0.0}) + "\n")
    assert [r[0] for r in pilot.load_runs(tmp_path)] == [1e-5, 1e-4]


def test_the_figure_needs_at_least_one_run(tmp_path):
    with pytest.raises(ValueError, match="run"):
        pilot.plot(tmp_path, tmp_path / "x.png")


def test_the_figure_has_three_validated_colours_and_no_more(tmp_path):
    for lr in (1e-4, 2e-4, 3e-4, 4e-4):
        d = tmp_path / f"lr_{lr}"
        d.mkdir()
        (d / "log.jsonl").write_text(json.dumps({"step": 0, "loss": 1.0, "lr": lr, "grad_norm": 1.0, "seconds": 0.0}) + "\n")
        (d / "result.json").write_text(json.dumps({"lr": lr, "steps": 10}))
    with pytest.raises(ValueError, match="colours"):
        pilot.plot(tmp_path, tmp_path / "x.png")


def test_the_plot_command_reads_the_saved_runs(tmp_path):
    d = tmp_path / "lr_0.001"
    d.mkdir()
    rows = [{"step": i * 10, "loss": 0.5 / (1 + i), "lr": 1e-3, "grad_norm": 1.0, "seconds": i} for i in range(20)]
    (d / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "result.json").write_text(json.dumps({"lr": 1e-3, "steps": 200}))
    assert pilot.main(["plot", "--out-dir", str(tmp_path), "--out", str(tmp_path / "f.png")]) == 0
    assert (tmp_path / "f.png").exists()


def test_balanced_labels_counts():
    y = pilot.balanced_labels(1000)
    assert len(y) == 1000 and np.array_equal(np.bincount(y, minlength=10), np.full(10, 100))
    assert np.array_equal(y[:12], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1])  # cycles, so a short grid row holds one of each class
    assert np.array_equal(np.bincount(pilot.balanced_labels(25), minlength=10), [3, 3, 3, 3, 3, 2, 2, 2, 2, 2])
    assert np.array_equal(pilot.balanced_labels(6, classes=3), [0, 1, 2, 0, 1, 2])


@pytest.mark.parametrize("n,classes", [(0, 10), (-5, 10), (10, 0), (10, -1), (True, 10), (10, True), (2.5, 10)])
def test_balanced_labels_refuses_nonsense(n, classes):
    with pytest.raises(ValueError):
        pilot.balanced_labels(n, classes)


@pytest.mark.parametrize("samples,classifier,expect", [(0.80, 0.98, True), (0.79, 0.99, False), (0.9, 0.97, False), (1.0, 1.0, True),
                                                       (0.7999, 0.98, False), (0.8, 0.9799, False), (0.0, 0.0, False)])
def test_gate_decision_thresholds(samples, classifier, expect):
    assert pilot.gate_decision(samples, classifier) is expect


@pytest.mark.parametrize("samples,classifier", [(float("nan"), 0.99), (0.9, float("nan")), (1.1, 0.99), (0.9, 1.5), (-0.1, 0.99)])
def test_gate_decision_refuses_values_that_are_not_shares(samples, classifier):
    with pytest.raises(ValueError):
        pilot.gate_decision(samples, classifier)


GATE_CFG = DiTConfig(image_size=28, patch=14, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=10)  # the classifier reads 28 by 28


@pytest.fixture
def classifier_file(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "classifier.pt"
    mc.save(mc.Net(), path)  # untrained: the plumbing is under test, not its accuracy
    return path


def run_gate(tmp_path, classifier, *extra):
    argv = ["gate", "--lr", "1e-3", "--ema", "0.9", "--steps", "6", "--n", "120", "--sample-steps", "3", "--classifier", str(classifier),
            "--out-dir", str(tmp_path), "--synthetic", "--batch-size", "4", *extra]
    return pilot.main(argv, cfg=GATE_CFG)


def png_size(path):
    raw = path.read_bytes()
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")


def test_the_gate_trains_samples_scores_and_writes_its_result(tmp_path, classifier_file):
    assert run_gate(tmp_path, classifier_file) == 0
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["steps"] == 6 and g["n"] == 120 and g["lr"] == 1e-3 and g["ema_decay"] == 0.9 and g["budget_seconds"] is None
    assert g["decision"] is False and g["sample_accuracy"] < 0.8 and g["classifier_accuracy"] < 0.98  # an untrained classifier
    assert g["per_class_accuracy"] and len(g["per_class_accuracy"]) == 10 and g["thresholds"] == {"sample": 0.80, "classifier": 0.98}
    assert g["guidance"] == 2.0 and g["sampler"] == "ddim" and g["eta"] == 0.0 and g["sample_steps"] == 3
    assert g["train_seconds"] > 0 and g["sample_seconds"] > 0 and g["step_seconds"] is None
    assert (tmp_path / "gate_run" / "ckpt.npz").exists()
    cfg = load_run(tmp_path / "gate_run").config
    assert (cfg.lr, cfg.steps, cfg.batch_size, cfg.ema_decays, cfg.p_uncond, cfg.objective) == (1e-3, 6, 4, (0.9,), 0.1, "eps")
    assert png_size(tmp_path / "gate_samples.png") == (851, 851)  # 10 by 10 tiles of 28 pixels, each pixel drawn 3 by 3, plus gutters


def test_the_gate_scores_the_classifier_on_the_test_images_and_each_class_on_its_samples(tmp_path, classifier_file, monkeypatch):
    seen, labels = [], []
    real = mc.class_accuracy
    monkeypatch.setattr(mc, "class_accuracy", lambda net, x, y, **kw: seen.append(len(x)) or labels.append(np.asarray(y)) or real(net, x, y, **kw))
    run_gate(tmp_path, classifier_file)
    assert seen == [64, 120] + [12] * 10  # the 64 synthetic test images, then all samples, then 12 samples of each class
    assert np.array_equal(labels[1], np.arange(120) % 10)  # the samples were drawn with these labels, in this order


def test_the_gate_leaves_a_class_without_samples_empty(tmp_path, classifier_file):
    argv = ["gate", "--lr", "1e-3", "--ema", "0.9", "--steps", "4", "--n", "5", "--sample-steps", "2", "--classifier", str(classifier_file),
            "--out-dir", str(tmp_path), "--synthetic", "--batch-size", "4"]
    assert pilot.main(argv, cfg=GATE_CFG) == 0
    per_class = json.loads((tmp_path / "gate.json").read_text())["per_class_accuracy"]
    assert len(per_class) == 10 and all(v is None for v in per_class[5:]) and all(v is not None for v in per_class[:5])


def test_the_gate_keeps_the_machine_awake_while_it_trains(tmp_path, classifier_file, monkeypatch):
    calls = []
    monkeypatch.setattr(pilot, "_set_execution_state", calls.append)
    run_gate(tmp_path, classifier_file)
    assert calls == [0x80000001, 0x80000000]


def test_the_gate_writes_its_grid_where_it_is_told(tmp_path, classifier_file):
    run_gate(tmp_path, classifier_file, "--grid", str(tmp_path / "elsewhere" / "grid.png"))
    assert (tmp_path / "elsewhere" / "grid.png").exists() and not (tmp_path / "gate_samples.png").exists()


def param_count(model):
    return sum(p.data.size for p in model.parameters())


def test_the_gate_flags_set_the_model_width_and_depth(tmp_path, classifier_file):
    assert run_gate(tmp_path, classifier_file, "--d-model", "32", "--n-layer", "2") == 0
    run = load_run(tmp_path / "gate_run")
    assert (run.config.model.d_model, run.config.model.n_layer, run.config.model.n_head) == (32, 2, 2)
    assert len(run.model.blocks) == 2
    assert param_count(run.model) == param_count(DiT(replace(GATE_CFG, d_model=32, n_layer=2)))
    g = json.loads((tmp_path / "gate.json").read_text())
    assert (g["d_model"], g["n_layer"], g["parameters"]) == (32, 2, param_count(run.model))


def test_the_gate_keeps_the_default_model_size_without_the_flags(tmp_path, classifier_file):
    run_gate(tmp_path, classifier_file)
    run = load_run(tmp_path / "gate_run")
    assert (run.config.model.d_model, run.config.model.n_layer) == (GATE_CFG.d_model, GATE_CFG.n_layer)
    assert json.loads((tmp_path / "gate.json").read_text())["parameters"] == param_count(DiT(GATE_CFG))


def test_each_gate_flag_works_alone(tmp_path, classifier_file):
    run_gate(tmp_path, classifier_file, "--d-model", "32")
    assert (load_run(tmp_path / "gate_run").config.model.d_model, load_run(tmp_path / "gate_run").config.model.n_layer) == (32, GATE_CFG.n_layer)
    other = tmp_path / "other"
    run_gate(other, classifier_file, "--n-layer", "2")
    assert (load_run(other / "gate_run").config.model.d_model, load_run(other / "gate_run").config.model.n_layer) == (GATE_CFG.d_model, 2)


def test_the_floor_argument_of_the_gate_rule_replaces_the_classifier_floor_only():
    assert pilot.gate_decision(0.8, 0.95, 0.95) is True
    assert pilot.gate_decision(0.8, 0.949, 0.95) is False
    assert pilot.gate_decision(0.79, 0.99, 0.95) is False  # the sample rule does not move
    assert pilot.gate_decision(0.8, 0.97) is False  # the default floor is still 0.98


@pytest.mark.parametrize("floor", [float("nan"), -0.1, 1.5])
def test_the_gate_rule_refuses_a_floor_that_is_not_a_share(floor):
    with pytest.raises(ValueError, match="floor"):
        pilot.gate_decision(0.9, 0.99, floor)


def spy_on_class_accuracy(monkeypatch, result=None):
    seen = []
    real = mc.class_accuracy

    def spy(net, x, y, **kw):
        seen.append(np.asarray(x))
        return real(net, x, y, **kw) if result is None else result(x)

    monkeypatch.setattr(mc, "class_accuracy", spy)
    return seen


def test_the_pooled_gate_trains_on_half_size_images_and_scores_what_the_classifier_sees(tmp_path, classifier_file, monkeypatch):
    seen = spy_on_class_accuracy(monkeypatch)
    assert run_gate(tmp_path, classifier_file, "--pool-2x") == 0
    run = load_run(tmp_path / "gate_run")
    assert (run.config.model.image_size, run.config.model.patch) == (14, 2)
    real_x = pilot._data(argparse.Namespace(synthetic=True), GATE_CFG)[2]
    assert all(x.shape[1:] == (1, 28, 28) for x in seen)  # samples and digits both reach the classifier at 28 by 28
    np.testing.assert_array_equal(seen[0], upsample_2x(avg_pool_2x(real_x)))  # test digits pooled, then upsampled
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["pooled"] is True and g["image_size"] == 14 and g["patch"] == 2
    assert png_size(tmp_path / "gate_samples.png") == (851, 851)  # the grid shows what the classifier read


def test_the_gate_does_not_pool_unless_asked(tmp_path, classifier_file, monkeypatch):
    seen = spy_on_class_accuracy(monkeypatch)
    run_gate(tmp_path, classifier_file)
    np.testing.assert_array_equal(seen[0], pilot._data(argparse.Namespace(synthetic=True), GATE_CFG)[2])
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["pooled"] is False and (g["image_size"], g["patch"]) == (GATE_CFG.image_size, GATE_CFG.patch)
    assert load_run(tmp_path / "gate_run").config.model.image_size == GATE_CFG.image_size


@pytest.mark.parametrize("measured,floor", [(0.97, 0.97), (0.99, 0.98), (0.98, 0.98)])
def test_the_pooled_gate_floor_is_the_measured_accuracy_but_never_above_098(tmp_path, classifier_file, monkeypatch, measured, floor):
    spy_on_class_accuracy(monkeypatch, result=lambda x: measured if len(x) == 64 else 0.85)
    run_gate(tmp_path, classifier_file, "--pool-2x")
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["classifier_accuracy"] == measured and g["thresholds"]["classifier"] == floor
    assert g["sample_accuracy"] == 0.85 and g["decision"] is True


def test_the_pooled_gate_still_needs_the_sample_rule(tmp_path, classifier_file, monkeypatch):
    spy_on_class_accuracy(monkeypatch, result=lambda x: 0.9 if len(x) == 64 else 0.79)
    run_gate(tmp_path, classifier_file, "--pool-2x")
    assert json.loads((tmp_path / "gate.json").read_text())["decision"] is False


def test_the_unpooled_gate_keeps_the_fixed_floor(tmp_path, classifier_file, monkeypatch):
    spy_on_class_accuracy(monkeypatch, result=lambda x: 0.97 if len(x) == 64 else 0.9)
    run_gate(tmp_path, classifier_file)
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["thresholds"]["classifier"] == 0.98 and g["decision"] is False


@pytest.mark.parametrize("flag,value", [("--d-model", "33"), ("--d-model", "0"), ("--n-layer", "0"), ("--n-layer", "-1")])
def test_the_gate_refuses_a_model_size_that_cannot_be_built(tmp_path, classifier_file, flag, value):
    with pytest.raises(ValueError):
        run_gate(tmp_path, classifier_file, flag, value)
    assert not (tmp_path / "gate_run").exists()


def test_the_gate_samples_with_the_ema_weights_and_the_planned_settings(tmp_path, classifier_file, monkeypatch):
    seen = {}
    real = pilot.generate

    def spy(cfg, model, **kwargs):
        seen["params"] = [p.data.copy() for p in model.parameters()]
        seen["kwargs"] = kwargs
        return real(cfg, model, **kwargs)

    monkeypatch.setattr(pilot, "generate", spy)
    run_gate(tmp_path, classifier_file)
    assert seen["kwargs"] == {"n": 120, "steps": 3, "guidance": 2.0, "sampler": "ddim", "eta": 0.0, "seed": 0}
    run = load_run(tmp_path / "gate_run")
    with run.emas[0.9].applied(run.model):
        shadow = [p.data.copy() for p in run.model.parameters()]
    assert all(np.array_equal(a, b) for a, b in zip(seen["params"], shadow))
    assert any(not np.array_equal(a.data, b) for a, b in zip(run.model.parameters(), shadow))  # the raw weights differ from the shadow


def test_the_gate_defaults_are_the_planned_ones():
    ns = pilot.build_parser().parse_args(["gate", "--lr", "2e-3", "--ema", "0.999"])
    assert (ns.n, ns.sample_steps, ns.guidance, ns.budget_seconds) == (1000, 50, 2.0, 3600.0)


def test_the_gate_takes_its_step_count_from_the_budget_when_no_steps_are_given(tmp_path, classifier_file, monkeypatch):
    monkeypatch.setattr(pilot, "steps_under_load", lambda budget, jobs, cfg, **kw: (7, 1.5) if (budget, jobs) == (3600.0, 1) else (0, 0))
    argv = ["gate", "--lr", "1e-3", "--ema", "0.9", "--n", "10", "--sample-steps", "3", "--classifier", str(classifier_file),
            "--out-dir", str(tmp_path), "--synthetic", "--batch-size", "4"]
    assert pilot.main(argv, cfg=GATE_CFG) == 0
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["steps"] == 7 and g["step_seconds"] == 1.5 and g["budget_seconds"] == 3600.0


def test_the_gate_does_not_time_a_step_when_the_step_count_is_given(tmp_path, classifier_file, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the step timing must not run when --steps is given")

    monkeypatch.setattr(pilot, "steps_under_load", refuse)
    assert run_gate(tmp_path, classifier_file) == 0
    assert json.loads((tmp_path / "gate.json").read_text())["steps"] == 6


def test_the_gate_checks_memory_and_the_classifier_file_before_training(tmp_path, classifier_file, monkeypatch):
    with pytest.raises(FileNotFoundError, match="classifier"):
        run_gate(tmp_path, tmp_path / "missing.pt")
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 800.0)
    with pytest.raises(RuntimeError, match="memory"):
        run_gate(tmp_path, classifier_file)
    assert not (tmp_path / "gate_run").exists() and not (tmp_path / "gate.json").exists()

# ---- the small model (Task 4.6) ----


def small_args(*extra, cmd="sweep"):
    return pilot.build_parser().parse_args([cmd, "--small", "--synthetic", "--batch-size", "4", *extra])


def test_small_data_is_the_pooled_digits_on_the_256_level_grid():
    x_train, y_train, x_test, y_test = pilot._data(small_args(), SMALL)
    assert x_train.shape[1:] == (1, 14, 14) and x_test.shape[1:] == (1, 14, 14)
    assert np.array_equal(x_train, round_to_levels(x_train))  # the synthetic uniform images of the old path are off the grid
    assert y_train.dtype == np.int64


def test_the_small_sweep_trains_the_small_model_and_runs_one_job_at_1300_mb_free(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 1300.0)
    argv = ["sweep", "--small", "--synthetic", "--steps", "2", "--lrs", "1e-3", "2e-3", "--emas", "0.9", "--parallel", "2",
            "--out-dir", str(tmp_path), "--batch-size", "4"]
    assert pilot.main(argv) == 0  # no cfg given: --small picks the small model
    saved = json.loads((tmp_path / "sweep.json").read_text())
    assert saved["jobs"] == 1 and saved["small"] is True
    assert load_run(tmp_path / "lr_0.001").config.model == SMALL  # the worker trained it, so the 14 by 14 data reached it too


def test_the_small_flag_reaches_the_run_worker_command(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(pilot.subprocess, "Popen", lambda cmd, **kw: seen.setdefault("cmd", cmd))
    pilot._launch(1e-3, 2, (0.9,), tmp_path, SMALL, small_args(), 1)
    assert "--small" in seen["cmd"]
    seen.clear()
    pilot._launch(1e-3, 2, (0.9,), tmp_path, TINY, pilot.build_parser().parse_args(["sweep", "--synthetic"]), 1)
    assert "--small" not in seen["cmd"]


class Clock:
    def __init__(self, free_values):
        self.now, self.free_values, self.slept = 0.0, list(free_values), []

    def free(self):
        return self.free_values.pop(0) if len(self.free_values) > 1 else self.free_values[0]

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def test_a_run_waits_for_memory_and_starts_when_it_appears():
    c = Clock([500.0, 500.0, 2000.0])
    jobs, free = pilot.wait_for_memory(1, 700.0, 1800.0, poll=60.0, free_fn=c.free, sleep=c.sleep, clock=lambda: c.now)
    assert (jobs, free) == (1, 2000.0) and c.slept == [60.0, 60.0]


def test_a_run_fails_with_the_message_when_memory_never_appears():
    c = Clock([500.0])
    with pytest.raises(RuntimeError, match="memory"):
        pilot.wait_for_memory(1, 700.0, 180.0, poll=60.0, free_fn=c.free, sleep=c.sleep, clock=lambda: c.now)
    assert c.now == 180.0  # it waited the whole 3 minutes, not forever


def test_with_no_wait_a_run_checks_once_and_does_not_sleep():
    c = Clock([500.0])
    with pytest.raises(RuntimeError, match="memory"):
        pilot.wait_for_memory(1, 700.0, 0.0, free_fn=c.free, sleep=c.sleep, clock=lambda: c.now)
    assert c.slept == []


def test_the_small_gate_uses_the_small_model_data_and_classifier(tmp_path, classifier_file, monkeypatch):
    seen = []
    real = mc.class_accuracy
    monkeypatch.setattr(mc, "class_accuracy", lambda net, x, y, **kw: seen.append(np.asarray(x).shape[1:]) or real(net, x, y, **kw))
    argv = ["gate", "--small", "--lr", "1e-3", "--ema", "0.9", "--steps", "2", "--n", "20", "--sample-steps", "2",
            "--classifier", str(classifier_file), "--out-dir", str(tmp_path), "--synthetic", "--batch-size", "4"]
    assert pilot.main(argv) == 0
    g = json.loads((tmp_path / "gate.json").read_text())
    assert (g["image_size"], g["patch"], g["d_model"], g["n_layer"], g["small"]) == (14, 2, 96, 4, True)
    assert set(seen) == {(1, 28, 28)}  # the classifier sees the pooled digits repeated 2 by 2, test digits and samples alike


def test_the_small_gate_looks_for_the_small_classifier_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    argv = ["gate", "--small", "--lr", "1e-3", "--ema", "0.9", "--steps", "2", "--synthetic", "--out-dir", str(tmp_path)]
    with pytest.raises(FileNotFoundError, match="classifier_small.pt"):
        pilot.main(argv)


@pytest.mark.parametrize("flag, value", [("--d-model", "32"), ("--n-layer", "2")])
def test_the_small_gate_refuses_the_old_size_flags(tmp_path, classifier_file, flag, value):
    with pytest.raises(ValueError, match="--small"):
        run_gate(tmp_path, classifier_file, "--small", flag, value)
    with pytest.raises(ValueError, match="--small"):
        run_gate(tmp_path, classifier_file, "--small", "--pool-2x")


def scored_run(tmp_path, classifier_file):
    """A finished gate run to score again, and the arguments to score it."""
    assert run_gate(tmp_path / "first", classifier_file) == 0
    run = tmp_path / "first" / "gate_run"
    base = ["gate", "--run", str(run), "--ema", "0.9", "--n", "20", "--sample-steps", "2", "--classifier", str(classifier_file),
            "--synthetic", "--batch-size", "4"]
    return run, base


def test_gate_with_a_run_dir_skips_training(tmp_path, classifier_file, monkeypatch):
    run, base = scored_run(tmp_path, classifier_file)

    def refuse(*a, **k):
        raise AssertionError("training must not run when --run is given")

    monkeypatch.setattr(pilot, "train", refuse)
    assert pilot.main([*base, "--out-dir", str(tmp_path / "again")], cfg=GATE_CFG) == 0
    g = json.loads((tmp_path / "again" / "gate.json").read_text())
    assert g["lr"] == 1e-3 and g["steps"] == 6 and g["ema_decay"] == 0.9 and g["run_dir"] == str(run)  # taken from the run's own config
    assert g["n"] == 20 and g["train_seconds"] is None
    assert not (tmp_path / "again" / "gate_run").exists()


def test_gate_with_a_run_dir_does_not_ask_for_a_rate(tmp_path, classifier_file):
    run, base = scored_run(tmp_path, classifier_file)
    assert "--lr" not in base
    assert pilot.main([*base, "--out-dir", str(tmp_path / "again")], cfg=GATE_CFG) == 0


def test_gate_with_a_run_dir_refuses_an_ema_the_run_does_not_have(tmp_path, classifier_file):
    run, base = scored_run(tmp_path, classifier_file)
    base[base.index("--ema") + 1] = "0.5"
    with pytest.raises(ValueError, match="0.5"):
        pilot.main([*base, "--out-dir", str(tmp_path / "again")], cfg=GATE_CFG)
    assert not (tmp_path / "again" / "gate.json").exists()


def test_gate_with_a_run_dir_refuses_to_overwrite_a_gate_json(tmp_path, classifier_file):
    run, base = scored_run(tmp_path, classifier_file)
    keep = (tmp_path / "first" / "gate.json").read_bytes()
    with pytest.raises(FileExistsError, match="gate.json"):
        pilot.main([*base, "--out-dir", str(tmp_path / "first")], cfg=GATE_CFG)
    assert (tmp_path / "first" / "gate.json").read_bytes() == keep


def test_gate_with_a_run_dir_needs_an_out_dir(tmp_path, classifier_file):
    run, base = scored_run(tmp_path, classifier_file)
    with pytest.raises(ValueError, match="out-dir"):
        pilot.main(base, cfg=GATE_CFG)


def test_gate_with_a_run_dir_refuses_a_run_that_stopped_part_way(tmp_path, classifier_file):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (16, 1, 28, 28)).astype(np.float32)
    y = rng.integers(0, 10, 16)
    cfg = replace(pilot._train_config(1e-3, 6, (0.9,), GATE_CFG, 4), ckpt_every=2)

    def kill(i, loss):
        if i == 2:  # step 2 ends at 3 done, so the checkpoint written after 2 steps is the last one
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train(cfg, x, y, tmp_path / "run", on_step=kill)
    argv = ["gate", "--run", str(tmp_path / "run"), "--ema", "0.9", "--out-dir", str(tmp_path / "out"), "--n", "10",
            "--classifier", str(classifier_file), "--synthetic"]
    with pytest.raises(ValueError, match="step 2 of 6"):
        pilot.main(argv, cfg=GATE_CFG)
    assert not (tmp_path / "out" / "gate.json").exists()


def test_the_gate_without_a_run_dir_still_needs_a_rate(tmp_path, classifier_file):
    argv = ["gate", "--ema", "0.9", "--steps", "2", "--classifier", str(classifier_file), "--out-dir", str(tmp_path), "--synthetic"]
    with pytest.raises(ValueError, match="--lr"):
        pilot.main(argv, cfg=GATE_CFG)

@pytest.mark.parametrize("flag, value", [("--d-model", "32"), ("--n-layer", "2")])
def test_gate_with_a_run_dir_refuses_size_flags(tmp_path, classifier_file, flag, value):
    run, base = scored_run(tmp_path, classifier_file)
    with pytest.raises(ValueError, match="--run"):
        pilot.main([*base, "--out-dir", str(tmp_path / "again"), flag, value], cfg=GATE_CFG)


def test_gate_with_a_run_dir_and_pooling_keeps_the_runs_own_image_size(tmp_path, classifier_file):
    assert run_gate(tmp_path / "pooled", classifier_file, "--pool-2x") == 0
    argv = ["gate", "--run", str(tmp_path / "pooled" / "gate_run"), "--ema", "0.9", "--n", "20", "--sample-steps", "2",
            "--classifier", str(classifier_file), "--synthetic", "--pool-2x", "--out-dir", str(tmp_path / "again")]
    assert pilot.main(argv, cfg=GATE_CFG) == 0
    g = json.loads((tmp_path / "again" / "gate.json").read_text())
    assert (g["image_size"], g["patch"], g["pooled"]) == (14, 2, True)  # the run was trained at 14 by 14, so it is not halved again

@pytest.mark.parametrize("extra, what", [(("--steps", "10"), "steps"), (("--batch-size", "8"), "batch"), (("--emas", "0.5", "0.99"), "EMA")])
def test_a_finished_run_made_with_other_settings_is_refused_not_reused(tmp_path, extra, what):
    run_sweep(tmp_path)
    keep = (tmp_path / "lr_0.001" / "result.json").read_bytes()
    with pytest.raises(ValueError, match=what):
        run_sweep(tmp_path, *extra)
    assert (tmp_path / "lr_0.001" / "result.json").read_bytes() == keep

def test_the_plot_command_takes_a_title_for_the_figure(tmp_path):
    d = tmp_path / "lr_0.001"
    d.mkdir()
    rows = [{"step": i * 10, "loss": 0.5 / (1 + i), "lr": 1e-3, "grad_norm": 1.0, "seconds": i} for i in range(20)]
    (d / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "result.json").write_text(json.dumps({"lr": 1e-3, "steps": 200}))
    assert pilot.plot(tmp_path, tmp_path / "a.png").axes[0].get_title("left") == "Training loss in the pilot runs"
    assert pilot.plot(tmp_path, tmp_path / "b.png", title="Small-model runs").axes[0].get_title("left") == "Small-model runs"
    assert pilot.main(["plot", "--out-dir", str(tmp_path), "--out", str(tmp_path / "c.png"), "--title", "From the command line"]) == 0
