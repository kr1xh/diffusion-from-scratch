import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments import concurrency as cc
from experiments import pilot
from scratchdiff.nn import DiT, DiTConfig
from scratchdiff.schedule import linear_betas, make_schedule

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

