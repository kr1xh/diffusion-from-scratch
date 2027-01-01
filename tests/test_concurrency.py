import io
import json
import sys
import types

import pytest

from experiments import concurrency as cc
from scratchdiff.nn import DiTConfig

TINY = DiTConfig(image_size=8, patch=4, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=3)


def run(jobs, ram, total):
    return {"jobs": jobs, "min_free_ram_mb": ram, "steps_per_second_total": total}


def test_measure_returns_throughput_for_two_tiny_jobs():
    r = cc.measure(2, 2, TINY, synthetic=True)
    assert {"jobs", "threads", "seconds_per_step_each", "steps_per_second_total", "min_free_ram_mb"} <= set(r)
    assert r["jobs"] == 2 and len(r["seconds_per_step_each"]) == 2
    assert r["steps_per_second_total"] > 0 and r["min_free_ram_mb"] > 0
    assert r["steps_per_second_total"] == pytest.approx(sum(1 / s for s in r["seconds_per_step_each"]))


def test_threads_default_to_the_cores_shared_between_jobs():
    assert cc.default_threads(1) == 4 and cc.default_threads(2) == 2 and cc.default_threads(3) == 1 and cc.default_threads(9) == 1


def test_the_thread_count_reaches_the_workers():
    r = cc.measure(1, 2, TINY, threads=3, synthetic=True)
    assert r["threads"] == 3 and r["threads_seen"] == ["3"]  # what each worker read from its own environment


@pytest.mark.parametrize("jobs,steps", [(0, 2), (2, 1), (-1, 5)])
def test_nonsense_sizes_are_refused(jobs, steps):
    with pytest.raises(ValueError):
        cc.measure(jobs, steps, TINY, synthetic=True)


def test_a_worker_that_crashes_is_reported(monkeypatch):
    monkeypatch.setattr(cc, "WORKER", ["-c", "import sys; sys.exit(3)"])
    with pytest.raises(RuntimeError, match="worker"):
        cc.measure(1, 2, TINY, synthetic=True)


def test_best_is_the_highest_throughput():
    assert cc.best_jobs([run(1, 900, 1.0), run(2, 800, 1.6), run(3, 700, 1.4)]) == 2


def test_best_skips_runs_that_leave_too_little_ram():
    assert cc.best_jobs([run(1, 900, 1.0), run(2, 800, 1.6), run(3, 499, 2.5)]) == 2
    assert cc.best_jobs([run(1, 900, 1.0), run(2, 500, 1.6), run(3, 499, 2.5)]) == 2  # exactly 500 is enough


def test_a_tie_goes_to_fewer_jobs():
    assert cc.best_jobs([run(2, 800, 1.5), run(1, 900, 1.5)]) == 1


def test_best_is_none_when_nothing_leaves_enough_ram():
    assert cc.best_jobs([run(1, 100, 1.0)]) is None


def test_a_worker_that_dies_after_ready_is_reported(monkeypatch):
    monkeypatch.setattr(cc, "WORKER", ["-c", "import sys; print('READY', flush=True); sys.stdin.readline(); sys.exit(3)"])
    with pytest.raises(RuntimeError, match="worker failed"):
        cc.measure(1, 2, TINY, synthetic=True)


def test_the_lowest_free_memory_seen_is_reported(monkeypatch):
    seen = []

    def falling():
        seen.append(1000.0 - 10 * len(seen))
        return seen[-1]

    monkeypatch.setattr(cc, "free_ram_mb", falling)
    r = cc.measure(1, 2, TINY, synthetic=True)
    assert len(set(seen)) > 2 and r["min_free_ram_mb"] == min(seen)


def test_a_worker_that_ends_without_a_result_is_reported(monkeypatch):
    monkeypatch.setattr(cc, "WORKER", ["-c", "import sys; print('READY', flush=True); sys.stdin.readline()"])
    with pytest.raises(RuntimeError, match="worker failed"):
        cc.measure(1, 2, TINY, synthetic=True)


def test_workers_are_released_only_when_every_worker_is_ready(monkeypatch, tmp_path):
    code = (
        "import os, sys, time\n"
        "d = os.environ['RANKDIR']\n"
        "rank = 0\n"
        "while True:\n"
        "    try:\n"
        "        os.close(os.open(os.path.join(d, 'r%d' % rank), os.O_CREAT | os.O_EXCL)); break\n"
        "    except FileExistsError:\n"
        "        rank += 1\n"
        "time.sleep(0.6 * rank)\n"  # later workers get ready later
        "ready = time.time()\n"
        "print('READY', flush=True)\n"
        "sys.stdin.readline()\n"
        "open(os.path.join(d, 't%d' % rank), 'w').write('%r %r' % (ready, time.time()))\n"
        "print('RESULT {\"seconds_per_step\": 1.0, \"threads\": null}', flush=True)\n"
    )
    monkeypatch.setattr(cc, "WORKER", ["-c", code])
    monkeypatch.setenv("RANKDIR", str(tmp_path))
    cc.measure(3, 2, TINY, synthetic=True)
    stamps = [tuple(float(v) for v in (tmp_path / f"t{i}").read_text().split()) for i in range(3)]
    assert min(go for _, go in stamps) >= max(ready for ready, _ in stamps)


def test_the_worker_times_the_steps_after_the_warm_up_and_leaves_out_the_checkpoint(monkeypatch, capsys):
    now = [0.0]
    stdin = io.StringIO("GO\n")

    def fake_train(tc, x, y, run_dir, on_step):
        assert stdin.read() == ""  # the go signal was read before any step ran
        for i in range(tc.steps):
            now[0] += 50.0 if i == tc.steps - 1 else 7.0 if i < 2 else 1.0  # warm-up steps are slow, the last one writes the checkpoint
            on_step(i, 0.0)

    monkeypatch.setattr(cc, "train", fake_train)
    monkeypatch.setattr(cc, "time", types.SimpleNamespace(perf_counter=lambda: now[0]))
    monkeypatch.setattr(sys, "stdin", stdin)
    cc._worker(5, TINY, synthetic=True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "READY" and json.loads(lines[1].removeprefix("RESULT "))["seconds_per_step"] == 1.0


def test_free_ram_reads_a_plausible_number_of_megabytes():
    assert 50 < cc.free_ram_mb() < 1_000_000  # a kilobyte or byte count would fall outside


def test_mem_available_reads_the_kernel_estimate_in_megabytes(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       16777216 kB\nMemFree:         1048576 kB\nMemAvailable:    2097152 kB\n", encoding="utf-8")
    assert cc.mem_available_mb(f) == 2048.0  # reclaimable cache counts, unlike MemFree


def test_mem_available_is_none_without_the_file_or_the_line(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       16777216 kB\n", encoding="utf-8")
    assert cc.mem_available_mb(f) is None and cc.mem_available_mb(tmp_path / "absent") is None


def test_the_command_writes_a_table_and_the_json(tmp_path, capsys):
    out = tmp_path / "c.json"
    rc = cc.main(["--jobs", "1", "2", "--steps", "2", "--out", str(out), "--synthetic"], cfg=TINY)
    assert rc == 0
    saved = json.loads(out.read_text())
    assert [r["jobs"] for r in saved["runs"]] == [1, 2] and saved["best"] in (1, 2, None)
    assert "best" in capsys.readouterr().out.lower()


def test_counts_that_do_not_fit_are_skipped():
    assert cc.plan_counts([1, 2, 3], free_mb=2000, job_mb=1400) == ([1], [2, 3])
    assert cc.plan_counts([1, 2, 3], free_mb=2000, job_mb=700) == ([1, 2], [3])
    assert cc.plan_counts([1, 2], free_mb=300, job_mb=100) == ([], [1, 2])  # 300 - 100 leaves 200, under the 500 floor


def _fake_run(jobs):
    return {"jobs": jobs, "threads": 4, "seconds_per_step_each": [1.0] * jobs, "steps_per_second_total": float(jobs),
            "min_free_ram_mb": 900.0, "peak_rss_mb_each": [400.0] * jobs}


def test_small_flag_runs_the_small_model_and_names_the_skipped_counts(tmp_path, monkeypatch, capsys):
    seen = []

    def fake_measure(jobs, steps, cfg, threads=None, *, synthetic=False, small=False):
        seen.append((jobs, cfg.image_size, cfg.d_model, small))
        return _fake_run(jobs)

    monkeypatch.setattr(cc, "measure", fake_measure)
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 2000.0)
    out = tmp_path / "c.json"
    assert cc.main(["--small", "--jobs", "1", "2", "3", "--out", str(out)]) == 0
    assert seen == [(1, 14, 96, True), (2, 14, 96, True)]
    saved = json.loads(out.read_text())
    assert saved["skipped"] == [3] and saved["job_mb_assumed"] == cc.SMALL_JOB_MB and saved["best"] == 2
    assert "skipped" in capsys.readouterr().out


def test_the_command_fails_and_says_so_when_not_even_one_job_fits(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cc, "measure", lambda *a, **k: pytest.fail("nothing should run"))
    monkeypatch.setattr(cc, "free_ram_mb", lambda: 600.0)
    out = tmp_path / "c.json"
    assert cc.main(["--small", "--jobs", "1", "2", "--out", str(out)]) == 1
    saved = json.loads(out.read_text())
    assert saved["runs"] == [] and saved["skipped"] == [1, 2] and saved["best"] is None
    assert "no job count fits" in capsys.readouterr().out


def test_the_small_worker_trains_on_the_pooled_digits(monkeypatch, capsys):
    import numpy as np
    from experiments.small import SMALL
    seen = {}

    def fake_load_small(root, *, synthetic=False):
        x = np.zeros((10, 1, 14, 14), np.float32)
        return x, np.zeros(10, np.int64), x, np.zeros(10, np.int64)

    def fake_train(tc, x, y, run_dir, on_step):
        seen["shape"] = x.shape
        for i in range(tc.steps):
            on_step(i, 0.0)

    monkeypatch.setattr(cc, "load_small", fake_load_small)
    monkeypatch.setattr(cc, "train", fake_train)
    monkeypatch.setattr(sys, "stdin", io.StringIO("GO\n"))
    cc._worker(2, SMALL, synthetic=False, small=True)
    assert seen["shape"] == (10, 1, 14, 14)
    assert json.loads(capsys.readouterr().out.splitlines()[1].removeprefix("RESULT "))["peak_rss_mb"] > 0


def test_a_real_small_job_reports_its_peak_memory():
    from experiments.small import SMALL
    r = cc.measure(1, 2, SMALL, synthetic=True, small=True)
    assert len(r["peak_rss_mb_each"]) == 1 and r["peak_rss_mb_each"][0] > 0


def test_the_command_says_so_when_no_run_leaves_enough_ram(tmp_path, monkeypatch, capsys):
    low = {"jobs": 1, "threads": 4, "seconds_per_step_each": [1.0], "steps_per_second_total": 1.0, "min_free_ram_mb": 100.0}
    monkeypatch.setattr(cc, "measure", lambda *a, **k: low)
    out = tmp_path / "c.json"
    assert cc.main(["--jobs", "1", "--out", str(out), "--synthetic"], cfg=TINY) == 0
    assert json.loads(out.read_text())["best"] is None and "every run left under 500 MB" in capsys.readouterr().out

def test_the_small_job_size_covers_the_measured_peaks_with_spare():
    worker_peak, gate_peak = 699.0, 530.0  # a 300-step small sweep worker and the 1000-sample gate job, real MNIST (REPORT)
    assert cc.SMALL_JOB_MB >= 1.05 * max(worker_peak, gate_peak)
