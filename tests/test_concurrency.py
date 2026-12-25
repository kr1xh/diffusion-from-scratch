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


def test_the_command_writes_a_table_and_the_json(tmp_path, capsys):
    out = tmp_path / "c.json"
    rc = cc.main(["--jobs", "1", "2", "--steps", "2", "--out", str(out), "--synthetic"], cfg=TINY)
    assert rc == 0
    saved = json.loads(out.read_text())
    assert [r["jobs"] for r in saved["runs"]] == [1, 2] and saved["best"] in (1, 2, None)
    assert "best" in capsys.readouterr().out.lower()


def test_the_command_says_so_when_no_run_leaves_enough_ram(tmp_path, monkeypatch, capsys):
    low = {"jobs": 1, "threads": 4, "seconds_per_step_each": [1.0], "steps_per_second_total": 1.0, "min_free_ram_mb": 100.0}
    monkeypatch.setattr(cc, "measure", lambda *a, **k: low)
    out = tmp_path / "c.json"
    assert cc.main(["--jobs", "1", "--out", str(out), "--synthetic"], cfg=TINY) == 0
    assert json.loads(out.read_text())["best"] is None and "every run left under 500 MB" in capsys.readouterr().out
