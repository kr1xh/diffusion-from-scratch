"""How many training jobs can share this laptop before each one slows down too much?

`measure` starts `jobs` worker processes that each train the default-size model for a few timed steps on real MNIST
batches, all released together, and reports each worker's seconds per step, the total steps per second, and the lowest
free memory seen. The CLI runs several job counts and names the best one.

    python -m experiments.concurrency --jobs 1 2 3 --steps 20
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.small import SMALL, load_small
from scratchdiff.data import load_mnist, to_unit_range
from scratchdiff.nn import DiTConfig
from scratchdiff.train import TrainConfig, train

WORKER = ["-m", "experiments.concurrency", "--worker"]
CORES = 4
MIN_FREE_MB = 500
WARMUP = 2
DEFAULT_JOB_MB = 1400.0  # peak of one default-size worker on real MNIST, with a little spare
SMALL_JOB_MB = 750.0  # peaks on real MNIST: 665 MB bare worker, 699 MB sweep worker, 530 MB gate scoring job; plus spare


def default_threads(jobs: int) -> int:
    return max(1, CORES // jobs)


def mem_available_mb(path="/proc/meminfo") -> float | None:
    """MemAvailable from a Linux meminfo file in MB (it counts reclaimable cache), or None when the file or line is missing."""
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024  # the file gives kB
    except OSError:
        pass
    return None


def free_ram_mb() -> float:
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong),
                        ("avail_phys", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                        ("avail_page", ctypes.c_ulonglong), ("total_virt", ctypes.c_ulonglong),
                        ("avail_virt", ctypes.c_ulonglong), ("avail_ext", ctypes.c_ulonglong)]
        s = Status(length=ctypes.sizeof(Status))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            raise OSError("GlobalMemoryStatusEx failed")
        return s.avail_phys / 2**20
    available = mem_available_mb()
    return available if available is not None else os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20


def peak_rss_mb() -> float:
    """The most physical memory this process has held, in MB."""
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong), ("peak_ws", ctypes.c_size_t)] + [
                (f"f{i}", ctypes.c_size_t) for i in range(7)]
        c = Counters(cb=ctypes.sizeof(Counters))
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return c.peak_ws / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # kilobytes on Linux


def plan_counts(counts: list[int], free_mb: float, job_mb: float, floor_mb: float = MIN_FREE_MB) -> tuple[list[int], list[int]]:
    """Split the job counts into those that fit in `free_mb` (leaving `floor_mb` free) and those that do not."""
    run = [j for j in counts if free_mb - j * job_mb >= floor_mb]
    return run, [j for j in counts if j not in run]


def _worker(steps: int, cfg: DiTConfig, synthetic: bool, small: bool = False) -> None:
    """One job: load data, say READY, wait for GO, time `steps` steps after the warm-up, print one RESULT line."""
    if synthetic:
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (256, cfg.channels, cfg.image_size, cfg.image_size)).astype(np.float32)
        y = rng.integers(0, cfg.n_classes, 256)
    elif small:
        x, y = load_small(Path("data"))[:2]
    else:
        m = load_mnist(Path("data"))
        x, y = to_unit_range(m.x_train), m.y_train.astype(np.int64)
    total = WARMUP + steps + 1  # the last step only absorbs the final checkpoint write
    tc = TrainConfig(model=cfg, steps=total, ckpt_every=total, log_every=total)
    print("READY", flush=True)
    sys.stdin.readline()
    stamps = []
    with tempfile.TemporaryDirectory() as run_dir:
        train(tc, x, y, Path(run_dir), on_step=lambda i, loss: stamps.append(time.perf_counter()))
    per_step = (stamps[WARMUP + steps - 1] - stamps[WARMUP - 1]) / steps
    print("RESULT " + json.dumps({"seconds_per_step": per_step, "threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                                  "peak_rss_mb": peak_rss_mb()}), flush=True)


def measure(jobs: int, steps: int, cfg: DiTConfig, threads: int | None = None, *, synthetic: bool = False,
            small: bool = False) -> dict:
    if jobs < 1 or steps < 2:
        raise ValueError(f"need at least 1 job and 2 steps, got {jobs} jobs and {steps} steps")
    threads = threads or default_threads(jobs)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)}
    cmd = [sys.executable, *WORKER, "--steps", str(steps), "--cfg", json.dumps(asdict(cfg))] + (["--synthetic"] if synthetic else []) + (
        ["--small"] if small else [])
    low, stop = [free_ram_mb()], threading.Event()

    def sample():
        while not stop.wait(2.0):
            low.append(free_ram_mb())

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    procs = [subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for _ in range(jobs)]
    try:
        for p in procs:
            if not _wait_for(p, "READY"):
                raise RuntimeError(f"worker did not get ready: {_tail(p)}")
        low.append(free_ram_mb())
        for p in procs:
            p.stdin.write("GO\n")
            p.stdin.flush()
        results = []
        for p in procs:
            line = _wait_for(p, "RESULT ")
            if not line or p.wait() != 0:
                raise RuntimeError(f"worker failed: {_tail(p)}")
            results.append(json.loads(line[len("RESULT "):]))
    finally:
        stop.set()
        for p in procs:
            if p.poll() is None:
                p.kill()
    low.append(free_ram_mb())
    each = [r["seconds_per_step"] for r in results]
    return {"jobs": jobs, "threads": threads, "threads_seen": [r["threads"] for r in results], "steps": steps,
            "seconds_per_step_each": each, "steps_per_second_total": sum(1 / s for s in each), "min_free_ram_mb": min(low),
            "peak_rss_mb_each": [r["peak_rss_mb"] for r in results if "peak_rss_mb" in r]}


def _wait_for(p: subprocess.Popen, prefix: str) -> str | None:
    for line in p.stdout:
        if line.startswith(prefix):
            return line.strip()
    return None


def _tail(p: subprocess.Popen) -> str:
    out = (p.stdout.read() or "").strip()[-400:]  # only called after the worker closed its output
    return out or f"exit code {p.wait()}"


def best_jobs(runs: list[dict], min_free_mb: float = MIN_FREE_MB) -> int | None:
    """The job count with the highest total throughput among runs that left enough memory; a tie goes to fewer jobs."""
    ok = [r for r in runs if r["min_free_ram_mb"] >= min_free_mb]
    return max(ok, key=lambda r: (r["steps_per_second_total"], -r["jobs"]))["jobs"] if ok else None


def main(argv=None, *, cfg: DiTConfig | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.concurrency", description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("results/concurrency.json"))
    ap.add_argument("--synthetic", action="store_true", help="random images instead of MNIST (for tests)")
    ap.add_argument("--small", action="store_true", help="measure the 96 wide, 4 block model on rounded 14 by 14 digits")
    ap.add_argument("--job-mb", type=float, help="memory one worker is assumed to need when choosing which counts to try "
                    f"(default {DEFAULT_JOB_MB:.0f}, or {SMALL_JOB_MB:.0f} with --small)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--cfg", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        _worker(args.steps, DiTConfig(**json.loads(args.cfg)), args.synthetic, args.small)
        return 0
    cfg = SMALL if args.small else cfg or DiTConfig()
    job_mb = args.job_mb or (SMALL_JOB_MB if args.small else DEFAULT_JOB_MB)
    before = free_ram_mb()
    to_run, skipped = (list(args.jobs), []) if args.synthetic else plan_counts(args.jobs, before, job_mb)
    runs = [measure(j, args.steps, cfg, synthetic=args.synthetic, small=args.small) for j in to_run]
    best = best_jobs(runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"free_ram_mb_before": before, "runs": runs, "best": best, "min_free_mb": MIN_FREE_MB,
                                    "skipped": skipped, "job_mb_assumed": job_mb}), encoding="utf-8")
    print(f"free RAM before: {before:.0f} MB\njobs threads  s/step each            steps/s total  min free MB")
    for r in runs:
        each = " ".join(f"{s:5.2f}" for s in r["seconds_per_step_each"])
        print(f"{r['jobs']:>4} {r['threads']:>7}  {each:<22} {r['steps_per_second_total']:>13.3f}  {r['min_free_ram_mb']:>11.0f}")
    if skipped:
        print(f"skipped {skipped}: at {job_mb:.0f} MB per job they do not fit in {before:.0f} MB free with {MIN_FREE_MB} MB left over")
    if not runs:
        print("no job count fits in the free memory, close other programs or free memory and run again")
        return 1
    print(f"best jobs: {best}" if best else f"best jobs: none, every run left under {MIN_FREE_MB} MB free")
    return 0


if __name__ == "__main__":
    sys.exit(main())
