"""The pilot: which learning rate and EMA decay to train the longer runs with.

`sweep` trains one default-size model per learning rate, several runs side by side, each with one EMA shadow per decay,
and scores the raw weights and every shadow on held-out test images with a fixed, noise-matched loss.

    python -m experiments.pilot sweep --budget-seconds 4800 --lrs 5e-4 1e-3 2e-3 --emas 0.99 0.995 0.999 --parallel 3
    python -m experiments.pilot plot --out docs/figures/pilot_loss.png

`gate` then trains one fresh model with the chosen settings, draws class-conditional samples and asks the MNIST classifier
whether they read as the requested digit:

    python -m experiments.pilot gate --lr 2e-3 --ema 0.999 --budget-seconds 3600
"""

import argparse
import contextlib
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from experiments import concurrency as cc
from scratchdiff.data import avg_pool_2x, load_mnist, to_unit_range, upsample_2x
from scratchdiff.grid import save_grid
from scratchdiff.nn import DiTConfig
from scratchdiff.predict import model_fn_from
from scratchdiff.process import q_sample
from scratchdiff.sample import generate
from scratchdiff.schedule import Schedule
from scratchdiff.train import TrainConfig, schedule_for, train

WORKER = ["-m", "experiments.pilot", "run"]
GATE_SAMPLE_MIN = 0.80  # share of samples the classifier must read as the requested digit (a planning value)
GATE_CLASSIFIER_MIN = 0.98  # the classifier's own accuracy on real test digits, so its verdicts count
JOB_MB = 1400.0  # peak working set of one sweep worker on real MNIST (1345 MB in a 3-step run), with a little spare
TIE = 1.02  # losses within 2 percent of the best count as tied
COLORS = ["#257de0", "#f47230", "#00b894"]  # dataviz palette slots 1 to 3, validated on white


def steps_for_budget(seconds: float, step_seconds: float, minimum: int = 100) -> int:
    """How many steps fit in `seconds` of wall time at `step_seconds` per step, rounded down, never under `minimum`."""
    if not (math.isfinite(seconds) and seconds > 0 and math.isfinite(step_seconds) and step_seconds > 0):
        raise ValueError(f"seconds and step_seconds must be positive and finite, got {seconds} and {step_seconds}")
    return max(minimum, int(seconds / step_seconds + 1e-9))


def eval_loss(model, s: Schedule, x_test: np.ndarray, y_test: np.ndarray, n: int = 1024, seed: int = 0) -> float:
    """Mean squared error of the predicted noise on the first `n` test images.

    Timesteps are evenly spaced over the schedule, the noise is fixed by `seed` and the labels are the real ones, so the
    number is comparable across models and moves only when the model does. A model that predicts zero scores about 1.
    """
    x, y = np.asarray(x_test), np.asarray(y_test)
    if isinstance(n, bool) or not 1 <= n <= len(x):
        raise ValueError(f"n must lie in [1, {len(x)}], got {n!r}")
    if y.shape != (len(x),):
        raise ValueError(f"need one label per image, got {y.shape} for {len(x)} images")
    x, y = x[:n], y[:n]
    t = np.arange(n) * s.T // n
    noise = np.random.default_rng(seed).standard_normal(x.shape).astype(x.dtype)
    pred = model_fn_from(model)(q_sample(s, x, t, noise), t, y)
    return float(np.mean((pred.astype(np.float64) - noise) ** 2))


def choose(results: list[dict]) -> dict:
    """The result with the lowest loss; within 2 percent of it, the lowest learning rate, then the larger EMA decay."""
    ok = [r for r in results if math.isfinite(r["loss"])]
    if not ok:
        raise ValueError("no finite result to choose from")
    best = min(r["loss"] for r in ok)
    return dict(min((r for r in ok if r["loss"] <= best * TIE), key=lambda r: (r["lr"], -r["ema_decay"])))


def jobs_that_fit(free_mb: float, asked: int, job_mb: float = JOB_MB, floor_mb: float = cc.MIN_FREE_MB) -> int:
    """How many of `asked` jobs can start and still leave `floor_mb` free; 0 when not even one fits."""
    return max(0, min(asked, int((free_mb - floor_mb) // job_mb)))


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


ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def _set_execution_state(flags: int) -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_ulong(flags))


@contextlib.contextmanager
def keep_awake(set_state=None):
    """Ask Windows not to go to sleep from idleness while the block runs. No power setting changes; a lid close still sleeps."""
    set_state = set_state or _set_execution_state
    set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        set_state(ES_CONTINUOUS)


def _train_config(lr: float, steps: int, emas, model_cfg: DiTConfig, batch_size: int) -> TrainConfig:
    return TrainConfig(model=model_cfg, steps=steps, objective="eps", schedule="linear", batch_size=batch_size, lr=lr,
                       warmup=min(100, max(1, steps // 10)), ema_decays=tuple(emas), p_uncond=0.1, seed=0,
                       ckpt_every=min(200, steps), log_every=min(10, steps))


def run_one(lr: float, steps: int, run_dir: Path, emas: tuple[float, ...], model_cfg: DiTConfig, data: tuple,
            batch_size: int = 64) -> dict:
    """Train one run, score the raw weights and each EMA shadow on the test images, and write run_dir/result.json."""
    x_train, y_train, x_test, y_test = data
    cfg = _train_config(lr, steps, emas, model_cfg, batch_size)
    t0 = time.monotonic()
    res = train(cfg, x_train, y_train, Path(run_dir))
    s, n = schedule_for(cfg), min(1024, len(x_test))
    ema_losses = {}
    for decay, ema in res.emas.items():
        with ema.applied(res.model):
            ema_losses[str(decay)] = eval_loss(res.model, s, x_test, y_test, n=n)
    out = {"lr": lr, "steps": steps, "batch_size": batch_size, "raw_loss": eval_loss(res.model, s, x_test, y_test, n=n),
           "ema_losses": ema_losses, "last_train_loss": res.last_loss, "seconds": time.monotonic() - t0, "peak_rss_mb": peak_rss_mb()}
    (Path(run_dir) / "result.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def steps_under_load(budget_seconds: float, jobs: int, cfg: DiTConfig, measure=cc.measure, synthetic: bool = False) -> tuple[int, float]:
    """Steps that fit the budget, from 10 timed steps with `jobs` jobs running together; the slowest job sets the pace."""
    step = max(measure(jobs, 10, cfg, synthetic=synthetic)["seconds_per_step_each"])
    return steps_for_budget(budget_seconds, step), step


def _run_dir(out_dir: Path, lr: float) -> Path:
    return out_dir / f"lr_{lr}"


def _launch(lr: float, steps: int, emas, out_dir: Path, model_cfg: DiTConfig, args, threads: int):
    run_dir = _run_dir(out_dir, lr)
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, *WORKER, "--lr", str(lr), "--steps", str(steps), "--emas", *map(str, emas), "--run-dir", str(run_dir),
           "--cfg", json.dumps(asdict(model_cfg)), "--batch-size", str(args.batch_size), "--data-root", str(args.data_root)]
    cmd += ["--synthetic"] if args.synthetic else []
    env = {**os.environ, "OPENBLAS_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)}
    log = open(run_dir / "worker.log", "w", encoding="utf-8")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True), log


def _tail(run_dir: Path) -> str:
    try:
        return (run_dir / "worker.log").read_text(encoding="utf-8", errors="replace").strip()[-400:]
    except OSError:
        return ""


def sweep(args, model_cfg: DiTConfig) -> int:
    out_dir = Path(args.out_dir)
    lrs, emas = list(args.lrs), list(args.emas)
    free = cc.free_ram_mb()
    jobs = jobs_that_fit(free, min(args.parallel, len(lrs)))
    if jobs == 0:
        raise RuntimeError(f"not enough free memory to start one job: {free:.0f} MB free, {JOB_MB + cc.MIN_FREE_MB:.0f} MB needed")
    started = time.monotonic()
    with keep_awake():
        if args.steps:
            steps, step_seconds = args.steps, None
        else:
            steps, step_seconds = steps_under_load(args.budget_seconds, jobs, model_cfg, synthetic=args.synthetic)
        pending = [lr for lr in lrs if not (_run_dir(out_dir, lr) / "result.json").exists()]
        threads = max(1, cc.CORES // max(1, min(jobs, len(pending))))
        print(f"{len(lrs)} learning rates, {steps} steps each, {jobs} jobs at once with {threads} thread(s) each, "
              f"{free:.0f} MB free, {len(lrs) - len(pending)} already done", flush=True)
        running = {}
        try:
            while pending or running:
                while pending and len(running) < jobs:
                    lr = pending.pop(0)
                    running[lr] = _launch(lr, steps, emas, out_dir, model_cfg, args, threads)
                    print(f"started lr {lr}", flush=True)
                time.sleep(0.5)
                for lr, (proc, log) in list(running.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    log.close()
                    del running[lr]
                    if code != 0:
                        raise RuntimeError(f"worker for lr {lr} failed with exit code {code}: {_tail(_run_dir(out_dir, lr))}")
                    print(f"finished lr {lr}", flush=True)
        finally:
            for proc, log in running.values():
                proc.kill()
                log.close()
    runs = [json.loads((_run_dir(out_dir, lr) / "result.json").read_text(encoding="utf-8")) for lr in lrs]
    results = [{"lr": r["lr"], "ema_decay": float(d), "loss": v} for r in runs for d, v in r["ema_losses"].items()]
    chosen = choose(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sweep.json").write_text(json.dumps({
        "steps": steps, "step_seconds": step_seconds, "budget_seconds": None if args.steps else args.budget_seconds, "jobs": jobs,
        "threads": threads, "free_ram_mb_before": free, "lrs": lrs, "emas": emas, "runs": runs, "results": results, "chosen": chosen,
        "seconds": time.monotonic() - started}), encoding="utf-8")
    print("lr        raw       " + "  ".join(f"ema {d:<7}" for d in emas))
    for r in runs:
        print(f"{r['lr']:<9g} {r['raw_loss']:.5f}   " + "  ".join(f"{r['ema_losses'][str(d)]:.5f}    " for d in emas))
    print(f"chosen: lr {chosen['lr']:g}, ema decay {chosen['ema_decay']:g}, loss {chosen['loss']:.5f}")
    return 0


def load_runs(out_dir: Path) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(learning rate, steps, losses) of every finished run under `out_dir`, lowest learning rate first."""
    runs = []
    for d in Path(out_dir).glob("lr_*"):
        if (d / "result.json").exists() and (d / "log.jsonl").exists():
            lr = json.loads((d / "result.json").read_text(encoding="utf-8"))["lr"]
            rows = [json.loads(line) for line in (d / "log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            runs.append((lr, np.array([r["step"] for r in rows]), np.array([r["loss"] for r in rows])))
    return sorted(runs, key=lambda r: r[0])


def plot(out_dir: Path, out: Path) -> None:
    """Training loss against step for each run in `out_dir`, one line per learning rate, labelled at the line ends."""
    from matplotlib.figure import Figure
    runs = load_runs(out_dir)
    if not runs:
        raise ValueError(f"no finished run found under {out_dir}")
    if len(runs) > len(COLORS):
        raise ValueError(f"the palette has {len(COLORS)} validated colours, got {len(runs)} runs")
    ink, soft = "#191919", "#666666"
    fig = Figure(figsize=(8.8, 4.8), dpi=100, facecolor="white")
    ax = fig.subplots()
    ends, handles = [], []
    for (lr, step, loss), color in zip(runs, COLORS):
        smooth = np.array([loss[max(0, i - 9): i + 1].mean() for i in range(len(loss))])  # trailing mean of up to 10 logged points
        handles.append(ax.plot(step, smooth, color=color, lw=1.5, label=f"learning rate {lr:g}")[0])
        ends.append(smooth[-1])
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    gap, placed = 0.06 * np.log10(hi / lo), {}  # in decades, about 16 pixels
    for i in sorted(range(len(runs)), key=ends.__getitem__):
        end = np.log10(ends[i])
        placed[i] = end if not placed else max(end, max(placed.values()) + gap)  # keep the end labels apart
    last = max(r[1][-1] for r in runs)
    for i, (lr, step, _) in enumerate(runs):
        ax.annotate(f"lr {lr:g}", (step[-1], ends[i]), xytext=(last * 1.03, 10 ** placed[i]), textcoords="data", va="center", color=ink,
                    fontsize=8.5, annotation_clip=False)
    ax.set_xlabel("Training step", color=soft)
    ax.set_ylabel("Training loss (log axis)", color=soft)
    ax.set_title("Training loss in the pilot runs", loc="left", color=ink, fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.tick_params(colors=soft, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.margins(x=0.02)
    fig.legend(handles, [h.get_label() for h in handles], loc="lower left", bbox_to_anchor=(0.06, 0.04), frameon=False, fontsize=8,
               labelcolor=ink, ncol=3)
    fig.text(0.01, 0.01, "One seed per learning rate. Each point is the mean of up to 10 logged single-batch losses.", color=soft,
             fontsize=7.5)
    fig.subplots_adjust(left=0.1, right=0.88, top=0.92, bottom=0.22)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)


def _data(args, cfg: DiTConfig):
    if args.synthetic:
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (64, cfg.channels, cfg.image_size, cfg.image_size)).astype(np.float32)
        y = rng.integers(0, cfg.n_classes, 64)
        return x, y, x, y
    m = load_mnist(args.data_root)
    return to_unit_range(m.x_train), m.y_train.astype(np.int64), to_unit_range(m.x_test), m.y_test.astype(np.int64)


def balanced_labels(n: int, classes: int = 10) -> np.ndarray:
    """n labels that cycle through 0..classes-1, so an n divisible by `classes` gives every class the same count."""
    for name, value in (("n", n), ("classes", classes)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be an integer of at least 1, got {value!r}")
    return np.arange(n) % classes


def gate_decision(sample_accuracy: float, classifier_accuracy: float, classifier_floor: float = GATE_CLASSIFIER_MIN) -> bool:
    """True when the samples read as their class often enough and the classifier is accurate enough for that to count."""
    for name, value in (("sample_accuracy", sample_accuracy), ("classifier_accuracy", classifier_accuracy),
                        ("classifier_floor", classifier_floor)):
        if not 0 <= value <= 1:  # also false for NaN
            raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
    return bool(sample_accuracy >= GATE_SAMPLE_MIN and classifier_accuracy >= classifier_floor)


def _enlarge(images: np.ndarray, factor: int = 3) -> np.ndarray:
    """Repeat each pixel factor by factor times, so a 10 by 10 grid of 28 pixel digits is wide enough to read."""
    return np.repeat(np.repeat(images, factor, axis=2), factor, axis=3)


def gate(args, model_cfg: DiTConfig) -> int:
    out_dir = Path(args.out_dir)
    sizes = {"d_model": args.d_model, "n_layer": args.n_layer}
    model_cfg = replace(model_cfg, **{k: v for k, v in sizes.items() if v is not None})
    if not Path(args.classifier).is_file():
        raise FileNotFoundError(f"no classifier at {args.classifier}: run python -m experiments.mnist_classifier first")
    free = cc.free_ram_mb()
    if jobs_that_fit(free, 1) == 0:
        raise RuntimeError(f"not enough free memory to start one job: {free:.0f} MB free, {JOB_MB + cc.MIN_FREE_MB:.0f} MB needed")
    x_train, y_train, x_test, y_test = _data(args, model_cfg)
    if args.pool_2x:  # train and sample at half size; the classifier gets the samples and digits upsampled back
        x_train, x_test = avg_pool_2x(x_train), avg_pool_2x(x_test)
        model_cfg = replace(model_cfg, image_size=model_cfg.image_size // 2, patch=2)
    with keep_awake():
        if args.steps:
            steps, step_seconds = args.steps, None
        else:
            steps, step_seconds = steps_under_load(args.budget_seconds, 1, model_cfg, synthetic=args.synthetic)
        cfg = _train_config(args.lr, steps, (args.ema,), model_cfg, args.batch_size)
        t0 = time.monotonic()
        res = train(cfg, x_train, y_train, out_dir / "gate_run")
        train_seconds = time.monotonic() - t0
        res.emas[args.ema].copy_to(res.model)
        t1 = time.monotonic()
        images = generate(cfg, res.model, n=args.n, steps=args.sample_steps, guidance=args.guidance, sampler="ddim", eta=0.0, seed=0)
        sample_seconds = time.monotonic() - t1
    from experiments import mnist_classifier as mc  # PyTorch loads only now, after the training has used its memory
    net = mc.load(Path(args.classifier))
    labels = balanced_labels(args.n, model_cfg.n_classes)
    if args.pool_2x:
        x_test, images = upsample_2x(x_test), upsample_2x(images)
    classifier_accuracy = mc.class_accuracy(net, x_test, y_test)
    classifier_floor = min(GATE_CLASSIFIER_MIN, classifier_accuracy) if args.pool_2x else GATE_CLASSIFIER_MIN  # blurred digits may score lower
    sample_accuracy = mc.class_accuracy(net, images, labels)
    per_class = [mc.class_accuracy(net, images[labels == c], labels[labels == c]) if (labels == c).any() else None
                 for c in range(model_cfg.n_classes)]
    decision = gate_decision(sample_accuracy, classifier_accuracy, classifier_floor)
    grid = Path(args.grid) if args.grid else out_dir / "gate_samples.png"
    save_grid(_enlarge(images[:100]), grid, nrow=model_cfg.n_classes)  # a row holds one sample of every class
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate.json").write_text(json.dumps({
        "lr": args.lr, "ema_decay": args.ema, "steps": steps, "step_seconds": step_seconds,
        "d_model": model_cfg.d_model, "n_layer": model_cfg.n_layer, "parameters": sum(p.data.size for p in res.model.parameters()),
        "image_size": model_cfg.image_size, "patch": model_cfg.patch, "pooled": bool(args.pool_2x),
        "budget_seconds": None if args.steps else args.budget_seconds, "batch_size": args.batch_size, "n": args.n,
        "sample_steps": args.sample_steps, "guidance": args.guidance, "sampler": "ddim", "eta": 0.0, "seed": 0,
        "sample_accuracy": sample_accuracy, "per_class_accuracy": per_class, "classifier_accuracy": classifier_accuracy,
        "thresholds": {"sample": GATE_SAMPLE_MIN, "classifier": classifier_floor}, "decision": decision,
        "train_seconds": train_seconds, "sample_seconds": sample_seconds, "last_train_loss": res.last_loss,
        "free_ram_mb_before": free, "peak_rss_mb": peak_rss_mb()}), encoding="utf-8")
    print(f"gate: {sample_accuracy:.3f} of {args.n} samples read as their class (need {GATE_SAMPLE_MIN}), classifier "
          f"{classifier_accuracy:.4f} on real digits (need {classifier_floor:.4f}), {steps} steps in {train_seconds:.0f} s "
          f"-> {'PASSED' if decision else 'FAILED'}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m experiments.pilot", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sw = sub.add_parser("sweep", help="train one run per learning rate and choose a learning rate and EMA decay")
    sw.add_argument("--budget-seconds", type=float, default=4800.0, help="wall time each run should take at the measured pace")
    sw.add_argument("--steps", type=int, help="train this many steps and skip the timing")
    sw.add_argument("--lrs", type=float, nargs="+", default=[5e-4, 1e-3, 2e-3])
    sw.add_argument("--emas", type=float, nargs="+", default=[0.99, 0.995, 0.999])
    sw.add_argument("--parallel", type=int, default=3)
    sw.add_argument("--out-dir", type=Path, default=Path("results/pilot"))
    run = sub.add_parser("run", help=argparse.SUPPRESS)
    run.add_argument("--lr", type=float, required=True)
    run.add_argument("--steps", type=int, required=True)
    run.add_argument("--emas", type=float, nargs="+", required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--cfg", required=True)
    pl = sub.add_parser("plot", help="draw the loss curves of the finished runs")
    pl.add_argument("--out-dir", type=Path, default=Path("results/pilot"))
    pl.add_argument("--out", type=Path, default=Path("docs/figures/pilot_loss.png"))
    ga = sub.add_parser("gate", help="train a fresh model, sample it and ask the classifier if the digits read as their class")
    ga.add_argument("--lr", type=float, required=True)
    ga.add_argument("--ema", type=float, required=True, help="decay of the EMA shadow to sample with")
    ga.add_argument("--budget-seconds", type=float, default=3600.0, help="wall time to train for, at the measured pace")
    ga.add_argument("--steps", type=int, help="train this many steps and skip the timing")
    ga.add_argument("--d-model", type=int, help="model width, instead of the default (the first fallback uses 96)")
    ga.add_argument("--n-layer", type=int, help="number of transformer blocks, instead of the default (the first fallback uses 4)")
    ga.add_argument("--pool-2x", action="store_true", help="train on 2 by 2 average-pooled images with patch 2 (the second fallback)")
    ga.add_argument("--n", type=int, default=1000, help="samples to draw, balanced over the classes (default: 1000)")
    ga.add_argument("--sample-steps", type=int, default=50, help="DDIM steps (default: 50)")
    ga.add_argument("--guidance", type=float, default=2.0, help="classifier-free guidance scale (default: 2)")
    ga.add_argument("--classifier", type=Path, default=Path("results/classifier.pt"))
    ga.add_argument("--out-dir", type=Path, default=Path("results/pilot"))
    ga.add_argument("--grid", type=Path, help="default: <out-dir>/gate_samples.png")
    for p in (sw, run, ga):
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--data-root", type=Path, default=Path("data"))
        p.add_argument("--synthetic", action="store_true", help="random images instead of MNIST (for tests)")
    return ap


def main(argv=None, *, cfg: DiTConfig | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "plot":
        plot(args.out_dir, args.out)
        return 0
    if args.cmd == "run":
        model_cfg = DiTConfig(**json.loads(args.cfg))
        r = run_one(args.lr, args.steps, args.run_dir, tuple(args.emas), model_cfg, _data(args, model_cfg), args.batch_size)
        print(f"lr {r['lr']:g}: {r['steps']} steps in {r['seconds']:.0f} s, raw {r['raw_loss']:.5f}, shadows {r['ema_losses']}", flush=True)
        return 0
    if args.cmd == "gate":
        return gate(args, cfg or DiTConfig())
    return sweep(args, cfg or DiTConfig())


if __name__ == "__main__":
    sys.exit(main())
