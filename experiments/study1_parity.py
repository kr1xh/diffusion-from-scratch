"""Study 1: does training on this engine follow PyTorch?

The same DiT, from identical initial weights, takes identical batches and noise through the same update on both sides:
loss, backward, global gradient clipping, a per-step learning rate, AdamW with decoupled weight decay. The engine side
is the step of `scratchdiff.train.train` written out (a test pins the two together); the torch side is the twin in
`experiments/torch_dit.py`. No EMA and no checkpoints: only the update rule is compared.

The pass rule is fixed before any run: the largest loss gap over the steps is at most 1e-9 in float64 and at most 1e-5
in float32.

    python -m experiments.study1_parity --steps 300 --dtype float64 --out results/study1_float64.json
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from experiments.torch_dit import dit_forward
from scratchdiff.data import load_mnist, to_unit_range
from scratchdiff.losses import mse
from scratchdiff.nn import DiT, DiTConfig
from scratchdiff.train import Streams, TrainConfig, draw_batch, schedule_for
from scratchgpt.optim import AdamW, clip_grad_norm, cosine_lr

RULES = {"float64": 1e-9, "float32": 1e-5}
TORCH_DTYPES = {"float64": torch.float64, "float32": torch.float32}


def passed(result: dict) -> bool:
    """The rule for the result's dtype. A NaN gap compares false, so it never passes."""
    return bool(result["max_loss_gap"] <= RULES[result["dtype"]])


class TorchSide:
    """The PyTorch twin's training state: parameters copied from the engine model, AdamW, one step at a time.

    `scale` > 0 multiplies every weight by 1 + scale * N(0, 1) first (the draws come from `seed`), computed in the
    parameter dtype. With scale at half the epsilon this moves about half of the nonzero weights by one or two rounding
    steps (more down than up) and leaves zero weights unchanged, so a control run starts about a rounding step away.
    """

    def __init__(self, model: DiT, cfg: TrainConfig, td: torch.dtype, opt: AdamW, scale: float = 0.0, seed: int = 1):
        self.cfg, self.td = cfg, td
        self.params = {n: torch.tensor(p.data, dtype=td, requires_grad=True) for n, p in model.named_parameters()}
        self.list = list(self.params.values())
        if scale:
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for p in self.list:
                    p.mul_(1 + scale * torch.randn(p.shape, generator=g, dtype=td))
        self.opt = torch.optim.AdamW(self.list, lr=cfg.lr, betas=(opt.b1, opt.b2), eps=opt.eps, weight_decay=cfg.weight_decay)

    def step(self, batch, lr: float) -> float:
        out = dit_forward(self.params, self.cfg.model, batch.x_t, batch.t, batch.y)
        loss = ((out - torch.as_tensor(batch.target, dtype=self.td)) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.list, self.cfg.clip)
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.opt.step()
        self.opt.zero_grad()
        return float(loss.detach())


def _setup(cfg: TrainConfig, dtype: str, data):
    if dtype not in RULES:
        raise ValueError(f"dtype must be one of {tuple(RULES)}, got {dtype!r}")
    x, y = data if data is not None else _mnist(Path("data"))
    streams = Streams(cfg.seed)
    model = DiT(cfg.model, rng=streams.init)
    if dtype == "float64":
        for p in model.parameters():
            p.data = p.data.astype(np.float64)
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)  # as the trainer builds it
    return x, y, streams, model, opt


def _environment() -> dict:
    return {
        "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
        "blas_threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "numpy": np.__version__, "python": platform.python_version(),
    }


def _max_gap(a: list[float], b: list[float]) -> float:
    gaps = [abs(u - v) for u, v in zip(a, b)]
    return max(gaps) if all(math.isfinite(g) for g in gaps) else math.nan


def run(cfg: TrainConfig, dtype: str, *, data: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Train cfg.steps steps on both sides and compare. `data` is (images, labels); the default is real MNIST."""
    x, y, streams, model, opt = _setup(cfg, dtype, data)
    params = model.parameters()
    twin = TorchSide(model, cfg, TORCH_DTYPES[dtype], opt)
    schedule = schedule_for(cfg)
    loss_engine, loss_torch, sec_engine, sec_torch = [], [], 0.0, 0.0
    for step in range(cfg.steps):
        batch = draw_batch(cfg, schedule, streams, x, y)
        lr = cosine_lr(step, cfg.lr, cfg.warmup, cfg.steps)

        t0 = time.perf_counter()
        loss = mse(model(batch.x_t, batch.t, batch.y), batch.target)
        loss.backward()
        clip_grad_norm(params, cfg.clip)
        opt.lr = lr
        opt.step()
        opt.zero_grad()
        sec_engine += time.perf_counter() - t0
        loss_engine.append(float(loss.data))

        t0 = time.perf_counter()
        loss_torch.append(twin.step(batch, lr))
        sec_torch += time.perf_counter() - t0

    param_gap = max(float(np.abs(p.data - twin.params[n].detach().numpy()).max()) for n, p in model.named_parameters())
    return {
        "dtype": dtype, "steps": cfg.steps, "loss_engine": loss_engine, "loss_torch": loss_torch,
        "max_loss_gap": _max_gap(loss_engine, loss_torch), "param_gap": param_gap,
        "seconds_engine": sec_engine, "seconds_torch": sec_torch, "slowdown": sec_engine / sec_torch,
        "rule": RULES[dtype], **_environment(),
    }


def control(cfg: TrainConfig, dtype: str, *, data=None, scale: float | None = None, seeds: tuple[int, ...] = (1,)) -> dict:
    """Train the PyTorch twin on the same batches from its own weights and from copies nudged by a rounding step.

    The gaps between the base run and each copy show how far PyTorch drifts from rounding alone, the yardstick for the
    engine-against-PyTorch gap. `scale` is the relative nudge, default half the dtype's epsilon; each seed nudges a
    different set of weights.
    """
    x, y, streams, model, opt = _setup(cfg, dtype, data)
    td = TORCH_DTYPES[dtype]
    scale = torch.finfo(td).eps / 2 if scale is None else scale
    base = TorchSide(model, cfg, td, opt)
    copies = [TorchSide(model, cfg, td, opt, scale, seed) for seed in seeds]
    schedule, loss_base, loss_perturbed = schedule_for(cfg), [], [[] for _ in seeds]
    for step in range(cfg.steps):
        batch = draw_batch(cfg, schedule, streams, x, y)
        lr = cosine_lr(step, cfg.lr, cfg.warmup, cfg.steps)
        loss_base.append(base.step(batch, lr))
        for copy, losses in zip(copies, loss_perturbed):
            losses.append(copy.step(batch, lr))
    return {"dtype": dtype, "steps": cfg.steps, "loss_base": loss_base, "loss_perturbed": loss_perturbed,
            "max_loss_gaps": [_max_gap(loss_base, losses) for losses in loss_perturbed], "perturbation": scale,
            "seeds": list(seeds), **_environment()}


COLORS = {"float32": "#257de0", "float64": "#f47230", "control": "#00b894"}  # dataviz palette slots 1 to 3, validated on white
ZERO_AT = 1e-17  # an exact 0 cannot sit on a log axis


def plot(results: dict[str, dict], out: Path, control: dict | None = None) -> None:
    """Loss gap per step for each saved run on a log axis, the pass rules as dashed lines, the control as a third line."""
    if not results:
        raise ValueError("plot needs at least one result")
    fig = Figure(figsize=(8.8, 4.8), dpi=100, facecolor="white")
    ax = fig.subplots()
    ink, soft = "#191919", "#666666"
    series = [(d, f"Engine vs PyTorch, {d}", [np.abs(np.asarray(r["loss_engine"]) - np.asarray(r["loss_torch"]))], COLORS[d], r["rule"])
              for d, r in results.items()]
    if control:
        gaps = [np.abs(np.asarray(control["loss_base"]) - np.asarray(c)) for c in control["loss_perturbed"]]
        series.append(("control", "PyTorch vs itself, weights nudged by one rounding step", gaps, COLORS["control"], None))
    handles, ends, rules = [], [], []
    for _, label, gaps, color, rule in series:
        for k, gap in enumerate(gaps):  # a control with several nudges draws one line per nudge
            line = ax.plot(np.arange(len(gap)), np.maximum(gap, ZERO_AT), color=color, lw=1.5 if k == 0 else 1, label=label if k == 0 else None)[0]
            handles += [line] if k == 0 else []
        ends.append(np.log10(max(np.median([g[-1] for g in gaps]), ZERO_AT)))
        if rule:
            ax.axhline(rule, color=color, lw=1, ls=(0, (5, 4)), alpha=0.7)
            rules.append(f"{rule:.0e} ({series[len(rules)][0]})")
    handles.append(ax.plot([], [], color=soft, lw=1, ls=(0, (5, 4)), label="Pass rule fixed in advance: " + ", ".join(rules))[0])
    placed = {}  # keep the end labels 0.8 of a decade apart, about 16 pixels
    for i in sorted(range(len(series)), key=ends.__getitem__):
        placed[i] = ends[i] if not placed else max(ends[i], max(placed.values()) + 0.8)
    for i, (short, _, gaps, _, _) in enumerate(series):
        peaks = sorted(g.max() for g in gaps)
        text = f"{short}  max {peaks[0]:.1e}" + (f" to {peaks[-1]:.1e}" if len(peaks) > 1 else "")
        ax.annotate(text, (len(gaps[0]) - 1, 10 ** ends[i]), xytext=(len(gaps[0]) * 1.03, 10 ** placed[i]),
                    textcoords="data", va="center", color=ink, fontsize=8.5, annotation_clip=False)
    ax.set_yscale("log")
    ax.set_xlabel("Training step", color=soft)
    ax.set_ylabel("Absolute loss gap", color=soft)
    ax.set_title("Loss gap per training step", loc="left", color=ink, fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.tick_params(colors=soft, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.margins(x=0.02)
    fig.legend(handles, [h.get_label() for h in handles], loc="lower left", bbox_to_anchor=(0.06, 0.04), frameon=False, fontsize=8,
               labelcolor=ink, ncol=1)
    fig.text(0.01, 0.01, f"Log axis. A gap of exactly 0 is drawn at {ZERO_AT:.0e}.", color=soft, fontsize=7.5)
    fig.subplots_adjust(left=0.1, right=0.72, top=0.92, bottom=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)


def _mnist(root: Path) -> tuple[np.ndarray, np.ndarray]:
    m = load_mnist(root)
    return to_unit_range(m.x_train), m.y_train.astype(np.int64)


def main(argv=None, *, cfg: TrainConfig | None = None, data=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.study1_parity", description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--dtype", choices=sorted(RULES), default="float32")
    ap.add_argument("--out", type=Path, help="default: results/study1_<dtype>.json")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--control", action="store_true", help="train the PyTorch twin from its own weights and from nudged copies")
    ap.add_argument("--nudges", type=int, default=3, help="how many nudged copies the control trains (default: 3)")
    ap.add_argument("--plot", type=Path, help="draw the figure from saved results instead of running")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args(argv)

    def saved(name):
        p = args.results_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    if args.plot:
        runs = {d: r for d in ("float32", "float64") if (r := saved(f"study1_{d}.json"))}
        plot(runs, args.plot, control=saved("study1_control_float32.json"))
        return 0
    cfg = replace(cfg, steps=args.steps) if cfg is not None else TrainConfig(model=DiTConfig(), steps=args.steps)
    data = data if data is not None else _mnist(args.data_root)
    if args.control:
        result = control(cfg, args.dtype, data=data, seeds=tuple(range(1, args.nudges + 1)))
        out = args.out or Path("results") / f"study1_control_{args.dtype}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result), encoding="utf-8")
        gaps = ", ".join(f"{g:.3e}" for g in result["max_loss_gaps"])
        print(f"{args.dtype} control: PyTorch against {args.nudges} nudged copies of itself (relative nudge "
              f"{result['perturbation']:.1e}), {result['steps']} steps, max loss gaps {gaps}")
        return 0
    result = run(cfg, args.dtype, data=data)
    out = args.out or Path("results") / f"study1_{args.dtype}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result), encoding="utf-8")
    ok = passed(result)
    print(
        f"{args.dtype}: {result['steps']} steps, max loss gap {result['max_loss_gap']:.3e} (rule {result['rule']:.0e}), "
        f"param gap {result['param_gap']:.3e}, engine {result['seconds_engine']:.1f} s, torch {result['seconds_torch']:.1f} s, "
        f"slowdown {result['slowdown']:.2f}x -> {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
