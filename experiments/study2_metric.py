"""Study 2: is FID-M, scored with the small classifier, a usable yardstick?

Real training digits are scored against the fixed test-digit reference, clean and under increasing blur, noise and
masking. The decision rules were fixed in the issue before the run; `decide` applies them to the numbers.

    python -m experiments.study2_metric --out results/study2.json
    python -m experiments.study2_metric --out results/study2.json --plot docs/figures/study2_metric.png
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from experiments import concurrency as cc
from experiments.metrics import _check14, _check_n, class_balanced, features, make_data, real_floor
from experiments.mnist_classifier import FLOOR as ACCURACY_FLOOR
from experiments.mnist_classifier import class_accuracy, load
from experiments.small import load_small, to_classifier_input
from scratchdiff.evaluate import fid_m

KINDS = ("blur", "noise", "mask")
LEVELS = {"blur": (0, 1, 2, 3, 4), "noise": (0.0, 0.05, 0.1, 0.2, 0.4, 0.8), "mask": (0.0, 0.05, 0.1, 0.2, 0.4, 0.6)}
# blur: box radius in pixels, noise: Gaussian sigma on the [-1, 1] scale, mask: fraction of pixels set to -1


def _box_blur(x: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), (radius, radius), (radius, radius)), mode="edge")
    total = np.zeros(x.shape)
    for i in range(2 * radius + 1):
        for j in range(2 * radius + 1):
            total += padded[:, :, i:i + x.shape[2], j:j + x.shape[3]]
    return (total / (2 * radius + 1) ** 2).astype(x.dtype)


def corrupt(x14: np.ndarray, kind: str, level: int, seed: int) -> np.ndarray:
    """Damage (N, 1, 14, 14) digits in [-1, 1] by `kind` at the index `level` of LEVELS[kind]. Level 0 is a copy."""
    x = _check14(x14, "x14")
    if kind not in LEVELS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or not 0 <= level < len(LEVELS[kind]):
        raise ValueError(f"level for {kind} must be an index 0 to {len(LEVELS[kind]) - 1}, got {level!r}")
    amount = LEVELS[kind][level]
    if level == 0:
        return x.copy()
    if kind == "blur":
        return _box_blur(x, amount)
    rng = np.random.default_rng(seed)
    if kind == "noise":
        return np.clip(x + rng.normal(0.0, amount, x.shape), -1.0, 1.0).astype(x.dtype)
    flat = x.reshape(len(x), -1).copy()
    pick = np.argsort(rng.random(flat.shape), axis=1)[:, :int(round(amount * flat.shape[1]))]
    np.put_along_axis(flat, pick, -1.0, axis=1)
    return flat.reshape(x.shape)


def run(net, data, x_test14, y_test, *, n: int = 3000, floor_ns=(500, 1000, 3000), seeds=(0, 1, 2, 3, 4)) -> dict:
    """FID-M of `n` class-matched training digits per seed at every kind and level, and the floor at each of `floor_ns`."""
    if n not in floor_ns:
        raise ValueError(f"n = {n} must be in floor_ns {tuple(floor_ns)}, because rules b and c read the floor at n")
    _check_n(n)
    ref = features(net, to_classifier_input(data.ref14))
    fid = {k: [[0.0] * len(seeds) for _ in LEVELS[k]] for k in KINDS}
    for j, seed in enumerate(seeds):
        x, _ = class_balanced(data.train14, data.y_train, n // 10, seed)
        for kind in KINDS:
            for level in range(len(LEVELS[kind])):
                feats = features(net, to_classifier_input(corrupt(x, kind, level, seed)))
                fid[kind][level][j] = float(fid_m(ref, feats))
    floors = {str(m): [real_floor(net, data.train14, data.y_train, data.ref14, m, s) for s in seeds] for m in floor_ns}
    accuracy = float(class_accuracy(net, to_classifier_input(x_test14), y_test))
    return {"n": n, "seeds": list(seeds), "levels": {k: list(v) for k, v in LEVELS.items()}, "fid": fid, "floors": floors,
            "test_accuracy": accuracy}


def decide(result: dict) -> dict:
    """The four rules from the issue, applied to the numbers of `run`."""
    fid = {k: np.asarray(result["fid"][k], dtype=float) for k in KINDS}  # (levels, draws)
    floors = np.asarray(result["floors"][str(result["n"])], dtype=float)
    floor_mean, spread = float(floors.mean()), float(floors.max() - floors.min())
    mean = {k: v.mean(axis=1) for k, v in fid.items()}
    a = {k: bool((np.diff(m) > 0).all()) for k, m in mean.items()}
    b = {k: bool(floor_mean < m[1] / 2) for k, m in mean.items()}
    c = {k: bool(spread < (m[1] - m[0]) / 2) for k, m in mean.items()}
    d = bool(result["test_accuracy"] >= ACCURACY_FLOOR)
    passed = {"a": all(a.values()), "b": all(b.values()), "c": all(c.values()), "d": d}
    return {"a": a, "b": b, "c": c, "d": d, "passed": passed, "usable": all(passed.values()), "floor_mean": floor_mean,
            "floor_spread": spread, "mean_fid": {k: [float(v) for v in m] for k, m in mean.items()},
            "draws_monotone": {k: int((np.diff(v, axis=0) > 0).all(axis=0).sum()) for k, v in fid.items()}}


COLORS = {"blur": "#257de0", "noise": "#f47230", "mask": "#00b894"}  # dataviz palette slots 1 to 3, validated on white
MARKERS = {"blur": "o", "noise": "s", "mask": "^"}
UNITS = {"blur": "Box radius in pixels", "noise": "Sigma on the [-1, 1] scale", "mask": "Fraction of pixels set to -1"}


def plot(result: dict, out: Path) -> None:
    """One panel per corruption on a shared log axis: FID-M of each draw (small marks), their mean (line), the floor behind."""
    d = decide(result)
    floors = np.asarray(result["floors"][str(result["n"])])
    ink, soft = "#191919", "#666666"
    fig = Figure(figsize=(8.8, 4.4), dpi=100, facecolor="white")
    axes = fig.subplots(1, len(KINDS), sharey=True)
    for ax, kind in zip(axes, KINDS):
        draws = np.asarray(result["fid"][kind])  # (levels, draws)
        mean = d["mean_fid"][kind]
        x = np.arange(len(mean))
        ax.axhspan(floors.min(), floors.max(), color="#d9d9d9", lw=0)
        ax.axhline(d["floor_mean"], color=soft, lw=1, ls=(0, (5, 4)))
        ax.plot(np.repeat(x, draws.shape[1]), draws.ravel(), ls="", marker=MARKERS[kind], ms=3, color=COLORS[kind], alpha=0.45)
        ax.plot(x, mean, color=COLORS[kind], lw=1.8, marker=MARKERS[kind], ms=5.5)
        for i in (1, len(mean) - 1):  # the first damaged level and the last one carry their values
            ax.annotate(f"{mean[i]:.0f}" if mean[i] >= 100 else f"{mean[i]:.1f}", (i, mean[i]), xytext=(0, 7), textcoords="offset points", ha="center", color=ink, fontsize=8.5)
        ax.text(len(mean) - 1, d["floor_mean"] * 0.8, f"floor {d['floor_mean']:.1f}", ha="right", va="top", color=soft, fontsize=8)
        ax.set_xticks(x, [f"{v:g}" for v in LEVELS[kind]])
        ax.set_xlim(-0.4, len(mean) - 0.6)
        ax.set_xlabel(UNITS[kind], color=soft, fontsize=8.5)
        ax.set_title(kind.capitalize(), loc="left", color=ink, fontsize=11)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.tick_params(colors=soft, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
    axes[0].set_yscale("log")
    axes[0].set_ylim(4, 9000)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("FID-M (log scale)", color=soft, fontsize=9)
    handles = [Line2D([], [], color=soft, lw=1.8, marker="o", ms=5.5), Line2D([], [], color=soft, ls="", marker="o", ms=3, alpha=0.6),
               Patch(facecolor="#d9d9d9"), Line2D([], [], color=soft, lw=1, ls=(0, (5, 4)))]
    labels = ["Mean of five draws", "One draw", "Range of the five real-versus-real floors", "Mean floor"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=4, frameon=False, fontsize=8, labelcolor=ink)
    n = result["n"]
    fig.text(0.01, 0.015, f"Each of the {len(result['seeds'])} draws is {n} real training digits, scored against a fixed set of test digits. A draw keeps its noise and masks\n"
             "across levels, so the curves are smoother than independent corruptions would be. Level 0 is the unchanged draw.",
             color=soft, fontsize=7.5, va="bottom")
    fig.suptitle("FID-M of real digits under growing damage", x=0.01, ha="left", color=ink, fontsize=12)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.27, wspace=0.08)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.split(","))


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m experiments.study2_metric", description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("results/study2.json"))
    ap.add_argument("--force", action="store_true", help="overwrite an existing result")
    ap.add_argument("--plot", type=Path, help="write the figure from the result at --out and exit")
    ap.add_argument("--n", type=int, default=3000, help="images per draw (default: 3000)")
    ap.add_argument("--floor-ns", type=_ints, default=(500, 1000, 3000), help="floor sizes, comma separated, must include --n")
    ap.add_argument("--seeds", type=_ints, default=(0, 1, 2, 3, 4), help="one draw and one corruption stream per seed")
    ap.add_argument("--ref-per-class", type=int, default=300, help="test digits of each class in the FID reference")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--classifier", type=Path, default=Path("results/classifier_small.pt"))
    return ap


def main(argv=None, *, data=None, net=None) -> int:
    args = _parser().parse_args(argv)
    if args.plot:
        if not args.out.exists():
            print(f"{args.out} not found, run the study first", file=sys.stderr)
            return 1
        plot(json.loads(args.out.read_text(encoding="utf-8")), args.plot)
        return 0
    if args.out.exists() and not args.force:
        print(f"{args.out} exists, pass --force to overwrite it", file=sys.stderr)
        return 1
    start = time.monotonic()
    x_train, y_train, x_test, y_test = data if data is not None else load_small(args.data_root)
    net = net if net is not None else load(args.classifier)
    scoring = make_data(x_train, y_train, x_test, y_test, args.ref_per_class)
    result = run(net, scoring, x_test, y_test, n=args.n, floor_ns=args.floor_ns, seeds=args.seeds)
    result["decision"] = decide(result)
    result["seconds"] = round(time.monotonic() - start, 1)
    result["peak_rss_mb"] = round(cc.peak_rss_mb())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    d = result["decision"]
    for kind in KINDS:
        print(f"{kind:5s} mean FID-M by level: " + " ".join(f"{v:7.2f}" for v in d["mean_fid"][kind]))
    print(f"floor at n = {args.n}: mean {d['floor_mean']:.2f}, spread {d['floor_spread']:.2f}; accuracy {result['test_accuracy']:.4f}")
    print("rules " + " ".join(f"{r}={'pass' if ok else 'FAIL'}" for r, ok in d["passed"].items()) + f" -> usable: {d['usable']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
