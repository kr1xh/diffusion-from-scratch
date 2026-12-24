"""Draw images from a trained run: python -m scratchdiff.sample --run runs/pilot --n 20 --out grid.png

The labels cycle through the classes, so each row of the picture holds one image of every class.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from scratchdiff.grid import save_grid
from scratchdiff.guidance import guided
from scratchdiff.predict import model_fn_from
from scratchdiff.samplers import _check_steps, sample_ancestral, sample_ddim, sample_euler, sample_midpoint
from scratchdiff.train import TrainConfig, load_run, schedule_for

SAMPLERS = {"eps": ("ddim", "ancestral"), "flow": ("euler", "midpoint")}


def generate(cfg: TrainConfig, model, *, n: int, steps: int, guidance: float, sampler: str, eta: float,
             seed: int) -> np.ndarray:
    """n float32 images (n, C, H, W). `guidance` is the scale of classifier-free guidance, 1 for none."""
    if sampler not in SAMPLERS[cfg.objective]:
        raise ValueError(f"sampler {sampler!r} does not fit a {cfg.objective} run, use one of {SAMPLERS[cfg.objective]}")
    _check_steps(steps)  # ancestral ignores it, but a bad value is still a mistake
    if not 0 <= eta <= 1:  # also false for NaN; only ddim uses it
        raise ValueError(f"eta must lie in [0, 1], got {eta}")
    m = cfg.model
    fn = guided(model_fn_from(model), guidance, m.n_classes)  # checks the scale
    if guidance != 1 and cfg.p_uncond == 0:
        raise ValueError("guidance needs a run trained with label dropout: its null label was never trained, "
                         "use guidance 1")
    y = np.arange(n) % m.n_classes
    shape = (n, m.channels, m.image_size, m.image_size)
    rng = np.random.default_rng(seed)
    if sampler == "ddim":
        return sample_ddim(fn, schedule_for(cfg), shape, y, steps, eta, rng)
    if sampler == "ancestral":
        return sample_ancestral(fn, schedule_for(cfg), shape, y, rng)  # always all 1000 steps
    return (sample_euler if sampler == "euler" else sample_midpoint)(fn, shape, y, steps, rng)


def decay(text: str) -> float | None:
    return None if text == "none" else float(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scratchdiff.sample", description="Sample a grid of images from a run.")
    parser.add_argument("--run", required=True, help="run folder holding ckpt.npz")
    parser.add_argument("--n", type=int, default=20, help="number of images (default: 20)")
    parser.add_argument("--steps", type=int, default=50, help="sampling steps; ancestral always uses all 1000 (default: 50)")
    parser.add_argument("--guidance", type=float, default=1.0, help="guidance scale, 1 for none (default: 1)")
    parser.add_argument("--ema", type=decay, default=0.999, help="decay of the EMA weights to use, or none for the raw weights "
                                                                 "(default: 0.999)")
    parser.add_argument("--sampler", choices=sum(SAMPLERS.values(), ()), help="default: ddim for eps runs, euler for flow runs")
    parser.add_argument("--eta", type=float, default=0.0, help="ddim noise, 0 to 1 (default: 0)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--out", default="grid.png", help="PNG to write (default: grid.png)")
    args = parser.parse_args(argv)
    try:
        run = load_run(Path(args.run))
        if args.ema is not None:
            if args.ema not in run.emas:
                raise ValueError(f"this run has no EMA with decay {args.ema}: it has {sorted(run.emas)}, or use --ema none")
            run.emas[args.ema].copy_to(run.model)
        cfg = run.config
        sampler = args.sampler or SAMPLERS[cfg.objective][0]
        if cfg.model.channels != 1:  # refuse before the sampling, not after it
            raise ValueError(f"the grid writer handles one-channel images and this run has {cfg.model.channels}")
        if Path(args.out).is_dir():
            raise ValueError(f"{args.out} is a folder, not a PNG file")
        images = generate(cfg, run.model, n=args.n, steps=args.steps, guidance=args.guidance, sampler=sampler,
                          eta=args.eta, seed=args.seed)
        save_grid(images, Path(args.out), nrow=cfg.model.n_classes)  # a row holds one image of every class
    except (ValueError, OSError, FloatingPointError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    used = schedule_for(cfg).T if sampler == "ancestral" else args.steps
    print(f"wrote {len(images)} {sampler} samples ({used} steps) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
