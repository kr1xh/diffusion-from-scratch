"""Study 3: which training setup makes the best digits at equal cost?

Three arms on the small model, each trained from three seeds: epsilon prediction with the linear schedule, epsilon
prediction with the cosine schedule, and flow matching. Every run gets 6000 steps and every sample 50 network calls.
Class accuracy leads. Two arms differ only when their gap is larger than their seed spread and than the sampling noise
of 3000 samples. Bits per dimension is a second finding for the two epsilon arms, scored against an oracle.

    python -m experiments.study3 train     # nine runs, one after the other, resumable
    python -m experiments.study3 score     # 3000 samples per run, one score.json each
    python -m experiments.study3 report    # study3.json with the decision
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments import concurrency as cc
from experiments import metrics
from experiments.mnist_classifier import load as load_classifier
from experiments.pilot import _train_config, keep_awake, peak_rss_mb, wait_for_memory
from experiments.small import SMALL, load_small
from scratchdiff.evaluate import bits_per_dim
from scratchdiff.predict import model_fn_from
from scratchdiff.process import eps_from_x0
from scratchdiff.train import TrainConfig, load_run, schedule_for, train

ARMS = {"linear-eps": ("eps", "linear"), "cosine-eps": ("eps", "cosine"), "flow": ("flow", "linear")}  # flow ignores the schedule
SEEDS = (0, 1, 2)
STEPS, LR, EMA, BATCH = 6000, 4e-3, 0.999, 64  # rate and EMA are the pilot's best for eps with the linear schedule
SAMPLE_STEPS, NOISE_SEED, N_SAMPLES = 50, 0, 3000
NOT_APPLICABLE = "not applicable"
TIE = "the three arms tie on class accuracy at this setting"


@dataclass(frozen=True)
class Job:
    arm: str
    seed: int
    cfg: TrainConfig
    run_dir: Path

    @property
    def name(self) -> str:
        return f"{self.arm}-s{self.seed}"


def plan(root, steps: int = STEPS, model=SMALL) -> list[Job]:
    """The nine jobs, arm by arm: same model, rate, EMA and batch, only the objective, schedule and seed change."""
    base = _train_config(LR, steps, (EMA,), model, BATCH)
    return [Job(arm, seed, replace(base, objective=obj, schedule=sched, seed=seed), Path(root) / f"{arm}-s{seed}")
            for arm, (obj, sched) in ARMS.items() for seed in SEEDS]


def finished(job: Job) -> bool:
    """True when the job's run is complete. A run made with another config is an error, not a reason to train over it."""
    try:
        run = load_run(job.run_dir)
    except FileNotFoundError:
        return False
    if run.config != job.cfg:
        raise ValueError(f"{job.run_dir} was written with a different config, so it is not this job: use another folder")
    try:
        load_run(job.run_dir, require_complete=True)
    except ValueError:  # stopped part way (a damaged file fails again, with its own message, inside train)
        return False
    return True


def run_job(job: Job, data) -> bool:
    """Train the job to its last step, resuming a stopped run. False when it was already done and nothing ran."""
    if finished(job):
        return False
    train(job.cfg, data[0], data[1], job.run_dir)
    return True


# ---- bits per dimension against the oracle ----

def oracle(s, x0):
    """A noise estimate that knows the digits: the true noise. No model can beat its bound under this schedule."""
    x0 = np.asarray(x0, dtype=np.float64)
    return lambda x_t, t, y: eps_from_x0(s, x_t, t, x0)


def bits_vs_oracle(model_fn, s, x0, y, seed: int = 0) -> dict:
    """The model's bits per dimension, the oracle's on the same digits and draws, and the excess of the first over the second.

    The oracle score depends on the schedule (its decoder variance and its steps), so the excess is what two schedules can
    be compared by. It is the conditional likelihood of 196 pooled pixels on a 256-level grid: comparable across the arms
    here, not with published MNIST numbers."""
    model = bits_per_dim(model_fn, s, x0, y, np.random.default_rng(seed))
    best = bits_per_dim(oracle(s, x0), s, x0, y, np.random.default_rng(seed))
    return {"model": model, "oracle": best, "excess": model - best}


# ---- scoring ----

def machine() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count()}


def score(job: Job, data, net, *, n: int = N_SAMPLES) -> dict:
    """FID-M, class accuracy and nearest-neighbour numbers of `n` samples at 50 network calls, plus bits for epsilon arms."""
    run = load_run(job.run_dir, require_complete=True)  # a run that stopped part way is refused before any sampling
    if run.config != job.cfg:
        raise ValueError(f"{job.run_dir} was written with a different config, so it is not this job")
    start = time.time()
    flow = job.cfg.objective == "flow"
    result = metrics.score_run(job.run_dir, EMA, net, n=n, steps=SAMPLE_STEPS, sampler="euler" if flow else "ddim", eta=0.0,
                               guidance=1.0, seed=NOISE_SEED, data=data)
    result["noise_seed"] = result.pop("seed")
    s = schedule_for(job.cfg)
    if s is None:
        bits = NOT_APPLICABLE
    else:
        with run.emas[EMA].applied(run.model):
            bits = bits_vs_oracle(model_fn_from(run.model), s, data.ref14, data.y_ref)
    return {**result, "arm": job.arm, "seed": job.seed, "bits": bits, "seconds": time.time() - start, "peak_rss_mb": peak_rss_mb(),
            "env": machine()}


# ---- the decision, fixed before any run ----

def _spread(values) -> float:
    return float(max(values) - min(values))


def decide(scores: dict) -> dict:
    """Apply the rule registered in advance to {arm: [score of each seed]}.

    Two arms differ on class accuracy only when the gap of their mean accuracies beats the larger seed range of the two and
    2 sqrt(p1 (1 - p1) / n + p2 (1 - p2) / n), the noise of n samples; otherwise they tie. Bits per dimension is judged the
    same way on each arm's excess over the oracle, for the epsilon arms only."""
    for arm in ARMS:
        if arm not in scores:
            raise ValueError(f"the scores have no arm {arm!r}")
    counts = {arm: len(scores[arm]) for arm in ARMS}
    if len(set(counts.values())) != 1:
        raise ValueError(f"every arm needs the same number of seeds, got {counts}")
    sizes = {r.get("n", N_SAMPLES) for rows in scores.values() for r in rows}
    if len(sizes) != 1:
        raise ValueError(f"the arms were scored with different sample counts: {sorted(sizes)}")
    n = sizes.pop()
    accuracy = {}
    for arm in ARMS:
        values = [r["class_accuracy"] for r in scores[arm]]
        accuracy[arm] = {"mean": float(np.mean(values)), "range": _spread(values)}
    pairs = []
    for a, b in combinations(ARMS, 2):
        (pa, pb) = accuracy[a]["mean"], accuracy[b]["mean"]
        gap = abs(pa - pb)
        noise = 2 * math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
        threshold = max(accuracy[a]["range"], accuracy[b]["range"], noise)
        different = gap > threshold
        pairs.append({"a": a, "b": b, "gap": gap, "threshold": threshold, "different": different,
                      "higher": (a if pa > pb else b) if different else None})
    wins = [f"{p['higher']} is above {p['b'] if p['higher'] == p['a'] else p['a']}" for p in pairs if p["different"]]
    eps = [arm for arm, (objective, _) in ARMS.items() if objective == "eps"]
    bits = {arm: NOT_APPLICABLE for arm, (objective, _) in ARMS.items() if objective != "eps"}
    excess = {arm: [r["bits"]["excess"] for r in scores[arm]] for arm in eps}
    for arm in eps:
        bits[arm] = {"mean_excess": float(np.mean(excess[arm])), "range": _spread(excess[arm])}
    a, b = eps
    gap, threshold = abs(bits[a]["mean_excess"] - bits[b]["mean_excess"]), max(bits[a]["range"], bits[b]["range"])
    lower = a if bits[a]["mean_excess"] < bits[b]["mean_excess"] else b
    bits["pair"] = {"a": a, "b": b, "gap": gap, "threshold": threshold, "different": gap > threshold,
                    "lower": lower if gap > threshold else None}
    return {"n": n, "accuracy": accuracy, "pairs": pairs, "order": sorted(ARMS, key=lambda arm: -accuracy[arm]["mean"]),
            "verdict": "; ".join(wins) if wins else TIE, "bits": bits}


# ---- command line ----

def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m experiments.study3", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("train", "score", "report"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path("results/study3"), help="folder of the nine runs (default: results/study3)")
        p.add_argument("--steps", type=int, default=STEPS, help=f"training steps of every run (default: {STEPS})")
        if name != "report":
            p.add_argument("--data-root", type=Path, default=Path("data"))
            p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS),
                           help="train or score only these seeds, to split the nine runs across machines (default: all three)")
    sub.choices["train"].add_argument("--wait-minutes", type=float, default=60.0,
                                      help="how long to wait for free memory before each run, then stop (default: 60)")
    s = sub.choices["score"]
    s.add_argument("--n", type=int, default=N_SAMPLES, help=f"samples per run (default: {N_SAMPLES})")
    s.add_argument("--ref-per-class", type=int, default=300, help="test digits per class in the FID reference (default: 300)")
    s.add_argument("--classifier", type=Path, default=Path("results/classifier_small.pt"))
    r = sub.choices["report"]
    r.add_argument("--out", type=Path, default=Path("results/study3.json"))
    r.add_argument("--force", action="store_true", help="overwrite an existing --out")
    return ap


def _train(args, jobs, data) -> int:
    with keep_awake():
        for job in jobs:
            if finished(job):
                print(f"{job.name} already done")
                continue
            wait_for_memory(1, cc.SMALL_JOB_MB, args.wait_minutes * 60)
            start = time.time()
            run_job(job, data)
            print(f"trained {job.name} in {(time.time() - start) / 60:.1f} min", flush=True)
    return 0


def _score(args, jobs, data, net) -> int:
    net = net if net is not None else load_classifier(args.classifier)
    with keep_awake():
        for job in jobs:
            path = job.run_dir / "score.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("n") == args.n:
                print(f"{job.name} already scored")
                continue
            result = score(job, data, net, n=args.n)
            path.write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(f"scored {job.name}: class accuracy {result['class_accuracy']:.4f}, FID-M {result['fid_m']:.2f}", flush=True)
    return 0


def _report(args, jobs) -> int:
    if args.out.exists() and not args.force:
        raise FileExistsError(f"{args.out} exists; pass --force to overwrite it")
    scores = {arm: [] for arm in ARMS}
    for job in jobs:
        path = job.run_dir / "score.json"
        if not path.exists():
            raise FileNotFoundError(f"{job.name} is not scored: run the score command first ({path} is missing)")
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row["arm"], row["seed"]) != (job.arm, job.seed):
            raise ValueError(f"{path} holds the score of {row['arm']}-s{row['seed']}, not {job.name}")
        scores[job.arm].append(row)
    envs = []  # the machines that scored, not the one running report
    for row in (r for rows in scores.values() for r in rows):
        if row["env"] not in envs:
            envs.append(row["env"])
    result = {"scores": scores, "decision": decide(scores), "steps": args.steps, "env": envs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(result["decision"]["verdict"])
    return 0


def main(argv=None, *, data=None, net=None, model=SMALL) -> int:
    args = _parser().parse_args(argv)
    jobs = plan(args.root, args.steps, model)
    if args.command == "report":
        return _report(args, jobs)
    jobs = [job for job in jobs if job.seed in args.seeds]
    x_train, y_train, x_test, y_test = data if data is not None else load_small(args.data_root)
    if args.command == "train":
        return _train(args, jobs, (x_train, y_train))
    return _score(args, jobs, metrics.make_data(x_train, y_train, x_test, y_test, per_class=args.ref_per_class), net)


if __name__ == "__main__":
    sys.exit(main())
