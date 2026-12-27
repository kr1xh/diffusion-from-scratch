"""Resumable training of the DiT on either objective.

A run directory holds config.json, log.jsonl and ckpt.npz. The checkpoint is written to ckpt.npz.tmp, synced and moved
into place with os.replace, so a kill leaves either the old checkpoint or the new one. It holds the weights, the EMA
shadows, the optimiser moments and the state of every random stream, so a resumed run is bitwise equal to one that
was never stopped. Steps are counted from 0: step i is the (i + 1)th update.
"""

import io
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scratchdiff.ema import EMA
from scratchdiff.guidance import drop_labels
from scratchdiff.losses import eps_batch, flow_batch, mse
from scratchdiff.nn import DiT, DiTConfig
from scratchdiff.schedule import Schedule, cosine_betas, linear_betas, make_schedule
from scratchgpt.optim import AdamW, clip_grad_norm, cosine_lr

T = 1000
REPLACE_TRIES = 10
STREAMS = ("init", "data", "noise", "labels")
OBJECTIVES, SCHEDULES = ("eps", "flow"), ("linear", "cosine")


def _int(name, v, low):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < low:
        raise ValueError(f"{name} must be an integer of at least {low}, got {v!r}")
    return int(v)


def _float(name, v, low, high=math.inf, open_low=False):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {v!r}")
    try:
        v = float(v)
    except OverflowError:  # an int too big for a float
        raise ValueError(f"{name} is too large to be a float") from None
    if not math.isfinite(v) or v < low or v > high or (open_low and v == low):
        raise ValueError(f"{name} must be finite and in {'(' if open_low else '['}{low}, {high}], got {v!r}")
    return v


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    model: DiTConfig
    steps: int
    objective: str = "eps"
    schedule: str = "linear"
    batch_size: int = 64
    lr: float = 1e-3
    warmup: int = 100
    weight_decay: float = 0.0
    clip: float = 1.0
    ema_decays: tuple[float, ...] = (0.999,)
    p_uncond: float = 0.1
    seed: int = 0
    ckpt_every: int = 200
    log_every: int = 50

    def __post_init__(self):
        if not isinstance(self.model, DiTConfig):
            raise ValueError(f"model must be a DiTConfig, got {self.model!r}")
        for name, allowed in (("objective", OBJECTIVES), ("schedule", SCHEDULES)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if not isinstance(self.ema_decays, (list, tuple)):
            raise ValueError(f"ema_decays must be a list or tuple, got {self.ema_decays!r}")
        decays = tuple(_float("ema decay", d, 0.0, 1.0) for d in self.ema_decays)
        if len(set(decays)) != len(decays):
            raise ValueError(f"ema_decays must be distinct, got {decays}")
        fields = dict(
            steps=_int("steps", self.steps, 1), batch_size=_int("batch_size", self.batch_size, 1),
            lr=_float("lr", self.lr, 0.0, open_low=True), warmup=_int("warmup", self.warmup, 0),
            weight_decay=_float("weight_decay", self.weight_decay, 0.0), clip=_float("clip", self.clip, 0.0, open_low=True),
            ema_decays=decays, p_uncond=_float("p_uncond", self.p_uncond, 0.0, 1.0), seed=_int("seed", self.seed, 0),
            ckpt_every=_int("ckpt_every", self.ckpt_every, 1), log_every=_int("log_every", self.log_every, 1),
        )
        for k, v in fields.items():
            object.__setattr__(self, k, v)  # plain Python numbers, so the config always serialises

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, default=int)  # default=int: NumPy ints in the model config

    @classmethod
    def from_json(cls, text: str) -> "TrainConfig":
        try:
            d = json.loads(text)
            d["model"] = DiTConfig(**d["model"])
            return cls(**d)
        except (TypeError, KeyError, ValueError) as e:  # a JSON error is a ValueError too
            raise ValueError(f"not a valid training config: {e}") from e


def schedule_for(cfg: TrainConfig) -> Schedule | None:
    """The noise schedule a run trains and samples with: none for the flow objective."""
    return None if cfg.objective == "flow" else make_schedule((linear_betas if cfg.schedule == "linear" else cosine_betas)(T))


class Streams:
    """Four independent random streams, so the data order never depends on the model size or the noise."""

    def __init__(self, seed: int):
        seeds = np.random.SeedSequence(_int("seed", seed, 0)).spawn(len(STREAMS))
        self.init, self.data, self.noise, self.labels = (np.random.Generator(np.random.PCG64(s)) for s in seeds)

    def state(self) -> dict:
        return {n: getattr(self, n).bit_generator.state for n in STREAMS}

    def set_state(self, d: dict) -> None:
        if not isinstance(d, dict) or set(d) != set(STREAMS):
            raise ValueError(f"stream state must hold exactly {', '.join(STREAMS)}")
        for apply in (False, True):  # the first pass tries each state on a spare generator, so a bad one changes nothing
            for n in STREAMS:
                g = getattr(self, n) if apply else np.random.Generator(np.random.PCG64())
                try:
                    g.bit_generator.state = d[n]
                    if g.bit_generator.state != d[n]:  # numpy truncates a float state to an int without complaint
                        raise ValueError("it does not survive a round trip")
                except (TypeError, ValueError, KeyError, OverflowError) as e:
                    raise ValueError(f"stream state for {n} is not valid: {e}") from e


@dataclass
class Batch:
    x_t: np.ndarray
    t: np.ndarray
    target: np.ndarray
    y: np.ndarray


def draw_batch(cfg: TrainConfig, s: Schedule | None, streams: Streams, x: np.ndarray, y: np.ndarray) -> Batch:
    """Images drawn with replacement from the data stream, noised on the noise stream, labels dropped on the label stream.

    Does not re-check x and y: `train` validates them once.
    """
    idx = streams.data.integers(0, len(x), size=cfg.batch_size)
    x0 = x[idx]
    if cfg.objective == "eps":
        if s is None:
            raise ValueError("the eps objective needs a schedule")
        x_t, t, target = eps_batch(s, x0, streams.noise)
    else:
        x_t, t, target = flow_batch(x0, streams.noise)
    return Batch(x_t, t, target, drop_labels(y[idx], cfg.p_uncond, cfg.model.n_classes, streams.labels))


@dataclass
class TrainResult:
    model: DiT
    emas: dict[float, EMA]
    last_loss: float
    config: TrainConfig


class _Run(NamedTuple):
    cfg: TrainConfig
    streams: Streams
    model: DiT
    emas: dict
    opt: AdamW
    step: int  # updates already done
    last_loss: float


class _Differs(ValueError):
    pass


def _fresh(cfg: TrainConfig, step=0, last_loss=math.nan) -> _Run:
    streams = Streams(cfg.seed)
    model = DiT(cfg.model, rng=streams.init)
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)  # the engine's own default would be 0.01
    return _Run(cfg, streams, model, {d: EMA(model, d) for d in cfg.ema_decays}, opt, step, last_loss)


def _replace(src: Path, dst: Path) -> None:
    """os.replace, retried a few times: on Windows a scanner or a viewer holding the destination open makes it fail."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def _save(path: Path, run: _Run) -> None:
    names = [k for k, _ in run.model.named_parameters()]
    arrays = {f"model/{k}": p.data for k, p in run.model.named_parameters()}
    for i, ema in enumerate(run.emas.values()):
        arrays.update({f"ema{i}/{k}": v for k, v in ema.shadow.items()})
    for k, m, v in zip(names, run.opt.m, run.opt.v):
        arrays[f"adam_m/{k}"], arrays[f"adam_v/{k}"] = m, v
    info = {"step": run.step, "last_loss": run.last_loss, "ema_n": [e.n for e in run.emas.values()],
            "opt_t": list(run.opt.t), "streams": run.streams.state(), "config": run.cfg.to_json()}
    arrays["meta"] = np.array(json.dumps(info))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def _array(z, key: str, like: np.ndarray) -> np.ndarray:
    a = z[key]
    if a.shape != like.shape or a.dtype != like.dtype or not np.isfinite(a).all():
        raise ValueError(f"{key} must be a finite {like.dtype} array of shape {like.shape}")
    return a


def _restore(path: Path, expect: TrainConfig | None) -> _Run:
    """Read a checkpoint into fresh objects. The file is only read, and nothing is returned unless all of it checks out."""
    try:
        with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as z:  # read once, so no handle stays open
            info = json.loads(str(z["meta"]))
            cfg = TrainConfig.from_json(info["config"])
            if expect is not None and cfg != expect:
                raise _Differs(f"the checkpoint in {path.parent} was written with a different config")
            run = _fresh(cfg, _int("step", info["step"], 0), float(info["last_loss"]))
            if run.step > cfg.steps:
                raise ValueError(f"step {run.step} is beyond the {cfg.steps} steps of the run")
            params = dict(run.model.named_parameters())
            prefixes = ["model", "adam_m", "adam_v", *(f"ema{i}" for i in range(len(run.emas)))]
            if set(z.files) != {"meta"} | {f"{p}/{k}" for p in prefixes for k in params}:
                raise ValueError("the checkpoint holds the wrong set of arrays")
            ema_n = [_int("ema counter", n, 0) for n in info["ema_n"]]
            opt_t = [_int("optimiser counter", n, 0) for n in info["opt_t"]]
            if len(ema_n) != len(run.emas) or len(opt_t) != len(params):
                raise ValueError("the EMA or optimiser counters do not match the model")
            if any(n != run.step for n in ema_n) or any(t > run.step for t in opt_t):
                raise ValueError("the EMA or optimiser counters do not match the step")
            run.model.load_state_dict({k: _array(z, f"model/{k}", p.data) for k, p in params.items()})
            for i, (ema, n) in enumerate(zip(run.emas.values(), ema_n)):
                ema.load({"n": n, "shadow": {k: _array(z, f"ema{i}/{k}", p.data) for k, p in params.items()}})
            for i, k in enumerate(params):
                run.opt.m[i] = _array(z, f"adam_m/{k}", run.opt.m[i])
                run.opt.v[i] = _array(z, f"adam_v/{k}", run.opt.v[i])
            run.opt.t = opt_t
            run.streams.set_state(info["streams"])
            return run
    except _Differs:
        raise
    except Exception as e:
        raise ValueError(f"unreadable checkpoint {path}: {e}") from e


def _require_finite(model: DiT, emas: dict, step: int) -> None:
    """A checkpoint with NaN or infinite weights would replace the last good one, so refuse to write it."""
    arrays = [p.data for p in model.parameters()] + [s for e in emas.values() for s in e.shadow.values()]
    if not all(np.isfinite(a).all() for a in arrays):
        raise FloatingPointError(f"the weights are not finite after step {step}")


def _cut_log(path: Path, keep_before: int) -> None:
    """Drop log lines from steps that will run again, and any torn line left by a kill."""
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    lines, kept = text.splitlines(), []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and type(row.get("step")) is int and row["step"] < keep_before:
            kept.append(line)
    if kept != lines or not text.endswith("\n"):
        _write_text(path, "".join(f"{line}\n" for line in kept))


def _check_data(cfg: TrainConfig, x, y):
    x, y = np.asarray(x), np.asarray(y)
    m = cfg.model
    if x.dtype.kind != "f":
        raise ValueError(f"images must be floating point, got {x.dtype}")
    if x.ndim != 4 or x.shape[0] == 0 or x.shape[1:] != (m.channels, m.image_size, m.image_size):
        raise ValueError(f"images must have shape (N, {m.channels}, {m.image_size}, {m.image_size}) with N >= 1, got {x.shape}")
    if y.ndim != 1 or len(y) != len(x) or y.dtype.kind not in "iu":
        raise ValueError(f"labels must be one integer per image, got dtype {y.dtype} and shape {y.shape} for {len(x)} images")
    if y.min() < 0 or y.max() >= m.n_classes:
        raise ValueError(f"labels must lie in [0, {m.n_classes})")
    if not np.isfinite(x).all():
        raise ValueError("images contain NaN or infinity")
    return x, y.astype(np.int64)


def train(cfg: TrainConfig, x_train: np.ndarray, y_train: np.ndarray, run_dir: Path,
          on_step: Callable[[int, float], None] | None = None) -> TrainResult:
    """Train for cfg.steps updates, or carry on from run_dir/ckpt.npz. `on_step(i, loss)` runs after step i is complete.

    The logged `seconds` count from the start of this call, so they restart at 0 after a resume.
    """
    x, y = _check_data(cfg, x_train, y_train)
    run_dir = Path(run_dir)
    ckpt, log = run_dir / "ckpt.npz", run_dir / "log.jsonl"
    run = _restore(ckpt, cfg) if ckpt.exists() else _fresh(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_text(run_dir / "config.json", cfg.to_json())
    _cut_log(log, run.step)
    _, _, model, emas, opt, start, last_loss = run
    s = schedule_for(cfg)
    params, t0 = model.parameters(), time.monotonic()
    for step in range(start, cfg.steps):
        batch = draw_batch(cfg, s, run.streams, x, y)
        loss = mse(model(batch.x_t, batch.t, batch.y), batch.target)
        last_loss = float(loss.data)
        if not math.isfinite(last_loss):
            raise FloatingPointError(f"the loss is {last_loss} at step {step}")
        loss.backward()
        grad_norm = clip_grad_norm(params, cfg.clip)
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"the gradient norm is {grad_norm} at step {step}")
        opt.lr = lr = cosine_lr(step, cfg.lr, cfg.warmup, cfg.steps)
        opt.step()
        opt.zero_grad()
        for ema in emas.values():
            ema.update()
        done, last = step + 1, step + 1 == cfg.steps
        if done % cfg.log_every == 0 or last:
            row = {"step": step, "loss": last_loss, "lr": lr, "grad_norm": grad_norm, "seconds": time.monotonic() - t0}
            with open(log, "a", encoding="utf-8", newline="\n") as f:  # LF on every platform, like _write_text
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())  # so a checkpoint is never durable while the rows before it are lost
        if done % cfg.ckpt_every == 0 or last:
            _require_finite(model, emas, step)
            _save(ckpt, run._replace(step=done, last_loss=last_loss))
        if on_step is not None:
            on_step(step, last_loss)
    return TrainResult(model, emas, last_loss, cfg)


def load_run(run_dir: Path, *, require_complete: bool = False) -> TrainResult:
    """The model and EMAs of a run's latest checkpoint, without training.

    A run killed part way has a checkpoint too; `require_complete` refuses it, so a half-trained model is never scored as a
    finished one.
    """
    path = Path(run_dir) / "ckpt.npz"
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    run = _restore(path, None)
    if require_complete and run.step != run.cfg.steps:
        raise ValueError(f"the run at {path.parent} stopped at step {run.step} of {run.cfg.steps}; finish it before using it")
    return TrainResult(run.model, run.emas, run.last_loss, run.cfg)
