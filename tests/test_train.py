import json
import math
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scratchdiff import train as train_mod
from scratchdiff.ema import EMA
from scratchdiff.nn import DiT, DiTConfig
from scratchdiff.process import TIME_SCALE, flow_path, q_sample
from scratchdiff.schedule import cosine_betas, linear_betas, make_schedule
from scratchdiff.train import Batch, Streams, TrainConfig, TrainResult, draw_batch, load_run, train
from scratchgpt.optim import AdamW, cosine_lr

TINY = TrainConfig(
    model=DiTConfig(image_size=8, patch=4, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=3),
    steps=10, batch_size=4, ckpt_every=5, log_every=1, warmup=2, lr=2e-3, ema_decays=(0.9, 0.99),
)


class KillRun(Exception):
    pass


def problem(n=32, seed=0):
    """Three class prototypes plus a little noise, so there is something to learn."""
    rng = np.random.default_rng(seed)
    protos = rng.uniform(-1, 1, (3, 1, 8, 8)).astype(np.float32)
    y = rng.integers(0, 3, n)
    x = (protos[y] + 0.05 * rng.standard_normal((n, 1, 8, 8))).clip(-1, 1).astype(np.float32)
    return x, y


def kill_at(step):
    def hook(i, loss):
        if i == step:
            raise KillRun

    return hook


def rows(run):
    return [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]


def meta(run):
    with np.load(run / "ckpt.npz", allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


def assert_same(a: TrainResult, b: TrainResult):
    """Bitwise equal weights, EMA shadows and EMA counters."""
    sa, sb = a.model.state_dict(), b.model.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].dtype == sb[k].dtype and sa[k].tobytes() == sb[k].tobytes(), k
    assert a.last_loss == b.last_loss
    assert a.emas.keys() == b.emas.keys()
    for d in a.emas:
        assert a.emas[d].n == b.emas[d].n
        for k, v in a.emas[d].shadow.items():
            assert v.tobytes() == b.emas[d].shadow[k].tobytes(), (d, k)


def weights_differ(a: TrainResult, b: TrainResult):
    sa, sb = a.model.state_dict(), b.model.state_dict()
    return any(sa[k].tobytes() != sb[k].tobytes() for k in sa)


# TrainConfig


def test_the_config_round_trips_through_json():
    cfg = replace(TINY, objective="flow", schedule="cosine", ema_decays=(0.5, 0.999), weight_decay=0.05)
    again = TrainConfig.from_json(cfg.to_json())
    assert again == cfg and isinstance(again.ema_decays, tuple) and isinstance(again.model, DiTConfig)
    assert replace(TINY, steps=np.int64(10), lr=np.float32(0.5)).to_json()  # NumPy numbers are stored as plain numbers


def test_a_list_of_decays_becomes_a_tuple():
    assert replace(TINY, ema_decays=[0.9, 0.99]).ema_decays == (0.9, 0.99)


@pytest.mark.parametrize("change", [
    dict(objective="x"), dict(objective=None), dict(schedule="y"), dict(steps=0), dict(steps=True), dict(steps=1.5),
    dict(batch_size=0), dict(batch_size=-1), dict(lr=0.0), dict(lr=-1.0), dict(lr=float("nan")), dict(lr=float("inf")),
    dict(lr="1e-3"), dict(lr=True), dict(warmup=-1), dict(warmup=1.5), dict(weight_decay=-0.1), dict(clip=0.0),
    dict(clip=float("nan")), dict(ema_decays=(1.5,)), dict(ema_decays=(-0.1,)), dict(ema_decays=(0.9, 0.9)),
    dict(ema_decays=("a",)), dict(ema_decays=0.9), dict(p_uncond=1.5), dict(p_uncond=-0.1), dict(p_uncond=float("nan")),
    dict(seed=-1), dict(seed=True), dict(ckpt_every=0), dict(log_every=0), dict(model="tiny"),
])
def test_a_bad_config_is_refused(change):
    with pytest.raises(ValueError, match="must be"):  # every check of ours says "must be", numpy's own errors do not
        replace(TINY, **change)


def test_a_number_too_large_for_a_float_is_a_value_error():
    for field in ("lr", "clip", "weight_decay", "p_uncond"):
        with pytest.raises(ValueError, match="too large to be a float"):
            replace(TINY, **{field: 10**400})
    with pytest.raises(ValueError, match="too large to be a float"):
        replace(TINY, ema_decays=(10**400,))
    text = TINY.to_json().replace('"lr": 0.002', '"lr": 1' + "0" * 400)
    assert text != TINY.to_json()
    with pytest.raises(ValueError, match="training config"):
        TrainConfig.from_json(text)


def test_numpy_integers_in_the_model_config_serialise(tmp_path):
    x, y = problem()
    m = TINY.model
    model = DiTConfig(image_size=np.int64(m.image_size), patch=np.int64(m.patch), channels=np.int32(m.channels),
                      d_model=np.int64(m.d_model), n_layer=np.int64(m.n_layer), n_head=np.int64(m.n_head),
                      n_classes=np.int64(m.n_classes))
    cfg = replace(TINY, model=model, steps=1, ckpt_every=1)
    assert TrainConfig.from_json(cfg.to_json()) == cfg
    train(cfg, x, y, tmp_path / "run")
    assert meta(tmp_path / "run")["step"] == 1


def test_the_edges_of_the_config_are_allowed():
    for change in (dict(warmup=0), dict(weight_decay=0.0), dict(ema_decays=()), dict(p_uncond=0.0), dict(p_uncond=1.0),
                   dict(ema_decays=(0.0, 1.0)), dict(batch_size=1), dict(steps=1)):
        replace(TINY, **change)


@pytest.mark.parametrize("text", [
    "not json", "[]", "{}", "null", json.dumps({**json.loads(TINY.to_json()), "extra": 1}),
    json.dumps({**json.loads(TINY.to_json()), "lr": -1}),
    json.dumps({**json.loads(TINY.to_json()), "model": {"d_model": 0}}),
    json.dumps({**json.loads(TINY.to_json()), "model": {"nope": 1}}),
])
def test_a_bad_config_text_is_refused(text):
    with pytest.raises(ValueError, match="training config"):
        TrainConfig.from_json(text)


# Streams and batches


def test_the_four_streams_are_independent_and_seeded():
    a, b = Streams(5), Streams(5)
    draws = [g.random(4).tolist() for g in (a.init, a.data, a.noise, a.labels)]
    assert len({tuple(d) for d in draws}) == 4
    assert draws == [g.random(4).tolist() for g in (b.init, b.data, b.noise, b.labels)]
    assert Streams(6).data.random(4).tolist() != Streams(5).data.random(4).tolist()


def test_stream_state_is_json_safe_and_restores_the_sequence():
    s = Streams(3)
    for g in (s.init, s.data, s.noise, s.labels):
        g.random(7)
    state = json.loads(json.dumps(s.state()))
    expected = [g.random(3).tolist() for g in (s.init, s.data, s.noise, s.labels)]
    t = Streams(99)
    t.set_state(state)
    assert [g.random(3).tolist() for g in (t.init, t.data, t.noise, t.labels)] == expected


@pytest.mark.parametrize("bad", [{}, {"init": {}}, None, [], {"init": 1, "data": 2, "noise": 3, "labels": 4, "extra": 5}])
def test_a_state_with_the_wrong_keys_is_refused(bad):
    s = Streams(1)
    before = s.state()
    with pytest.raises(ValueError, match="must hold exactly"):
        s.set_state(bad)
    assert s.state() == before


def test_a_bad_state_for_one_stream_changes_none_of_them():
    s, donor = Streams(1), Streams(2)
    for g in (donor.init, donor.data, donor.noise, donor.labels):
        g.random(3)
    before = s.state()
    huge = {**donor.state()["noise"], "state": {"state": 2**200, "inc": 1}}  # too big for the C integer: OverflowError
    inexact = {**donor.state()["noise"], "state": {"state": 1.5, "inc": 1}}  # numpy would quietly keep 1
    for bad in (1, {}, {**donor.state()["noise"], "bit_generator": "MT19937"}, huge, inexact):
        state = {**donor.state(), "noise": bad}  # init and data are fine, the third one is not
        with pytest.raises(ValueError, match="stream state for noise is not valid"):
            s.set_state(state)
        assert s.state() == before


def test_a_bad_seed_is_refused():
    for seed in (-1, True, 1.5, "3"):
        with pytest.raises(ValueError, match="seed"):
            Streams(seed)


def test_streams_do_not_depend_on_the_model_size():
    big = replace(TINY, model=replace(TINY.model, d_model=32, n_layer=2))
    x, y = problem()
    s = make_schedule(linear_betas(1000))
    one, two = draw_batch(TINY, s, Streams(7), x, y), draw_batch(big, s, Streams(7), x, y)
    for f in ("x_t", "t", "target", "y"):
        np.testing.assert_array_equal(getattr(one, f), getattr(two, f))
    # and drawing batches leaves the init stream alone, so the model is the same whenever it is built
    fresh = Streams(7)
    for _ in range(3):
        draw_batch(TINY, s, fresh, x, y)
    a, b = DiT(TINY.model, rng=Streams(7).init), DiT(TINY.model, rng=fresh.init)
    assert all(a.state_dict()[k].tobytes() == b.state_dict()[k].tobytes() for k in a.state_dict())


@pytest.mark.parametrize("objective", ["eps", "flow"])
def test_each_draw_advances_only_its_own_stream(objective):
    x, y = problem()
    s, streams = make_schedule(linear_betas(1000)), Streams(3)
    draw_batch(replace(TINY, objective=objective), s, streams, x, y)
    fresh = Streams(3)
    assert streams.init.bit_generator.state == fresh.init.bit_generator.state  # the model's stream is never used
    for name in ("data", "noise", "labels"):
        assert getattr(streams, name).bit_generator.state != getattr(fresh, name).bit_generator.state, name


def test_a_fresh_model_is_built_from_the_init_stream():
    run = train_mod._fresh(TINY)
    expected = DiT(TINY.model, rng=Streams(TINY.seed).init).state_dict()
    assert all(run.model.state_dict()[k].tobytes() == expected[k].tobytes() for k in expected)
    assert train_mod._fresh(replace(TINY, seed=1)).model.state_dict()["patch_embed.weight"].tobytes() != expected["patch_embed.weight"].tobytes()


def test_an_eps_batch_is_the_forward_process_of_the_drawn_images():
    x, y = problem()
    s = make_schedule(linear_betas(1000))
    b = draw_batch(replace(TINY, p_uncond=0.0), s, Streams(3), x, y)
    idx = Streams(3).data.integers(0, len(x), size=4)  # the data stream alone decides which images
    assert isinstance(b, Batch) and b.x_t.shape == (4, 1, 8, 8) and b.t.shape == (4,) and np.issubdtype(b.t.dtype, np.integer)
    assert b.t.min() >= 0 and b.t.max() < 1000
    np.testing.assert_allclose(q_sample(s, x[idx], b.t, b.target), b.x_t, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(b.y, y[idx])


def test_a_flow_batch_is_the_flow_path_of_the_drawn_images():
    x, y = problem()
    cfg = replace(TINY, objective="flow", p_uncond=0.0)
    b = draw_batch(cfg, None, Streams(3), x, y)
    idx = Streams(3).data.integers(0, len(x), size=4)
    noise = x[idx] - b.target  # the target is data - noise
    assert b.t.shape == (4,) and (b.t >= 0).all() and (b.t < TIME_SCALE).all()
    np.testing.assert_allclose(flow_path(noise, x[idx], b.t / TIME_SCALE), b.x_t, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(b.y, y[idx])


def test_class_dropout_with_p_one_makes_every_label_null():
    x, y = problem()
    s = make_schedule(linear_betas(1000))
    b = draw_batch(replace(TINY, p_uncond=1.0), s, Streams(0), x, y)
    assert (b.y == TINY.model.n_classes).all() and b.y.dtype == np.int64
    assert (draw_batch(replace(TINY, p_uncond=0.0), s, Streams(0), x, y).y < TINY.model.n_classes).all()


def test_the_eps_objective_needs_a_schedule():
    x, y = problem()
    with pytest.raises(ValueError, match="schedule"):
        draw_batch(TINY, None, Streams(0), x, y)


def test_a_batch_of_one_works_for_both_objectives():
    x, y = problem()
    s = make_schedule(linear_betas(1000))
    for cfg, sched in ((replace(TINY, batch_size=1), s), (replace(TINY, batch_size=1, objective="flow"), None)):
        b = draw_batch(cfg, sched, Streams(0), x, y)
        assert b.x_t.shape == (1, 1, 8, 8) and b.t.shape == (1,) and b.y.shape == (1,)


# train


@pytest.mark.parametrize("objective", ["eps", "flow"])
def test_loss_goes_down_on_a_tiny_problem(tmp_path, objective):
    x, y = problem()
    cfg = replace(TINY, objective=objective, steps=60, batch_size=8, lr=3e-3, warmup=5, ckpt_every=60, ema_decays=(0.9,))
    train(cfg, x, y, tmp_path / "run")
    losses = [r["loss"] for r in rows(tmp_path / "run")]
    assert len(losses) == 60 and np.mean(losses[-10:]) < np.mean(losses[:10])


@pytest.mark.parametrize("kill", [0, 3, 4, 6, 8])
def test_resume_equals_an_uninterrupted_run(tmp_path, kill):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    with pytest.raises(KillRun):
        train(TINY, x, y, tmp_path / "b", on_step=kill_at(kill))
    b = train(TINY, x, y, tmp_path / "b")
    assert_same(a, b)
    key = lambda r: (r["step"], r["loss"], r["lr"], r["grad_norm"])  # noqa: E731
    assert [r["step"] for r in rows(tmp_path / "b")] == list(range(10))  # contiguous, no repeats
    assert [key(r) for r in rows(tmp_path / "b")] == [key(r) for r in rows(tmp_path / "a")]


def test_a_resumed_run_can_be_killed_again(tmp_path):
    x, y = problem()
    cfg = replace(TINY, ckpt_every=3)  # checkpoints after steps 2, 5, 8 and 9
    a = train(cfg, x, y, tmp_path / "a")
    for kill in (3, 7):  # the first kill leaves the step-3 checkpoint, the second one starts from it
        with pytest.raises(KillRun):
            train(cfg, x, y, tmp_path / "b", on_step=kill_at(kill))
        assert meta(tmp_path / "b")["step"] == (3 if kill == 3 else 6)
    assert_same(a, train(cfg, x, y, tmp_path / "b"))
    assert [r["step"] for r in rows(tmp_path / "b")] == list(range(10))


def test_a_run_killed_in_the_middle_of_writing_the_checkpoint_resumes(tmp_path, monkeypatch):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    real = os.replace
    for nth in (1, 2):  # the first checkpoint (step 5) and the last one (step 10)
        run, calls = tmp_path / f"b{nth}", []

        def crash(src, dst, calls=calls, nth=nth):
            if str(src).endswith("ckpt.npz.tmp"):
                calls.append(1)
                if len(calls) == nth:
                    raise OSError("power cut")
            return real(src, dst)

        monkeypatch.setattr(train_mod.os, "replace", crash)
        with pytest.raises(OSError, match="power cut"):
            train(TINY, x, y, run)
        monkeypatch.undo()
        assert (run / "ckpt.npz").exists() == (nth == 2)  # the old checkpoint is never half replaced
        if nth == 2:
            assert meta(run)["step"] == 5
        assert_same(a, train(TINY, x, y, run))
        assert meta(run)["step"] == 10 and [r["step"] for r in rows(run)] == list(range(10))


def test_a_finished_run_is_skipped(tmp_path):
    x, y = problem()
    first = train(TINY, x, y, tmp_path / "run")
    ckpt, log, calls = (tmp_path / "run" / "ckpt.npz").read_bytes(), (tmp_path / "run" / "log.jsonl").read_bytes(), []
    again = train(TINY, x, y, tmp_path / "run", on_step=lambda i, loss: calls.append(i))
    assert calls == []
    assert (tmp_path / "run" / "ckpt.npz").read_bytes() == ckpt and (tmp_path / "run" / "log.jsonl").read_bytes() == log
    assert_same(first, again)


def test_load_run_gives_back_what_train_returned(tmp_path):
    x, y = problem()
    first = train(TINY, x, y, tmp_path / "run")
    loaded = load_run(tmp_path / "run")
    assert_same(first, loaded)
    assert first.last_loss == rows(tmp_path / "run")[-1]["loss"]
    assert isinstance(loaded.model, DiT) and set(loaded.emas) == {0.9, 0.99}


def test_load_run_needs_a_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "nothing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "empty")


def damaged(run, kind):
    path = run / "ckpt.npz"
    raw = path.read_bytes()
    if kind == "truncated":
        path.write_bytes(raw[: len(raw) // 2])
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "garbage":
        path.write_bytes(b"this is not a zip file")
    elif kind == "flipped byte":
        mid = len(raw) // 2
        path.write_bytes(raw[:mid] + bytes([raw[mid] ^ 0xFF]) + raw[mid + 1:])
    else:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        if kind == "no meta":
            del arrays["meta"]
        elif kind == "missing array":
            del arrays[next(k for k in arrays if k.startswith("model/"))]
        elif kind == "wrong shape":
            k = next(k for k in arrays if k.startswith("model/"))
            arrays[k] = np.zeros(arrays[k].shape + (1,), dtype=arrays[k].dtype)
        elif kind == "bad meta":
            arrays["meta"] = np.array("{not json")
        elif kind == "meta not an object":
            arrays["meta"] = np.array("[1, 2]")
        elif kind == "pickled meta":
            arrays["meta"] = np.array(str(arrays["meta"]), dtype=object)  # np.load must refuse pickles
        elif kind in ("bad step", "negative step", "step is text", "bad counters", "bad ema counters", "bad stream state",
                      "bad config", "negative ema counter", "negative opt counter", "ema counter ahead",
                      "ema counter behind", "opt counter ahead", "step beyond the end", "step is a float",
                      "ema counter float", "opt counter float", "stream state inexact"):
            m = json.loads(str(arrays["meta"]))
            if kind == "step is a float":
                m["step"] = float(m["step"])  # 5.0 passes every later comparison, so only the type check stops it
            elif kind == "ema counter float":
                m["ema_n"] = [float(n) for n in m["ema_n"]]
            elif kind == "opt counter float":
                m["opt_t"] = [float(t) for t in m["opt_t"]]
            elif kind == "stream state inexact":
                m["streams"]["init"]["state"]["state"] = 1.5
            elif kind == "step beyond the end":
                m["step"] = 99  # the counters agree with it, so only the step itself gives it away
                m["ema_n"] = [99] * len(m["ema_n"])
            elif kind == "ema counter ahead":
                m["ema_n"] = [m["step"] + 1] * len(m["ema_n"])
            elif kind == "ema counter behind":
                m["ema_n"] = [0] * len(m["ema_n"])
            elif kind == "opt counter ahead":
                m["opt_t"] = [m["step"] + 1] + m["opt_t"][1:]
            elif kind == "negative ema counter":
                m["ema_n"] = [-1] * len(m["ema_n"])
            elif kind == "negative opt counter":
                m["opt_t"] = [-1] + m["opt_t"][1:]
            elif kind == "bad step":
                m["step"] = 99
            elif kind == "negative step":
                m["step"] = -1
            elif kind == "step is text":
                m["step"] = "5"
            elif kind == "bad counters":
                m["opt_t"] = m["opt_t"][:-1]
            elif kind == "bad ema counters":
                m["ema_n"] = m["ema_n"][:-1]
            elif kind == "bad stream state":
                m["streams"] = {"init": 1}
            else:
                m["config"] = "{}"
            arrays["meta"] = np.array(json.dumps(m))
        elif kind == "extra array":
            arrays["model/extra"] = np.zeros(1, dtype=np.float32)
        else:
            prefix = {"missing moment": "adam_v/", "missing ema": "ema1/", "wrong moment shape": "adam_m/",
                      "wrong ema shape": "ema0/", "model dtype": "model/", "model nan": "model/", "ema nan": "ema0/",
                      "moment nan": "adam_v/"}[kind]
            k = next(k for k in arrays if k.startswith(prefix))
            if kind.startswith("missing"):
                del arrays[k]
            elif kind == "model dtype":
                arrays[k] = arrays[k].astype(np.float64)
            elif kind.endswith("nan"):
                arrays[k] = np.full_like(arrays[k], np.nan)
            else:
                arrays[k] = np.zeros(arrays[k].shape + (1,), dtype=arrays[k].dtype)
        with open(path, "wb") as f:
            np.savez(f, **arrays)


KINDS = ["truncated", "empty", "garbage", "flipped byte", "no meta", "missing array", "wrong shape", "bad meta", "bad step",
         "bad counters", "meta not an object", "pickled meta", "negative step", "step is text", "bad ema counters",
         "bad stream state", "bad config", "missing moment", "missing ema", "wrong moment shape", "wrong ema shape",
         "negative ema counter", "negative opt counter", "ema counter ahead", "ema counter behind", "opt counter ahead",
         "extra array", "model dtype", "model nan", "ema nan", "moment nan", "step beyond the end",
         "step is a float", "ema counter float", "opt counter float", "stream state inexact"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_corrupt_checkpoint_raises_and_is_not_touched(tmp_path, kind):
    x, y = problem()
    run = tmp_path / "run"
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(6))
    damaged(run, kind)
    before, log = (run / "ckpt.npz").read_bytes(), (run / "log.jsonl").read_bytes()
    with pytest.raises(ValueError, match="unreadable checkpoint"):
        train(TINY, x, y, run)
    with pytest.raises(ValueError, match="unreadable checkpoint"):
        load_run(run)
    assert (run / "ckpt.npz").read_bytes() == before and (run / "log.jsonl").read_bytes() == log  # nothing was cut or rewritten


def test_a_leftover_tmp_file_is_ignored(tmp_path):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "ckpt.npz.tmp").write_bytes(b"half a checkpoint")
    assert_same(a, train(TINY, x, y, tmp_path / "b"))
    assert not (tmp_path / "b" / "ckpt.npz.tmp").exists()
    # and a leftover next to a good checkpoint is not used for resuming either
    with pytest.raises(KillRun):
        train(TINY, x, y, tmp_path / "c", on_step=kill_at(6))
    (tmp_path / "c" / "ckpt.npz.tmp").write_bytes(b"newer but unfinished")
    assert_same(a, train(TINY, x, y, tmp_path / "c"))


@pytest.mark.parametrize("change", [
    dict(lr=1e-3), dict(seed=1), dict(steps=12), dict(objective="flow"), dict(schedule="cosine"), dict(ema_decays=(0.9,)),
    dict(batch_size=2), dict(warmup=3), dict(weight_decay=0.1), dict(clip=0.5), dict(p_uncond=0.2), dict(ckpt_every=4),
    dict(log_every=2), dict(model=replace(TINY.model, d_model=32)),
])
def test_resuming_with_a_different_config_raises(tmp_path, change):
    x, y = problem()
    run = tmp_path / "run"
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(6))
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with pytest.raises(ValueError, match=r"^the checkpoint in .* was written with a different config"):
        train(replace(TINY, **change), x, y, run)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before  # config.json, log and checkpoint are all as they were


def test_a_non_finite_loss_stops_before_the_update_and_the_checkpoint(tmp_path, monkeypatch):
    x, y = problem()
    run, snap, calls = tmp_path / "run", {}, []

    class Counting(AdamW):
        updates = 0

        def step(self):
            type(self).updates += 1
            super().step()

    real = train_mod.mse

    def poisoned(pred, target):
        loss = real(pred, target)
        calls.append(1)
        return loss * float("nan") if len(calls) == 10 else loss  # the tenth step, index 9: a checkpoint step

    def hook(i, loss):
        if i == 4:
            snap["ckpt"] = (run / "ckpt.npz").read_bytes()

    monkeypatch.setattr(train_mod, "AdamW", Counting)
    monkeypatch.setattr(train_mod, "mse", poisoned)
    with pytest.raises(FloatingPointError, match="the loss is nan at step 9"):
        train(TINY, x, y, run, on_step=hook)
    assert Counting.updates == 9  # steps 0..8 updated, the failing one did not
    assert (run / "ckpt.npz").read_bytes() == snap["ckpt"] and meta(run)["step"] == 5  # the last good checkpoint stays
    assert load_run(run).model is not None


def test_a_non_finite_gradient_stops_before_the_update(tmp_path, monkeypatch):
    x, y = problem()
    calls, updates = [], []
    real = train_mod.clip_grad_norm

    def bad_norm(params, max_norm):
        real(params, max_norm)
        calls.append(1)
        return float("nan") if len(calls) == 10 else 1.0  # the tenth step, index 9: a checkpoint step

    class Counting(AdamW):
        def step(self):
            updates.append(1)
            super().step()

    snap, run = {}, tmp_path / "run"

    def hook(i, loss):
        if i == 4:
            snap["ckpt"] = (run / "ckpt.npz").read_bytes()

    monkeypatch.setattr(train_mod, "clip_grad_norm", bad_norm)
    monkeypatch.setattr(train_mod, "AdamW", Counting)
    with pytest.raises(FloatingPointError, match="the gradient norm is nan at step 9"):
        train(TINY, x, y, run, on_step=hook)
    assert len(updates) == 9 and (run / "ckpt.npz").read_bytes() == snap["ckpt"] and meta(run)["step"] == 5


def test_a_huge_learning_rate_is_caught_not_checkpointed(tmp_path):
    x, y = problem()
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        train(replace(TINY, lr=1e30), x, y, tmp_path / "run")
    assert not (tmp_path / "run" / "ckpt.npz").exists()


def test_weights_that_overflow_are_not_checkpointed(tmp_path):
    x, y = problem()
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError, match="the weights are not finite after step 0"):
        train(replace(TINY, lr=1e300, steps=1, ckpt_every=1), x, y, tmp_path / "run")
    assert not (tmp_path / "run" / "ckpt.npz").exists()


@pytest.mark.parametrize("target", ["weights", "ema"])
def test_poisoned_weights_never_replace_the_last_good_checkpoint(tmp_path, monkeypatch, target):
    x, y = problem()
    run, snap, calls = tmp_path / "run", {}, []
    cfg = replace(TINY, ema_decays=()) if target == "weights" else TINY  # with EMAs on, a NaN weight reaches them too

    class PoisonedAdamW(AdamW):
        def step(self):
            super().step()
            calls.append(1)
            if len(calls) == 10:  # the update of step 9, which is a checkpoint step
                self.params[0].data[...] = np.nan

    class PoisonedEMA(EMA):
        def update(self):
            super().update()
            calls.append(1)
            if len(calls) == 19:  # two EMAs: the first one's update of step 9
                next(iter(self.shadow.values()))[...] = np.nan

    monkeypatch.setattr(train_mod, "AdamW" if target == "weights" else "EMA", PoisonedAdamW if target == "weights" else PoisonedEMA)

    def hook(i, loss):
        if i == 4:
            snap["ckpt"] = (run / "ckpt.npz").read_bytes()

    with pytest.raises(FloatingPointError, match="the weights are not finite after step 9"):
        train(cfg, x, y, run, on_step=hook)
    assert (run / "ckpt.npz").read_bytes() == snap["ckpt"] and meta(run)["step"] == 5
    assert [r["step"] for r in rows(run)] == list(range(10))  # the log row of the failed step was written, the checkpoint was not


@pytest.mark.parametrize("tmp_name", ["ckpt.npz.tmp", "config.json.tmp"])
def test_a_locked_file_is_retried(tmp_path, monkeypatch, tmp_name):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    real, failures, sleeps = os.replace, [], []

    def flaky(src, dst):
        if str(src).endswith(tmp_name) and len(failures) < 3:
            failures.append(1)
            raise PermissionError("locked")  # what Windows says while a scanner has the file open
        return real(src, dst)

    monkeypatch.setattr(train_mod.os, "replace", flaky)
    monkeypatch.setattr(train_mod.time, "sleep", sleeps.append)
    assert_same(a, train(TINY, x, y, tmp_path / "b"))
    assert len(failures) == 3 and len(sleeps) == 3 and sleeps == sorted(sleeps) and min(sleeps) > 0


def test_the_checkpoint_file_is_not_held_open_while_the_model_is_built(tmp_path, monkeypatch):
    # Windows refuses os.replace onto a file that is open, other systems never do: this guards the Windows case.
    x, y = problem()
    run, real, done = tmp_path / "run", train_mod._fresh, []
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(6))

    def fresh(*args, **kwargs):
        if not done:  # the first call is the one inside _restore, after the file was read
            done.append(1)
            (run / "other").write_bytes(b"x")
            os.replace(run / "other", run / "ckpt.npz")
        return real(*args, **kwargs)

    monkeypatch.setattr(train_mod, "_fresh", fresh)
    result = train(TINY, x, y, run)
    assert done and meta(run)["step"] == 10 and result.last_loss == rows(run)[-1]["loss"]
    assert [r["step"] for r in rows(run)] == list(range(10))


def test_a_checkpoint_that_stays_locked_raises_after_a_few_tries(tmp_path, monkeypatch):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    real, attempts, sleeps, run = os.replace, [], [], tmp_path / "run"

    def locked(src, dst):
        if str(src).endswith("ckpt.npz.tmp"):
            attempts.append(1)
            raise PermissionError("locked")
        return real(src, dst)

    monkeypatch.setattr(train_mod.os, "replace", locked)
    monkeypatch.setattr(train_mod.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError, match="locked"):
        train(TINY, x, y, run)
    assert len(attempts) == train_mod.REPLACE_TRIES and len(sleeps) == train_mod.REPLACE_TRIES - 1
    monkeypatch.undo()
    assert_same(a, train(TINY, x, y, run))  # the failed write left nothing that stops a rerun
    assert [r["step"] for r in rows(run)] == list(range(10))


def test_the_optimiser_and_the_clip_get_the_configured_values(tmp_path, monkeypatch):
    x, y = problem()
    lrs, decays, clips = [], [], []

    class Spy(AdamW):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            decays.append(self.weight_decay)  # passed explicitly: the engine's own default is 0.01

        def step(self):
            lrs.append(self.lr)
            super().step()

    real = train_mod.clip_grad_norm

    def spy_clip(params, max_norm):
        clips.append(max_norm)
        return real(params, max_norm)

    monkeypatch.setattr(train_mod, "AdamW", Spy)
    monkeypatch.setattr(train_mod, "clip_grad_norm", spy_clip)
    train(replace(TINY, weight_decay=0.03, clip=0.37), x, y, tmp_path / "run")
    assert lrs == [cosine_lr(i, 2e-3, 2, 10) for i in range(10)]  # the scheduled lr is what the optimiser really uses
    assert decays == [0.03] and clips == [0.37] * 10


def test_the_weight_decay_default_is_zero_not_the_engines(tmp_path, monkeypatch):
    x, y = problem()
    decays = []

    class Spy(AdamW):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            decays.append(self.weight_decay)

    monkeypatch.setattr(train_mod, "AdamW", Spy)
    train(replace(TINY, steps=1, ckpt_every=1), x, y, tmp_path / "run")
    assert decays == [0.0]


@pytest.mark.parametrize("name, builder", [("linear", linear_betas), ("cosine", cosine_betas)])
def test_the_schedule_is_built_from_the_config(tmp_path, monkeypatch, name, builder):
    x, y = problem()
    built, real = [], train_mod.make_schedule
    monkeypatch.setattr(train_mod, "make_schedule", lambda betas: built.append(np.array(betas)) or real(betas))
    train(replace(TINY, schedule=name, steps=1, ckpt_every=1), x, y, tmp_path / "run")
    assert len(built) == 1 and built[0].tobytes() == builder(1000).tobytes()  # 1000 steps, as in the design


def test_the_flow_objective_builds_no_schedule(tmp_path, monkeypatch):
    x, y = problem()

    def refuse(betas):
        raise AssertionError("flow matching needs no noise schedule")

    monkeypatch.setattr(train_mod, "make_schedule", refuse)
    train(replace(TINY, objective="flow", steps=1, ckpt_every=1), x, y, tmp_path / "run")


def test_gradients_are_cleared_after_every_step(tmp_path):
    x, y = problem()
    result = train(TINY, x, y, tmp_path / "run")
    assert all(p.grad is None or not np.any(p.grad) for p in result.model.parameters())


def test_each_ema_gets_its_own_decay(tmp_path):
    x, y = problem()
    result = train(replace(TINY, ema_decays=(0.5, 0.9)), x, y, tmp_path / "run")
    assert {d: e.decay_max for d, e in result.emas.items()} == {0.5: 0.5, 0.9: 0.9}
    assert {d: e.decay_max for d, e in load_run(tmp_path / "run").emas.items()} == {0.5: 0.5, 0.9: 0.9}


def test_the_checkpoint_is_synced_before_it_replaces_the_old_one(tmp_path, monkeypatch):
    x, y = problem()
    events, real_replace, real_fsync = [], os.replace, os.fsync

    def replace_(src, dst):
        events.append(("replace", Path(src).name))
        return real_replace(src, dst)

    def fsync_(fd):
        events.append(("fsync", ""))
        return real_fsync(fd)

    monkeypatch.setattr(train_mod.os, "replace", replace_)
    monkeypatch.setattr(train_mod.os, "fsync", fsync_)
    train(TINY, x, y, tmp_path / "run")
    assert all(events[i - 1] == ("fsync", "") for i, e in enumerate(events) if e[0] == "replace"), events
    assert sorted(n for kind, n in events if kind == "replace") == ["ckpt.npz.tmp", "ckpt.npz.tmp", "config.json.tmp"]
    assert sum(1 for kind, _ in events if kind == "fsync") == 13  # the config, ten log rows and two checkpoints


@pytest.mark.parametrize("bad", [
    "label 3", "label -1", "float labels", "bool labels", "2-d labels", "short labels", "wrong channels", "wrong size",
    "integer images", "nan image", "inf image", "no images", "3-d images", "scalar images", "scalar labels",
])
def test_bad_data_is_rejected_up_front(tmp_path, bad):
    x, y = problem()
    if bad == "label 3":
        y = y.copy()
        y[5] = 3
    elif bad == "label -1":
        y = y.copy()
        y[5] = -1
    elif bad == "float labels":
        y = y.astype(np.float32)
    elif bad == "bool labels":
        y = y.astype(bool)
    elif bad == "inf image":
        x = x.copy()
        x[3, 0, 0, 0] = np.inf
    elif bad == "2-d labels":
        y = y[:, None]
    elif bad == "short labels":
        y = y[:-1]
    elif bad == "wrong channels":
        x = np.repeat(x, 3, axis=1)
    elif bad == "wrong size":
        x = x[:, :, :4, :4]
    elif bad == "integer images":
        x = (x * 100).astype(np.int64)
    elif bad == "nan image":
        x = x.copy()
        x[3, 0, 0, 0] = np.nan
    elif bad == "no images":
        x, y = x[:0], y[:0]
    elif bad == "3-d images":
        x = x[:, 0]
    elif bad == "scalar images":
        x = np.float32(0.5)
    elif bad == "scalar labels":
        y = np.int64(1)
    own = ("images must have shape" if bad in ("wrong channels", "wrong size", "no images", "3-d images", "scalar images")
           else "images must be floating point" if bad == "integer images"
           else "images contain NaN or infinity" if bad in ("nan image", "inf image")
           else r"labels must lie in \[0, 3\)" if bad in ("label 3", "label -1")
           else "labels must be one integer per image")
    calls = []
    with pytest.raises(ValueError, match=own):  # our own message, not whatever NumPy raises first
        train(TINY, x, y, tmp_path / "run", on_step=lambda i, loss: calls.append(i))
    assert calls == [] and not (tmp_path / "run").exists()  # nothing was created


def test_bad_labels_leave_an_existing_run_untouched(tmp_path):
    x, y = problem()
    run = tmp_path / "run"
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(6))
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    bad = y.copy()
    bad[0] = -1
    with pytest.raises(ValueError, match="labels must lie in"):
        train(TINY, x, bad, run)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


def test_the_label_error_names_the_range(tmp_path):
    x, y = problem()
    y[0] = 3
    with pytest.raises(ValueError, match=r"labels must lie in \[0, 3\)"):
        train(TINY, x, y, tmp_path / "run")


def test_the_data_is_not_modified(tmp_path):
    x, y = problem()
    x0, y0 = x.copy(), y.copy()
    train(TINY, x, y, tmp_path / "run")
    assert x.tobytes() == x0.tobytes() and y.tobytes() == y0.tobytes()


def test_unsigned_labels_are_accepted(tmp_path):
    x, y = problem()
    result = train(replace(TINY, steps=2, ckpt_every=2), x, y.astype(np.uint8), tmp_path / "run")
    assert math.isfinite(result.last_loss)


def test_float64_images_are_accepted(tmp_path):
    x, y = problem()
    result = train(replace(TINY, steps=2, ckpt_every=2), x.astype(np.float64), y, tmp_path / "run")
    assert math.isfinite(result.last_loss)


def test_the_logged_learning_rate_follows_warmup_then_cosine(tmp_path):
    x, y = problem()
    train(TINY, x, y, tmp_path / "run")
    for r in rows(tmp_path / "run"):
        assert r["lr"] == cosine_lr(r["step"], 2e-3, 2, 10)
    lrs = [r["lr"] for r in rows(tmp_path / "run")]
    assert lrs[0] == 1e-3 and lrs[1] == 2e-3 and lrs[2] == 2e-3 and all(a > b for a, b in zip(lrs[2:], lrs[3:]))


def test_the_log_has_the_documented_fields_and_finite_numbers(tmp_path):
    x, y = problem()
    train(TINY, x, y, tmp_path / "run")
    for i, r in enumerate(rows(tmp_path / "run")):
        assert set(r) == {"step", "loss", "lr", "grad_norm", "seconds"} and r["step"] == i
        assert all(math.isfinite(r[k]) for k in ("loss", "lr", "grad_norm", "seconds")) and r["grad_norm"] > 0 and r["seconds"] >= 0


def test_the_text_files_use_plain_newlines_on_every_platform(tmp_path):
    x, y = problem()
    train(TINY, x, y, tmp_path / "run")
    assert (tmp_path / "run" / "log.jsonl").read_bytes().endswith(b"\n")
    for name in ("log.jsonl", "config.json"):
        assert b"\r" not in (tmp_path / "run" / name).read_bytes(), name


def test_log_every_and_ckpt_every_are_honoured(tmp_path):
    x, y = problem()
    cfg = replace(TINY, steps=7, log_every=3, ckpt_every=5)
    train(cfg, x, y, tmp_path / "run")
    assert [r["step"] for r in rows(tmp_path / "run")] == [2, 5, 6]  # every third step and the last one
    assert meta(tmp_path / "run")["step"] == 7  # the last step is always checkpointed


def test_on_step_gets_every_step_and_its_loss(tmp_path):
    x, y = problem()
    seen = []
    train(TINY, x, y, tmp_path / "run", on_step=lambda i, loss: seen.append((i, loss)))
    assert [i for i, _ in seen] == list(range(10)) and [loss for _, loss in seen] == [r["loss"] for r in rows(tmp_path / "run")]


def test_the_config_is_written_next_to_the_run(tmp_path):
    x, y = problem()
    run = tmp_path / "deep" / "er" / "run"
    train(TINY, x, y, run)
    assert TrainConfig.from_json((run / "config.json").read_text()) == TINY
    assert TrainConfig.from_json(meta(run)["config"]) == TINY


def test_a_torn_last_log_line_and_a_missing_log_are_survived(tmp_path):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    run = tmp_path / "run"
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(6))
    with open(run / "log.jsonl", "ab") as f:
        f.write(b'{"step": 7, "lo')  # the process died in the middle of a line
    assert_same(a, train(TINY, x, y, run))
    assert [r["step"] for r in rows(run)] == list(range(10))
    run2 = tmp_path / "run2"
    with pytest.raises(KillRun):
        train(TINY, x, y, run2, on_step=kill_at(6))
    (run2 / "log.jsonl").unlink()
    assert_same(a, train(TINY, x, y, run2))
    assert [r["step"] for r in rows(run2)] == [5, 6, 7, 8, 9]  # only what this session wrote


def test_junk_in_the_log_is_dropped_before_appending(tmp_path):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    run = tmp_path / "run"
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(4))  # the checkpoint for step 5 is written, the log holds steps 0 to 4
    raw = (run / "log.jsonl").read_bytes()
    (run / "log.jsonl").write_bytes(raw + b'[1]\n7\n{"step": true}\n{"step": "3"}\n{"nostep": 1}\n\xff\xfe\n')
    assert_same(a, train(TINY, x, y, run))
    assert [r["step"] for r in rows(run)] == list(range(10))


def test_a_last_log_line_without_a_newline_is_not_glued_to_the_next(tmp_path):
    x, y = problem()
    a = train(TINY, x, y, tmp_path / "a")
    run = tmp_path / "run"
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(4))
    (run / "log.jsonl").write_bytes((run / "log.jsonl").read_bytes().rstrip(b"\n"))
    assert_same(a, train(TINY, x, y, run))
    assert [r["step"] for r in rows(run)] == list(range(10))


def test_the_same_seed_gives_the_same_run_and_another_seed_a_different_one(tmp_path):
    x, y = problem()
    a, b = train(TINY, x, y, tmp_path / "a"), train(TINY, x, y, tmp_path / "b")
    assert_same(a, b)
    assert weights_differ(a, train(replace(TINY, seed=1), x, y, tmp_path / "c"))


def test_flow_objective_trains_too(tmp_path):
    x, y = problem()
    a = train(replace(TINY, objective="flow"), x, y, tmp_path / "a")
    assert all(math.isfinite(r["loss"]) and r["loss"] > 0 for r in rows(tmp_path / "a")) and len(rows(tmp_path / "a")) == 10
    with pytest.raises(KillRun):
        train(replace(TINY, objective="flow"), x, y, tmp_path / "b", on_step=kill_at(6))
    assert_same(a, train(replace(TINY, objective="flow"), x, y, tmp_path / "b"))


def test_the_cosine_schedule_trains_too(tmp_path):
    x, y = problem()
    result = train(replace(TINY, schedule="cosine"), x, y, tmp_path / "run")
    assert all(math.isfinite(r["loss"]) for r in rows(tmp_path / "run")) and math.isfinite(result.last_loss)
    assert weights_differ(result, train(TINY, x, y, tmp_path / "linear"))  # a different schedule is a different run


def test_a_batch_of_one_trains_and_resumes(tmp_path):
    x, y = problem()
    for obj in ("eps", "flow"):
        cfg = replace(TINY, batch_size=1, objective=obj)
        a = train(cfg, x, y, tmp_path / f"a{obj}")
        assert all(math.isfinite(r["loss"]) for r in rows(tmp_path / f"a{obj}"))
        with pytest.raises(KillRun):
            train(cfg, x, y, tmp_path / f"b{obj}", on_step=kill_at(6))
        assert_same(a, train(cfg, x, y, tmp_path / f"b{obj}"))


def test_no_ema_decays_still_trains_and_resumes(tmp_path):
    x, y = problem()
    cfg = replace(TINY, ema_decays=())
    a = train(cfg, x, y, tmp_path / "a")
    with pytest.raises(KillRun):
        train(cfg, x, y, tmp_path / "b", on_step=kill_at(6))
    assert a.emas == {}
    assert_same(a, train(cfg, x, y, tmp_path / "b"))


def test_the_ema_follows_the_weights(tmp_path):
    x, y = problem()
    result = train(replace(TINY, ema_decays=(0.5,)), x, y, tmp_path / "run")
    ema = result.emas[0.5]
    assert ema.n == 10
    weights = result.model.state_dict()
    assert any(not np.array_equal(ema.shadow[k], weights[k]) for k in weights)  # lags behind
    assert all(np.isfinite(v).all() for v in ema.shadow.values())

def test_load_run_can_require_a_finished_run(tmp_path):
    x, y = problem()
    run = tmp_path / "run"
    with pytest.raises(KillRun):
        train(TINY, x, y, run, on_step=kill_at(6))  # the last checkpoint is at step 5 of 10
    assert load_run(run).config.steps == 10  # by default it returns whatever checkpoint is there
    with pytest.raises(ValueError, match="step 5 of 10"):
        load_run(run, require_complete=True)
    train(TINY, x, y, run)
    assert load_run(run, require_complete=True).model is not None
