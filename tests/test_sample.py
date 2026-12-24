import subprocess
import sys
from dataclasses import replace

import matplotlib.image as mpimg
import numpy as np
import pytest
from helpers import randomize
from test_train import TINY, problem

from scratchdiff import sample as sample_mod
from scratchdiff.grid import save_grid
from scratchdiff.nn import DiT
from scratchdiff.predict import model_fn_from
from scratchdiff.sample import generate, main
from scratchdiff.schedule import cosine_betas, linear_betas, make_schedule
from scratchdiff.train import load_run, schedule_for, train
from scratchgpt.tensor import Tensor

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
UNSET = object()  # a fake sampler's default, so a test can tell "generate passed nothing" from any value
EPS = replace(TINY, steps=4, ckpt_every=2, ema_decays=(0.1, 0.3))
FLOW = replace(EPS, objective="flow")


def live_model(seed=0):
    rng = np.random.default_rng(seed)
    return randomize(DiT(TINY.model, rng=rng), rng)  # a fresh DiT answers 0, which would pass any check


def batch(n, seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 1, 8, 8)).astype(np.float32), rng.integers(0, 1000, n), rng.integers(0, 4, n)


def make_run(path, cfg):
    x, y = problem()
    return train(cfg, x, y, path)


@pytest.fixture(scope="module")
def eps_run(tmp_path_factory):
    run = tmp_path_factory.mktemp("eps") / "run"
    make_run(run, EPS)
    return run


@pytest.fixture(scope="module")
def flow_run(tmp_path_factory):
    run = tmp_path_factory.mktemp("flow") / "run"
    make_run(run, FLOW)
    return run


class Stub:
    """Stands in for a model: records what it was asked and answers through a graph that needs a gradient."""

    def __init__(self, dtype=np.float32):
        self.w, self.dtype, self.seen, self.last = Tensor(np.ones(1), requires_grad=True), dtype, [], None

    def __call__(self, x, t, y):
        self.seen.append((len(x), len(t), len(y)))
        self.last = Tensor(np.asarray(x, dtype=self.dtype)) * self.w
        return self.last


def pixels(path):
    return mpimg.imread(path)[..., 0]  # gray: red, green and blue agree


# model_fn_from

@pytest.mark.parametrize("chunk", [1, 2, 5, 7, 256])
def test_model_fn_from_gives_the_same_output_for_any_chunk_size(chunk):
    model, (x, t, y) = live_model(), batch(7)
    whole = model_fn_from(model, chunk=7)(x, t, y)
    assert np.abs(whole).max() > 1e-3 and not np.allclose(whole[0], whole[1])  # a constant output passes any chunking
    np.testing.assert_allclose(model_fn_from(model, chunk=chunk)(x, t, y), whole, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(whole, model(x, t, y).data, rtol=1e-5, atol=1e-6)  # and the plain call


def test_model_fn_from_splits_a_big_batch_into_chunks_of_at_most_256_by_default():
    stub = Stub()
    model_fn_from(stub)(*batch(600))
    assert stub.seen == [(256, 256, 256), (256, 256, 256), (88, 88, 88)]
    stub.seen.clear()
    model_fn_from(stub, chunk=3)(*batch(7))
    assert stub.seen == [(3, 3, 3), (3, 3, 3), (1, 1, 1)]


def test_model_fn_from_builds_no_graph():
    stub = Stub()
    out = model_fn_from(stub)(*batch(4))
    assert type(out) is np.ndarray and out.dtype == np.float32
    assert not stub.last.requires_grad  # the graph was never recorded


def test_model_fn_from_leaves_gradients_switched_on_even_when_the_model_raises():
    class Boom(Stub):
        def __call__(self, x, t, y):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        model_fn_from(Boom())(*batch(2))
    assert (Tensor(np.ones(1), requires_grad=True) * Tensor(np.ones(1), requires_grad=True)).requires_grad


def test_model_fn_from_returns_float32_whatever_the_model_computes_in():
    assert model_fn_from(Stub(np.float64))(*batch(3)).dtype == np.float32


@pytest.mark.parametrize("chunk", [0, -1, True, 1.5, "3", None])
def test_model_fn_from_rejects_a_bad_chunk(chunk):
    with pytest.raises(ValueError, match="chunk must be an integer of at least 1"):
        model_fn_from(Stub(), chunk=chunk)


@pytest.mark.parametrize("x, t, y", [
    (np.zeros((0, 1, 8, 8), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)),
    (np.float32(1.0), np.zeros(1, np.int64), np.zeros(1, np.int64)),
    (np.zeros((3, 1, 8, 8), np.float32), np.zeros(4, np.int64), np.zeros(3, np.int64)),
    (np.zeros((3, 1, 8, 8), np.float32), np.zeros(2, np.int64), np.zeros(3, np.int64)),
    (np.zeros((3, 1, 8, 8), np.float32), np.zeros(3, np.int64), np.zeros(4, np.int64)),
    (np.zeros((3, 1, 8, 8), np.float32), np.zeros(3, np.int64), np.zeros((3, 1), np.int64)),
], ids=["empty", "scalar", "t too long", "t too short", "y too long", "y two-dimensional"])
def test_model_fn_from_needs_one_timestep_and_label_for_every_image(x, t, y):
    stub = Stub()
    with pytest.raises(ValueError, match="at least one image"):
        model_fn_from(stub)(x, t, y)
    assert stub.seen == []  # refused before any model call


# save_grid

@pytest.mark.parametrize("name", ["grid.png", "grid.out", "grid"])
def test_save_grid_writes_a_png(tmp_path, name):
    out = tmp_path / name
    save_grid(np.zeros((4, 1, 8, 8), np.float32), out, nrow=2)
    assert out.read_bytes()[:8] == PNG_SIGNATURE  # whatever the file is called


def test_save_grid_lays_the_images_out_row_by_row_with_a_gray_gutter(tmp_path):
    ramp = np.arange(16, dtype=np.float32).reshape(4, 4) / 15 * 2 - 1  # differs along both axes
    images = np.zeros((5, 1, 4, 4), np.float32)
    images[0, 0] = ramp
    for i, v in enumerate([-0.5, 0.2, 0.6, 1.0], start=1):
        images[i] = v
    out = tmp_path / "grid.png"
    save_grid(images, out, nrow=3)
    px = pixels(out)
    assert px.shape == (2 * 5 + 1, 3 * 5 + 1)  # two rows of three tiles, one pixel of gutter around each

    def cell(r, c):
        return px[1 + 5 * r:1 + 5 * r + 4, 1 + 5 * c:1 + 5 * c + 4]

    np.testing.assert_allclose(cell(0, 0), (ramp + 1) / 2, atol=0.01)
    for (r, c), v in {(0, 1): 0.25, (0, 2): 0.6, (1, 0): 0.8, (1, 1): 1.0}.items():
        np.testing.assert_allclose(cell(r, c), v, atol=0.01)
    np.testing.assert_allclose(cell(1, 2), 0.5, atol=0.01)  # the missing sixth image is a gutter-gray tile
    for gutter in (px[0], px[:, 0], px[5], px[:, 5], px[-1], px[:, -1]):
        np.testing.assert_allclose(gutter, 0.5, atol=0.01)


def test_save_grid_shows_values_outside_the_range_as_black_or_white_and_leaves_the_input_alone(tmp_path):
    images = np.array([-5.0, 5.0], np.float64).reshape(2, 1, 1, 1)
    before = images.copy()
    save_grid(images, tmp_path / "grid.png", nrow=2)
    px = pixels(tmp_path / "grid.png")
    assert px[1, 1] == 0.0 and px[1, 3] == 1.0
    assert np.array_equal(images, before)


def test_save_grid_uses_one_row_when_nrow_exceeds_the_count(tmp_path):
    save_grid(np.zeros((2, 1, 4, 4), np.float32), tmp_path / "grid.png", nrow=5)
    assert pixels(tmp_path / "grid.png").shape == (1 * 5 + 1, 2 * 5 + 1)


def test_save_grid_creates_the_folder_and_replaces_an_old_file(tmp_path):
    out = tmp_path / "new" / "deeper" / "grid.png"
    save_grid(np.ones((1, 1, 4, 4), np.float32), out, nrow=1)
    save_grid(-np.ones((1, 1, 4, 4), np.float32), out, nrow=1)
    assert pixels(out)[1, 1] == 0.0


@pytest.mark.parametrize("images, nrow, message", [
    (np.zeros((2, 4, 4), np.float32), 1, "shape"),
    (np.zeros((2, 3, 4, 4), np.float32), 1, "shape"),
    (np.zeros((0, 1, 4, 4), np.float32), 1, "shape"),
    (np.zeros((2, 1, 4, 4), np.uint8), 1, "float"),
    (np.full((2, 1, 4, 4), np.nan, np.float32), 1, "finite"),
    (np.full((2, 1, 4, 4), np.inf, np.float32), 1, "finite"),
    (np.zeros((2, 1, 4, 4), np.float32), 0, "nrow"),
    (np.zeros((2, 1, 4, 4), np.float32), True, "nrow"),
    (np.zeros((2, 1, 4, 4), np.float32), 1.5, "nrow"),
])
def test_save_grid_rejects_bad_input_and_writes_nothing(tmp_path, images, nrow, message):
    with pytest.raises(ValueError, match=message):
        save_grid(images, tmp_path / "grid.png", nrow=nrow)
    assert not (tmp_path / "grid.png").exists()


# what the run hands to the sampler

def test_a_run_carries_its_config_with_it(eps_run):
    assert load_run(eps_run).config == EPS
    assert make_run(eps_run.parent / "again", EPS).config == EPS


def test_schedule_for_is_what_training_builds():
    assert np.array_equal(schedule_for(EPS).alpha_bar, make_schedule(linear_betas(1000)).alpha_bar)
    assert np.array_equal(schedule_for(replace(EPS, schedule="cosine")).alpha_bar, make_schedule(cosine_betas(1000)).alpha_bar)
    assert schedule_for(FLOW) is None


# generate

def test_generate_runs_every_sampler_of_its_objective_to_finite_float32_images():
    model = live_model()
    for cfg, sampler in ((EPS, "ddim"), (EPS, "ancestral"), (FLOW, "euler"), (FLOW, "midpoint")):
        out = generate(cfg, model, n=2, steps=3, guidance=1.0, sampler=sampler, eta=0.0, seed=0)
        assert out.shape == (2, 1, 8, 8) and out.dtype == np.float32 and np.isfinite(out).all(), sampler


def test_generate_is_repeatable_per_seed():
    model, kw = live_model(), dict(n=3, steps=3, guidance=1.0, sampler="ddim", eta=0.5)
    a, b, c = (generate(EPS, model, seed=s, **kw) for s in (4, 4, 5))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("cfg, sampler", [(EPS, "euler"), (EPS, "midpoint"), (FLOW, "ddim"), (FLOW, "ancestral"),
                                          (EPS, "heun")])
def test_generate_refuses_a_sampler_the_objective_cannot_use(cfg, sampler):
    with pytest.raises(ValueError, match=f"sampler {sampler!r}"):
        generate(cfg, live_model(), n=2, steps=2, guidance=1.0, sampler=sampler, eta=0.0, seed=0)


def test_generate_gives_the_ddim_sampler_the_labels_settings_and_the_training_schedule(monkeypatch):
    seen = {}

    def fake(model_fn, s, shape, y, steps, eta=0.0, rng=None, clip=UNSET, kind=UNSET):
        seen.update(s=s, shape=shape, y=y, steps=steps, eta=eta, rng=rng, clip=clip, kind=kind)
        return np.zeros(shape, np.float32)

    monkeypatch.setattr(sample_mod, "sample_ddim", fake)
    generate(EPS, live_model(), n=7, steps=5, guidance=1.0, sampler="ddim", eta=0.3, seed=9)
    assert seen["shape"] == (7, 1, 8, 8) and seen["steps"] == 5 and seen["eta"] == 0.3
    assert seen["y"].tolist() == [0, 1, 2, 0, 1, 2, 0]  # the labels cycle through the three classes
    assert seen["clip"] is UNSET and seen["kind"] is UNSET  # clipping and spacing stay the sampler's defaults
    assert seen["rng"].bit_generator.state == np.random.default_rng(9).bit_generator.state
    assert np.array_equal(seen["s"].alpha_bar, schedule_for(EPS).alpha_bar)
    generate(replace(EPS, schedule="cosine"), live_model(), n=2, steps=2, guidance=1.0, sampler="ddim", eta=0.0, seed=0)
    assert np.array_equal(seen["s"].alpha_bar, make_schedule(cosine_betas(1000)).alpha_bar)


def test_generate_gives_the_ancestral_sampler_the_schedule_and_no_step_count(monkeypatch):
    seen = {}

    def fake(model_fn, s, shape, y, rng, clip=UNSET):
        seen.update(s=s, shape=shape, y=y, rng=rng, clip=clip)
        return np.zeros(shape, np.float32)

    monkeypatch.setattr(sample_mod, "sample_ancestral", fake)
    generate(EPS, live_model(), n=4, steps=99, guidance=1.0, sampler="ancestral", eta=0.0, seed=2)
    assert seen["y"].tolist() == [0, 1, 2, 0] and seen["clip"] is UNSET
    assert seen["rng"].bit_generator.state == np.random.default_rng(2).bit_generator.state
    assert np.array_equal(seen["s"].alpha_bar, schedule_for(EPS).alpha_bar)


@pytest.mark.parametrize("name", ["sample_euler", "sample_midpoint"])
def test_generate_gives_the_flow_samplers_the_labels_steps_and_seed(monkeypatch, name):
    seen = {}

    def fake(velocity_fn, shape, y, steps, rng):
        seen.update(shape=shape, y=y, steps=steps, rng=rng)
        return np.zeros(shape, np.float32)

    monkeypatch.setattr(sample_mod, name, fake)
    generate(FLOW, live_model(), n=5, steps=6, guidance=1.0, sampler=name.removeprefix("sample_"), eta=0.0, seed=8)
    assert seen["shape"] == (5, 1, 8, 8) and seen["steps"] == 6 and seen["y"].tolist() == [0, 1, 2, 0, 1]
    assert seen["rng"].bit_generator.state == np.random.default_rng(8).bit_generator.state


def test_generate_guides_with_the_null_label_after_the_real_classes(monkeypatch):
    got, real = [], sample_mod.guided
    monkeypatch.setattr(sample_mod, "guided", lambda fn, scale, null: (got.append((scale, null)), real(fn, scale, null))[1])
    generate(EPS, live_model(), n=2, steps=2, guidance=2.5, sampler="ddim", eta=0.0, seed=0)
    assert got == [(2.5, 3)]


@pytest.mark.parametrize("guidance", [2.0, 0.5, 0.0])
def test_generate_refuses_guidance_on_a_run_that_never_dropped_its_labels(guidance):
    model, kw = live_model(), dict(n=2, steps=2, sampler="ddim", eta=0.0, seed=0)
    cfg = replace(EPS, p_uncond=0.0)
    with pytest.raises(ValueError, match="null label"):
        generate(cfg, model, guidance=guidance, **kw)  # any scale but 1 calls the model with the null label
    assert generate(cfg, model, guidance=1.0, **kw).shape == (2, 1, 8, 8)


@pytest.mark.parametrize("guidance", [float("nan"), -1.0])
def test_generate_names_a_bad_guidance_scale_before_the_label_dropout_problem(guidance):
    with pytest.raises(ValueError, match="scale must be"):
        generate(replace(EPS, p_uncond=0.0), live_model(), n=2, steps=2, guidance=guidance, sampler="ddim", eta=0.0,
                 seed=0)


@pytest.mark.parametrize("cfg, sampler, kw, message", [
    (EPS, "ddim", dict(eta=2.0), "eta must lie in"),
    (EPS, "ddim", dict(eta=-0.1), "eta must lie in"),
    (EPS, "ancestral", dict(eta=float("nan")), "eta must lie in"),
    (FLOW, "euler", dict(eta=5.0), "eta must lie in"),
    (FLOW, "euler", dict(eta=1.5), "eta must lie in"),  # ddim would catch these two itself; the other samplers cannot
    (FLOW, "midpoint", dict(eta=-0.1), "eta must lie in"),
    (EPS, "ancestral", dict(eta=-0.1), "eta must lie in"),
    (EPS, "ancestral", dict(eta=1.5), "eta must lie in"),
    (EPS, "ddim", dict(steps=0), "steps must be an integer of at least 1"),
    (EPS, "ancestral", dict(steps=-3), "steps must be an integer of at least 1"),
    (FLOW, "midpoint", dict(steps=0), "steps must be an integer of at least 1"),
])
def test_generate_checks_eta_and_steps_whichever_sampler_runs(cfg, sampler, kw, message):
    args = dict(n=2, steps=2, guidance=1.0, eta=0.0, seed=0) | kw
    with pytest.raises(ValueError, match=message):
        generate(cfg, live_model(), sampler=sampler, **args)


def test_generate_chunks_the_doubled_batch_that_guidance_makes():
    stub = Stub()
    generate(EPS, stub, n=200, steps=1, guidance=2.0, sampler="ddim", eta=0.0, seed=0)
    assert stub.seen == [(256, 256, 256), (144, 144, 144)]  # 200 images and their 200 null-label twins


# the command

@pytest.fixture(scope="module")
def rgb_run(tmp_path_factory):
    run = tmp_path_factory.mktemp("rgb") / "run"
    x, y = problem()
    train(replace(EPS, model=replace(EPS.model, channels=3)), np.repeat(x, 3, axis=1), y, run)
    return run


@pytest.mark.parametrize("n, size", [(6, (2 * 9 + 1, 3 * 9 + 1)), (2, (9 + 1, 2 * 9 + 1)), (7, (3 * 9 + 1, 3 * 9 + 1)),
                                     (1, (9 + 1, 9 + 1))])
def test_sample_cli_on_a_tiny_run(eps_run, tmp_path, capsys, n, size):
    out = tmp_path / "grid.png"
    assert main(["--run", str(eps_run), "--n", str(n), "--steps", "3", "--ema", "0.1", "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == PNG_SIGNATURE
    assert pixels(out).shape == size  # a row holds one image of each of the three classes
    assert str(out) in capsys.readouterr().out


def test_sample_cli_on_a_flow_run_defaults_to_euler_and_takes_midpoint(flow_run, tmp_path):
    for extra in ([], ["--sampler", "midpoint"]):
        out = tmp_path / "grid.png"
        assert main(["--run", str(flow_run), "--n", "3", "--steps", "2", "--ema", "0.3", "--out", str(out), *extra]) == 0
        assert out.read_bytes()[:8] == PNG_SIGNATURE
        out.unlink()


def test_sample_cli_makes_the_same_picture_for_the_same_seed(eps_run, tmp_path):
    a, b, c = (tmp_path / f"{n}.png" for n in "abc")
    base = ["--run", str(eps_run), "--n", "4", "--steps", "3", "--eta", "0.5", "--ema", "0.1"]
    assert main([*base, "--seed", "1", "--out", str(a)]) == main([*base, "--seed", "1", "--out", str(b)]) == 0
    assert main([*base, "--seed", "2", "--out", str(c)]) == 0
    assert np.array_equal(pixels(a), pixels(b)) and not np.array_equal(pixels(a), pixels(c))


def test_sample_cli_rejects_an_unknown_ema_value(eps_run, tmp_path, capsys):
    out = tmp_path / "grid.png"
    assert main(["--run", str(eps_run), "--ema", "0.5", "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert "0.5" in err and "0.1" in err and "0.3" in err and "none" in err  # says what the run does have
    assert not out.exists()


def fake_generate(calls):
    def fn(cfg, model, **kw):
        calls.append((cfg, {k: p.data.copy() for k, p in model.named_parameters()}, kw))
        return np.zeros((kw["n"], 1, 8, 8), np.float32)

    return fn


def test_sample_cli_samples_from_the_weights_the_ema_flag_names(eps_run, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sample_mod, "generate", fake_generate(calls))
    loaded = load_run(eps_run)
    raw = {k: p.data for k, p in loaded.model.named_parameters()}
    for flag, want in (("0.1", loaded.emas[0.1].shadow), ("0.3", loaded.emas[0.3].shadow), ("none", raw)):
        assert main(["--run", str(eps_run), "--ema", flag, "--out", str(tmp_path / "g.png")]) == 0
        got = calls[-1][1]
        assert got.keys() == want.keys() and all(np.array_equal(got[k], want[k]) for k in want), flag
    assert not all(np.array_equal(loaded.emas[0.1].shadow[k], raw[k]) for k in raw)  # so the three differ
    assert not all(np.array_equal(loaded.emas[0.1].shadow[k], loaded.emas[0.3].shadow[k]) for k in raw)


def test_sample_cli_hands_its_flags_to_generate_and_picks_the_sampler_from_the_objective(
        eps_run, flow_run, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sample_mod, "generate", fake_generate(calls))
    out = str(tmp_path / "g.png")
    assert main(["--run", str(eps_run), "--ema", "none", "--out", out]) == 0
    assert calls[-1][2] == dict(n=20, steps=50, guidance=1.0, sampler="ddim", eta=0.0, seed=0)
    assert calls[-1][0] == EPS
    assert main(["--run", str(flow_run), "--ema", "none", "--out", out]) == 0
    assert calls[-1][2]["sampler"] == "euler" and calls[-1][0] == FLOW
    flags = ["--n", "4", "--steps", "7", "--guidance", "1.5", "--eta", "0.5", "--seed", "3", "--sampler", "ancestral"]
    assert main(["--run", str(eps_run), "--ema", "none", "--out", out, *flags]) == 0
    assert calls[-1][2] == dict(n=4, steps=7, guidance=1.5, sampler="ancestral", eta=0.5, seed=3)
    assert main(["--run", str(flow_run), "--ema", "none", "--out", out, "--sampler", "midpoint"]) == 0
    assert calls[-1][2]["sampler"] == "midpoint"


def test_sample_cli_uses_the_0_999_ema_and_writes_grid_png_by_default(tmp_path, monkeypatch):
    run, calls = tmp_path / "run", []
    make_run(run, replace(EPS, ema_decays=(0.999,)))
    monkeypatch.setattr(sample_mod, "generate", fake_generate(calls))
    monkeypatch.chdir(tmp_path)
    assert main(["--run", str(run)]) == 0
    shadow = load_run(run).emas[0.999].shadow
    assert all(np.array_equal(calls[-1][1][k], shadow[k]) for k in shadow)
    assert (tmp_path / "grid.png").read_bytes()[:8] == PNG_SIGNATURE


@pytest.mark.parametrize("error", [FloatingPointError("model returned non-finite values at step 999"), OSError("disk full")])
def test_sample_cli_reports_a_failure_while_sampling_or_saving(eps_run, tmp_path, monkeypatch, capsys, error):
    def boom(*args, **kwargs):
        raise error

    monkeypatch.setattr(sample_mod, "generate", boom)
    assert main(["--run", str(eps_run), "--ema", "none", "--out", str(tmp_path / "g.png")]) == 1
    assert capsys.readouterr().err == f"error: {error}\n"


def test_sample_cli_refuses_before_sampling_what_the_picture_cannot_hold(rgb_run, eps_run, tmp_path, monkeypatch, capsys):
    def no_sampling(*args, **kwargs):
        raise AssertionError("sampled although the picture cannot be written")

    monkeypatch.setattr(sample_mod, "generate", no_sampling)
    out = tmp_path / "g.png"
    assert main(["--run", str(rgb_run), "--ema", "none", "--out", str(out)]) == 1
    assert "one-channel" in capsys.readouterr().err
    assert main(["--run", str(eps_run), "--ema", "none", "--out", str(tmp_path)]) == 1  # the path is a folder
    assert "is a folder" in capsys.readouterr().err
    assert not out.exists()


def test_sample_cli_says_how_many_steps_it_took(eps_run, tmp_path, capsys):
    base = ["--run", str(eps_run), "--ema", "none", "--n", "2", "--out", str(tmp_path / "g.png")]
    assert main([*base, "--steps", "3"]) == 0
    assert "(3 steps)" in capsys.readouterr().out
    assert main([*base, "--steps", "3", "--sampler", "ancestral"]) == 0  # all 1000, whatever --steps says
    assert "(1000 steps)" in capsys.readouterr().out


def test_sample_cli_says_so_when_the_run_has_no_checkpoint(tmp_path, capsys):
    assert main(["--run", str(tmp_path / "nothing"), "--out", str(tmp_path / "g.png")]) == 1
    assert "no checkpoint" in capsys.readouterr().err


@pytest.mark.parametrize("flags, message", [
    (["--n", "0"], "batch shape with positive sizes"), (["--steps", "0"], "steps must be an integer of at least 1"),
    (["--eta", "2"], "eta must lie in"), (["--eta", "nan"], "eta must lie in"),
    (["--guidance", "-1"], "scale must be"), (["--seed", "-1"], "non-negative"),
])
def test_sample_cli_reports_a_bad_number_and_writes_nothing(eps_run, tmp_path, capsys, flags, message):
    out = tmp_path / "g.png"
    assert main(["--run", str(eps_run), "--ema", "0.1", "--out", str(out), *flags]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err
    assert not out.exists()


def test_sample_cli_checks_eta_and_steps_whichever_sampler_runs(eps_run, flow_run, tmp_path, capsys):
    for run, sampler, flag, value, message in (
            (eps_run, "ancestral", "--eta", "nan", "eta must lie in"), (eps_run, "ancestral", "--steps", "-3", "steps must be"),
            (flow_run, "euler", "--eta", "5", "eta must lie in"), (flow_run, "midpoint", "--steps", "0", "steps must be")):
        assert main(["--run", str(run), "--ema", "none", "--sampler", sampler, flag, value,
                     "--out", str(tmp_path / "g.png")]) == 1
        assert message in capsys.readouterr().err, (sampler, flag)
    assert not (tmp_path / "g.png").exists()


def test_sample_cli_refuses_a_sampler_the_run_cannot_use(eps_run, flow_run, tmp_path, capsys):
    for run, sampler in ((eps_run, "euler"), (flow_run, "ddim")):
        assert main(["--run", str(run), "--ema", "none", "--sampler", sampler, "--out", str(tmp_path / "g.png")]) == 1
        assert f"sampler {sampler!r}" in capsys.readouterr().err
    assert not (tmp_path / "g.png").exists()


def test_sample_cli_refuses_guidance_on_a_run_trained_without_label_dropout(tmp_path, capsys):
    run = tmp_path / "run"
    make_run(run, replace(EPS, steps=2, ckpt_every=1, p_uncond=0.0))
    base = ["--run", str(run), "--ema", "none", "--n", "2", "--steps", "2", "--out", str(tmp_path / "g.png")]
    assert main([*base, "--guidance", "2"]) == 1
    assert "null label" in capsys.readouterr().err
    assert main(base) == 0


def test_sample_cli_makes_the_folder_for_the_picture(eps_run, tmp_path):
    out = tmp_path / "a" / "b" / "g.png"
    assert main(["--run", str(eps_run), "--ema", "none", "--n", "2", "--steps", "2", "--out", str(out)]) == 0
    assert out.exists()


def test_sample_cli_leaves_argument_mistakes_to_argparse(eps_run):
    for argv in ([], ["--run", str(eps_run), "--sampler", "heun"], ["--run", str(eps_run), "--ema", "abc"],
                 ["--run", str(eps_run), "--n", "2.5"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2, argv


def test_sample_runs_as_a_module():
    done = subprocess.run([sys.executable, "-m", "scratchdiff.sample", "--help"], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0 and "--run" in done.stdout
