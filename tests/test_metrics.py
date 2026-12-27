from dataclasses import replace

import numpy as np
import pytest
from test_train import KillRun

from experiments import metrics
from experiments.metrics import class_balanced, features, make_data, real_floor, score_run, score_samples
from experiments.mnist_classifier import train_classifier
from experiments.small import to_classifier_input
from scratchdiff import sample as sample_mod
from scratchdiff.evaluate import nn_report
from scratchdiff.nn import DiTConfig
from scratchdiff.train import TrainConfig, load_run, train

KEYS = {"fid_m", "class_accuracy", "nn_median", "nn_median_test", "nn_share_below_p1", "nn_p1_threshold"}
CFG = TrainConfig(
    model=DiTConfig(image_size=14, patch=2, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=10),
    steps=4, batch_size=4, ckpt_every=2, log_every=1, warmup=1, lr=2e-3, ema_decays=(0.9,),
)


def digits(per_class, seed=0):
    """Ten classes, each a bright bar on a different row, with noise: something a small net can tell apart."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.repeat(np.arange(10), per_class))
    x = np.full((len(y), 1, 14, 14), -1.0, dtype=np.float32)
    for i, c in enumerate(y):
        x[i, 0, c + 2:c + 4, 2:12] = 1.0
    return np.clip(x + 0.1 * rng.standard_normal(x.shape), -1.0, 1.0).astype(np.float32), y


@pytest.fixture(scope="module")
def raw():
    return digits(30, seed=1), digits(10, seed=2)  # (x_train, y_train), (x_test, y_test)


@pytest.fixture(scope="module")
def net(raw):
    (x, y), _ = raw
    return train_classifier(to_classifier_input(x), y, epochs=2)


@pytest.fixture(scope="module")
def data(raw):
    (x_train, y_train), (x_test, y_test) = raw
    return make_data(x_train, y_train, x_test, y_test, per_class=5, seed=0)


def make_run(path, cfg=CFG, kill_at=None, x=None, y=None):
    x, y = digits(8, seed=3) if x is None else (x, y)

    def hook(i, loss):
        if i == kill_at:
            raise KillRun

    if kill_at is None:
        return train(cfg, x, y, path)
    with pytest.raises(KillRun):
        train(cfg, x, y, path, on_step=hook)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    path = tmp_path_factory.mktemp("run") / "run"
    make_run(path)
    return path


def count_rows(monkeypatch):
    """The image rows every network call is asked for."""
    rows, real = [], sample_mod.model_fn_from

    def wrapped(model, chunk=256):
        fn = real(model, chunk)

        def counted(x, t, y):
            rows.append(len(x))
            return fn(x, t, y)

        return counted

    monkeypatch.setattr(sample_mod, "model_fn_from", wrapped)
    return rows


def test_features_have_128_columns(net):
    x28 = to_classifier_input(digits(2)[0])
    f = features(net, x28)
    assert f.shape == (20, 128) and np.isfinite(f).all()


@pytest.mark.parametrize("batch", [1, 7, 500])
def test_features_do_not_depend_on_the_batch_size(net, batch):
    x28 = to_classifier_input(digits(2)[0])
    assert np.allclose(features(net, x28, batch=batch), features(net, x28, batch=500), atol=1e-5)


def test_features_leave_the_net_in_the_mode_it_was_in(net):
    net.train()
    features(net, to_classifier_input(digits(1)[0]))
    assert net.training
    net.eval()


def test_features_refuse_14_by_14_where_28_by_28_is_expected(net):
    with pytest.raises(ValueError, match=r"\(N, 1, 28, 28\)"):
        features(net, digits(1)[0])


def test_the_reference_is_class_balanced():
    x, y = digits(30)
    rx, ry = class_balanced(x, y, per_class=7, seed=0)
    assert rx.shape == (70, 1, 14, 14) and rx.dtype == np.float32
    assert np.bincount(ry, minlength=10).tolist() == [7] * 10
    assert all(any(np.array_equal(img, row) for row in x[y == c]) for img, c in zip(rx[::7], ry[::7]))  # real images, right labels


def test_a_balanced_draw_is_repeatable_and_depends_on_the_seed():
    x, y = digits(30)
    a, b, c = (class_balanced(x, y, 7, seed=s)[0] for s in (0, 0, 1))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_a_balanced_draw_never_repeats_an_image():
    x = np.zeros((100, 1, 14, 14), dtype=np.float32)
    x[:, 0, 0, 0] = np.arange(100)  # a fingerprint per image
    y = np.arange(100) % 10
    rx, _ = class_balanced(x, y, per_class=4, seed=3)
    assert len(set(rx[:, 0, 0, 0].tolist())) == 40


def test_a_balanced_draw_needs_enough_images_of_every_class():
    x, y = digits(3)
    with pytest.raises(ValueError, match="class"):
        class_balanced(x, y, per_class=4, seed=0)


def test_make_data_builds_a_class_balanced_reference_from_the_test_set(raw, data):
    (x_train, y_train), (x_test, _) = raw
    assert data.ref14.shape == (50, 1, 14, 14) and np.bincount(data.y_ref, minlength=10).tolist() == [5] * 10
    assert np.array_equal(data.train14, x_train) and np.array_equal(data.y_train, y_train)
    assert all(any(np.array_equal(img, row) for row in x_test) for img in data.ref14)


def test_make_data_refuses_28_by_28_images(raw):
    (x_train, y_train), (x_test, y_test) = raw
    wide, y = np.zeros((300, 1, 28, 28), dtype=np.float32), np.arange(300) % 10
    with pytest.raises(ValueError, match="classifier only"):
        make_data(wide, y, x_test, y_test, per_class=5)
    with pytest.raises(ValueError, match="classifier only"):
        make_data(x_train, y_train, wide, y, per_class=5)


def test_score_samples_reports_every_number(net, data, raw):
    (_, _), (x_test, y_test) = raw
    r = score_samples(net, x_test, y_test, data.ref14, data.train14)
    assert set(r) == KEYS and all(type(v) is float for v in r.values())
    assert r["class_accuracy"] >= 0.9 and r["fid_m"] >= 0.0


def test_score_samples_is_deterministic(net, data, raw):
    (_, _), (x_test, y_test) = raw
    assert score_samples(net, x_test, y_test, data.ref14, data.train14) == score_samples(net, x_test, y_test, data.ref14, data.train14)


def test_score_samples_clips_out_of_range_pixels(net, data, raw):
    (_, _), (x_test, y_test) = raw
    wild = x_test.copy()
    wild[:, 0, 5, 5] = 3.0
    wild[:, 0, 6, 6] = -4.0
    copy = wild.copy()
    assert score_samples(net, wild, y_test, data.ref14, data.train14) == score_samples(net, np.clip(wild, -1.0, 1.0), y_test, data.ref14, data.train14)
    assert np.array_equal(wild, copy)  # the caller's array is not clipped in place


def test_real_test_digits_sit_near_the_training_set_and_noise_does_not(net, data, raw):
    (_, _), (x_test, y_test) = raw
    noise = np.random.default_rng(0).uniform(-1, 1, x_test.shape).astype(np.float32)
    real, fake = (score_samples(net, x, y_test, data.ref14, data.train14) for x in (x_test, noise))
    assert fake["fid_m"] > real["fid_m"] and fake["nn_median"] > real["nn_median"]


@pytest.mark.parametrize("bad", ["samples", "ref", "train"])
def test_score_samples_refuses_28_by_28_where_14_by_14_is_expected(net, data, raw, bad):
    (_, _), (x_test, y_test) = raw
    wide = np.zeros((len(x_test), 1, 28, 28), dtype=np.float32)
    samples, ref, train = (wide if bad == "samples" else x_test), (wide if bad == "ref" else data.ref14), (wide if bad == "train" else data.train14)
    with pytest.raises(ValueError, match="classifier only"):
        score_samples(net, samples, y_test, ref, train)


def test_score_samples_refuses_bad_labels_and_non_finite_pixels(net, data, raw):
    (_, _), (x_test, y_test) = raw
    with pytest.raises(ValueError, match="labels must be one per sample"):
        score_samples(net, x_test, y_test[:-1], data.ref14, data.train14)
    bad = x_test.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="samples14 must be finite"):
        score_samples(net, bad, y_test, data.ref14, data.train14)


def test_the_floor_is_below_the_score_of_noise_images(net, data):
    floor = real_floor(net, data.train14, data.y_train, data.ref14, n=50, seed=0)
    noise = np.random.default_rng(1).uniform(-1, 1, (50, 1, 14, 14)).astype(np.float32)
    assert 0.0 <= floor < score_samples(net, noise, np.arange(50) % 10, data.ref14, data.train14)["fid_m"]


def test_the_floor_is_repeatable_and_depends_on_the_seed(net, data):
    a, b, c = (real_floor(net, data.train14, data.y_train, data.ref14, n=50, seed=s) for s in (0, 0, 1))
    assert a == b and a != c


def test_the_floor_draws_n_images_class_matched(net, data, monkeypatch):
    sizes, per_class = [], []
    real_fid, real_draw = metrics.fid_m, metrics.class_balanced
    monkeypatch.setattr(metrics, "fid_m", lambda a, b: sizes.append((len(a), len(b))) or real_fid(a, b))
    monkeypatch.setattr(metrics, "class_balanced", lambda x, y, per, seed: per_class.append(per) or real_draw(x, y, per, seed))
    real_floor(net, data.train14, data.y_train, data.ref14, n=30, seed=0)
    assert per_class == [3] and sizes == [(50, 30)]  # the reference first, then 3 images of each class


@pytest.mark.parametrize("n", [0, 5, 25, -10])
def test_the_floor_needs_a_multiple_of_ten_images(net, data, n):
    with pytest.raises(ValueError, match="multiple of 10"):
        real_floor(net, data.train14, data.y_train, data.ref14, n=n, seed=0)


def test_the_floor_refuses_28_by_28_images(net, data):
    wide = np.zeros((300, 1, 28, 28), dtype=np.float32)
    with pytest.raises(ValueError, match="classifier only"):
        real_floor(net, wide, data.y_train, data.ref14, n=50, seed=0)


@pytest.mark.parametrize("guidance", [1.0, 2.0])
def test_score_run_counts_the_network_calls(net, data, run, monkeypatch, guidance):
    rows = count_rows(monkeypatch)
    r = score_run(run, 0.9, net, n=10, steps=4, sampler="ddim", eta=0.0, guidance=guidance, seed=0, data=data)
    assert sum(rows) == 10 * 4 * (2 if guidance != 1 else 1)
    assert KEYS <= set(r)


def test_score_run_is_repeatable_and_records_its_settings(net, data, run):
    kw = dict(n=10, steps=4, sampler="ddim", eta=0.0, guidance=1.0, seed=0, data=data)
    a, b, c = score_run(run, 0.9, net, **kw), score_run(run, 0.9, net, **kw), score_run(run, 0.9, net, **{**kw, "seed": 1})
    assert a == b and a["fid_m"] != c["fid_m"]
    assert {"n": 10, "steps": 4, "sampler": "ddim", "eta": 0.0, "guidance": 1.0, "seed": 0, "ema": 0.9}.items() <= a.items()


def test_score_run_can_use_the_raw_weights_and_puts_the_weights_back(net, data, run, monkeypatch):
    held = load_run(run)
    monkeypatch.setattr(metrics, "load_run", lambda *a, **k: held)
    before = {k: p.data.copy() for k, p in held.model.named_parameters()}
    raw_r = score_run(run, None, net, n=10, steps=4, sampler="ddim", eta=0.0, guidance=1.0, seed=0, data=data)
    ema_r = score_run(run, 0.9, net, n=10, steps=4, sampler="ddim", eta=0.0, guidance=1.0, seed=0, data=data)
    assert raw_r["ema"] is None and raw_r["fid_m"] != ema_r["fid_m"]
    assert all(np.array_equal(before[k], p.data) for k, p in held.model.named_parameters())  # the EMA was borrowed, not kept


def test_score_run_refuses_what_it_cannot_score_fairly(net, data, run, tmp_path):
    kw = dict(n=10, steps=4, sampler="ddim", eta=0.0, guidance=1.0, seed=0, data=data)
    with pytest.raises(ValueError, match="EMA"):
        score_run(run, 0.5, net, **kw)
    with pytest.raises(ValueError, match="multiple of 10"):
        score_run(run, 0.9, net, **{**kw, "n": 15})
    make_run(tmp_path / "half", kill_at=2)
    with pytest.raises(ValueError, match="stopped at step"):
        score_run(tmp_path / "half", 0.9, net, **kw)


def test_score_run_refuses_a_run_that_is_not_14_by_14(net, data, tmp_path):
    wide = replace(CFG, model=DiTConfig(image_size=28, patch=14, channels=1, d_model=16, n_layer=1, n_head=2, n_classes=10), steps=1)
    x, y = np.zeros((8, 1, 28, 28), dtype=np.float32), np.arange(8) % 10
    train(wide, x, y, tmp_path / "wide")
    with pytest.raises(ValueError, match="14 by 14"):
        score_run(tmp_path / "wide", 0.9, net, n=10, steps=4, sampler="ddim", eta=0.0, guidance=1.0, seed=0, data=data)

def test_a_balanced_draw_refuses_a_bad_count_or_mismatched_labels():
    x, y = digits(30)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="per_class"):
            class_balanced(x, y, per_class=bad, seed=0)
    with pytest.raises(ValueError, match="labels"):
        class_balanced(x, np.concatenate([y, y]), per_class=2, seed=0)


def test_empty_batches_are_refused(net, data):
    empty14, empty28 = np.zeros((0, 1, 14, 14), dtype=np.float32), np.zeros((0, 1, 28, 28), dtype=np.float32)
    with pytest.raises(ValueError, match="empty"):
        features(net, empty28)
    with pytest.raises(ValueError, match="samples14 is empty"):
        score_samples(net, empty14, np.zeros(0, dtype=int), data.ref14, data.train14)


def test_score_samples_takes_its_nearest_neighbour_numbers_from_the_report(net, data, raw):
    (_, _), (x_test, y_test) = raw
    r, nn = score_samples(net, x_test, y_test, data.ref14, data.train14), nn_report(x_test, data.train14, data.ref14)
    assert (r["nn_median"], r["nn_median_test"], r["nn_share_below_p1"], r["nn_p1_threshold"]) == (
        nn["median_samples"], nn["median_test"], nn["share_below_test_p1"], nn["test_p1"])
    assert r["nn_p1_threshold"] <= r["nn_median_test"]


def test_score_run_scores_samples_against_the_labels_generate_asked_for(net, data, run, monkeypatch):
    seen = []
    real = metrics.score_samples
    monkeypatch.setattr(metrics, "score_samples", lambda net, samples, labels, ref, train: seen.append(labels) or real(net, samples, labels, ref, train))
    score_run(run, 0.9, net, n=20, steps=4, sampler="ddim", eta=0.0, guidance=1.0, seed=0, data=data)
    assert np.array_equal(seen[0], np.arange(20) % 10)
