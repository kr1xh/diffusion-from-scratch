import json

import numpy as np
import pytest
import torch

from experiments import mnist_classifier as clf


def images(n=64, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    x = rng.uniform(-1, 1, (n, 1, 28, 28)).astype(np.float32)
    x[np.arange(n), 0, y, :] = 1.0  # a bright row per class, so there is a signal to learn
    return x, y.astype(np.int64)


class Always(torch.nn.Module):
    """A stand-in network that predicts one class for everything and remembers what it was shown."""

    def __init__(self, cls=3):
        super().__init__()
        self.cls, self.seen = cls, []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        out = torch.zeros(len(x), 10)
        out[:, self.cls] = 1.0
        return out


def test_features_have_128_dimensions():
    net = clf.Net()
    assert net.features(torch.zeros(2, 1, 28, 28)).shape == (2, 128)
    assert net(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_the_layout_matches_the_plan():
    sizes = [tuple(p.shape) for p in clf.Net().parameters()]
    assert sizes == [(32, 1, 3, 3), (32,), (64, 32, 3, 3), (64,), (128, 9216), (128,), (10, 128), (10,)]


def test_class_accuracy_counts_matches():
    x = np.zeros((4, 1, 28, 28), np.float32)
    assert clf.class_accuracy(Always(3), x, np.array([3, 3, 1, 0])) == 0.5


def test_class_accuracy_clips_to_the_data_range_and_batches_the_same():
    x = np.full((5, 1, 28, 28), 7.0, np.float32)
    net = Always()
    clf.class_accuracy(net, x, np.zeros(5, np.int64), batch=2)
    assert [len(s) for s in net.seen] == [2, 2, 1]
    assert max(float(s.max()) for s in net.seen) == 1.0


@pytest.mark.parametrize("x,y,match", [
    (np.zeros((2, 28, 28), np.float32), np.zeros(2, np.int64), "shape"),
    (np.zeros((2, 1, 28, 28), np.float32), np.zeros(3, np.int64), "label"),
    (np.zeros((2, 1, 28, 28), np.float32), np.array([0, 10]), "label"),
    (np.full((2, 1, 28, 28), np.nan, np.float32), np.zeros(2, np.int64), "finite"),
    (np.zeros((0, 1, 28, 28), np.float32), np.zeros(0, np.int64), "empty"),
])
def test_bad_inputs_are_refused(x, y, match):
    with pytest.raises(ValueError, match=match):
        clf.class_accuracy(Always(), x, y)


def test_training_is_deterministic_for_a_seed():
    x, y = images()
    a = clf.train_classifier(x, y, seed=1, epochs=1, batch=16)
    b = clf.train_classifier(x, y, seed=1, epochs=1, batch=16)
    c = clf.train_classifier(x, y, seed=2, epochs=1, batch=16)
    sa, sb, sc = (n.state_dict() for n in (a, b, c))
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa)


def test_a_few_epochs_learn_the_toy_problem():
    x, y = images(200)
    net = clf.train_classifier(x, y, seed=0, epochs=6, batch=20)
    assert clf.test_accuracy(net, x, y) > 0.9


def test_the_trained_net_is_in_eval_mode():
    x, y = images(16)
    assert not clf.train_classifier(x, y, epochs=1, batch=16).training


def test_scoring_leaves_the_mode_the_net_was_in():
    x, y = images(4)
    net = Always()
    net.eval()
    clf.class_accuracy(net, x, y)
    assert not net.training
    net.train()
    clf.class_accuracy(net, x, y)
    assert net.training


def test_training_leaves_the_global_random_state_alone():
    x, y = images(16)
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    clf.train_classifier(x, y, epochs=1, batch=16)
    assert torch.equal(torch.rand(3), expected)


def test_a_relu_follows_the_first_convolution():
    torch.manual_seed(0)
    net = clf.Net()
    a, b = torch.rand(1, 1, 28, 28), torch.rand(1, 1, 28, 28)
    assert not torch.equal(net.features(a), net.features(b))  # the two images are told apart by default
    with torch.no_grad():
        net.conv1.weight.fill_(-1.0)
        net.conv1.bias.zero_()
    assert torch.equal(net.features(a), net.features(b))  # all-negative first layer, cut to zero, carries nothing on


def test_the_batch_order_is_shuffled_so_sorted_data_still_trains():
    x, y = images(200)
    order = np.argsort(y, kind="stable")
    net = clf.train_classifier(x[order], y[order], seed=0, epochs=6, batch=20)
    assert clf.test_accuracy(net, x, y) > 0.9


def test_save_and_load_round_trip(tmp_path):
    x, y = images(32)
    net = clf.train_classifier(x, y, seed=0, epochs=1, batch=16)
    clf.save(net, tmp_path / "net.pt")
    back = clf.load(tmp_path / "net.pt")
    assert all(torch.equal(v, back.state_dict()[k]) for k, v in net.state_dict().items())
    assert not back.training


def test_loading_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        clf.load(tmp_path / "nope.pt")


def test_cli_exits_nonzero_below_the_accuracy_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(clf, "test_accuracy", lambda *a, **k: 0.9)
    x, y = images(32)
    rc = clf.main(["--out-dir", str(tmp_path), "--epochs", "1"], data=(x, y, x, y))
    assert rc == 1
    assert json.loads((tmp_path / "classifier.json").read_text())["test_accuracy"] == 0.9  # the number is kept either way


def test_cli_exits_zero_at_the_floor_and_writes_both_files(tmp_path, monkeypatch):
    monkeypatch.setattr(clf, "test_accuracy", lambda *a, **k: 0.98)
    x, y = images(32)
    assert clf.main(["--out-dir", str(tmp_path), "--epochs", "1"], data=(x, y, x, y)) == 0
    assert (tmp_path / "classifier.pt").exists()
    clf.load(tmp_path / "classifier.pt")

def _small_data(n=16):
    rng = np.random.default_rng(0)
    return (rng.uniform(-1, 1, (n, 1, 14, 14)).astype(np.float32), rng.integers(0, 10, n).astype(np.int64),
            rng.uniform(-1, 1, (n // 2, 1, 14, 14)).astype(np.float32), rng.integers(0, 10, n // 2).astype(np.int64))


def test_small_flag_trains_and_scores_on_blocky_28_by_28_digits(tmp_path, monkeypatch):
    seen = {}

    def fake_train(x, y, **k):
        seen["train"] = x
        return clf.Net()

    def fake_accuracy(net, x, y, **k):
        seen["test"] = x
        return 0.99

    monkeypatch.setattr(clf, "load_small", lambda root: _small_data())
    monkeypatch.setattr(clf, "train_classifier", fake_train)
    monkeypatch.setattr(clf, "test_accuracy", fake_accuracy)
    assert clf.main(["--small", "--out-dir", str(tmp_path)]) == 0
    for x in seen.values():
        assert x.shape[1:] == (1, 28, 28)
        blocks = x.reshape(len(x), 1, 14, 2, 14, 2)
        assert (blocks == blocks[:, :, :, :1, :, :1]).all()


def test_small_cli_writes_its_own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(clf, "load_small", lambda root: _small_data())
    monkeypatch.setattr(clf, "test_accuracy", lambda *a, **k: 0.99)
    assert clf.main(["--small", "--out-dir", str(tmp_path), "--epochs", "1"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["classifier_small.json", "classifier_small.pt"]
    assert json.loads((tmp_path / "classifier_small.json").read_text())["small"] is True
    clf.load(tmp_path / "classifier_small.pt")


def test_small_cli_exits_nonzero_below_the_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(clf, "load_small", lambda root: _small_data())
    monkeypatch.setattr(clf, "test_accuracy", lambda *a, **k: 0.97)
    assert clf.main(["--small", "--out-dir", str(tmp_path), "--epochs", "1"]) == 1
    assert json.loads((tmp_path / "classifier_small.json").read_text())["test_accuracy"] == 0.97
