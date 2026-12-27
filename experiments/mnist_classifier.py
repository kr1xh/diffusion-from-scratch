"""A small MNIST classifier that scores generated digits.

Samples from the diffusion model are only as good as the label they carry, so a separate network reads each one back and
the pilot gate asks whether it names the requested class. The network is a PyTorch convnet: it is a measuring tool and
never part of the engine.

    python -m experiments.mnist_classifier --out-dir results
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from experiments.small import load_small, to_classifier_input
from scratchdiff.data import load_mnist, to_unit_range

FLOOR = 0.98  # the classifier must reach this on the MNIST test set before its verdicts count


class Net(nn.Module):
    """Two 3x3 convolutions, a max pool and two linear layers. Input (B, 1, 28, 28) in [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(1, 32, 3), nn.Conv2d(32, 64, 3)
        self.fc1, self.fc2 = nn.Linear(9216, 128), nn.Linear(128, 10)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """The 128 numbers the last layer reads (kept for a feature-space metric)."""
        x = F.max_pool2d(F.relu(self.conv2(F.relu(self.conv1(x)))), 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.features(x))


def _check(x: np.ndarray, y: np.ndarray) -> None:
    if x.ndim != 4 or x.shape[1:] != (1, 28, 28):
        raise ValueError(f"images must have shape (N, 1, 28, 28), got {x.shape}")
    if len(x) == 0:
        raise ValueError("no images to score: the set is empty")
    if y.shape != (len(x),):
        raise ValueError(f"labels must be one per image, got {y.shape} for {len(x)} images")
    if y.min() < 0 or y.max() > 9:
        raise ValueError("labels must lie in 0..9")
    if not np.isfinite(x).all():
        raise ValueError("images must be finite")


def class_accuracy(net: nn.Module, x: np.ndarray, y: np.ndarray, batch: int = 500) -> float:
    """Share of images the network assigns to their label. Pixels are clipped to [-1, 1] first, as a sampler would."""
    x, y = np.asarray(x), np.asarray(y)
    _check(x, y)
    was_training = net.training
    net.eval()
    hits = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.as_tensor(np.clip(x[i : i + batch], -1.0, 1.0), dtype=torch.float32)
            hits += int((net(xb).argmax(1).numpy() == y[i : i + batch]).sum())
    net.train(was_training)
    return hits / len(x)


test_accuracy = class_accuracy  # the same measure, named for the held-out test set


def train_classifier(x: np.ndarray, y: np.ndarray, seed: int = 0, epochs: int = 3, batch: int = 128) -> Net:
    """Adam at 1e-3 over shuffled minibatches. The seed fixes the initial weights and the batch order."""
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y)
    _check(x, y)
    with torch.random.fork_rng():  # leave the caller's global random state alone
        torch.manual_seed(seed)
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))
        net.train()
        for _ in range(epochs):
            order = torch.randperm(len(xt))
            for i in range(0, len(xt), batch):
                idx = order[i : i + batch]
                loss = F.cross_entropy(net(xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
    return net.eval()


def save(net: nn.Module, path: Path) -> None:
    torch.save(net.state_dict(), path)


def load(path: Path) -> Net:
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def main(argv=None, *, data=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments.mnist_classifier", description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--small", action="store_true",
                    help="train on the rounded 14 by 14 digits repeated 2 by 2 back to 28 by 28 (files classifier_small.*)")
    args = ap.parse_args(argv)
    if data is None and args.small:
        xs, y_train, xt, y_test = load_small(args.data_root)
        data = (to_classifier_input(xs), y_train, to_classifier_input(xt), y_test)
    elif data is None:
        m = load_mnist(args.data_root)
        data = (to_unit_range(m.x_train), m.y_train, to_unit_range(m.x_test), m.y_test)
    x_train, y_train, x_test, y_test = data
    stem = "classifier_small" if args.small else "classifier"
    t0 = time.perf_counter()
    net = train_classifier(x_train, y_train, seed=args.seed, epochs=args.epochs, batch=args.batch)
    seconds = time.perf_counter() - t0
    acc = test_accuracy(net, x_test, y_test)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save(net, args.out_dir / f"{stem}.pt")
    record = {"test_accuracy": acc, "floor": FLOOR, "epochs": args.epochs, "batch": args.batch, "seed": args.seed,
              "train_images": len(x_train), "test_images": len(x_test), "seconds": seconds, "torch": torch.__version__,
              "small": args.small}
    (args.out_dir / f"{stem}.json").write_text(json.dumps(record), encoding="utf-8")
    ok = acc >= FLOOR
    print(f"test accuracy {acc:.4f} after {args.epochs} epochs in {seconds:.0f} s (floor {FLOOR}) -> {'ok' if ok else 'BELOW FLOOR'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
