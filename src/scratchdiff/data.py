"""MNIST with verified downloads.

A file is trusted only if its SHA-256 equals the pinned digest. Each download streams into a private temporary file
with a size and a time cap and is renamed into place after the check, so a truncated, tampered or oversized download
never leaves a final file. The digests in FILES were taken from both mirrors, which agreed on every file
(`python -m scratchdiff.data --pin`).
"""

import argparse
import gzip
import hashlib
import io
import math
import os
import re
import struct
import sys
import tempfile
import urllib.request
import zlib
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import BinaryIO, NamedTuple
from urllib.parse import urlparse

import numpy as np

MIRRORS: tuple[str, ...] = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
FILES: dict[str, str] = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
NAMES = tuple(FILES)
MAX_DOWNLOAD = 20_000_000  # bytes of one response; the largest file is 9.9 MB
MAX_SECONDS = 300  # for one response; the socket timeout alone lets a slow mirror trickle for ever
MAX_IDX_BYTES = 64 * 1024 * 1024  # bytes of one decompressed file; the largest is 47 MB
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class Mnist(NamedTuple):
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """A mirror may send us elsewhere, but only to another https address, never to http, ftp or a local file."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme != "https":
            raise ValueError(f"refusing a redirect to {_clean(newurl)}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HttpsOnlyRedirect)


def _clean(e) -> str:
    """Error text that is safe to print: a mirror controls the reason phrase, so control characters are escaped."""
    return ascii(str(e))[1:-1]


def parse_idx(raw: bytes) -> np.ndarray:
    """Images (magic 2051) become (N, H, W) uint8 and labels (magic 2049) become (N,) uint8."""
    if len(raw) < 4:
        raise ValueError("idx data is too short to hold a magic number")
    (magic,) = struct.unpack(">I", raw[:4])
    ndim = {2049: 1, 2051: 3}.get(magic)
    if ndim is None:
        raise ValueError(f"idx magic number {magic} is neither 2049 (labels) nor 2051 (images)")
    head = 4 + 4 * ndim
    if len(raw) < head:
        raise ValueError("idx header is truncated")
    shape = struct.unpack(f">{ndim}I", raw[4:head])
    expected = math.prod(shape)  # Python ints, so a hostile header cannot overflow before the size check
    if len(raw) - head != expected:
        raise ValueError(f"idx body has {len(raw) - head} bytes but the header describes {expected}")
    return np.frombuffer(raw, dtype=np.uint8, offset=head).reshape(shape).copy()


def to_unit_range(x: np.ndarray) -> np.ndarray:
    """uint8 (N, H, W) to float32 (N, 1, H, W) in [-1, 1]."""
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.ndim != 3:
        raise ValueError(f"expected a uint8 array of shape (N, H, W), got dtype {x.dtype} and shape {x.shape}")
    return (x.astype(np.float32) / np.float32(127.5) - np.float32(1.0))[:, None]


def _batch_of_images(x) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 4:
        raise ValueError(f"expected images of shape (N, C, H, W), got shape {x.shape}")
    return x


def avg_pool_2x(x: np.ndarray) -> np.ndarray:
    """(N, C, H, W) with even H and W to (N, C, H/2, W/2): the mean of each 2 by 2 block, in the input's dtype."""
    x = _batch_of_images(x)
    n, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError(f"height and width must be even to pool by 2, got {h} by {w}")
    return x.reshape(n, c, h // 2, 2, w // 2, 2).mean(axis=(3, 5), dtype=x.dtype)


def upsample_2x(x: np.ndarray) -> np.ndarray:
    """(N, C, H, W) to (N, C, 2H, 2W): each pixel repeated into a 2 by 2 block."""
    return np.repeat(np.repeat(_batch_of_images(x), 2, axis=2), 2, axis=3)


def round_to_levels(x: np.ndarray) -> np.ndarray:
    """float32 values in [-1, 1] moved to the nearest of the 256 grey levels, the grid `to_unit_range` produces."""
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all() or x.size and (x.min() < -1 - 1e-6 or x.max() > 1 + 1e-6):
        raise ValueError("expected finite values in [-1, 1]")
    k = np.clip(np.rint((x + np.float32(1.0)) * np.float32(127.5)), 0, 255).astype(np.float32)
    return k / np.float32(127.5) - np.float32(1.0)


def to_small(x: np.ndarray) -> np.ndarray:
    """uint8 (N, H, W) to float32 (N, 1, H/2, W/2): 2 by 2 average pooled, then rounded onto the 256 levels.

    A block mean that lands exactly on a half level goes whichever way float32 rounding sends it, so do not compare
    with an integer (sum + 2) // 4."""
    return round_to_levels(avg_pool_2x(to_unit_range(x)))


def _bad_mirror(m) -> bool:
    if not isinstance(m, str):
        return True
    try:
        p = urlparse(m)
    except ValueError:
        return True
    if "@" in p.netloc:  # no credentials in a URL that error messages may print
        return True
    if p.scheme == "https":
        return not p.netloc
    # file: exists for local test mirrors; an empty host and no leading // or \ keep it off network shares
    return not (p.scheme == "file" and not p.netloc and not p.path.startswith(("//", "\\")))


def _check_mirrors(mirrors) -> list[str]:
    if isinstance(mirrors, str) or not isinstance(mirrors, Sequence) or not mirrors:
        raise ValueError("mirrors must be a non-empty list of base URLs")
    for i, m in enumerate(mirrors):
        if _bad_mirror(m):
            raise ValueError(f"mirror {i} must be an https:// URL with a host, or a local file:// URL")
    return [m if m.endswith("/") else m + "/" for m in mirrors]


def _check_name(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"file name {name!r} is not a plain file name")  # no separators, no leading dot


def _check_files(files) -> dict[str, str]:
    if not isinstance(files, Mapping) or not files:
        raise ValueError("files must name at least one file")
    for name, digest in files.items():
        _check_name(name)
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise ValueError(f"digest for {name} must be 64 lowercase hex characters")
    return dict(files)


def _fetch(url: str, out: BinaryIO | None = None) -> str:
    """Stream `url` into `out` (if given), refusing more than MAX_DOWNLOAD bytes or MAX_SECONDS, and return its SHA-256."""
    h, total, deadline = hashlib.sha256(), 0, monotonic() + MAX_SECONDS
    with _OPENER.open(url, timeout=30) as resp:
        while chunk := resp.read1(1 << 16):  # read1 returns what has arrived, so the deadline is checked per chunk
            total += len(chunk)
            if total > MAX_DOWNLOAD:
                raise ValueError(f"response is larger than {MAX_DOWNLOAD} bytes")
            if monotonic() > deadline:
                raise ValueError(f"download took longer than {MAX_SECONDS} seconds")
            h.update(chunk)
            if out is not None:
                out.write(chunk)
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ensure_mnist(root: Path, mirrors: Sequence[str] = MIRRORS, files: Mapping[str, str] = FILES) -> Path:
    """Make sure every file in `files` is in `root` with its pinned digest, downloading what is missing."""
    mirrors, files = _check_mirrors(mirrors), _check_files(files)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, want in files.items():
        final = root / name
        if final.is_file():
            if _sha256_file(final) != want:
                raise ValueError(f"{final} does not match its pinned digest; delete it to download it again")
            continue
        errors = []
        for mirror in mirrors:
            fd, tmp = tempfile.mkstemp(dir=root, prefix=name + ".", suffix=".part")  # a name nobody else can predict
            try:
                with os.fdopen(fd, "wb") as out:
                    got = _fetch(mirror + name, out)
                    if got != want:
                        raise ValueError(f"SHA-256 mismatch, got {got[:12]} but expected {want[:12]}")
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(tmp, final)
                break
            except Exception as e:  # any failure moves on to the next mirror
                errors.append(f"{mirror}: {_clean(e)}")
            finally:
                with suppress(OSError):
                    os.unlink(tmp)  # gone already after a successful replace
        else:
            raise ValueError(f"could not download {name} from any mirror ({'; '.join(errors)})")
    return root


def _read_gz(path: Path, digest: str) -> bytes:
    """Read, verify and decompress one file from the same bytes, so a swap after the check cannot slip through."""
    with open(path, "rb") as f:
        raw = f.read(MAX_DOWNLOAD + 1)
    if len(raw) > MAX_DOWNLOAD:
        raise ValueError(f"{path.name} is larger than {MAX_DOWNLOAD} bytes")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path.name} does not match its pinned digest")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
            out = f.read(MAX_IDX_BYTES + 1)
    except (OSError, EOFError, zlib.error) as e:
        raise ValueError(f"{path.name} is not a valid gzip file: {_clean(e)}") from e
    if len(out) > MAX_IDX_BYTES:
        raise ValueError(f"{path.name} decompresses to more than {MAX_IDX_BYTES} bytes")
    return out


def load_mnist(root: Path, mirrors: Sequence[str] = MIRRORS, files: Mapping[str, str] = FILES) -> Mnist:
    files = _check_files(files)
    missing = [n for n in NAMES if n not in files]
    if missing:
        raise ValueError(f"files must include the four MNIST files, missing {missing}")
    root = ensure_mnist(root, mirrors, files)
    x_train, y_train, x_test, y_test = (parse_idx(_read_gz(root / n, files[n])) for n in NAMES)
    for x, y, split in ((x_train, y_train, "train"), (x_test, y_test, "test")):
        if x.ndim != 3 or x.shape[1:] != (28, 28) or y.ndim != 1:
            raise ValueError(f"MNIST {split} images must be (N, 28, 28) and labels (N,), got {x.shape} and {y.shape}")
        if len(x) != len(y):
            raise ValueError(f"MNIST {split} has {len(x)} images but {len(y)} labels")
        if len(x) == 0:
            raise ValueError(f"MNIST {split} is empty")
        if y.max() > 9:
            raise ValueError(f"MNIST {split} labels must lie in 0..9")
    return Mnist(x_train, y_train, x_test, y_test)


def pin(mirrors: Sequence[str], names: Sequence[str]) -> dict[str, str]:
    """Download every file from every mirror and return the digests, or raise if the mirrors disagree."""
    mirrors = _check_mirrors(mirrors)
    digests = {}
    for name in names:
        _check_name(name)
        seen = {}
        for mirror in mirrors:
            try:
                seen[mirror] = _fetch(mirror + name)
            except Exception as e:
                raise ValueError(f"could not download {name} from {mirror}: {_clean(e)}") from e
        if len(set(seen.values())) != 1:
            raise ValueError(f"the mirrors disagree on {name}: " + ", ".join(f"{m} {d[:12]}" for m, d in seen.items()))
        digests[name] = next(iter(seen.values()))
    return digests


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scratchdiff.data", description="Download and verify MNIST.")
    parser.add_argument("--pin", action="store_true", help="download every file from every mirror and print the digests")
    parser.add_argument("--root", default="data", help="folder for the verified files (default: data)")
    args = parser.parse_args(argv)
    try:
        if args.pin:
            for name, digest in pin(MIRRORS, tuple(FILES)).items():
                print(f"{name}  {digest}")
            print("the mirrors agree on every file")
            return 0
        mnist = load_mnist(Path(args.root), MIRRORS, FILES)
    except (ValueError, OSError) as e:
        print(_clean(e), file=sys.stderr)
        return 1
    print(f"{len(mnist.x_train)} train and {len(mnist.x_test)} test images in {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
