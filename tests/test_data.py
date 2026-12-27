import gzip
import hashlib
import http.client
import shutil
import struct
import urllib.error
import urllib.request

import numpy as np
import pytest

from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from scratchdiff import data
from scratchdiff.data import (FILES, MIRRORS, Mnist, avg_pool_2x, ensure_mnist, load_mnist, main, parse_idx, pin, round_to_levels,
                              to_small, to_unit_range, upsample_2x)

NAMES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


def idx(arr):
    magic = {1: 2049, 3: 2051}[arr.ndim]
    return struct.pack(">I", magic) + b"".join(struct.pack(">I", d) for d in arr.shape) + arr.tobytes()


def make_mirror(tmp_path, name="mirror", n_train=5, n_test=3, labels=None, side=28, seed=0):
    """A folder of four small gzip idx files and the SHA-256 of each, so nothing here touches the network."""
    rng = np.random.default_rng(seed)
    arrays = {
        NAMES[0]: rng.integers(0, 256, size=(n_train, side, side), dtype=np.uint8),
        NAMES[1]: rng.integers(0, 10, size=n_train, dtype=np.uint8) if labels is None else labels,
        NAMES[2]: rng.integers(0, 256, size=(n_test, side, side), dtype=np.uint8),
        NAMES[3]: rng.integers(0, 10, size=n_test, dtype=np.uint8),
    }
    if len(arrays[NAMES[1]]):
        arrays[NAMES[1]][0] = 9  # the top label is present, so a limit of "below 9" is caught
    folder = tmp_path / name
    folder.mkdir()
    digests = {}
    for n, a in arrays.items():
        raw = gzip.compress(idx(a), mtime=0)
        (folder / n).write_bytes(raw)
        digests[n] = hashlib.sha256(raw).hexdigest()
    return folder, digests, arrays


def url(folder):
    return folder.as_uri() + "/"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def damage(path, how):
    raw = path.read_bytes()
    path.write_bytes({"truncated": raw[: len(raw) // 2], "tampered": raw[:-1] + bytes([raw[-1] ^ 1]), "empty": b"",
                      "extended": raw + b"x"}[how])


class Serve:
    """A response that hands out `chunks` one read1 call at a time and runs `between` on each call."""

    def __init__(self, chunks, between=lambda: None):
        self.chunks, self.between = list(chunks), between

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read1(self, n=-1):
        self.between()
        return self.chunks.pop(0) if self.chunks else b""


class Endless(Serve):
    def __init__(self):
        super().__init__([])
        self.served = 0

    def read1(self, n=-1):
        self.served += 1 << 16
        return b"x" * (1 << 16)


class FakeOpener:
    """Stands in for data._OPENER and records every request."""

    def __init__(self, respond):
        self.respond, self.calls = respond, []

    def open(self, u, **kwargs):
        self.calls.append((u, kwargs))
        return self.respond(u)


def one_file(tmp_path, raw=b"payload"):
    """A pinned file name and digest for `raw`, and the root to download into."""
    return {"one.gz": sha(raw)}, tmp_path / "data"


# parse_idx


def test_parse_idx_images_and_labels():
    images = np.random.default_rng(0).integers(0, 256, size=(2, 3, 4), dtype=np.uint8)
    labels = np.array([3, 1, 4, 1, 5], dtype=np.uint8)
    out_i, out_l = parse_idx(idx(images)), parse_idx(idx(labels))
    np.testing.assert_array_equal(out_i, images)
    np.testing.assert_array_equal(out_l, labels)
    assert out_i.dtype == np.uint8 and out_l.dtype == np.uint8 and out_i.flags.writeable


def test_parse_idx_accepts_an_empty_set():
    assert parse_idx(idx(np.zeros((0, 28, 28), dtype=np.uint8))).shape == (0, 28, 28)
    assert parse_idx(idx(np.zeros(0, dtype=np.uint8))).shape == (0,)


GOOD = idx(np.arange(12, dtype=np.uint8).reshape(2, 2, 3))


@pytest.mark.parametrize("raw,message", [
    (b"", "too short"),
    (b"\x00\x00\x08\x03", "header is truncated"),  # a magic and nothing else
    (b"\x00\x00\x08\x09" + b"\x00" * 8, "neither 2049"),  # an unknown magic
    (b"\x00\x00\x09\x01" + struct.pack(">I", 2) + b"\x00\x00", "neither 2049"),  # a label layout with another element type
    (struct.pack(">II", 2057, 2) + b"\x00\x00", "neither 2049"),  # an unknown magic with a well formed body
    (struct.pack(">IIIII", 2052, 1, 1, 1, 1) + b"\x00", "neither 2049"),  # four dimensions
    (GOOD[:-1], "body has"),  # one byte short
    (GOOD + b"\x00", "body has"),  # one byte too many
    (GOOD[:10], "header is truncated"),  # cut inside the header
    (struct.pack(">IIII", 2051, 2**32 - 1, 2**32 - 1, 2**32 - 1) + b"\x00" * 16, "body has"),  # claims far more than it holds
    (struct.pack(">II", 2049, 2**32 - 1) + b"\x00" * 16, "body has"),
    (struct.pack(">IIII", 2051, 2**21, 2**22, 2**21), "body has"),  # the product is 2**64, which wraps to 0 in int64
])
def test_parse_idx_rejects_bad_or_truncated_input(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_idx(raw)


# ensure_mnist


def test_ensure_mnist_downloads_verifies_and_is_idempotent(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    root = tmp_path / "data"
    assert ensure_mnist(root, [url(mirror)], digests) == root
    for n in NAMES:
        assert (root / n).read_bytes() == (mirror / n).read_bytes()
    assert not list(root.glob("*.part"))
    shutil.rmtree(mirror)  # a second call must not need the mirror
    assert ensure_mnist(root, [url(mirror)], digests) == root


@pytest.mark.parametrize("how", ["truncated", "tampered", "empty", "extended"])
def test_a_damaged_download_is_refused_and_leaves_nothing(tmp_path, how):
    mirror, digests, _ = make_mirror(tmp_path)
    damage(mirror / NAMES[0], how)
    root = tmp_path / "data"
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_mnist(root, [url(mirror)], {NAMES[0]: digests[NAMES[0]]})
    assert list(root.iterdir()) == []  # neither a temporary file nor a final one


def test_a_good_file_stays_when_a_later_one_is_damaged(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    damage(mirror / NAMES[3], "truncated")
    root = tmp_path / "data"
    with pytest.raises(ValueError, match=NAMES[3]):
        ensure_mnist(root, [url(mirror)], digests)
    assert sorted(p.name for p in root.iterdir()) == sorted(NAMES[:3])


def test_ensure_mnist_falls_back_to_the_next_mirror(tmp_path):
    bad, digests, _ = make_mirror(tmp_path, "bad")
    good, _, _ = make_mirror(tmp_path, "good")
    for n in NAMES:
        damage(bad / n, "tampered")
    root = tmp_path / "data"
    ensure_mnist(root, [url(tmp_path / "gone"), url(bad), url(good)], digests)
    for n in NAMES:
        assert (root / n).read_bytes() == (good / n).read_bytes()
    assert not list(root.glob("*.part"))


def test_every_kind_of_failure_moves_on_and_every_request_has_a_timeout(tmp_path, monkeypatch):
    mirror, digests, _ = make_mirror(tmp_path)
    real = data._OPENER

    def respond(u):
        if u.startswith("file:///first/"):
            raise http.client.IncompleteRead(b"ab", 10)
        if u.startswith("file:///second/"):
            raise TimeoutError("slow")
        return real.open(u, timeout=30)

    fake = FakeOpener(respond)
    monkeypatch.setattr(data, "_OPENER", fake)
    ensure_mnist(tmp_path / "data", ["file:///first/", "file:///second/", url(mirror)], digests)
    assert len(fake.calls) == 3 * len(NAMES)
    assert all(kwargs == {"timeout": 30} for _, kwargs in fake.calls)


def test_the_first_working_mirror_is_used_and_the_rest_are_left_alone(tmp_path, monkeypatch):
    a, digests, _ = make_mirror(tmp_path, "a")
    b, _, _ = make_mirror(tmp_path, "b")
    real = data._OPENER
    fake = FakeOpener(lambda u: real.open(u, timeout=30))
    monkeypatch.setattr(data, "_OPENER", fake)
    ensure_mnist(tmp_path / "data", [url(a), url(b)], digests)
    assert len(fake.calls) == len(NAMES) and all(u.startswith(url(a)) for u, _ in fake.calls)


def test_a_mirror_without_a_trailing_slash_works(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    ensure_mnist(tmp_path / "data", [url(mirror).rstrip("/")], digests)
    assert (tmp_path / "data" / NAMES[0]).is_file()


def test_an_oversized_response_is_refused_at_exactly_one_byte_over(tmp_path, monkeypatch):
    mirror, digests, _ = make_mirror(tmp_path)
    one = {NAMES[1]: digests[NAMES[1]]}
    size = (mirror / NAMES[1]).stat().st_size
    monkeypatch.setattr(data, "MAX_DOWNLOAD", size)
    assert ensure_mnist(tmp_path / "ok", [url(mirror)], one) == tmp_path / "ok"  # exactly at the limit
    monkeypatch.setattr(data, "MAX_DOWNLOAD", size - 1)
    with pytest.raises(ValueError, match="larger than"):
        ensure_mnist(tmp_path / "no", [url(mirror)], one)
    assert list((tmp_path / "no").iterdir()) == []


def test_an_endless_response_is_cut_off_at_the_limit(tmp_path, monkeypatch):
    files, root = one_file(tmp_path)
    stream = Endless()
    monkeypatch.setattr(data, "MAX_DOWNLOAD", 1_000_000)
    monkeypatch.setattr(data, "_OPENER", FakeOpener(lambda u: stream))
    with pytest.raises(ValueError, match="larger than"):
        ensure_mnist(root, ["file:///endless/"], files)
    assert 1_000_000 < stream.served <= 1_000_000 + (1 << 16)  # read until the limit, and not a chunk beyond it
    assert list(root.iterdir()) == []


def test_a_slow_response_is_cut_off_at_the_deadline(tmp_path, monkeypatch):
    files, root = one_file(tmp_path)
    stream, now = Endless(), iter(range(0, 10_000, 100))  # every look at the clock is 100 s later
    monkeypatch.setattr(data, "MAX_SECONDS", 200)
    monkeypatch.setattr(data, "monotonic", lambda: next(now))
    monkeypatch.setattr(data, "_OPENER", FakeOpener(lambda u: stream))
    with pytest.raises(ValueError, match="took longer than 200 seconds"):
        ensure_mnist(root, ["file:///slow/"], files)
    assert stream.served == 3 << 16  # the clock read 100 and exactly 200 (still allowed) before 300 crossed the limit
    assert list(root.iterdir()) == []


def test_the_data_is_flushed_and_synced_before_it_is_renamed(tmp_path, monkeypatch):
    raw = b"x" * 1000
    files, root = one_file(tmp_path, raw)
    events, real_fsync, real_replace = [], data.os.fsync, data.os.replace
    monkeypatch.setattr(data.os, "fsync", lambda fd: (events.append(("fsync", data.os.fstat(fd).st_size)), real_fsync(fd))[1])
    monkeypatch.setattr(data.os, "replace", lambda a, b: (events.append("replace"), real_replace(a, b))[1])
    monkeypatch.setattr(data, "_OPENER", FakeOpener(lambda u: Serve([raw])))
    ensure_mnist(root, ["file:///m/"], files)
    assert events == [("fsync", 1000), "replace"]  # the whole file had reached the OS when it was synced


def test_the_file_is_built_under_a_temporary_name_and_appears_only_when_whole(tmp_path, monkeypatch):
    raw = b"x" * 1000
    files, root = one_file(tmp_path, raw)
    seen = []
    monkeypatch.setattr(data, "_OPENER", FakeOpener(lambda u: Serve(
        [raw[:400], raw[400:]], lambda: seen.append((sorted(p.name for p in root.iterdir()))))))
    ensure_mnist(root, ["file:///m/"], files)
    assert len(seen) == 3 and all(len(names) == 1 and names[0].startswith("one.gz.") and names[0].endswith(".part") for names in seen)
    assert [p.name for p in root.iterdir()] == ["one.gz"] and (root / "one.gz").read_bytes() == raw


def test_an_interrupted_download_leaves_nothing(tmp_path, monkeypatch):
    files, root = one_file(tmp_path)
    calls = []

    def between():
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(data, "_OPENER", FakeOpener(lambda u: Serve([b"pay", b"load"], between)))
    with pytest.raises(KeyboardInterrupt):
        ensure_mnist(root, ["file:///m/"], files)
    assert list(root.iterdir()) == []


def test_a_file_that_appears_during_the_download_is_replaced_by_the_verified_one(tmp_path, monkeypatch):
    raw = b"payload"
    files, root = one_file(tmp_path, raw)
    monkeypatch.setattr(data, "_OPENER", FakeOpener(lambda u: Serve([raw], lambda: (root / "one.gz").write_bytes(b"junk"))))
    ensure_mnist(root, ["file:///m/"], files)
    assert (root / "one.gz").read_bytes() == raw and [p.name for p in root.iterdir()] == ["one.gz"]


def test_a_stale_or_planted_part_file_is_neither_used_nor_written(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    root = tmp_path / "data"
    root.mkdir()
    (root / (NAMES[0] + ".part")).write_bytes(b"PRECIOUS")
    (root / (NAMES[1] + ".part")).mkdir()
    ensure_mnist(root, [url(mirror)], digests)
    assert (root / (NAMES[0] + ".part")).read_bytes() == b"PRECIOUS" and (root / (NAMES[1] + ".part")).is_dir()
    assert (root / NAMES[0]).read_bytes() == (mirror / NAMES[0]).read_bytes()


def test_a_name_that_ends_in_part_does_not_collide_with_a_temporary_file(tmp_path):
    mirror, _, _ = make_mirror(tmp_path)
    (mirror / "x.part").write_bytes(b"one")
    (mirror / "x").write_bytes(b"two")
    root = tmp_path / "data"
    ensure_mnist(root, [url(mirror)], {"x.part": sha(b"one"), "x": sha(b"two")})
    assert (root / "x.part").read_bytes() == b"one" and (root / "x").read_bytes() == b"two"
    assert sorted(p.name for p in root.iterdir()) == ["x", "x.part"]


def test_a_cached_file_that_no_longer_matches_is_refused_and_kept(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    root = tmp_path / "data"
    ensure_mnist(root, [url(mirror)], digests)
    damage(root / NAMES[2], "tampered")
    before = (root / NAMES[2]).read_bytes()
    with pytest.raises(ValueError, match="pinned digest"):
        ensure_mnist(root, [url(mirror)], digests)
    assert (root / NAMES[2]).read_bytes() == before


def test_a_failure_message_cannot_carry_control_characters(tmp_path, monkeypatch):
    files, root = one_file(tmp_path)

    def respond(u):
        raise urllib.error.HTTPError(u, 404, "\x1b[2Jgone", {}, None)

    monkeypatch.setattr(data, "_OPENER", FakeOpener(respond))
    with pytest.raises(ValueError, match="could not download") as err:
        ensure_mnist(root, ["file:///m/"], files)
    assert str(err.value) == "could not download one.gz from any mirror (file:///m/: HTTP Error 404: \\x1b[2Jgone)"


def test_pin_cleans_a_failure_message_too(monkeypatch):
    def respond(u):
        raise urllib.error.HTTPError(u, 404, "\x1b[2Jgone", {}, None)

    monkeypatch.setattr(data, "_OPENER", FakeOpener(respond))
    with pytest.raises(ValueError, match="could not download") as err:
        pin(["file:///m/"], ["one.gz"])
    assert "\x1b" not in str(err.value) and "\\x1b[2Jgone" in str(err.value)


def test_redirects_may_only_lead_to_https():
    handlers = [h for h in data._OPENER.handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert len(handlers) == 1 and isinstance(handlers[0], data._HttpsOnlyRedirect)
    req = urllib.request.Request("https://example.com/a")
    for bad in ("http://example.com/a", "ftp://example.com/a", "file:///etc/passwd", "\x1b[2Jhttp://x/"):
        with pytest.raises(ValueError, match="refusing a redirect") as err:
            handlers[0].redirect_request(req, None, 302, "Found", {}, bad)
        assert "\x1b" not in str(err.value)
    ok = handlers[0].redirect_request(req, None, 302, "Found", {}, "https://other.example.com/a")
    assert ok.full_url == "https://other.example.com/a"


@pytest.mark.parametrize("name", [None, 5, "../evil.gz", "a/b.gz", "a\\b.gz", "..", ".", "", "C:\\evil.gz", "/etc/passwd", ".hidden",
                                  "a" * 129])
def test_a_file_name_that_could_leave_the_folder_is_refused(tmp_path, name):
    mirror, digests, _ = make_mirror(tmp_path)
    root = tmp_path / "data"
    with pytest.raises(ValueError, match="file name"):
        ensure_mnist(root, [url(mirror)], {name: digests[NAMES[0]]})
    assert not (tmp_path / "evil.gz").exists() and not root.exists()


def test_the_longest_allowed_file_name_works(tmp_path):
    mirror, _, _ = make_mirror(tmp_path)
    name = "a" * 128
    (mirror / name).write_bytes(b"ok")
    ensure_mnist(tmp_path / "data", [url(mirror)], {name: sha(b"ok")})
    assert (tmp_path / "data" / name).read_bytes() == b"ok"


@pytest.mark.parametrize("digest", ["", "abc", "g" * 64, "A" * 64, "a" * 63, "a" * 65, "a" * 64 + "\n", None, 5])
def test_a_malformed_digest_is_refused(tmp_path, digest):
    mirror, _, _ = make_mirror(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        ensure_mnist(tmp_path / "data", [url(mirror)], {NAMES[0]: digest})
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("mirrors", [
    [], (), "https://example.com/", [5], [None], [b"https://example.com/"], 7,
    ["http://example.com/"], ["ftp://example.com/"], ["example.com/"], [""], ["data:text/plain,hi"],
    ["https://"], ["https://[::1/"],  # no host, and an address that does not parse
    ["file:////host/share/"], ["file://host/share/"], ["file:\\\\host\\share\\"],  # a file: URL that could reach a network share
    ["https://user:secret@example.com/"],  # credentials in a URL
])
def test_bad_mirrors_are_refused_before_anything_happens(tmp_path, mirrors):
    with pytest.raises(ValueError, match="mirror") as err:
        ensure_mnist(tmp_path / "data", mirrors, {NAMES[0]: "a" * 64})
    assert not (tmp_path / "data").exists() and "secret" not in str(err.value)


def test_a_mirror_in_a_list_is_named_by_position(tmp_path):
    with pytest.raises(ValueError, match="mirror 1 must be"):
        ensure_mnist(tmp_path / "data", ["https://example.com/", "http://example.com/"], {NAMES[0]: "a" * 64})


@pytest.mark.parametrize("mirrors,message", [([], "non-empty list"), (["http://example.com/"], "must be an https"), ("x", "non-empty list")])
def test_pin_checks_its_mirrors_too(mirrors, message):
    with pytest.raises(ValueError, match=message):
        pin(mirrors, NAMES)


@pytest.mark.parametrize("files", [{}, None, [], ["one.gz"], "one.gz"])
def test_no_files_to_fetch_is_an_error(tmp_path, files):
    mirror, _, _ = make_mirror(tmp_path)
    with pytest.raises(ValueError, match="at least one file"):
        ensure_mnist(tmp_path / "data", [url(mirror)], files)
    with pytest.raises(ValueError, match="at least one file"):
        load_mnist(tmp_path / "data", [url(mirror)], files)


# load_mnist and to_unit_range


def test_load_mnist_returns_the_four_arrays(tmp_path):
    mirror, digests, arrays = make_mirror(tmp_path)
    out = load_mnist(tmp_path / "data", [url(mirror)], digests)
    assert isinstance(out, Mnist) and out._fields == ("x_train", "y_train", "x_test", "y_test")
    for got, name in zip(out, NAMES):
        np.testing.assert_array_equal(got, arrays[name])
        assert got.dtype == np.uint8


@pytest.mark.parametrize("kwargs", [
    dict(labels=np.zeros(4, dtype=np.uint8)),  # fewer labels than images
    dict(labels=np.array([0, 1, 2, 3, 10], dtype=np.uint8)),  # a label above nine
    dict(side=20),  # images that are not 28 by 28
    dict(n_train=0, n_test=0),  # no images at all
], ids=["fewer labels", "label above nine", "not 28 by 28", "empty"])
def test_load_mnist_rejects_inconsistent_files(tmp_path, kwargs):
    mirror, digests, _ = make_mirror(tmp_path, **kwargs)
    with pytest.raises(ValueError, match="MNIST"):
        load_mnist(tmp_path / "data", [url(mirror)], digests)


def test_load_mnist_refuses_images_where_labels_belong(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    swapped = gzip.compress(idx(np.zeros((5, 28, 28), dtype=np.uint8)), mtime=0)  # the same count as the labels
    (mirror / NAMES[1]).write_bytes(swapped)
    digests[NAMES[1]] = sha(swapped)
    with pytest.raises(ValueError, match="MNIST"):
        load_mnist(tmp_path / "data", [url(mirror)], digests)


def swap_in(mirror, digests, name, raw):
    (mirror / name).write_bytes(raw)
    digests[name] = sha(raw)  # the digest matches, so only the content can be at fault


def test_load_mnist_refuses_a_verified_file_that_is_not_gzip(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    swap_in(mirror, digests, NAMES[0], b"this is not gzip")
    with pytest.raises(ValueError, match="not a valid gzip"):
        load_mnist(tmp_path / "data", [url(mirror)], digests)


@pytest.mark.parametrize("how", ["cut off", "corrupt"])
def test_load_mnist_refuses_a_broken_gzip_stream(tmp_path, how):
    mirror, digests, _ = make_mirror(tmp_path)
    good = (mirror / NAMES[0]).read_bytes()
    broken = good[:-20] if how == "cut off" else good[:20] + bytes(b ^ 0xFF for b in good[20:60]) + good[60:]
    swap_in(mirror, digests, NAMES[0], broken)
    with pytest.raises(ValueError, match="not a valid gzip"):
        load_mnist(tmp_path / "data", [url(mirror)], digests)


def test_load_mnist_refuses_a_file_that_inflates_beyond_the_limit(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    swap_in(mirror, digests, NAMES[0], gzip.compress(b"\0" * (data.MAX_IDX_BYTES + 1000), compresslevel=1, mtime=0))
    with pytest.raises(ValueError, match="more than"):
        load_mnist(tmp_path / "data", [url(mirror)], digests)


def test_the_bytes_that_are_parsed_are_the_bytes_that_were_checked(tmp_path, monkeypatch):
    mirror, digests, _ = make_mirror(tmp_path)
    root = ensure_mnist(tmp_path / "data", [url(mirror)], digests)
    (root / NAMES[0]).write_bytes(gzip.compress(idx(np.zeros((5, 28, 28), dtype=np.uint8)), mtime=0))  # swapped after the check
    with pytest.raises(ValueError, match="pinned digest"):
        data._read_gz(root / NAMES[0], digests[NAMES[0]])
    monkeypatch.setattr(data, "MAX_DOWNLOAD", 10)
    with pytest.raises(ValueError, match="larger than"):
        data._read_gz(root / NAMES[1], digests[NAMES[1]])


def test_load_mnist_needs_all_four_files_and_downloads_nothing_without_them(tmp_path):
    mirror, digests, _ = make_mirror(tmp_path)
    with pytest.raises(ValueError, match="four MNIST files"):
        load_mnist(tmp_path / "data", [url(mirror)], {NAMES[0]: digests[NAMES[0]]})
    assert not (tmp_path / "data").exists()


def test_to_unit_range():
    x = np.array([[[0, 255], [128, 127]]], dtype=np.uint8)
    wide = np.zeros((2, 28, 28), dtype=np.uint8)
    wide[1] = 255
    out = to_unit_range(wide)
    assert out.dtype == np.float32 and out.shape == (2, 1, 28, 28) and out[0].max() == -1.0 and out[1].min() == 1.0
    np.testing.assert_allclose(to_unit_range(x)[0, 0], [[-1.0, 1.0], [128 / 127.5 - 1, 127 / 127.5 - 1]], rtol=0, atol=1e-6)
    assert to_unit_range(np.zeros((0, 28, 28), dtype=np.uint8)).shape == (0, 1, 28, 28)


@pytest.mark.parametrize("bad", [np.zeros((2, 28, 28), dtype=np.float32), np.zeros((2, 28, 28), dtype=np.int64),
                                 np.zeros((28, 28), dtype=np.uint8), np.zeros((2, 1, 28, 28), dtype=np.uint8)])
def test_to_unit_range_refuses_other_dtypes_and_shapes(bad):
    with pytest.raises(ValueError, match="uint8"):
        to_unit_range(bad)


# pooling to half size and back


def test_avg_pool_2x_halves_the_size_and_keeps_a_constant_image_constant():
    out = avg_pool_2x(np.full((3, 1, 28, 28), 0.25, dtype=np.float32))
    assert out.shape == (3, 1, 14, 14) and out.dtype == np.float32
    np.testing.assert_array_equal(out, np.full((3, 1, 14, 14), 0.25, dtype=np.float32))


def test_avg_pool_2x_turns_a_checkerboard_into_a_half():
    board = (np.indices((28, 28)).sum(axis=0) % 2).astype(np.float32)[None, None]
    np.testing.assert_allclose(avg_pool_2x(board), np.full((1, 1, 14, 14), 0.5), atol=1e-7)


def test_avg_pool_2x_averages_each_two_by_two_block():
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    np.testing.assert_allclose(avg_pool_2x(x)[0, 0], [[2.5, 4.5], [10.5, 12.5]])


def test_avg_pool_2x_keeps_pixels_inside_the_unit_range_and_channels_apart():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (4, 3, 8, 6)).astype(np.float32)
    out = avg_pool_2x(x)
    assert out.shape == (4, 3, 4, 3) and out.min() >= -1 and out.max() <= 1
    np.testing.assert_allclose(out[:, 1], avg_pool_2x(x[:, 1:2])[:, 0], atol=1e-7)


@pytest.mark.parametrize("bad", [np.zeros((28, 28), dtype=np.float32), np.zeros((2, 28, 28), dtype=np.float32),
                                 np.zeros((2, 1, 27, 28), dtype=np.float32), np.zeros((2, 1, 28, 7), dtype=np.float32)])
def test_the_pooling_helpers_refuse_shapes_they_cannot_halve_or_double(bad):
    with pytest.raises(ValueError):
        avg_pool_2x(bad)
    if bad.ndim != 4:
        with pytest.raises(ValueError):
            upsample_2x(bad)


def test_upsample_2x_repeats_each_pixel_into_a_two_by_two_block():
    x = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32)
    out = upsample_2x(x)
    assert out.shape == (1, 1, 4, 4) and out.dtype == np.float32
    np.testing.assert_array_equal(out[0, 0], [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]])


def test_upsampling_a_pooled_batch_gives_back_the_original_shape_and_pooling_it_again_changes_nothing():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (5, 1, 28, 28)).astype(np.float32)
    back = upsample_2x(avg_pool_2x(x))
    assert back.shape == x.shape
    np.testing.assert_allclose(avg_pool_2x(back), avg_pool_2x(x), atol=1e-7)


# the 256-level grid

LEVELS = to_unit_range(np.arange(256, dtype=np.uint8).reshape(1, 16, 16)).ravel()
UNIT = arrays(np.float32, st.integers(1, 40), elements=st.floats(-1, 1, width=32))


@given(UNIT)
def test_round_to_levels_lands_on_the_grid(x):
    assert np.isin(round_to_levels(x), LEVELS).all()


@given(UNIT)
def test_round_to_levels_moves_a_value_at_most_half_a_level(x):
    assert np.abs(round_to_levels(x) - x).max() <= 1 / 255 + 1e-6


@given(UNIT)
def test_round_to_levels_is_idempotent(x):
    once = round_to_levels(x)
    np.testing.assert_array_equal(round_to_levels(once), once)


def test_round_to_levels_keeps_both_ends_and_the_shape_and_dtype():
    x = np.array([[[[-1.0, 1.0], [0.0, 0.5]]]], dtype=np.float32)
    out = round_to_levels(x)
    assert out.shape == x.shape and out.dtype == np.float32
    assert out[0, 0, 0, 0] == -1.0 and out[0, 0, 0, 1] == 1.0


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1.001, -1.001])
def test_round_to_levels_refuses_nan_and_out_of_range(bad):
    with pytest.raises(ValueError):
        round_to_levels(np.array([0.0, bad], dtype=np.float32))


def test_to_small_has_shape_n_1_14_14_and_is_on_the_grid():
    x = np.random.default_rng(0).integers(0, 256, (3, 28, 28)).astype(np.uint8)
    out = to_small(x)
    assert out.shape == (3, 1, 14, 14) and out.dtype == np.float32
    assert np.isin(out, LEVELS).all()


def test_to_small_of_a_constant_digit_is_that_level():
    x = np.full((2, 28, 28), 200, dtype=np.uint8)
    np.testing.assert_array_equal(to_small(x), to_unit_range(x)[:, :, :14, :14])


def test_to_small_rounds_the_pooled_mean_of_a_block():
    x = np.zeros((1, 2, 2), dtype=np.uint8)
    x[0, 0, 0] = 3
    x[0, 0, 1] = 4  # block sum 7, mean 1.75 levels: nearest is level 2 (floor would give 1)
    assert to_small(x)[0, 0, 0, 0] == LEVELS[2]


@pytest.mark.parametrize("bad", [np.zeros((1, 27, 28), np.uint8), np.zeros((1, 28, 27), np.uint8), np.zeros((28, 28), np.uint8),
                                 np.zeros((1, 28, 28), np.float32)])
def test_to_small_refuses_odd_sizes_and_wrong_types(bad):
    with pytest.raises(ValueError):
        to_small(bad)


# pins


def test_the_pinned_digests_and_mirrors_look_right():
    assert tuple(FILES) == NAMES
    assert all(len(d) == 64 and set(d) <= set("0123456789abcdef") for d in FILES.values())
    assert len(set(FILES.values())) == 4
    assert len(MIRRORS) == 2 and len(set(MIRRORS)) == 2
    assert all(m.startswith("https://") and m.endswith("/") for m in MIRRORS)


def test_the_size_limits_leave_room_for_the_real_files():
    assert 9_912_422 <= data.MAX_DOWNLOAD <= 20_000_000  # the largest download, and the plan's cap
    assert 60_000 * 28 * 28 + 16 <= data.MAX_IDX_BYTES <= 128 * 1024 * 1024


def test_pin_returns_the_digests_when_the_mirrors_agree(tmp_path):
    a, digests, _ = make_mirror(tmp_path, "a")
    b, _, _ = make_mirror(tmp_path, "b")
    assert pin([url(a), url(b)], NAMES) == digests
    assert list(tmp_path.glob("*.part")) == []  # pinning writes nothing


def test_pin_stops_when_the_mirrors_disagree_and_names_the_file(tmp_path):
    a, _, _ = make_mirror(tmp_path, "a")
    b, _, _ = make_mirror(tmp_path, "b")
    damage(b / NAMES[2], "tampered")
    with pytest.raises(ValueError, match="disagree") as err:
        pin([url(a), url(b)], NAMES)
    assert NAMES[2] in str(err.value) and NAMES[0] not in str(err.value)


def test_pin_fails_when_a_mirror_cannot_be_reached(tmp_path):
    a, _, _ = make_mirror(tmp_path, "a")
    with pytest.raises(ValueError, match="could not download"):
        pin([url(a), url(tmp_path / "gone")], NAMES)


def test_pin_refuses_a_file_name_that_could_leave_the_folder(tmp_path):
    a, _, _ = make_mirror(tmp_path, "a")
    with pytest.raises(ValueError, match="file name"):
        pin([url(a)], ["../x"])


def test_the_command_line_pins_and_loads(tmp_path, monkeypatch, capsys):
    a, digests, _ = make_mirror(tmp_path, "a")
    b, _, _ = make_mirror(tmp_path, "b")
    monkeypatch.setattr(data, "MIRRORS", (url(a), url(b)))
    monkeypatch.setattr(data, "FILES", digests)
    assert main(["--pin"]) == 0
    out = capsys.readouterr().out
    assert all(n in out and d in out for n, d in digests.items())
    assert main(["--root", str(tmp_path / "data")]) == 0
    assert "5 train" in capsys.readouterr().out
    damage(b / NAMES[0], "tampered")
    assert main(["--pin"]) == 1
    assert "disagree" in capsys.readouterr().err


def test_the_command_line_defaults_to_a_data_folder(tmp_path, monkeypatch, capsys):
    a, digests, _ = make_mirror(tmp_path, "a")
    monkeypatch.setattr(data, "MIRRORS", (url(a),))
    monkeypatch.setattr(data, "FILES", digests)
    monkeypatch.chdir(tmp_path)
    assert main([]) == 0
    assert (tmp_path / "data" / NAMES[0]).is_file()
    assert "in data" in capsys.readouterr().out


def test_the_command_line_reports_a_folder_problem_instead_of_a_traceback(tmp_path, monkeypatch, capsys):
    a, digests, _ = make_mirror(tmp_path, "a")
    monkeypatch.setattr(data, "MIRRORS", (url(a),))
    monkeypatch.setattr(data, "FILES", digests)
    (tmp_path / "afile").write_text("x")
    assert main(["--root", str(tmp_path / "afile")]) == 1
    assert capsys.readouterr().err.strip() != ""
