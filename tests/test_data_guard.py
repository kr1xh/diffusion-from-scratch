import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_data_guard as guard  # noqa: E402

MB = 1024 * 1024


def sizes(**by_path):
    return lambda p: by_path.get(p, 0)


def test_code_docs_and_figures_pass():
    paths = ["README.md", "src/scratchdiff/nn.py", "docs/figures/study1_loss_gap.png", "tests/test_nn.py"]
    assert guard.check(paths, size_of=sizes()) == []


def test_datasets_checkpoints_and_run_outputs_are_blocked():
    for path in ["data/mnist/train-images-idx3-ubyte.gz", "models/run1/ckpt.npz", "results/pilot/sweep.json",
                 "x.npy", "x.npz", "w.pt", "w.pth", "w.ckpt", "w.safetensors", "w.bin"]:
        assert guard.check([path], size_of=sizes()), path


def test_env_files_and_keys_are_blocked():
    for path in [".env", "sub/.env.local", "id.pem", "deploy.key"]:
        assert guard.check([path], size_of=sizes()), path


def test_small_demo_weights_are_allowed():
    assert guard.check(["web/weights/model.bin"], size_of=sizes(**{"web/weights/model.bin": 8 * MB})) == []


def test_oversized_demo_weights_are_blocked():
    problems = guard.check(["web/weights/model.bin"], size_of=sizes(**{"web/weights/model.bin": 8 * MB + 1}))
    assert problems and "8 MB" in problems[0]


def test_weights_outside_the_demo_folder_are_blocked_even_when_small():
    assert guard.check(["web/model.bin"], size_of=sizes(**{"web/model.bin": 1}))


def test_an_env_file_hiding_in_the_demo_weights_folder_is_blocked():
    assert guard.check(["web/weights/.env"], size_of=sizes())


def test_windows_separators_are_normalised():
    assert guard.check(["data\\mnist\\x.gz"], size_of=sizes())
