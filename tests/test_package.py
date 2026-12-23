import re
from importlib.metadata import version
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"


def test_version_is_a_string():
    import scratchdiff

    assert isinstance(scratchdiff.__version__, str)


def test_scratchgpt_is_pinned_to_v1_0_0():
    assert version("scratchgpt") == "1.0.0"


def test_src_never_imports_torch():
    files = sorted(SRC.rglob("*.py"))
    assert files
    imports_torch = re.compile(r"^\s*(import torch|from torch)\b", re.MULTILINE)
    assert [f.name for f in files if imports_torch.search(f.read_text(encoding="utf-8"))] == []
