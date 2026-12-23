import re
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)", re.MULTILINE)


def test_every_action_is_pinned_to_a_commit_so_a_moved_tag_cannot_change_what_runs():
    files = sorted(WORKFLOWS.glob("*.yml"))
    assert files
    unpinned = [f"{f.name}: {ref}" for f in files for ref in USES.findall(f.read_text(encoding="utf-8"))
                if not ref.startswith("./") and not re.fullmatch(r".+@[0-9a-f]{40}", ref)]
    assert unpinned == []
