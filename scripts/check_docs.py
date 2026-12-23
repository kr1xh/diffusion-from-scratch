"""Fail if a markdown link or image points at a missing file, or a begin/end marker is unpaired.

Usage: python scripts/check_docs.py [files]    (default: README.md, REPORT.md and docs/*.md)
"""
import re
import sys
from pathlib import Path
from urllib.parse import unquote

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
MARKER = re.compile(r"<!--\s*([\w-]+):(begin|end)\s*-->")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)


def blank_code(text: str) -> str:
    return CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)  # keeps line numbers


def check(path: Path) -> list[str]:
    text = blank_code(Path(path).read_text(encoding="utf-8"))
    problems = []
    for number, line in enumerate(text.split("\n"), 1):
        for target in LINK.findall(line):
            if re.match(r"([a-z][a-z0-9+.-]*:|#)", target, re.I):
                continue
            local = unquote(re.split(r"[#?]", target)[0])
            if local and not (Path(path).parent / local).exists():
                problems.append(f"{path}:{number}: {local} does not exist")
    marks: dict[str, list[str]] = {}
    for name, kind in MARKER.findall(text):
        marks.setdefault(name, []).append(kind)
    problems += [f"{path}: marker {name} is not exactly one begin followed by one end"
                 for name, kinds in marks.items() if kinds != ["begin", "end"]]
    return problems


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent.parent
    files = [Path(a) for a in argv] or [p for p in [root / "README.md", root / "REPORT.md", *sorted((root / "docs").glob("*.md"))] if p.exists()]
    problems = [p for f in files for p in check(f)]
    print("\n".join(problems) or f"ok: {len(files)} markdown files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
