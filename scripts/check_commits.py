"""Fail if a commit has a non-noreply author email or an AI attribution line.

Usage: python scripts/check_commits.py <git range>    e.g. origin/main..HEAD
"""
import re
import subprocess
import sys

NOREPLY = "@users.noreply.github.com"
AI_LINE = re.compile(r"^\s*co-authored-by:.*(claude|anthropic)|generated with.*claude", re.I | re.M)


def check(commits) -> list[str]:
    problems = []
    for sha, email, message in commits:
        if not email.endswith(NOREPLY):
            problems.append(f"{sha[:7]} author email {email} is not a {NOREPLY} address")
        if AI_LINE.search(message):
            problems.append(f"{sha[:7]} message has an AI attribution line")
    return problems


def read(rev_range: str, cwd=None) -> list[tuple[str, str, str]]:
    out = subprocess.run(["git", "log", "--format=%H%x1f%ae%x1f%B%x1e", rev_range], cwd=cwd,
                         check=True, capture_output=True, text=True, encoding="utf-8").stdout
    rows = (r.strip("\n").split("\x1f", 2) for r in out.split("\x1e") if r.strip())
    return [(sha, email, message) for sha, email, message in rows]


def main(argv: list[str]) -> int:
    problems = check(read(argv[0]))
    print("\n".join(problems) or "ok: commit authors and messages")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
