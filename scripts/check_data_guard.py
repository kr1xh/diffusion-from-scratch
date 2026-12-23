"""Fail if datasets, checkpoints, run outputs, weights, keys or env files are about to be committed.

One exception: the browser demo's weights in web/weights/ (.bin and .json, up to 8 MB per file).

Usage: python scripts/check_data_guard.py          (staged files)
       python scripts/check_data_guard.py --all    (every tracked file, used in CI)
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MB = 1024 * 1024
ALLOWED = [
    (re.compile(r"^web/weights/[^/]+\.(bin|json)$"), 8 * MB, "demo weights over 8 MB"),
]
BLOCKED = [
    (re.compile(r"(^|/)(data|results|models)/"), "data, results or models folder"),
    (re.compile(r"\.(npy|npz|pt|pth|ckpt|safetensors|bin)$", re.I), "checkpoint or weights"),
    (re.compile(r"(^|/)\.env"), "environment file"),
    (re.compile(r"\.(pem|key)$", re.I), "key file"),
]


def check(paths: list[str], size_of=os.path.getsize) -> list[str]:
    problems = []
    for raw in paths:
        p = raw.replace("\\", "/")
        allowed = next((a for a in ALLOWED if a[0].match(p)), None)
        if allowed:
            if size_of(raw) > allowed[1]:
                problems.append(f"{p}: {allowed[2]}")
            continue
        problems += [f"{p}: {why}" for rx, why in BLOCKED if rx.search(p)]
    return problems


def tracked(all_files: bool) -> list[str]:
    cmd = ["git", "ls-files"] if all_files else ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="check every tracked file, not just staged ones")
    paths = tracked(ap.parse_args(argv).all)
    problems = check(paths, size_of=lambda p: (REPO / p).stat().st_size)
    for problem in problems:
        print(f"blocked: {problem}", file=sys.stderr)
    if not problems:
        print("ok: no datasets, checkpoints, keys, env files or oversized files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
