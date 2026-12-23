import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_commits  # noqa: E402

NOREPLY = "259591991+kr1xh@users.noreply.github.com"


def problems(email=NOREPLY, message="Add a thing\n\nBody."):
    return check_commits.check([("abc1234", email, message)])


def test_a_noreply_author_and_a_plain_message_pass():
    assert problems() == []


def test_a_personal_author_email_fails_and_names_the_commit():
    (found,) = problems(email="someone@gmail.com")
    assert "abc1234" in found and "noreply" in found


@pytest.mark.parametrize("message", [
    "Fix\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>",
    "Fix\n\nco-authored-by: Claude <x@example.com>",
    "Fix\n\nGenerated with [Claude Code](https://claude.com/claude-code)",
    "Fix\n\nCo-Authored-By: Anthropic bot <a@example.com>",
])
def test_ai_attribution_lines_fail(message):
    assert len(problems(message=message)) == 1


def test_a_human_co_author_and_the_word_claude_elsewhere_pass():
    assert problems(message="Rename claude_api helper\n\nCo-Authored-By: Sam <sam@users.noreply.github.com>") == []


def test_every_bad_commit_is_reported():
    commits = [("a1", "x@gmail.com", "m"), ("b2", NOREPLY, "m"), ("c3", NOREPLY, "Generated with Claude Code")]
    assert [p.split()[0] for p in check_commits.check(commits)] == ["a1", "c3"]


def test_read_returns_the_author_email_and_message_of_each_commit_in_a_range(tmp_path):
    def git(*args, **env):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True, env={**env, **_BASE}).stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "first", GIT_AUTHOR_EMAIL=NOREPLY, GIT_COMMITTER_EMAIL=NOREPLY)
    base = git("rev-parse", "HEAD")
    git("commit", "-q", "--allow-empty", "-m", "second\n\nbody", GIT_AUTHOR_EMAIL="p@gmail.com", GIT_COMMITTER_EMAIL=NOREPLY)
    ((sha, email, message),) = check_commits.read(f"{base}..HEAD", cwd=tmp_path)
    assert (email, message.strip()) == ("p@gmail.com", "second\n\nbody") and sha == git("rev-parse", "HEAD")


def test_main_exits_nonzero_when_a_commit_is_bad(tmp_path):
    env = {**_BASE, "GIT_AUTHOR_EMAIL": "p@gmail.com", "GIT_COMMITTER_EMAIL": "p@gmail.com"}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", "x"], cwd=tmp_path, check=True, env=env)
    script = Path(check_commits.__file__)
    done = subprocess.run([sys.executable, str(script), "HEAD"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 1 and "p@gmail.com" in done.stdout


_BASE = {"GIT_AUTHOR_NAME": "t", "GIT_COMMITTER_NAME": "t", "PATH": __import__("os").environ["PATH"],
         "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", ""), "HOME": __import__("os").environ.get("HOME", "")}
