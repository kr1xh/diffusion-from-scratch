import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_docs  # noqa: E402


def doc(tmp_path, text, name="REPORT.md"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_links_and_images_to_existing_files_pass(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "fig.png").write_bytes(b"x")
    (tmp_path / "other.md").write_text("x", encoding="utf-8")
    path = doc(tmp_path, "![a](docs/fig.png) and [b](other.md#section) and [c](docs/)")
    assert check_docs.check(path) == []


def test_a_missing_image_or_link_target_is_reported_with_the_line(tmp_path):
    path = doc(tmp_path, "ok\n![a](docs/gone.png)\n[b](missing.md)\n")
    found = check_docs.check(path)
    assert len(found) == 2 and "REPORT.md:2" in found[0] and "docs/gone.png" in found[0] and "REPORT.md:3" in found[1]


@pytest.mark.parametrize("target", ["https://example.com/x", "http://example.com", "mailto:a@b.c", "#section"])
def test_urls_and_anchors_are_not_checked(tmp_path, target):
    assert check_docs.check(doc(tmp_path, f"[x]({target})")) == []


def test_links_are_resolved_from_the_file_they_are_in(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.png").write_bytes(b"x")
    assert check_docs.check(doc(tmp_path, "![a](a.png)", name="docs/design.md")) == []


def test_links_inside_code_are_examples_and_are_ignored(tmp_path):
    text = "```\n[x](nowhere.md)\n```\nand `[y](nope.md)` inline"
    assert check_docs.check(doc(tmp_path, text)) == []


def test_a_marker_pair_must_be_complete_and_in_order(tmp_path):
    good = "<!-- study1:begin -->\ntable\n<!-- study1:end -->"
    assert check_docs.check(doc(tmp_path, good)) == []
    assert any("study1" in p for p in check_docs.check(doc(tmp_path, "<!-- study1:begin -->\n")))
    assert any("study1" in p for p in check_docs.check(doc(tmp_path, "<!-- study1:end -->\n<!-- study1:begin -->")))
    assert any("study1" in p for p in check_docs.check(doc(tmp_path, good + "\n" + good)))


def test_main_checks_the_given_files_and_exits_nonzero_on_a_problem(tmp_path, capsys):
    bad = doc(tmp_path, "[x](nope.md)")
    assert check_docs.main([str(bad)]) == 1 and "nope.md" in capsys.readouterr().out
    assert check_docs.main([str(doc(tmp_path, "fine", name="ok.md"))]) == 0


def test_line_numbers_stay_right_after_a_code_block(tmp_path):
    (found,) = check_docs.check(doc(tmp_path, "```\na\nb\n```\n[x](gone.md)\n"))
    assert "REPORT.md:5" in found


def test_percent_escapes_in_a_link_are_decoded(tmp_path):
    (tmp_path / "my file.png").write_bytes(b"x")
    assert check_docs.check(doc(tmp_path, "![a](my%20file.png)")) == []
