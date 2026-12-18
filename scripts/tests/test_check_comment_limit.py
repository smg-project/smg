"""Tests for scripts/check_comment_limit.py.

Every case runs against a throwaway repository built here: a base commit, and a head commit per
case. Nothing here touches the real repository.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1]
SCRIPT = SCRIPTS / "check_comment_limit.py"
REPOSITORY = SCRIPTS.parent
WORKFLOW = REPOSITORY / ".github" / "workflows" / "pr-test-rust.yml"
sys.path.insert(0, str(SCRIPTS))
# The loader variable a shared-libpython build needs in a child started with an environment built
# from scratch (see test_ci_version_only.py).
INTERPRETER_ENV = {
    name: os.environ[name]
    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
    if name in os.environ
}

import check_comment_limit as limit  # noqa: E402

LONG_DOC = "".join(f"/// Line {i}.\n" for i in range(30)) + "pub fn long() {}\n"
BASE = {"src/lib.rs": "pub fn one() {}\n", "src/long.rs": LONG_DOC, "README.md": "# x\n"}


class Tree:
    """A repository with the base files committed; ``head`` commits an edit and names it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "--quiet", "-b", "main")
        self.write(BASE)
        self.base = self.commit("the base")

    def git(self, *args: str) -> str:
        env = {
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "HOME": str(self.root),
            "PATH": "/usr/bin:/bin",
        }
        done = subprocess.run(
            ["git", *args], cwd=self.root, env=env, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def write(self, files: dict[str, str | None]) -> None:
        for path, content in files.items():
            file = self.root / path
            if content is None:
                file.unlink()
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content)

    def commit(self, subject: str) -> str:
        self.git("add", "-A")
        self.git("commit", "--quiet", "--allow-empty", "-m", subject)
        return self.git("rev-parse", "HEAD")

    def head(self, files: dict[str, str | None]) -> str:
        self.git("checkout", "--quiet", self.base)
        self.write(files)
        return self.commit("the head")

    def measure(self, files: dict[str, str | None]) -> limit.Result:
        return limit.measure(self.root, self.base, self.head(files))


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return Tree(tmp_path)


def functions(count: int, comments: int = 0) -> str:
    """``count`` code lines, the first ``comments`` of them after a one-line comment."""
    return "".join(
        ("// a note\n" if i < comments else "") + f"fn f{i}() {{}}\n" for i in range(count)
    )


def notes(count: int, start: int = 0) -> str:
    """``count`` comment lines in blocks of one, each before a code line."""
    return "".join(f"// note {i}\nconst C{i}: u8 = 0;\n" for i in range(start, start + count))


def block(prefix: str, count: int) -> str:
    return "".join(f"{prefix} Line {i}.\n" for i in range(count))


def run(tree: Tree, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    environment = {
        "PATH": os.environ["PATH"],
        "PYTHONDONTWRITEBYTECODE": "1",
        **INTERPRETER_ENV,
        **env,
    }
    return subprocess.run(
        [sys.executable, str(SCRIPT), "-C", str(tree.root), *args],
        capture_output=True,
        text=True,
        env=environment,
    )


# --- the amount ----------------------------------------------------------------------------


@pytest.mark.parametrize("comments,over", [(20, False), (21, True)])
def test_a_change_of_comments_alone_may_add_twenty_lines(tree, comments, over) -> None:
    tree.write({"src/lib.rs": functions(25)})
    tree.base = tree.commit("code")
    result = tree.measure({"src/lib.rs": functions(25, comments)})
    assert (result.comments_added, result.net_code) == (comments, 0)
    assert result.over_amount is over
    assert not result.blocks


@pytest.mark.parametrize("comments,over", [(30, False), (31, True)])
def test_a_hundred_code_lines_allow_ten_more(tree, comments, over) -> None:
    result = tree.measure({"src/new.rs": notes(comments) + functions(100 - comments)})
    assert (result.comments_added, result.net_code, result.allowance) == (comments, 100, 30)
    assert result.over_amount is over


def test_code_removed_allows_nothing_more(tree) -> None:
    tree.write({"src/lib.rs": functions(100)})
    tree.base = tree.commit("code")
    result = tree.measure({"src/lib.rs": notes(21)})
    assert result.net_code < 0
    assert result.allowance == limit.COMMENT_ALLOWANCE
    assert result.over_amount


def test_a_change_of_comments_alone_that_removes_lines_passes(tree) -> None:
    removed = tree.measure({"src/long.rs": "pub fn long() {}\n"})
    assert (removed.comments_added, removed.comments_removed) == (0, 30)
    assert not removed.over


def test_blank_lines_and_trailing_comments_are_not_comment_lines(tree) -> None:
    result = tree.measure({"src/new.rs": "\n\n" + "fn a() {} // trailing\n" * 3 + "\n"})
    assert (result.comments_added, result.files[0].code_added) == (0, 3)


def test_slashes_inside_strings_and_raw_strings_are_code(tree) -> None:
    raw = 'const RAW: &str = r#"\n' + "// not a comment\n" * 25 + '"#;\n'
    plain = 'const URL: &str = "https://example.invalid//path"; \n'
    result = tree.measure({"src/new.rs": raw + plain})
    assert result.comments_added == 0
    assert result.files[0].code_added == 28
    assert not result.over


def test_block_comments_count_by_their_lines_and_nest(tree) -> None:
    nested = "/* one\n   /* nested */\n   three\n   four\n   five\n   six */\nfn a() {}\n"
    result = tree.measure({"src/new.rs": nested})
    assert result.comments_added == 6
    assert [(b.style, b.length) for b in result.blocks] == [("//", 6)]
    header = "/*!\n" + "".join(f" * {i}\n" for i in range(23)) + " */\n"
    assert not tree.measure({"src/new.rs": header + "fn a() {}\n"}).blocks


def test_a_kept_line_whose_kind_changes_counts_as_removed_and_added(tree) -> None:
    example = "".join(f"/// let x{i} = {i};\n" for i in range(21))
    fenced = "/// ```\n" + example + "/// ```\npub fn a() {}\n"
    tree.write({"src/lib.rs": fenced})
    tree.base = tree.commit("an example")
    unfenced = tree.measure({"src/lib.rs": example + "pub fn a() {}\n"})
    assert (unfenced.comments_added, unfenced.comments_removed) == (21, 0)
    assert unfenced.over_amount
    tree.write({"src/lib.rs": example + "pub fn a() {}\n"})
    tree.base = tree.commit("no example")
    fenced_again = tree.measure({"src/lib.rs": fenced})
    assert (fenced_again.comments_added, fenced_again.comments_removed) == (0, 21)


# --- the length of a block -----------------------------------------------------------------


@pytest.mark.parametrize("prefix", ["//!", "///", "//"])
def test_a_block_may_be_as_long_as_its_cap_and_no_longer(tree, prefix) -> None:
    cap = limit.BLOCK_CAPS[prefix]
    at_cap = tree.measure({"src/new.rs": block(prefix, cap) + "fn a() {}\n"})
    assert at_cap.blocks == []
    over = tree.measure({"src/new.rs": block(prefix, cap + 1) + "fn a() {}\n"})
    assert over.blocks == [limit.Block("src/new.rs", 1, prefix, cap + 1)]


def test_blank_lines_do_not_end_a_block_and_another_kind_does(tree) -> None:
    text = block("//", 3) + "\n" + block("//", 3) + block("///", 3) + "fn a() {}\n"
    result = tree.measure({"src/new.rs": text})
    assert [(b.line, b.style, b.length) for b in result.blocks] == [(1, "//", 6)]


def test_a_long_block_left_alone_shortened_or_reworded_is_not_reported(tree) -> None:
    assert tree.measure({"src/long.rs": LONG_DOC + "fn more() {}\n"}).blocks == []
    shorter = LONG_DOC.replace("/// Line 3.\n", "").replace("/// Line 4.\n", "")
    assert tree.measure({"src/long.rs": shorter}).blocks == []
    reworded = LONG_DOC.replace("/// Line", "/// Row")
    result = tree.measure({"src/long.rs": reworded})
    assert result.blocks == []
    assert (result.comments_added, result.comments_removed) == (30, 30)


def test_a_long_block_made_longer_is_reported(tree) -> None:
    longer = LONG_DOC.replace("/// Line 3.\n", "/// Line 3.\n/// And more.\n")
    (grown,) = tree.measure({"src/long.rs": longer}).blocks
    assert grown == limit.Block("src/long.rs", 1, "///", 31, 30)
    assert grown.describe() == "a /// block, was 30, now 31, cap 12: do not make it longer"


def test_a_block_that_crosses_its_cap_is_told_to_be_cut_to_it(tree) -> None:
    tree.write({"src/lib.rs": block("///", 12) + "pub fn one() {}\n"})
    tree.base = tree.commit("a block at its cap")
    (crossed,) = tree.measure({"src/lib.rs": block("///", 13) + "pub fn one() {}\n"}).blocks
    assert crossed == limit.Block("src/lib.rs", 1, "///", 13, 12)
    assert crossed.describe() == "a /// block, 13 lines, cap 12"


def test_fenced_doc_lines_are_tests_and_count_for_neither_rule(tree) -> None:
    fence = "/// ```\n" + "/// let x = 1; // inside\n" * 20 + "/// ```\n"
    text = block("///", 12) + fence + "/// ```rust\n/// x\n/// ```\npub fn a() {}\n"
    result = tree.measure({"src/new.rs": text})
    assert result.comments_added == 12
    assert result.blocks == []
    assert not result.over


def test_safety_comments_and_the_errors_section_do_not_lengthen_a_block(tree) -> None:
    safety = "// SAFETY: the pointer is valid\n" + block("//", 8) + "unsafe { a() };\n"
    errors = block("///", 12) + "/// # Errors\n" + block("///", 6)
    panics = "/// # Panics\n" + block("///", 3) + "/// # Examples\n"
    assert tree.measure({"src/new.rs": safety + errors + "pub fn a() {}\n"}).blocks == []
    result = tree.measure({"src/new.rs": safety + errors + panics + "pub fn a() {}\n"})
    assert result.blocks == [limit.Block("src/new.rs", 11, "///", 13)]
    plain = block("//", 3) + "// SAFETY: still valid\n" + block("//", 9) + "fn a() {}\n"
    assert tree.measure({"src/new.rs": plain}).blocks == []


def test_a_doc_fence_ends_only_at_a_fence_of_its_character_at_least_as_long(tree) -> None:
    inner = "/// ```\n" + "/// let x = 1;\n" * 13 + "/// ```\n"
    nested = "/// ````text\n" + inner + "/// ````\n" + "/// ~~~\n/// ```\n/// ~~~\npub fn a() {}\n"
    assert tree.measure({"src/new.rs": nested}).blocks == []
    trailing = "/// ```\n/// ``` not a close\n" + "/// let x = 1;\n" * 13 + "/// ```\n"
    assert tree.measure({"src/new.rs": trailing + "pub fn a() {}\n"}).blocks == []


DOC = block("///", 15).splitlines(keepends=True)
SEVEN = block("//", 7).splitlines(keepends=True)
ADDED = "/// Added.\n"
FN = "pub fn a() {}\n"
EXAMPLE = "".join(f"/// let x{i} = {i};\n" for i in range(21))
SIX = [f"// b {i}\n" for i in range(6)]
NEW_SIX = [f"// n {i}\n" for i in range(6)]
TWELVE = [f"// t {i}\n" for i in range(12)]
STARRED = ["/*\n", " * one\n", " * two\n", " * three\n", " */\n"]
TESTS_MODULE = "".join(f"    // step {i}\n" for i in range(7)) + "    #[test]\n    fn t() {}\n"
OUT_OF_LINE = "".join(f"// step {i}\n" for i in range(7)) + "#[test]\nfn t() {}\n"


def joined(*parts: list[str] | str) -> str:
    return "".join(part if isinstance(part, str) else "".join(part) for part in parts)


def letters(said: str) -> str:
    """A `//` block of one line per letter."""
    return "".join(f"// {letter}\n" for letter in said)


# Each row: the files before, the files after, and the blocks reported as (path, line, length,
# was). A block is compared with what it continues of one old block, by the rule of `Continued`.
CONTINUED = {
    "left alone": ({"src/a.rs": joined(DOC, FN)}, {"src/a.rs": joined(DOC, FN, "fn b() {}\n")}, []),
    "made longer inside": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined(DOC[:7], ADDED, DOC[7:], FN)},
        [("src/a.rs", 1, 16, 15)],
    ),
    "first two cut, one appended": (
        {"src/a.rs": joined(SEVEN, FN)},
        {"src/a.rs": joined(SEVEN[2:], "// Added.\n", FN)},
        [],
    ),
    "last two cut, one added inside": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined(DOC[:7], ADDED, DOC[7:13], FN)},
        [],
    ),
    "first two cut, one added inside": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined(DOC[2:7], ADDED, DOC[7:], FN)},
        [],
    ),
    "last two made an attribute, one added inside": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined(DOC[:7], ADDED, DOC[7:13], "#[must_use]\n", FN)},
        [],
    ),
    "rewritten whole, one line shorter": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined([line.replace("Line", "Row") for line in DOC[:14]], FN)},
        [],
    ),
    "rewritten whole, one line longer": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined(block("/// Row", 16), FN)},
        [("src/a.rs", 1, 16, 15)],
    ),
    "the fences at its edges removed": (
        {"src/a.rs": joined("/// ```\n", EXAMPLE, "/// ```\n", FN)},
        {"src/a.rs": joined(EXAMPLE, FN)},
        [("src/a.rs", 1, 21, 0)],
    ),
    "made longer where a longer block was removed": (
        {"src/a.rs": joined(block("//", 8), "fn a() {}\n", SIX, "fn b() {}\n")},
        {"src/a.rs": joined("// b new\n", SIX, "fn b() {}\n")},
        [("src/a.rs", 1, 7, 6)],
    ),
    "two blocks joined": (
        {"src/a.rs": joined(block("//", 4), "fn a() {}\n", SIX[:4], "fn b() {}\n")},
        {"src/a.rs": joined(block("//", 4), SIX[:4], "fn b() {}\n")},
        [("src/a.rs", 1, 8, 4)],
    ),
    "split in two by a code line": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:6], "fn m() {}\n", TWELVE[6:], FN)},
        [],
    ),
    "split in two, the second half made longer": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:6], "fn m() {}\n", TWELVE[6:], "// Added.\n", FN)},
        [("src/a.rs", 8, 7, 6)],
    ),
    "moved unchanged to a new file": (
        {"src/a.rs": joined("fn keep() {}\n", DOC, FN)},
        {"src/a.rs": "fn keep() {}\n", "src/b.rs": joined(DOC, FN)},
        [],
    ),
    "moved over a removed block of another kind": (
        {"src/a.rs": joined("fn keep() {}\n", DOC, FN), "src/c.rs": joined(SEVEN, "fn c() {}\n")},
        {"src/a.rs": "fn keep() {}\n", "src/c.rs": joined(DOC, FN)},
        [],
    ),
    "a test module moved out of line": (
        {"src/x.rs": joined("pub fn x() {}\n\n#[cfg(test)]\nmod tests {\n", TESTS_MODULE, "}\n")},
        {"src/x.rs": "pub fn x() {}\n\n#[cfg(test)]\nmod tests;\n", "src/x/tests.rs": OUT_OF_LINE},
        [],
    ),
    "moved and made longer": (
        {"src/a.rs": joined("fn keep() {}\n", DOC, FN)},
        {"src/a.rs": "fn keep() {}\n", "src/b.rs": joined(DOC, ADDED, FN)},
        [("src/b.rs", 1, 16, 15)],
    ),
    "moved to a new file, a line edited there": (
        {"src/a.rs": joined("fn keep() {}\n", DOC, FN)},
        {"src/a.rs": "fn keep() {}\n", "src/b.rs": joined(DOC[:-1], "/// Edited.\n", FN)},
        [],
    ),
    "written in a new file with half its lines from a block another file lost": (
        {"src/a.rs": joined("fn keep() {}\n", SIX, FN)},
        {"src/a.rs": joined("fn keep() {}\n", FN), "src/b.rs": joined(SIX[:3], NEW_SIX[3:], FN)},
        [("src/b.rs", 1, 6, 0)],
    ),
    "moved to two files": (
        {"src/a.rs": joined("fn keep() {}\n", SIX, "fn b() {}\n")},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(SIX, "fn b() {}\n"),
            "src/c.rs": joined(SIX, "fn c() {}\n"),
        },
        [("src/c.rs", 1, 6, 0)],
    ),
    "written where a kept block lost its first line": (
        {"src/a.rs": joined(SIX, "fn b() {}\n")},
        {"src/a.rs": joined(NEW_SIX, "fn n() {}\n", "// b 0, reworded\n", SIX[1:], "fn b() {}\n")},
        [("src/a.rs", 1, 6, 0)],
    ),
    "moved, the blank inside it kept at the old place": (
        {"src/a.rs": joined("fn keep() {}\n", SIX[:3], "\n", SIX[3:], "fn b() {}\n")},
        {"src/a.rs": "fn keep() {}\n\nfn c() {}\n", "src/b.rs": joined(SIX[:3], "\n", SIX[3:], FN)},
        [],
    ),
    "moved around a kept blank line": (
        {"src/a.rs": joined("fn a() {}\n\n", functions(8), SIX, "fn z() {}\n")},
        {"src/a.rs": joined("fn a() {}\n", SIX[:3], "\n", SIX[3:], functions(8), "fn z() {}\n")},
        [],
    ),
    "moved, a longer block written in its place": (
        {"src/a.rs": joined("fn keep() {}\n", SIX, "fn b() {}\n")},
        {
            "src/a.rs": joined("fn keep() {}\n", block("// y", 10), "fn y() {}\n"),
            "src/b.rs": joined(SIX, "fn b() {}\n"),
        },
        [("src/a.rs", 2, 10, 0)],
    ),
    "a longer block moved, a shorter one rewritten in the same hunk": (
        {
            "src/a.rs": joined(
                "fn keep() {}\n", block("// x", 10), "fn x() {}\n", SIX, "fn b() {}\n"
            )
        },
        {
            "src/a.rs": joined("fn keep() {}\n", NEW_SIX, "fn b() {}\n"),
            "src/b.rs": joined(block("// x", 10), "fn x() {}\n"),
        },
        [],
    ),
    "swapped between two files": (
        {"src/a.rs": joined(SEVEN, "fn a() {}\n"), "src/b.rs": joined(SIX, "fn b() {}\n")},
        {"src/a.rs": joined(SIX, "fn a() {}\n"), "src/b.rs": joined(SEVEN, "fn b() {}\n")},
        [],
    ),
    "a shorter and a longer block reworded in one hunk": (
        {"src/a.rs": joined(SIX, "fn a() {}\n", SEVEN, FN)},
        {"src/a.rs": joined(NEW_SIX, "fn c() {}\n", block("// n", 7), FN)},
        [],
    ),
    "a module unwrapped, its blocks traded lengths": (
        {
            "src/a.rs": joined(
                "mod m {\n",
                block("    // a", 8),
                "    fn a() {}\n",
                block("    // b", 6),
                "    fn b() {}\n}\n",
            )
        },
        {"src/a.rs": joined(block("// a", 6), "fn a() {}\n", block("// b", 8), "fn b() {}\n")},
        [("src/a.rs", 8, 8, 6)],
    ),
    "moved over a block as long, a new one as long written in its place": (
        {
            "src/a.rs": joined(SIX, "fn a() {}\n", SEVEN, "fn b() {}\n"),
            "src/b.rs": joined(block("// c", 7), "fn c() {}\n"),
        },
        {
            "src/a.rs": joined(NEW_SIX, "fn a() {}\n", block("// n", 7), "fn b() {}\n"),
            "src/b.rs": joined(SEVEN, "fn c() {}\n"),
        },
        [("src/a.rs", 8, 7, 0)],
    ),
    "one block rewritten as two longer ones": (
        {"src/a.rs": joined(SIX, "fn b() {}\n")},
        {"src/a.rs": joined(block("// x", 7), "fn x() {}\n", block("// y", 8), "fn b() {}\n")},
        [("src/a.rs", 1, 7, 0), ("src/a.rs", 9, 8, 6)],
    ),
    "copied to two files, the first over a longer block": (
        {
            "src/a.rs": joined("fn keep() {}\n", SIX, "fn a() {}\n"),
            "src/b.rs": joined(block("// o", 8), "fn b() {}\n"),
        },
        {
            "src/a.rs": "fn keep() {}\nfn a() {}\n",
            "src/b.rs": joined(SIX, "fn b() {}\n"),
            "src/c.rs": joined(SIX, "fn c() {}\n"),
        },
        [],
    ),
    "moved from one of two copies, the other rewritten in place": (
        {
            "src/b.rs": joined("fn keep() {}\n", SIX, "fn b() {}\n"),
            "src/c.rs": joined("fn keep() {}\n", SIX, "fn c() {}\n"),
        },
        {
            "src/a.rs": joined(SIX, "fn a() {}\n"),
            "src/b.rs": joined("fn keep() {}\n", NEW_SIX, "fn b() {}\n"),
            "src/c.rs": "fn keep() {}\nfn c() {}\n",
        },
        [],
    ),
    "a module unwrapped, a block shortened and the next made longer": (
        {
            "src/a.rs": joined(
                "mod m {\n    // a 0\n    fn a() {}\n",
                block("    // b", 7),
                "    fn b() {}\n",
                block("    // c", 2),
                "    fn c() {}\n}\n",
            )
        },
        {
            "src/a.rs": joined(
                "// a 0\nfn a() {}\n", block("// b", 6), "fn b() {}\n", block("// c", 6), FN
            )
        },
        [("src/a.rs", 10, 6, 2)],
    ),
    "the head of a block cut off at a kept blank line, the rest reworded": (
        {"src/a.rs": joined("fn keep() {}\n", block("// h", 2), "\n", SIX, FN)},
        {"src/a.rs": joined("fn keep() {}\n\n", NEW_SIX, FN)},
        [],
    ),
    "reworded to a copy in a.rs, the copy reindented": (
        {
            "src/a.rs": joined("mod m {\n", block("    // y", 6), "    fn y() {}\n}\n"),
            "src/b.rs": joined(SIX, "fn b() {}\n"),
        },
        {
            "src/a.rs": joined(block("// y", 6), "fn y() {}\n"),
            "src/b.rs": joined(block("// y", 6), "fn b() {}\n"),
        },
        [],
    ),
    "reworded to a copy in b.rs, the copy reindented": (
        {
            "src/a.rs": joined(SIX, "fn a() {}\n"),
            "src/b.rs": joined("mod m {\n", block("    // y", 6), "    fn y() {}\n}\n"),
        },
        {
            "src/a.rs": joined(block("// y", 6), "fn a() {}\n"),
            "src/b.rs": joined(block("// y", 6), "fn y() {}\n"),
        },
        [],
    ),
    "an if unwrapped, its first block removed and its second shortened": (
        {
            "src/a.rs": joined(
                "fn f() {\n    if x {\n",
                block("        // s", 6),
                "        a();\n",
                block("        // t", 8),
                "        b();\n    }\n}\n",
            )
        },
        {"src/a.rs": joined("fn f() {\n", block("    // t", 7), "    b();\n}\n")},
        [],
    ),
    "a block of each length rewritten in the other's place": (
        {"src/a.rs": joined(SIX, "fn a() {}\n", SEVEN, FN)},
        {"src/a.rs": joined(block("// n", 7), "fn a() {}\n", NEW_SIX, FN)},
        [],
    ),
    "reworded after a shorter block the same hunk removes": (
        {"src/a.rs": joined(block("// s", 2), "fn s() {}\n", SEVEN, FN)},
        {"src/a.rs": joined(block("// n", 7), FN)},
        [],
    ),
    "reworded after a shorter block the same hunk rewrites under its cap": (
        {"src/a.rs": joined(block("// s", 2), "fn s() {}\n", SEVEN, FN)},
        {"src/a.rs": joined(block("// t", 3), "fn t() {}\n", block("// n", 7), FN)},
        [],
    ),
    "its fences unmade by a change of whitespace alone": (
        {"src/a.rs": joined("/// ~~~\n", block("/// x", 19), "/// ~~~\n", FN)},
        {"src/a.rs": joined("/// ~ ~ ~\n", block("/// x", 19), "/// ~ ~ ~\n", FN)},
        [("src/a.rs", 1, 21, 0)],
    ),
    "moved over a raw string holding its first line reindented": (
        {
            "src/a.rs": joined("fn keep() {}\n", SIX, "fn b() {}\n"),
            "src/b.rs": joined('const S: &str = r"\n', "    ", SIX[0], '";\n', FN),
        },
        {"src/a.rs": "fn keep() {}\nfn b() {}\n", "src/b.rs": joined(SIX, FN)},
        [],
    ),
    "written before a kept block, its first line the kept one's respaced": (
        {"src/a.rs": joined("// Setup\n", SIX[1:], FN)},
        {"src/a.rs": joined("// Set up\n", NEW_SIX[1:], "fn new() {}\n// Setup\n", SIX[1:], FN)},
        [("src/a.rs", 1, 6, 0)],
    ),
    "written in a new file where another file lost a block": (
        {"src/a.rs": joined("fn keep() {}\n", SIX, FN)},
        {"src/a.rs": joined("fn keep() {}\n", FN), "src/b.rs": joined(NEW_SIX, FN)},
        [("src/b.rs", 1, 6, 0)],
    ),
    "split in two, the first half made longer": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:6], "// Added.\n", "fn m() {}\n", TWELVE[6:], FN)},
        [("src/a.rs", 1, 7, 6)],
    ),
    "moved and edited, a repeated line kept each time": (
        {"src/a.rs": joined("fn keep() {}\n", letters("ababcd"), FN)},
        {"src/a.rs": "fn keep() {}\n", "src/b.rs": joined(letters("ababxy"), FN)},
        [],
    ),
    "moved unchanged, an example appended": (
        {"src/a.rs": joined("fn keep() {}\n", block("///", 13), FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(block("///", 13), "/// ```\n", EXAMPLE, "/// ```\n", FN),
        },
        [],
    ),
    "moved and edited, as near to a shorter and a longer removed block": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("abcd"), "fn a() {}\n"),
            "src/b.rs": joined("fn keep() {}\n", letters("cdefgh"), "fn b() {}\n"),
        },
        {
            "src/a.rs": "fn keep() {}\nfn a() {}\n",
            "src/b.rs": "fn keep() {}\nfn b() {}\n",
            "src/c.rs": joined(letters("abcdef"), FN),
        },
        [],
    ),
    "moved and edited to two files, both from the same four lines": (
        {"src/a.rs": joined("fn keep() {}\n", letters("abcdefghijkl"), FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(letters("abcdxy"), FN),
            "src/c.rs": joined(letters("abcduv"), FN),
        },
        [("src/c.rs", 1, 6, 0)],
    ),
    "split by moves and edits to two files": (
        {"src/a.rs": joined("fn keep() {}\n", letters("abcdefghijkl"), FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(letters("abcdxy"), FN),
            "src/c.rs": joined(letters("efghuv"), FN),
        },
        [],
    ),
    "moved and edited to two files, the second nearer a block the first left whole": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("abcdefghi"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("fghiyj"), "fn b() {}\n"),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("abcdex"), FN),
            "src/d.rs": joined(letters("efghiy"), "fn d() {}\n"),
        },
        [],
    ),
    "rewritten in place, one of its lines repeated by a new note elsewhere": (
        {
            "src/a.rs": joined("fn keep() {}\n", SIX[:5], "// See the docs.\n", FN),
            "src/b.rs": "fn b() {}\n",
        },
        {
            "src/a.rs": joined("fn keep() {}\n", NEW_SIX, FN),
            "src/b.rs": joined("// See the docs.\n", "fn b() {}\n"),
        },
        [],
    ),
    "split, its tail moved to a new file": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:3], FN), "src/b.rs": joined(TWELVE[3:], "fn b() {}\n")},
        [],
    ),
    "split, its tail moved to a new file and made longer": (
        {"src/a.rs": joined(TWELVE, FN)},
        {
            "src/a.rs": joined(TWELVE[:3], FN),
            "src/b.rs": joined(TWELVE[3:], "// Added.\n", "fn b() {}\n"),
        },
        [("src/b.rs", 1, 10, 9)],
    ),
    "its example moved to the next doc, which keeps its prose": (
        {
            "src/a.rs": joined(
                "/// One.\n/// Two.\n/// ```\n", EXAMPLE, "/// ```\nfn a() {}\n", DOC, FN
            )
        },
        {
            "src/a.rs": joined(
                "/// One.\n/// Two, reworded.\nfn a() {}\n/// ```\n", EXAMPLE, "/// ```\n", DOC, FN
            )
        },
        [],
    ),
    "split by moves to two files, the half over its cap made longer": (
        {"src/a.rs": joined("fn keep() {}\n", letters("abcdefghij"), FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(letters("abcde"), FN),
            "src/c.rs": joined(letters("fghijk"), FN),
        },
        [("src/c.rs", 1, 6, 5)],
    ),
    "moved and edited, its blank lines kept": (
        {"src/a.rs": joined("fn keep() {}\n", "// a\n// b\n//\n// c\n// d\n//\n// e\n// f\n", FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined("// a\n// b\n//\n// c\n// d\n//\n// x\n// y\n", FN),
        },
        [],
    ),
    "two blocks joined, a new block added below": (
        {
            "src/a.rs": joined(
                letters("abcdef"), "fn x() {}\n", letters("ghijkl"), FN, "fn z() {}\n"
            )
        },
        {
            "src/a.rs": joined(
                letters("abcdef"), letters("ghijkl"), FN, letters("mnopqr"), "fn z() {}\n"
            )
        },
        [("src/a.rs", 1, 12, 6), ("src/a.rs", 14, 6, 0)],
    ),
    "moved and edited, its words as many in a block shortened in place": (
        {
            "src/a.rs": joined(letters("abcdefghij"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("ghijkl"), "fn b() {}\n"),
        },
        {
            "src/a.rs": joined(letters("abcdef"), FN),
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("ghijxy"), "fn b() {}\n"),
        },
        [],
    ),
    "a block comment moved past a removed block as long, a body line added": (
        {"src/a.rs": joined(STARRED, "fn a() {}\n", SIX, "fn b() {}\n", functions(10))},
        {
            "src/a.rs": joined(
                "fn a() {}\nfn b() {}\n", functions(10), STARRED[:-1], " * four\n */\n", FN
            )
        },
        [("src/a.rs", 13, 6, 5)],
    ),
    "its lines respelled as the next block's, which moves unchanged": (
        {
            "src/a.rs": joined(
                "// a\n/* b */\n/* c */\n", "fn a() {}\n", letters("bcdefg"), "fn b() {}\n"
            ),
            "src/b.rs": "fn keep() {}\n",
        },
        {
            "src/a.rs": joined(letters("abc"), "fn a() {}\n"),
            "src/b.rs": joined("fn keep() {}\n", letters("bcdefg"), "fn b() {}\n"),
        },
        [],
    ),
    "moved and edited to two files, each shorter than the block it left": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("abcdefghi"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("def"), "//\n", letters("ghij"), FN),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("def"), "//\n", letters("ghi"), FN),
            "src/d.rs": joined(letters("abcdef"), FN),
        },
        [],
    ),
    "its lines reordered, one of them repeated by a new note elsewhere": (
        {"src/a.rs": joined(letters("abcdef"), FN), "src/b.rs": "fn b() {}\n"},
        {"src/a.rs": joined(letters("bcdefa"), FN), "src/b.rs": joined("// a\n", "fn b() {}\n")},
        [],
    ),
    "reworded at its length, a removed line repeated by a new note elsewhere": (
        {
            "src/a.rs": joined("fn keep() {}\n", SIX[:5], "// See the docs.\n", FN),
            "src/b.rs": "fn b() {}\n",
        },
        {
            "src/a.rs": joined("fn keep() {}\n", SIX[:4], NEW_SIX[:2], FN),
            "src/b.rs": joined("// See the docs.\n", "fn b() {}\n"),
        },
        [],
    ),
    "made longer, a removed line repeated by a new note elsewhere": (
        {
            "src/a.rs": joined("fn keep() {}\n", SIX[:5], "// See the docs.\n", FN),
            "src/b.rs": "fn b() {}\n",
        },
        {
            "src/a.rs": joined("fn keep() {}\n", SIX[:4], NEW_SIX[:3], FN),
            "src/b.rs": joined("// See the docs.\n", "fn b() {}\n"),
        },
        [("src/a.rs", 2, 7, 6)],
    ),
    "copied whole next to the pieces Git keeps of it, a new block written below": (
        {"src/a.rs": joined(letters("abcdefa"), "fn x() {}\n", letters("bcdefa"), "fn y() {}\n")},
        {
            "src/a.rs": joined(
                letters("abc"),
                "fn p() {}\n",
                letters("def"),
                "fn q() {}\n",
                letters("abcdefa"),
                "fn y() {}\n",
                letters("uvwxyz"),
                "fn z() {}\n",
            )
        },
        [("src/a.rs", 17, 6, 0)],
    ),
    "moved and edited to two files, the shorter one nearer a block the longer one left whole": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("abcdef"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("defg"), "fn b() {}\n"),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("abcdxy"), FN),
            "src/d.rs": joined(letters("def"), "fn d() {}\n"),
        },
        [],
    ),
    "split, its head moved to a new file and its tail made longer in place": (
        {"src/a.rs": joined("fn keep() {}\n", letters("abcdefghij"), FN)},
        {
            "src/a.rs": joined("fn keep() {}\n", letters("fghijk"), FN),
            "src/b.rs": joined(letters("abcde"), FN),
        },
        [("src/a.rs", 2, 6, 5)],
    ),
    "moved and edited to two files, each shorter, one fitting only the longer block": (
        {
            "src/a.rs": joined(
                "fn keep() {}\n", letters("ab"), "//\n", letters("cde"), "//\n", letters("fg"), FN
            ),
            "src/b.rs": joined("fn keep() {}\n", letters("bcdefgh"), "fn b() {}\n"),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("bcdefg"), FN),
            "src/d.rs": joined(letters("ab"), "//\n", letters("cde"), "//\n", letters("f"), FN),
        },
        [],
    ),
    "moved and edited to two files, one as near to both blocks, the other to one": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("abcdefghij"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("defghijk"), FN),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("abcdef"), FN),
            "src/d.rs": joined(letters("defghij"), FN),
        },
        [],
    ),
    "moved and edited to two files, one as near to both blocks as long, the other to one": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("abcdefghij"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("defghijklm"), FN),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("abcdef"), FN),
            "src/d.rs": joined(letters("defghij"), FN),
        },
        [],
    ),
    "its lines respelled as the next block's, which moves unchanged, its first line kept alone": (
        {
            "src/a.rs": joined(
                "// h\n// a\n/* b */\n/* c */\n", "fn a() {}\n", letters("bcdefg"), "fn b() {}\n"
            ),
            "src/b.rs": "fn keep() {}\n",
        },
        {
            "src/a.rs": joined("// h\nfn x() {}\n", letters("habc"), "fn a() {}\n"),
            "src/b.rs": joined("fn keep() {}\n", letters("bcdefg"), "fn b() {}\n"),
        },
        [],
    ),
    "split by moves to two files, a line in both, the half over its cap made longer": (
        {"src/a.rs": joined("fn keep() {}\n", letters("abcdeafghi"), FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(letters("abcde"), FN),
            "src/c.rs": joined(letters("afghij"), FN),
        },
        [("src/c.rs", 1, 6, 5)],
    ),
    "split by moves to two files, the half over its cap made longer and given a safety note": (
        {"src/a.rs": joined("fn keep() {}\n", letters("abcdefghij"), FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(letters("abcde"), FN),
            "src/c.rs": joined(letters("fghijk"), "// SAFETY:\n", letters("abc"), FN),
        },
        [("src/c.rs", 1, 6, 5)],
    ),
    "split by moves to three files, the third over its cap made longer": (
        {"src/a.rs": joined("fn keep() {}\n", letters("abcdefghij"), FN)},
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": joined(letters("abc"), FN),
            "src/c.rs": joined(letters("de"), FN),
            "src/d.rs": joined(letters("fghijk"), FN),
        },
        [("src/d.rs", 1, 6, 5)],
    ),
    "two blocks moved and edited to three files, the last of which fits only the shorter": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("abcdefghijkl"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("abcdefghx"), "fn b() {}\n"),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("abcdef"), FN),
            "src/d.rs": joined(letters("ghijkl"), FN),
            "src/e.rs": joined(letters("defghx"), FN),
        },
        [],
    ),
    "reworded at its length but for one line, which a new note elsewhere repeats": (
        {
            "src/a.rs": joined("fn keep() {}\n", SIX[:5], "// See the docs.\n", FN),
            "src/b.rs": "fn b() {}\n",
        },
        {
            "src/a.rs": joined("fn keep() {}\n", SIX[:5], NEW_SIX[:1], FN),
            "src/b.rs": joined("// See the docs.\n", "fn b() {}\n"),
        },
        [],
    ),
    "over its cap, reworded at its length but for one line, which a new doc elsewhere repeats": (
        {
            "src/a.rs": joined("fn keep() {}\n", DOC[:12], "/// See the docs.\n", FN),
            "src/b.rs": "fn b() {}\n",
        },
        {
            "src/a.rs": joined("fn keep() {}\n", DOC[:12], ADDED, FN),
            "src/b.rs": joined("/// See the docs.\n", "fn b() {}\n"),
        },
        [],
    ),
    "its lines respelled as the next block's, which moves unchanged, one only respaced": (
        {
            "src/a.rs": joined(
                "// a\n/* Set up */\n/* c */\n", "fn a() {}\n", "// Setup\n", letters("cdefg"), FN
            ),
            "src/b.rs": "fn keep() {}\n",
        },
        {
            "src/a.rs": joined("// a\n// Set up\n// c\n", "fn a() {}\n"),
            "src/b.rs": joined("fn keep() {}\n", "// Setup\n", letters("cdefg"), FN),
        },
        [],
    ),
    "two blocks moved and edited to three files, the longest new one fitting only the longer": (
        {
            "src/a.rs": joined("fn keep() {}\n", letters("a_b_c_defghijkl").replace(" _", ""), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("abcdefg"), "fn b() {}\n"),
        },
        {
            "src/a.rs": "fn keep() {}\n",
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("abcdef"), FN),
            "src/d.rs": joined(letters("ghijkl"), FN),
            "src/e.rs": joined(letters("a_b_c_de").replace(" _", ""), FN),
        },
        [],
    ),
    "a block under its cap reordered, its moved lines copied from a longer block made longer": (
        {
            "src/a.rs": joined(letters("abcde"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("abfghij"), "fn b() {}\n"),
        },
        {
            "src/a.rs": joined(letters("cdeab"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("fghijk"), "fn b() {}\n"),
            "src/c.rs": joined(letters("ab"), "fn c() {}\n"),
        },
        [("src/b.rs", 2, 6, 5)],
    ),
    "a short block moved from a removed block, its words also in one reworded at its length": (
        {
            "src/a.rs": joined(letters("abcdef"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("efg"), "fn b() {}\n"),
        },
        {
            "src/a.rs": joined(letters("abcdxy"), FN),
            "src/b.rs": "fn keep() {}\n",
            "src/c.rs": joined(letters("ef"), "fn b() {}\n"),
        },
        [],
    ),
    "two short blocks copied from the spare of two blocks made longer, the first fits one only": (
        {
            "src/a.rs": joined(letters("abcdefghij"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("abklmno"), "fn b() {}\n"),
        },
        {
            "src/a.rs": joined(letters("efghij"), FN),
            "src/b.rs": joined("fn keep() {}\n", letters("klmnop"), "fn b() {}\n"),
            "src/c.rs": joined(letters("abcd"), "fn c() {}\n"),
            "src/d.rs": joined(letters("abc"), "fn d() {}\n"),
        },
        [("src/b.rs", 2, 6, 5)],
    ),
}


@pytest.mark.parametrize("before,after,reported", CONTINUED.values(), ids=CONTINUED.keys())
def test_a_block_is_compared_with_the_old_block_it_continues(tree, before, after, reported) -> None:
    tree.write(before)
    tree.base = tree.commit("before")
    result = tree.measure(after)
    assert [(b.path, b.line, b.length, b.was) for b in result.blocks] == reported


ACROSS_FILES = {name: case for name, case in CONTINUED.items() if len({*case[0], *case[1]}) > 1}


@pytest.mark.parametrize("before,after,reported", ACROSS_FILES.values(), ids=ACROSS_FILES.keys())
def test_the_order_of_the_file_names_changes_no_reported_length(
    tree, before, after, reported
) -> None:
    """A tie may give a reported block to another file, never another length or count."""
    paths = sorted({*before, *after})
    renamed = dict(zip(paths, reversed(paths)))
    tree.write({renamed[path]: text for path, text in before.items()})
    tree.base = tree.commit("before")
    result = tree.measure({renamed[path]: text for path, text in after.items()})
    found = sorted((b.line, b.length, b.was) for b in result.blocks)
    assert found == sorted((line, length, was) for _, line, length, was in reported)


@pytest.mark.parametrize("seed", ["0", "3"])
def test_a_tie_between_removed_blocks_is_broken_alike_under_any_hash_seed(tree, seed) -> None:
    before, after, _ = CONTINUED[
        "moved and edited, as near to a shorter and a longer removed block"
    ]
    tree.write(before)
    tree.base = tree.commit("before")
    done = run(tree, tree.base, tree.head(after), PYTHONHASHSEED=seed)
    assert done.stdout.startswith("comment limit within the limits"), done.stdout


def test_two_paths_that_print_alike_are_two_files(tree, tmp_path: Path) -> None:
    """Both names decode to the same replacement character, so only their bytes tell them apart;
    the commits are made without a checkout, as some file systems refuse such names."""

    def commit(files: dict[str, str], parent: str) -> str:
        tree.git("read-tree", "--empty")
        for path, content in files.items():
            (tmp_path / "blob").write_text(content)
            blob = tree.git("hash-object", "-w", str(tmp_path / "blob"))
            tree.git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}")
        return tree.git("commit-tree", tree.git("write-tree"), "-p", parent, "-m", "x")

    first, second = os.fsdecode(b"src/\xfe.rs"), os.fsdecode(b"src/\xff.rs")
    code = "".join(f"fn f{i}() {{}}\n" for i in range(6))
    base = commit({first: joined(code, FN), second: joined(SIX, "fn b() {}\n")}, tree.base)
    head = commit({first: joined(NEW_SIX, FN), second: joined(NEW_SIX, "fn b() {}\n")}, base)
    result = limit.measure(tree.root, base, head)
    assert [(b.line, b.length, b.was) for b in result.blocks] == [(1, 6, 0)]


# --- files ---------------------------------------------------------------------------------


# Each row: a text and the lines git numbers in it; a final newline ends the last line.
GIT_LINES = {
    "empty": ("", 0),
    "one line": ("fn a() {}", 1),
    "one line ended": ("fn a() {}\n", 1),
    "two lines": ("fn a() {}\n// b", 2),
    "a blank line ended": ("fn a() {}\n\n", 2),
    "a byte order mark alone": ("\ufeff", 1),
    "a byte order mark and a line": ("\ufefffn a() {}\n", 1),
}


@pytest.mark.parametrize("text,lines", GIT_LINES.values(), ids=GIT_LINES.keys())
def test_a_text_has_the_lines_git_numbers(text, lines) -> None:
    assert len(limit.classify(text.encode()).kind) == lines


# Each row: the file before and after (None: absent), and its comment and code lines added and
# removed; a change of whitespace alone counts for neither.
FINAL_NEWLINE = {
    "a final newline added": ("fn a() {}\nfn b() {}", "fn a() {}\nfn b() {}\n", [(0, 0, 0, 0)]),
    "a final newline removed": ("fn a() {}\nfn b() {}\n", "fn a() {}\nfn b() {}", [(0, 0, 0, 0)]),
    "removed, with no final newline": ("fn a() {}\n// b", None, [(0, 1, 0, 1)]),
    "added, with no final newline": (None, "fn a() {}\n// b", [(1, 0, 1, 0)]),
    "emptied": ("fn a() {}\n", "", [(0, 0, 0, 1)]),
    "a byte order mark alone replaced": ("\ufeff", block("//", 6).rstrip("\n"), [(6, 0, 0, 0)]),
}


@pytest.mark.parametrize("before,after,counts", FINAL_NEWLINE.values(), ids=FINAL_NEWLINE.keys())
def test_a_file_is_read_with_or_without_a_final_newline(tree, before, after, counts) -> None:
    if before is not None:
        tree.write({"src/a.rs": before})
        tree.base = tree.commit("before")
    files = tree.measure({"src/a.rs": after}).files
    assert [
        (f.comments_added, f.comments_removed, f.code_added, f.code_removed) for f in files
    ] == (counts)


def test_a_moved_file_counts_only_what_changed_in_it(tree) -> None:
    moved = tree.measure({"src/long.rs": None, "src/moved/long.rs": LONG_DOC})
    assert (moved.comments_added, moved.comments_removed, moved.blocks) == (0, 0, [])
    edited = LONG_DOC.replace("pub fn long() {}\n", "// why\npub fn long() {}\n")
    changed = tree.measure({"src/long.rs": None, "src/moved/long.rs": edited})
    assert [(f.path, f.comments_added) for f in changed.files] == [("src/moved/long.rs", 1)]


def test_a_generated_file_is_left_out(tree) -> None:
    text = "// @generated by a tool\n" + block("///", 40) + "pub fn a() {}\n"
    result = tree.measure({"src/gen.rs": text, "src/lib.rs": notes(1)})
    assert result.generated == ["src/gen.rs"]
    assert (result.comments_added, result.blocks) == (1, [])


def test_files_that_are_not_rust_are_left_out(tree) -> None:
    assert tree.measure({"README.md": "// x\n" * 50}).files == []


def test_a_rust_file_git_calls_binary_is_read_as_text(tree) -> None:
    tree.git("config", "core.bigFileThreshold", "1k")
    text = block("///", 13) + "pub fn a() {}\n" + "const PAD: u8 = 0;\n" * 80
    result = tree.measure({"src/big.rs": text})
    assert result.blocks == [limit.Block("src/big.rs", 1, "///", 13)]


# --- the command line ----------------------------------------------------------------------


def test_the_command_line_exits_0_within_1_over_and_0_over_under_warn(tree) -> None:
    within = tree.head({"src/lib.rs": notes(2)})
    done = run(tree, tree.base, within)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("comment limit within the limits. Comment lines +2 -0 = +2")
    over = tree.head({"src/new.rs": block("///", 13) + notes(15) + "pub fn a() {}\n"})
    done = run(tree, tree.base, over)
    assert done.returncode == 1
    lines = done.stdout.splitlines()
    assert lines[0].startswith("comment limit over: the amount, 1 block(s) over their cap.")
    assert "allowance 20 + 10 per 100 code lines = 21." in lines[0]
    assert lines[1:4] == [
        "Files that add the most comment lines:",
        "  src/new.rs: +28 -0",
        "Blocks over their cap:",
    ]
    assert lines[4] == "  src/new.rs:1: a /// block, 13 lines, cap 12"
    warned = run(tree, "--warn", tree.base, over)
    assert warned.returncode == 0
    assert "(a warning for now)" in warned.stdout
    # the head defaults to HEAD, which is the last commit made
    assert run(tree, tree.base).returncode == 1


def test_an_unreadable_commit_exits_2_under_warn_too(tree) -> None:
    for args in ([], ["--warn"]):
        done = run(tree, *args, "0" * 39 + "1")
        assert done.returncode == 2
        assert done.stdout == ""
        assert done.stderr.startswith("check_comment_limit: ")


def test_a_file_the_lexer_cannot_read_exits_2(tree) -> None:
    done = run(tree, "--warn", tree.base, tree.head({"src/lib.rs": "/* never closed\n"}))
    assert done.returncode == 2
    assert "src/lib.rs: an unterminated block comment" in done.stderr


def test_under_actions_it_annotates_and_writes_the_summary(tree, tmp_path: Path) -> None:
    over = tree.head({"src/new.rs": block("//", 6) + "fn b() {}\n" + notes(20) + "fn a() {}\n"})
    summary = tmp_path / "summary.md"
    env = {"GITHUB_ACTIONS": "true", "GITHUB_STEP_SUMMARY": str(summary)}
    warned = run(tree, "--warn", tree.base, over, **env)
    assert warned.returncode == 0
    assert "::warning file=src/new.rs,line=1::A // block, 6 lines, cap 5." in warned.stdout
    assert "::warning file=src/new.rs,line=1::This file adds 26 comment lines" in warned.stdout
    assert "| `src/new.rs:1` | a // block, 6 lines, cap 5 |" in summary.read_text()
    blocked = run(tree, tree.base, over, **env)
    assert blocked.returncode == 1
    assert "::error file=src/new.rs,line=1::" in blocked.stdout
    within = run(tree, tree.base, tree.head({"src/lib.rs": notes(1)}), GITHUB_ACTIONS="true")
    assert "::" not in within.stdout


def test_at_most_ten_annotations(tree) -> None:
    files = {f"src/f{i}.rs": block("//", 6) + "fn a() {}\n" for i in range(12)}
    done = run(tree, "--warn", tree.base, tree.head(files), GITHUB_ACTIONS="true")
    assert done.stdout.count("::warning ") == limit.MOST_ANNOTATIONS


# --- the workflow step and the hook --------------------------------------------------------

STEP = "Check the amount of Rust comments"
HEAD_SHA = "c" * 40
BASE_SHA = "b" * 40


@pytest.fixture(scope="module")
def job():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def step(job) -> dict:
    (found,) = [s for s in job["pre-commit"]["steps"] if s.get("name") == STEP]
    return found


def test_the_step_warns_in_a_job_that_finish_holds_and_no_lane_needs(job) -> None:
    check = step(job)
    assert check["if"] == "github.event_name == 'pull_request'"
    assert check["env"]["COMMENT_LIMIT"] == "warn"
    assert "pre-commit" in job["finish"]["needs"]
    assert all("pre-commit" not in j.get("needs", []) for n, j in job.items() if n != "finish")
    assert job["pre-commit"]["permissions"] == {"contents": "read", "pull-requests": "read"}
    (checkout,) = [s for s in job["pre-commit"]["steps"] if "checkout" in s.get("uses", "")]
    assert checkout["with"]["fetch-depth"] == 2
    for value in check["env"].values():
        assert "title" not in value and "body" not in value and "head.ref" not in value


def run_step(
    tmp_path: Path, mode: str, python3: str, gh: str = "exit 99", head: str = HEAD_SHA
) -> subprocess.CompletedProcess[str]:
    """The step's shell in ``mode`` with git, gh and python3 replaced by stubs. The merge commit
    the git stub prints has HEAD_SHA as its second parent, so another ``head`` leaves no base."""
    script = step(yaml.safe_load(WORKFLOW.read_text())["jobs"])["run"]
    bin_dir = tmp_path / "stubs"
    bin_dir.mkdir(exist_ok=True)
    git = f'printf "tree t\\nparent {BASE_SHA}\\nparent {HEAD_SHA}\\n\\nmerge\\n"'
    for name, body in {"git": git, "gh": gh, "python3": python3}.items():
        stub = bin_dir / name
        stub.write_text(f'#!/usr/bin/env bash\necho "{name} $*" >&2\n{body}\n')
        stub.chmod(0o755)
    (tmp_path / "summary").write_text("")
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "GITHUB_REPOSITORY": "example/repo",
            "COMMENT_LIMIT": mode,
            "PR_NUMBER": "7",
            "HEAD_SHA": head,
        },
    )


UNREADABLE = 'echo "check_comment_limit: fatal: bad object" >&2\nexit 2'
BLOCK_CASES = [
    # (id, the checker's stub, the gh stub, the step's exit, gh is called)
    ("within the limits", "exit 0", "exit 99", 0, False),
    ("over, no label", "exit 1", 'echo "bug"', 1, True),
    ("over, labelled", "exit 1", 'printf "bug\\ncomments-ok\\n"', 0, True),
    ("over, a label like it", "exit 1", 'echo "comments-ok-not"', 1, True),
    ("over, the label read fails", "exit 1", 'echo "comments-ok"\nexit 1', 1, True),
    ("cannot run", UNREADABLE, 'echo "comments-ok"', 2, False),
]


@pytest.mark.parametrize(
    "python3,gh,exit_code,asked",
    [case[1:] for case in BLOCK_CASES],
    ids=[case[0] for case in BLOCK_CASES],
)
def test_in_block_mode_only_the_label_lets_a_result_over_the_limits_through(
    tmp_path, python3, gh, exit_code, asked
) -> None:
    done = run_step(tmp_path, "block", python3, gh)
    assert done.returncode == exit_code, done.stdout + done.stderr
    assert f"check_comment_limit.py {BASE_SHA} HEAD" in done.stderr
    assert ("gh api repos/example/repo/pulls/7" in done.stderr) is asked
    if exit_code == 0 and asked:
        assert "comments-ok" in (tmp_path / "summary").read_text()


def test_in_block_mode_no_base_fails(tmp_path) -> None:
    done = run_step(tmp_path, "block", "exit 0", head="d" * 40)
    assert done.returncode == 2
    assert "python3 " not in done.stderr


@pytest.mark.parametrize("python3", ["exit 0", "exit 1", UNREADABLE, "exit 127"])
def test_in_warn_mode_the_step_passes_and_reads_no_label(tmp_path, python3) -> None:
    done = run_step(tmp_path, "warn", python3)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"check_comment_limit.py --warn {BASE_SHA} HEAD" in done.stderr
    assert "gh " not in done.stderr
    warned = "::warning::the comment check could not run" in done.stdout
    assert warned is (python3 != "exit 0")
    if python3 == UNREADABLE:
        assert "(exit 2): check_comment_limit: fatal: bad object" in done.stdout


def test_in_warn_mode_no_base_passes_with_a_warning(tmp_path) -> None:
    done = run_step(tmp_path, "warn", "exit 1", head="d" * 40)
    assert done.returncode == 0
    assert "python3 " not in done.stderr
    assert done.stdout.strip() == (
        "::warning::the comment check could not run (exit 2): no commit to compare with"
    )


# --- the pre-push hook ---------------------------------------------------------------------


def test_the_pre_push_hook_runs_the_wrapper() -> None:
    config = yaml.safe_load((REPOSITORY / ".pre-commit-config.yaml").read_text())
    hooks = {h["id"]: h for repo in config["repos"] for h in repo["hooks"]}
    hook = hooks["comment-limit"]
    assert hook["stages"] == ["pre-push"]
    assert hook["entry"] == "scripts/comment_limit_hook.sh"
    assert hook["verbose"] is True


def hook(tree: Tree, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(SCRIPTS / "comment_limit_hook.sh")],
        cwd=tree.root,
        capture_output=True,
        text=True,
        env={
            "PATH": os.environ["PATH"],
            "PYTHONDONTWRITEBYTECODE": "1",
            **INTERPRETER_ENV,
            **env,
        },
    )


def test_the_hook_passes_with_one_line_when_there_is_no_origin_main(tree) -> None:
    done = hook(tree)
    assert done.returncode == 0
    (line,) = done.stdout.splitlines()
    assert line.startswith("comment-limit: the check could not run: check_comment_limit: ")
    assert done.stderr == ""


def test_the_hook_reports_and_passes_a_push_over_the_limits(tree) -> None:
    tree.git("update-ref", "refs/remotes/origin/main", tree.base)
    tree.head({"src/new.rs": block("//", 30) + "fn a() {}\n"})
    done = hook(tree)
    assert done.returncode == 0
    assert done.stdout.startswith(
        "comment limit over: the amount, 1 block(s) over their cap (a warning for now)."
    )


def test_the_hook_measures_the_pushed_commit_not_the_checkout(tree) -> None:
    tree.git("update-ref", "refs/remotes/origin/main", tree.base)
    pushed = tree.head({"src/new.rs": block("//", 30) + "fn a() {}\n"})
    tree.git("checkout", "--quiet", tree.base)
    done = hook(tree, PRE_COMMIT_TO_REF=pushed)
    assert done.returncode == 0
    assert done.stdout.startswith("comment limit over: the amount")
