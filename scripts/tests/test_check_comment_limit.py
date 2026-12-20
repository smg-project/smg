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

ROOM = limit.COMMENT_ALLOWANCE + limit.COMMENTS_PER_100_CODE  # for 100 net new code lines
DOC_CAP = limit.BLOCK_CAPS["///"]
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


@pytest.mark.parametrize(
    "comments,over", [(limit.COMMENT_ALLOWANCE, False), (limit.COMMENT_ALLOWANCE + 1, True)]
)
def test_a_change_of_comments_alone_may_add_the_allowance(tree, comments, over) -> None:
    tree.write({"src/lib.rs": functions(25)})
    tree.base = tree.commit("code")
    result = tree.measure({"src/lib.rs": functions(25, comments)})
    assert (result.comments_added, result.net_code) == (comments, 0)
    assert result.over_amount is over
    assert not result.blocks


@pytest.mark.parametrize("comments,over", [(ROOM, False), (ROOM + 1, True)])
def test_a_hundred_code_lines_allow_their_share_more(tree, comments, over) -> None:
    result = tree.measure({"src/new.rs": notes(comments) + functions(100 - comments)})
    assert (result.comments_added, result.net_code, result.allowance) == (comments, 100, ROOM)
    assert result.over_amount is over


def test_code_removed_allows_nothing_more(tree) -> None:
    tree.write({"src/lib.rs": functions(100)})
    tree.base = tree.commit("code")
    result = tree.measure({"src/lib.rs": notes(limit.COMMENT_ALLOWANCE + 1)})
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
    header = "/*!\n" + "".join(f" * {i}\n" for i in range(limit.BLOCK_CAPS["//!"] - 2)) + " */\n"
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


def test_a_long_block_left_alone_or_shortened_is_not_reported(tree) -> None:
    assert tree.measure({"src/long.rs": LONG_DOC + "fn more() {}\n"}).blocks == []
    shorter = LONG_DOC.replace("/// Line 3.\n", "").replace("/// Line 4.\n", "")
    assert tree.measure({"src/long.rs": shorter}).blocks == []


def test_a_long_block_made_longer_is_reported(tree) -> None:
    longer = LONG_DOC.replace("/// Line 3.\n", "/// Line 3.\n/// And more.\n")
    (grown,) = tree.measure({"src/long.rs": longer}).blocks
    assert grown == limit.Block("src/long.rs", 1, "///", 31, 30)
    assert grown.describe() == f"a /// block, was 30, now 31, cap {DOC_CAP}: do not make it longer"


def test_a_block_that_crosses_its_cap_is_told_to_be_cut_to_it(tree) -> None:
    tree.write({"src/lib.rs": block("///", DOC_CAP) + "pub fn one() {}\n"})
    tree.base = tree.commit("a block at its cap")
    longer = block("///", DOC_CAP + 1) + "pub fn one() {}\n"
    (crossed,) = tree.measure({"src/lib.rs": longer}).blocks
    assert crossed == limit.Block("src/lib.rs", 1, "///", DOC_CAP + 1, DOC_CAP)
    assert crossed.describe() == f"a /// block, {DOC_CAP + 1} lines, cap {DOC_CAP}"


def test_fenced_doc_lines_are_tests_and_count_for_neither_rule(tree) -> None:
    fence = "/// ```\n" + "/// let x = 1; // inside\n" * 20 + "/// ```\n"
    text = block("///", DOC_CAP) + fence + "/// ```rust\n/// x\n/// ```\npub fn a() {}\n"
    result = tree.measure({"src/new.rs": text})
    assert result.comments_added == DOC_CAP
    assert result.blocks == []
    assert not result.over


def test_safety_comments_and_the_errors_section_do_not_lengthen_a_block(tree) -> None:
    safety = "// SAFETY: the pointer is valid\n" + block("//", 8) + "unsafe { a() };\n"
    errors = block("///", DOC_CAP) + "/// # Errors\n" + block("///", 6)
    panics = "/// # Panics\n" + block("///", 3) + "/// # Examples\n"
    assert tree.measure({"src/new.rs": safety + errors + "pub fn a() {}\n"}).blocks == []
    result = tree.measure({"src/new.rs": safety + errors + panics + "pub fn a() {}\n"})
    assert result.blocks == [limit.Block("src/new.rs", 11, "///", DOC_CAP + 1)]
    plain = block("//", 3) + "// SAFETY: still valid\n" + block("//", 9) + "fn a() {}\n"
    assert tree.measure({"src/new.rs": plain}).blocks == []


def test_a_doc_fence_ends_only_at_a_fence_of_its_character_at_least_as_long(tree) -> None:
    inner = "/// ```\n" + "/// let x = 1;\n" * 13 + "/// ```\n"
    nested = "/// ````text\n" + inner + "/// ````\n" + "/// ~~~\n/// ```\n/// ~~~\npub fn a() {}\n"
    assert tree.measure({"src/new.rs": nested}).blocks == []
    trailing = "/// ```\n/// ``` not a close\n" + "/// let x = 1;\n" * 13 + "/// ```\n"
    assert tree.measure({"src/new.rs": trailing + "pub fn a() {}\n"}).blocks == []


DOC = block("///", 15).splitlines(keepends=True)
INDENTED = [f"    {line}" for line in DOC]
SEVEN = block("//", 7).splitlines(keepends=True)
ADDED = "/// Added.\n"
FN = "pub fn a() {}\n"
EXAMPLE = "".join(f"/// let x{i} = {i};\n" for i in range(21))
SIX = [f"// b {i}\n" for i in range(6)]
NEW_SIX = [f"// n {i}\n" for i in range(6)]
TWELVE = [f"// t {i}\n" for i in range(12)]
FOURTEEN = [f"// f {i}\n" for i in range(14)]
STARRED = [f" * line {i}\n" for i in range(14)]
REWORDED = [line.replace("Line", "Row") for line in DOC]
THIRTEEN = block("///", 13).splitlines(keepends=True)
OTHER_THIRTEEN = [f"/// Other {i}.\n" for i in range(13)]
ERRORS = "/// # Errors\n"


def joined(*parts: list[str] | str) -> str:
    return "".join(part if isinstance(part, str) else "".join(part) for part in parts)


# Each row: the files before, the files after, and the blocks reported as (path, line, length,
# was), `was` being the length of the old block it continues, 0 for none. Of the new blocks that
# keep counted lines of an old block, the one holding most of them, as git compares lines,
# continues it; any other may hold only the lines it keeps.
BLOCK_RULE = {
    "left alone": ({"src/a.rs": joined(DOC, FN)}, {"src/a.rs": joined(DOC, FN, "fn b() {}\n")}, []),
    "shortened": ({"src/a.rs": joined(DOC, FN)}, {"src/a.rs": joined(DOC[:7], DOC[9:], FN)}, []),
    "made longer by a line": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined(DOC[:7], ADDED, DOC[7:], FN)},
        [("src/a.rs", 1, 16, 15)],
    ),
    "split in two by a code line": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:6], "fn m() {}\n", TWELVE[6:], FN)},
        [],
    ),
    "split in two, each half made as long as the old block": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:6], NEW_SIX, "fn m() {}\n", TWELVE[6:], SIX, FN)},
        [("src/a.rs", 14, 12, 0)],
    ),
    "split in two, the second half made longer": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:6], "fn m() {}\n", TWELVE[6:], "// more\n", FN)},
        [("src/a.rs", 8, 7, 0)],
    ),
    "split in two, the second half made longer, a space added in the first": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined("// t  0\n", TWELVE[1:6], "fn m() {}\n", TWELVE[6:], "// more\n", FN)},
        [("src/a.rs", 8, 7, 0)],
    ),
    "split in two, the second half made longer by a line opening with an old one": (
        {"src/a.rs": joined(TWELVE, FN)},
        {"src/a.rs": joined(TWELVE[:6], "fn m() {}\n", TWELVE[6:], "/* t 0 */ // more\n", FN)},
        [("src/a.rs", 8, 7, 0)],
    ),
    "split in two, the second half's last line reworded": (
        {"src/a.rs": joined(FOURTEEN, FN)},
        {"src/a.rs": joined(FOURTEEN[:7], "fn m() {}\n", FOURTEEN[7:13], "// reworded\n", FN)},
        [("src/a.rs", 9, 7, 0)],
    ),
    "new above an old block, its first line the old one's": (
        {"src/a.rs": joined(SIX, FN)},
        {"src/a.rs": joined(SIX[:1], NEW_SIX[1:], "fn new() {}\n", SIX, FN)},
        [("src/a.rs", 1, 6, 0)],
    ),
    "a copy of its first lines put above it": (
        {"src/a.rs": joined(SIX, FN)},
        {"src/a.rs": joined(SIX[:4], "fn new() {}\n", SIX, FN)},
        [],
    ),
    "a copy of its first lines put above it, its last line reworded": (
        {"src/a.rs": joined(SIX, FN)},
        {"src/a.rs": joined(SIX[:4], "fn new() {}\n", SIX[:5], "// reworded\n", FN)},
        [],
    ),
    "a copy of its first lines put above it, made longer by a line": (
        {"src/a.rs": joined(SIX, FN)},
        {"src/a.rs": joined(SIX[:4], "fn new() {}\n", SIX, "// more\n", FN)},
        [("src/a.rs", 6, 7, 6)],
    ),
    "new": ({}, {"src/b.rs": joined(SIX, FN)}, [("src/b.rs", 1, 6, 0)]),
    "rewritten whole and shortened": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined(REWORDED[:14], FN)},
        [("src/a.rs", 1, 14, 0)],
    ),
    "moved unchanged to a new file": (
        {"src/a.rs": joined("fn keep() {}\n", DOC, FN)},
        {"src/a.rs": "fn keep() {}\n", "src/b.rs": joined(DOC, FN)},
        [("src/b.rs", 1, 15, 0)],
    ),
    "two blocks joined": (
        {"src/a.rs": joined(SEVEN, "fn a() {}\n", SIX[:3], "fn b() {}\n")},
        {"src/a.rs": joined(SEVEN, SIX[:3], "fn b() {}\n")},
        [("src/a.rs", 1, 10, 7)],
    ),
    "two blocks joined, as long as the longer": (
        {"src/a.rs": joined(SEVEN, "fn a() {}\n", SIX[:3], "fn b() {}\n")},
        {"src/a.rs": joined(SEVEN[:4], SIX[:3], "fn b() {}\n")},
        [],
    ),
    "reindented": (
        {"src/a.rs": joined(DOC, FN)},
        {"src/a.rs": joined("mod m {\n", INDENTED, "    ", FN, "}\n")},
        [],
    ),
    "its lines kept, its kind changed": (
        {"src/a.rs": joined("/*\n", STARRED, " */\n", FN)},
        {"src/a.rs": joined("/**\n", STARRED, " */\n", FN)},
        [("src/a.rs", 1, 16, 0)],
    ),
    "the fences at its edges removed": (
        {"src/a.rs": joined("/// ```\n", EXAMPLE, "/// ```\n", FN)},
        {"src/a.rs": joined(EXAMPLE, FN)},
        [("src/a.rs", 1, 21, 0)],
    ),
    "its lines moved into an Errors section, which add 13 others": (
        {"src/a.rs": joined(THIRTEEN, FN)},
        {"src/a.rs": joined(OTHER_THIRTEEN, ERRORS, THIRTEEN, FN)},
        [("src/a.rs", 1, 13, 0)],
    ),
    "its lines moved out of an Errors section, which held 13 others": (
        {"src/a.rs": joined(OTHER_THIRTEEN, ERRORS, THIRTEEN, FN)},
        {"src/a.rs": joined(THIRTEEN, FN)},
        [("src/a.rs", 1, 13, 0)],
    ),
    "its fences unmade by a change of whitespace alone": (
        {"src/a.rs": joined("/// ~~~\n", block("/// x", 19), "/// ~~~\n", FN)},
        {"src/a.rs": joined("/// ~ ~ ~\n", block("/// x", 19), "/// ~ ~ ~\n", FN)},
        [("src/a.rs", 1, 21, 0)],
    ),
}


@pytest.mark.parametrize("before,after,reported", BLOCK_RULE.values(), ids=BLOCK_RULE.keys())
def test_a_block_is_compared_with_the_old_block_it_keeps_a_counted_line_of(
    tree, before, after, reported
) -> None:
    tree.write(before)
    tree.base = tree.commit("before")
    result = tree.measure(after)
    assert [(b.path, b.line, b.length, b.was) for b in result.blocks] == reported


# Each row: a comment line before and after, and whether git's diff, which ignores whitespace,
# keeps the one as the other. A block holds an old line by the same rule.
SAME_LINE = {
    "a space added inside": ("// t 0", "// t  0", True),
    "a tab for a space": ("// t 0", "//\tt 0", True),
    "indented": ("/// t 0", "    /// t 0", True),
    "a carriage return at its end": ("// t 0", "// t 0\r", True),
    "a comment after it": ("// t 0", "/* t 0 */ // more", False),
    "another marker": ("// t 0", "/* t 0 */", False),
    "a vertical tab for a space": ("// t 0", "// t\v0", False),
    "a no-break space for a space": ("// t 0", "// t\u00a00", False),
}


@pytest.mark.parametrize("before,after,same", SAME_LINE.values(), ids=SAME_LINE.keys())
def test_two_lines_are_one_exactly_when_git_keeps_the_one_as_the_other(
    tmp_path, before, after, same
) -> None:
    for name, line in (("before.rs", before), ("after.rs", after)):
        (tmp_path / name).write_bytes(f"{line}\n".encode())
    diff = ["git", "diff", "--no-index", "--ignore-all-space", "--quiet", "before.rs", "after.rs"]
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1"}
    exit_code = subprocess.run(diff, cwd=tmp_path, env=env).returncode
    old, new = (limit.classify(f"{line}\n".encode()).content[0] for line in (before, after))
    assert (exit_code, old == new) == (0 if same else 1, same)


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
    head = commit({first: joined(NEW_SIX, FN), second: joined(SIX, "// b 6\nfn b() {}\n")}, base)
    result = limit.measure(tree.root, base, head)
    assert sorted((b.length, b.was) for b in result.blocks) == [(6, 0), (7, 6)]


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


# Each row: the repository's git config and the environment, either of which could put
# unchanged lines in the hunks despite -U0.
CONTEXT_SETTINGS = {
    "diff.context": ({"diff.context": "8"}, {}),
    "diff.interHunkContext": ({"diff.interHunkContext": "8"}, {}),
    "GIT_DIFF_OPTS": ({}, {"GIT_DIFF_OPTS": "-u8"}),
    "GIT_DIFF_OPTS, a blank line printed empty": (
        {"diff.suppressBlankEmpty": "true"},
        {"GIT_DIFF_OPTS": "-u8"},
    ),
}


@pytest.mark.parametrize("config,env", CONTEXT_SETTINGS.values(), ids=CONTEXT_SETTINGS.keys())
def test_no_git_setting_counts_an_unchanged_line_as_changed(tree, monkeypatch, config, env) -> None:
    tree.write({"src/a.rs": joined("fn a() {}\n", SIX, "\n", "fn z() {}\n")})
    tree.base = tree.commit("before")
    for key, value in config.items():
        tree.git("config", key, value)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    result = tree.measure({"src/a.rs": joined("fn b() {}\n", SIX, "\n", "fn y() {}\n")})
    assert [
        (f.comments_added, f.comments_removed, f.code_added, f.code_removed) for f in result.files
    ] == [(0, 0, 2, 2)]
    assert result.blocks == []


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
    over = tree.head({"src/new.rs": block("///", 6) + notes(19) + "pub fn a() {}\n"})
    done = run(tree, tree.base, over)
    assert done.returncode == 1
    lines = done.stdout.splitlines()
    assert lines[0].startswith("comment limit over: the amount, 1 block(s) over their cap.")
    assert "allowance 5 + 5 per 100 code lines = 6." in lines[0]
    assert lines[1:4] == [
        "Files that add the most comment lines:",
        "  src/new.rs: +25 -0",
        "Blocks over their cap:",
    ]
    assert lines[4] == "  src/new.rs:1: a /// block, 6 lines, cap 5"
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
    assert "::warning file=src/new.rs,line=1::A // block, 6 lines, cap 3." in warned.stdout
    assert "::warning file=src/new.rs,line=1::This file adds 26 comment lines" in warned.stdout
    assert "| `src/new.rs:1` | a // block, 6 lines, cap 3 |" in summary.read_text()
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
