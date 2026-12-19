#!/usr/bin/env python3
"""Hold the amount and the length of the comments a change adds to Rust sources.

The limits are stated in CONTRIBUTING.md ("Comments"); the numbers are the constants below.

A line counts as a comment line when it holds a comment and nothing else; a line with code and a
trailing comment is a code line, and a blank line is neither. Comments, strings and raw strings
are told apart by the lexer of ci_comments_only.py.

A block is a run of comment lines of one kind (`//!` or `/*!`, `///` or `/**`, `//` or `/*`);
blank lines inside it do not end it. A block is reported when it is over its cap and longer than
what it takes of the old blocks of its kind that git's diff of the file maps its unchanged lines
to. Of the new blocks that keep lines of an old block, the one holding most of its lines continues
it and takes its whole length, as git may pair the repeated lines of a copy with the copy (then the
one that keeps the most, then the first); any other takes only the lines it keeps, and of several
old blocks the longest take counts. Only a line that counts towards a length on both sides links
two blocks. Lines are compared as git's diff compares them, whitespace ignored, so a line whose
whitespace alone changed is kept and held. So a block the change leaves alone, shortens or splits
is never reported, and one that was over its cap before is reported only when it grows, with both
lengths; of a block and a whole copy of it, one is new. A block that keeps no counted line of an
old block of its kind (new, moved or rewritten whole) is compared with 0, so it is held to its cap:
over it, it is shortened or the pull request takes the `comments-ok` label.

The lines of a fenced code block inside a doc comment are tests and count for neither rule. A
`// SAFETY:` comment, to the end of its block, and the `# Safety`, `# Errors` and `# Panics`
sections of a doc comment do not count towards a block's length.

A line kept by the change whose kind changed, such as a doc line whose fences were removed,
counts as removed and added.

A file that carries `@generated` in its first lines, as rustfmt reads it, is left out. A moved
file counts only for the lines the move changed.

Usage:
    check_comment_limit.py [-C <repository>] [--warn] <base> [<head>]   (head defaults to HEAD)

The change is ``head`` against `git merge-base <base> <head>`. Exit code 0 = within the limits, or
over them under --warn; 1 = over a limit; 2 = the commits or files could not be read, under
--warn too.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ci_comments_only import Unlexed, blobs, decoded, git, pieces

COMMENT_ALLOWANCE = 20
COMMENTS_PER_100_CODE = 10
BLOCK_CAPS = {"//!": 25, "///": 12, "//": 5}
EXEMPT_DOC_SECTIONS = ("# Safety", "# Errors", "# Panics")
SAFETY = "SAFETY:"
GENERATED_MARK = b"@generated"
GENERATED_LINES = 5
FENCE = re.compile(r"(`{3,}|~{3,})(.*)")
MOST_FILES = 10
MOST_ANNOTATIONS = 10
WHITESPACE = b" \t\r"  # what git's diff ignores in a line under --ignore-all-space

ROOT = Path(__file__).resolve().parents[1]
NO_BLOB = re.compile(r"^0+$")
HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Lines:
    """What each line of one Rust text is, by its index from 0."""

    kind: list[str]  # "code", "comment", "blank", or "doctest" (a fenced doc line)
    style: list[str | None]  # the kind of comment, a key of BLOCK_CAPS
    counted: list[bool]  # counts towards its block's length
    content: list[bytes]  # the line without whitespace, as git's diff compares lines


@dataclass
class Hunk:
    old_start: int  # index from 0 of the first line removed, or of the line inserted before
    old_count: int
    new_start: int
    new_count: int

    @property
    def removed(self) -> range:
        return range(self.old_start, self.old_start + self.old_count)


@dataclass
class FileDiff:
    path: str = ""
    old_blob: str = ""
    new_blob: str = ""
    hunks: list[Hunk] = field(default_factory=list)


@dataclass(frozen=True)
class Span:
    """One comment block of a text; only its counted lines link it to a block of the other text."""

    style: str
    first: int  # its first line, by index from 0
    counted: tuple[int, ...]  # by index from 0, the lines that count towards its length
    content: tuple[bytes, ...]  # those lines' content, as Lines.content


@dataclass(frozen=True)
class Block:
    path: str
    line: int  # from 1
    style: str
    length: int
    was: int = 0  # the length of the old block it continues, 0 for none

    @property
    def cap(self) -> int:
        return BLOCK_CAPS[self.style]

    @property
    def was_over_cap(self) -> bool:
        """Not growing such a block is enough."""
        return self.was > self.cap

    def describe(self) -> str:
        if self.was_over_cap:
            return (
                f"a {self.style} block, was {self.was}, now {self.length}, cap {self.cap}: "
                "do not make it longer"
            )
        return f"a {self.style} block, {self.length} lines, cap {self.cap}"


@dataclass
class FileCount:
    path: str
    comments_added: int = 0
    comments_removed: int = 0
    code_added: int = 0
    code_removed: int = 0
    first_added_comment: int = 0  # from 1; 0 = none


@dataclass
class Result:
    files: list[FileCount]
    blocks: list[Block]
    generated: list[str]

    @property
    def comments_added(self) -> int:
        return sum(f.comments_added for f in self.files)

    @property
    def comments_removed(self) -> int:
        return sum(f.comments_removed for f in self.files)

    @property
    def net_code(self) -> int:
        return sum(f.code_added - f.code_removed for f in self.files)

    @property
    def allowance(self) -> int:
        return COMMENT_ALLOWANCE + max(self.net_code, 0) * COMMENTS_PER_100_CODE // 100

    @property
    def over_amount(self) -> bool:
        return self.comments_added - self.comments_removed > self.allowance

    @property
    def over(self) -> bool:
        return self.over_amount or bool(self.blocks)


def comment_style(text: str, start: int, kind: str) -> str:
    if kind == "doc":
        return "//!" if text[start + 2] == "!" else "///"
    return "//"


def comment_words(part: str) -> str:
    """One line of a comment without its markers."""
    part = part.strip()
    for marker in ("///", "//!", "//", "/**", "/*!", "/*"):
        if part.startswith(marker):
            part = part[len(marker) :]
            break
    if part.endswith("*/"):
        part = part[:-2]
    return part.strip().lstrip("*").strip()


def classify(data: bytes) -> Lines:
    """Each line's kind, comment style and whether it counts towards its block's length. Raises
    Unlexed for a text the lexer cannot read."""
    text = decoded(data)
    # as git numbers lines, in the bytes: a final newline ends the last line and opens none, and a
    # byte order mark alone is one
    count = data.count(b"\n") + (bool(data) and not data.endswith(b"\n"))
    code = [False] * count
    style: list[str | None] = [None] * count
    words = [""] * count
    line = 0
    for kind, start, end in pieces(text):
        if kind == "code":
            char = text[start]
            if char == "\n":
                line += 1
            elif not char.isspace():
                code[line] = True
            continue
        span = text[start:end]
        if kind == "literal":
            for at in range(line, line + span.count("\n") + 1):
                code[at] = True
        else:
            this = comment_style(text, start, kind)
            for offset, part in enumerate(span.split("\n")):
                if part.strip() and style[line + offset] is None:
                    style[line + offset] = this
                    words[line + offset] = comment_words(part)
        line += span.count("\n")

    kinds, counted = [], []
    block, fence, exempt = None, "", False
    for at in range(count):
        if code[at]:
            kinds.append("code")
            block = None
        elif style[at] is None:
            kinds.append("blank")
        else:
            if style[at] != block:
                block, fence, exempt = style[at], "", False
            said = words[at]
            if block == "//":
                exempt = exempt or said.startswith(SAFETY)
                kinds.append("comment")
            elif fence:
                if closes(fence, said):
                    fence = ""
                kinds.append("doctest")
            elif opened := FENCE.fullmatch(said):
                fence = opened.group(1)
                kinds.append("doctest")
            else:
                if said.startswith("#"):
                    exempt = said.rstrip(" #") in EXEMPT_DOC_SECTIONS
                kinds.append("comment")
        counted.append(kinds[-1] == "comment" and not exempt)
    lines = data.split(b"\n")[:count]
    return Lines(kinds, style, counted, [line.translate(None, WHITESPACE) for line in lines])


def closes(fence: str, said: str) -> bool:
    """Markdown's rule: the fence's character, at least as many, and nothing after."""
    found = FENCE.fullmatch(said)
    return bool(
        found
        and found.group(1)[0] == fence[0]
        and len(found.group(1)) >= len(fence)
        and not found.group(2).strip()
    )


def generated(data: bytes) -> bool:
    head = data.split(b"\n", GENERATED_LINES)[:GENERATED_LINES]
    return any(GENERATED_MARK in line for line in head)


def unquote(path: bytes) -> str:
    """A path as git prints it, C-quoted where it holds an unusual byte."""
    if path.startswith(b'"') and path.endswith(b'"'):
        path = path[1:-1].decode("unicode_escape").encode("latin-1")
    return path.decode("utf-8", "replace")


def diffs(repository: Path, base: str, head: str) -> list[FileDiff]:
    """Every changed Rust file with its blobs and hunks; a moved file is paired with its old self.
    The hunks ignore whitespace, so a line whose whitespace alone changed is kept, yet a file whose
    whitespace alone changed is read too: such a change can turn a line into a counted one."""
    aligned = {
        (f.path, f.old_blob, f.new_blob): f.hunks
        for f in parsed_diff(repository, base, head, "--ignore-all-space")
    }
    changed = [f for f in parsed_diff(repository, base, head) if f.old_blob != f.new_blob]
    for f in changed:
        f.hunks = aligned.get((f.path, f.old_blob, f.new_blob), [])
    return changed


def parsed_diff(repository: Path, base: str, head: str, *options: str) -> list[FileDiff]:
    out = git(
        repository,
        "-c",
        "core.quotePath=false",
        "diff",
        "-U0",
        "-M",
        *options,
        "--full-index",
        "--no-color",
        "--text",
        "--no-ext-diff",
        "--no-textconv",
        "--no-relative",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        base,
        head,
        "--",
        ":(top)*.rs",
    )
    files: list[FileDiff] = []
    header = False
    old = new = 0  # by index from 0, the next line of each side in the hunk read
    changed: Hunk | None = None
    for raw in out.split(b"\n"):
        if raw.startswith(b"diff --git "):
            files.append(FileDiff())
            header = True
        elif files and (hunk := HUNK.match(raw)):
            header, changed = False, None
            old_line, old_count, new_line, new_count = hunk.groups()
            old = int(old_line) - (old_count != b"0")
            new = int(new_line) - (new_count != b"0")
        elif header:
            if raw.startswith(b"index "):
                files[-1].old_blob, files[-1].new_blob = raw.split()[1].decode().split("..")
            elif raw.startswith((b"--- ", b"+++ ")) and raw[4:] != b"/dev/null":
                # the new path wins over the old one, which names a removed file
                if raw.startswith(b"+") or not files[-1].path:
                    files[-1].path = unquote(raw[4:])[2:]
        elif raw.startswith((b"-", b"+")):
            if changed is None:
                changed = Hunk(old, 0, new, 0)
                files[-1].hunks.append(changed)
            if raw.startswith(b"-"):
                changed.old_count, old = changed.old_count + 1, old + 1
            else:
                changed.new_count, new = changed.new_count + 1, new + 1
        elif not raw.startswith(b"\\"):
            # a kept line, which diff.interHunkContext or GIT_DIFF_OPTS shows despite -U0
            changed, old, new = None, old + 1, new + 1
    return files


def new_to_old(hunks: list[Hunk], length: int) -> list[int | None]:
    """For each new line, the old line it was kept from; None for an added line."""
    mapped: list[int | None] = [None] * length
    old = new = 0
    for hunk in hunks:
        while new < hunk.new_start:
            mapped[new] = old
            old, new = old + 1, new + 1
        old, new = hunk.old_start + hunk.old_count, hunk.new_start + hunk.new_count
    while new < length:
        mapped[new] = old
        old, new = old + 1, new + 1
    return mapped


def blocks(lines: Lines) -> list[Span]:
    found: list[list] = []
    style = None
    for at, kind in enumerate(lines.kind):
        if kind == "code":
            style = None
        elif kind != "blank":
            if lines.style[at] != style:
                style = lines.style[at]
                found.append([style, at, []])
            if lines.counted[at]:
                found[-1][2].append(at)
    return [
        Span(style, first, tuple(counted), tuple(lines.content[at] for at in counted))
        for style, first, counted in found
    ]


@dataclass
class Side:
    """One changed file, read before and after."""

    path: str
    hunks: list[Hunk]
    old: Lines
    new: Lines
    kept: list[int | None]  # for each new line, the old line it was kept from

    def count(self) -> FileCount:
        """Each removed line by its old kind and each added line by its new kind; a kept line
        whose kind changed is both."""
        removed = [o for h in self.hunks for o in h.removed]
        added = []
        for n, o in enumerate(self.kept):
            if o is None:
                added.append(n)
            elif self.old.kind[o] != self.new.kind[n]:
                removed.append(o)
                added.append(n)
        count = FileCount(self.path)
        for o in removed:
            count.comments_removed += self.old.kind[o] == "comment"
            count.code_removed += self.old.kind[o] == "code"
        for n in added:
            count.comments_added += self.new.kind[n] == "comment"
            count.code_added += self.new.kind[n] == "code"
            if self.new.kind[n] == "comment" and not count.first_added_comment:
                count.first_added_comment = n + 1
        return count

    def grown_blocks(self) -> list[Block]:
        """The new blocks over their cap that are longer than what they take of the old blocks of
        their kind. Of the new blocks that keep counted lines of an old block, the one holding most
        of its lines continues it and takes its whole length (then the one that keeps the most,
        then the first); any other takes only the lines it keeps."""
        olds, news = blocks(self.old), blocks(self.new)
        owner = {at: i for i, b in enumerate(olds) for at in b.counted}
        keeps = [
            Counter(
                owner[self.kept[n]]
                for n in b.counted
                if self.kept[n] in owner and olds[owner[self.kept[n]]].style == b.style
            )
            for b in news
        ]
        old_lines = [Counter(b.content) for b in olds]
        heir: dict[int, int] = {}
        rank: dict[int, tuple[int, int]] = {}  # the heir's
        for j, counts in enumerate(keeps):
            lines = Counter(news[j].content)
            for i, k in counts.items():
                # the lines it holds first, as git may pair the repeated lines of a copy with the
                # copy; counted over the block with fewer distinct lines, as one may pair with many
                fewer, more = sorted((old_lines[i], lines), key=len)
                this = (sum(min(n, more[line]) for line, n in fewer.items()), k)
                if i not in heir or this > rank[i]:
                    heir[i], rank[i] = j, this
        found = []
        for j, b in enumerate(news):
            was = max((len(olds[i].counted) for i in keeps[j] if heir[i] == j), default=0)
            kept = max((k for i, k in keeps[j].items() if heir[i] != j), default=0)
            length = len(b.counted)
            if length > max(was, kept, BLOCK_CAPS[b.style]):
                found.append(Block(self.path, b.first + 1, b.style, length, was))
        return found


def measure(repository: Path, base: str, head: str) -> Result:
    """Raises CalledProcessError when git cannot read the commits, Unlexed for a file the lexer
    cannot read."""
    merge_base = git(repository, "merge-base", base, head).decode().strip()
    changed = diffs(repository, merge_base, head)
    ids = list(
        dict.fromkeys(
            blob for f in changed for blob in (f.old_blob, f.new_blob) if not NO_BLOB.match(blob)
        )
    )
    texts = dict(zip(ids, blobs(repository, ids)))
    result = Result([], [], [])
    for f in changed:
        old_data = b"" if NO_BLOB.match(f.old_blob) else texts[f.old_blob]
        new_data = b"" if NO_BLOB.match(f.new_blob) else texts[f.new_blob]
        if generated(old_data) or generated(new_data):
            result.generated.append(f.path)
            continue
        try:
            old, new = classify(old_data), classify(new_data)
        except Unlexed as error:
            raise Unlexed(f"{f.path}: {error}") from error
        side = Side(f.path, f.hunks, old, new, new_to_old(f.hunks, len(new.kind)))
        result.files.append(side.count())
        result.blocks.extend(side.grown_blocks())
    return result


def verdict_line(result: Result, warn: bool) -> str:
    over = []
    if result.over_amount:
        over.append("the amount")
    if result.blocks:
        over.append(f"{len(result.blocks)} block(s) over their cap")
    state = "over: " + ", ".join(over) if over else "within the limits"
    if over and warn:
        state += " (a warning for now)"
    net = result.comments_added - result.comments_removed
    return (
        f"comment limit {state}. Comment lines +{result.comments_added} "
        f"-{result.comments_removed} = {net:+d}; code lines {result.net_code:+d}; allowance "
        f"{COMMENT_ALLOWANCE} + {COMMENTS_PER_100_CODE} per 100 code lines = {result.allowance}."
    )


def most_adding(result: Result) -> list[FileCount]:
    adding = [f for f in result.files if f.comments_added > f.comments_removed]
    adding.sort(key=lambda f: (f.comments_removed - f.comments_added, f.path))
    return adding[:MOST_FILES]


def escape(value: str, property_value: bool = False) -> str:
    value = value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return value.replace(":", "%3A").replace(",", "%2C") if property_value else value


def annotate(result: Result, warn: bool) -> None:
    """GitHub's annotations and the step summary."""
    level = "warning" if warn else "error"
    notes = [
        (b.path, b.line, b.describe()[0].upper() + b.describe()[1:] + ".") for b in result.blocks
    ]
    if result.over_amount:
        notes += [
            (
                f.path,
                f.first_added_comment,
                f"This file adds {f.comments_added} comment lines; "
                f"the change is over its allowance of {result.allowance}.",
            )
            for f in most_adding(result)
        ]
    for path, line, message in notes[:MOST_ANNOTATIONS]:
        print(f"::{level} file={escape(path, True)},line={line}::{escape(message)}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    rows = ["### Rust comment limit", "", verdict_line(result, warn), ""]
    if result.over_amount:
        rows += ["| File | Comment lines added | removed |", "|---|---|---|"]
        rows += [
            f"| `{f.path}` | {f.comments_added} | {f.comments_removed} |"
            for f in most_adding(result)
        ]
        rows.append("")
    if result.blocks:
        rows += ["| Block | Length |", "|---|---|"]
        rows += [f"| `{b.path}:{b.line}` | {b.describe()} |" for b in result.blocks]
        rows.append("")
    with open(summary, "a", encoding="utf-8") as out:
        out.write("\n".join(rows) + "\n")


def report(result: Result, warn: bool) -> None:
    print(verdict_line(result, warn))
    if result.over_amount:
        print("Files that add the most comment lines:")
        for f in most_adding(result):
            print(f"  {f.path}: +{f.comments_added} -{f.comments_removed}")
    if result.blocks:
        print("Blocks over their cap:")
        for b in result.blocks:
            print(f"  {b.path}:{b.line}: {b.describe()}")
    if result.generated:
        print(f"Left out as generated: {', '.join(result.generated)}")
    if os.environ.get("GITHUB_ACTIONS") == "true" and result.over:
        annotate(result, warn)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hold the amount and the length of the comments a change adds to Rust sources."
    )
    parser.add_argument(
        "-C",
        dest="repository",
        type=Path,
        default=ROOT,
        help="the repository to read (default: the one this script is in)",
    )
    parser.add_argument(
        "--warn", action="store_true", help="print a result over the limits and exit 0"
    )
    parser.add_argument("base", help="the commit the change is measured from, by its merge base")
    parser.add_argument(
        "head", nargs="?", default="HEAD", help="the commit carrying the change (default: HEAD)"
    )
    args = parser.parse_args(argv)
    try:
        result = measure(args.repository.resolve(), args.base, args.head)
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode("utf-8", "replace").strip() or error
        print(f"check_comment_limit: {message}", file=sys.stderr)
        return 2
    except Unlexed as error:
        print(f"check_comment_limit: not readable as Rust: {error}", file=sys.stderr)
        return 2
    report(result, args.warn)
    return 1 if result.over and not args.warn else 0


if __name__ == "__main__":
    sys.exit(main())
