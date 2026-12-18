#!/usr/bin/env python3
"""Hold the amount and the length of the comments a change adds to Rust sources.

The limits are stated in CONTRIBUTING.md ("Comments"); the numbers are the constants below.

A line counts as a comment line when it holds a comment and nothing else; a line with code and a
trailing comment is a code line, and a blank line is neither. Comments, strings and raw strings
are told apart by the lexer of ci_comments_only.py.

A block is a run of comment lines of one kind (`//!` or `/*!`, `///` or `/**`, `//` or `/*`);
blank lines inside it do not end it. A block is reported when it is over its cap and longer than
the longest old block of its kind it continues: one it keeps a comment line of; for a block that
keeps none, one the change removed whole: with the same words anywhere (moved code), else the one
in the same order among the blocks of its kind its hunk removed. A removed block is continued once
at most, and moves pair first. A block the change leaves alone, shortens or moves is never
reported. One that was over its cap before is reported with both lengths: not growing it is
enough.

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
import bisect
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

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

ROOT = Path(__file__).resolve().parents[1]
NO_BLOB = re.compile(r"^0+$")
HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Lines:
    """What each line of one Rust text is, by its index from 0."""

    kind: list[str]  # "code", "comment", "blank", or "doctest" (a fenced doc line)
    style: list[str | None]  # the kind of comment, a key of BLOCK_CAPS
    counted: list[bool]  # counts towards its block's length
    words: list[str]  # a comment line without its markers


@dataclass
class Hunk:
    old_start: int  # index from 0 of the first line removed, or of the line inserted before
    old_count: int
    new_start: int
    new_count: int


@dataclass
class FileDiff:
    path: str = ""
    old_blob: str = ""
    new_blob: str = ""
    hunks: list[Hunk] = field(default_factory=list)


@dataclass(frozen=True)
class Span:
    """One comment block of a text."""

    style: str
    lines: tuple[int, ...]  # by index from 0, without the blank lines inside it
    counted: int
    words: tuple[str, ...]  # of each comment line, so that moved code matches


@dataclass(frozen=True)
class Block:
    path: str
    line: int  # from 1
    style: str
    length: int
    was: int = 0  # the length of the old block it continues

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
    return Lines(kinds, style, counted, words)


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
    """Every changed Rust file with its blobs and hunks; a moved file is paired with its old self."""
    out = git(
        repository,
        "-c",
        "core.quotePath=false",
        "diff",
        "-U0",
        "-M",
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
    for raw in out.split(b"\n"):
        if raw.startswith(b"diff --git "):
            files.append(FileDiff())
            header = True
        elif files and (hunk := HUNK.match(raw)):
            header = False
            old, old_count, new, new_count = hunk.groups()
            old_count = 1 if old_count is None else int(old_count)
            new_count = 1 if new_count is None else int(new_count)
            files[-1].hunks.append(
                Hunk(
                    int(old) - (1 if old_count else 0),
                    old_count,
                    int(new) - (1 if new_count else 0),
                    new_count,
                )
            )
        elif header and raw.startswith(b"index "):
            files[-1].old_blob, files[-1].new_blob = raw.split()[1].decode().split("..")
        elif header and raw.startswith((b"--- ", b"+++ ")) and raw[4:] != b"/dev/null":
            # the new path wins over the old one, which names a removed file
            if raw.startswith(b"+") or not files[-1].path:
                files[-1].path = unquote(raw[4:])[2:]
    return [f for f in files if f.hunks]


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
                found.append([style, [], 0, []])
            found[-1][1].append(at)
            found[-1][2] += lines.counted[at]
            found[-1][3].append(lines.words[at])
    return [Span(style, tuple(at), counted, tuple(words)) for style, at, counted, words in found]


@dataclass(eq=False)
class Side:
    """One changed file, read before and after; two are told apart by identity, not by ``path``,
    as two paths may print alike."""

    path: str
    hunks: list[Hunk]
    old: Lines
    new: Lines
    kept: list[int | None]  # for each new line, the old line it was kept from

    def count(self) -> FileCount:
        """Each removed line by its old kind and each added line by its new kind; a kept line
        whose kind changed is both."""
        removed = [o for h in self.hunks for o in range(h.old_start, h.old_start + h.old_count)]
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

    def removed_whole(self) -> list[Span]:
        """The old blocks the change kept no comment line of."""
        kept = set(self.kept)
        return [b for b in blocks(self.old) if kept.isdisjoint(b.lines)]

    def added_whole(self) -> list[Span]:
        """The new blocks over their cap the change kept no line of."""
        return [
            b
            for b in blocks(self.new)
            if b.counted > BLOCK_CAPS[b.style] and all(self.kept[n] is None for n in b.lines)
        ]

    @cached_property
    def starts(self) -> tuple[list[int], list[int]]:
        """The first old and the first new line of each hunk."""
        return [h.old_start for h in self.hunks], [h.new_start for h in self.hunks]

    def hunk(self, line: int, old: bool) -> int:
        """The index of the hunk that removed (``old``) or added ``line``."""
        old_starts, new_starts = self.starts
        return bisect.bisect_right(old_starts if old else new_starts, line) - 1

    def grown_blocks(self, removed: RemovedBlocks) -> list[Block]:
        """The blocks of the new text over their cap that are longer than the old blocks they
        continue: those whose comment lines they keep, else the one ``removed`` pairs them with."""
        owner: dict[int, Span] = {}
        for b in blocks(self.old):
            owner.update(dict.fromkeys(b.lines, b))
        found = []
        for b in blocks(self.new):
            if b.counted <= BLOCK_CAPS[b.style]:
                continue
            sources = {self.kept[n] for n in b.lines} - {None}
            if sources:
                was = max(
                    (owner[o].counted for o in sources if o in owner and owner[o].style == b.style),
                    default=0,
                )
            else:
                was = removed.continued(self, b)
            if b.counted > was:
                found.append(Block(self.path, b.lines[0] + 1, b.style, b.counted, was))
        return found


class FileBlock(NamedTuple):
    side: Side
    block: Span
    old: bool

    def place(self) -> tuple[Side, int, str]:
        """Its file, the hunk of its first line and its kind."""
        return self.side, self.side.hunk(self.block.lines[0], self.old), self.block.style


class RemovedBlocks:
    """The old blocks the change kept no comment line of, each continued by one new block at most
    of those over their cap that keep none. A block with the same words continues one anywhere
    (moved code), and moves pair first; the rest pair in their order within each hunk. Of identical
    copies, a move takes first those whose hunk has no other block of their kind to pair with."""

    def __init__(self, sides: list[Side]) -> None:
        removed = [FileBlock(side, b, True) for side in sides for b in side.removed_whole()]
        added = [FileBlock(side, b, False) for side in sides for b in side.added_whole()]
        removed_at = {r.place() for r in removed}
        added_at = {a.place() for a in added}
        copies: dict[tuple[str, tuple[str, ...]], list[FileBlock]] = {}
        for r in sorted(removed, key=lambda r: r.place() in added_at):
            copies.setdefault((r.block.style, r.block.words), []).append(r)
        free = {words: iter(found) for words, found in copies.items()}
        self.pairs: dict[FileBlock, FileBlock] = {}  # new block to old
        for a in sorted(added, key=lambda a: a.place() in removed_at):
            if copy := next(free.get((a.block.style, a.block.words), iter(())), None):
                self.pairs[a] = copy
        moved = set(self.pairs.values())
        in_place: dict[tuple[Side, int, str], tuple[list[FileBlock], list[FileBlock]]] = {}
        for r in removed:
            if r not in moved:
                in_place.setdefault(r.place(), ([], []))[0].append(r)
        for a in added:
            if a not in self.pairs:
                in_place.setdefault(a.place(), ([], []))[1].append(a)
        for old_blocks, new_blocks in in_place.values():
            self.pairs.update(zip(new_blocks, old_blocks))

    def continued(self, side: Side, block: Span) -> int:
        """The length of the old block paired with ``block``; 0 when there is none."""
        old = self.pairs.get(FileBlock(side, block, False))
        return old.block.counted if old else 0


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
    sides = []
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
        sides.append(side)
    removed = RemovedBlocks(sides)
    for side in sides:
        result.blocks.extend(side.grown_blocks(removed))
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
