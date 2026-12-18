#!/usr/bin/env python3
"""Hold the amount and the length of the comments a change adds to Rust sources.

The limits are stated in CONTRIBUTING.md ("Comments"); the numbers are the constants below.

A line counts as a comment line when it holds a comment and nothing else; a line with code and a
trailing comment is a code line, and a blank line is neither. Comments, strings and raw strings
are told apart by the lexer of ci_comments_only.py.

A block is a run of comment lines of one kind (`//!` or `/*!`, `///` or `/**`, `//` or `/*`);
blank lines inside it do not end it. A block is reported when it is over its cap and longer than
what it continues of one old block, by the rule of `Continued`: one it keeps comment lines of,
else one it moved anywhere, whole or in part, else what its own file lost. A block the change
leaves alone, shortens, splits or moves is never reported. One that was over its cap before is
reported with both lengths: not growing it is enough. A line whose whitespace alone changed is
kept.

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
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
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
    was: int = 0  # the old length it continues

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


class FileBlock(NamedTuple):
    side: Side
    block: Span
    old: bool

    @property
    def place(self) -> tuple[Side, str]:
        return self.side, self.block.style

    def counted_words(self) -> dict[int, str]:
        """The words of its lines that count towards its length, by line."""
        text = self.side.old if self.old else self.side.new
        return {at: w for at, w in zip(self.block.lines, self.block.words) if text.counted[at]}


class Continued:
    """Which old length each new block continues. The rule: a new block continues one old block of
    its kind at most, and an old line one new block carries is no other block's; its old length is
    the lines it holds, then a share of the lines of that block no block holds, up to its own
    length. A block carries all of a block with its words, else the lines it keeps, whichever block
    it continues, the lines whose words it has when moved, and when rewritten in its file what is
    left of the block it continues. Only lines counted towards a block's length are held or shared,
    and every pass ranks a pair by the lines the new block would hold at the moment it is paired. A
    block that keeps comment lines of old blocks of its kind continues one of them: one with the
    same words first, holding all of it, then the one it keeps the most lines of. A block that keeps
    none continues one the change removed whole with the same words (moved code); else, over its
    cap, one anywhere whose unheld lines share the words of more than half of its lines that have
    words (moved and edited), else what is left of one its own file lost, so that the most new
    blocks over their cap continue one at least as long. A block under its cap that is moved and
    edited goes last and is never reported: it takes the lines whose words it has beyond those the
    blocks continuing their block lack, when it shares two such lines or more and more than half of
    its own. Both passes over moved and edited blocks pair one at a time, against what is left."""

    def __init__(self, sides: list[Side]) -> None:
        self.held: dict[FileBlock, list[int]] = {}  # new block to the old lines it holds
        self.continuing: dict[FileBlock, list[FileBlock]] = {}  # old block to its new blocks
        self.unheld: dict[FileBlock, dict[int, str]] = {}  # old block to its lines no block holds
        shared: Counter[tuple[FileBlock, FileBlock]] = Counter()
        kept: dict[tuple[FileBlock, FileBlock], dict[int, int]] = {}  # old line to its new line
        every_old: list[FileBlock] = []
        whole_old: list[FileBlock] = []
        whole_new: list[FileBlock] = []
        for side in sides:
            owner: dict[int, FileBlock] = {}
            for b in blocks(side.old):
                old = FileBlock(side, b, True)
                owner.update(dict.fromkeys(b.lines, old))
                self.unheld[old] = old.counted_words()
                every_old.append(old)
            keeping = set()
            for b in blocks(side.new):
                new = FileBlock(side, b, False)
                olds = {n: owner.get(side.kept[n]) for n in b.lines}
                olds = {n: o for n, o in olds.items() if o is not None and o.block.style == b.style}
                for n, old in olds.items():
                    shared[new, old] += 1
                    keeping.add(old)
                    if side.new.counted[n] and side.kept[n] in self.unheld[old]:
                        kept.setdefault((new, old), {})[side.kept[n]] = n
                if not olds:
                    whole_new.append(new)
            whole_old += [old for old in dict.fromkeys(owner.values()) if old not in keeping]
        for new, old in sorted(
            shared,
            key=lambda pair: (
                pair[0].block.words != pair[1].block.words,
                -len(kept.get(pair, ())),
                -shared[pair],
            ),
        ):
            same = new.block.words == old.block.words
            self.pair(new, old, old.block.lines if same else kept.get((new, old), []))
        self.give_back_to_twins(kept)
        self.pair_copies(whole_old, whole_new)
        over, under = [], []
        for n in whole_new:
            if n not in self.held:
                (over if n.block.counted > BLOCK_CAPS[n.block.style] else under).append(n)
        self.pair_edited_moves(every_old, over)
        self.pair_in_file(every_old, over)
        self.take_moved_lines(every_old, under)
        self.was: dict[FileBlock, int] = {}  # new block to the old length it continues
        for old, news in self.continuing.items():
            spare = len(self.unheld[old])
            for new in news:
                extra = min(spare, new.block.counted - len(self.held[new]))
                self.was[new] = len(self.held[new]) + extra
                spare -= extra

    def give_back_to_twins(self, kept: dict[tuple[FileBlock, FileBlock], dict[int, int]]) -> None:
        """Holds each line Git kept in a block that does not continue its own, except in a twin
        whose block has a line no block keeps with the words of the new line Git aligned it with:
        the twin stands for that line, so the kept one stays free for a copy of its own block."""
        twin = {
            n: o
            for o, news in self.continuing.items()
            for n in news
            if n.block.words == o.block.words
        }
        kept_of: dict[FileBlock, list[int]] = {}
        for (_, old), lines in kept.items():
            kept_of.setdefault(old, []).extend(lines)
        free: dict[FileBlock, Counter[str]] = {}
        for (new, old), lines in kept.items():
            said = new.counted_words()
            if (o := twin.get(new, old)) is not old and new not in free:
                free[new] = Counter(o.counted_words().values())
                free[new].subtract(o.counted_words()[at] for at in kept_of.get(o, ()))
            for at, n in lines.items():
                if o is not old and free[new][said[n]] > 0:
                    free[new][said[n]] -= 1
                else:
                    self.unheld[old].pop(at, None)

    def pair(self, new: FileBlock, old: FileBlock, lines: Iterable[int]) -> None:
        """``new`` continues ``old`` and holds those of ``lines`` no block holds, unless it
        continues a block already or every line of ``old`` is held."""
        unheld = self.unheld[old]
        if new in self.held or not unheld:
            return
        held = [at for at in lines if at in unheld]
        for at in held:
            del unheld[at]
        self.held[new] = held
        self.continuing.setdefault(old, []).append(new)

    def room(self, old: FileBlock) -> int:
        """The lines of ``old`` no block holds and no block continuing it needs to reach its
        length."""
        needed = sum(n.block.counted - len(self.held[n]) for n in self.continuing.get(old, ()))
        return max(len(self.unheld[old]) - needed, 0)

    def pair_copies(self, old: list[FileBlock], new: list[FileBlock]) -> None:
        """Pairs each new block with a removed block of the same words: code moved unchanged."""
        over = [n for n in new if n.block.counted > BLOCK_CAPS[n.block.style]]
        # a copy goes first to a block whose file has no other block of its kind to continue
        removed_at = {o.place for o in old}
        added_at = {n.place for n in over}
        copies: dict[tuple[str, tuple[str, ...]], list[FileBlock]] = {}
        for o in sorted(old, key=lambda o: o.place in added_at):
            copies.setdefault((o.block.style, o.block.words), []).append(o)
        free = {words: iter(found) for words, found in copies.items()}
        for n in sorted(new, key=lambda n: n.place in removed_at):
            if found := next(free.get((n.block.style, n.block.words), iter(())), None):
                self.pair(n, found, found.block.lines)

    def pair_in_file(self, old: list[FileBlock], over: list[FileBlock]) -> None:
        """Pairs each new block over its cap that continues none with what is left of a block of
        its file, and holds as much of it as its own length."""
        left: dict[tuple[Side, str], tuple[list[tuple[int, FileBlock]], list[FileBlock]]] = {}
        for o in old:
            if room := self.room(o):
                left.setdefault(o.place, ([], []))[0].append((room, o))
        for n in over:
            if n not in self.held:
                left.setdefault(n.place, ([], []))[1].append(n)
        for olds, news in left.values():
            olds.sort(key=lambda found: found[0])
            news.sort(key=lambda n: n.block.counted)
            # each old block, shortest first, to the shortest new block it is as long as; the
            # new blocks left pair longest with longest with the old ones left
            unfit, fitted = [], 0
            for room, o in olds:
                if fitted < len(news) and room >= news[fitted].block.counted:
                    self.pair(news[fitted], o, list(self.unheld[o])[: news[fitted].block.counted])
                    fitted += 1
                else:
                    unfit.append((room, o))
            for n, (room, o) in zip(reversed(news[fitted:]), reversed(unfit)):
                self.pair(n, o, list(self.unheld[o])[:room])

    def pair_edited_moves(self, old: list[FileBlock], new: list[FileBlock]) -> None:
        """Pairs each new block with a block of its kind anywhere whose lines no block holds share
        the words of more than half of its lines with words: code moved and edited in its new
        place. The most lines shared go first, then the pair that leaves the new block least short
        of its length, then the new block with the fewest old blocks with room for it, then the old
        block with room for the fewest new blocks, so that a block with a choice leaves the block
        another needs, then the longer old block, then the diff's order."""
        position = {o: at for at, o in enumerate(old)}
        worded = [[w for w in n.counted_words().values() if w] for n in new]

        def rank(at: int, o: FileBlock) -> tuple[int, int, list[int]] | None:
            lines = self.sharing(worded[at], o)
            if 2 * len(lines) <= len(worded[at]):
                return None
            return -len(lines), max(new[at].block.counted - self.room(o), 0), lines

        def first(fitting: dict[int, dict[FileBlock, tuple]]) -> tuple[int, FileBlock]:
            roomy = [(at, o) for at, pairs in fitting.items() for o, r in pairs.items() if not r[1]]
            choices = Counter(at for at, _ in roomy)
            rivals = Counter(o for _, o in roomy)
            return min(
                ((at, o) for at, pairs in fitting.items() for o in pairs),
                key=lambda p: (
                    *fitting[p[0]][p[1]][:2],
                    choices[p[0]],
                    rivals[p[1]],
                    -p[1].block.counted,
                    p[0],
                    position[p[1]],
                ),
            )

        self.best_first(old, new, rank, first, lambda at, o, r: self.pair(new[at], o, r[2]))

    def take_moved_lines(self, old: list[FileBlock], under: list[FileBlock]) -> None:
        """A new block under its cap that continues none is never reported; it takes lines of old
        blocks only so that they are no spare for a block over its cap. It takes those whose words
        it has, beyond the words the blocks continuing the old block lack, when it shares two such
        lines or more and more than half of its lines with words. The most lines shared go first,
        then the pair that cuts least into the lines the blocks continuing the old block need to
        reach their length, then the diff's order."""
        if all(n.block.counted <= BLOCK_CAPS[n.block.style] for n in self.held):
            return
        free: dict[FileBlock, Counter[str]] = {}
        for o in old:
            words = o.counted_words()
            free[o] = Counter(w for w in self.unheld[o].values() if w)
            for n in self.continuing.get(o, ()):
                free[o] -= Counter(w for w in n.counted_words().values() if w) - Counter(
                    words[at] for at in self.held[n]
                )
        position = {o: at for at, o in enumerate(old)}
        said = [Counter(w for w in n.counted_words().values() if w) for n in under]

        def rank(at: int, o: FileBlock) -> tuple[int, int] | None:
            shared = sum(min(count, free[o][w]) for w, count in said[at].items())
            if shared < 2 or 2 * shared <= said[at].total():
                return None
            return -shared, max(shared - self.room(o), 0)

        def first(fitting: dict[int, dict[FileBlock, tuple]]) -> tuple[int, FileBlock]:
            return min(
                ((at, o) for at, pairs in fitting.items() for o in pairs),
                key=lambda p: (*fitting[p[0]][p[1]], p[0], position[p[1]]),
            )

        def take(at: int, o: FileBlock, _: tuple) -> None:
            for line, words in list(self.unheld[o].items()):
                if said[at][words] > 0 and free[o][words] > 0:
                    said[at][words] -= 1
                    free[o][words] -= 1
                    del self.unheld[o][line]

        self.best_first(old, under, rank, first, take)

    def best_first(
        self,
        old: list[FileBlock],
        new: list[FileBlock],
        rank: Callable[[int, FileBlock], tuple | None],
        first: Callable[[dict[int, dict[FileBlock, tuple]]], tuple[int, FileBlock]],
        take: Callable[[int, FileBlock, tuple], None],
    ) -> None:
        """Gives lines of old blocks to new ones one pair at a time: of the pairs ``rank`` allows,
        ``first`` picks one, ``take`` gives it its lines, and the pairs left with the same old block
        are ranked again, so that every pair is weighed against what the pairs before it left."""
        fitting: dict[int, dict[FileBlock, tuple]] = {}
        for at, olds in enumerate(self.word_matches(old, new)):
            if pairs := {o: r for o in olds if (r := rank(at, o))}:
                fitting[at] = pairs
        while fitting:
            at, o = first(fitting)
            take(at, o, fitting.pop(at)[o])
            for other, pairs in list(fitting.items()):
                if o in pairs:
                    if r := rank(other, o):
                        pairs[o] = r
                    else:
                        del pairs[o]
                if not pairs:
                    del fitting[other]

    def word_matches(self, old: list[FileBlock], new: list[FileBlock]) -> Iterator[list[FileBlock]]:
        """For each new block, the old blocks of its kind with a line no block holds whose words
        it has."""
        holding: dict[tuple[str, str], list[FileBlock]] = {}
        for o in old:
            for said in set(self.unheld[o].values()) - {""}:
                holding.setdefault((o.block.style, said), []).append(o)
        for n in new:
            yield list(
                dict.fromkeys(
                    o
                    for w in n.counted_words().values()
                    for o in holding.get((n.block.style, w), ())
                )
            )

    def sharing(self, said: list[str], old: FileBlock) -> list[int]:
        """The lines of ``old`` no block holds whose words are in ``said``, each at most as many
        times as there; a line with no words shares none."""
        wanted = Counter(said)
        lines = []
        for at, words in self.unheld[old].items():
            if words and wanted[words] > 0:
                wanted[words] -= 1
                lines.append(at)
        return lines

    def grown_blocks(self, side: Side) -> list[Block]:
        """The blocks of ``side``'s new text over their cap that are longer than the old length
        they continue."""
        found = []
        for b in blocks(side.new):
            if b.counted <= BLOCK_CAPS[b.style]:
                continue
            was = self.was.get(FileBlock(side, b, False), 0)
            if b.counted > was:
                found.append(Block(side.path, b.lines[0] + 1, b.style, b.counted, was))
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
    continued = Continued(sides)
    for side in sides:
        result.blocks.extend(continued.grown_blocks(side))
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
