#!/usr/bin/env python3
"""Whether a change edits nothing but comments in Rust sources.

A comment is not part of the program, so a change that edits comments alone builds what the
commit it was made on built, but for two things. A line number can move (`line!()`, a panic's
location), which no end-to-end test compares. Grand Central's build id changes, since
crates/grand_central/build_id.rs hashes that crate's sources whole; peers built from one tree,
as in one run, still agree. The PR Test workflow skips the lanes on GPU runners (the card tier)
for such a pull request; a push inherits them by the version-only rule
(scripts/ci_version_only.py), from a commit whose own run outside a pull request passed.

This script is the decision. Every file changed between the two commits must be a `.rs` file, a
regular file modified in place (same path, same mode), whose code is the same on both sides. The
code is the text with every comment removed, cut into words at whitespace and where a comment
stood; a literal (a string, a raw string, a byte or C string, a char) stays whole, so a `//`
inside one is text. Equal words mean the compiler reads equal tokens. A file the lexer cannot
read to its end (an unterminated comment or literal, a text that is not UTF-8, a shebang line)
is not comment-only.

Doc comments (`///`, `//!`, `/** */`, `/*! */`) are `#[doc]` attributes to the compiler: they
reach every macro on their item. A doc comment counts as a comment only in a file that writes
none of DOC_READERS as a derive or an attribute, by its own name or by one a `use … as` item of
the head gives it. Every Rust file of the head is read for those items with its comments removed,
so a comment or a line break inside one hides no name, and a Rust file of the head that cannot be
read gives no comment-only verdict. Names compare as rustc compares them: XID characters, in NFC.
A macro written by another macro's expansion is not seen (no macro of the workspace writes one).
A `#[doc = "..."]` attribute is code.

A code block in a doc comment is a doctest. Doctests run on a CPU lane, as do the lint, the unit
tests and the docs build, and this verdict skips none of them; the GPU lanes run the built
binaries, which hold no doctest. So a doctest edit may skip the GPU lanes and is still tested.

Usage:
    ci_comments_only.py [-C <repository>] <base> [<head>]      (head defaults to HEAD)

Exit code 0 = comment-only (the number of files is printed), 1 = not (the first file that is
more, and why, is printed), 2 = the commits or their files could not be read.
"""

from __future__ import annotations

import argparse
import functools
import re
import subprocess
import sys
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The macros that read the doc comments of the items they expand, by a name their derive or
# attribute is written with, each with what the doc text becomes. A macro not known for certain
# belongs here: what it costs is a full run.
DOC_READERS = {
    **dict.fromkeys(("Parser", "Args", "Subcommand", "ValueEnum"), "clap: the --help text"),
    "JsonSchema": "schemars: the JSON schema's descriptions",
    **dict.fromkeys(
        ("utoipa", "ToSchema", "IntoParams", "ToResponse", "IntoResponses", "OpenApi"),
        "utoipa: the OpenAPI document's descriptions",
    ),
    **dict.fromkeys(("pyclass", "pymethods", "pyfunction", "pymodule"), "pyo3: Python's __doc__"),
    **dict.fromkeys(("tool", "prompt"), "rmcp: the description an MCP server gives a model"),
}
# A raw string's opening: a byte or C prefix, `r`, its hashes and the quote.
RAW_STRING = re.compile(r'[bc]?r(#*)"')
# A char literal from its quote: one character or one escape, then the closing quote. A lifetime
# or a label (`'a`) has no closing quote there.
CHAR = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F_]{1,6}\}|x[0-9a-fA-F]{2}|.)|[^\\'\n])'")


def characters(belongs: Callable[[str], bool]) -> str:
    """A regex class of every character ``belongs`` takes."""
    points = [p for p in range(sys.maxunicode + 1) if belongs(chr(p))]
    starts = [p for i, p in enumerate(points) if not i or points[i - 1] != p - 1]
    ends = [p for i, p in enumerate(points) if i + 1 == len(points) or points[i + 1] != p + 1]
    return (
        "["
        + "".join(f"{re.escape(chr(a))}-{re.escape(chr(b))}" for a, b in zip(starts, ends))
        + "]"
    )


# Whitespace and a name as Rust reads them: a name is XID_Start or `_`, then XID_Continue, the
# classes str.isidentifier reads too.
SPACE = r"[\t\n\v\f\r \x85\u200e\u200f\u2028\u2029]"
IDENTIFIER = characters(str.isidentifier) + characters(lambda c: ("a" + c).isidentifier()) + "*"
ATTRIBUTE = re.compile(rf"#{SPACE}*!?{SPACE}*\[")
NAME = re.compile(IDENTIFIER)
# A `use` or `extern crate` item, and a name it gives another (`Parser as Options`).
USE_ITEM = re.compile(rf"\b(?:use|extern{SPACE}+crate)\b[^;]*")
RENAME = re.compile(rf"({IDENTIFIER}){SPACE}+as{SPACE}+(?:r#)?({IDENTIFIER})")
REGULAR_FILE = ("100644", "100755")
STATUS = {"A": "added", "D": "removed", "T": "its type changed"}


class Unlexed(Exception):
    """A Rust text the lexer cannot read to its end; the message says what stopped it."""


@dataclass(frozen=True)
class Code:
    """What the compiler reads of a Rust text."""

    words: tuple[str, ...]  # comments removed, a literal whole
    with_docs: tuple[str, ...]  # the words with each doc comment in its place, as one word
    attribute_names: frozenset[str]  # every name written inside an attribute
    renames: frozenset[tuple[str, str]]  # (name, new name) of every `use … as`


@dataclass(frozen=True)
class Change:
    """One file that differs between the commits, as `git diff --raw` gives it."""

    status: str
    path: str
    old_mode: str
    new_mode: str
    old_blob: str
    new_blob: str


@dataclass(frozen=True)
class Verdict:
    comment_only: bool
    reason: str  # comment-only: how many files; otherwise the first file that is more, and why


def pieces(text: str) -> Iterator[tuple[str, int, int]]:
    """(kind, start, end) over a Rust text in order: kind is "comment", "doc" (a doc comment),
    "literal", or "code" (one character)."""
    if text.startswith("#!") and not text.startswith("#!["):
        raise Unlexed("a shebang line, which the compiler skips whole")
    i, n = 0, len(text)
    while i < n:
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            doc = text.startswith("//!", i) or (
                text.startswith("///", i) and not text.startswith("////", i)
            )
            yield ("doc" if doc else "comment"), i, end
            i = end
        elif text.startswith("/*", i):
            doc = text.startswith("/*!", i) or (
                text.startswith("/**", i) and not text.startswith(("/***", "/**/"), i)
            )
            depth, end = 1, i + 2
            while depth:
                if end >= n:
                    raise Unlexed("an unterminated block comment")
                if text.startswith("/*", end):
                    depth, end = depth + 1, end + 2
                elif text.startswith("*/", end):
                    depth, end = depth - 1, end + 2
                else:
                    end += 1
            yield ("doc" if doc else "comment"), i, end
            i = end
        elif (raw := RAW_STRING.match(text, i)) and not (
            i and (text[i - 1].isalnum() or text[i - 1] == "_")
        ):
            close = '"' + raw.group(1)
            end = text.find(close, raw.end())
            if end < 0:
                raise Unlexed("an unterminated raw string")
            yield "literal", i, end + len(close)
            i = end + len(close)
        elif text[i] == '"':
            end = i + 1
            while end < n and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            if end >= n:
                raise Unlexed("an unterminated string")
            yield "literal", i, end + 1
            i = end + 1
        elif text[i] == "'" and (char := CHAR.match(text, i)):
            yield "literal", i, char.end()
            i = char.end()
        else:
            yield "code", i, i + 1
            i += 1


def attribute_names(code: str) -> frozenset[str]:
    """Every name written inside an attribute (`#[...]`, `#![...]`) of code whose literals and
    comments are blanked: the macros of a derive, the path of an attribute macro."""
    names: set[str] = set()
    for attribute in ATTRIBUTE.finditer(code):
        depth, end = 1, attribute.end()
        while depth and end < len(code):
            depth += {"[": 1, "]": -1}.get(code[end], 0)
            end += 1
        names.update(NAME.findall(code, attribute.end(), end))
    return frozenset(names)


def renames(code: str) -> frozenset[tuple[str, str]]:
    """Every (name, new name) a `use` or `extern crate` item of ``code`` writes; `as _` names
    nothing."""
    return frozenset(
        (name, new)
        for item in USE_ITEM.finditer(code)
        for name, new in RENAME.findall(item.group())
        if new != "_"
    )


def read(text: str) -> Code:
    """The code of a Rust text, its doc comments in place, and the names its attributes write."""
    words: list[tuple[bool, str]] = []  # (a doc comment, the word)
    word: list[str] = []
    blanked: list[str] = []
    for kind, start, end in pieces(text):
        piece = text[start:end]
        if kind == "literal" or (kind == "code" and not piece.isspace()):
            word.append(piece)
        else:
            if word:
                words.append((False, "".join(word)))
                word = []
            if kind == "doc":
                words.append((True, piece))
        blanked.append(piece if kind == "code" else " ")
    if word:
        words.append((False, "".join(word)))
    code = unicodedata.normalize("NFC", "".join(blanked))
    return Code(
        words=tuple(each for doc, each in words if not doc),
        with_docs=tuple(each for _, each in words),
        attribute_names=attribute_names(code),
        renames=renames(code),
    )


def git(repository: Path, *args: str, stdin: bytes | None = None) -> bytes:
    """A git command's output; any other exit than 0 raises, a signal's included."""
    done = subprocess.run(["git", "-C", str(repository), *args], input=stdin, capture_output=True)
    if done.returncode:
        raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout, done.stderr)
    return done.stdout


def blobs(repository: Path, ids: list[str]) -> list[bytes]:
    """The content of each blob, by its id, read by one git process; none starts for no id."""
    if not ids:
        return []
    args = ["cat-file", "--batch"]
    out = git(repository, *args, stdin="".join(f"{blob}\n" for blob in ids).encode())
    contents, at = [], 0
    for blob in ids:
        end = out.index(b"\n", at)
        header = out[at:end].split(b" ")  # "<id> blob <size>", or "<id> missing"
        if header[-1] == b"missing":
            raise subprocess.CalledProcessError(1, args, stderr=f"{blob} is missing".encode())
        size = int(header[-1])
        contents.append(out[end + 1 : end + 1 + size])
        at = end + 2 + size  # past the newline that closes each content
    return contents


def changed(repository: Path, base: str, head: str) -> list[Change]:
    """Every file that differs between the commits; a rename reads as a removal and an addition."""
    raw = git(repository, "diff", "--raw", "-z", "--no-renames", "--no-abbrev", base, head)
    fields = raw.decode("utf-8", "replace").split("\0")
    changes = []
    for meta, path in zip(fields[0::2], fields[1::2]):
        old_mode, new_mode, old_blob, new_blob, status = meta.lstrip(":").split()
        changes.append(Change(status, path, old_mode, new_mode, old_blob, new_blob))
    return changes


def decoded(data: bytes) -> str:
    try:
        # the compiler drops a byte order mark before it looks for a shebang line
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise Unlexed("not UTF-8") from error


PARSED: dict[tuple[Path, str], Code] = {}


def sources(repository: Path, ids: list[str]) -> list[Code]:
    """The code of each blob. A blob is read and lexed once however many passes ask for it, and
    the blobs not yet read are fetched by one git process."""
    unread = list(dict.fromkeys(blob for blob in ids if (repository, blob) not in PARSED))
    for blob, content in zip(unread, blobs(repository, unread)):
        PARSED[repository, blob] = read(decoded(content))
    return [PARSED[repository, blob] for blob in ids]


def doc_readers(repository: Path, head: str) -> dict[str, str]:
    """DOC_READERS with every name a `use … as` item of a Rust file of ``head`` gives one of
    them, mapped to what that reader makes of the doc text. Raises Unlexed for a Rust file of
    ``head`` that cannot be read."""
    paths, ids = [], []
    for entry in filter(
        None, git(repository, "ls-tree", "-r", "-z", "--full-tree", head).split(b"\0")
    ):
        meta, path = entry.split(b"\t", 1)
        mode, _, blob = meta.split()
        if path.endswith(b".rs") and mode.decode() in REGULAR_FILE:
            paths.append(path.decode("utf-8", "replace"))
            ids.append(blob.decode())
    # blobs a pass already read give their renames; the rest are lexed and only the renames kept
    renames = {
        pair
        for blob in ids
        if (repository, blob) in PARSED
        for pair in PARSED[repository, blob].renames
    }
    where = dict(zip(ids, paths))
    unread = list(dict.fromkeys(blob for blob in ids if (repository, blob) not in PARSED))
    for blob, content in zip(unread, blobs(repository, unread)):
        try:
            renames |= read(decoded(content)).renames
        except Unlexed as error:
            raise Unlexed(f"{where[blob]} is not readable as Rust: {error}") from error
    # a name two files give to different readers keeps both, so the reason names each
    readers = {name: {what} for name, what in DOC_READERS.items()}
    while new := [
        (name, to)
        for name, to in sorted(renames)
        if name in readers and not readers[name] <= readers.get(to, set())
    ]:
        for name, to in new:
            readers.setdefault(to, set()).update(readers[name])
    return {name: " or ".join(sorted(readings)) for name, readings in readers.items()}


def file_reason(
    repository: Path, change: Change, readers: Callable[[], dict[str, str]]
) -> str | None:
    """Why a changed file is more than a comment change; None when it is not. ``readers`` gives
    the doc readers of the head, read when a doc comment changed."""
    if not change.path.endswith(".rs"):
        return "not a Rust file"
    if change.status != "M":
        return STATUS.get(change.status, change.status)
    if change.old_mode != change.new_mode:
        return f"its mode changed ({change.old_mode} -> {change.new_mode})"
    if change.new_mode not in REGULAR_FILE:
        return f"not a regular file ({change.new_mode})"
    try:
        before, after = sources(repository, [change.old_blob, change.new_blob])
    except Unlexed as error:
        return f"not readable as Rust: {error}"
    if before.words != after.words:
        return "the code changed"
    if before.with_docs != after.with_docs:
        try:
            known = readers()
        except Unlexed as error:
            return f"a doc comment changed, and {error}"
        named = sorted(after.attribute_names & known.keys())
        if named:
            return f"a doc comment changed where {named[0]} reads it ({known[named[0]]})"
    return None


def classify(repository: Path, base: str, head: str) -> Verdict:
    """Whether ``head`` edits nothing but comments in the Rust sources of ``base``."""
    changes = changed(repository, base, head)
    if not changes:
        return Verdict(False, f"nothing changed between {base} and {head}")
    # the scan of every Rust file for renamed readers comes last: a verdict the cheaper rules
    # reach, a code change or a reader written by its own name, waits for no scan
    scan = functools.cache(functools.partial(doc_readers, repository, head))
    for readers in (lambda: DOC_READERS, scan):
        for change in changes:
            reason = file_reason(repository, change, readers)
            if reason:
                return Verdict(False, f"{change.path}: {reason}")
    return Verdict(True, f"{len(changes)} file(s) differ in comments alone")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Whether a change edits nothing but comments in Rust sources."
    )
    parser.add_argument(
        "-C",
        dest="repository",
        type=Path,
        default=ROOT,
        help="the repository to read (default: the one this script is in)",
    )
    parser.add_argument("base", help="the commit the change was made on")
    parser.add_argument(
        "head", nargs="?", default="HEAD", help="the commit carrying the change (default: HEAD)"
    )
    args = parser.parse_args(argv)
    try:
        verdict = classify(args.repository.resolve(), args.base, args.head)
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode("utf-8", "replace").strip() or error
        print(f"ci_comments_only: {message}", file=sys.stderr)
        return 2
    print(("comment-only: " if verdict.comment_only else "not comment-only: ") + verdict.reason)
    return 0 if verdict.comment_only else 1


if __name__ == "__main__":
    sys.exit(main())
