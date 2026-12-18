"""Hold the layout of a package's tests.

In every package, each `.rs` file under `tests` is loaded by a target of the
package: the library, a binary, a test program, a bench or an example, as the
manifest names it or as cargo finds it by itself where the manifest leaves that
on (see `targets_of`). A file that no target loads is built by nobody, and its
cases run nowhere. A never-true cfg (such as `cfg(any())` or `cfg(false)`) that
keeps a test file out of every target — on a `mod` line, an `include!`, or at
the test file's head — is a fault. Any other cfg loads its file, and a `mod`
line each file that a `cfg_attr` names under a cfg that can hold, so a test
file under a cfg that no CI job builds stays out of this check's reach. No macro
is expanded: a line that only an expansion writes is not read, and a line in a
macro's input is, unless `macro_rules!` or `stringify!` quotes it. A file under
`tests/unit` of a package that the unit rule binds is that rule's alone. The
walk for packages and for these files passes by links, build output and folders
whose names begin with a dot (see `folders`).

The unit rule binds a package that holds a `tests/unit` folder and a `src`
folder, and no other package. In such a package:

- No case and no test module's body stands under `src`.
- A test module is declared under `src` by a pointer: the test gate, a path
  attribute and `mod name;`, at the first level of its source file. The path
  attribute names the rule's place, which is `tests/unit/` + the path of the
  source file that holds the pointer (without `.rs`; the folder alone for a
  `mod.rs` and a `lib.rs`) + the module's name. The file is `<place>.rs`, or
  `<place>/mod.rs` where it has file children.
- No test module stands inside an inline module. The compiler reads a path
  attribute there from a folder of the inline module's name, and a module
  without file children has no such folder. An inline module that holds tests
  becomes a file of its own, and the pointer stands at that file's first level.
- A pointer may name a file of the package's `tests` folder outside
  `tests/unit` only where a test program of the package loads the same file.
- Every file under `tests/unit` is named by a pointer of a source file that
  `cargo test` compiles with cfg(test) (see `targets_of`), or by a `mod` line of
  a named file. A file that nothing names is compiled by nobody, and its cases
  run nowhere.

A gate is a test gate only where it cannot hold without `test`: the plain
`cfg(test)`, or an `all` with such a member. An `any` with another member, or a
`not`, gates product code too.

A package in mid-move says so by a file `tests/unit/MOVING.md`. There the first
rule is not asked: a test module that has not moved yet may stand under `src`,
as a body, as a `mod` line with no path attribute or with one that names a file
under `src`, and a case may stand there too. Inside an inline module it may
stand as a body or as a `mod` line with no path attribute. Every other rule
binds: a pointer that names a file outside `src` names the rule's place, and
every file under `tests/unit` is named. The last change of the move deletes the
file: where nothing under `src` waits to move, the file itself is a fault.

Usage: check_unit_test_layout.py [ROOT]. ROOT is the repository's folder, by
default the one that holds this script's folder. Each fault is one line on
standard output, and the exit code is 1 where there is one, or where a manifest
does not parse.
"""

import posixpath
import re
import sys
from pathlib import Path, PurePosixPath
from typing import NamedTuple

try:
    import tomllib
except ImportError:
    # Python before 3.11: the hook installs tomli.
    import tomli as tomllib

UNIT = "tests/unit"
# A package that holds this file under its `tests/unit` is in mid-move.
MOVING = "MOVING.md"
# Where a fault's reader finds the rule: this file, by its path in the repository.
RULE = "scripts/check_unit_test_layout.py"
# Folders that `folders` does not enter wherever they stand, with every folder
# whose name begins with a dot: what other tools install.
SKIPPED = {"node_modules", "__pycache__"}
CACHE_TAG_SIGNATURE = b"Signature: 8a477f597d28d172789f06886806bc55"
# Rust gives an attribute the same name in either identifier spelling.
RAW_PREFIX = r"(?:r#)?"
IDENT = RAW_PREFIX + r"[A-Za-z_][A-Za-z0-9_]*"
IDENT_RE = re.compile(IDENT)
CFG_CALL = re.compile(r"\s*(not|all|any)\s*\(")
MOD = re.compile(r"(?:\bpub(?:\s*\([^()]*\))?\s+)?\bmod\s+(?P<name>" + IDENT + r")\s*(?P<end>[;{])")
CASE = re.compile(rf"#\[\s*(?:{IDENT}\s*::\s*)*{RAW_PREFIX}test\s*[(\]]")
# A macro whose input the compiler does not read as code where it stands: the
# rules of a `macro_rules!`, and what `stringify!` turns into a string.
QUOTING = re.compile(r"\b(?:macro_rules\s*!\s*" + IDENT + r"|stringify\s*!)\s*[({\[]")
# A path match ends where `string_at` reads its literal.
PATH_ITEM = re.compile(rf'\s*{RAW_PREFIX}path\s*=\s*(?=r#*"|")')
CFG_ATTR = re.compile(rf"\s*{RAW_PREFIX}cfg_attr\s*\(")
CFG_ITEM = re.compile(rf"\s*{RAW_PREFIX}cfg\s*\(")
CFG = re.compile(rf"#\[\s*{RAW_PREFIX}cfg\s*\(")
# No leading `\b`, so a search scans for the word fast; `Source` checks where it starts.
INCLUDE = re.compile(r'include\s*!\s*[({\[]\s*(?=r#*"|")')
# The word of a `mod` line or an `include!`, as a text holds it even where a
# comment parts the line: a text without one is not taken apart.
LOADING_WORD = re.compile(r"(?:mod|include)(?![A-Za-z0-9_])")
# Each kind of target a manifest lists in an array: the folder where cargo finds
# such targets by itself, the manifest key that turns that off, and the default
# of a target's `test` key.
DISCOVERED = {
    "bin": ("src/bin", "autobins", True),
    "test": ("tests", "autotests", True),
    "bench": ("benches", "autobenches", False),
    "example": ("examples", "autoexamples", False),
}


class Target(NamedTuple):
    """One target of a package: its kind as the manifest names it (`build` for
    the build script), its root's path from the package's folder, and whether
    `cargo test` builds it with cfg(test)."""

    kind: str
    path: str
    tested: bool


LEXEME = re.compile(r'//[^\n]*(?:\n[ \t]*//[^\n]*)*|/\*|(?<![A-Za-z0-9_])[bc]?r(#*)"|"|\'')
STRING_END = re.compile(r'(?:[^"\\]|\\.)*"', re.DOTALL)
CHARACTER = re.compile(r"'(?:\\.[^'\n]*|[^\\'\n])'", re.DOTALL)
COMMENT_EDGE = re.compile(r"/\*|\*/")
NOT_LINE_FEED = re.compile(r"[^\n]")
LITERAL = re.compile(r'(?:r(#*))?"')
ESCAPE = re.compile(r"\\(?:u\{([0-9A-Fa-f_]+)\}|x([0-9A-Fa-f]{2})|\n\s*|(.))", re.DOTALL)
ESCAPED = {"n": "\n", "r": "\r", "t": "\t", "0": "\0"}


def string_at(text, at):
    """The value of the string literal that begins at `at`, as the compiler
    reads it, or None where none begins and closes there. A raw string is read
    as written; in another, each escape stands for its character, and a
    backslash at a line's end drops the line feed and the white space after it."""
    found = LITERAL.match(text, at)
    if not found:
        return None
    if found.group(1) is not None:
        stop = text.find('"' + found.group(1), found.end())
        return None if stop < 0 else text[found.end() : stop]
    close = STRING_END.match(text, found.end())
    if not close:
        return None

    def character(escape):
        code, byte, plain = escape.groups()
        if code or byte:
            return chr(int((code or byte).replace("_", ""), 16))
        return "" if plain is None else ESCAPED.get(plain, plain)

    return ESCAPE.sub(character, close.group()[:-1])


def blanked(text):
    """`text` with each comment and the inside of each string and character
    literal turned to spaces. Line feeds stay, so what is left is code at the
    places it has in the file."""
    out = []
    size = len(text)
    done = 0

    def wipe(start, end):
        nonlocal done
        out.append(text[done:start])
        out.append(NOT_LINE_FEED.sub(" ", text[start:end]))
        done = end

    at = 0
    while True:
        found = LEXEME.search(text, at)
        if not found:
            break
        start, word = found.start(), found.group()
        if word.startswith("//"):
            wipe(start, found.end())
            at = found.end()
        elif word == "/*":
            depth, at = 1, found.end()
            while depth:
                edge = COMMENT_EDGE.search(text, at)
                if not edge:
                    at = size
                    break
                depth += 1 if edge.group() == "/*" else -1
                at = edge.end()
            wipe(start, at)
        elif word == '"':
            close = STRING_END.match(text, found.end())
            at = close.end() if close else size
            wipe(found.end(), max(found.end(), at - 1))
        elif word == "'":
            # A character literal closes with a quote. A lifetime has none.
            literal = CHARACTER.match(text, start)
            if literal:
                wipe(start + 1, literal.end() - 1)
                at = literal.end()
            else:
                at = start + 1
        else:
            # A raw string: it closes at a quote with as many `#` as opened it.
            close = '"' + found.group(1)
            stop = text.find(close, found.end())
            stop = size if stop < 0 else stop
            wipe(found.end(), stop)
            at = min(size, stop + len(close))
    out.append(text[done:])
    return "".join(out)


BRACKET = re.compile(r"[()\[\]{}]")


def closing(code, at):
    """The place behind the bracket that closes the one at `at`."""
    depth = 0
    for found in BRACKET.finditer(code, at):
        if found.group() in "([{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return found.end()
    return len(code)


LIST_MARK = re.compile(r"[()\[\]{},]")


def members(code, start, end):
    """The span of each member of the list between `start` and `end` of
    `code`, cut at its own commas."""
    out, depth = [], 0
    for found in LIST_MARK.finditer(code, start, end):
        mark = found.group()
        if mark in "([{":
            depth += 1
        elif mark in ")]}":
            depth -= 1
        elif depth == 0:
            out.append((start, found.start()))
            start = found.end()
    out.append((start, end))
    return [(begin, stop) for begin, stop in out if code[begin:stop].strip()]


def only_in_tests(predicate):
    """Whether a cfg predicate cannot hold without `test`."""
    if predicate == "test":
        return True
    for name in ("all", "any"):
        if predicate.startswith(name + "(") and predicate.endswith(")"):
            spans = members(predicate, len(name) + 1, len(predicate) - 1)
            parts = [predicate[start:end] for start, end in spans]
            if name == "all":
                return any(only_in_tests(part) for part in parts)
            return bool(parts) and all(only_in_tests(part) for part in parts)
    return False


def gates_to_tests(attribute):
    """Whether an attribute holds its item to test builds alone."""
    code = blanked(attribute)
    head = CFG.match(code)
    if not head:
        return False
    predicate = "".join(code[head.end() :].split())
    return predicate.endswith(")]") and only_in_tests(predicate[:-2])


def literal_end(code, at, end):
    """Where the string literal at `at` in blanked `code` ends, or -1."""
    found = LITERAL.match(code, at, end)
    if not found:
        return -1
    if found.group(1) is not None:
        mark = '"' + found.group(1)
        stop = code.find(mark, found.end(), end)
        return -1 if stop < 0 else stop + len(mark)
    close = STRING_END.match(code, found.end(), end)
    return close.end() if close else -1


def cfg_expr(text, code, start, end, in_test=False):
    """Parse `code[start:end]` (reading string literals from `text`) into a
    boolean expression: `True`, `False`, `("not", e)`, `("all"|"any", (...))`,
    or an atom tuple."""
    while start < end and code[start].isspace():
        start += 1
    while end > start and code[end - 1].isspace():
        end -= 1
    call = CFG_CALL.match(code, start, end)
    if call and closing(code, call.end() - 1) == end:
        name = call.group(1)
        spans = members(code, call.end(), end - 1)
        if name == "not":
            if len(spans) != 1:
                return ("opaque", object())
            return ("not", cfg_expr(text, code, *spans[0], in_test))
        return (name, tuple(cfg_expr(text, code, *span, in_test) for span in spans))
    eq = code.find("=", start, end)
    if eq >= 0:
        key = "".join(code[start:eq].split())
        pos = eq + 1
        while pos < end and code[pos].isspace():
            pos += 1
        lit_end = literal_end(code, pos, end)
        if IDENT_RE.fullmatch(key) and lit_end > 0 and not code[lit_end:end].strip():
            val = string_at(text, pos)
            if val is not None:
                return ("kv", raw(key), val)
        return ("opaque", object())
    word = "".join(code[start:end].split())
    if word == "false":
        return False
    if word == "true" or (in_test and raw(word) == "test"):
        return True
    return ("id", raw(word)) if IDENT_RE.fullmatch(word) else ("opaque", object())


def fold_cfg(expr):
    """3-valued constant fold of a parsed cfg expression."""
    if isinstance(expr, bool):
        return expr
    kind = expr[0]
    if kind == "not":
        inner = fold_cfg(expr[1])
        return None if inner is None else not inner
    if kind in ("all", "any"):
        stop, keep = (False, True) if kind == "all" else (True, False)
        unknown = False
        for item in expr[1]:
            val = fold_cfg(item)
            if val is stop:
                return stop
            if val is None:
                unknown = True
        return None if unknown else keep
    return None


def eval_cfg(expr):
    """True if `expr` holds in every build, False if it can never hold, else None."""
    fast = fold_cfg(expr)
    if fast is not None:
        return fast
    atoms = set()

    def collect(node):
        if isinstance(node, bool):
            return
        if node[0] == "not":
            collect(node[1])
        elif node[0] in ("all", "any"):
            for item in node[1]:
                collect(item)
        else:
            atoms.add(node)

    def run(node, env):
        if isinstance(node, bool):
            return node
        if node[0] == "not":
            return not run(node[1], env)
        if node[0] == "all":
            return all(run(item, env) for item in node[1])
        if node[0] == "any":
            return any(run(item, env) for item in node[1])
        return env[node]

    collect(expr)
    if not atoms or len(atoms) > 8:
        return None
    ordered = list(atoms)
    seen = None
    for mask in range(1 << len(ordered)):
        env = {atom: bool(mask & (1 << bit)) for bit, atom in enumerate(ordered)}
        value = run(expr, env)
        if seen is None:
            seen = value
        elif value != seen:
            return None
    return seen


def attribute_cfg_code(text, code, in_test=False):
    """The cfg predicate under which an item survives an attribute's content."""
    head = CFG_ITEM.match(code)
    if head:
        end = closing(code, head.end() - 1)
        items = [] if code[end:].strip() else members(code, head.end(), end - 1)
        return cfg_expr(text, code, *items[0], in_test) if len(items) == 1 else True
    head = CFG_ATTR.match(code)
    if not head:
        return True
    end = closing(code, head.end() - 1)
    items = [] if code[end:].strip() else members(code, head.end(), end - 1)
    if len(items) < 2:
        return True
    predicate = cfg_expr(text, code, *items[0], in_test)
    inner = ("all", tuple(attribute_cfg_code(text[b:e], code[b:e], in_test) for b, e in items[1:]))
    return ("any", (("not", predicate), inner))


def attribute_cfg(attribute, in_test=False):
    """The cfg predicate under which an item survives `attribute` (`#[...]` or `#![...]`)."""
    code = blanked(attribute)
    open_at = code.index("[") + 1
    return attribute_cfg_code(attribute[open_at:-1], code[open_at:-1], in_test)


def first_disabled(spans, in_test=False):
    """The first attribute in `spans` that never holds on its own or makes
    their conjunction never hold, or None."""
    preds = []
    for place, text in spans:
        pred = attribute_cfg(text, in_test)
        if pred is True:
            continue
        if eval_cfg(pred) is False:
            return place, text
        preds.append(pred)
        if len(preds) > 1 and eval_cfg(("all", tuple(preds))) is False:
            return place, text
    return None


def item_head(code, at):
    """Where a path-qualified macro call beginning at `at` starts (before any
    leading `r#` or `path::` segments)."""
    head = at
    if (
        head >= 2
        and code[head - 2 : head] == "r#"
        and (head == 2 or not (code[head - 3].isalnum() or code[head - 3] == "_"))
    ):
        head -= 2
    while True:
        prev = head
        while prev > 0 and code[prev - 1].isspace():
            prev -= 1
        if prev < 2 or code[prev - 2 : prev] != "::":
            break
        colon = prev - 2
        prev = colon
        while prev > 0 and code[prev - 1].isspace():
            prev -= 1
        ident = prev
        while ident > 0 and (code[ident - 1].isalnum() or code[ident - 1] == "_"):
            ident -= 1
        if ident >= 2 and code[ident - 2 : ident] == "r#":
            ident -= 2
        if ident == prev:
            return colon
        head = ident
    return head


def raw(name):
    """A module's name without the mark of a raw identifier."""
    return name[2:] if name.startswith("r#") else name


def quoted(code):
    """The span of each `QUOTING` macro's input in `code`. A `mod` line, an
    `include!` or a case inside one is not one."""
    return [(found.start(), closing(code, found.end() - 1)) for found in QUOTING.finditer(code)]


def attribute_paths(text, code, in_test=False):
    """Each `(path, predicate)` that an attribute's content (`text`, and `code`,
    the same blanked) gives its module."""
    head = PATH_ITEM.match(code)
    if head:
        path = string_at(text, head.end())
        return [] if path is None else [(path, True)]
    head = CFG_ATTR.match(code)
    if not head:
        return []
    items = members(code, head.end(), closing(code, head.end() - 1) - 1)
    if len(items) < 2:
        return []
    predicate = cfg_expr(text, code, *items[0], in_test)
    value = eval_cfg(predicate)
    if value is False:
        return []
    siblings = tuple(attribute_cfg_code(text[b:e], code[b:e], in_test) for b, e in items[1:])
    if value is None and eval_cfg(("all", (predicate, *siblings))) is False:
        return []
    out = []
    for begin, end in items[1:]:
        for path, inner in attribute_paths(text[begin:end], code[begin:end], in_test):
            combined = ("all", (predicate, inner))
            if eval_cfg(combined) is not False:
                out.append((path, combined))
    return out


def module_paths(attributes, in_test=False):
    """Each `(path, predicate)` that `attributes` give their module."""
    out = []
    for attribute in attributes:
        code = blanked(attribute)
        open_at = code.index("[") + 1
        out.extend(attribute_paths(attribute[open_at:-1], code[open_at:-1], in_test))
    return out


def path_of(attributes, in_test=False):
    """The path that a path attribute among `attributes` always gives, or None."""
    return next(
        (path for path, pred in module_paths(attributes, in_test) if eval_cfg(pred) is True),
        None,
    )


def paths_of(attributes, in_test=False):
    """Each path the attributes may give their module, whatever cfg a `cfg_attr`
    holds it under, and whether some path attribute holds in every build."""
    found = module_paths(attributes, in_test)
    item_pred = ("all", tuple(attribute_cfg(attr, in_test) for attr in attributes))
    if eval_cfg(item_pred) is not False:
        found = [
            (path, ("all", (item_pred, pred)))
            for path, pred in found
            if eval_cfg(("all", (item_pred, pred))) is not False
        ]
        covered = ("any", tuple(pred for _, pred in found))
        always = eval_cfg(("all", (item_pred, ("not", covered)))) is False
        return [path for path, _ in found], always
    covered = ("any", tuple(pred for _, pred in found))
    return [path for path, _ in found], eval_cfg(covered) is True


class Source:
    """One Rust file as the check reads it: its `mod` lines, each with the
    inline modules it stands in, its `include!` lines, and the macro inputs
    that are not code (see `quoted`)."""

    def __init__(self, text):
        self.text = text
        self.macros = []
        # Each `mod` line: where its head begins, its name, whether it opens a
        # body, and the inline modules it stands in, outermost first.
        self.mods = []
        # Each inline module: where its head begins, the span of its body, its name.
        self.inline = []
        # Each `include!` of a literal path: where its head begins and its path.
        self.includes = []
        self.blank = None
        if not LOADING_WORD.search(text):
            return
        self.macros = quoted(self.code)
        lines = [found for found in MOD.finditer(self.code) if not self.in_macro(found.start())]
        self.inline = [
            (
                found.start(),
                found.end() - 1,
                closing(self.code, found.end() - 1),
                found.group("name"),
            )
            for found in lines
            if found.group("end") == "{"
        ]
        for found in lines:
            at = found.start()
            chain = [name for _, start, end, name in self.inline if start < at < end]
            name = found.group("name")
            self.mods.append(
                (at, raw(name), found.group("end") == "{", [raw(inner) for inner in chain])
            )
        for found in INCLUDE.finditer(self.code):
            path = string_at(self.text, found.end())
            start = found.start()
            whole = start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_")
            if path is not None and whole and not self.in_macro(start):
                self.includes.append((item_head(self.code, start), path))

    @property
    def code(self):
        """The file's text as code: see [`blanked`]."""
        if self.blank is None:
            self.blank = blanked(self.text)
        return self.blank

    def cases(self):
        """Where each case of the file begins: an attribute whose path ends in
        `test`, outside the macro inputs that are not code."""
        if not CASE.search(self.text):
            return []
        macros = quoted(self.code)
        return [
            found.start()
            for found in CASE.finditer(self.code)
            if not any(start <= found.start() < end for start, end in macros)
        ]

    def children(self, at, own, folder, in_test=False):
        """Each folder where a child of the `mod` line at `at` may stand: `own`,
        the folder of the file's first-level children, and each inline module
        the line stands in adds its name. An inline module's path names that
        folder itself, from `folder` (the file's own) at the first level; see
        `paths_of` for the paths it may have."""
        # Each folder so far: where a path counts from, and where a name is added.
        places = [(folder, own)]
        for head, start, end, name in self.inline:
            if not start < at < end:
                continue
            paths, always = paths_of(self.attributes(head)[0], in_test)
            inner = [
                posixpath.normpath(posixpath.join(base, path))
                for base, _ in places
                for path in paths
            ]
            if not always:
                inner += [posixpath.join(parent, raw(name)) for _, parent in places]
            places = [(place, place) for place in inner]
        return [parent for _, parent in places]

    def in_macro(self, at):
        return any(start <= at < end for start, end in self.macros)

    def line(self, at):
        return self.text.count("\n", 0, at) + 1

    def attribute_spans(self, at):
        """The outer attributes of the item whose head begins at `at`, in their
        order, each as (place, text). Each is read from its closing bracket back
        to the bracket that opens it, so one that the format step wraps over
        lines is read whole."""
        out = []
        while True:
            end = at
            while end > 0 and self.code[end - 1].isspace():
                end -= 1
            if end == 0 or self.code[end - 1] != "]":
                break
            depth, start = 0, end - 1
            while start >= 0:
                if self.code[start] == "]":
                    depth += 1
                elif self.code[start] == "[":
                    depth -= 1
                    if depth == 0:
                        break
                start -= 1
            if start < 1 or self.code[start - 1] != "#":
                break
            out.append((start - 1, self.text[start - 1 : end]))
            at = start - 1
        out.reverse()
        return out

    def attributes(self, at):
        """The attributes of the item whose head begins at `at`, in their
        order, and the place where the first begins (`at` where there is none)."""
        spans = self.attribute_spans(at)
        return [text for _, text in spans], (spans[0][0] if spans else at)

    def inner_attributes(self, at=0):
        """The inner attributes (`#![...]`) opening the file or block at `at`,
        each as (place, text)."""
        if "#!" not in self.text[at:]:
            return []
        out = []
        code = self.code
        size = len(code)
        if at == 0:
            if self.text.startswith("\ufeff"):
                at = 1
            # A Rust shebang on line 1 begins with `#!` not followed by `[`.
            if self.text.startswith("#!", at) and not code[at + 2 :].lstrip().startswith("["):
                newline = self.text.find("\n", at)
                at = size if newline < 0 else newline + 1
        while True:
            while at < size and code[at].isspace():
                at += 1
            if not code.startswith("#!", at):
                break
            bracket = at + 2
            while bracket < size and code[bracket].isspace():
                bracket += 1
            if bracket >= size or code[bracket] != "[":
                break
            end = closing(code, bracket)
            out.append((at, self.text[at:end]))
            at = end
        return out

    def file_disabled(self, in_test=False):
        """Where a never-true inner cfg opens this file, as (place, text), or None."""
        if "#!" not in self.text or "cfg" not in self.text:
            return None
        return first_disabled(self.inner_attributes(0), in_test)

    def disabled_gate(self, at, in_test=False):
        """The outermost never-true cfg covering the item at `at` (on an
        enclosing inline module or on the item itself), as (place, text), or None."""
        spans = []
        for head, start, end, _ in self.inline:
            if start < at < end:
                spans += self.attribute_spans(head) + self.inner_attributes(start + 1)
        spans += self.attribute_spans(at)
        return first_disabled(spans, in_test)


def named_by_path(path):
    """A file the compiler reads by its path, not by a module name (a root, a
    path attribute, an `include!`), with the folder of its children: its own."""
    path = posixpath.normpath(path)
    return path, posixpath.dirname(path)


def loaded(
    package,
    roots,
    sources,
    includes=True,
    switched_off=None,
    in_test=False,
    gated_roots=(),
):
    """The files a set of roots loads, each by its path from the package's
    folder: the roots, and each file a `mod name;` line of a loaded file names.

    The compiler looks for such a child in the folder of the file that holds
    the line where that file owns its folder (a root, a `mod.rs`, a file that a
    path attribute or an `include!` loads), and in the folder of the file's own
    name for any other file. Each inline module the line stands in adds its name, or names
    the folder by a path attribute of its own. A path attribute on the line
    names the file itself: at a file's first level from the file's own folder,
    inside inline modules from the folder where the innermost one's children
    stand.

    An `include!` of a literal path reads the file from the folder of the file
    that holds it; without `includes` the walk passes it by. Lines under a
    never-true cfg (such as `cfg(any())` or `cfg(false)`), and files that open
    with one, load nothing into the returned set; where `switched_off` is a
    dict, the walk records each `(file, line, target)` gate (`target` is None
    for a file's own inner cfg) mapped to the files reached behind it, including
    any `(root, gate)` pairs passed in `gated_roots`. Any other cfg loads its
    file, and each file a path under a `cfg_attr` names where its predicate can
    hold. A file reached in two ways looks for its children in each of their
    folders."""
    named = set()
    # Each file with the folder of its children, as it was reached actively.
    reached = set()
    # Each `(gate, file, children)` already walked behind a never-true cfg.
    masked = set()
    queue = [(*named_by_path(root), None) for root in roots]
    if switched_off is not None:
        queue += [(*named_by_path(root), gate) for root, gate in gated_roots]
    home = package.as_posix()

    def enqueue(child_file, child_dir, line_gate):
        if line_gate is not None and line_gate[2] == "":
            norm = posixpath.relpath(posixpath.join(home, child_file), home)
            line_gate = (line_gate[0], line_gate[1], norm)
        queue.append((child_file, child_dir, line_gate))

    while queue:
        file, children, gate = queue.pop()
        # A path that leaves the package's folder and comes back is a path in it.
        file = posixpath.relpath(posixpath.join(home, file), home)
        children = posixpath.relpath(posixpath.join(home, children), home)
        if not (package / file).is_file():
            continue
        if gate is None:
            if (file, children) in reached:
                continue
            reached.add((file, children))
        else:
            if (gate, file, children) in masked:
                continue
            masked.add((gate, file, children))
        folder = posixpath.dirname(file)
        if file not in sources:
            sources[file] = Source((package / file).read_text(encoding="utf-8"))
        source = sources[file]
        own_gate = source.file_disabled(in_test)
        if own_gate is not None:
            if switched_off is None:
                continue
            file_gate = (file, source.line(own_gate[0]), None)
            switched_off.setdefault(file_gate, set()).add(file)
            active_gate = file_gate
        elif gate is not None and switched_off is not None:
            switched_off.setdefault(gate, set()).add(file)
            active_gate = gate
        else:
            named.add(file)
            active_gate = None
        for at, name, body, chain in source.mods:
            if body:
                continue
            dead = source.disabled_gate(at, in_test)
            if dead is not None:
                if switched_off is None:
                    continue
                line_gate = (file, source.line(dead[0]), "")
            else:
                line_gate = active_gate
            paths, always = paths_of(source.attributes(at)[0], in_test)
            for place in source.children(at, children, folder, in_test):
                targets = [
                    named_by_path(posixpath.join(place if chain else folder, path))
                    for path in paths
                ]
                if not always:
                    own = posixpath.join(place, name)
                    targets += [(own + ".rs", own), (posixpath.join(own, "mod.rs"), own)]
                for child_file, child_dir in targets:
                    enqueue(child_file, child_dir, line_gate)
        for head, path in source.includes if includes else ():
            dead = source.disabled_gate(head, in_test)
            if dead is not None:
                if switched_off is None:
                    continue
                line_gate = (file, source.line(dead[0]), "")
            else:
                line_gate = active_gate
            child_file, child_dir = named_by_path(posixpath.join(folder, path))
            enqueue(child_file, child_dir, line_gate)
    return named


def disabled_faults(label, switched_off, test_files):
    """One fault per never-true cfg gate that switches off at least one file in
    `test_files`, sorted by file, line and target."""
    faults = []
    for (file, line, target), files in sorted(
        switched_off.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or "")
    ):
        if not (files & test_files):
            continue
        what = "this test file" if target is None else target
        faults.append(
            f"{label}/{file}:{line}: a never-true cfg switches off {what}: its cases run nowhere"
        )
    return faults


def manifest_of(folder):
    """The manifest in `folder`, its package's table under `package` whichever
    name it bears (`[project]` is the older one). A manifest that the check
    cannot parse stops it, so no package goes unread."""
    path = folder / "Cargo.toml"
    try:
        manifest = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise SystemExit(f"{path}: the check cannot parse this manifest: {error}") from error
    if "package" not in manifest and "project" in manifest:
        manifest["package"] = manifest["project"]
    return manifest


def edition_of(package, settings):
    """The package's edition, read from its workspace where it inherits it."""
    edition = settings.get("edition", "2015")
    if not isinstance(edition, dict):
        return edition
    for folder in [package, *package.parents]:
        if (folder / "Cargo.toml").is_file():
            workspace = manifest_of(folder)
            if "workspace" in workspace:
                return workspace["workspace"].get("package", {}).get("edition", "2015")
    return "2015"


def found_in(package, folder):
    """The targets cargo finds by itself in a folder of the package, as (name,
    path): each `.rs` file by its stem, and each folder that holds a `main.rs`
    by its own name. Cargo passes over a name that begins with a dot, and over
    a link to a folder."""
    directory = package / folder
    if not directory.is_dir():
        return []
    found = []
    for entry in sorted(directory.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir() and not entry.is_symlink():
            if (entry / "main.rs").exists():
                found.append((entry.name, f"{folder}/{entry.name}/main.rs"))
        elif entry.suffix == ".rs":
            found.append((entry.stem, f"{folder}/{entry.name}"))
    return found


def legacy_paths(kind, name, has_library):
    """Where cargo looks, in the 2015 edition, for a target that the manifest
    names without a path and that it does not find by itself, in this order."""
    if kind == "bin":
        return ([] if has_library else [f"src/{name}.rs"]) + ["src/main.rs", "src/bin/main.rs"]
    if kind == "bench" and name == "bench":
        return ["src/bench.rs"]
    return []


def targets_of(package):
    """The package's targets (see `Target`). They are the targets that `cargo
    metadata` gives, each with its `test` flag, and the tests hold that for
    every package of the tree. Cargo reads the manifest so:

    - The package's table is `[package]`, or `[project]`, its older name.
    - The library stands at `[lib] path`, else at `src/lib.rs`, else, in the
      2015 edition, at `src/<its name>.rs`. Without a `[lib]` table, the
      library is `src/lib.rs` where that stands and `autolib` is not false.
    - Another target the manifest names stands at its path. Without one, it
      stands at the one target of its kind and name that cargo finds by itself
      (`found_in`); where there is not one, in the 2015 edition, at the first
      of its `legacy_paths` that stands.
    - Where the manifest holds no array of a kind, the package has each target
      of that kind that cargo finds, unless the kind's `auto` key is false.
    - Where it holds one, the package has as well each found target whose name
      no named target takes and whose path no named target writes, where the
      key is true, or where it is not set and the edition is not 2015.
    - The build script stands at `package.build`, or at `build.rs` where the
      key is true, or where it is not set and that file stands.
    - `cargo test` builds a target with cfg(test) where its `test` key is
      true. The key is true by default for the library, a binary and a test
      program, false for a bench and an example. The build script has none.
    """
    manifest = manifest_of(package)
    settings = manifest["package"]
    after_2015 = edition_of(package, settings) != "2015"
    home = package.as_posix()
    targets = []

    def first_standing(paths):
        return next((path for path in paths if (package / path).is_file()), None)

    def add(kind, path, tested):
        if path:
            targets.append(
                Target(kind, posixpath.relpath(posixpath.join(home, path), home), tested)
            )

    library = manifest.get("lib")
    if library is None and settings.get("autolib", True) and first_standing(["src/lib.rs"]):
        library = {}
    if library is not None:
        name = library.get("name", settings["name"].replace("-", "_"))
        legacy = [] if after_2015 else [f"src/{name}.rs"]
        add(
            "lib",
            library.get("path") or first_standing(["src/lib.rs", *legacy]),
            library.get("test", True),
        )
    has_library = bool(targets)
    for kind, (folder, auto, tested) in DISCOVERED.items():
        found = found_in(package, folder)
        if kind == "bin" and first_standing(["src/main.rs"]):
            found.append((settings["name"], "src/main.rs"))
        named = manifest.get(kind)
        if named is None:
            for _, path in found if settings.get(auto, True) else []:
                add(kind, path, tested)
            continue
        for target in named:
            matches = [path for name, path in found if name == target.get("name")]
            test = target.get("test", tested)
            if "path" in target:
                add(kind, target["path"], test)
            elif len(matches) == 1:
                add(kind, matches[0], test)
            elif not after_2015:
                add(kind, first_standing(legacy_paths(kind, target.get("name"), has_library)), test)
        if settings.get(auto, after_2015):
            names = {target.get("name") for target in named}
            # Cargo compares paths joined to the package's folder, where a `.`
            # part counts for nothing and a `..` part does.
            written = {PurePosixPath(home, target["path"]) for target in named if "path" in target}
            for name, path in found:
                if name not in names and PurePosixPath(home, path) not in written:
                    add(kind, path, tested)
    build = settings.get("build")
    if isinstance(build, str):
        add("build", build, False)
    elif build or (build is None and first_standing(["build.rs"])):
        add("build", "build.rs", False)
    return targets


def check_package(package, label, sources, moving=False):
    """The faults of one bound package, each a line that begins with its place.

    `sources` holds the package's files read so far, by their paths from its
    folder. `moving` says the package is in mid-move: what has not moved yet is
    no fault.
    """
    faults = []
    targets = targets_of(package)
    compiled = loaded(
        package, [target.path for target in targets if target.tested], sources, in_test=True
    )
    shared = None
    pointers = []
    disabled_pointers = []
    for path in sorted((package / "src").rglob("*.rs")):
        if not path.is_file():
            continue
        rel = path.relative_to(package).as_posix()
        if rel not in sources:
            sources[rel] = Source(path.read_text(encoding="utf-8"))
        source = sources[rel]
        folder, base = posixpath.split(rel)
        stem = base[:-3]
        own = [UNIT] + [part for part in folder.split("/")[1:] if part]
        if base not in ("mod.rs", "lib.rs"):
            own.append(stem)
        bodies = []
        for at, name, body, chain in source.mods:
            if any(start <= at < end for start, end in bodies):
                # Inside a test module's body, which is one fault already.
                continue
            attributes, first = source.attributes(at)
            if not any(gates_to_tests(attribute) for attribute in attributes):
                continue
            place = f"{label}/{rel}:{source.line(first)}"
            if body:
                bodies.append((at, closing(source.code, source.code.index("{", at))))
            if chain:
                # In mid-move it waits for its lift only where it stands under src by itself.
                if not moving or (not body and path_of(attributes, in_test=True) is not None):
                    faults.append(
                        f"{place}: a test module inside the inline module `{chain[-1]}`: that "
                        "module becomes a file of its own, and the pointer stands at that file's "
                        "first level"
                    )
                continue
            if body:
                if not moving:
                    faults.append(
                        f"{place}: a test module's body under src: it stands in a file under {UNIT}"
                    )
                continue
            rule = "/".join(own + [name])
            string = path_of(attributes, in_test=True)
            asked = posixpath.relpath(rule + ".rs", folder)
            if string is None:
                if not moving:
                    faults.append(
                        f"{place}: `mod {name}` holds no path attribute: "
                        f'the rule\'s is #[path = "{asked}"]'
                    )
                continue
            # At a file's first level the compiler reads the string from the
            # file's own folder, however the file itself was loaded.
            target = posixpath.normpath(posixpath.join(folder, string))
            if target in (rule + ".rs", rule + "/mod.rs"):
                if not (package / target).is_file():
                    faults.append(f"{place}: `mod {name}` names {target}, which is no file")
                elif rel not in compiled:
                    faults.append(
                        f"{place}: no target that `cargo test` builds with cfg(test) loads this "
                        "source file, so its pointer compiles nothing: "
                        f"the cases of {target} run nowhere"
                    )
                else:
                    dead = source.disabled_gate(at, in_test=True)
                    if dead is not None:
                        disabled_pointers.append((target, (rel, source.line(dead[0]), target)))
                    else:
                        pointers.append(target)
                continue
            if not target.startswith("tests/") or target.startswith(UNIT + "/"):
                if not (moving and target.startswith("src/")):
                    faults.append(
                        f'{place}: `mod {name}` names "{string}": the rule\'s path is "{asked}"'
                    )
                continue
            if shared is None:
                programs = [target.path for target in targets if target.kind == "test"]
                shared = loaded(package, programs, sources)
            if target not in shared:
                faults.append(
                    f"{place}: `mod {name}` names {target}: a pointer outside {UNIT} stands only "
                    "where a test program of the package loads the same file"
                )
        cases = [at for at in source.cases() if not any(start <= at < end for start, end in bodies)]
        if cases and not moving:
            count = "a case" if len(cases) == 1 else f"{len(cases)} cases, the first here,"
            faults.append(
                f"{label}/{rel}:{source.line(cases[0])}: {count} under src: "
                f"a case stands in its module's file under {UNIT}"
            )
    unit_files = {path.relative_to(package).as_posix() for path in rust_files(package / UNIT)}
    switched_off = {}
    # The rule names a file by a pointer or a `mod` line; an `include!` names none.
    named = loaded(
        package,
        pointers,
        sources,
        includes=False,
        switched_off=switched_off,
        in_test=True,
        gated_roots=disabled_pointers,
    )
    masked = set().union(*switched_off.values()) if switched_off else set()
    faults += disabled_faults(label, switched_off, unit_files - named)
    for rel in sorted(unit_files):
        if rel == f"{UNIT}/main.rs":
            faults.append(f"{label}/{rel}: cargo reads this file as a test program of its own")
        elif rel not in named and rel not in masked:
            faults.append(
                f"{label}/{rel}: no pointer under src and no module of a named file names it: "
                "its cases run nowhere"
            )
    return faults


def check_test_files(package, label, sources, bound):
    """The faults of a package's `tests` folder: each `.rs` file there that no
    target of the package loads, and each never-true cfg that switches off one.
    Where `bound`, the unit rule holds `tests/unit`. A package nested under
    `tests` answers for its own files."""
    if not (package / "tests").is_dir():
        return []
    nested = packages(package / "tests")
    test_files = set()
    for path in rust_files(package / "tests"):
        rel = path.relative_to(package).as_posix()
        if bound and rel.startswith(UNIT + "/"):
            continue
        if any(inner in path.parents for inner in nested):
            continue
        test_files.add(rel)
    if not test_files:
        return []
    switched_off = {}
    built = loaded(
        package,
        [target.path for target in targets_of(package)],
        sources,
        switched_off=switched_off,
    )
    masked = set().union(*switched_off.values()) if switched_off else set()
    faults = disabled_faults(label, switched_off, test_files - built)
    for rel in sorted(test_files):
        if rel in built or rel in masked:
            continue
        faults.append(
            f"{label}/{rel}: no target of the package loads it, so cargo builds it into nothing"
        )
    return faults


def rust_files(root):
    return sorted(
        path for folder in folders(root) for path in folder.glob("*.rs") if path.is_file()
    )


def folders(root):
    """Walk past links, dot folders and `SKIPPED`. Skip `target` beside a
    manifest and any folder with a valid cache tag or a Cargo profile lock."""
    pending = [root]
    while pending:
        folder = pending.pop()
        if (folder / ".cargo-lock").is_file():
            continue
        tag = folder / "CACHEDIR.TAG"
        if tag.is_file():
            with tag.open("rb") as marker:
                if marker.read(len(CACHE_TAG_SIGNATURE)) == CACHE_TAG_SIGNATURE:
                    continue
        yield folder
        output = "target" if (folder / "Cargo.toml").is_file() else None
        for child in folder.iterdir():
            if child.name in SKIPPED or child.name == output or child.name.startswith("."):
                continue
            if child.is_dir() and not child.is_symlink():
                pending.append(child)


def packages(root):
    """Each folder under `root` whose manifest declares a package, in the order
    of the paths. Any other manifest makes no package: its folder's files are
    those of the package around it, or no package's."""
    return sorted(
        folder
        for folder in folders(root)
        if (folder / "Cargo.toml").is_file() and "package" in manifest_of(folder)
    )


def check(root):
    """The faults of every package under `root`."""
    faults = []
    for package in packages(root):
        label = package.relative_to(root).as_posix()
        bound = (package / UNIT).is_dir() and (package / "src").is_dir()
        sources = {}
        if bound:
            moving = (package / UNIT / MOVING).is_file()
            found = check_package(package, label, sources, moving)
            # Mid-move only takes faults away: where it takes none, nothing waits to move.
            if moving and found == check_package(package, label, sources):
                found.append(
                    f"{label}/{UNIT}/{MOVING}: nothing under src waits to move, "
                    "so the move is done: this file goes"
                )
            faults += found
        faults += check_test_files(package, label, sources, bound)
    return faults


def main(arguments):
    root = Path(arguments[0]) if arguments else Path(__file__).resolve().parents[1]
    faults = check(root.resolve())
    for fault in faults:
        print(fault)
    if faults:
        count = "1 fault" if len(faults) == 1 else f"{len(faults)} faults"
        print(f"{count} of the test layout: the rule stands at the head of {RULE}")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
