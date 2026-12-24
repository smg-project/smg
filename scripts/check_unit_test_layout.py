"""Hold the layout of a package's tests.

In every package, each `.rs` file under `tests` is loaded by a target of the
package: the library, a binary, a test program, a bench or an example, as the
manifest names it or as cargo finds it by itself where the manifest leaves that
on (see `targets_of`). A file that no target loads is built by nobody, and its
cases run nowhere. A never-true cfg (`cfg(any())`, `cfg(false)`, a contradiction
like `all(unix, not(unix))`, or `not(test)` on a test-gated item) on a `mod`
line or an `include!` that loads a test file, or at a test file's head, is a
fault. Any other cfg loads its file, and a `mod` line each file that a
`cfg_attr` names under a cfg that can hold (skipping the module's own name when
`cfg_attr` paths cover every build where it compiles), so a test file under a
cfg that no CI job builds stays out of this check's reach. No macro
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
`cfg(test)`, an `all` with such a member, or an equivalent predicate such as
`any(false, test)` or `not(not(test))`. An `any` with a member that holds
without `test`, or a `not` of `test`, gates product code too.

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

import itertools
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
MOD = re.compile(r"(?:\bpub(?:\s*\([^()]*\))?\s+)?\bmod\s+(?P<name>" + IDENT + r")\s*(?P<end>[;{])")
CASE = re.compile(rf"#\[\s*(?:{IDENT}\s*::\s*)*{RAW_PREFIX}test\s*[(\]]")
# A macro whose input the compiler does not read as code where it stands: the
# rules of a `macro_rules!`, and what `stringify!` turns into a string.
QUOTING = re.compile(r"\b(?:macro_rules\s*!\s*" + IDENT + r"|stringify\s*!)\s*[({\[]")
# A path match ends where `string_at` reads its literal.
PATH_ITEM = re.compile(rf'\s*{RAW_PREFIX}path\s*=\s*(?=r#*"|")')
CFG_ATTR = re.compile(rf"\s*{RAW_PREFIX}cfg_attr\s*\(")
CFG_ITEM = re.compile(rf"\s*{RAW_PREFIX}cfg\s*\(")
CFG_CALL = re.compile(rf"({IDENT})\s*\(")
CFG_KV = re.compile(rf'({IDENT})\s*=\s*(?=r#*"|")')
CFG_IDENT = re.compile(rf"({IDENT})\Z")
CONST_TRUE = ("const", True)
CONST_FALSE = ("const", False)
TEST_ATOM = ("test", None)
SAT_STEP_LIMIT = 256
INV_NODE_LIMIT = 64
_OPAQUE_COUNTER = itertools.count()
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


def string_span(text, at):
    """`(value, end)` of the string literal that begins at `at`, as the compiler
    reads it, or None where none begins and closes there. A raw string is read
    as written; in another, each escape stands for its character, and a
    backslash at a line's end drops the line feed and the white space after it."""
    found = LITERAL.match(text, at)
    if not found:
        return None
    if found.group(1) is not None:
        close = '"' + found.group(1)
        stop = text.find(close, found.end())
        return None if stop < 0 else (text[found.end() : stop], stop + len(close))
    close = STRING_END.match(text, found.end())
    if not close:
        return None

    def character(escape):
        code, byte, plain = escape.groups()
        if code or byte:
            return chr(int((code or byte).replace("_", ""), 16))
        return "" if plain is None else ESCAPED.get(plain, plain)

    try:
        return ESCAPE.sub(character, close.group()[:-1]), close.end()
    except (ValueError, OverflowError):
        return None


def string_at(text, at):
    """The value of the string literal that begins at `at`, or None."""
    span = string_span(text, at)
    return None if span is None else span[0]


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


def parse_cfg(text, code):
    """Parse one Rust cfg predicate from `(text, code)` (raw and blanked) into
    a Boolean AST, normalizing `r#` on identifiers and operators while keeping
    `r#true`/`r#false` as cfg atoms distinct from boolean literals."""
    start = len(code) - len(code.lstrip())
    end = len(code.rstrip())
    if start >= end:
        return ("var", ("?", next(_OPAQUE_COUNTER)))
    raw_text, clean = text[start:end], code[start:end]
    head = CFG_CALL.match(clean)
    if head and clean.endswith(")") and closing(clean, head.end() - 1) == len(clean):
        name = raw(head.group(1))
        spans = members(clean, head.end(), len(clean) - 1)
        if name == "not" and len(spans) == 1:
            begin, stop = spans[0]
            return ("not", parse_cfg(raw_text[begin:stop], clean[begin:stop]))
        if name in ("all", "any"):
            return (
                name,
                tuple(parse_cfg(raw_text[begin:stop], clean[begin:stop]) for begin, stop in spans),
            )
        return ("var", ("?", next(_OPAQUE_COUNTER)))
    kv = CFG_KV.match(clean)
    if kv:
        ident = kv.group(1)
        if ident not in ("true", "false"):
            span = string_span(raw_text, kv.end())
            if span is not None and not clean[span[1] :].strip():
                return ("var", (raw(ident), span[0]))
        return ("var", ("?", next(_OPAQUE_COUNTER)))
    ident = CFG_IDENT.fullmatch(clean)
    if ident:
        word = ident.group(1)
        if word in ("true", "false"):
            return CONST_TRUE if word == "true" else CONST_FALSE
        return ("var", (raw(word), None))
    return ("var", ("?", next(_OPAQUE_COUNTER)))


def _negated_in(entry, kind, seen):
    """Whether `entry` is negated by `seen` (directly or via `not(kind(...))`
    whose operands are all in `seen`)."""
    neg = entry[1] if entry[0] == "not" else ("not", entry)
    if neg in seen:
        return True
    return entry[0] == "not" and entry[1][0] == kind and all(s in seen for s in entry[1][1])


def simplify(expr, env=None):
    """Fold constants, `env` bindings, double negations, nested `all`/`any`
    lists, absorption, and direct or De Morgan `x` / `not(x)` pairs."""
    kind, payload = expr
    if kind == "const":
        return expr
    if kind == "var":
        if env and payload in env:
            return CONST_TRUE if env[payload] else CONST_FALSE
        return expr
    if kind == "not":
        inner = simplify(payload, env)
        if inner[0] == "const":
            return CONST_FALSE if inner[1] else CONST_TRUE
        return inner[1] if inner[0] == "not" else ("not", inner)
    stop, keep = (CONST_FALSE, CONST_TRUE) if kind == "all" else (CONST_TRUE, CONST_FALSE)
    parts, seen = [], set()
    for item in payload:
        part = simplify(item, env)
        if part == stop:
            return stop
        if part == keep:
            continue
        for entry in part[1] if part[0] == kind else (part,):
            neg = entry[1] if entry[0] == "not" else ("not", entry)
            if neg in seen:
                return stop
            if entry not in seen:
                seen.add(entry)
                parts.append(entry)
    other = "any" if kind == "all" else "all"
    if any(
        _negated_in(part, kind, seen)
        or (part[0] == other and all(_negated_in(sub, kind, seen) for sub in part[1]))
        for part in parts
    ):
        return stop
    parts = [part for part in parts if not (part[0] == other and any(s in seen for s in part[1]))]
    if not parts:
        return keep
    if len(parts) == 1:
        return parts[0]
    return (kind, tuple(sorted(parts, key=repr)))


def to_nnf(expr, negated=False):
    """Rewrite `expr` (or its negation) into simplified negation normal form."""
    kind, payload = expr
    if kind == "const":
        return CONST_TRUE if (not payload if negated else payload) else CONST_FALSE
    if kind == "var":
        return ("not", expr) if negated else expr
    if kind == "not":
        return to_nnf(payload, not negated)
    out_kind = ("any" if kind == "all" else "all") if negated else kind
    return simplify((out_kind, tuple(to_nnf(item, negated) for item in payload)))


def _polarities(expr, counts):
    """Count `[positive, negative]` occurrences of each variable in NNF `expr`."""
    kind, payload = expr
    if kind == "var":
        counts.setdefault(payload, [0, 0])[0] += 1
    elif kind == "not":
        counts.setdefault(payload[1], [0, 0])[1] += 1
    elif kind in ("all", "any"):
        for item in payload:
            _polarities(item, counts)


def _conjunction_components(items):
    """Partition `items` into variable-disjoint connected components, smallest
    variable count first, preserving each component's original clause order."""
    item_vars = []
    owners = {}
    for idx, item in enumerate(items):
        counts = {}
        _polarities(item, counts)
        vlist = list(counts)
        item_vars.append(vlist)
        for var in vlist:
            owners.setdefault(var, []).append(idx)
    seen = set()
    components = []
    for start in range(len(items)):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        indices = []
        comp_vars = set()
        while stack:
            cur = stack.pop()
            indices.append(cur)
            for var in item_vars[cur]:
                if var in comp_vars:
                    continue
                comp_vars.add(var)
                for nxt in owners[var]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
        indices.sort()
        comp = [items[idx] for idx in indices]
        components.append((len(comp_vars), len(comp), comp))
    components.sort(key=lambda entry: (entry[0], entry[1]))
    return [comp[0] if len(comp) == 1 else ("all", tuple(comp)) for _, _, comp in components]


def _solve_components(components, budget):
    """Solve variable-disjoint `components` under `budget` using progressive
    split caps so a hard satisfiable component cannot starve an easy UNSAT one."""
    pending = list(components)
    cap = 1
    while pending:
        if len(pending) == 1:
            return _dpll(pending[0], budget)
        next_pending = []
        for sub in pending:
            slice_cap = min(cap, max(budget[0], 0))
            sub_budget = [slice_cap, False]
            if not _dpll(sub, sub_budget):
                budget[0] -= slice_cap - sub_budget[0]
                return False
            budget[0] -= slice_cap - sub_budget[0]
            if sub_budget[1]:
                next_pending.append(sub)
        pending = next_pending
        if pending and budget[0] <= 0:
            if len(budget) > 1:
                budget[1] = True
            return True
        cap *= 4
    return True


def _dpll(expr, budget):
    """Return False only if NNF `expr` is provably unsatisfiable within `budget`
    splits; return True if satisfiable or if the step budget runs out."""
    while True:
        kind, payload = expr
        if kind == "const":
            return payload
        if kind in ("var", "not"):
            return True
        if kind == "any":
            if any(item[0] in ("var", "not") for item in payload):
                return True
            return any(_dpll(item, budget) for item in payload)
        forced = {}
        for item in payload:
            if item[0] in ("var", "not"):
                key, want = (item[1], True) if item[0] == "var" else (item[1][1], False)
                if forced.get(key, want) is not want:
                    return False
                forced[key] = want
        if forced:
            expr = simplify(expr, forced)
            continue
        counts = {}
        _polarities(expr, counts)
        pure = {key: neg == 0 for key, (pos, neg) in counts.items() if pos == 0 or neg == 0}
        if pure:
            expr = simplify(expr, pure)
            continue
        if len(payload) > 1:
            components = _conjunction_components(payload)
            if len(components) > 1:
                return _solve_components(components, budget)
        if budget[0] <= 0:
            if len(budget) > 1:
                budget[1] = True
            return True
        budget[0] -= 1
        pick = max(counts, key=lambda key: counts[key][0] + counts[key][1])
        if _dpll(simplify(expr, {pick: True}), budget):
            return True
        expr = simplify(expr, {pick: False})


def is_sat(expr, env=None):
    """Whether `expr` can hold under some cfg assignment extending `env`."""
    simplified = simplify(expr, env)
    if simplified[0] == "const":
        return simplified[1]
    return _dpll(to_nnf(simplified), [SAT_STEP_LIMIT])


def attribute_body(attribute):
    """`(text, code)` inside an attribute's `[...]` brackets."""
    code = blanked(attribute)
    start = code.index("[") + 1
    return attribute[start:-1], code[start:-1]


def only_in_tests(expr):
    """Whether a parsed cfg predicate syntactically requires `test`."""
    kind, payload = expr
    if kind == "var":
        return payload == TEST_ATOM
    if kind == "not":
        return payload[0] == "not" and only_in_tests(payload[1])
    if kind == "all":
        return any(only_in_tests(part) for part in payload)
    if kind == "any":
        return bool(payload) and all(only_in_tests(part) for part in payload)
    return False


def gates_to_tests(attribute):
    """Whether an attribute (`#[...]` or `#![...]`) holds its item to test builds alone."""
    inner_text, inner_code = attribute_body(attribute)
    if "test" not in inner_code:
        return False
    items = call_items(CFG_ITEM, inner_code)
    if not items or len(items) != 1:
        return False
    start, stop = items[0]
    expr = parse_cfg(inner_text[start:stop], inner_code[start:stop])
    return only_in_tests(expr) or (
        not is_sat(expr, {TEST_ATOM: False}) and is_sat(expr, {TEST_ATOM: True})
    )


def call_items(pattern, code):
    """The comma-separated argument spans of a single call matching `pattern`
    that fills `code`, or None."""
    head = pattern.match(code)
    if not head:
        return None
    end = closing(code, head.end() - 1)
    if end <= head.end() or code[end - 1] != ")" or code[end:].strip():
        return None
    return members(code, head.end(), end - 1)


def attribute_cfg(text, code):
    """The cfg predicate an attribute's content (`text`, and `code`, the same
    blanked) imposes on its item, or `CONST_TRUE` where it imposes none."""
    items = call_items(CFG_ITEM, code)
    if items is not None:
        if len(items) != 1:
            return CONST_TRUE
        start, stop = items[0]
        return parse_cfg(text[start:stop], code[start:stop])
    items = call_items(CFG_ATTR, code)
    if not items or len(items) < 2:
        return CONST_TRUE
    start, stop = items[0]
    guard = parse_cfg(text[start:stop], code[start:stop])
    nested = tuple(
        attribute_cfg(text[begin:finish], code[begin:finish]) for begin, finish in items[1:]
    )
    body = simplify(("all", nested))
    return CONST_TRUE if body == CONST_TRUE else ("any", (("not", guard), body))


def first_disabled(spans, env=None):
    """The first `(place, text)` in `spans` at which the accumulated cfg
    constraints become unsatisfiable under `env`, and the satisfiable
    predicate accumulated from all compatible constraints in `spans`."""
    dead = None
    acc = CONST_TRUE
    for place, text in spans:
        if "cfg" not in text:
            continue
        gate = attribute_cfg(*attribute_body(text))
        if gate == CONST_TRUE:
            continue
        next_acc = simplify(("all", (acc, gate)), env)
        if is_sat(next_acc):
            acc = next_acc
        elif dead is None:
            dead = (place, text)
    return dead, acc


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


def attribute_paths(text, code, env=None, context=CONST_TRUE):
    """Each `(path, guard)` that an attribute's content (`text`, and `code`, the
    same blanked) gives its module under `env` and `context`, where `guard` is
    the cfg predicate under which the path applies (`CONST_TRUE` when implied by
    `context`). A conditional `cfg_attr` whose sibling cfg attributes contradict
    its guard gives no path."""
    head = PATH_ITEM.match(code)
    if head:
        path = string_at(text, head.end())
        return [] if path is None else [(path, CONST_TRUE)]
    items = call_items(CFG_ATTR, code)
    if not items or len(items) < 2:
        return []
    start, stop = items[0]
    guard = simplify(parse_cfg(text[start:stop], code[start:stop]), env)
    if not is_sat(simplify(("all", (context, guard)), env)):
        return []
    if not is_sat(simplify(("all", (context, ("not", guard))), env)):
        effective = CONST_TRUE
    else:
        sibling_cfgs = tuple(
            attribute_cfg(text[begin:finish], code[begin:finish]) for begin, finish in items[1:]
        )
        effective = simplify(("all", (guard, *sibling_cfgs)), env)
        if not is_sat(simplify(("all", (context, effective)), env)):
            return []
    inner_context = simplify(("all", (context, effective)), env)
    out = []
    for begin, finish in items[1:]:
        for path, inner in attribute_paths(
            text[begin:finish], code[begin:finish], env, inner_context
        ):
            combined = simplify(("all", (effective, inner)), env)
            if is_sat(combined):
                out.append((path, combined))
    return out


def module_paths(attributes, env=None, context=CONST_TRUE):
    """Each `(path, guard)` that `attributes` give their module under `env` and `context`."""
    return [
        found
        for attribute in attributes
        for found in attribute_paths(*attribute_body(attribute), env, context)
    ]


def path_of(attributes):
    """The path that an unconditional path attribute among `attributes` gives, or None."""
    return next((path for path, guard in module_paths(attributes) if guard == CONST_TRUE), None)


def guarded_paths_of(attributes, in_test=False, gate=None):
    """Each `(path, guard)` that `attributes` may give their module, and the
    guard under which no explicit path applies (`CONST_FALSE` when the paths
    cover every build where the module compiles)."""
    env = {TEST_ATOM: True} if in_test else None
    if gate is not None:
        active_gate = simplify(gate, env)
        if not is_sat(active_gate):
            active_gate = CONST_TRUE
    else:
        _, active_gate = first_disabled([(0, attr) for attr in attributes], env)
    found = [
        (path, guard)
        for path, guard in module_paths(attributes, env, active_gate)
        if is_sat(simplify(("all", (active_gate, guard)), env))
    ]
    if not found:
        return [], CONST_TRUE
    if any(guard == CONST_TRUE for _, guard in found):
        return found, CONST_FALSE
    uncovered = simplify(("all", tuple(("not", guard) for _, guard in found)), env)
    if not is_sat(uncovered) or not is_sat(simplify(("all", (active_gate, uncovered)), env)):
        return found, CONST_FALSE
    return found, uncovered


def paths_of(attributes, in_test=False, gate=None):
    """Each path the attributes may give their module, whatever cfg a `cfg_attr`
    holds it under, and whether those paths cover every build where it compiles."""
    found, uncovered = guarded_paths_of(attributes, in_test, gate)
    return [path for path, _ in found], uncovered == CONST_FALSE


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

    def inline_layers(self, at, own, folder, in_test=False, start_guard=CONST_TRUE):
        """Layered transition DAG of enclosing inline-module folders for `at`.
        Layer 0 holds `(folder, own)`; each later layer holds deduplicated
        `(place, [(prev_idx, edge_guard), ...])` entries with impossible
        transitions pruned against accumulated predecessor invariants."""
        env = {TEST_ATOM: True} if in_test else None
        init_guard = simplify(start_guard, env)
        if not is_sat(init_guard):
            init_guard = CONST_TRUE
        layers = [[((folder, own), [])]]
        invs = [init_guard]
        for head, start, end, name in self.inline:
            if not start < at < end:
                continue
            paths, uncovered = guarded_paths_of(self.attributes(head)[0], in_test, init_guard)
            index = {}
            next_layer = []
            next_terms = []

            def add_edge(place, prev_idx, edge_guard):
                if edge_guard == CONST_TRUE:
                    cond = invs[prev_idx]
                else:
                    cond = simplify(("all", (invs[prev_idx], edge_guard)), env)
                    if not is_sat(cond):
                        return
                idx = index.get(place)
                if idx is None:
                    idx = len(next_layer)
                    index[place] = idx
                    next_layer.append((place, []))
                    next_terms.append([])
                edge = (prev_idx, edge_guard)
                if edge not in next_layer[idx][1]:
                    next_layer[idx][1].append(edge)
                    next_terms[idx].append(cond)

            for prev_idx, (state, _) in enumerate(layers[-1]):
                base, parent = state if len(layers) == 1 else (state, state)
                for path, path_guard in paths:
                    add_edge(posixpath.normpath(posixpath.join(base, path)), prev_idx, path_guard)
                if uncovered != CONST_FALSE:
                    add_edge(
                        posixpath.normpath(posixpath.join(parent, raw(name))), prev_idx, uncovered
                    )
            layers.append(next_layer)
            invs = [
                _merge_inv(terms, [g for _, g in edges], env)
                for (_, edges), terms in zip(next_layer, next_terms)
            ]
        return layers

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

    def file_disabled(self):
        """Where a never-true inner cfg opens this file, as (place, text), or None."""
        if "#!" not in self.text or "cfg" not in self.text:
            return None
        spans = self.inner_attributes(0)
        in_test = any(gates_to_tests(text) for _, text in spans)
        return first_disabled(spans, {TEST_ATOM: True} if in_test else None)[0]

    def item_gate(self, at):
        """The outermost never-true cfg covering the item at `at` (from the
        file's satisfiable inner attributes, an enclosing inline module, or the
        item itself), as `(place, text)` or None, whether the item is gated to
        tests, and the accumulated satisfiable cfg predicate."""
        spans = []
        for head, start, end, _ in self.inline:
            if start < at < end:
                spans += self.attribute_spans(head) + self.inner_attributes(start + 1)
        spans += self.attribute_spans(at)
        file_inner = self.inner_attributes(0) if "#!" in self.text and "cfg" in self.text else []
        if file_inner and not any("cfg" in text for _, text in file_inner):
            file_inner = []
        if not file_inner and not any("cfg" in text for _, text in spans):
            return None, False, CONST_TRUE
        file_in_test = any(gates_to_tests(text) for _, text in file_inner)
        item_in_test = any(gates_to_tests(text) for _, text in spans)
        in_test = item_in_test or file_in_test
        if file_inner and self.file_disabled() is None:
            spans = file_inner + spans
        dead, gate = first_disabled(spans, {TEST_ATOM: True} if in_test else None)
        return dead, in_test, gate

    def disabled_gate(self, at):
        """The outermost never-true cfg covering the item at `at`, as (place, text), or None."""
        return self.item_gate(at)[0]


def _expr_size(expr):
    """Total AST node count of `expr`."""
    kind, payload = expr
    if kind in ("const", "var"):
        return 1
    if kind == "not":
        return 1 + _expr_size(payload)
    return 1 + sum(_expr_size(item) for item in payload)


def _merge_inv(terms, edge_guards, env):
    """Sound necessary condition for reaching a folder via any guard in `terms`.
    Factors shared top-level conjuncts before capping the remaining disjunction
    at `INV_NODE_LIMIT`, falling back to the layer's own `edge_guards` when the
    factored remainder exceeds the cap."""
    if len(terms) == 1:
        return terms[0]
    conj_sets = [set(term[1]) if term[0] == "all" else {term} for term in terms]
    common = set.intersection(*conj_sets)
    rems = []
    for parts in conj_sets:
        diff = parts - common
        if not diff:
            rems = []
            break
        rems.append(next(iter(diff)) if len(diff) == 1 else ("all", tuple(sorted(diff, key=repr))))
    out = list(common)
    if rems:
        rem_any = simplify(("any", tuple(rems)), env)
        if rem_any != CONST_TRUE:
            if _expr_size(rem_any) <= INV_NODE_LIMIT:
                out.append(rem_any)
            else:
                edge_any = simplify(("any", tuple(edge_guards)), env)
                if edge_any != CONST_TRUE and _expr_size(edge_any) <= INV_NODE_LIMIT:
                    out.append(edge_any)
    if not out:
        return CONST_TRUE
    return simplify(("all", tuple(sorted(out, key=repr))), env)


def _factor_disj(terms, env):
    """Exact disjunction of `terms`, factoring out shared top-level conjuncts first."""
    if len(terms) == 1:
        return terms[0]
    conj_sets = [set(term[1]) if term[0] == "all" else {term} for term in terms]
    common = set.intersection(*conj_sets)
    rems = []
    for parts in conj_sets:
        diff = parts - common
        if not diff:
            rems = []
            break
        rems.append(next(iter(diff)) if len(diff) == 1 else ("all", tuple(sorted(diff, key=repr))))
    out = sorted(common, key=repr)
    if rems:
        rem_any = simplify(("any", tuple(rems)), env)
        if rem_any != CONST_TRUE:
            out.append(rem_any)
    if not out:
        return CONST_TRUE
    return simplify(("all", tuple(out)), env)


def _dag_reaches(layers, target_idx, start_guard, child_guard, env):
    """Whether a cfg assignment satisfying `start_guard`, `child_guard`, and
    `env` activates a path through `layers` to `target_idx` at the final layer."""
    query = simplify(("all", (start_guard, child_guard)), env)
    if not is_sat(query):
        return False
    depth = len(layers) - 1
    active = {depth: {target_idx}}
    filtered = {}
    for k in range(depth, 0, -1):
        prev_active = set()
        for node_idx in sorted(active[k]):
            edges = []
            for prev_idx, edge_guard in layers[k][node_idx][1]:
                if edge_guard == CONST_TRUE or is_sat(simplify(("all", (query, edge_guard)), env)):
                    edges.append((prev_idx, edge_guard))
                    prev_active.add(prev_idx)
            if edges:
                filtered[(k, node_idx)] = edges
        if not prev_active:
            return False
        active[k - 1] = prev_active
    live = {0: {0}}
    live_edges = {}
    for k in range(1, depth + 1):
        next_live = set()
        for node_idx in sorted(active[k]):
            edges = [(p, g) for p, g in filtered.get((k, node_idx), ()) if p in live[k - 1]]
            if edges:
                live_edges[(k, node_idx)] = edges
                next_live.add(node_idx)
        if not next_live:
            return False
        live[k] = next_live
    if target_idx not in live[depth]:
        return False
    if depth == 1 or all(len(e) == 1 and e[0][1] == CONST_TRUE for e in live_edges.values()):
        return True
    # Tseitin reachability: one auxiliary var per intermediate live node; r_{0,0}=T, r_{depth,target}=T.
    clauses = [query]
    for (k, node_idx), edges in live_edges.items():
        by_prev = {}
        for p, g in edges:
            by_prev.setdefault(p, []).append(g)
        if len(by_prev) == 1:
            p, gs = next(iter(by_prev.items()))
            g = _factor_disj(gs, env)
            if k == 1:
                rhs = g
            else:
                prev_var = ("var", ("$", (k - 1, p)))
                rhs = prev_var if g == CONST_TRUE else ("all", (prev_var, g))
        else:
            disj = []
            for p, gs in by_prev.items():
                if len(gs) > 1 and simplify(("any", tuple(gs)), env) == CONST_TRUE:
                    disj.append(CONST_TRUE if k == 1 else ("var", ("$", (k - 1, p))))
                else:
                    for g in gs:
                        if k == 1:
                            disj.append(g)
                        else:
                            prev_var = ("var", ("$", (k - 1, p)))
                            disj.append(prev_var if g == CONST_TRUE else ("all", (prev_var, g)))
            rhs = disj[0] if len(disj) == 1 else ("any", tuple(disj))
        if k == depth:
            clauses.append(rhs)
        else:
            clauses.append(("any", (("not", ("var", ("$", (k, node_idx)))), rhs)))
    return is_sat(("all", tuple(clauses)), env)


def mod_targets(source, at, name, chain, children, folder, in_test, gate):
    """Each reachable `(child_file, child_dir)` of the `mod` line at `at`,
    filtering out mutually exclusive inline-module folder and child path guards."""
    env = {TEST_ATOM: True} if in_test else None
    start_guard = simplify(gate, env)
    if not is_sat(start_guard):
        start_guard = CONST_TRUE
    paths, uncovered = guarded_paths_of(source.attributes(at)[0], in_test, start_guard)
    out = []
    if not chain:
        for path, _ in paths:
            out.append(named_by_path(posixpath.join(folder, path)))
        if uncovered != CONST_FALSE:
            own = posixpath.join(children, name)
            out += [(own + ".rs", own), (posixpath.join(own, "mod.rs"), own)]
        return out
    layers = source.inline_layers(at, children, folder, in_test, start_guard)
    for idx, (place, _) in enumerate(layers[-1]):
        for path, path_guard in paths:
            if _dag_reaches(layers, idx, start_guard, path_guard, env):
                out.append(named_by_path(posixpath.join(place, path)))
        if uncovered != CONST_FALSE and _dag_reaches(layers, idx, start_guard, uncovered, env):
            own = posixpath.join(place, name)
            out += [(own + ".rs", own), (posixpath.join(own, "mod.rs"), own)]
    return out


def named_by_path(path):
    """A file the compiler reads by its path, not by a module name (a root, a
    path attribute, an `include!`), with the folder of its children: its own."""
    path = posixpath.normpath(path)
    return path, posixpath.dirname(path)


def loaded(package, roots, sources, includes=True, watch=None, disabled=None):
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
    that holds it; without `includes` the walk passes it by. A line under a
    never-true cfg (such as `cfg(any())` or `cfg(false)`), and a file opening
    with one, is skipped when `disabled` is None; otherwise, when it touches a
    file in `watch`, the walk records `(file, line, target)` (`target` is None
    for a file's own inner cfg) in `disabled` and still walks that file so its
    children are not reported as unbuilt. Any other cfg loads its file, and
    each file a path under a `cfg_attr` names where its predicate can hold. A
    file reached in two ways looks for its children in each of their folders."""
    named = set()
    # Each file with the folder of its children, as it was reached.
    reached = set()
    queue = [named_by_path(root) for root in roots]
    home = package.as_posix()

    def enqueue(file, source, dead, targets):
        for child_file, child_dir in targets:
            if dead is not None:
                norm = posixpath.relpath(posixpath.join(home, child_file), home)
                if disabled is None or watch is None or norm not in watch:
                    continue
                disabled.add((file, source.line(dead[0]), norm))
            queue.append((child_file, child_dir))

    while queue:
        file, children = queue.pop()
        # A path that leaves the package's folder and comes back is a path in it.
        file = posixpath.relpath(posixpath.join(home, file), home)
        children = posixpath.relpath(posixpath.join(home, children), home)
        if (file, children) in reached or not (package / file).is_file():
            continue
        reached.add((file, children))
        folder = posixpath.dirname(file)
        if file not in sources:
            sources[file] = Source((package / file).read_text(encoding="utf-8"))
        source = sources[file]
        own_gate = source.file_disabled()
        if own_gate is not None:
            if disabled is None or watch is None or file not in watch:
                continue
            disabled.add((file, source.line(own_gate[0]), None))
        named.add(file)
        for at, name, body, chain in source.mods:
            if body:
                continue
            dead, in_test, gate = source.item_gate(at)
            if dead is not None and disabled is None:
                continue
            targets = mod_targets(source, at, name, chain, children, folder, in_test, gate)
            enqueue(file, source, dead, targets)
        for head, path in source.includes if includes else ():
            dead = source.disabled_gate(head)
            if dead is not None and disabled is None:
                continue
            enqueue(file, source, dead, [named_by_path(posixpath.join(folder, path))])
    return named


def disabled_faults(label, disabled):
    """One fault per never-true cfg recorded in `disabled`, sorted by file,
    line and target."""
    return [
        f"{label}/{file}:{line}: a never-true cfg disables "
        + ("this test file" if target is None else f"this load of {target}")
        for file, line, target in sorted(
            disabled, key=lambda item: (item[0], item[1], item[2] or "")
        )
    ]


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
    compiled = loaded(package, [target.path for target in targets if target.tested], sources)
    shared = None
    pointers = []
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
                if not moving or (not body and path_of(attributes) is not None):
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
            string = path_of(attributes)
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
                    dead = source.disabled_gate(at)
                    if dead is not None:
                        faults.append(
                            f"{label}/{rel}:{source.line(dead[0])}: "
                            f"a never-true cfg disables this load of {target}"
                        )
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
    disabled = set()
    # The rule names a file by a pointer or a `mod` line; an `include!` names none.
    named = loaded(package, pointers, sources, includes=False, watch=unit_files, disabled=disabled)
    faults += disabled_faults(label, disabled)
    for rel in sorted(unit_files):
        if rel == f"{UNIT}/main.rs":
            faults.append(f"{label}/{rel}: cargo reads this file as a test program of its own")
        elif rel not in named:
            faults.append(
                f"{label}/{rel}: no pointer under src and no module of a named file names it: "
                "its cases run nowhere"
            )
    return faults


def check_test_files(package, label, sources, bound):
    """The faults of a package's `tests` folder: each `.rs` file there that no
    target of the package loads, and each never-true cfg that disables one.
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
    disabled = set()
    built = loaded(
        package,
        [target.path for target in targets_of(package)],
        sources,
        watch=test_files,
        disabled=disabled,
    )
    faults = disabled_faults(label, disabled)
    for rel in sorted(test_files):
        if rel in built:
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
