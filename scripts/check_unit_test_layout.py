"""Hold the layout of a package's tests.

In every package, each `.rs` file under `tests` is loaded by a target of the
package: the library, a binary, a test program, a bench or an example, as the
manifest names it or as cargo finds it by itself where the manifest leaves that
on (see `targets_of`). A file that no target loads is built by nobody, and its
cases run nowhere. A never-true cfg (such as `cfg(any())`, `cfg(false)`, a
contradiction like `all(unix, not(unix))`, or `not(test)` on a test-gated item
or inside a `tests/unit` file reached solely under `cfg(test)`) on a `mod` line
or an `include!` that loads a test file, or at a test file's head, is a fault.
Any other cfg loads its file, and a `mod` line each file that a `cfg_attr` names
under a cfg that can hold (skipping the module's own name when `cfg_attr` paths
cover every build where it compiles), so a test file under a cfg that no CI job
builds stays out of this check's reach. No macro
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

import itertools
import posixpath
import re
import sys
from collections import deque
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
GUARD_NODE_LIMIT = 64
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

    return ESCAPE.sub(character, close.group()[:-1]), close.end()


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
    if head and closing(clean, head.end() - 1) == len(clean):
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


def simplify(expr, env=None):
    """Fold constants, `env` bindings, double negations, nested `all`/`any`
    lists, and direct `x` / `not(x)` pairs."""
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


def expr_size(expr):
    """Total AST node count of `expr`."""
    kind, payload = expr
    if kind in ("const", "var"):
        return 1
    if kind == "not":
        return 1 + expr_size(payload)
    return 1 + sum(expr_size(item) for item in payload)


def conjunct_set(expr):
    """Non-trivial conjuncts holding in every satisfying assignment of NNF `expr`."""
    kind, payload = expr
    if kind == "const":
        return set() if payload else None
    if kind == "all":
        out = set()
        for item in payload:
            sub = conjunct_set(item)
            if sub is None:
                return None
            out |= sub
        return out
    if kind == "any":
        common = None
        for item in payload:
            sub = conjunct_set(item)
            if sub is None:
                continue
            common = set(sub) if common is None else common & sub
            if not common:
                return {expr}
        return None if common is None else (common | {expr})
    return {expr}


def widen_many(terms, env=None):
    """Sound upper bound of `any(*terms)` preserving every common conjunct."""
    common = None
    for term in terms:
        sub = conjunct_set(to_nnf(term))
        if sub is None:
            continue
        common = set(sub) if common is None else common & sub
        if not common:
            return CONST_TRUE
    if common is None:
        return CONST_FALSE
    return simplify(("all", tuple(sorted(common, key=repr))), env)


def widen_guard(old, new, env):
    """Sound upper bound of `any(old, new)` preserving every common conjunct."""
    return widen_many([old, new], env)


def factor_any(terms, env=None):
    """Order-independent disjunction of `terms` under `env`, repeatedly
    factoring the most-shared top-level conjunct across disjuncts."""
    flat, seen = [], set()
    for term in terms:
        item = simplify(term, env)
        if item == CONST_TRUE:
            return CONST_TRUE
        if item == CONST_FALSE:
            continue
        for sub in item[1] if item[0] == "any" else (item,):
            neg = sub[1] if sub[0] == "not" else ("not", sub)
            if neg in seen:
                return CONST_TRUE
            if sub not in seen:
                seen.add(sub)
                flat.append(sub)
    if not flat:
        return CONST_FALSE
    if len(flat) == 1:
        return flat[0]
    flat.sort(key=repr)
    counts = {}
    for item in flat:
        for conj in item[1] if item[0] == "all" else (item,):
            counts[conj] = counts.get(conj, 0) + 1
    shared = [conj for conj, count in counts.items() if count >= 2]
    if not shared:
        return simplify(("any", tuple(flat)), env)
    pick = max(shared, key=lambda conj: (counts[conj], repr(conj)))
    with_pick, without_pick = [], []
    for item in flat:
        conjs = item[1] if item[0] == "all" else (item,)
        if pick in conjs:
            with_pick.append(simplify(("all", tuple(c for c in conjs if c != pick)), env))
        else:
            without_pick.append(item)
    rem_any = factor_any(with_pick, env)
    if rem_any != CONST_TRUE and not is_sat(("not", rem_any), env):
        rem_any = CONST_TRUE
    combined = simplify(("all", (pick, rem_any)), env)
    return combined if not without_pick else factor_any([combined, *without_pick], env)


def coalesce_many(terms, env=None, bound=True):
    """Compact disjunction of `terms` under `env`, factoring common conjuncts
    before widening if `bound` is true and AST size exceeds `GUARD_NODE_LIMIT`."""
    merged = factor_any(terms, env)
    if bound and expr_size(merged) > GUARD_NODE_LIMIT:
        return widen_many(terms, env)
    return merged


def coalesce_guard(left, right, env=None, bound=True):
    """Compact disjunction of `left` and `right` under `env`."""
    if left == right:
        return left
    if left == CONST_FALSE:
        return right
    if right == CONST_FALSE:
        return left
    if left == CONST_TRUE or right == CONST_TRUE:
        return CONST_TRUE
    return coalesce_many([left, right], env, bound)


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
        if budget[0] <= 0:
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


def env_for(test_value):
    """Variable binding map for a known `cfg(test)` truth value, or None."""
    return None if test_value is None else {TEST_ATOM: test_value}


def attribute_body(attribute):
    """`(text, code)` inside an attribute's `[...]` brackets."""
    code = blanked(attribute)
    start = code.index("[") + 1
    return attribute[start:-1], code[start:-1]


def only_in_tests(expr):
    """Whether a parsed cfg predicate cannot hold without `test`."""
    kind, payload = expr
    if kind == "var":
        return payload == TEST_ATOM
    if kind == "all":
        return any(only_in_tests(part) for part in payload)
    if kind == "any":
        return bool(payload) and all(only_in_tests(part) for part in payload)
    return False


def gates_to_tests(attribute):
    """Whether an attribute (`#[...]` or `#![...]`) holds its item to test builds alone."""
    inner_text, inner_code = attribute_body(attribute)
    items = call_items(CFG_ITEM, inner_code)
    if not items or len(items) != 1:
        return False
    start, stop = items[0]
    return only_in_tests(parse_cfg(inner_text[start:stop], inner_code[start:stop]))


def call_items(pattern, code):
    """The comma-separated argument spans of a single call matching `pattern`
    that fills `code`, or None."""
    head = pattern.match(code)
    if not head:
        return None
    end = closing(code, head.end() - 1)
    return None if code[end:].strip() else members(code, head.end(), end - 1)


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


def first_disabled(spans, env=None, base=CONST_TRUE):
    """The first `(place, text)` in `spans` at which the accumulated cfg
    constraints become unsatisfiable under `env` and `base`, and the satisfiable
    predicate accumulated from `base` and all compatible constraints in `spans`."""
    dead = None
    acc = simplify(base, env)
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


def mode_excluded(spans, test_value):
    """Whether any cfg attribute in `spans` explicitly excludes `test_value`
    (for example `#[cfg(test)]` or `#[cfg(all(test, any()))]` excludes
    `test = False`)."""
    env = {TEST_ATOM: test_value}
    for _, text in spans:
        if "cfg" not in text:
            continue
        if test_value is False and gates_to_tests(text):
            return True
        gate = attribute_cfg(*attribute_body(text))
        if gate != CONST_TRUE and is_sat(gate) and not is_sat(gate, env):
            return True
    return False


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
    out = []
    for begin, finish in items[1:]:
        for path, inner in attribute_paths(text[begin:finish], code[begin:finish], env, context):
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
    """The unconditional path that a path attribute among `attributes` gives, or None."""
    return next((path for path, guard in module_paths(attributes) if guard == CONST_TRUE), None)


def guarded_paths_of(attributes, test_value=None, gate=None):
    """Each `(path, guard)` that `attributes` may give their module, and the
    guard under which no explicit path applies (`CONST_FALSE` when the paths
    cover every build where the module compiles). `test_value` fixes `cfg(test)`
    when known; `gate`, when satisfiable, narrows reachability to builds
    satisfying the module's enclosing cfg gates."""
    env = env_for(test_value)
    if gate is not None:
        active_gate = simplify(gate, env)
        if not is_sat(active_gate):
            active_gate = CONST_TRUE
    else:
        _, active_gate = first_disabled([(0, attr) for attr in attributes], env)
    found = module_paths(attributes, env, active_gate)
    if not found:
        return [], CONST_TRUE
    found = [
        (path, guard)
        for path, guard in found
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


def paths_of(attributes, test_value=None, gate=None):
    """Each path the attributes may give their module, and whether those paths
    cover every build where the module compiles (leaving the module's own name
    unread)."""
    found, uncovered = guarded_paths_of(attributes, test_value, gate)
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

    def guarded_children(self, at, own, folder, test_value=None, gate=None):
        """Each `(folder, guard, independent)` where a child of the `mod` line
        at `at` may stand: `own`, the folder of the file's first-level children,
        and each inline module the line stands in adds its name or `#[path]`
        under the conjunction of their guards with `gate`. `independent` is True
        when an outermost inline `#[path]` decoupled the folder from `own`."""
        env = env_for(test_value)
        start_guard = CONST_TRUE if gate is None else simplify(gate, env)
        if not is_sat(start_guard):
            start_guard = CONST_TRUE
        # Each folder so far: base for #[path], parent for default name, guard, and independence.
        places = [(folder, own, start_guard, True, False)]
        for head, start, end, name in self.inline:
            if not start < at < end:
                continue
            paths, uncovered = guarded_paths_of(self.attributes(head)[0], test_value, start_guard)
            merged = {}
            for base, parent, place_guard, base_indep, parent_indep in places:
                for path, path_guard in paths:
                    combined = simplify(("all", (place_guard, path_guard)), env)
                    if is_sat(combined):
                        place = posixpath.normpath(posixpath.join(base, path))
                        key = (place, base_indep)
                        merged[key] = (
                            combined
                            if key not in merged
                            else coalesce_guard(merged[key], combined, env, bound=False)
                        )
                if uncovered != CONST_FALSE:
                    combined = simplify(("all", (place_guard, uncovered)), env)
                    if is_sat(combined):
                        place = posixpath.join(parent, raw(name))
                        key = (place, parent_indep)
                        merged[key] = (
                            combined
                            if key not in merged
                            else coalesce_guard(merged[key], combined, env, bound=False)
                        )
            places = [
                (place, place, guard, indep, indep) for (place, indep), guard in merged.items()
            ]
        return [(parent, guard, parent_indep) for _, parent, guard, _, parent_indep in places]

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

    def file_gate(self, test_value=None):
        """Where a never-true inner cfg opens this file under `test_value`, as
        `(place, text)` or None, and the accumulated satisfiable inner cfg."""
        if "#!" not in self.text or "cfg" not in self.text:
            return None, CONST_TRUE
        spans = self.inner_attributes(0)
        if test_value is None and any(gates_to_tests(text) for _, text in spans):
            test_value = True
        return first_disabled(spans, env_for(test_value))

    def file_disabled(self, test_value=None):
        """Where a never-true inner cfg opens this file under `test_value`, as
        `(place, text)`, or None."""
        return self.file_gate(test_value)[0]

    def item_spans(self, at, test_value=None, include_file_inner=None):
        """The cfg-bearing attribute spans covering the item at `at` and the
        effective `test` value under `test_value`."""
        spans = []
        for head, start, end, _ in self.inline:
            if start < at < end:
                spans += self.attribute_spans(head) + self.inner_attributes(start + 1)
        spans += self.attribute_spans(at)
        file_inner = self.inner_attributes(0) if "#!" in self.text and "cfg" in self.text else []
        if file_inner and not any("cfg" in text for _, text in file_inner):
            file_inner = []
        if not file_inner and not any("cfg" in text for _, text in spans):
            return [], test_value
        file_in_test = any(gates_to_tests(text) for _, text in file_inner)
        item_in_test = any(gates_to_tests(text) for _, text in spans)
        if test_value is None and (item_in_test or file_in_test):
            effective_test = True
        else:
            effective_test = test_value
        if file_inner and (
            self.file_disabled(test_value) is None
            if include_file_inner is None
            else include_file_inner
        ):
            spans = file_inner + spans
        return spans, effective_test

    def item_gate(self, at, test_value=None, include_file_inner=None, base=CONST_TRUE):
        """The outermost never-true cfg covering the item at `at` (from the
        file's satisfiable inner attributes, an enclosing inline module, or the
        item itself) under `test_value` and `base`, as `(place, text)` or None,
        the effective `test` value, and the accumulated cfg predicate."""
        spans, effective_test = self.item_spans(at, test_value, include_file_inner)
        if not spans:
            return None, effective_test, simplify(base, env_for(effective_test))
        dead, gate = first_disabled(spans, env_for(effective_test), base)
        return dead, effective_test, gate

    def disabled_gate(self, at, test_value=None):
        """The outermost never-true cfg covering the item at `at`, as (place, text), or None."""
        return self.item_gate(at, test_value)[0]


def named_by_path(path):
    """A file the compiler reads by its path, not by a module name (a root, a
    path attribute, an `include!`), with the folder of its children: its own."""
    path = posixpath.normpath(path)
    return path, posixpath.dirname(path)


def mod_targets(source, at, name, chain, children, folder, test_value, gate):
    """Each reachable `(child_file, child_dir, guard, independent)` of the `mod`
    line at `at`, filtering out mutually exclusive inline-module folder and
    child path guards. `independent` is True when the target path does not
    depend on `children`."""
    env = env_for(test_value)
    paths, uncovered = guarded_paths_of(source.attributes(at)[0], test_value, gate)
    out = []
    for place, place_guard, place_indep in source.guarded_children(
        at, children, folder, test_value, gate
    ):
        for path, path_guard in paths:
            combined = simplify(("all", (place_guard, path_guard)), env)
            if is_sat(combined):
                child_file, child_dir = named_by_path(
                    posixpath.join(place if chain else folder, path)
                )
                out.append((child_file, child_dir, combined, True if not chain else place_indep))
        if uncovered != CONST_FALSE:
            combined = simplify(("all", (place_guard, uncovered)), env)
            if is_sat(combined):
                own = posixpath.join(place, name)
                out.append((own + ".rs", own, combined, place_indep))
                out.append((posixpath.join(own, "mod.rs"), own, combined, place_indep))
    return out


def non_test_reached(package, roots, sources):
    """What non-test `roots` compile under `test = False`, carrying accumulated
    cfg predicates across files and coalescing alternative routes:
    `(pair_guards, file_guards, item_loads, pair_loads, file_loads)`."""
    env = {TEST_ATOM: False}
    guards = {}
    seen_guards = {}
    merges = {}
    pending = {}
    worklist = deque()
    item_loads = {}
    pair_loads = {}
    file_loads = {}
    home = package.as_posix()

    def push(file, children, route):
        file = posixpath.relpath(posixpath.join(home, file), home)
        children = posixpath.relpath(posixpath.join(home, children), home)
        key = (file, children)
        if key not in pending:
            pending[key] = [route]
            worklist.append(key)
        elif route not in pending[key]:
            pending[key].append(route)
            if len(pending[key]) > 32:
                pending[key] = [coalesce_many(pending[key], env)]

    for root in roots:
        push(*named_by_path(root), CONST_TRUE)

    while worklist:
        key = worklist.popleft()
        route = coalesce_many(pending.pop(key), env)
        file, children = key
        if not (package / file).is_file():
            continue
        if file not in sources:
            sources[file] = Source((package / file).read_text(encoding="utf-8"))
        source = sources[file]
        file_dead, file_gate = source.file_gate(False)
        if file_dead is not None:
            continue
        file_cond = simplify(("all", (route, file_gate)), env)
        if not is_sat(file_cond):
            continue
        old = guards.get(key)
        if old is not None:
            if file_cond == old or not is_sat(simplify(("all", (file_cond, ("not", old))), env)):
                continue
            count = merges.get(key, 0) + 1
            merges[key] = count
            file_cond = (
                widen_guard(old, file_cond, env)
                if count > 8
                else coalesce_many([old, file_cond], env)
            )
            if file_cond == old or file_cond in seen_guards[key]:
                continue
        guards[key] = file_cond
        seen_guards.setdefault(key, set()).add(file_cond)
        folder = posixpath.dirname(file)
        for at, name, body, chain in source.mods:
            if body:
                continue
            dead, _, gate = source.item_gate(at, False)
            if dead is not None:
                continue
            mod_cond = simplify(("all", (file_cond, gate)), env)
            if not is_sat(mod_cond):
                continue
            for child_file, child_dir, target_guard, indep in mod_targets(
                source, at, name, chain, children, folder, False, mod_cond
            ):
                norm_file = posixpath.relpath(posixpath.join(home, child_file), home)
                norm_dir = posixpath.relpath(posixpath.join(home, child_dir), home)
                item_loads.setdefault((file, at), {}).setdefault(norm_file, set()).add(
                    (norm_file, norm_dir)
                )
                pair_loads.setdefault((file, children, at), set()).add((norm_file, norm_dir))
                if indep:
                    file_loads.setdefault((file, at), set()).add((norm_file, norm_dir))
                push(norm_file, norm_dir, target_guard)
        for head, path in source.includes:
            dead, _, gate = source.item_gate(head, False)
            if dead is not None:
                continue
            inc_cond = simplify(("all", (file_cond, gate)), env)
            if not is_sat(inc_cond):
                continue
            child_file, child_dir = named_by_path(posixpath.join(folder, path))
            norm_file = posixpath.relpath(posixpath.join(home, child_file), home)
            norm_dir = posixpath.relpath(posixpath.join(home, child_dir), home)
            item_loads.setdefault((file, head), {}).setdefault(norm_file, set()).add(
                (norm_file, norm_dir)
            )
            pair_loads.setdefault((file, children, head), set()).add((norm_file, norm_dir))
            file_loads.setdefault((file, head), set()).add((norm_file, norm_dir))
            push(norm_file, norm_dir, inc_cond)
    file_guards = {}
    for (file, _), guard in guards.items():
        file_guards.setdefault(file, []).append(guard)
    file_guards = {file: coalesce_many(items, env) for file, items in file_guards.items()}
    return guards, file_guards, item_loads, pair_loads, file_loads


def test_reached(package, roots, sources, includes=False):
    """`(files, pairs)` reachable from `roots` under `test = True`."""
    reached = set()
    queue = [named_by_path(root) for root in roots]
    home = package.as_posix()
    while queue:
        file, children = queue.pop()
        file = posixpath.relpath(posixpath.join(home, file), home)
        children = posixpath.relpath(posixpath.join(home, children), home)
        if (file, children) in reached or not (package / file).is_file():
            continue
        reached.add((file, children))
        folder = posixpath.dirname(file)
        if file not in sources:
            sources[file] = Source((package / file).read_text(encoding="utf-8"))
        source = sources[file]
        if source.file_disabled(True) is not None:
            continue
        for at, name, body, chain in source.mods:
            if body:
                continue
            dead, _, gate = source.item_gate(at, True)
            if dead is not None:
                continue
            for cf, cd, _, _ in mod_targets(source, at, name, chain, children, folder, True, gate):
                queue.append((cf, cd))
        for head, path in source.includes if includes else ():
            if source.disabled_gate(head, True) is not None:
                continue
            queue.append(named_by_path(posixpath.join(folder, path)))
    return {file for file, _ in reached}, reached


def loaded(
    package,
    roots,
    sources,
    includes=True,
    watch=None,
    disabled=None,
    test_only=None,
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
    that holds it; without `includes` the walk passes it by. A line under a
    never-true cfg (such as `cfg(any())`, `cfg(false)`, or a contradiction), and
    a file opening with one, is skipped when `disabled` is None; otherwise, when
    it touches a file in `watch`, the walk records `(file, line, target)`
    (`target` is None for a file's own inner cfg) in `disabled` and still walks
    that file so its children are not reported as unbuilt. `test_only`, when
    given as `(scope_files, test_files, test_pairs, pair_guards, file_guards,
    item_loads, pair_loads, file_loads)`, evaluates each file in `scope_files`
    (or all visited files when None) under its reachable `cfg(test)` and
    `cfg(not(test))` build modes. Any other cfg loads its file, and each file a
    path under a `cfg_attr` names where its predicate can hold. A file reached
    in two ways looks for its children in each of their folders."""
    named = set()
    # Each file with the folder of its children and fallback mode, as reached.
    reached = set()
    start_mode = True if (test_only is not None and test_only[0] is None) else None
    queue = [(*named_by_path(root), start_mode) for root in roots]
    home = package.as_posix()

    def enqueue(file, source, dead, targets, mode=None):
        for child_file, child_dir in targets:
            if dead is not None:
                norm = posixpath.relpath(posixpath.join(home, child_file), home)
                if disabled is None or watch is None or norm not in watch:
                    continue
                disabled.add((file, source.line(dead[0]), norm))
            queue.append((child_file, child_dir, mode))

    while queue:
        file, children, mode = queue.pop()
        # A path that leaves the package's folder and comes back is a path in it.
        file = posixpath.relpath(posixpath.join(home, file), home)
        children = posixpath.relpath(posixpath.join(home, children), home)
        in_scope = test_only is not None and (test_only[0] is None or file in test_only[0])
        if in_scope:
            (
                _,
                test_files,
                test_pairs,
                pair_guards,
                file_guards,
                item_loads,
                pair_loads,
                file_loads,
            ) = test_only
            can_test_pair = (file, children) in test_pairs
            can_test_file = file in test_files
            nt_pair = pair_guards.get((file, children))
            nt_file = file_guards.get(file)
            visit_mode = None if (can_test_pair or nt_pair is not None) else mode
        else:
            can_test_pair = can_test_file = False
            nt_pair = nt_file = item_loads = pair_loads = file_loads = None
            visit_mode = None
        if (file, children, visit_mode) in reached or not (package / file).is_file():
            continue
        reached.add((file, children, visit_mode))
        folder = posixpath.dirname(file)
        if file not in sources:
            sources[file] = Source((package / file).read_text(encoding="utf-8"))
        source = sources[file]
        if in_scope:
            if can_test_file and nt_file is not None:
                own_gate = source.file_disabled(None)
            elif can_test_file:
                own_gate = source.file_disabled(True)
            elif nt_file is not None:
                own_gate = source.file_disabled(False)
            else:
                own_gate = source.file_disabled(mode)
        else:
            own_gate = source.file_disabled()
        if own_gate is not None:
            if disabled is None or watch is None or file not in watch:
                continue
            disabled.add((file, source.line(own_gate[0]), None))
        named.add(file)
        for at, name, body, chain in source.mods:
            if body:
                continue
            if not in_scope:
                dead, effective_test, gate = source.item_gate(at, None, own_gate is None)
                if dead is not None and disabled is None:
                    continue
                targets = [
                    (cf, cd)
                    for cf, cd, _, _ in mod_targets(
                        source, at, name, chain, children, folder, effective_test, gate
                    )
                ]
                enqueue(file, source, dead, targets)
                continue
            live_map = item_loads.get((file, at), {})
            run_t = can_test_pair or (not can_test_pair and nt_pair is None and mode is True)
            run_f_pair = nt_pair is not None or (
                not can_test_pair and nt_pair is None and mode is False
            )
            seen = set()
            if run_t and run_f_pair:
                dead_t, _, gate_t = source.item_gate(at, True, own_gate is None)
                dead_f, _, gate_f = source.item_gate(
                    at, False, own_gate is None, nt_pair or CONST_TRUE
                )
                if dead_t is None or dead_f is None:
                    if dead_t is None:
                        for cf, cd, _, _ in mod_targets(
                            source, at, name, chain, children, folder, True, gate_t
                        ):
                            pair = (
                                posixpath.relpath(posixpath.join(home, cf), home),
                                posixpath.relpath(posixpath.join(home, cd), home),
                            )
                            seen.add(pair)
                            queue.append((cf, cd, True))
                elif disabled is not None or live_map:
                    spans = source.item_spans(at, None, own_gate is None)[0]
                    excl_t, excl_f = mode_excluded(spans, True), mode_excluded(spans, False)
                    candidates = []
                    if not (excl_t and not excl_f):
                        rep_t = (
                            max(dead_t, dead_f, key=lambda d: d[0])
                            if (excl_t and excl_f)
                            else dead_t
                        )
                        for cf, cd, _, _ in mod_targets(
                            source, at, name, chain, children, folder, True, gate_t
                        ):
                            candidates.append((cf, cd, rep_t, True))
                    if not (excl_f and not excl_t):
                        rep_f = (
                            max(dead_t, dead_f, key=lambda d: d[0])
                            if (excl_t and excl_f)
                            else dead_f
                        )
                        for cf, cd, _, _ in mod_targets(
                            source, at, name, chain, children, folder, False, gate_f
                        ):
                            candidates.append((cf, cd, rep_f, False))
                    for cf, cd, rep, next_mode in candidates:
                        norm = posixpath.relpath(posixpath.join(home, cf), home)
                        pair = (norm, posixpath.relpath(posixpath.join(home, cd), home))
                        if norm in live_map:
                            for live_pair in live_map[norm]:
                                seen.add(live_pair)
                                queue.append((*live_pair, False))
                        elif pair not in seen:
                            seen.add(pair)
                            enqueue(file, source, rep, [(cf, cd)], next_mode)
            elif run_t:
                dead_t, _, gate_t = source.item_gate(at, True, own_gate is None)
                if dead_t is None or disabled is not None or live_map:
                    candidates = [
                        (cf, cd, dead_t, True)
                        for cf, cd, _, _ in mod_targets(
                            source, at, name, chain, children, folder, True, gate_t
                        )
                    ]
                    if dead_t is not None and nt_file is not None:
                        spans = source.item_spans(at, None, own_gate is None)[0]
                        if not mode_excluded(spans, False):
                            dead_f, _, gate_f = source.item_gate(
                                at, False, own_gate is None, nt_file
                            )
                            if dead_f is not None:
                                rep_f = (
                                    dead_f
                                    if mode_excluded(spans, True)
                                    else max(dead_t, dead_f, key=lambda d: d[0])
                                )
                                for cf, cd, _, indep in mod_targets(
                                    source, at, name, chain, children, folder, False, gate_f
                                ):
                                    if indep:
                                        candidates.append((cf, cd, rep_f, False))
                    for cf, cd, rep, next_mode in candidates:
                        norm = posixpath.relpath(posixpath.join(home, cf), home)
                        pair = (norm, posixpath.relpath(posixpath.join(home, cd), home))
                        if rep is not None and norm in live_map:
                            for live_pair in live_map[norm]:
                                seen.add(live_pair)
                                queue.append((*live_pair, False))
                        elif pair not in seen:
                            seen.add(pair)
                            enqueue(file, source, rep, [(cf, cd)], next_mode)
            elif run_f_pair:
                base_f = nt_pair if nt_pair is not None else (nt_file or CONST_TRUE)
                dead_f, _, gate_f = source.item_gate(at, False, own_gate is None, base_f)
                if dead_f is None or disabled is not None or live_map:
                    for cf, cd, _, _ in mod_targets(
                        source, at, name, chain, children, folder, False, gate_f
                    ):
                        norm = posixpath.relpath(posixpath.join(home, cf), home)
                        pair = (norm, posixpath.relpath(posixpath.join(home, cd), home))
                        if dead_f is not None and norm in live_map:
                            for live_pair in live_map[norm]:
                                seen.add(live_pair)
                                queue.append((*live_pair, False))
                        elif pair not in seen:
                            seen.add(pair)
                            enqueue(file, source, dead_f, [(cf, cd)], False)
            for pair in pair_loads.get((file, children, at), set()) | file_loads.get(
                (file, at), set()
            ):
                if pair not in seen:
                    seen.add(pair)
                    queue.append((*pair, False))
        for head, path in source.includes if includes else ():
            child_file, child_dir = named_by_path(posixpath.join(folder, path))
            if not in_scope:
                dead = source.item_gate(head, None, own_gate is None)[0]
                if dead is not None and disabled is None:
                    continue
                enqueue(file, source, dead, [(child_file, child_dir)])
                continue
            live_map = item_loads.get((file, head), {})
            norm = posixpath.relpath(posixpath.join(home, child_file), home)
            run_t = can_test_file or (not can_test_file and nt_file is None and mode is True)
            run_f = nt_file is not None or (not can_test_file and nt_file is None and mode is False)
            if run_t and run_f:
                dead_t = source.item_gate(head, True, own_gate is None)[0]
                dead_f = source.item_gate(head, False, own_gate is None, nt_file or CONST_TRUE)[0]
                if dead_t is None:
                    queue.append((child_file, child_dir, True))
                if dead_f is None or norm in live_map:
                    for pair in live_map.get(norm, [(child_file, child_dir)]):
                        queue.append((*pair, False))
                elif dead_t is not None and disabled is not None:
                    spans = source.item_spans(head, None, own_gate is None)[0]
                    excl_t, excl_f = mode_excluded(spans, True), mode_excluded(spans, False)
                    rep = (
                        dead_t
                        if (excl_f and not excl_t)
                        else dead_f
                        if (excl_t and not excl_f)
                        else max(dead_t, dead_f, key=lambda d: d[0])
                    )
                    enqueue(file, source, rep, [(child_file, child_dir)], not excl_t)
            elif run_t:
                dead_t = source.item_gate(head, True, own_gate is None)[0]
                if dead_t is not None and norm in live_map:
                    for pair in live_map[norm]:
                        queue.append((*pair, False))
                elif dead_t is None or disabled is not None:
                    enqueue(file, source, dead_t, [(child_file, child_dir)], True)
            elif run_f:
                dead_f = source.item_gate(head, False, own_gate is None, nt_file or CONST_TRUE)[0]
                if dead_f is not None and norm in live_map:
                    for pair in live_map[norm]:
                        queue.append((*pair, False))
                elif dead_f is None or disabled is not None:
                    enqueue(file, source, dead_f, [(child_file, child_dir)], False)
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
    non_test = (
        non_test_reached(
            package,
            [target.path for target in targets if target.kind != "test"],
            sources,
        )
        if pointers
        else ({}, {}, {}, {}, {})
    )
    test_files_unit, test_pairs_unit = (
        test_reached(package, pointers, sources, includes=False) if pointers else (set(), set())
    )
    # The rule names a file by a pointer or a `mod` line; an `include!` names none.
    named = loaded(
        package,
        pointers,
        sources,
        includes=False,
        watch=unit_files,
        disabled=disabled,
        test_only=(None, test_files_unit, test_pairs_unit, *non_test),
    )
    faults += disabled_faults(label, disabled)
    for rel in sorted(unit_files):
        if rel == f"{UNIT}/main.rs":
            faults.append(f"{label}/{rel}: cargo reads this file as a test program of its own")
        elif rel not in named:
            faults.append(
                f"{label}/{rel}: no pointer under src and no module of a named file names it: "
                "its cases run nowhere"
            )
    return faults, (pointers, targets, non_test)


def check_test_files(package, label, sources, bound, unit_context=None):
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
    targets = unit_context[1] if unit_context is not None else targets_of(package)
    test_only = None
    if unit_context is not None:
        pointers, _, non_test = unit_context
        if pointers:
            unit_files_all = loaded(package, pointers, sources)
            test_files_all, test_pairs_all = test_reached(package, pointers, sources, includes=True)
            test_only = (unit_files_all, test_files_all, test_pairs_all, *non_test)
    disabled = set()
    built = loaded(
        package,
        [target.path for target in targets],
        sources,
        watch=test_files,
        disabled=disabled,
        test_only=test_only,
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
        unit_context = None
        if bound:
            moving = (package / UNIT / MOVING).is_file()
            found, unit_context = check_package(package, label, sources, moving)
            # Mid-move only takes faults away: where it takes none, nothing waits to move.
            if moving and found == check_package(package, label, sources)[0]:
                found.append(
                    f"{label}/{UNIT}/{MOVING}: nothing under src waits to move, "
                    "so the move is done: this file goes"
                )
            faults += found
        faults += check_test_files(package, label, sources, bound, unit_context)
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
