"""Hold the lists of what Grand Central promises an operator against the tests that show each promise.

Each file under `crates/grand_central/tests/lists/` is tab-separated: a header
line, then one row a line, each under an id of its own.

- `fault-bounds.tsv`: `id says pages tests state`, the time bounds the pages
  state in numbers.
- `edge-cases.tsv`: `id says pages hand tests state`, the fleet's edge cases.
  `hand` is `no`, `yes` where the design asks a step, or `own-act` where the
  case is itself the operator's act, such as a step-down or a refused spec; an
  `own-act` row is counted in no total.
- `wrong-settings.tsv`: `id says pages outcome tests state`, what a wrong
  setting does: `refused` or `taken`.

`state` is `held` where the tests named would fail if the row were false,
numbers included, `part` where they hold some of it and `none` where no test
does. It comes last, so that no line ends in an empty field. `pages` names the
pages that state the row, from the repository's root. `tests` names each test
as `<where>:<name>`: `lib` for a test function under `crates/grand_central`,
`gw` for one under `model_gateway`, `e2e` for a cell under
`crates/gateway_e2e/cells` and `doc` for a case under
`crates/gateway_e2e/documents`, each by its folder from there. A cell counts
where it is the first folder on that path to hold `cell.yaml`, and a case
where it is `<group>/<case>` and holds `case.yaml`: there the end-to-end
harness finds them. Both lists are separated by spaces.

A fault is a page that is not there, a test that the source does not define, a
`none` row that names a test or another row that names none, a wrong word in a
fixed column, a missing or extra field, or an id stated twice. A test function
is a function that `#[test]` or a path that ends in `::test` marks, outside
comments, the insides of string and character literals and the input of a
`macro_rules!` or `stringify!`; a macro's output is not read.

Usage: check_stated_lists.py [--verdicts FILE] [ROOT]. ROOT is the repository's
folder, by default the one that holds this script's folder. Each fault is one
line on standard output, and the exit code is 1 where there is one. Without
a fault the script prints how many rows each list holds, and with `--verdicts`
it writes each row's verdict to FILE.
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

# Where a fault's reader finds the rule: this file, by its path in the repository.
RULE = "scripts/check_stated_lists.py"
LISTS_FOLDER = "crates/grand_central/tests/lists"
LIBRARY = "crates/grand_central"
GATEWAY = "model_gateway"
E2E = "crates/gateway_e2e"
# The columns that may be empty: a `none` row names no test, and a row may name no page.
FREE = {"pages", "tests"}
# The words a column takes, where it takes a fixed few.
WORDS = {
    "state": {"held", "part", "none"},
    "hand": {"no", "yes", "own-act"},
    "outcome": {"refused", "taken"},
}
# What may stand before `fn` and still leave a test function marked.
QUALIFIERS = ("async", "unsafe", "const", "pub")
# A macro whose input is not compiled where it stands: the rules of a
# `macro_rules!`, and what `stringify!` turns into a string.
QUOTING = re.compile(r"\b(?:macro_rules\s*!\s*(?:r#)?[A-Za-z_]\w*|stringify\s*!)\s*[({\[]")
BRACKET = re.compile(r"[()\[\]{}]")


class StatedList(NamedTuple):
    file: str
    columns: tuple


FAULT_BOUNDS = StatedList("fault-bounds.tsv", ("id", "says", "pages", "tests", "state"))
EDGE_CASES = StatedList("edge-cases.tsv", ("id", "says", "pages", "hand", "tests", "state"))
WRONG_SETTINGS = StatedList(
    "wrong-settings.tsv", ("id", "says", "pages", "outcome", "tests", "state")
)


class Row(NamedTuple):
    place: str
    fields: dict

    def field(self, column):
        """The row's field under `column`, empty where its list has no such column."""
        return self.fields.get(column, "")

    def named(self, column):
        return [word for word in self.field(column).split(" ") if word]

    def counted(self):
        return self.field("hand") != "own-act"

    def verdict(self):
        """Whether the row counts as held, or what keeps it from counting."""
        hand, state = self.field("hand"), self.field("state")
        if hand == "own-act":
            return "own act, not counted"
        if hand == "yes" and state == "held":
            return "held, with a hand"
        return state


def lines_of(text):
    """The lines of `text`: split at `\\n`, a `\\r` before it dropped, and no
    empty line after the last `\\n`."""
    *ended, last = text.split("\n")
    return [line.removesuffix("\r") for line in ended] + ([last] if last else [])


def rows_in(stated, shown, text):
    """The rows `text` states as `stated`, `shown` naming its file, and the place
    of the first line that does not read as one or states an id again."""
    lines = lines_of(text)
    header = "\t".join(stated.columns)
    if not lines or lines[0] != header:
        return [], f"{shown}:1: the header is not `{' '.join(stated.columns)}` separated by tabs"
    first_of_id = {}
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        place = f"{shown}:{number}"
        cells = line.split("\t")
        if len(cells) != len(stated.columns):
            return [], f"{place}: {len(cells)} fields where the header names {len(stated.columns)}"
        for column, field in zip(stated.columns, cells):
            takes = column not in WORDS or field in WORDS[column]
            if (not field and column not in FREE) or not takes:
                return [], f"{place}: `{column}` cannot be `{field}`"
        if cells[0] in first_of_id:
            return [], (
                f"{place}: row {cells[0]} is stated again; it first stands at {first_of_id[cells[0]]}"
            )
        first_of_id[cells[0]] = place
        rows.append(Row(place, dict(zip(stated.columns, cells))))
    return rows, None


def in_a_name(letter):
    return letter.isalnum() or letter == "_"


def block_comment(text, start):
    """The length of the block comment that starts at `start`, nested ones included."""
    depth = 0
    at = start
    while at < len(text):
        if text.startswith("/*", at):
            depth += 1
            at += 2
        elif text.startswith("*/", at):
            depth -= 1
            at += 2
            if depth == 0:
                return at - start
        else:
            at += 1
    return len(text) - start


def quoted(text, start):
    """The length of the string literal that starts at `start`."""
    at = start + 1
    while at < len(text):
        if text[at] == "\\":
            at += 2
        elif text[at] == '"':
            return at + 1 - start
        else:
            at += 1
    return len(text) - start


def raw_string(text, start):
    """The length of the raw string that starts at `start`, or 0 where a name
    such as `r#type` starts there instead."""
    at = start + 1
    while text.startswith("#", at):
        at += 1
    if not text.startswith('"', at):
        return 0
    end = '"' + "#" * (at - start - 1)
    found = text.find(end, at + 1)
    return len(text) - start if found < 0 else found + len(end) - start


def character(text, start):
    """The length of the character literal that starts at `start`, or 0 where
    a lifetime starts there instead."""
    if start + 1 >= len(text):
        return 0
    if text[start + 1] == "\\":
        close = text.find("'", start + 3)
        return 0 if close < 0 else close + 1 - start
    return 3 if text.startswith("'", start + 2) else 0


def code_of(text):
    """`text` with its comments, the insides of its string and character
    literals and each `QUOTING` macro blanked, so that a name quoted in any of
    them is not read as code."""
    code = []
    at = 0
    while at < len(text):
        letter = text[at]
        length = 0
        if text.startswith("//", at):
            end = text.find("\n", at)
            length = (len(text) if end < 0 else end) - at
        elif text.startswith("/*", at):
            length = block_comment(text, at)
        elif letter == '"':
            length = quoted(text, at)
        elif letter == "r" and last_word(code) in ("", "b", "c"):
            length = raw_string(text, at)
        elif letter == "'":
            length = character(text, at)
        if length == 0:
            code.append(letter)
            at += 1
        else:
            code.append(" ")
            at += length
    return without_quoting_macros("".join(code))


def without_quoting_macros(code):
    kept = []
    at = 0
    for found in QUOTING.finditer(code):
        if found.start() >= at:
            kept += [code[at : found.start()], " "]
            at = closing(code, found.end() - 1)
    return "".join(kept + [code[at:]])


def closing(code, at):
    """The place behind the bracket that closes the one at `at`."""
    depth = 0
    for found in BRACKET.finditer(code, at):
        depth += 1 if found.group() in "([{" else -1
        if depth == 0:
            return found.end()
    return len(code)


def last_word(code):
    """The run of name letters that ends `code`."""
    start = len(code)
    while start > 0 and in_a_name(code[start - 1]):
        start -= 1
    return "".join(code[start:])


def attribute_start(code, end):
    """Where the `#` stands of the `#[` whose `]` ends just before `end`."""
    depth = 1
    for at in range(end - 1, -1, -1):
        depth += {"]": 1, "[": -1}.get(code[at], 0)
        if depth == 0:
            return at - 1 if at > 0 and code[at - 1] == "#" else None
    return None


def marked_a_test(code, end):
    """Whether the attributes that end at `end` mark the function after them a test."""
    while True:
        while end > 0 and code[end - 1].isspace():
            end -= 1
        if end > 0 and code[end - 1] == "]":
            open_at = attribute_start(code, end - 1)
            if open_at is None:
                return False
            path = code[open_at + 2 : end - 1]
            for stop in "(=":
                path = path.split(stop)[0]
            path = path.strip()
            if path == "test" or path.endswith("::test"):
                return True
            end = open_at
            continue
        word = next(
            (
                word
                for word in QUALIFIERS
                if code.endswith(word, 0, end)
                and not (end > len(word) and in_a_name(code[end - len(word) - 1]))
            ),
            None,
        )
        if word is None:
            return False
        end -= len(word)


def tests_in(code):
    """The names of the functions of `code` that an attribute such as `#[test]`
    or `#[tokio::test]` marks."""
    names = []
    at = code.find("fn ")
    while at >= 0:
        if (at == 0 or not in_a_name(code[at - 1])) and marked_a_test(code, at):
            rest = code[at + 3 :].lstrip()
            name = ""
            for letter in rest:
                if not in_a_name(letter):
                    break
                name += letter
            if name:
                names.append(name)
        at = code.find("fn ", at + 3)
    return names


def tests_under(folder):
    """The names of the test functions in the Rust files under `folder`, or the
    path that could not be read and why."""
    names = set()

    def unread(error):
        raise error

    for where, _, files in os.walk(folder, onerror=unread, followlinks=True):
        for file in files:
            if file.endswith(".rs") and file != ".rs":
                path = Path(where, file)
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError as error:
                    raise OSError(f"{path}: {error}") from error
                names.update(tests_in(code_of(text)))
    return names


class Sources:
    """The test functions of the library's tree and of the gateway's."""

    def __init__(self, root):
        self.root = root
        self.library = tests_under(root / LIBRARY)
        self.gateway = tests_under(root / GATEWAY)

    def has(self, test):
        """Whether the test named `<where>:<name>` exists, or None where the
        name does not read so."""
        place, _, name = test.partition(":")
        if not name:
            return None
        if place == "lib":
            return name in self.library
        if place == "gw":
            return name in self.gateway
        if place not in ("e2e", "doc"):
            return None
        folders = name.split("/")
        if any(folder in ("", ".", "..") for folder in folders):
            return False
        if place == "doc":
            documents = self.root / E2E / "documents"
            return len(folders) == 2 and (documents / name / "case.yaml").is_file()
        cells = self.root / E2E / "cells"
        above = (cells.joinpath(*folders[:end]) for end in range(len(folders)))
        return (cells / name / "cell.yaml").is_file() and not any(
            os.path.lexists(folder / "cell.yaml") for folder in above
        )


def faults_of(row, file, sources):
    """What a row claims that the source does not hold."""
    place, id_ = row.place, row.field("id")
    faults = []
    for page in row.named("pages"):
        if not (sources.root / page).is_file():
            faults.append(f"{place}: row {id_} names the page {page}, which is not there")
    state = row.field("state")
    if (state == "none") != (not row.named("tests")):
        faults.append(
            f"{place}: row {id_} is `{state}`; a `none` row names no test and any other names one"
        )
    for test in row.named("tests"):
        found = sources.has(test)
        if found is None:
            faults.append(
                f"{place}: row {id_} names {test}, which is not `<where>:<name>` with `lib`, "
                "`gw`, `e2e` or `doc`"
            )
        elif not found:
            faults.append(
                f"{place}: row {id_} names {test}, which the source does not define: rename it "
                f"in `{LISTS_FOLDER}/{file}`, or drop it and mark the row `part` or `none`"
            )
    return faults


class Reading(NamedTuple):
    """What a list's rows show: the faults found, each row's verdict, and how
    many rows are held of those counted."""

    faults: list
    verdicts: str
    held: int
    counted: int


def read(root, stated, sources):
    shown = f"{LISTS_FOLDER}/{stated.file}"
    try:
        text = (root / shown).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return Reading([f"{shown}: {error}"], "", 0, 0)
    rows, fault = rows_in(stated, shown, text)
    if fault:
        return Reading([fault], "", 0, 0)
    return Reading(
        [fault for row in rows for fault in faults_of(row, stated.file, sources)],
        "".join(f"{stated.file}\t{row.field('id')}\t{row.verdict()}\n" for row in rows),
        sum(row.verdict() == "held" for row in rows),
        sum(row.counted() for row in rows),
    )


def check(root):
    """The three readings of the repository at `root`, or the one fault that
    keeps its source from being read."""
    try:
        sources = Sources(root)
    except OSError as error:
        return None, [f"{error}"]
    readings = [
        read(root, stated, sources) for stated in (FAULT_BOUNDS, EDGE_CASES, WRONG_SETTINGS)
    ]
    return readings, [fault for reading in readings for fault in reading.faults]


def path_argument(text):
    """A path argument; an empty one would read as the current folder."""
    if not text:
        raise argparse.ArgumentTypeError("a path may not be empty")
    return Path(text)


def main(arguments):
    parser = argparse.ArgumentParser(
        description="Hold Grand Central's stated lists against the tests they name."
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=path_argument,
        default=Path(__file__).resolve().parents[1],
        help="the repository's folder",
    )
    parser.add_argument(
        "--verdicts", type=path_argument, metavar="FILE", help="where to write each row's verdict"
    )
    options = parser.parse_args(arguments)
    readings, faults = check(options.root.resolve())
    for fault in faults:
        print(fault)
    if faults:
        count = "1 fault" if len(faults) == 1 else f"{len(faults)} faults"
        print(f"{count} of the stated lists: the rule stands at the head of {RULE}")
        return 1
    bounds, edge_cases, settings = readings
    if options.verdicts:
        options.verdicts.write_text("".join(reading.verdicts for reading in readings))
    print(f"bounds held: {bounds.held} of {bounds.counted}")
    print(f"edge cases held with no hand: {edge_cases.held} of {edge_cases.counted}")
    print(f"wrong settings held: {settings.held} of {settings.counted}")
    for metric, value in (
        ("gc_fault_bounds_held", bounds.held),
        ("gc_fleet_edge_cases_held", edge_cases.held),
        ("gc_fleet_edge_cases_counted", edge_cases.counted),
        ("gc_wrong_settings_held", settings.held),
    ):
        print(f"RESULT metric={metric} value={value} unit=rows spread=0")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
