"""A layout change outside every decision's path moves no decision's count.

Set IN_PROCESS to the executable from a grand-central-perf build, with valgrind and nm on the path.
CELLS names cells in the place of every gated one, JOBS the counted runs at a time, and
LAYOUT_VIOLATIONS an optional path that records confirmed layout violations.
"""

import os
import re
import shutil
import statistics
import subprocess
import tempfile
import tomllib
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

PERF = Path(__file__).resolve().parents[1]
# `--planted N` makes N strings of 1 to N bytes where the run starts and where each caller
# starts: the strings a decision compares then lie at other places.
PLANTS = (0, 13, 64)
REPEATS = 2
# Two counts of one line agree within this many instructions where the cell is steady, and a
# compare that follows its operands' places moves a count by four or more.
STEADY, MOVED = 1, 2


def gated_cells():
    """The pull-request cells of `in_process` whose instruction count the gate judges."""
    table = tomllib.loads((PERF / "cells.toml").read_text())
    gates = tomllib.loads((PERF / "gates.toml").read_text())["gate"]
    counted = [gate["pattern"] for gate in gates if "valgrind_instructions" in gate["pattern"]]
    size = min(table["sizes"])
    named = set(filter(None, os.environ.get("CELLS", "").split(",")))
    found = set()
    for cell in table["cell"]:
        id_ = f"{cell['name']}/{size}/valgrind_instructions_per_decision"
        chosen = (
            cell["name"] in named if named else any(re.search(pattern, id_) for pattern in counted)
        )
        if chosen and cell["program"] == "in_process" and cell.get("set") != "nightly":
            found.add(cell["name"])
            yield cell, size, cell.get("counts", table["counts"])
    if named - found:
        raise AssertionError(f"CELLS: no in_process pull-request cell {sorted(named - found)}")


def moved_line(name, groups, decisions):
    """The failure line for a cell whose medians under plants differ past MOVED, or None."""
    middles = [statistics.median(group) for group in groups]
    if max(middles) - min(middles) > MOVED * decisions:
        shown = [round(middle / decisions, 1) for middle in middles]
        return f"{name}: {shown}"
    return None


def record_violation(message):
    """Append a confirmed layout violation to LAYOUT_VIOLATIONS when set."""
    path = os.environ.get("LAYOUT_VIOLATIONS")
    if path:
        with Path(path).open("a", encoding="utf-8") as out:
            out.write(f"{message}\n")


def instructions(line):
    """The instructions of one run of the bench, counted as a run of the harness counts them."""
    with tempfile.NamedTemporaryFile(suffix=".log") as log:
        counter = "valgrind --tool=cachegrind --cache-sim=no --cachegrind-out-file=/dev/null"
        command = [*counter.split(), f"--log-file={log.name}", os.environ["IN_PROCESS"], *line]
        environment = {**os.environ, "DEBUGINFOD_URLS": ""}
        run = subprocess.run(
            command, capture_output=True, text=True, env=environment, stdin=subprocess.DEVNULL
        )
        said = re.search(r"I\s+refs:\s+([\d,]+)", Path(log.name).read_text())
    if run.returncode != 0 or said is None:
        raise AssertionError(f"{' '.join(line)}: {run.stderr[-400:]}")
    return int(said.group(1).replace(",", ""))


class GatedCells(unittest.TestCase):
    def test_cells_rejects_unmatched_nightly_and_other_program_names(self):
        for bad in ("round_robin", "spec-apply", "served"):
            with self.subTest(name=bad), mock.patch.dict(os.environ, {"CELLS": bad}):
                with self.assertRaisesRegex(AssertionError, re.escape(bad)):
                    list(gated_cells())
        with mock.patch.dict(os.environ, {"CELLS": "round-robin"}):
            picked = [cell["name"] for cell, _, _ in gated_cells()]
        self.assertEqual(picked, ["round-robin"])

    def test_default_gated_cells_includes_both_text_cells_and_excludes_unsteady(self):
        env = {k: v for k, v in os.environ.items() if k != "CELLS"}
        with mock.patch.dict(os.environ, env, clear=True):
            picked = {cell["name"] for cell, _, _ in gated_cells()}
        self.assertIn("cache-aware-text", picked)
        self.assertIn("cache-aware-text-shared", picked)
        self.assertNotIn("eviction", picked)

    def test_moved_line_compares_unrounded_medians_and_rounds_the_message(self):
        decisions = 40_000
        self.assertEqual(
            moved_line("round-robin", [[19_960_000], [20_041_600]], decisions),
            "round-robin: [499.0, 501.0]",
        )
        self.assertIsNone(moved_line("round-robin", [[19_960_000], [20_040_000]], decisions))
        self.assertIsNone(
            moved_line(
                "round-robin",
                [[19_968_000, 19_968_000], [20_044_000, 20_052_000]],
                decisions,
            )
        )
        self.assertEqual(
            moved_line(
                "round-robin",
                [[19_968_000, 19_968_000], [20_044_000, 20_052_001]],
                decisions,
            ),
            "round-robin: [499.2, 501.2]",
        )


@unittest.skipUnless("IN_PROCESS" in os.environ, "requires the in_process benchmark")
class Layout(unittest.TestCase):
    def test_the_bench_defines_the_short_compare_of_its_own(self):
        run = subprocess.run(
            ["nm", "--defined-only", os.environ["IN_PROCESS"]],
            capture_output=True,
            text=True,
        )
        if run.returncode != 0:
            detail = (run.stderr.strip() or run.stdout.strip())[-400:]
            raise AssertionError(f"nm exited {run.returncode}: {detail}")
        defined = set(re.findall(r"(?m) T (\w+)$", run.stdout))
        if not defined:
            detail = "\n".join(s[-200:] for s in (run.stderr.strip(), run.stdout.strip()) if s)
            raise AssertionError(f"nm produced no defined text symbols: {detail}")
        missing = {"memcmp", "bcmp"} - defined
        if missing:
            record_violation(f"the bench links the library's: missing {sorted(missing)}")
        self.assertEqual(missing, set(), "the bench links the library's")

    @unittest.skipUnless(shutil.which("valgrind"), "requires valgrind")
    def test_strings_planted_outside_a_decisions_path_move_no_gated_count(self):
        cells = list(gated_cells())
        self.assertTrue(cells, "no gated in_process pull-request cell selected")
        lines = {}
        for cell, size, counts in cells:
            line = cell["args"].replace("{workers}", str(size))
            for plant in PLANTS:
                planted = f" --planted {plant}" if plant else ""
                for repeat in range(REPEATS):
                    for count in counts:
                        key = (cell["name"], plant, repeat, count)
                        lines[key] = (line.replace("{count}", str(count)) + planted).split()
        with ThreadPoolExecutor(int(os.environ.get("JOBS", os.cpu_count() or 1))) as pool:
            totals = dict(zip(lines, pool.map(instructions, lines.values())))
        steady, moved = [], []
        for cell, _, (short, long) in cells:
            name = cell["name"]
            decisions = long - short
            # Raw instruction differences under each plant, once a repeat: the long run less the short.
            groups = []
            for plant in PLANTS:
                keys = [(name, plant, repeat) for repeat in range(REPEATS)]
                groups.append([totals[*key, long] - totals[*key, short] for key in keys])
            if any(max(group) - min(group) > STEADY * decisions for group in groups):
                continue
            steady.append(name)
            line = moved_line(name, groups, decisions)
            if line is not None:
                moved.append(line)
        unread = sorted({cell["name"] for cell, _, _ in cells} - set(steady))
        print(f"\n{len(steady)} of {len(cells)} cells are steady and read; the others: {unread}")
        if moved:
            print(f"moved under plants {PLANTS}:\n" + "\n".join(moved))
        # A run that reads few cells shows nothing.
        self.assertGreaterEqual(2 * len(steady), len(cells))
        if moved:
            message = f"counts under plants {PLANTS} of:\n" + "\n".join(moved)
            record_violation(message)
            self.fail(message)


if __name__ == "__main__":
    violations = os.environ.get("LAYOUT_VIOLATIONS")
    if violations:
        Path(violations).unlink(missing_ok=True)
    unittest.main()
