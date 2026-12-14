#!/usr/bin/env python3
"""Instruction counts of the tokenizer's operations: a checkout alone, or against main.

A row is one criterion id of a bench target of this crate that runs bare, on a vocabulary built
in code. Each row is counted by the bench gate's own counter (`count_once` in
scripts/bench_gate.py): the bench in the harness's profile mode under valgrind's callgrind, one
count after each batch of 1, 2, 4, ... iterations. From those counts a row reads two numbers:

- first: the first batch, one call in a new process, with the harness's own first calls;
- warm: one call among many, the difference of two batches over the difference of their
  iterations, at the deepest batch every count of the row reached.

A count does not move with the machine's load, but it is not always the same in every process:
the first encode of the row of 10 KB read 434,305, 434,367 or 434,378 instructions in six
processes of one executable, its warm encode 171,043 in all six. Each side therefore counts
every row several times (--counts), and a side's spread is the range of its counts.

    python3 crates/tokenizer/benches/count/run.py [--main <checkout of main>] [--counts N]
                                                  [--out DIR] [--core N] [--offline]

Without --main the checkout is counted alone. With --main both checkouts are built with the
bench job's flags and counted in turned order, and a row fails, exit 1, when every count here
is above every count of main and the medians differ by more than either side's spread. A row
whose two executables are the same bytes, or load the same image (the gate's `image_of`), reads
`identical` and does not fail: no change of code reached it. The rows' bench files build their
workloads, so main's checkout must hold them as this one does; where one differs, the run names
it and builds nothing. Exit 2 is a usage or build error, such a bench file, another run that
holds the --out folder, or a row that no count could read, which leaves the change unjudged.
The table and its RESULT lines go to stdout; the build logs, the count logs and results.json
go under --out.

Each checkout builds into a profile of its own, `count-` and a digest of its path, that inherits
the bench profile: cargo knows a crate of a workspace by its place inside it, so in one target
directory the build of a second checkout of the same tree passes for fresh and serves the
first's code.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from bench_gate import (
    COUNT_TIMEOUT_S,
    Gates,
    count_once,
    image_of,
    select_bench_executable,
    sha256_of,
)

REPO = Path(__file__).resolve().parents[4]

# One bench target and one id a row. A row runs bare: its vocabulary and text are built in code.
ROWS = [
    ("encode_blocks", "encode_blocks/long_words"),
    ("incremental_decode", "incremental_decode/synthetic/full_decode_once"),
    ("incremental_decode", "incremental_decode/synthetic/sequence_append_token"),
]
# The bench files of the rows' targets, which build the rows' vocabularies and texts: a row
# counted on two checkouts that differ here counts two workloads under one id.
SOURCES = sorted({f"crates/tokenizer/benches/{target}.rs" for target, _ in ROWS})
# The bench job's flags (.github/workflows/benchmark-tokenizer.yml), so a count reads the code
# the gate times.
RUSTFLAGS = "-C llvm-args=-enable-machine-outliner=never -C llvm-args=-align-all-functions=6"
# The on-disk names of the two sides, of one length: the length of a path the process holds
# moves what it allocates after it, and a count can follow that (scripts/bench_gate.py).
SIDES = {"main": "main", "here": "head"}


def build(checkout: Path, out: Path, offline: bool) -> dict[str, Path]:
    """The rows' bench executables of one checkout, built in its own profile with the bench
    job's flags and copied under `out`."""
    profile = "count-" + hashlib.sha256(str(checkout).encode()).hexdigest()[:8]
    targets = sorted({target for target, _ in ROWS})
    cargo = ["cargo", "bench", "-p", "llm-tokenizer", "--no-run", "--profile", profile]
    cargo += ["--config", f'profile.{profile}.inherits="bench"']
    cargo += [arg for target in targets for arg in ("--bench", target)]
    cargo += ["--message-format=json-render-diagnostics", *(["--offline"] if offline else [])]
    out.mkdir(parents=True, exist_ok=True)
    log = out / "build.log"
    with log.open("w") as handle:
        handle.write(f"+ cd {checkout} && RUSTFLAGS='{RUSTFLAGS}' {' '.join(cargo)}\n")
        handle.flush()
        proc = subprocess.run(
            cargo,
            cwd=checkout,
            env=dict(os.environ, RUSTFLAGS=RUSTFLAGS),
            stdout=subprocess.PIPE,
            stderr=handle,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"cargo exited with {proc.returncode} in {checkout}; see {log}")
    messages = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    executables = {}
    for target in targets:
        copy = out / target
        shutil.copy2(select_bench_executable(messages, target), copy)
        executables[target] = copy
    return executables


def same_code(executables: dict[str, dict[str, Path]], target: str) -> bool:
    """Whether the two sides' executables of a target are the same bytes or load the same image
    (`image_of`): then no change of code reached its rows."""
    main, here = executables["main"][target], executables["here"][target]
    if sha256_of(main) == sha256_of(here):
        return True
    image = image_of(main)
    return image is not None and image == image_of(here)


def count_rows(
    executables: dict[str, dict[str, Path]], out: Path, counts: int, core: int | None
) -> dict[str, dict]:
    """Every row `counts` times on each side's executable, the sides in turned order: the
    batches' counts of each count, by row and side. A row that a count cannot read keeps the
    reason (callgrind can fail to name an executable, and then no batch is dumped) and the
    rows after it are counted."""
    read: dict[str, dict] = {}
    for n, (target, row) in enumerate(ROWS, start=1):
        sides: dict[str, list[list[int]]] = {side: [] for side in executables}
        read[row] = {"counts": sides}
        for turn in range(1, counts + 1):
            order = list(executables) if turn % 2 else list(reversed(executables))
            for side in order:
                try:
                    batches = count_once(
                        executables[side][target],
                        out / SIDES[side] / f"count-{n}-{turn}",
                        REPO / "crates" / "tokenizer",
                        Gates(),
                        [],
                        row,
                        core,
                        COUNT_TIMEOUT_S,
                    )["batches"]
                except (RuntimeError, OSError) as err:
                    read[row]["error"] = f"{side}: {err}"
                    print(f"[{side}] {row}: count {turn} not read, {err}", flush=True)
                    break
                sides[side].append(batches)
                print(f"[{side}] {row}: count {turn}, {len(batches)} batches", flush=True)
            if "error" in read[row]:
                break
    return read


def calls(row: str, sides: dict[str, list[list[int]]]) -> dict[str, dict[str, list[float]]]:
    """Each side's first and warm numbers, one a count; the warm one at the deepest batch every
    count of the row reached (batch k ran 2^k iterations)."""
    deepest = min(len(batches) for counts in sides.values() for batches in counts) - 1
    if deepest < 2:
        raise RuntimeError(
            f"{row}: a count ran {deepest + 1} batches, and a warm call needs three; "
            "a row this slow under callgrind needs a shorter operation"
        )
    span = 2 ** (deepest - 1)
    return {
        side: {
            "first": [float(batches[0]) for batches in counts],
            "warm": [(batches[deepest] - batches[deepest - 1]) / span for batches in counts],
        }
        for side, counts in sides.items()
    }


def fmt(value: float) -> str:
    return f"{value:,.0f}" if value == int(value) else f"{value:,.1f}"


def exact(value: float) -> str:
    """A number of a RESULT line: whole, or with every digit it takes to read back the same."""
    return f"{value:.0f}" if value == int(value) else repr(value)


def report(read: dict[str, dict]) -> tuple[int, int]:
    """The table, then its RESULT lines; the rows above main and the rows not counted."""
    against = any("main" in entry["counts"] for entry in read.values())
    head = f"{'row':<52} {'call':<5} " + (f"{'main':>12} " if against else "")
    table = [head + f"{'here':>12} " + (f"{'change':>10} " if against else "") + f"{'spread':>8}"]
    results = []
    above = set()
    missed = set()
    for row, entry in read.items():
        try:
            if "error" in entry:
                raise RuntimeError(entry["error"])
            numbers = calls(row, entry["counts"])
        except RuntimeError as err:
            missed.add(row)
            table.append(f"{row:<52} not counted: {err}")
            results.append(f"RESULT metric=instructions row={row} verdict=not_counted")
            continue
        for call in ("first", "warm"):
            values = {side: numbers[side][call] for side in numbers}
            median = {side: statistics.median(counts) for side, counts in values.items()}
            spread = max(max(counts) - min(counts) for counts in values.values())
            line = f"{row:<52} {call:<5} "
            said = f"RESULT metric=instructions unit=instructions_a_call row={row} call={call} "
            if not against:
                table.append(line + f"{fmt(median['here']):>12} {fmt(spread):>8}")
                results.append(said + f"value={exact(median['here'])} spread={exact(spread)}")
                continue
            change = median["here"] - median["main"]
            percent = 100.0 * change / median["main"]
            # Above main only where no count of main reaches the lowest count here and the
            # medians stand further apart than either side's spread: one process that drew a
            # dearer call cannot fail a row, and two builds of one source once stood apart by
            # half an instruction on the streamed row, inside its spread of 41. Two executables
            # of one image run the same code, and their counts differ by the process alone.
            verdict = "ok"
            if entry.get("identical"):
                verdict = "identical"
            elif min(values["here"]) > max(values["main"]) and change > spread:
                verdict = "above_main"
                above.add(row)
            table.append(
                line + f"{fmt(median['main']):>12} {fmt(median['here']):>12} "
                f"{percent:>+8.3f} % {fmt(spread):>8}  {verdict}"
            )
            results.append(
                said + f"main={exact(median['main'])} here={exact(median['here'])} "
                f"percent={percent:+.3f} spread={exact(spread)} verdict={verdict}"
            )
    print("\n".join(table))
    print("\n".join(results))
    return len(above), len(missed)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--main", type=Path, help="a checkout of main to count against")
    parser.add_argument("--counts", type=int, default=5, help="counts a row on each side")
    parser.add_argument("--out", type=Path, help="logs and results.json (default: under target)")
    parser.add_argument("--core", type=int, help="pin every count to this core")
    parser.add_argument("--offline", action="store_true", help="build with cargo --offline")
    args = parser.parse_args(argv)
    if args.counts < 2:
        print("run: --counts must be at least 2: a side's spread needs two", file=sys.stderr)
        return 2
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target"))
    out = (args.out or target_dir / "instruction-count").resolve()
    checkouts = {"here": REPO}
    if args.main is not None:
        if not (args.main / "crates" / "tokenizer" / "Cargo.toml").is_file():
            print(f"run: --main {args.main} is not a checkout of SMG", file=sys.stderr)
            return 2
        if args.main.resolve() == REPO:
            print("run: --main names this checkout; give a checkout of main", file=sys.stderr)
            return 2
        checkouts = {"main": args.main.resolve(), "here": REPO}
        try:
            differ = [
                source
                for source in SOURCES
                if (args.main / source).read_bytes() != (REPO / source).read_bytes()
            ]
        except OSError as err:
            print(f"run: a bench file cannot be compared: {err}", file=sys.stderr)
            return 2
        if differ:
            print(
                f"run: main's checkout holds other bench files ({', '.join(differ)}), and a "
                "row would count two workloads under one id",
                file=sys.stderr,
            )
            return 2
    if shutil.which("valgrind") is None:
        print("run: valgrind is not on this host; its callgrind counts the rows", file=sys.stderr)
        return 2
    # With a server named, valgrind asks it for the system libraries' debug information; a count
    # reads the bench executable's own symbols and needs none of it, nor the network.
    os.environ.pop("DEBUGINFOD_URLS", None)
    # Either of these hands incremental_decode a vocabulary to load, and its rows then bear that
    # vocabulary's name: a row here runs bare, on the vocabulary built in code.
    os.environ.pop("SMG_BENCH_TOKENIZER_DIR", None)
    os.environ.pop("SMG_BENCH_TOKENIZER_JSON", None)
    try:
        # The run holds its folder until it exits: it copies the executables there and counts
        # them from there, and a second run in the folder would copy its own over them.
        out.mkdir(parents=True, exist_ok=True)
        held = os.open(out / "lock", os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"run: another run holds {out}; give --out a folder of its own", file=sys.stderr)
            return 2
        executables = {
            side: build(checkout, out / SIDES[side], args.offline)
            for side, checkout in checkouts.items()
        }
        read = count_rows(executables, out, args.counts, args.core)
        if "main" in executables:
            for target, row in ROWS:
                read[row]["identical"] = same_code(executables, target)
        (out / "results.json").write_text(json.dumps(read, indent=1) + "\n")
        above, missed = report(read)
    except (RuntimeError, ValueError, OSError) as err:
        print(f"run: {err}", file=sys.stderr)
        return 2
    print(f"RESULT metric=rows_above_main value={above} unit=rows not_counted={missed}")
    print(f"logs: {out}")
    # A row above main fails the change; a row not counted leaves it unjudged.
    return 1 if above else 2 if missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
