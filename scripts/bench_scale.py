#!/usr/bin/env python3
"""Count instructions per Criterion decision row at 8, 64 and 512 candidates via bench_gate.count_once.

Builds (or accepts prebuilt binaries for) the Grand Central Criterion engine targets, lists
every decision row at the requested pool sizes, counts each row with `bench_gate.count_once`
(valgrind's callgrind, no second counter), and prints per-candidate 512/64 scaling ratios
plus the largest ratio. With a base and a change, also prints per-operation counts; any base
row absent from the change always fails (exit 1) so missing data never passes.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bench_gate import (  # noqa: E402
    COUNT_TIMEOUT_S,
    LEVEL_COUNT,
    SIDE_DIRS,
    Gate,
    Gates,
    Row,
    copy_binary,
    count_once,
    differs_at,
    judge,
    round_sides,
    select_bench_executable,
)

DEFAULT_PACKAGE = "smg-grand-central"
DEFAULT_TARGETS = ("decision", "affinity", "power_of_two", "prefix_hash", "bucket")
DEFAULT_SIZES = (8, 64, 512)
TARGET_FILTERS = {
    "decision": r"^engine/decide/",
    "affinity": r"^policy_affinity/decide/",
    "power_of_two": r"^engine/(power_of_two|least_cost)/",
    "prefix_hash": r"^engine/prefix_hash/",
    "bucket": r"^engine/decide/bucket",
}


@dataclass(frozen=True)
class CountSummary:
    bench_id: str
    values: list[float]
    median: float
    spread: float | None


@dataclass(frozen=True)
class ScaleRow:
    family: str
    by_size: dict[int, CountSummary]
    ratio: float | None
    spread: float | None
    expected_ratio: bool = False


@dataclass(frozen=True)
class CompareRow:
    bench_id: str
    base: CountSummary | None
    pr: CountSummary | None
    row: Row
    spread: float | None

    @property
    def change(self) -> float | None:
        return self.row.change

    @property
    def separated(self) -> bool:
        return self.row.separated


def split_bench_id(bench_id: str) -> tuple[str, int] | None:
    """Split `<family>/<size>` when the trailing segment is a positive integer."""
    family, sep, tail = bench_id.rpartition("/")
    if not sep or not family or not tail.isdecimal():
        return None
    size = int(tail)
    return (family, size) if size > 0 else None


def filter_decide_ids(
    target: str, bench_ids: list[str], sizes: tuple[int, ...], extra_filter: str | None = None
) -> list[str]:
    """Select decision ids of `target` matching `sizes` and any caller regex."""
    target_re = re.compile(TARGET_FILTERS[target]) if target in TARGET_FILTERS else None
    extra_re = re.compile(extra_filter) if extra_filter else None
    wanted = set(sizes)
    selected: list[str] = []
    for bench_id in bench_ids:
        if target_re and target_re.search(bench_id) is None:
            continue
        if extra_re and extra_re.search(bench_id) is None:
            continue
        if wanted:
            parsed = split_bench_id(bench_id)
            if parsed is None or parsed[1] not in wanted:
                continue
        selected.append(bench_id)
    return selected


def list_bench_ids(binary: Path, cwd: Path) -> list[str]:
    """Return every Criterion benchmark id reported by `<binary> --bench --list`."""
    proc = subprocess.run(
        [str(binary), "--bench", "--list"], cwd=cwd, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"{binary} --list exited with {proc.returncode}: {detail}")
    return [
        line.removesuffix(": benchmark")
        for raw in proc.stdout.splitlines()
        if (line := raw.strip()).endswith(": benchmark")
    ]


def build_targets(
    checkout: Path,
    package: str,
    targets: list[str],
    offline: bool = False,
    profile: str | None = None,
) -> dict[str, Path]:
    """Build all requested Criterion targets in `checkout` once and map target -> binary."""
    cmd = ["cargo", "bench", "-p", package, "--locked", *(["--offline"] if offline else [])]
    if profile is not None:
        cmd.extend(["--profile", profile, "--config", f'profile.{profile}.inherits="bench"'])
    for target in targets:
        cmd.extend(["--bench", target])
    cmd.extend(["--no-run", "--message-format=json-render-diagnostics"])
    print("+", " ".join(cmd), f"(cwd={checkout})", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, cwd=checkout, stdout=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cargo bench exited with {proc.returncode} in {checkout}")
    messages = [
        json.loads(line)
        for raw in proc.stdout.splitlines()
        if (line := raw.strip()).startswith("{")
    ]
    return {target: Path(select_bench_executable(messages, target)) for target in targets}


def _validate_batches(bench_id: str, batches: object) -> list[int]:
    if not isinstance(batches, list) or len(batches) < 2:
        raise ValueError(f"{bench_id}: fewer than two batches ran (only the cold first iteration)")
    cleaned: list[int] = []
    for value in batches:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{bench_id}: batch count must be a positive integer, got {value!r}")
        cleaned.append(value)
    return cleaned


def batch_spread(runs: list[list[int]], prefix_len: int | None = None) -> float | None:
    """Worst relative spread at the last warm batch where any pair of repeats differs, checked
    over any shorter comparison prefix, the shared prefix, and full lengths."""
    if len(runs) < 2:
        return None
    ran = min(len(run) for run in runs)
    views = [[run[:ran] for run in runs], runs]
    if prefix_len is not None and prefix_len < ran:
        views.insert(0, [run[:prefix_len] for run in runs])
    worst = 0.0
    for among in views:
        for one, other in itertools.combinations(among, 2):
            n = differs_at(one, other)
            if n is None:
                continue
            at = [run[n] for run in among if n < len(run)]
            worst = max(worst, (max(at) - min(at)) / at[0])
    return worst


def summarize_batches(
    bench_id: str, runs: list[list[int]], batch_index: int | None = None
) -> CountSummary:
    """Convert raw `count_once` doubling-batch lists into instructions per decision."""
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"{bench_id}: no counts recorded")
    checked = [_validate_batches(bench_id, batches) for batches in runs]
    shortest = min(len(batches) for batches in checked)
    idx = shortest - 1 if batch_index is None else batch_index
    if idx < 1 or idx >= shortest:
        raise ValueError(f"{bench_id}: batch index {idx} out of range for {shortest} batches")
    iterations = 1 << idx
    values = [batches[idx] / iterations for batches in checked]
    return CountSummary(
        bench_id, values, statistics.median(values), batch_spread(checked, prefix_len=idx + 1)
    )


def _check_unique_plan_ids(plan: list[tuple[str, str, tuple[str, ...]]]) -> None:
    targets_by_id: dict[str, list[str]] = {}
    for target, bench_id, _ in plan:
        targets_by_id.setdefault(bench_id, []).append(target)
    dups = {bench_id: targets for bench_id, targets in targets_by_id.items() if len(targets) > 1}
    if dups:
        detail = ", ".join(f"{b} ({'+'.join(dups[b])})" for b in sorted(dups))
        raise RuntimeError(f"duplicate bench ids in count plan: {detail}")


def count_plan(
    binaries_by_side: dict[str, dict[str, Path]],
    plan: list[tuple[str, str, tuple[str, ...]]],
    repeats: int,
    work_root: Path,
    cwd: Path,
    cpu: int | None,
    timeout: float,
    counter=count_once,
) -> dict[str, dict[str, list[list[int]]]]:
    """Count each planned `(target, bench_id, sides)` `repeats` times via `bench_gate.count_once`."""
    _check_unique_plan_ids(plan)
    raw: dict[str, dict[str, list[list[int]]]] = {side: {} for side in binaries_by_side}
    gates = Gates()
    for idx, (target, bench_id, sides) in enumerate(plan, start=1):
        for side in sides:
            raw[side][bench_id] = []
        for rep in range(1, repeats + 1):
            for side in round_sides(rep) if len(sides) == 2 else sides:
                # Fixed-width segments keep work and binary path lengths equal across sides.
                work = work_root / SIDE_DIRS[side] / f"id-{idx:04d}" / f"r-{rep:03d}"
                result = counter(
                    binaries_by_side[side][target], work, cwd, gates, [], bench_id, cpu, timeout
                )
                try:
                    cleaned = _validate_batches(
                        f"{bench_id} ({side}, repeat {rep})", result.get("batches")
                    )
                except ValueError as err:
                    raise RuntimeError(str(err)) from None
                raw[side][bench_id].append(cleaned)
    return raw


def ratio_pair(sizes: tuple[int, ...]) -> tuple[int, int] | None:
    ordered = sorted(set(sizes))
    if 64 in ordered and 512 in ordered:
        return (64, 512)
    return (ordered[-2], ordered[-1]) if len(ordered) >= 2 else None


def _multi_size_families(bench_ids: Iterable[str]) -> set[str]:
    sizes_by_family: dict[str, set[int]] = {}
    for bench_id in bench_ids:
        parsed = split_bench_id(bench_id)
        if parsed is not None:
            sizes_by_family.setdefault(parsed[0], set()).add(parsed[1])
    return {family for family, found in sizes_by_family.items() if len(found) >= 2}


def build_scale_rows(
    raw_counts: dict[str, list[list[int]]],
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    base_counts: dict[str, list[list[int]]] | None = None,
    multi_size_families: set[str] | frozenset[str] = frozenset(),
) -> list[ScaleRow]:
    """Group sized counts by family and compute per-candidate 512/64 ratios and spreads."""
    if not sizes:
        return []
    grouped: dict[str, dict[int, CountSummary]] = {}
    for bench_id, runs in raw_counts.items():
        parsed = split_bench_id(bench_id)
        if parsed is not None:
            grouped.setdefault(parsed[0], {})[parsed[1]] = summarize_batches(bench_id, runs)
    pair = ratio_pair(sizes)
    base_sizes: dict[str, set[int]] = {}
    for bench_id in base_counts or ():
        parsed = split_bench_id(bench_id)
        if parsed is not None:
            base_sizes.setdefault(parsed[0], set()).add(parsed[1])
    rows: list[ScaleRow] = []
    for family in sorted(grouped):
        by_size = grouped[family]
        ratio = None
        if pair and pair[0] in by_size and pair[1] in by_size:
            small, large = pair
            if by_size[small].median > 0 and by_size[large].median > 0:
                ratio = (by_size[large].median / large) / (by_size[small].median / small)
        spreads = [s.spread for s in by_size.values() if s.spread is not None]
        expected = bool(
            pair
            and (
                family in multi_size_families
                or (pair[0] in base_sizes.get(family, ()) and pair[1] in base_sizes.get(family, ()))
            )
        )
        rows.append(ScaleRow(family, by_size, ratio, max(spreads) if spreads else None, expected))
    return rows


def build_single_rows(
    raw_counts: dict[str, list[list[int]]], sizes: tuple[int, ...] = DEFAULT_SIZES
) -> list[CountSummary]:
    """Summarize non-sized ids (or all ids in single-operation `--sizes ""` mode)."""
    return [
        summarize_batches(bench_id, raw_counts[bench_id])
        for bench_id in sorted(raw_counts)
        if not sizes or split_bench_id(bench_id) is None
    ]


def build_compare_rows(
    base_counts: dict[str, list[list[int]]], pr_counts: dict[str, list[list[int]]]
) -> list[CompareRow]:
    """Compare every bench id present on base or pr, reusing `bench_gate.Row`."""
    rows: list[CompareRow] = []
    for bench_id in sorted(set(base_counts) | set(pr_counts)):
        base_runs, pr_runs = base_counts.get(bench_id), pr_counts.get(bench_id)
        if base_runs is not None and pr_runs is not None:
            if not isinstance(base_runs, list) or not base_runs:
                raise ValueError(f"{bench_id}: no base counts recorded")
            if not isinstance(pr_runs, list) or not pr_runs:
                raise ValueError(f"{bench_id}: no pr counts recorded")
            base_checked = [_validate_batches(bench_id, b) for b in base_runs]
            pr_checked = [_validate_batches(bench_id, b) for b in pr_runs]
            common = min(len(b) for b in base_checked + pr_checked) - 1
            base = summarize_batches(bench_id, base_checked, batch_index=common)
            pr = summarize_batches(bench_id, pr_checked, batch_index=common)
            gate_row = Row(bench_id, base.values, pr.values, None)
        elif base_runs is not None:
            base, pr = summarize_batches(bench_id, base_runs), None
            gate_row = Row(bench_id, base.values, [], None)
        else:
            assert pr_runs is not None
            base, pr = None, summarize_batches(bench_id, pr_runs)
            gate_row = Row(bench_id, [], pr.values, None)
        spreads = [s.spread for s in (base, pr) if s is not None and s.spread is not None]
        rows.append(CompareRow(bench_id, base, pr, gate_row, max(spreads) if spreads else None))
    return rows


def _fmt(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _scale_line(metric: str, row: ScaleRow, sizes: tuple[int, ...]) -> str:
    fields = " ".join(
        f"at{s}={_fmt(row.by_size[s].median if s in row.by_size else None)}" for s in sizes
    )
    return (
        f"RESULT metric={metric} id={row.family} {fields} "
        f"ratio={_fmt(row.ratio, 4)} spread={_fmt(row.spread, 4)}"
    )


def format_report(
    scale_rows: list[ScaleRow],
    sizes: tuple[int, ...],
    compare_rows: list[CompareRow] | None = None,
    single_rows: list[CountSummary] | None = None,
) -> list[str]:
    lines: list[str] = []
    for row in compare_rows or ():
        if row.base is not None and row.pr is not None:
            pct = "-" if row.change is None else f"{row.change:+.2%}"
            lines.append(
                f"RESULT metric=instructions_per_decision id={row.bench_id} "
                f"main={row.base.median:.1f} change={row.pr.median:.1f} "
                f"pct={pct} spread={_fmt(row.spread, 4)}"
            )
        elif row.base is not None:
            lines.append(
                f"RESULT metric=instructions_per_decision id={row.bench_id} "
                f"main={row.base.median:.1f} change=- pct=- "
                f"spread={_fmt(row.spread, 4)} status=missing"
            )
        elif row.pr is not None:
            lines.append(
                f"RESULT metric=instructions_per_decision id={row.bench_id} "
                f"main=- change={row.pr.median:.1f} pct=- "
                f"spread={_fmt(row.spread, 4)} status=new"
            )
    if not compare_rows:
        for summary in single_rows or ():
            lines.append(
                f"RESULT metric=instructions_per_decision id={summary.bench_id} "
                f"value={summary.median:.1f} spread={_fmt(summary.spread, 4)}"
            )
    lines.extend(_scale_line("instructions_a_candidate", row, sizes) for row in scale_rows)
    with_ratio = [row for row in scale_rows if row.ratio is not None]
    if with_ratio:
        largest = max(with_ratio, key=lambda r: r.ratio if r.ratio is not None else -math.inf)
        lines.append(_scale_line("instructions_a_candidate_largest", largest, sizes))
    unsteady: set[str] = set()
    for row in compare_rows or ():
        for side in (row.base, row.pr):
            if side is not None and side.spread is not None and side.spread > LEVEL_COUNT:
                unsteady.add(side.bench_id)
    for row in scale_rows:
        for summary in row.by_size.values():
            if summary.spread is not None and summary.spread > LEVEL_COUNT:
                unsteady.add(summary.bench_id)
    for summary in single_rows or ():
        if summary.spread is not None and summary.spread > LEVEL_COUNT:
            unsteady.add(summary.bench_id)
    if unsteady:
        lines.append(
            f"UNSTEADY count={len(unsteady)} level={LEVEL_COUNT:.4f} "
            f"ids={','.join(sorted(unsteady))}"
        )
    return lines


def check_gates(
    scale_rows: list[ScaleRow],
    compare_rows: list[CompareRow],
    max_ratio: float | None,
    max_change: float | None,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
) -> list[str]:
    failures: list[str] = []
    pair = ratio_pair(sizes)
    if max_ratio is not None:
        if not any(r.ratio is not None for r in scale_rows):
            failures.append(
                f"FAIL metric=instructions_a_candidate id=* "
                f"reason=no_ratios_measured max_ratio={max_ratio:.4f}"
            )
        for r in scale_rows:
            if r.ratio is not None:
                if r.ratio > max_ratio:
                    failures.append(
                        f"FAIL metric=instructions_a_candidate id={r.family} "
                        f"ratio={r.ratio:.4f} max_ratio={max_ratio:.4f} spread={_fmt(r.spread, 4)}"
                    )
            elif len(r.by_size) >= 2 or r.expected_ratio:
                missing = ",".join(str(s) for s in (pair or ()) if s not in r.by_size)
                reason = f"missing_size missing={missing}" if missing else "unmeasured"
                failures.append(
                    f"FAIL metric=instructions_a_candidate id={r.family} "
                    f"reason={reason} max_ratio={max_ratio:.4f} spread={_fmt(r.spread, 4)}"
                )
    for r in compare_rows:
        if r.pr is None:
            failures.append(
                f"FAIL metric=instructions_per_decision id={r.bench_id} "
                f"reason=missing_on_pr main={_fmt(r.base.median if r.base else None)} "
                f"spread={_fmt(r.spread, 4)}"
            )
            continue
        if max_change is not None and r.base is not None:
            verdict = judge(Row(r.bench_id, r.row.base, r.row.pr, Gate(".*", max_change)))
            if verdict == "regression":
                pct = "inf" if r.change is None else f"{r.change:+.2%}"
                failures.append(
                    f"FAIL metric=instructions_per_decision id={r.bench_id} "
                    f"main={r.base.median:.1f} change={r.pr.median:.1f} "
                    f"pct={pct} max_change={max_change:+.2%} spread={_fmt(r.spread, 4)}"
                )
    if max_change is not None and not any(r.base is not None for r in compare_rows):
        failures.append(
            f"FAIL metric=instructions_per_decision id=* "
            f"reason=no_base_ids max_change={max_change:+.2%}"
        )
    return failures


def _validate_target_name(target: str) -> str:
    if (
        not target
        or target in {".", ".."}
        or "/" in target
        or "\\" in target
        or "\x00" in target
        or Path(target).name != target
    ):
        raise ValueError(f"target name must be a plain filename, got {target!r}")
    return target


def parse_targets(text: str) -> list[str]:
    targets = list(dict.fromkeys(part.strip() for part in text.split(",") if part.strip()))
    if not targets:
        raise ValueError("--targets must name at least one bench target")
    return [_validate_target_name(target) for target in targets]


def parse_sizes(text: str) -> tuple[int, ...]:
    if not text.strip():
        return ()
    sizes: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part.isdecimal() or int(part) <= 0:
            raise ValueError(f"size must be a positive integer, got {part!r}")
        sizes.append(int(part))
    return tuple(sizes)


def parse_bin_specs(specs: list[str]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for spec in specs:
        target, sep, raw_path = spec.partition("=")
        target = target.strip()
        if not sep or not target or not raw_path.strip():
            raise ValueError(f"binary spec must be TARGET=PATH, got {spec!r}")
        _validate_target_name(target)
        if target in mapping:
            raise ValueError(f"duplicate binary spec for target {target!r}")
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise ValueError(f"bench binary does not exist: {path}")
        mapping[target] = path
    return mapping


def load_json_payload(
    path: Path, default_sizes: tuple[int, ...]
) -> tuple[tuple[int, ...], dict[str, dict[str, list[list[int]]]], set[str]]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("counts"), dict):
        raise ValueError(f"{path}: expected JSON object with 'counts'")
    if "sizes" in payload:
        raw_sizes = payload["sizes"]
        if not isinstance(raw_sizes, list) or any(
            isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in raw_sizes
        ):
            raise ValueError(f"{path}: 'sizes' must be a list of positive integers")
        sizes = tuple(raw_sizes)
    else:
        sizes = default_sizes
    if "multi_size_families" in payload:
        raw_multi = payload["multi_size_families"]
        if not isinstance(raw_multi, list) or any(
            not isinstance(family, str) or not family for family in raw_multi
        ):
            raise ValueError(f"{path}: 'multi_size_families' must be a list of non-empty strings")
        multi_size = set(raw_multi)
    else:
        multi_size = set()
    counts = payload["counts"]
    unknown = set(counts) - {"base", "pr"}
    if unknown:
        raise ValueError(f"{path}: unknown count sides {sorted(unknown)}")
    if not isinstance(counts.get("pr"), dict):
        raise ValueError(f"{path}: missing 'pr' counts object")
    if "base" in counts and not isinstance(counts["base"], dict):
        raise ValueError(f"{path}: 'base' counts must be a JSON object")
    raw: dict[str, dict[str, list[list[int]]]] = {}
    for side in ("base", "pr"):
        if side not in counts:
            continue
        raw[side] = {}
        for bench_id, runs in counts[side].items():
            if not isinstance(bench_id, str) or not bench_id:
                raise ValueError(f"{path}: invalid bench id {bench_id!r}")
            if not isinstance(runs, list) or not runs:
                raise ValueError(f"{path}: {bench_id} ({side}) has no runs")
            raw[side][bench_id] = [_validate_batches(f"{bench_id} ({side})", b) for b in runs]
    return sizes, raw, multi_size


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--package", default=DEFAULT_PACKAGE)
    parser.add_argument(
        "--sizes",
        default=None,
        help="comma-separated pool sizes (default: 8,64,512; empty for single-op mode)",
    )
    parser.add_argument("--filter", help="optional regex narrowing listed bench ids")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--base",
        help="base checkout directory for main-vs-change counts (base rows missing on PR exit 1)",
    )
    parser.add_argument("--pr", help="change checkout directory (default: --cwd or current dir)")
    parser.add_argument("--bin", action="append", default=[], metavar="TARGET=PATH")
    parser.add_argument("--base-bin", action="append", default=[], metavar="TARGET=PATH")
    parser.add_argument("--pr-bin", action="append", default=[], metavar="TARGET=PATH")
    parser.add_argument("--cwd", help="working directory for bench binaries (default: current dir)")
    parser.add_argument("--work-dir", help="directory for callgrind logs and homes")
    parser.add_argument("--cpu", type=int, metavar="N")
    parser.add_argument("--timeout", type=float, default=COUNT_TIMEOUT_S)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--list", action="store_true", help="list matching bench ids and exit")
    parser.add_argument("--out-json", help="write raw count_once batches to this JSON file")
    parser.add_argument("--from-json", help="report from recorded raw count_once batches")
    parser.add_argument("--max-ratio", type=float, help="fail (exit 1) above this 512/64 ratio")
    parser.add_argument("--max-change", type=float, help="fail (exit 1) above this rise fraction")
    return parser.parse_args(argv)


def _stage(binaries: dict[str, Path], work_root: Path, side: str) -> dict[str, Path]:
    """Copy executables into equal-length `base/` and `head/` directories via `copy_binary`."""
    bin_dir = work_root / SIDE_DIRS[side] / "bin"
    return {
        target: copy_binary(path, bin_dir / _validate_target_name(target))
        for target, path in binaries.items()
    }


def _side_profile(side: str, checkout: Path) -> str:
    digest = hashlib.sha256(str(checkout).encode()).hexdigest()[:8]
    return f"scale-{SIDE_DIRS[side]}-{digest}"


def resolve_binaries(
    args: argparse.Namespace, cwd: Path, work_root: Path
) -> tuple[list[str], dict[str, dict[str, Path]]]:
    if bool(args.base_bin) != bool(args.pr_bin):
        raise ValueError("--base-bin and --pr-bin must be given together")
    if args.base and args.base_bin:
        raise ValueError("--base cannot be combined with --base-bin/--pr-bin")
    if args.pr and (args.bin or args.pr_bin):
        raise ValueError("--pr cannot be combined with --bin or --pr-bin")
    two_sided = bool(args.base or args.base_bin)
    if two_sided and args.bin:
        raise ValueError("--bin is for single-build mode; use --base-bin and --pr-bin")
    targets = parse_targets(args.targets)
    if two_sided:
        if args.base_bin:
            base_bins, pr_bins = parse_bin_specs(args.base_bin), parse_bin_specs(args.pr_bin)
            if set(base_bins) != set(pr_bins):
                raise ValueError("--base-bin and --pr-bin must name the same targets")
            return list(pr_bins), {
                "base": _stage(base_bins, work_root, "base"),
                "pr": _stage(pr_bins, work_root, "pr"),
            }
        base_dir = Path(args.base).resolve()
        pr_dir = Path(args.pr).resolve() if args.pr else cwd
        # Copy base out immediately in its own Cargo profile so shared CARGO_TARGET_DIR cannot clobber it.
        base_built = build_targets(
            base_dir, args.package, targets, args.offline, profile=_side_profile("base", base_dir)
        )
        base_staged = _stage(base_built, work_root, "base")
        pr_built = build_targets(
            pr_dir, args.package, targets, args.offline, profile=_side_profile("pr", pr_dir)
        )
        pr_staged = _stage(pr_built, work_root, "pr")
        return targets, {"base": base_staged, "pr": pr_staged}
    if args.bin:
        pr_bins = parse_bin_specs(args.bin)
        return list(pr_bins), {"pr": _stage(pr_bins, work_root, "pr")}
    pr_dir = Path(args.pr).resolve() if args.pr else cwd
    pr_built = build_targets(pr_dir, args.package, targets, args.offline)
    return targets, {"pr": _stage(pr_built, work_root, "pr")}


def run(args: argparse.Namespace, counter=count_once) -> int:
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be finite and above zero")
    if args.max_ratio is not None and (not math.isfinite(args.max_ratio) or args.max_ratio <= 0):
        raise ValueError("--max-ratio must be finite and above zero")
    if args.max_change is not None and (not math.isfinite(args.max_change) or args.max_change < 0):
        raise ValueError("--max-change must be finite and at least zero")
    extra_re = None
    if args.filter is not None:
        try:
            extra_re = re.compile(args.filter)
        except re.error as err:
            raise ValueError(f"--filter {args.filter!r} does not compile: {err}") from err

    explicit_sizes = parse_sizes(args.sizes) if args.sizes is not None else None
    if args.from_json:
        if any(
            (
                args.list,
                args.out_json,
                args.base,
                args.pr,
                args.bin,
                args.base_bin,
                args.pr_bin,
                args.work_dir,
                args.cpu is not None,
                args.offline,
            )
        ):
            raise ValueError("--from-json cannot be combined with live-run or --list flags")
        file_sizes, raw, saved_multi_size = load_json_payload(Path(args.from_json), DEFAULT_SIZES)
        sizes = explicit_sizes if explicit_sizes is not None else file_sizes
        if args.max_change is not None and "base" not in raw:
            raise ValueError("--max-change requires a base side in --from-json")
        if args.max_ratio is not None and ratio_pair(sizes) is None:
            raise ValueError("--max-ratio requires at least two pool sizes")
        multi_size_families = saved_multi_size.union(
            *(_multi_size_families(side_counts) for side_counts in raw.values())
        )
        if explicit_sizes:
            wanted = set(explicit_sizes)
            raw = {
                side: {
                    k: v
                    for k, v in side_counts.items()
                    if (parsed := split_bench_id(k)) is not None and parsed[1] in wanted
                }
                for side, side_counts in raw.items()
            }
        if extra_re is not None:
            raw = {
                side: {k: v for k, v in side_counts.items() if extra_re.search(k)}
                for side, side_counts in raw.items()
            }
        if not raw["pr"] and not raw.get("base"):
            raise RuntimeError("no matching bench ids found")
    else:
        sizes = DEFAULT_SIZES if explicit_sizes is None else explicit_sizes
        if args.max_ratio is not None and ratio_pair(sizes) is None:
            raise ValueError("--max-ratio requires at least two pool sizes")
        if args.max_change is not None and not (args.base or args.base_bin):
            raise ValueError("--max-change requires --base or --base-bin")
        cwd = Path(args.cwd).resolve() if args.cwd else Path.cwd()
        if args.cpu is not None and shutil.which("taskset") is None:
            raise RuntimeError("--cpu needs taskset on this host")
        if not args.list and counter is count_once and shutil.which("valgrind") is None:
            raise RuntimeError("valgrind is not on this host (required by bench_gate.count_once)")
        created_work_dir = not args.work_dir
        work_root = Path(
            args.work_dir if args.work_dir else tempfile.mkdtemp(prefix="bench-scale-")
        ).resolve()
        work_root.mkdir(parents=True, exist_ok=True)
        binaries_by_side: dict[str, dict[str, Path]] = {}
        keep_work_dir = False
        try:
            targets, binaries_by_side = resolve_binaries(args, cwd, work_root)
            plan: list[tuple[str, str, tuple[str, ...]]] = []
            unfiltered_ids_by_side: dict[str, list[str]] = {side: [] for side in binaries_by_side}
            for target in targets:
                target_listed = {
                    side: filter_decide_ids(target, list_bench_ids(bins[target], cwd), ())
                    for side, bins in binaries_by_side.items()
                }
                for side, side_ids in target_listed.items():
                    unfiltered_ids_by_side[side].extend(side_ids)
                listed = {
                    side: filter_decide_ids(target, side_ids, sizes, args.filter)
                    for side, side_ids in target_listed.items()
                }
                base_ids = listed.get("base", [])
                pr_ids = listed["pr"]
                base_set, pr_set = set(base_ids), set(pr_ids)
                for bench_id in pr_ids:
                    plan.append(
                        (target, bench_id, ("base", "pr") if bench_id in base_set else ("pr",))
                    )
                for bench_id in base_ids:
                    if bench_id not in pr_set:
                        plan.append((target, bench_id, ("base",)))
            if not plan:
                raise RuntimeError("no matching bench ids found")
            _check_unique_plan_ids(plan)
            multi_size_families = set().union(
                *(_multi_size_families(side_ids) for side_ids in unfiltered_ids_by_side.values())
            )
            if args.list:
                for target, bench_id, _ in plan:
                    print(f"{target} {bench_id}", flush=True)
                return 0
            try:
                raw = count_plan(
                    binaries_by_side,
                    plan,
                    args.repeats,
                    work_root,
                    cwd,
                    args.cpu,
                    args.timeout,
                    counter,
                )
            except Exception as err:
                if created_work_dir and any(work_root.rglob("*.log")):
                    keep_work_dir = True
                    raise RuntimeError(f"{err} (logs kept in {work_root})") from err
                raise
        finally:
            for bins in binaries_by_side.values():
                for copy in bins.values():
                    copy.unlink(missing_ok=True)
            if created_work_dir and not keep_work_dir:
                shutil.rmtree(work_root, ignore_errors=True)
        if args.out_json:
            retained_families = {
                parsed[0]
                for side_counts in raw.values()
                for bench_id in side_counts
                if (parsed := split_bench_id(bench_id)) is not None
            }
            payload: dict[str, object] = {"sizes": list(sizes), "counts": raw}
            saved_multi = sorted(multi_size_families & retained_families)
            if saved_multi:
                payload["multi_size_families"] = saved_multi
            out_path = Path(args.out_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")

    base_counts = raw.get("base")
    compare_rows = build_compare_rows(base_counts, raw["pr"]) if base_counts is not None else []
    scale_rows = build_scale_rows(raw["pr"], sizes, base_counts, multi_size_families)
    single_rows = build_single_rows(raw["pr"], sizes)
    for line in format_report(scale_rows, sizes, compare_rows, single_rows):
        print(line, flush=True)
    failures = check_gates(scale_rows, compare_rows, args.max_ratio, args.max_change, sizes)
    for line in failures:
        print(line, flush=True)
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    try:
        return run(parse_args(argv))
    except (RuntimeError, ValueError, TypeError, OSError) as err:
        print(f"bench_scale: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
