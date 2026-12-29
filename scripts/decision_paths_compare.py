#!/usr/bin/env python3
"""Compare Grand Central against classic policies across `decision_paths` cells.

Builds `decision_paths` once (or takes `--bin`), runs each cell interleaved on both
paths as two-length diffs, and prints `RESULT` lines plus the worst ratio. With
`--max-ratio BAR`, a cell fails (exit 1) when `ratio > BAR` and either every
right-side repeat exceeds `BAR * max(left)` or `(ratio - BAR) / BAR > spread`;
overlapped exceedances inside spread report `verdict=suspect`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_gate  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROUTES, SIZES, KINDS = ("grpc", "http"), (8, 16, 64, 256, 512), ("single", "pair", "encode")
POLICIES = tuple(
    "random round_robin passthrough cache_aware power_of_two "
    "least_load bucket manual consistent_hashing prefix_hash".split()
)
COUNTERS = ("auto", "perf", "valgrind", "jemalloc", "alloc-bytes")
OWNED_FLAGS = frozenset(
    "--path --route --policy --workers --callers --decisions --reports --pair --encode --no-drop".split()
)
JEMALLOC_CONF = "stats_print:true,stats_print_opts:axe"
JEMALLOC_MARKERS = ("___ Begin jemalloc statistics ___", "--- End jemalloc statistics ---")
VALGRIND_RE = re.compile(r"(?:==\d+==\s*)?I\s+refs:\s*([0-9,]+)")
METRICS = {
    "perf": "instructions_beside_classic",
    "valgrind": "instructions_beside_classic",
    "jemalloc": "alloc_calls_beside_classic",
    "alloc-bytes": "alloc_bytes_beside_classic",
}
JEMALLOC_ZERO_EPS, ALLOC_BYTES_ZERO_EPS = 0.005, 0.05
ZERO_FLOORS = {"jemalloc": JEMALLOC_ZERO_EPS, "alloc-bytes": ALLOC_BYTES_ZERO_EPS}
RATIO_EQ_REL_TOL = 1e-12


@dataclass(frozen=True)
class CellSpec:
    route: str
    policy: str
    workers: int
    reports: bool
    kind: str = "single"

    @property
    def cell_id(self) -> str:
        base = f"{self.route}/{self.policy}/{self.workers}/{'reports' if self.reports else 'no-reports'}"
        return base if self.kind == "single" else f"{base}/{self.kind}"

    def bench_args(self, path: str, decisions: int, no_drop: bool, extra: list[str]) -> list[str]:
        rep = "true" if self.reports else "false"
        args = (
            f"--path {path} --route {self.route} --policy {self.policy} "
            f"--workers {self.workers} --callers 1 --decisions {decisions} --reports {rep}"
        ).split()
        if self.kind in ("pair", "encode"):
            args.extend((f"--{self.kind}", "true"))
        return [*args, *(["--no-drop", "true"] if no_drop else []), *extra]


@dataclass(frozen=True)
class RunConfig:
    binary: Path
    counter: str
    timeout: float = 300.0
    no_drop: bool = True
    extra: tuple[str, ...] = ()


@dataclass
class CellResult:
    cell_id: str
    side_a: list[float]
    side_b: list[float]
    median_a: float
    median_b: float
    ratio: float
    spread: float
    context: dict[str, list[float]]


def build_cells(
    routes: list[str], policies: list[str], sizes: list[int], reports: list[bool], kinds: list[str]
) -> list[CellSpec]:
    cells = [
        CellSpec(r, p, w, rep, k)
        for k in kinds
        for r in routes
        if not (k == "encode" and r != "grpc")
        for p in policies
        for w in sizes
        for rep in reports
    ]
    if not cells:
        raise ValueError("selected matrix has no valid cells (encode requires route grpc)")
    return cells


def parse_perf_instructions(text: str) -> float | None:
    vals: list[float] = []
    for line in text.splitlines():
        fields = line.split(",")
        if not line.startswith("#") and len(fields) >= 3 and "instructions" in fields[2]:
            with contextlib.suppress(ValueError):
                if math.isfinite(val := float(fields[0])):
                    vals.append(val)
    return sum(vals) if vals else None


def parse_valgrind_instructions(text: str) -> float | None:
    for line in text.splitlines():
        if match := VALGRIND_RE.search(line):
            return float(int(match.group(1).replace(",", "")))
    return None


def parse_jemalloc_requests(text: str) -> int | None:
    begin, end = JEMALLOC_MARKERS
    if begin not in text or end not in (body := text.rsplit(begin, 1)[1]):
        return None
    lines = iter(body.split(end, 1)[0].splitlines())
    hdr = next((c for line in lines if (c := line.split()) and c[0] == "allocated"), None)
    if hdr is None or "nrequests" not in hdr:
        return None
    ri, found = hdr.index("nrequests") + 1, {}
    for line in lines:
        if not (cells := line.split()):
            continue
        if cells[0] == "bins:":
            break
        if cells[0] in ("small:", "large:", "total:") and cells[0] not in found:
            if len(cells) <= ri or not cells[ri].isdigit():
                return None
            found[cells[0]] = int(cells[ri])
    if len(found) != 3 or found["small:"] + found["large:"] != found["total:"]:
        return None
    return found["total:"]


def per_decision(counter: str, short_n: int, long_n: int, short_v: float, long_v: float) -> float:
    if (more := long_n - short_n) <= 0:
        raise ValueError(f"long count ({long_n}) must exceed short count ({short_n})")
    if not (math.isfinite(short_v) and math.isfinite(long_v)):
        raise RuntimeError(f"non-finite {counter} reading ({short_v}, {long_v})")
    delta = (long_v - short_v) / more
    if counter in ("perf", "valgrind"):
        if short_v <= 0.0 or long_v <= 0.0:
            raise RuntimeError(f"non-positive {counter} instruction total ({short_v}, {long_v})")
        if not math.isfinite(delta) or delta <= 0.0:
            raise RuntimeError(f"non-positive instruction delta ({delta:.2f}/decision)")
        return delta
    if counter == "alloc-bytes":
        if (
            short_v < 0.0
            or long_v < 0.0
            or not math.isfinite(delta)
            or delta <= -ALLOC_BYTES_ZERO_EPS
        ):
            raise RuntimeError(f"invalid alloc-bytes delta ({delta:.2f} B/decision)")
        return max(0.0, delta)
    if counter == "jemalloc":
        if short_v < 0.0 or long_v < 0.0 or not math.isfinite(delta) or delta <= -JEMALLOC_ZERO_EPS:
            raise RuntimeError(f"negative jemalloc delta ({delta:.4f} calls/decision)")
        return max(0.0, delta)
    raise ValueError(f"unknown counter {counter!r}")


def apply_noise_floor(
    counter: str, side_a: list[float], side_b: list[float]
) -> tuple[list[float], list[float]]:
    floor = ZERO_FLOORS.get(counter, 0.0)
    if floor > 0.0 and side_a and side_b and max(max(side_a), max(side_b)) < floor:
        return [0.0] * len(side_a), [0.0] * len(side_b)
    return list(side_a), list(side_b)


def _counter_prefix(counter: str, count_file: Path | None) -> list[str]:
    if counter == "perf":
        return [
            *"perf stat -x, -e instructions:u".split(),
            *(["-o", str(count_file)] if count_file else []),
            "--",
        ]
    if counter == "valgrind":
        log = f"--log-file={count_file}" if count_file else "--log-fd=2"
        return [
            "valgrind",
            "--tool=cachegrind",
            "--cache-sim=no",
            log,
            "--cachegrind-out-file=/dev/null",
        ]
    return []


def choose_counter(requested: str) -> tuple[str, str]:
    reasons = []
    for kind in ("perf", "valgrind") if requested == "auto" else (requested,):
        if kind in ("jemalloc", "alloc-bytes"):
            return kind, f"{kind} needs no external instruction counter"
        tool = "perf" if kind == "perf" else "valgrind"
        if shutil.which(tool) is None:
            reasons.append(f"{tool} is not installed")
            continue
        try:
            proc = subprocess.run(
                [*_counter_prefix(kind, None), "true"],
                capture_output=True,
                text=True,
                env=dict(os.environ, DEBUGINFOD_URLS=""),
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as err:
            reasons.append(f"{tool} failed: {err}")
            continue
        text = proc.stdout + proc.stderr
        parser = parse_perf_instructions if kind == "perf" else parse_valgrind_instructions
        if proc.returncode == 0 and (n := parser(text)) is not None and n > 0.0:
            return kind, f"{tool} counts instructions"
        reasons.append(f"{tool} failed ({proc.returncode}): {text.strip()[:160]}")
    if requested != "auto":
        raise RuntimeError(f"--counters {requested}, but {reasons[0]}")
    raise RuntimeError(
        f"neither perf stat nor valgrind can count instructions ({'; '.join(reasons)}); "
        "install one or pass --counters jemalloc or --counters alloc-bytes"
    )


def build_decision_paths(repo: Path = REPO) -> Path:
    cmd = (
        "cargo bench -p smg-gateway-benches --features decision-paths-bench,jemalloc-stats --bench decision_paths "
        "--no-run --message-format=json-render-diagnostics"
    ).split()
    prev = os.environ.get("CARGO_INCREMENTAL")
    os.environ["CARGO_INCREMENTAL"] = "0"
    try:
        with contextlib.chdir(repo):
            code, messages = bench_gate.run_cargo(list(cmd))
    finally:
        if prev is None:
            os.environ.pop("CARGO_INCREMENTAL", None)
        else:
            os.environ["CARGO_INCREMENTAL"] = prev
    if code != 0:
        raise RuntimeError(f"cargo bench build exited with {code}")
    return Path(bench_gate.select_bench_executable(messages, "decision_paths"))


def run_once(
    cfg: RunConfig, cell: CellSpec, path: str, decisions: int, log_stem: Path
) -> tuple[float, dict[str, str]]:
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    suffix = {"perf": ".perf.csv", "valgrind": ".valgrind.log"}.get(cfg.counter)
    count_file = log_stem.with_suffix(suffix) if suffix else None
    if count_file:
        count_file.unlink(missing_ok=True)
    args = cell.bench_args(path, decisions, cfg.no_drop, list(cfg.extra))
    cmd = [*_counter_prefix(cfg.counter, count_file), str(cfg.binary), *args]
    env = dict(os.environ, DEBUGINFOD_URLS="")
    if cfg.counter == "jemalloc":
        env["_RJEM_MALLOC_CONF"] = JEMALLOC_CONF
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=cfg.timeout)
        except BaseException as err:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            if isinstance(err, subprocess.TimeoutExpired):
                raise RuntimeError(
                    f"{cell.cell_id} ({path}, n={decisions}) timed out ({cfg.timeout:g} s)"
                ) from None
            raise
        returncode = proc.returncode
    out_p, err_p = log_stem.with_suffix(".stdout"), log_stem.with_suffix(".stderr")
    out_p.write_text(stdout)
    err_p.write_text(stderr)
    if returncode != 0:
        tail = " | ".join(stderr.splitlines()[-4:])
        raise RuntimeError(
            f"{cell.cell_id} ({path}, n={decisions}) exit {returncode}: {tail} ({err_p})"
        )
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    words = dict(tok.split("=", 1) for tok in lines[-1].split() if "=" in tok) if lines else {}
    wants = (
        f"path={path} route={cell.route} policy={cell.policy} workers={cell.workers} callers=1 "
        f"reports={'true' if cell.reports else 'false'} pair={'true' if cell.kind == 'pair' else 'false'} "
        f"encode={'true' if cell.kind == 'encode' else 'false'} decisions={decisions}"
    ).split()
    for pair in wants:
        key, want = pair.split("=", 1)
        got = words.get(key)
        if got is None or (got.lower() if key == "route" else got) != want:
            raise RuntimeError(
                f"{cell.cell_id} ({path}, n={decisions}): {key}={got!r} != {want!r} ({out_p})"
            )
    if cfg.counter in ("perf", "valgrind"):
        assert count_file is not None
        parser = parse_perf_instructions if cfg.counter == "perf" else parse_valgrind_instructions
        value = parser(count_file.read_text())
        if value is None or not math.isfinite(value) or value <= 0.0:
            raise RuntimeError(
                f"{cfg.counter} wrote non-positive instruction count {value!r} ({count_file})"
            )
        return value, words
    if cfg.counter == "jemalloc":
        if (requests := parse_jemalloc_requests(stderr)) is None:
            raise RuntimeError(f"jemalloc statistics unreadable ({err_p})")
        return float(requests), words
    if cfg.counter == "alloc-bytes":
        raw = words.get("alloc_bytes")
        if raw is None or not (raw.isascii() and raw.isdigit()):
            raise RuntimeError(f"alloc_bytes={raw!r} invalid; need jemalloc-stats ({out_p})")
        return float(int(raw)), words
    raise ValueError(f"unknown counter {cfg.counter!r}")


def ratio_of(classic: float, engine: float) -> float:
    return (1.0 if engine == 0.0 else math.inf) if classic == 0.0 else engine / classic


def spread_of(side_a: list[float], side_b: list[float]) -> float:
    if not side_a or not side_b:
        raise ValueError("cannot compute spread with missing side readings")
    raw = bench_gate.Row("cell", side_a, side_b, None).spread
    return math.inf if raw is None else raw


def side_labels(paths: tuple[str, str]) -> tuple[str, str]:
    return (f"{paths[0]}_a", f"{paths[1]}_b") if paths[0] == paths[1] else paths


def verdict_of(row: CellResult, max_ratio: float | None) -> str:
    if not row.side_a or not row.side_b:
        raise ValueError(f"{row.cell_id}: missing side readings")
    if max_ratio is None:
        return ""
    if (
        not all(math.isfinite(v) for v in (*row.side_a, *row.side_b, row.median_a, row.median_b))
        or math.isnan(row.ratio)
        or row.ratio == -math.inf
        or math.isnan(row.spread)
        or row.spread == -math.inf
    ):
        raise ValueError(f"{row.cell_id}: non-finite reading")
    if row.ratio <= max_ratio or math.isclose(
        row.ratio, max_ratio, rel_tol=RATIO_EQ_REL_TOL, abs_tol=0.0
    ):
        return "pass"
    bar_a = max_ratio * max(row.side_a)
    min_b = min(row.side_b)
    separated = min_b > bar_a and not math.isclose(
        min_b, bar_a, rel_tol=RATIO_EQ_REL_TOL, abs_tol=0.0
    )
    excess = (row.ratio - max_ratio) / max_ratio
    beyond = excess > row.spread and not math.isclose(
        excess, row.spread, rel_tol=RATIO_EQ_REL_TOL, abs_tol=0.0
    )
    return "fail" if (separated or beyond) else "suspect"


def exceeds_bar(row: CellResult, max_ratio: float | None) -> bool:
    return verdict_of(row, max_ratio) == "fail"


def format_row(
    metric: str,
    row: CellResult,
    counter: str,
    paths: tuple[str, str] = ("classic", "engine"),
    verdict: str = "",
) -> str:
    prec = 3 if counter == "jemalloc" else 2
    left, right = side_labels(paths)
    r = "inf" if math.isinf(row.ratio) else f"{row.ratio:.4f}"
    s = "inf" if math.isinf(row.spread) else f"{row.spread:.4f}"
    tail = f" verdict={verdict}" if verdict else ""
    return (
        f"RESULT metric={metric} cell={row.cell_id} "
        f"{left}={row.median_a:.{prec}f} {right}={row.median_b:.{prec}f} ratio={r} spread={s}{tail}"
    )


def format_worst(
    metric: str,
    rows: list[CellResult],
    counter: str,
    max_ratio: float | None,
    paths: tuple[str, str] = ("classic", "engine"),
) -> tuple[str, int]:
    if not rows:
        raise ValueError("cannot summarize empty result set")
    failing = [r for r in rows if verdict_of(r, max_ratio) == "fail"]
    suspect = [r for r in rows if verdict_of(r, max_ratio) == "suspect"]
    worst = max(failing or suspect or rows, key=lambda r: (r.ratio, r.cell_id))
    line = f"{format_row(f'{metric}_worst', worst, counter, paths)} cells={len(rows)} counter={counter}"
    if max_ratio is not None:
        status = "fail" if failing else ("suspect" if suspect else "pass")
        line += f" max_ratio={max_ratio:.4f} failed={len(failing)} suspect={len(suspect)} verdict={status}"
    return line, 1 if failing else 0


def _csv(raw: str, allowed: tuple[str, ...], flag: str) -> list[str]:
    items = [p.strip() for p in raw.split(",") if p.strip()]
    if not items or any(i not in allowed for i in items) or len(set(items)) != len(items):
        raise ValueError(f"{flag}: invalid or duplicate {raw!r}; allowed: {list(allowed)}")
    return items


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--bin", type=Path, help="prebuilt decision_paths executable")
    p.add_argument("--out", type=Path, help="output dir (default: under $CARGO_TARGET_DIR)")
    p.add_argument("--routes", default=",".join(ROUTES), help="comma-separated routes")
    p.add_argument("--policies", default=",".join(POLICIES), help="comma-separated policies")
    p.add_argument("--sizes", default=",".join(str(s) for s in SIZES), help="worker counts")
    p.add_argument("--reports", default="true,false", help="comma-separated true/false")
    p.add_argument("--kinds", default=",".join(KINDS), help="single,pair,encode")
    p.add_argument("--counts", default="20000,60000", help="SHORT,LONG decision counts")
    p.add_argument("--repeats", type=int, default=2, help="interleaved repeats per side (2)")
    p.add_argument("--paths", default="classic,engine", help="two paths to compare")
    p.add_argument("--counters", choices=COUNTERS, default="auto", help="counter backend")
    p.add_argument(
        "--max-ratio",
        type=float,
        help="fail exit 1 if ratio > BAR and (min(right) > BAR*max(left) or (ratio-BAR)/BAR > spread)",
    )
    p.add_argument("--timeout", type=float, default=300.0, help="per-run timeout in seconds")
    p.add_argument("--allow-drop", action="store_true", help="omit --no-drop on bench runs")
    p.add_argument("--bench-arg", action="append", default=[], help="extra non-matrix bench arg")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        if args.max_ratio is not None and (
            not math.isfinite(args.max_ratio) or args.max_ratio <= 0
        ):
            raise ValueError("--max-ratio must be finite and above zero")
        if args.repeats < 1 or args.timeout <= 0 or not math.isfinite(args.timeout):
            raise ValueError("--repeats must be >= 1 and --timeout finite and > 0")
        if args.bench_arg and not args.bench_arg[0].startswith("-"):
            raise ValueError(f"--bench-arg must start with a flag, got {args.bench_arg[0]!r}")
        for arg in args.bench_arg:
            if (flag := arg.split("=", 1)[0]) in OWNED_FLAGS:
                raise ValueError(f"--bench-arg cannot override matrix-owned flag {flag!r}")
        sizes = [int(p.strip()) for p in args.sizes.split(",") if p.strip()]
        if not sizes or any(v < 1 for v in sizes) or len(set(sizes)) != len(sizes):
            raise ValueError(f"--sizes requires unique positive integers, got {args.sizes!r}")
        c_parts = [int(p.strip()) for p in args.counts.split(",") if p.strip()]
        if len(c_parts) != 2 or c_parts[0] <= 0 or c_parts[1] <= c_parts[0]:
            raise ValueError(f"--counts requires 0 < SHORT < LONG, got {args.counts!r}")
        p_parts = [p.strip() for p in args.paths.split(",") if p.strip()]
        if len(p_parts) != 2 or any(p not in ("classic", "engine") for p in p_parts):
            raise ValueError(f"--paths takes two of classic/engine, got {args.paths!r}")
        paths, (short_n, long_n) = (p_parts[0], p_parts[1]), (c_parts[0], c_parts[1])
        cells = build_cells(
            _csv(args.routes, ROUTES, "--routes"),
            _csv(args.policies, POLICIES, "--policies"),
            sizes,
            [r == "true" for r in _csv(args.reports.lower(), ("true", "false"), "--reports")],
            _csv(args.kinds, KINDS, "--kinds"),
        )
        counter, note = choose_counter(args.counters)
        metric = METRICS[counter]
        target = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target"))
        out = (
            args.out
            or target / "decision-paths-compare" / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        ).resolve()
        out.mkdir(parents=True, exist_ok=True)
        binary = args.bin.resolve() if args.bin else build_decision_paths(REPO)
        if not binary.is_file():
            raise RuntimeError(f"bench binary not found: {binary}")
        cfg = RunConfig(binary, counter, args.timeout, not args.allow_drop, tuple(args.bench_arg))
        if counter == "alloc-bytes":
            probe_cfg = RunConfig(binary, counter, args.timeout, not args.allow_drop)
            probe = CellSpec("grpc", "least_load", 8, True, "single")
            val, _ = run_once(probe_cfg, probe, "classic", 100, out / "logs/_probe")
            if not math.isfinite(val) or val <= 0.0:
                raise RuntimeError(f"alloc-bytes probe read {val}; rebuild with jemalloc-stats")
        results_path = out / "results.json"
        left_label, right_label = side_labels(paths)
        record: dict = {
            "binary": str(binary),
            "counter": counter,
            "counter_note": note,
            "metric": metric,
            "paths": list(paths),
            "counts": [short_n, long_n],
            "repeats": args.repeats,
            "no_drop": cfg.no_drop,
            "max_ratio": args.max_ratio,
            "bench_args": list(cfg.extra),
            "rows": [],
        }
        rows: list[CellResult] = []
        for cell in cells:
            sides, ns_ctx = [[], []], [[], []]
            cdir = out / "logs" / cell.cell_id.replace("/", "_")
            for rep, side_name in bench_gate.interleaved_order(args.repeats):
                idx = 0 if side_name == "base" else 1
                tag = f"r{rep}_s{idx}_{paths[idx]}"
                sv, _ = run_once(cfg, cell, paths[idx], short_n, cdir / f"{tag}_{short_n}")
                lv, w = run_once(cfg, cell, paths[idx], long_n, cdir / f"{tag}_{long_n}")
                sides[idx].append(per_decision(counter, short_n, long_n, sv, lv))
                if "ns_per_decision" in w:
                    ns_ctx[idx].append(float(w["ns_per_decision"]))
            side_a, side_b = apply_noise_floor(counter, sides[0], sides[1])
            cm, em = statistics.median(side_a), statistics.median(side_b)
            ctx = {f"{left_label}_ns": ns_ctx[0], f"{right_label}_ns": ns_ctx[1]}
            r, s = ratio_of(cm, em), spread_of(side_a, side_b)
            row = CellResult(cell.cell_id, side_a, side_b, cm, em, r, s, ctx)
            rows.append(row)
            entry = {
                "cell_id": row.cell_id,
                "side_a": row.side_a,
                "side_b": row.side_b,
                left_label: row.median_a,
                right_label: row.median_b,
                "ratio": "inf" if math.isinf(row.ratio) else row.ratio,
                "spread": "inf" if math.isinf(row.spread) else row.spread,
                "context": row.context,
            }
            if verdict := verdict_of(row, args.max_ratio):
                entry["verdict"] = verdict
            record["rows"].append(entry)
            results_path.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
            print(format_row(metric, row, counter, paths, verdict), flush=True)
        worst_line, code = format_worst(metric, rows, counter, args.max_ratio, paths)
        record["worst"] = worst_line
        results_path.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
        print(f"results: {results_path}", flush=True)
        print(worst_line, flush=True)
        return code
    except (RuntimeError, ValueError, OSError) as err:
        print(f"decision_paths_compare: {err}", file=sys.stderr)
        return 2


def _handle_term_signal(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    for _sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        if signal.getsignal(_sig) != signal.SIG_IGN:
            signal.signal(_sig, _handle_term_signal)
    sys.exit(main(sys.argv[1:]))
