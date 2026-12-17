"""Tests for scripts/decision_paths_compare.py."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "decision_paths_compare.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("decision_paths_compare", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["decision_paths_compare"] = module
    spec.loader.exec_module(module)
    return module


SAMPLE_JEMALLOC = """\
___ Begin jemalloc statistics ___
Allocated: 1351496, active: 1515520, metadata: 3266704 (n_thp 0), resident: 6463488
Merged arenas stats:
                            allocated         nmalloc   (#/sec)         ndalloc   (#/sec)       nrequests   (#/sec)
small:                           1560             200       200              80        80             988       988
large:                          16384               1         1               0         0               1         1
total:                          17944             201       201              80        80             989       989
bins:           size ind    allocated      nmalloc (#/sec)      ndalloc (#/sec)    nrequests   (#/sec)
                   8   0          360          100     100           55      55          353       353
--- End jemalloc statistics ---
"""


def _write_exec(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _make_fake_bench(path: Path) -> Path:
    return _write_exec(
        path,
        f"#!{sys.executable}\n"
        + """import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
cfg = json.loads(Path(os.environ["FAKE_BENCH_CFG"]).read_text())
log = Path(os.environ["FAKE_BENCH_LOG"])
with log.open("a") as fh:
    fh.write(json.dumps(args) + "\\n")
flags = {"--pair": "false", "--encode": "false"}
i = 0
while i < len(args):
    if args[i] == "--no-drop":
        if i + 1 < len(args) and args[i + 1] in ("true", "false"):
            flags["--no-drop"] = args[i + 1]
            i += 2
        else:
            flags["--no-drop"] = "true"
            i += 1
    elif args[i].startswith("--") and i + 1 < len(args):
        flags[args[i]] = args[i + 1]
        i += 2
    else:
        print(f"unexpected positional arg: {args[i]}", file=sys.stderr)
        sys.exit(101)
path_name, policy = flags["--path"], flags["--policy"]
decisions = int(flags["--decisions"])
entry = cfg.get(f"{policy}:{path_name}", cfg.get(path_name, {}))
if pid_file := os.environ.get("FAKE_BENCH_PID_FILE"):
    Path(pid_file).write_text(str(os.getpid()))
if "sleep" in entry:
    time.sleep(entry["sleep"])
if "exit" in entry:
    print("simulated panic: refused cell", file=sys.stderr)
    sys.exit(entry["exit"])
route_word = "Grpc" if flags["--route"] == "grpc" else "Http"
if "alloc_bytes_raw" in entry:
    ab_total_field = entry.get("alloc_bytes_total_raw", entry["alloc_bytes_raw"])
    ab_per_field = entry["alloc_bytes_raw"]
elif "alloc_bytes_by_decisions" in entry:
    ab_total = int(entry["alloc_bytes_by_decisions"][str(decisions)])
    ab_total_field = str(ab_total)
    ab_per_field = f"{ab_total / decisions:.2f}"
elif "alloc_bytes_total" in entry:
    ab_total = int(entry["alloc_bytes_total"])
    ab_total_field = str(ab_total)
    ab_per_field = f"{ab_total / decisions:.2f}"
else:
    ab_per = float(entry.get("alloc_bytes", 0.0))
    ab_total_field = str(int(round(ab_per * decisions)))
    ab_per_field = f"{ab_per:.2f}"
fields = {
    "path": path_name,
    "route": route_word,
    "policy": policy,
    "workers": flags["--workers"],
    "callers": flags["--callers"],
    "reports": flags["--reports"],
    "pair": flags["--pair"],
    "encode": flags["--encode"],
    "alloc_bytes": ab_total_field,
    "alloc_bytes_per_decision": ab_per_field,
    "decisions": str(entry.get("printed_decisions", decisions)),
    "ns_per_decision": str(entry.get("ns_per_decision", "123.4")),
}
fields.update(entry.get("override_fields", {}))
print(" ".join(f"{k}={v}" for k, v in fields.items()))
if os.environ.get("_RJEM_MALLOC_CONF"):
    if "je_by_decisions" in entry:
        spec = entry["je_by_decisions"][str(decisions)]
        if isinstance(spec, list):
            seen = sum(
                1
                for ln in log.read_text().splitlines()
                if (row := json.loads(ln))[row.index("--path") + 1] == path_name
                and row[row.index("--policy") + 1] == policy
                and int(row[row.index("--decisions") + 1]) == decisions
            )
            nreq = int(spec[seen - 1])
        else:
            nreq = int(spec)
    else:
        base = entry.get("je_base", 1000)
        per = entry.get("je_per_decision", 0)
        nreq = int(base + per * decisions)
    print(f'''___ Begin jemalloc statistics ___
                            allocated         nmalloc   (#/sec)         ndalloc   (#/sec)       nrequests   (#/sec)
small:                           1024             100       100              50        50      {nreq}       100
large:                          16384               1         1               0         0               1         1
total:                          17408             101       101              50        50      {nreq + 1}       101
bins:           size ind    allocated      nmalloc (#/sec)      ndalloc (#/sec)    nrequests   (#/sec)
--- End jemalloc statistics ---''', file=sys.stderr)
""",
    )


def _make_fake_perf(tools: Path) -> Path:
    return _write_exec(
        tools / "perf",
        f"#!{sys.executable}\n"
        + """import json, os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
out_file = Path(args[args.index("-o") + 1]) if "-o" in args else None
cmd = args[args.index("--") + 1 :]
if cmd == ["true"]:
    print("12345,,instructions:u,100,100.00,,", file=sys.stderr)
    sys.exit(0)
proc = subprocess.run(cmd)
cfg = json.loads(Path(os.environ["FAKE_TOOL_CFG"]).read_text())
path_name = cmd[cmd.index("--path") + 1]
decisions = int(cmd[cmd.index("--decisions") + 1])
overrides = cfg[path_name].get("by_decisions", {})
if str(decisions) in overrides:
    total = int(overrides[str(decisions)])
else:
    total = int(cfg[path_name].get("base", 1_000_000) + cfg[path_name]["per"] * decisions)
csv = f"{total},,instructions:u,50000,100.00,,\\n"
if out_file:
    out_file.write_text(csv)
else:
    print(csv, file=sys.stderr)
sys.exit(proc.returncode)
""",
    )


def _make_fake_valgrind(tools: Path) -> Path:
    return _write_exec(
        tools / "valgrind",
        f"#!{sys.executable}\n"
        + """import json, os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
log_file = None
cmd_idx = 0
for i, arg in enumerate(args):
    if arg.startswith("--log-file="):
        log_file = Path(arg.split("=", 1)[1])
    elif not arg.startswith("--"):
        cmd_idx = i
        break
cmd = args[cmd_idx:]
if cmd == ["true"]:
    print("==1== I   refs:      54,321", file=sys.stderr)
    sys.exit(0)
proc = subprocess.run(cmd)
cfg = json.loads(Path(os.environ["FAKE_TOOL_CFG"]).read_text())
path_name = cmd[cmd.index("--path") + 1]
decisions = int(cmd[cmd.index("--decisions") + 1])
total = int(cfg[path_name].get("base", 2_000_000) + cfg[path_name]["per"] * decisions)
report = f"==42== I refs:        {total:,}\\n"
if log_file:
    log_file.write_text(report)
else:
    print(report, file=sys.stderr)
sys.exit(proc.returncode)
""",
    )


# ---------------------------------------------------------------- matrix & parsers


def test_build_cells_skips_encode_on_http_and_rejects_empty(mod):
    cells = mod.build_cells(
        ["grpc", "http"], ["round_robin"], [8, 64], [True, False], ["single", "pair", "encode"]
    )
    ids = [cell.cell_id for cell in cells]
    assert len(cells) == 20
    assert "grpc/round_robin/8/reports" in ids
    assert "http/round_robin/64/no-reports/pair" in ids
    assert "grpc/round_robin/8/reports/encode" in ids
    assert not any(cid.startswith("http/") and cid.endswith("/encode") for cid in ids)
    with pytest.raises(ValueError, match="encode requires route grpc"):
        mod.build_cells(["http"], ["round_robin"], [8], [True], ["encode"])


def test_bench_args_sets_no_drop_and_kind_flags(mod):
    cell = mod.CellSpec("grpc", "cache_aware", 64, False, "pair")
    args = cell.bench_args("engine", 20_000, no_drop=True, extra=["--grow", "64"])
    assert args[:4] == ["--path", "engine", "--route", "grpc"]
    assert "--pair" in args and "--no-drop" in args and args[-2:] == ["--grow", "64"]
    assert "--no-drop" not in cell.bench_args("classic", 20_000, no_drop=False, extra=[])


def test_counter_parsers_and_per_decision_reject_bad_inputs(mod):
    csv = (
        "# comment\n"
        "<not counted>,,cpu_atom/instructions:u/,0,0.00,,\n"
        "120000000,,cpu_core/instructions:u/,50000,100.00,,\n"
        "30000000,,cpu_atom/instructions:u/,10000,100.00,,\n"
        "5000,,cycles:u,50000,100.00,,\n"
    )
    assert mod.parse_perf_instructions(csv) == 150_000_000.0
    assert mod.parse_perf_instructions("<not supported>,,instructions:u,0,0,,\n") is None
    assert (
        mod.parse_valgrind_instructions("==3447918== I refs:        168,007,332\n") == 168_007_332.0
    )
    assert mod.parse_valgrind_instructions("==99== I   refs:      12,345\n") == 12_345.0
    assert mod.parse_valgrind_instructions("==99== D refs:      12,345\n") is None

    assert mod.parse_jemalloc_requests(SAMPLE_JEMALLOC) == 989
    assert mod.parse_jemalloc_requests("no stats") is None
    assert (
        mod.parse_jemalloc_requests(SAMPLE_JEMALLOC.replace("--- End jemalloc statistics ---", ""))
        is None
    )
    assert (
        mod.parse_jemalloc_requests(SAMPLE_JEMALLOC.replace("989       989", "990       990"))
        is None
    )

    assert mod.per_decision("perf", 20_000, 60_000, 100_000_000, 300_000_000) == 5000.0
    assert mod.per_decision("jemalloc", 20_000, 60_000, 58_923, 58_920) == 0.0
    assert mod.per_decision("alloc-bytes", 20_000, 60_000, 1_216_600, 2_786_400) == pytest.approx(
        39.245
    )
    for bad in (
        ("perf", 50_000, 50_000),
        ("valgrind", 50_000, 40_000),
        ("jemalloc", 60_000, 59_000),
        ("alloc-bytes", 2_000_000.0, 600_000.0),
        ("alloc-bytes", -100.0, 100.0),
        ("alloc-bytes", math.nan, math.nan),
        ("perf", math.inf, 100.0),
    ):
        with pytest.raises(RuntimeError):
            mod.per_decision(bad[0], 20_000, 60_000, bad[1], bad[2])


# ---------------------------------------------------------------- ratio, spread & bar


def test_verdict_scales_with_bar_and_fails_separated_regressions(mod):
    assert mod.ratio_of(0.0, 0.0) == 1.0
    assert math.isinf(mod.ratio_of(0.0, 1.0))
    assert mod.spread_of([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert math.isinf(mod.spread_of([0.0, 0.0, 1.0], [1.0, 1.0, 1.0]))

    def make(cell_id: str, a: list[float], b: list[float]):
        ca, cb = sum(a) / len(a), sum(b) / len(b)
        return mod.CellResult(cell_id, a, b, ca, cb, mod.ratio_of(ca, cb), mod.spread_of(a, b), {})

    # Bar < 1.0: +10% relative excess above 0.50 with 7.27% spread must FAIL (and is separated).
    assert mod.verdict_of(make("sub", [100.0, 100.0], [53.0, 57.0]), 0.50) == "fail"
    # Bar > 1.0: +3% relative excess above 2.00 inside 9.71% spread and overlapped is SUSPECT, not fail.
    assert mod.verdict_of(make("above", [100.0, 100.0], [196.0, 216.0]), 2.00) == "suspect"
    # Large spread (0.60) but strictly separated above bar 1.00 MUST fail (no silent pass).
    assert mod.verdict_of(make("sep1", [100.0, 100.0], [105.0, 195.0]), 1.00) == "fail"
    # Large spread separated above bar 0.50 MUST fail.
    assert mod.verdict_of(make("sep05", [100.0, 100.0], [51.0, 99.0]), 0.50) == "fail"
    # Overlapped exceedance inside spread is suspect (never pass).
    assert mod.verdict_of(make("overlap", [100.0, 100.0], [100.0, 110.0]), 1.00) == "suspect"
    # Zero classic with strictly positive engine fails.
    assert mod.verdict_of(make("inf", [0.0, 0.0], [3.0, 3.0]), 1.00) == "fail"
    # At or below bar passes.
    assert mod.verdict_of(make("ok", [100.0, 100.0], [95.0, 95.0]), 1.00) == "pass"

    # Never pass on missing or non-finite data.
    with pytest.raises(ValueError, match="missing"):
        mod.verdict_of(mod.CellResult("empty", [], [1.0], 1.0, 1.0, 1.0, 0.0, {}), 1.00)
    with pytest.raises(ValueError, match="non-finite"):
        mod.verdict_of(mod.CellResult("nan", [math.nan], [1.0], math.nan, 1.0, 1.0, 0.0, {}), 1.00)


def test_format_worst_names_failing_cell_and_respects_path_labels(mod):
    with pytest.raises(ValueError, match="empty"):
        mod.format_worst("instructions_beside_classic", [], "perf", 1.00)

    noisy_suspect = mod.CellResult(
        "noisy_suspect", [100.0, 100.0], [100.0, 110.0], 100.0, 105.0, 1.05, 10.0 / 105.0, {}
    )
    tight_fail = mod.CellResult(
        "tight_fail", [100.0, 100.0], [103.0, 103.0], 100.0, 103.0, 1.03, 0.0, {}
    )
    ok_row = mod.CellResult("ok", [100.0, 100.0], [90.0, 90.0], 100.0, 90.0, 0.90, 0.0, {})

    line, code = mod.format_worst(
        "instructions_beside_classic", [noisy_suspect, tight_fail], "valgrind", 1.00
    )
    assert code == 1
    assert "cell=tight_fail" in line and "failed=1 suspect=1 verdict=fail" in line

    s_line, s_code = mod.format_worst(
        "instructions_beside_classic", [ok_row, noisy_suspect], "valgrind", 1.00
    )
    assert s_code == 0
    assert "cell=noisy_suspect" in s_line and "failed=0 suspect=1 verdict=suspect" in s_line

    swapped = mod.format_row("instructions_beside_classic", ok_row, "perf", ("engine", "classic"))
    assert "engine=100.00 classic=90.00" in swapped
    identical = mod.format_row(
        "instructions_beside_classic", ok_row, "perf", ("classic", "classic")
    )
    assert "classic_a=100.00 classic_b=90.00" in identical


# ---------------------------------------------------------------- end-to-end CLI


def test_cli_perf_pass_allow_drop_and_planted_regression_fail(mod, tmp_path, monkeypatch, capsys):
    tools = tmp_path / "tools"
    tools.mkdir()
    _make_fake_perf(tools)
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {}, "engine": {}}))
    bench_log = tmp_path / "bench.log"
    tool_cfg = tmp_path / "tool.json"
    tool_cfg.write_text(json.dumps({"classic": {"per": 4000}, "engine": {"per": 3800}}))

    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(bench_log))
    monkeypatch.setenv("FAKE_TOOL_CFG", str(tool_cfg))

    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_ok"),
            "--routes",
            "grpc",
            "--policies",
            "power_of_two",
            "--sizes",
            "64",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "perf",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "classic=4000.00 engine=3800.00 ratio=0.9500 spread=0.0000 verdict=pass" in stdout
    assert "failed=0 suspect=0 verdict=pass" in stdout
    calls = [json.loads(line) for line in bench_log.read_text().splitlines()]
    assert [c[c.index("--path") + 1] for c in calls] == [
        "classic",
        "classic",
        "engine",
        "engine",
        "engine",
        "engine",
        "classic",
        "classic",
    ]
    assert all("--no-drop" in c for c in calls)

    # --allow-drop omits --no-drop.
    bench_log.unlink()
    rc_drop = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_drop"),
            "--routes",
            "grpc",
            "--policies",
            "power_of_two",
            "--sizes",
            "64",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "perf",
            "--allow-drop",
        ]
    )
    assert rc_drop == 0
    assert all("--no-drop" not in json.loads(ln) for ln in bench_log.read_text().splitlines())

    # Plant +5% engine regression: gate exits 1.
    tool_cfg.write_text(json.dumps({"classic": {"per": 4000}, "engine": {"per": 4200}}))
    rc_bad = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_bad"),
            "--routes",
            "grpc",
            "--policies",
            "power_of_two",
            "--sizes",
            "64",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "perf",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc_bad == 1
    bad_out = capsys.readouterr().out
    assert "ratio=1.0500" in bad_out and "failed=1 suspect=0 verdict=fail" in bad_out


def test_cli_auto_falls_back_to_valgrind_and_errors_when_both_missing(
    mod, tmp_path, monkeypatch, capsys
):
    tools = tmp_path / "tools"
    tools.mkdir()
    _make_fake_valgrind(tools)
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {}, "engine": {}}))
    tool_cfg = tmp_path / "tool.json"
    tool_cfg.write_text(json.dumps({"classic": {"per": 2500}, "engine": {"per": 2400}}))

    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))
    monkeypatch.setenv("FAKE_TOOL_CFG", str(tool_cfg))

    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_vg"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "auto",
        ]
    )
    assert rc == 0
    assert "counter=valgrind" in capsys.readouterr().out

    empty = tmp_path / "empty_bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    rc_missing = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_none"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--counters",
            "auto",
        ]
    )
    assert rc_missing == 2
    assert "--counters jemalloc" in capsys.readouterr().err


def test_cli_jemalloc_and_alloc_bytes_rejects_missing_stats_zero_probe_and_nan(
    mod, tmp_path, monkeypatch, capsys
):
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))

    # jemalloc mode with zero classic and positive engine -> ratio=inf, exit 1, valid JSON.
    bench_cfg.write_text(
        json.dumps(
            {
                "least_load:classic": {"alloc_bytes": 135.0},
                "classic": {"je_per_decision": 0, "alloc_bytes": 40.0},
                "engine": {"je_per_decision": 3, "alloc_bytes": 400.0},
            }
        )
    )
    out_je = tmp_path / "out_je"
    rc_je = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(out_je),
            "--routes",
            "grpc",
            "--policies",
            "power_of_two",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "jemalloc",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc_je == 1
    assert "ratio=inf" in capsys.readouterr().out
    assert json.loads((out_je / "results.json").read_text())["rows"][0]["ratio"] == "inf"

    # Valid alloc-bytes binary passes probe and fails bar on 400 vs 40.
    rc_ab = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_ab"),
            "--routes",
            "grpc",
            "--policies",
            "power_of_two",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "alloc-bytes",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc_ab == 1
    assert "metric=alloc_bytes_beside_classic" in capsys.readouterr().out

    # Binary without jemalloc-stats printing unavailable, 0.00 on probe, or nan -> exit 2.
    for cfg_data in (
        {"least_load:classic": {"alloc_bytes_raw": "unavailable"}},
        {"least_load:classic": {"alloc_bytes": 0.0}},
        {
            "least_load:classic": {"alloc_bytes": 135.0},
            "classic": {"alloc_bytes_raw": "nan"},
            "engine": {"alloc_bytes": 10.0},
        },
    ):
        bench_cfg.write_text(json.dumps(cfg_data))
        rc_bad = mod.main(
            [
                "--bin",
                str(bench),
                "--out",
                str(tmp_path / "out_bad_ab"),
                "--routes",
                "grpc",
                "--policies",
                "power_of_two",
                "--sizes",
                "8",
                "--reports",
                "true",
                "--kinds",
                "single",
                "--repeats",
                "1",
                "--counters",
                "alloc-bytes",
                "--max-ratio",
                "1.00",
            ]
        )
        assert rc_bad == 2
        assert "jemalloc-stats" in capsys.readouterr().err


def test_cli_bench_arg_refuses_owned_flags_and_verifies_printed_cell(
    mod, tmp_path, monkeypatch, capsys
):
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {}, "engine": {}}))
    bench_log = tmp_path / "bench.log"
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(bench_log))

    for bad_flag in ("--path", "--path=classic", "--policy", "--workers", "--no-drop", "--pair"):
        rc = mod.main(
            [
                "--bin",
                str(bench),
                "--out",
                str(tmp_path / "out_owned"),
                "--routes",
                "grpc",
                "--policies",
                "round_robin",
                "--sizes",
                "8",
                "--reports",
                "true",
                "--kinds",
                "single",
                "--counters",
                "jemalloc",
                f"--bench-arg={bad_flag}",
            ]
        )
        assert rc == 2
        assert "matrix-owned flag" in capsys.readouterr().err
    assert not bench_log.exists()

    # Non-owned --bench-arg passes through cleanly.
    rc_ok = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_extra"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "jemalloc",
            "--bench-arg=--grow",
            "--bench-arg=64",
        ]
    )
    assert rc_ok == 0
    assert "--grow" in json.loads(bench_log.read_text().splitlines()[0])

    # Bench silently running wrong path or wrong cell field must fail exit 2.
    for field_override in ({"path": "classic"}, {"policy": "random"}, {"workers": "16"}):
        bench_cfg.write_text(
            json.dumps({"classic": {}, "engine": {"override_fields": field_override}})
        )
        rc_mismatch = mod.main(
            [
                "--bin",
                str(bench),
                "--out",
                str(tmp_path / "out_mis"),
                "--routes",
                "grpc",
                "--policies",
                "round_robin",
                "--sizes",
                "8",
                "--reports",
                "true",
                "--kinds",
                "single",
                "--repeats",
                "1",
                "--counters",
                "jemalloc",
                "--max-ratio",
                "1.00",
            ]
        )
        assert rc_mismatch == 2
        assert "!=" in capsys.readouterr().err


def test_cli_failures_exit_101_timeout_and_second_cell_failure(mod, tmp_path, monkeypatch, capsys):
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))

    # Exit 101.
    bench_cfg.write_text(json.dumps({"classic": {"exit": 101}, "engine": {}}))
    rc_101 = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_101"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--counters",
            "jemalloc",
        ]
    )
    assert rc_101 == 2 and "exit 101" in capsys.readouterr().err

    # TimeoutExpired.
    bench_cfg.write_text(json.dumps({"classic": {"sleep": 2.0}, "engine": {}}))
    rc_to = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_to"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--counters",
            "jemalloc",
            "--timeout",
            "0.1",
        ]
    )
    assert rc_to == 2 and "timed out" in capsys.readouterr().err

    # Multi-cell run where cell 1 passes and cell 2 fails must exit 2 and never print verdict=pass.
    bench_cfg.write_text(
        json.dumps(
            {
                "round_robin:classic": {},
                "round_robin:engine": {},
                "random:classic": {},
                "random:engine": {"exit": 101},
            }
        )
    )
    rc_cell2 = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_c2"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin,random",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "jemalloc",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc_cell2 == 2
    out_c2 = capsys.readouterr()
    assert "exit 101" in out_c2.err and "_worst" not in out_c2.out


def test_cli_self_compare_swapped_paths_cargo_target_dir_and_bad_flags(
    mod, tmp_path, monkeypatch, capsys
):
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(
        json.dumps({"classic": {"je_per_decision": 2}, "engine": {"je_per_decision": 4}})
    )
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))
    custom_target = tmp_path / "custom-target"
    monkeypatch.setenv("CARGO_TARGET_DIR", str(custom_target))

    rc_self = mod.main(
        [
            "--bin",
            str(bench),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--paths",
            "classic,classic",
            "--repeats",
            "2",
            "--counters",
            "jemalloc",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc_self == 0
    out_self = capsys.readouterr().out
    assert "classic_a=2.000 classic_b=2.000 ratio=1.0000" in out_self
    assert str(custom_target / "decision-paths-compare") in out_self

    rc_swap = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_swap"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--paths",
            "engine,classic",
            "--repeats",
            "1",
            "--counters",
            "jemalloc",
        ]
    )
    assert rc_swap == 0
    assert "engine=4.000 classic=2.000 ratio=0.5000" in capsys.readouterr().out

    for bad_args in (
        ["--sizes", "8,8"],
        ["--counts", "60000,20000"],
        ["--max-ratio", "0"],
        ["--paths", "classic,bogus"],
    ):
        assert mod.main(["--bin", str(bench), "--counters", "jemalloc", *bad_args]) == 2


# ---------------------------------------------------------------- review-round regressions


def test_per_decision_preserves_unrounded_allocation_slopes_and_raw_alloc_bytes(
    mod, tmp_path, monkeypatch, capsys
):
    # Jemalloc: 400 vs 416 extra requests over 40k decisions must not round to the same 0.010.
    je_a = mod.per_decision("jemalloc", 20_000, 60_000, 1_000, 1_400)
    je_b = mod.per_decision("jemalloc", 20_000, 60_000, 1_000, 1_416)
    assert je_a == pytest.approx(0.01)
    assert je_b == pytest.approx(0.0104)
    assert mod.ratio_of(je_a, je_b) == pytest.approx(1.04)

    # CLI alloc-bytes: constant 320 B in both runs prints 0.02 and 0.01 per decision,
    # but raw alloc_bytes=320 yields 0.0 delta and passes against a zero baseline.
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(
        json.dumps(
            {
                "least_load:classic": {"alloc_bytes": 135.0},
                "classic": {"alloc_bytes_total": 0},
                "engine": {"alloc_bytes_total": 320},
            }
        )
    )
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))
    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_const_320"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "alloc-bytes",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc == 0
    assert "ratio=1.0000" in _cell_result_tokens(
        capsys.readouterr().out, "grpc/round_robin/8/reports"
    )


def _cell_result_tokens(stdout: str, cell_id: str) -> list[str]:
    matches = [
        line.split()
        for line in stdout.splitlines()
        if line.startswith("RESULT ")
        and f"cell={cell_id}" in line.split()
        and not line.split()[1].endswith("_worst")
    ]
    assert len(matches) == 1, f"expected one RESULT line for {cell_id}, got {matches!r}"
    return matches[0]


def test_noise_floor_zeroes_pair_below_floor_and_preserves_slopes_at_floor(
    mod, tmp_path, monkeypatch, capsys
):
    # Positive slopes stay unrounded in per_decision; pair-level floor zeroes only when both sides
    # stay below the floor, preserving both positive slopes when either reaches it.
    assert mod.per_decision("jemalloc", 20_000, 60_000, 1_000, 1_199) == pytest.approx(199 / 40_000)
    assert mod.per_decision("alloc-bytes", 20_000, 60_000, 0, 1_999) == pytest.approx(
        1_999 / 40_000
    )
    assert mod.per_decision("alloc-bytes", 20_000, 60_000, 4_000, 8_160) == pytest.approx(0.104)

    assert mod.apply_noise_floor("jemalloc", [0.0, 0.0], [0.0, 24 / 40_000]) == (
        [0.0, 0.0],
        [0.0, 0.0],
    )
    assert mod.apply_noise_floor("alloc-bytes", [0.0, 0.0], [0.0, 1_000 / 40_000]) == (
        [0.0, 0.0],
        [0.0, 0.0],
    )
    assert mod.apply_noise_floor("jemalloc", [199 / 40_000], [200 / 40_000]) == (
        [199 / 40_000],
        [200 / 40_000],
    )
    assert mod.apply_noise_floor("alloc-bytes", [1_999 / 40_000], [2_000 / 40_000]) == (
        [1_999 / 40_000],
        [2_000 / 40_000],
    )

    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))

    # 199 vs 200 extra jemalloc requests must preserve both slopes (ratio ~1.005, pass at 1.03).
    bench_cfg.write_text(
        json.dumps(
            {
                "classic": {"je_by_decisions": {"20000": 1_000, "60000": 1_199}},
                "engine": {"je_by_decisions": {"20000": 1_000, "60000": 1_200}},
            }
        )
    )
    rc_je = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_je_cliff"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "jemalloc",
            "--max-ratio",
            "1.03",
        ]
    )
    assert rc_je == 0
    assert "ratio=1.0050" in _cell_result_tokens(
        capsys.readouterr().out, "grpc/round_robin/8/reports"
    )

    # 1999 vs 2000 extra alloc-bytes must preserve both slopes (ratio ~1.0005, pass at 1.03).
    bench_cfg.write_text(
        json.dumps(
            {
                "least_load:classic": {"alloc_bytes": 135.0},
                "classic": {"alloc_bytes_by_decisions": {"20000": 0, "60000": 1_999}},
                "engine": {"alloc_bytes_by_decisions": {"20000": 0, "60000": 2_000}},
            }
        )
    )
    rc_ab = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_ab_cliff"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "alloc-bytes",
            "--max-ratio",
            "1.03",
        ]
    )
    assert rc_ab == 0
    assert "ratio=1.0005" in _cell_result_tokens(
        capsys.readouterr().out, "grpc/round_robin/8/reports"
    )

    # Noise below the floor on both sides (0 vs 24 jemalloc requests) still zeroes to ratio=1.0000.
    bench_cfg.write_text(
        json.dumps(
            {
                "classic": {"je_by_decisions": {"20000": 1_000, "60000": 1_000}},
                "engine": {"je_by_decisions": {"20000": 1_000, "60000": 1_024}},
            }
        )
    )
    rc_noise = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_je_noise"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "2",
            "--counters",
            "jemalloc",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc_noise == 0
    assert "ratio=1.0000" in _cell_result_tokens(
        capsys.readouterr().out, "grpc/round_robin/8/reports"
    )


def test_zero_instruction_count_rejected_in_run_once_and_per_decision(
    mod, tmp_path, monkeypatch, capsys
):
    with pytest.raises(RuntimeError, match="non-positive"):
        mod.per_decision("perf", 20_000, 60_000, 0.0, 60_000_000.0)
    with pytest.raises(RuntimeError, match="non-positive"):
        mod.per_decision("valgrind", 20_000, 60_000, 0.0, 60_000_000.0)

    tools = tmp_path / "tools"
    tools.mkdir()
    _make_fake_perf(tools)
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {}, "engine": {}}))
    tool_cfg = tmp_path / "tool.json"
    tool_cfg.write_text(
        json.dumps(
            {
                "classic": {"per": 1000, "by_decisions": {"20000": 0}},
                "engine": {"per": 1200},
            }
        )
    )
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))
    monkeypatch.setenv("FAKE_TOOL_CFG", str(tool_cfg))

    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_zero_short"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "perf",
            "--max-ratio",
            "1.00",
        ]
    )
    assert rc == 2
    assert "non-positive" in capsys.readouterr().err


def test_verdict_infinite_spread_overlapped_reports_suspect(mod):
    side_a = [0.0, 0.0, 0.001]
    side_b = [0.0, 0.0, 0.0]
    row = mod.CellResult(
        "inf_spread",
        side_a,
        side_b,
        0.0,
        0.0,
        mod.ratio_of(0.0, 0.0),
        mod.spread_of(side_a, side_b),
        {},
    )
    assert math.isinf(row.spread)
    assert mod.verdict_of(row, 0.9) == "suspect"


def test_verdict_infinite_ratio_checks_separation_and_excess(mod, tmp_path, monkeypatch, capsys):
    # Single outlier on classic ([0, 0, 200]) vs sub-floor repeats on engine ([0, 24, 24]):
    # ratio=inf, spread=inf, and samples overlap -> suspect, not fail.
    side_a = [0.0, 0.0, 200 / 40_000]
    side_b = [0.0, 24 / 40_000, 24 / 40_000]
    row_overlap = mod.CellResult(
        "inf_overlap",
        side_a,
        side_b,
        0.0,
        24 / 40_000,
        mod.ratio_of(0.0, 24 / 40_000),
        mod.spread_of(side_a, side_b),
        {},
    )
    assert math.isinf(row_overlap.ratio) and math.isinf(row_overlap.spread)
    assert mod.verdict_of(row_overlap, 1.03) == "suspect"

    # Separated infinite ratio (every right repeat > 1.03 * 0.005) still fails.
    side_b_sep = [400 / 40_000] * 3
    row_sep = mod.CellResult(
        "inf_sep",
        side_a,
        side_b_sep,
        0.0,
        400 / 40_000,
        mod.ratio_of(0.0, 400 / 40_000),
        mod.spread_of(side_a, side_b_sep),
        {},
    )
    assert mod.verdict_of(row_sep, 1.03) == "fail"

    # Finite spread with infinite ratio fails because excess (inf) > spread.
    row_fin = mod.CellResult(
        "inf_finite_spread",
        [0.0, 0.0],
        [0.0, 3.0, 3.0],
        0.0,
        3.0,
        mod.ratio_of(0.0, 3.0),
        mod.spread_of([0.0, 0.0], [0.0, 3.0, 3.0]),
        {},
    )
    assert math.isfinite(row_fin.spread)
    assert mod.verdict_of(row_fin, 1.03) == "fail"

    # End-to-end CLI with --repeats 3 and jemalloc deltas [0, 0, 200] vs [0, 24, 24].
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(
        json.dumps(
            {
                "classic": {"je_by_decisions": {"20000": 1_000, "60000": [1_000, 1_000, 1_200]}},
                "engine": {"je_by_decisions": {"20000": 1_000, "60000": [1_000, 1_024, 1_024]}},
            }
        )
    )
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))
    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_inf_overlap"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "3",
            "--counters",
            "jemalloc",
            "--max-ratio",
            "1.03",
        ]
    )
    assert rc == 0
    tokens = _cell_result_tokens(capsys.readouterr().out, "grpc/round_robin/8/reports")
    assert "ratio=inf" in tokens and "spread=inf" in tokens and "verdict=suspect" in tokens


def test_results_json_labels_reversed_self_and_records_bench_args(mod, tmp_path, monkeypatch):
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(
        json.dumps(
            {
                "classic": {"je_per_decision": 2, "ns_per_decision": "111.1"},
                "engine": {"je_per_decision": 4, "ns_per_decision": "222.2"},
            }
        )
    )
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))

    out_rev = tmp_path / "out_rev"
    rc_rev = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(out_rev),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--paths",
            "engine,classic",
            "--repeats",
            "1",
            "--counters",
            "jemalloc",
            "--max-ratio",
            "1.00",
            "--bench-arg=--grow",
            "--bench-arg=64",
        ]
    )
    assert rc_rev == 0
    rec_rev = json.loads((out_rev / "results.json").read_text())
    assert rec_rev["bench_args"] == ["--grow", "64"]
    assert rec_rev["max_ratio"] == 1.0
    row_rev = rec_rev["rows"][0]
    assert row_rev["engine"] == 4.0
    assert row_rev["classic"] == 2.0
    assert row_rev["context"] == {"engine_ns": [222.2], "classic_ns": [111.1]}

    out_self = tmp_path / "out_self"
    rc_self = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(out_self),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--paths",
            "classic,classic",
            "--repeats",
            "1",
            "--counters",
            "jemalloc",
        ]
    )
    assert rc_self == 0
    row_self = json.loads((out_self / "results.json").read_text())["rows"][0]
    assert row_self["classic_a"] == 2.0
    assert row_self["classic_b"] == 2.0
    assert "engine" not in row_self
    assert row_self["context"] == {"classic_a_ns": [111.1], "classic_b_ns": [111.1]}


def test_bench_arg_cannot_override_no_drop_with_positional_false(
    mod, tmp_path, monkeypatch, capsys
):
    cell = mod.CellSpec("grpc", "round_robin", 8, True, "single")
    args = cell.bench_args("classic", 20_000, no_drop=True, extra=["false"])
    idx = args.index("--no-drop")
    assert args[idx : idx + 2] == ["--no-drop", "true"]

    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {}, "engine": {}}))
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))

    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_pos_false"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "jemalloc",
            "--bench-arg=false",
        ]
    )
    assert rc == 2
    assert "flag" in capsys.readouterr().err


def test_valgrind_counter_prefix_preserves_whitespace_path(mod, tmp_path, monkeypatch):
    log = Path("/tmp/bench results/x.valgrind.log")
    prefix = mod._counter_prefix("valgrind", log)
    assert f"--log-file={log}" in prefix

    tools = tmp_path / "tools"
    tools.mkdir()
    _make_fake_valgrind(tools)
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {}, "engine": {}}))
    tool_cfg = tmp_path / "tool.json"
    tool_cfg.write_text(json.dumps({"classic": {"per": 2500}, "engine": {"per": 2400}}))
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))
    monkeypatch.setenv("FAKE_TOOL_CFG", str(tool_cfg))

    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "bench results"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "valgrind",
        ]
    )
    assert rc == 0


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            fields = stat_path.read_text().rsplit(")", 1)[1].split()
            if fields and fields[0] in ("Z", "X"):
                return False
        except OSError:
            return False
    return True


@pytest.mark.skipif(
    sys.platform != "linux" or not Path("/proc/self/stat").is_file(),
    reason="requires Linux /proc process states",
)
def test_pid_is_alive_treats_zombie_as_dead():
    zombie = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        if not Path(f"/proc/{zombie.pid}/stat").is_file():
            pytest.skip("requires /proc/<pid>/stat")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and _pid_is_alive(zombie.pid):
            time.sleep(0.01)
        assert not _pid_is_alive(zombie.pid), "zombie process must not report alive"
    finally:
        zombie.wait(timeout=5.0)


def test_perf_timeout_kills_grandchild_process_group(mod, tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    tools.mkdir()
    _make_fake_perf(tools)
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {"sleep": 10.0}, "engine": {}}))
    pid_file = tmp_path / "grandchild.pid"
    tool_cfg = tmp_path / "tool.json"
    tool_cfg.write_text(json.dumps({"classic": {"per": 1000}, "engine": {"per": 1000}}))

    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))
    monkeypatch.setenv("FAKE_BENCH_PID_FILE", str(pid_file))
    monkeypatch.setenv("FAKE_TOOL_CFG", str(tool_cfg))

    started = time.monotonic()
    rc = mod.main(
        [
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_perf_to"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "perf",
            "--timeout",
            "0.5",
        ]
    )
    elapsed = time.monotonic() - started
    assert rc == 2
    assert elapsed < 3.0, f"timeout waited {elapsed:.2f}s instead of killing the bench early"
    assert pid_file.exists()
    grandchild = int(pid_file.read_text().strip())
    alive = True
    try:
        for _ in range(25):
            if not _pid_is_alive(grandchild):
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"grandchild pid {grandchild} survived perf timeout"
    finally:
        if alive:
            try:
                os.kill(grandchild, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _reset_term_signals() -> None:
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, signal.SIG_DFL)


def test_sigint_and_sigterm_kill_grandchild_process_group(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    _make_fake_perf(tools)
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    bench_cfg.write_text(json.dumps({"classic": {"sleep": 10.0}, "engine": {}}))
    tool_cfg = tmp_path / "tool.json"
    tool_cfg.write_text(json.dumps({"classic": {"per": 1000}, "engine": {"per": 1000}}))

    for sig, send_to_pgrp in (
        (signal.SIGINT, True),
        (signal.SIGTERM, False),
        (signal.SIGHUP, True),
        (signal.SIGQUIT, True),
    ):
        pid_file = tmp_path / f"grandchild_{sig.name}.pid"
        env = dict(
            os.environ,
            PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
            FAKE_BENCH_CFG=str(bench_cfg),
            FAKE_BENCH_LOG=str(tmp_path / f"bench_{sig.name}.log"),
            FAKE_BENCH_PID_FILE=str(pid_file),
            FAKE_TOOL_CFG=str(tool_cfg),
        )
        driver = subprocess.Popen(
            [
                sys.executable,
                str(SCRIPT),
                "--bin",
                str(bench),
                "--out",
                str(tmp_path / f"out_{sig.name}"),
                "--routes",
                "grpc",
                "--policies",
                "round_robin",
                "--sizes",
                "8",
                "--reports",
                "true",
                "--kinds",
                "single",
                "--repeats",
                "1",
                "--counters",
                "perf",
                "--timeout",
                "30",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
            preexec_fn=_reset_term_signals,
        )
        grandchild: int | None = None
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if pid_file.exists() and (raw := pid_file.read_text().strip()).isdigit():
                    grandchild = int(raw)
                    break
                time.sleep(0.02)
            assert grandchild is not None, f"grandchild pid never appeared for {sig.name}"
            assert _pid_is_alive(grandchild)

            sent_at = time.monotonic()
            if send_to_pgrp:
                os.killpg(driver.pid, sig)
            else:
                driver.send_signal(sig)
            driver.wait(timeout=3.0)
            elapsed = time.monotonic() - sent_at
            assert elapsed < 3.0
            if sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
                assert driver.returncode == 128 + sig
            else:
                assert driver.returncode != 0

            alive = True
            for _ in range(25):
                if not _pid_is_alive(grandchild):
                    alive = False
                    break
                time.sleep(0.02)
            assert not alive, f"grandchild pid {grandchild} survived {sig.name}"
        finally:
            if driver.poll() is None:
                try:
                    os.killpg(driver.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                driver.wait(timeout=5.0)
            if grandchild is not None and _pid_is_alive(grandchild):
                try:
                    os.kill(grandchild, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_sigint_kills_grandchild_after_counter_leader_exits(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    pid_file = tmp_path / "grandchild.pid"
    reparented_file = tmp_path / "grandchild.reparented"
    _write_exec(
        tools / "perf",
        f"#!{sys.executable}\n"
        + """import os, subprocess, sys, time
from pathlib import Path
args = sys.argv[1:]
cmd = args[args.index("--") + 1 :]
if cmd == ["true"]:
    print("12345,,instructions:u,100,100.00,,", file=sys.stderr)
    sys.exit(0)
subprocess.Popen(cmd, env=dict(os.environ, FAKE_LEADER_PID=str(os.getpid())))
pid_file = Path(os.environ["FAKE_BENCH_PID_FILE"])
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline and not pid_file.exists():
    time.sleep(0.01)
sys.exit(0)
""",
    )
    bench = _write_exec(
        tmp_path / "decision_paths",
        f"#!{sys.executable}\n"
        + """import os, time
from pathlib import Path
leader_pid = int(os.environ["FAKE_LEADER_PID"])
Path(os.environ["FAKE_BENCH_PID_FILE"]).write_text(str(os.getpid()))
deadline = time.monotonic() + 5.0
while os.getppid() == leader_pid and time.monotonic() < deadline:
    time.sleep(0.01)
if os.getppid() != leader_pid:
    Path(os.environ["FAKE_REPARENTED_FILE"]).write_text(str(os.getppid()))
time.sleep(10.0)
""",
    )
    env = dict(
        os.environ,
        PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
        FAKE_BENCH_PID_FILE=str(pid_file),
        FAKE_REPARENTED_FILE=str(reparented_file),
    )
    driver = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "--bin",
            str(bench),
            "--out",
            str(tmp_path / "out_leader_exit"),
            "--routes",
            "grpc",
            "--policies",
            "round_robin",
            "--sizes",
            "8",
            "--reports",
            "true",
            "--kinds",
            "single",
            "--repeats",
            "1",
            "--counters",
            "perf",
            "--timeout",
            "30",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
        preexec_fn=_reset_term_signals,
    )
    grandchild: int | None = None
    try:
        reparented = False
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pid_file.exists() and (raw := pid_file.read_text().strip()).isdigit():
                grandchild = int(raw)
            if (
                grandchild is not None
                and reparented_file.exists()
                and reparented_file.read_text().strip().isdigit()
            ):
                reparented = True
                break
            time.sleep(0.02)
        assert grandchild is not None, "grandchild pid never appeared"
        assert reparented, "grandchild was not reparented after counter leader exit"
        assert _pid_is_alive(grandchild)

        sent_at = time.monotonic()
        os.killpg(driver.pid, signal.SIGINT)
        driver.wait(timeout=3.0)
        assert time.monotonic() - sent_at < 3.0

        alive = True
        for _ in range(25):
            if not _pid_is_alive(grandchild):
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"grandchild pid {grandchild} survived SIGINT after leader exit"
    finally:
        if driver.poll() is None:
            try:
                os.killpg(driver.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            driver.wait(timeout=5.0)
        if grandchild is not None and _pid_is_alive(grandchild):
            try:
                os.kill(grandchild, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_verdict_exact_ratio_tolerance_passes_at_bar_and_fails_above(mod, tmp_path, monkeypatch):
    # 580 / 464 == 1.25 exactly, but (580/40000) / (464/40000) == 1.2500000000000002 in float64.
    a = mod.per_decision("jemalloc", 20_000, 60_000, 1_000, 1_464)
    b_eq = mod.per_decision("jemalloc", 20_000, 60_000, 1_000, 1_580)
    b_hi = mod.per_decision("jemalloc", 20_000, 60_000, 1_000, 1_581)
    assert mod.ratio_of(a, b_eq) > 1.25

    row_eq = mod.CellResult(
        "exact_bar", [a, a], [b_eq, b_eq], a, b_eq, mod.ratio_of(a, b_eq), 0.0, {}
    )
    row_hi = mod.CellResult(
        "above_bar", [a, a], [b_hi, b_hi], a, b_hi, mod.ratio_of(a, b_hi), 0.0, {}
    )
    assert mod.verdict_of(row_eq, 1.25) == "pass"
    assert mod.verdict_of(row_hi, 1.25) == "fail"

    # Overlapped repeat touching the bar (1.25 * 0.0116 = 0.014499999999999999) is suspect, not fail.
    b_top = mod.per_decision("jemalloc", 20_000, 60_000, 1_000, 1_620)
    med_b = (b_eq + b_top) / 2.0
    row_touch = mod.CellResult(
        "touch_bar",
        [a, a],
        [b_eq, b_top],
        a,
        med_b,
        mod.ratio_of(a, med_b),
        mod.spread_of([a, a], [b_eq, b_top]),
        {},
    )
    assert mod.verdict_of(row_touch, 1.25) == "suspect"

    # CLI check: 464 vs 580 passes --max-ratio 1.25; 464 vs 581 fails.
    bench = _make_fake_bench(tmp_path / "decision_paths")
    bench_cfg = tmp_path / "bench.json"
    monkeypatch.setenv("FAKE_BENCH_CFG", str(bench_cfg))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(tmp_path / "bench.log"))

    for engine_long, want_rc in ((1_580, 0), (1_581, 1)):
        bench_cfg.write_text(
            json.dumps(
                {
                    "classic": {"je_by_decisions": {"20000": 1_000, "60000": 1_464}},
                    "engine": {"je_by_decisions": {"20000": 1_000, "60000": engine_long}},
                }
            )
        )
        rc = mod.main(
            [
                "--bin",
                str(bench),
                "--out",
                str(tmp_path / f"out_bar_{engine_long}"),
                "--routes",
                "grpc",
                "--policies",
                "round_robin",
                "--sizes",
                "8",
                "--reports",
                "true",
                "--kinds",
                "single",
                "--repeats",
                "2",
                "--counters",
                "jemalloc",
                "--max-ratio",
                "1.25",
            ]
        )
        assert rc == want_rc


def test_build_decision_paths_sets_cargo_incremental_zero(mod, tmp_path, monkeypatch):
    seen: list[str | None] = []

    def fake_run_cargo(cmd):
        seen.append(os.environ.get("CARGO_INCREMENTAL"))
        return 0, [
            {
                "reason": "compiler-artifact",
                "target": {"name": "decision_paths", "kind": ["bench"]},
                "executable": str(tmp_path / "decision_paths"),
            }
        ]

    monkeypatch.setattr(mod.bench_gate, "run_cargo", fake_run_cargo)

    monkeypatch.setenv("CARGO_INCREMENTAL", "1")
    out = mod.build_decision_paths(tmp_path)
    assert out == tmp_path / "decision_paths"
    assert seen == ["0"]
    assert os.environ.get("CARGO_INCREMENTAL") == "1"

    monkeypatch.delenv("CARGO_INCREMENTAL", raising=False)
    mod.build_decision_paths(tmp_path)
    assert seen == ["0", "0"]
    assert "CARGO_INCREMENTAL" not in os.environ
