"""Tests for scripts/bench_scale.py: id selection, count_once integration, ratios, spreads, gates."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench_gate():
    return _load("bench_gate", SCRIPTS / "bench_gate.py")


@pytest.fixture(scope="module")
def mod(bench_gate):
    return _load("bench_scale", SCRIPTS / "bench_scale.py")


def _batches(per_iter: int, count: int = 4, cold_extra: int = 500) -> list[int]:
    return [per_iter + cold_extra] + [per_iter * (1 << i) for i in range(1, count)]


def _fake_bench(path: Path, bench_ids: list[str]) -> Path:
    lines = "\n".join(f"{bench_id}: benchmark" for bench_id in bench_ids)
    path.write_text(f"#!/bin/sh\ncat <<'EOF'\n{lines}\nEOF\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _fake_valgrind(bin_dir: Path, table_path: Path) -> Path:
    script = bin_dir / "valgrind"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, re, sys\n"
        f"table = json.loads(open({str(table_path)!r}).read())\n"
        "out_arg = next(a for a in sys.argv if a.startswith('--callgrind-out-file='))\n"
        "template = out_arg.split('=', 1)[1].replace('%p', str(os.getpid()))\n"
        "pattern = sys.argv[-1]\n"
        "bench_id = next(k for k in table if re.search(pattern, k))\n"
        "for idx, cost in enumerate(table[bench_id], start=1):\n"
        "    with open(f'{template}.{idx}', 'w') as fh:\n"
        "        fh.write(\n"
        "            'version: 1\\npositions: instr line\\nevents: Ir\\n'\n"
        "            'fn=(1) decision::decide\\n0x1000 0 3\\n'\n"
        "            'cfn=(2) <criterion::bencher::Bencher>::iter::<u64, decision::decide>\\n'\n"
        "            f'calls=1 0x2000 0\\n+2 0 {cost}\\n'\n"
        "            'fn=(2)\\n0x2000 0 9\\n'\n"
        "            'cfn=(3) <engine::Engine>::decide\\n'\n"
        "            f'calls=1 0x5240 0\\n+8 0 {cost}\\n'\n"
        "        )\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_reuses_bench_gate_count_once(mod, bench_gate):
    assert mod.count_once is bench_gate.count_once


def test_filter_decide_ids_across_five_engine_targets(mod):
    listed = {
        "decision": [
            "engine/view_build/8",
            "engine/view_build/64",
            "engine/view_build/512",
            "engine/decide/random/8",
            "engine/decide/random/64",
            "engine/decide/random/512",
            "engine/decide/manual_keyed_hit/8",
            "engine/decide/manual_keyed_miss/8",
            "engine/spec/parse_validate",
        ],
        "affinity": [
            "policy_affinity/view_build/8",
            "policy_affinity/decide/cache_aware/8",
            "policy_affinity/decide/cache_aware/64",
            "policy_affinity/decide/cache_aware/512",
        ],
        "power_of_two": [
            "engine/power_of_two/expected_wait/8",
            "engine/power_of_two/expected_wait/64",
            "engine/power_of_two/expected_wait/512",
            "engine/least_cost/sum/8",
            "engine/least_cost/sum/64",
            "engine/least_cost/sum/512",
        ],
        "prefix_hash": [
            "engine/prefix_hash/owner/8",
            "engine/prefix_hash/owner/64",
            "engine/prefix_hash/owner/512",
        ],
        "bucket": [
            "engine/decide/bucket/8",
            "engine/decide/bucket/64",
            "engine/decide/bucket/512",
            "engine/decide/bucket_prefill_joined/512",
            "engine/decide/bucket_prefill_two_rows/256",
        ],
    }
    sizes = (8, 64, 512)
    assert mod.filter_decide_ids("decision", listed["decision"], sizes) == [
        "engine/decide/random/8",
        "engine/decide/random/64",
        "engine/decide/random/512",
        "engine/decide/manual_keyed_hit/8",
        "engine/decide/manual_keyed_miss/8",
    ]
    assert mod.filter_decide_ids("affinity", listed["affinity"], sizes) == [
        "policy_affinity/decide/cache_aware/8",
        "policy_affinity/decide/cache_aware/64",
        "policy_affinity/decide/cache_aware/512",
    ]
    assert len(mod.filter_decide_ids("power_of_two", listed["power_of_two"], sizes)) == 6
    assert len(mod.filter_decide_ids("prefix_hash", listed["prefix_hash"], sizes)) == 3
    assert mod.filter_decide_ids("bucket", listed["bucket"], sizes) == [
        "engine/decide/bucket/8",
        "engine/decide/bucket/64",
        "engine/decide/bucket/512",
        "engine/decide/bucket_prefill_joined/512",
    ]
    # Single-operation mode (--sizes "") keeps non-sized ids for arbitrary Criterion targets.
    assert mod.filter_decide_ids(
        "encode_blocks",
        ["encode_blocks/short", "encode_blocks/long_words"],
        (),
        r"^encode_blocks/long_words$",
    ) == ["encode_blocks/long_words"]


def test_scale_ratios_and_unsteady_ids_reported_not_dropped(mod):
    raw = {
        # Flat drawing preset: per-candidate 512/64 ratio is 64/512 = 0.125.
        "engine/decide/random/8": [_batches(3000, 5), _batches(3000, 4)],
        "engine/decide/random/64": [_batches(3000, 4), _batches(3000, 4)],
        "engine/decide/random/512": [_batches(3000, 3), _batches(3000, 3)],
        # Linear full pass with 12-instr drift at 512 (spread 12/51206 = 0.000234 < LEVEL_COUNT).
        "engine/decide/least_load/8": [_batches(800), _batches(800)],
        "engine/decide/least_load/64": [_batches(6400), _batches(6400)],
        "engine/decide/least_load/512": [_batches(51200), _batches(51212)],
        # Super-linear row: 512 costs 10x of 64 -> per-candidate ratio 10/8 = 1.25.
        "policy_affinity/decide/cache_aware/8": [_batches(1000), _batches(1000)],
        "policy_affinity/decide/cache_aware/64": [_batches(8000), _batches(8000)],
        "policy_affinity/decide/cache_aware/512": [_batches(80000), _batches(80000)],
        # Unsteady single-size id (3.3% spread): kept and reported, never dropped.
        "engine/decide/manual_keyed_miss/8": [_batches(4000), _batches(4132)],
    }
    rows = mod.build_scale_rows(raw)
    by_family = {row.family: row for row in rows}
    assert by_family["engine/decide/random"].ratio == pytest.approx(0.125)
    assert by_family["engine/decide/random"].spread == pytest.approx(0.0)
    assert by_family["engine/decide/least_load"].ratio == pytest.approx(51206 / (8 * 6400))
    assert by_family["engine/decide/least_load"].spread == pytest.approx(12 / 51200)
    assert by_family["policy_affinity/decide/cache_aware"].ratio == pytest.approx(1.25)
    assert by_family["engine/decide/manual_keyed_miss"].ratio is None
    assert by_family["engine/decide/manual_keyed_miss"].spread == pytest.approx(132 / 4000)

    lines = mod.format_report(rows, (8, 64, 512))
    assert any(
        line.startswith("RESULT metric=instructions_a_candidate id=engine/decide/manual_keyed_miss")
        and "at8=4066.0 at64=- at512=- ratio=- spread=0.0330" in line
        for line in lines
    )
    assert any(
        line.startswith(
            "RESULT metric=instructions_a_candidate_largest id=policy_affinity/decide/cache_aware"
        )
        and "ratio=1.2500" in line
        for line in lines
    )
    assert "UNSTEADY count=1 level=0.0050 ids=engine/decide/manual_keyed_miss/8" in lines


def test_real_count_once_end_to_end_and_json_round_trip(mod, tmp_path, monkeypatch, capsys):
    ids = [
        "engine/decide/least_load/8",
        "engine/decide/least_load/64",
        "engine/decide/least_load/512",
    ]
    bench = _fake_bench(tmp_path / "decision", ids)
    table = tmp_path / "counts.json"
    table.write_text(
        json.dumps(
            {
                "engine/decide/least_load/8": _batches(1000),
                "engine/decide/least_load/64": _batches(8000),
                "engine/decide/least_load/512": _batches(64000),
            }
        )
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _fake_valgrind(fake_bin, table)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")

    out_json = tmp_path / "recorded.json"
    code = mod.main(
        [
            "--bin",
            f"decision={bench}",
            "--repeats",
            "2",
            "--out-json",
            str(out_json),
            "--max-ratio",
            "1.0",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert (
        "RESULT metric=instructions_a_candidate id=engine/decide/least_load "
        "at8=1000.0 at64=8000.0 at512=64000.0 ratio=1.0000 spread=0.0000"
    ) in out
    assert (
        "RESULT metric=instructions_a_candidate_largest id=engine/decide/least_load "
        "at8=1000.0 at64=8000.0 at512=64000.0 ratio=1.0000 spread=0.0000"
    ) in out

    # Replay the recorded counts without valgrind on PATH.
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    assert mod.main(["--from-json", str(out_json), "--max-ratio", "1.0"]) == 0
    assert capsys.readouterr().out == out


def test_two_sided_interleaving_equal_paths_and_planted_regression_gates(mod, tmp_path, capsys):
    base_bench = _fake_bench(
        tmp_path / "base_decision",
        ["engine/decide/least_load/64", "engine/decide/least_load/512"],
    )
    pr_bench = _fake_bench(
        tmp_path / "pr_decision",
        [
            "engine/decide/least_load/64",
            "engine/decide/least_load/512",
            "engine/decide/new_row/8",
        ],
    )
    calls: list[tuple[str, Path, Path]] = []

    def fake_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        side = "base" if binary.parent.parent.name == "base" else "pr"
        calls.append((side, binary, work))
        if bench_id == "engine/decide/least_load/64":
            return {"batches": _batches(6400 if side == "base" else 6720)}
        if bench_id == "engine/decide/least_load/512":
            return {"batches": _batches(51200 if side == "base" else 64000)}
        return {"batches": _batches(900)}

    args = mod.parse_args(
        [
            "--base-bin",
            f"decision={base_bench}",
            "--pr-bin",
            f"decision={pr_bench}",
            "--repeats",
            "2",
            "--work-dir",
            str(tmp_path / "work"),
            "--max-ratio",
            "1.0",
            "--max-change",
            "0.01",
        ]
    )
    code = mod.run(args, counter=fake_counter)
    assert code == 1
    out = capsys.readouterr().out
    # Odd repeat runs base first, even repeat runs pr first; new_row runs on pr only.
    assert [side for side, _, _ in calls[:4]] == ["base", "pr", "pr", "base"]
    assert [side for side, _, _ in calls[8:]] == ["pr", "pr"]
    assert len({len(str(binary)) for _, binary, _ in calls}) == 1
    assert len({len(str(work)) for _, _, work in calls}) == 1
    assert (
        "RESULT metric=instructions_per_decision id=engine/decide/least_load/64 "
        "main=6400.0 change=6720.0 pct=+5.00% spread=0.0000"
    ) in out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/least_load "
        "ratio=1.1905 max_ratio=1.0000 spread=0.0000"
    ) in out
    assert (
        "FAIL metric=instructions_per_decision id=engine/decide/least_load/64 "
        "main=6400.0 change=6720.0 pct=+5.00% max_change=+1.00% spread=0.0000"
    ) in out


def test_overlapping_two_sided_noise_does_not_trip_max_change(mod, tmp_path):
    recorded = tmp_path / "overlap.json"
    recorded.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "base": {"engine/decide/noisy/8": [_batches(1000), _batches(1080)]},
                    "pr": {"engine/decide/noisy/8": [_batches(1060), _batches(1120)]},
                },
            }
        )
    )
    assert mod.main(["--from-json", str(recorded), "--max-change", "0.01"]) == 0


def test_missing_valgrind_and_usage_errors_exit_2(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    assert mod.main(["--targets", "decision"]) == 2
    assert "valgrind is not on this host" in capsys.readouterr().err

    assert mod.main(["--repeats", "0"]) == 2
    assert mod.main(["--sizes", "eight"]) == 2
    assert mod.main(["--filter", "(unclosed"]) == 2
    dummy = _fake_bench(tmp_path / "b", ["engine/decide/a/8"])
    assert mod.main(["--base-bin", f"decision={dummy}"]) == 2
    assert mod.main(["--list", "--bin", f"decision={dummy}", "--filter", "^none$"]) == 2


def test_non_positive_counts_and_missing_sizes_fail_gates(mod, tmp_path, capsys):
    with pytest.raises(ValueError, match="positive"):
        mod.summarize_batches("engine/decide/a/8", [[100, 0, 0], [100, 0, 0]])
    with pytest.raises(ValueError, match="positive"):
        mod.summarize_batches("engine/decide/a/8", [[100, -5], [100, -5]])
    dummy = _fake_bench(tmp_path / "zero_bin", ["engine/decide/a/8"])
    with pytest.raises(RuntimeError, match="positive"):
        mod.count_plan(
            {"pr": {"decision": dummy}},
            [("decision", "engine/decide/a/8", ("pr",))],
            1,
            tmp_path / "w",
            tmp_path,
            None,
            10.0,
            counter=lambda *a: {"batches": [100, 0]},
        )

    zero_json = tmp_path / "zero.json"
    zero_json.write_text(
        json.dumps({"sizes": [8, 64, 512], "counts": {"pr": {"engine/decide/a/8": [[10, 0]]}}})
    )
    assert mod.main(["--from-json", str(zero_json), "--max-ratio", "1.0"]) == 2

    # Multi-size family missing 512 must fail --max-ratio alongside a healthy family.
    missing_size = tmp_path / "missing_size.json"
    missing_size.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "pr": {
                        "engine/decide/least_load/8": [_batches(1000), _batches(1000)],
                        "engine/decide/least_load/64": [_batches(8000), _batches(8000)],
                        "engine/decide/least_load/512": [_batches(64000), _batches(64000)],
                        "engine/decide/all_vetoed/8": [_batches(1200), _batches(1200)],
                        "engine/decide/all_vetoed/64": [_batches(9000), _batches(9000)],
                    }
                },
            }
        )
    )
    assert mod.main(["--from-json", str(missing_size), "--max-ratio", "1.0"]) == 1
    out = capsys.readouterr().out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/all_vetoed "
        "reason=missing_size missing=512 max_ratio=1.0000"
    ) in out

    # Vacuous run with zero computed ratios must fail --max-ratio.
    assert (
        mod.main(["--from-json", str(missing_size), "--filter", "/64$", "--max-ratio", "1.0"]) == 1
    )
    assert "reason=no_ratios_measured" in capsys.readouterr().out

    # Fewer than two sizes cannot evaluate --max-ratio.
    assert mod.main(["--sizes", "64", "--max-ratio", "1.0"]) == 2


def test_two_sided_missing_pr_id_zero_base_and_max_change_without_base(mod, tmp_path, capsys):
    # --max-change with no base side must refuse to run (exit 2).
    single = tmp_path / "single.json"
    single.write_text(
        json.dumps(
            {"sizes": [8, 64, 512], "counts": {"pr": {"engine/decide/a/8": [_batches(1000)]}}}
        )
    )
    assert mod.main(["--from-json", str(single), "--max-change", "0.01"]) == 2
    assert mod.main(["--targets", "decision", "--max-change", "0.01"]) == 2

    # Two-sided live run where base has /512 and pr dropped it must fail both gates.
    base_bench = _fake_bench(
        tmp_path / "base_decision",
        ["engine/decide/least_load/64", "engine/decide/least_load/512"],
    )
    pr_bench = _fake_bench(tmp_path / "pr_decision", ["engine/decide/least_load/64"])

    def fake_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        return {"batches": _batches(8000 if bench_id.endswith("/64") else 64000)}

    args = mod.parse_args(
        [
            "--base-bin",
            f"decision={base_bench}",
            "--pr-bin",
            f"decision={pr_bench}",
            "--repeats",
            "2",
            "--max-ratio",
            "1.0",
            "--max-change",
            "0.01",
        ]
    )
    assert mod.run(args, counter=fake_counter) == 1
    out = capsys.readouterr().out
    assert "id=engine/decide/least_load/512 main=64000.0 change=- pct=-" in out
    assert (
        "FAIL metric=instructions_per_decision id=engine/decide/least_load/512 reason=missing_on_pr"
        in out
    )
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/least_load reason=missing_size"
        in out
    )

    # --from-json with a base-only id also fails.
    dropped = tmp_path / "dropped.json"
    dropped.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "base": {
                        "engine/decide/a/64": [_batches(8000), _batches(8000)],
                        "engine/decide/a/512": [_batches(64000), _batches(64000)],
                    },
                    "pr": {"engine/decide/a/64": [_batches(8000), _batches(8000)]},
                },
            }
        )
    )
    assert mod.main(["--from-json", str(dropped), "--max-change", "0.01"]) == 1
    assert "reason=missing_on_pr" in capsys.readouterr().out

    # Zero-base positive-pr regression fails --max-change matching bench_gate.judge.
    zero_base = mod.CountSummary("engine/decide/zero/8", [0.0, 0.0], 0.0, 0.0)
    pos_pr = mod.CountSummary("engine/decide/zero/8", [10.0, 10.0], 10.0, 0.0)
    row = mod.CompareRow(
        "engine/decide/zero/8",
        zero_base,
        pos_pr,
        mod.Row("engine/decide/zero/8", [0.0, 0.0], [10.0, 10.0], None),
        0.0,
    )
    failures = mod.check_gates([], [row], None, 0.01)
    assert len(failures) == 1
    assert "FAIL metric=instructions_per_decision id=engine/decide/zero/8" in failures[0]


def test_unsteady_detection_uses_differs_at_across_warm_batches_and_both_sides(
    mod, bench_gate, tmp_path, capsys
):
    assert mod.differs_at is bench_gate.differs_at

    # Divergence on earlier warm batch 2 while batch 3 matches.
    earlier = mod.summarize_batches(
        "engine/decide/a/8", [[100, 200, 400, 800], [100, 200, 999, 800]]
    )
    assert earlier.spread == pytest.approx(599 / 400)

    # Divergence on deeper batch 3 hidden past a shorter repeat.
    deeper = mod.summarize_batches(
        "engine/decide/b/8",
        [[100, 200, 400], [100, 200, 400, 800], [100, 200, 400, 1600]],
    )
    assert deeper.spread == pytest.approx(1.0)

    # Unsteady base id and unsteady non-sized id must both appear by exact bench_id.
    recorded = tmp_path / "unsteady.json"
    recorded.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "base": {
                        "engine/decide/base_wobble/8": [[100, 200, 400], [100, 200, 500]],
                        "encode_blocks/long_words": [_batches(1000), _batches(1000)],
                    },
                    "pr": {
                        "engine/decide/base_wobble/8": [_batches(200), _batches(200)],
                        "encode_blocks/long_words": [[100, 200, 400], [100, 200, 500]],
                    },
                },
            }
        )
    )
    assert mod.main(["--from-json", str(recorded)]) == 0
    out = capsys.readouterr().out
    assert (
        "UNSTEADY count=2 level=0.0050 ids=encode_blocks/long_words,engine/decide/base_wobble/8"
    ) in out


def test_single_operation_mode_prints_non_sized_ids_end_to_end(mod, tmp_path, capsys):
    bench = _fake_bench(tmp_path / "encode_blocks", ["encode_blocks/long_words"])

    def fake_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        return {"batches": _batches(171043)}

    args = mod.parse_args(["--bin", f"encode_blocks={bench}", "--sizes", "", "--repeats", "2"])
    assert mod.run(args, counter=fake_counter) == 0
    out = capsys.readouterr().out
    assert (
        "RESULT metric=instructions_per_decision id=encode_blocks/long_words "
        "value=171043.0 spread=0.0000"
    ) in out

    # Two-sided mode also reports a new PR-only non-sized id instead of dropping it.
    base_bench = _fake_bench(tmp_path / "base_tok", ["encode_blocks/long_words"])
    pr_bench = _fake_bench(
        tmp_path / "pr_tok", ["encode_blocks/long_words", "encode_blocks/new_op"]
    )
    args2 = mod.parse_args(
        [
            "--base-bin",
            f"encode_blocks={base_bench}",
            "--pr-bin",
            f"encode_blocks={pr_bench}",
            "--sizes",
            "",
            "--repeats",
            "2",
        ]
    )
    assert mod.run(args2, counter=fake_counter) == 0
    out2 = capsys.readouterr().out
    assert (
        "RESULT metric=instructions_per_decision id=encode_blocks/new_op "
        "main=- change=171043.0 pct=- spread=0.0000 status=new"
    ) in out2


def test_two_sided_copies_binaries_to_equal_paths_and_isolates_cargo_profiles(
    mod, bench_gate, tmp_path, monkeypatch
):
    assert mod.copy_binary is bench_gate.copy_binary
    base_bench = _fake_bench(tmp_path / "very_long_base_decision_name", ["engine/decide/a/8"])
    pr_bench = _fake_bench(tmp_path / "pr", ["engine/decide/a/8"])
    seen_bins: list[Path] = []

    def fake_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        assert binary.is_file()
        seen_bins.append(binary)
        return {"batches": _batches(1000)}

    work_dir = tmp_path / "work"
    args = mod.parse_args(
        [
            "--base-bin",
            f"decision={base_bench}",
            "--pr-bin",
            f"decision={pr_bench}",
            "--repeats",
            "2",
            "--work-dir",
            str(work_dir),
        ]
    )
    assert mod.run(args, counter=fake_counter) == 0
    assert len({len(str(path)) for path in seen_bins}) == 1
    assert all(work_dir in path.parents for path in seen_bins)
    assert all(not path.exists() for path in seen_bins)

    # Two-checkout cargo builds must use distinct isolated profiles and copy base before pr builds.
    base_dir = tmp_path / "checkout_base"
    pr_dir = tmp_path / "checkout_pr"
    base_dir.mkdir()
    pr_dir.mkdir()
    shared_exe = _fake_bench(tmp_path / "shared_target_exe", ["engine/decide/a/8"])
    cargo_cmds: list[list[str]] = []

    def fake_run(
        cmd, cwd=None, stdout=None, stderr=None, capture_output=False, text=False, check=False
    ):
        if cmd[0] == "cargo":
            cargo_cmds.append(cmd)
            if len(cargo_cmds) == 2:
                # Base binary must already be staged before pr builds.
                assert (work_dir / "base" / "bin" / "decision").is_file()
            msg = json.dumps(
                {
                    "reason": "compiler-artifact",
                    "target": {"name": "decision", "kind": ["bench"]},
                    "executable": str(shared_exe),
                }
            )
            return type("P", (), {"returncode": 0, "stdout": msg + "\n", "stderr": ""})()
        return type(
            "P", (), {"returncode": 0, "stdout": "engine/decide/a/8: benchmark\n", "stderr": ""}
        )()

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    args_build = mod.parse_args(
        [
            "--targets",
            "decision",
            "--base",
            str(base_dir),
            "--pr",
            str(pr_dir),
            "--work-dir",
            str(work_dir),
            "--repeats",
            "1",
        ]
    )
    assert mod.run(args_build, counter=fake_counter) == 0
    assert len(cargo_cmds) == 2
    profiles = [cmd[cmd.index("--profile") + 1] for cmd in cargo_cmds]
    assert len(set(profiles)) == 2


def test_malformed_json_duplicate_targets_and_conflicting_flags_exit_2(mod, bench_gate, tmp_path):
    assert mod.Row is bench_gate.Row
    assert mod.judge is bench_gate.judge

    bad_sizes = tmp_path / "bad_sizes.json"
    bad_sizes.write_text(
        json.dumps({"sizes": [0, 64], "counts": {"pr": {"engine/decide/a/64": [_batches(1000)]}}})
    )
    assert mod.main(["--from-json", str(bad_sizes)]) == 2

    null_base = tmp_path / "null_base.json"
    null_base.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {"base": None, "pr": {"engine/decide/a/8": [_batches(1000)]}},
            }
        )
    )
    assert mod.main(["--from-json", str(null_base)]) == 2

    dummy = _fake_bench(tmp_path / "b", ["engine/decide/a/8"])
    assert (
        mod.main(
            [
                "--base",
                str(tmp_path),
                "--base-bin",
                f"decision={dummy}",
                "--pr-bin",
                f"decision={dummy}",
            ]
        )
        == 2
    )
    assert mod.main(["--pr", str(tmp_path), "--bin", f"decision={dummy}"]) == 2
    assert mod.main(["--from-json", str(bad_sizes), "--list"]) == 2
    assert mod.parse_targets("decision,decision,bucket") == ["decision", "bucket"]


def test_rejects_non_plain_target_names_before_staging(mod, tmp_path):
    base_bench = _fake_bench(tmp_path / "base_decision", ["engine/decide/a/8"])
    pr_bench = _fake_bench(tmp_path / "pr_decision", ["engine/decide/a/8"])
    sentinel = tmp_path / "shared_target"
    sentinel.write_text("original")

    code = mod.main(
        [
            "--base-bin",
            f"{sentinel}={base_bench}",
            "--pr-bin",
            f"{sentinel}={pr_bench}",
            "--list",
        ]
    )
    assert code == 2
    assert sentinel.read_text() == "original"

    for bad in ("../escape", "sub/decision", ".", "..", r"sub\decision"):
        with pytest.raises(ValueError, match="plain filename"):
            mod.parse_bin_specs([f"{bad}={base_bench}"])
        with pytest.raises(ValueError, match="plain filename"):
            mod.parse_targets(bad)
    with pytest.raises(ValueError, match="plain filename"):
        mod._stage({str(sentinel): base_bench}, tmp_path / "work", "base")
    assert sentinel.read_text() == "original"


def test_rejects_duplicate_bench_ids_across_targets(mod, tmp_path):
    base_a = _fake_bench(tmp_path / "base_a", ["engine/decide/dup/8"])
    base_b = _fake_bench(tmp_path / "base_b", ["engine/decide/dup/8"])
    pr_a = _fake_bench(tmp_path / "pr_a", ["engine/decide/dup/8"])
    pr_b = _fake_bench(tmp_path / "pr_b", ["engine/decide/dup/8"])
    calls: list[tuple[str, str]] = []

    def fake_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        side = "base" if binary.parent.parent.name == "base" else "pr"
        calls.append((binary.name, bench_id))
        per_iter = 200 if side == "pr" and binary.name == "a" else 100
        return {"batches": _batches(per_iter)}

    args = mod.parse_args(
        [
            "--base-bin",
            f"a={base_a}",
            "--base-bin",
            f"b={base_b}",
            "--pr-bin",
            f"a={pr_a}",
            "--pr-bin",
            f"b={pr_b}",
            "--repeats",
            "2",
            "--max-change",
            "0.01",
        ]
    )
    with pytest.raises(RuntimeError, match="duplicate bench ids"):
        mod.run(args, counter=fake_counter)
    assert calls == []
    assert mod.main(["--bin", f"a={pr_a}", "--bin", f"b={pr_b}", "--list"]) == 2

    with pytest.raises(RuntimeError, match="duplicate bench ids"):
        mod.count_plan(
            {"pr": {"a": pr_a, "b": pr_b}},
            [("a", "engine/decide/dup/8", ("pr",)), ("b", "engine/decide/dup/8", ("pr",))],
            1,
            tmp_path / "w",
            tmp_path,
            None,
            10.0,
            counter=fake_counter,
        )


def test_from_json_honors_explicit_sizes_for_filtering_and_ratio(mod, tmp_path, capsys):
    recorded = tmp_path / "recorded.json"
    recorded.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "pr": {
                        "engine/decide/a/8": [_batches(100), _batches(100)],
                        "engine/decide/a/64": [_batches(1600), _batches(1600)],
                        "engine/decide/a/512": [_batches(6400), _batches(6400)],
                    }
                },
            }
        )
    )
    assert mod.main(["--from-json", str(recorded), "--sizes", "8,64", "--max-ratio", "1.0"]) == 1
    out = capsys.readouterr().out
    assert "at8=100.0 at64=1600.0 ratio=2.0000" in out
    assert "at512=" not in out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/a ratio=2.0000 max_ratio=1.0000"
        in out
    )

    assert mod.main(["--from-json", str(recorded), "--max-ratio", "1.0"]) == 0
    assert "ratio=0.5000" in capsys.readouterr().out

    assert mod.main(["--from-json", str(recorded), "--sizes", "16,32"]) == 2
    assert mod.main(["--from-json", str(recorded), "--sizes", ""]) == 0
    single_out = capsys.readouterr().out
    assert (
        "RESULT metric=instructions_per_decision id=engine/decide/a/64 value=1600.0" in single_out
    )

    two_sided = tmp_path / "two_sided.json"
    two_sided.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "base": {
                        "engine/decide/a/8": [_batches(100), _batches(100)],
                        "engine/decide/a/64": [_batches(800), _batches(800)],
                        "engine/decide/a/512": [_batches(6400), _batches(6400)],
                    },
                    "pr": {
                        "engine/decide/a/8": [_batches(100), _batches(100)],
                        "engine/decide/a/64": [_batches(800), _batches(800)],
                    },
                },
            }
        )
    )
    assert (
        mod.main(
            [
                "--from-json",
                str(two_sided),
                "--sizes",
                "8,64",
                "--max-ratio",
                "1.0",
                "--max-change",
                "0.01",
            ]
        )
        == 0
    )
    two_out = capsys.readouterr().out
    assert "engine/decide/a/512" not in two_out
    assert "at8=100.0 at64=800.0 ratio=1.0000" in two_out


def test_two_sided_spread_checks_selected_comparison_batch_and_full_length(mod):
    base = {"engine/decide/a/8": [[150, 200], [150, 200]]}
    pr = {"engine/decide/a/8": [[150, 200, 400], [150, 240, 401]]}

    rows = mod.build_compare_rows(base, pr)
    assert rows[0].spread == pytest.approx(0.2)
    lines = mod.format_report([], (8, 64, 512), rows)
    assert any("id=engine/decide/a/8" in line and "spread=0.2000" in line for line in lines)
    assert "UNSTEADY count=1 level=0.0050 ids=engine/decide/a/8" in lines

    # Deeper divergence past the common comparison batch is still retained.
    pr_deep = {"engine/decide/a/8": [[150, 200, 400], [150, 200, 500]]}
    assert mod.build_compare_rows(base, pr_deep)[0].spread == pytest.approx(0.25)


def test_failed_count_keeps_temp_work_dir_with_log_and_cleans_on_success(mod, tmp_path):
    bench = _fake_bench(tmp_path / "decision", ["engine/decide/a/8"])
    seen_logs: list[Path] = []
    seen_bins: list[Path] = []

    def failing_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        work.mkdir(parents=True, exist_ok=True)
        log = work / "count.log"
        log.write_text("valgrind boom\n")
        seen_logs.append(log)
        seen_bins.append(binary)
        raise RuntimeError(f"the count exited with 1; see {log}")

    args = mod.parse_args(["--bin", f"decision={bench}", "--repeats", "1"])
    kept_root: Path | None = None
    try:
        with pytest.raises(RuntimeError, match="logs kept in") as exc_info:
            mod.run(args, counter=failing_counter)
        assert len(seen_logs) == 1
        assert seen_logs[0].is_file()
        assert seen_logs[0].read_text() == "valgrind boom\n"
        assert not seen_bins[0].exists()
        kept_root = seen_bins[0].parents[2]
        assert str(kept_root) in str(exc_info.value)
    finally:
        if kept_root is not None and kept_root.exists():
            mod.shutil.rmtree(kept_root, ignore_errors=True)

    # A successful run without --work-dir removes its temporary directory.
    ok_roots: list[Path] = []

    def ok_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        ok_roots.append(binary.parents[2])
        return {"batches": _batches(1000)}

    assert mod.run(args, counter=ok_counter) == 0
    assert len(ok_roots) == 1 and not ok_roots[0].exists()


def test_report_only_two_sided_missing_pr_id_fails(mod, tmp_path, capsys):
    dropped = tmp_path / "dropped.json"
    dropped.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "base": {
                        "engine/decide/a/64": [_batches(8000), _batches(8000)],
                        "engine/decide/a/512": [_batches(64000), _batches(64000)],
                    },
                    "pr": {"engine/decide/a/64": [_batches(8000), _batches(8000)]},
                },
            }
        )
    )
    assert mod.main(["--from-json", str(dropped)]) == 1
    out = capsys.readouterr().out
    assert "id=engine/decide/a/512 main=64000.0 change=- pct=-" in out
    assert "status=missing" in out
    assert (
        "FAIL metric=instructions_per_decision id=engine/decide/a/512 reason=missing_on_pr" in out
    )


def test_explicit_size_and_regex_filtering_preserves_missing_size_gate(mod, tmp_path, capsys):
    missing_size = tmp_path / "missing_size.json"
    missing_size.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "pr": {
                        "engine/decide/least_load/8": [_batches(1000), _batches(1000)],
                        "engine/decide/least_load/64": [_batches(8000), _batches(8000)],
                        "engine/decide/least_load/512": [_batches(64000), _batches(64000)],
                        "engine/decide/all_vetoed/8": [_batches(1200), _batches(1200)],
                        "engine/decide/all_vetoed/64": [_batches(9000), _batches(9000)],
                        "engine/decide/manual_keyed_hit/8": [_batches(500), _batches(500)],
                        "engine/decide/bucket_prefill_joined/512": [
                            _batches(5000),
                            _batches(5000),
                        ],
                    }
                },
            }
        )
    )
    assert (
        mod.main(["--from-json", str(missing_size), "--sizes", "64,512", "--max-ratio", "1.0"]) == 1
    )
    out = capsys.readouterr().out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/all_vetoed "
        "reason=missing_size missing=512 max_ratio=1.0000"
    ) in out
    assert "FAIL metric=instructions_a_candidate id=engine/decide/bucket_prefill_joined" not in out

    # Requesting sizes 8,64 where all_vetoed has both sizes still passes, and single-size rows pass.
    assert (
        mod.main(["--from-json", str(missing_size), "--sizes", "8,64", "--max-ratio", "1.0"]) == 0
    )
    capsys.readouterr()

    # Narrowing a multi-size family to one size via --filter also fails --max-ratio.
    assert (
        mod.main(
            [
                "--from-json",
                str(missing_size),
                "--filter",
                r"least_load|all_vetoed/64$",
                "--max-ratio",
                "1.0",
            ]
        )
        == 1
    )
    filter_out = capsys.readouterr().out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/all_vetoed "
        "reason=missing_size missing=512 max_ratio=1.0000"
    ) in filter_out

    # Live --sizes 64,512 fails the incomplete multi-size family and preserves it in --out-json.
    bench = _fake_bench(
        tmp_path / "decision",
        [
            "engine/decide/least_load/8",
            "engine/decide/least_load/64",
            "engine/decide/least_load/512",
            "engine/decide/all_vetoed/8",
            "engine/decide/all_vetoed/64",
            "engine/decide/bucket_prefill_joined/512",
        ],
    )
    costs = {
        "engine/decide/least_load/64": 8000,
        "engine/decide/least_load/512": 64000,
        "engine/decide/all_vetoed/64": 9000,
        "engine/decide/bucket_prefill_joined/512": 5000,
    }

    def fake_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        return {"batches": _batches(costs[bench_id])}

    recorded = tmp_path / "live_64_512.json"
    args = mod.parse_args(
        [
            "--bin",
            f"decision={bench}",
            "--sizes",
            "64,512",
            "--repeats",
            "2",
            "--out-json",
            str(recorded),
            "--max-ratio",
            "1.0",
        ]
    )
    assert mod.run(args, counter=fake_counter) == 1
    live_out = capsys.readouterr().out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/all_vetoed "
        "reason=missing_size missing=512 max_ratio=1.0000"
    ) in live_out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/bucket_prefill_joined"
        not in live_out
    )

    assert mod.main(["--from-json", str(recorded), "--max-ratio", "1.0"]) == 1
    assert capsys.readouterr().out == live_out

    bad_multi = tmp_path / "bad_multi.json"
    bad_multi.write_text(
        json.dumps(
            {
                "sizes": [64, 512],
                "multi_size_families": [""],
                "counts": {"pr": {"engine/decide/a/64": [_batches(1000)]}},
            }
        )
    )
    assert mod.main(["--from-json", str(bad_multi)]) == 2


def test_two_sided_single_size_change_does_not_classify_as_multi_size(mod, tmp_path, capsys):
    replay = tmp_path / "single_size_changed.json"
    replay.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "base": {
                        "engine/decide/least_load/64": [_batches(8000), _batches(8000)],
                        "engine/decide/least_load/512": [_batches(64000), _batches(64000)],
                        "engine/decide/bucket_prefill_two_rows/256": [
                            _batches(4000),
                            _batches(4000),
                        ],
                    },
                    "pr": {
                        "engine/decide/least_load/64": [_batches(8000), _batches(8000)],
                        "engine/decide/least_load/512": [_batches(64000), _batches(64000)],
                        "engine/decide/bucket_prefill_two_rows/512": [
                            _batches(8000),
                            _batches(8000),
                        ],
                    },
                },
            }
        )
    )
    assert mod.main(["--from-json", str(replay), "--sizes", "64,512", "--max-ratio", "1.0"]) == 0
    out = capsys.readouterr().out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/bucket_prefill_two_rows" not in out
    )

    base_bench = _fake_bench(
        tmp_path / "base_decision",
        [
            "engine/decide/least_load/64",
            "engine/decide/least_load/512",
            "engine/decide/bucket_prefill_two_rows/256",
        ],
    )
    pr_bench = _fake_bench(
        tmp_path / "pr_decision",
        [
            "engine/decide/least_load/64",
            "engine/decide/least_load/512",
            "engine/decide/bucket_prefill_two_rows/512",
        ],
    )
    costs = {
        "engine/decide/least_load/64": 8000,
        "engine/decide/least_load/512": 64000,
        "engine/decide/bucket_prefill_two_rows/512": 8000,
    }

    def fake_counter(binary, work, cwd, gates, extra_args, bench_id, cpu, bound):
        return {"batches": _batches(costs[bench_id])}

    recorded = tmp_path / "live_two_sided.json"
    args = mod.parse_args(
        [
            "--base-bin",
            f"decision={base_bench}",
            "--pr-bin",
            f"decision={pr_bench}",
            "--sizes",
            "64,512",
            "--repeats",
            "2",
            "--out-json",
            str(recorded),
            "--max-ratio",
            "1.0",
        ]
    )
    assert mod.run(args, counter=fake_counter) == 0
    live_out = capsys.readouterr().out
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/bucket_prefill_two_rows"
        not in live_out
    )
    saved = json.loads(recorded.read_text())
    assert saved.get("multi_size_families") == ["engine/decide/least_load"]
    assert mod.main(["--from-json", str(recorded), "--max-ratio", "1.0"]) == 0
    assert capsys.readouterr().out == live_out

    # A family multi-size on base alone still trips missing_size when narrowed on PR.
    base_multi = tmp_path / "base_multi.json"
    base_multi.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "base": {
                        "engine/decide/least_load/64": [_batches(8000), _batches(8000)],
                        "engine/decide/least_load/512": [_batches(64000), _batches(64000)],
                        "engine/decide/all_vetoed/8": [_batches(1200), _batches(1200)],
                        "engine/decide/all_vetoed/64": [_batches(9000), _batches(9000)],
                    },
                    "pr": {
                        "engine/decide/least_load/64": [_batches(8000), _batches(8000)],
                        "engine/decide/least_load/512": [_batches(64000), _batches(64000)],
                        "engine/decide/all_vetoed/64": [_batches(9000), _batches(9000)],
                    },
                },
            }
        )
    )
    assert (
        mod.main(["--from-json", str(base_multi), "--sizes", "64,512", "--max-ratio", "1.0"]) == 1
    )
    assert (
        "FAIL metric=instructions_a_candidate id=engine/decide/all_vetoed "
        "reason=missing_size missing=512 max_ratio=1.0000"
    ) in capsys.readouterr().out


def test_non_decimal_unicode_digit_suffix_does_not_fail_split_or_replay(mod, tmp_path, capsys):
    assert mod.split_bench_id("bench/²") is None
    with pytest.raises(ValueError, match="positive integer"):
        mod.parse_sizes("²")

    recorded = tmp_path / "unicode_suffix.json"
    recorded.write_text(
        json.dumps(
            {
                "sizes": [8, 64, 512],
                "counts": {
                    "pr": {
                        "bench/²": [_batches(1000), _batches(1000)],
                        "engine/decide/a/8": [_batches(2000), _batches(2000)],
                    }
                },
            }
        )
    )
    assert mod.main(["--from-json", str(recorded), "--sizes", ""]) == 0
    assert (
        "RESULT metric=instructions_per_decision id=bench/² value=1000.0" in capsys.readouterr().out
    )
    assert mod.main(["--from-json", str(recorded), "--filter", r"^engine/"]) == 0
    out = capsys.readouterr().out
    assert "id=engine/decide/a" in out
    assert "bench/²" not in out
