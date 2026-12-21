"""Contracts for `.github/workflows/benchmark-grand-central-perf.yml`."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "benchmark-grand-central-perf.yml"
CELLS_RS = ROOT / "crates" / "grand_central_perf" / "src" / "cells.rs"
LAYOUT_TEST = "crates/grand_central_perf/tests/test_layout.py"
STEP_NAME = "Check that planted strings move no count"


def glob_matches(path: str, pattern: str) -> bool:
    regex = "^"
    i = 0
    while i < len(pattern):
        if pattern[i : i + 3] == "**/":
            regex += "(?:.*/)?"
            i += 3
        elif pattern[i : i + 2] == "**":
            regex += ".*"
            i += 2
        elif pattern[i] == "*":
            regex += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            regex += "[^/]"
            i += 1
        else:
            regex += re.escape(pattern[i])
            i += 1
    return re.match(regex + "$", path) is not None


def load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def layout_step(workflow: dict) -> tuple[list[dict], int, dict]:
    steps = workflow["jobs"]["measure"]["steps"]
    matches = [(i, step) for i, step in enumerate(steps) if step.get("name") == STEP_NAME]
    assert len(matches) == 1, f"expected one {STEP_NAME!r} step in measure, found {len(matches)}"
    index, step = matches[0]
    return steps, index, step


def load_layout_module():
    spec = importlib.util.spec_from_file_location(
        "grand_central_perf_test_layout", ROOT / LAYOUT_TEST
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_github_output(path: Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    if not path.is_file():
        return outputs
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            outputs[key] = value
    return outputs


def run_judge_step(
    judge_run: str,
    out_dir: Path,
    *,
    layout_outcome: str,
    layout_verdict: str,
    measure_outcome: str,
    gate_rc: str = "",
) -> subprocess.CompletedProcess:
    rendered = (
        judge_run.replace("${{ steps.layout.outcome }}", layout_outcome)
        .replace("${{ steps.layout.outputs.verdict }}", layout_verdict)
        .replace("${{ steps.measure.outcome }}", measure_outcome)
        .replace("${{ steps.measure.outputs.gate_rc }}", gate_rc)
    )
    return subprocess.run(
        ["bash", "-e", "-c", rendered],
        cwd=ROOT,
        env={**os.environ, "OUT": str(out_dir)},
        capture_output=True,
        text=True,
    )


def eval_js_condition(expr: str, *, summary_present: bool) -> bool:
    def eval_atom(atom: str) -> bool:
        atom = atom.strip()
        if atom == "read('summary.md') === ''":
            return not summary_present
        m = re.fullmatch(r"'([^']*)'\s*(===|!==)\s*'([^']*)'", atom)
        assert m is not None, f"unexpected comment condition atom: {atom!r}"
        left, op, right = m.groups()
        return (left == right) if op == "===" else (left != right)

    return any(all(eval_atom(atom) for atom in clause.split("&&")) for clause in expr.split("||"))


def evaluate_comment_branch(
    comment_script: str,
    *,
    layout_outcome: str,
    layout_verdict: str,
    measure_outcome: str,
    summary_present: bool = False,
) -> tuple[str, str]:
    match = re.search(
        r"let body;\n\s*if\s*\(([^\n]+)\)\s*\{\n(.*?)\n\s*\}\s*else\s+if\s*\(([^\n]+)\)\s*\{\n(.*?)\n\s*\}\s*else\s*\{",
        comment_script,
        re.DOTALL,
    )
    assert match is not None, "could not parse comment script if/else-if/else structure"
    first_cond, first_body, second_cond, second_body = match.groups()

    def substitute(text: str) -> str:
        return (
            text.replace("${{ steps.layout.outcome }}", layout_outcome)
            .replace("${{ steps.layout.outputs.verdict }}", layout_verdict)
            .replace("${{ steps.measure.outcome }}", measure_outcome)
        )

    if eval_js_condition(substitute(first_cond), summary_present=summary_present):
        return "layout", first_body
    if eval_js_condition(substitute(second_cond), summary_present=summary_present):
        return "no_verdict", second_body
    return "summary", ""


def write_executable(path: Path, content: str) -> Path:
    path.write_text(content)
    path.chmod(0o755)
    return path


def test_measure_job_runs_layout_check_before_measuring_base_against_head() -> None:
    workflow = load_workflow()
    measure = workflow["jobs"]["measure"]
    steps, layout_idx, step = layout_step(workflow)

    names = {s.get("name"): i for i, s in enumerate(steps) if s.get("name")}
    assert names["Install valgrind"] < layout_idx
    assert names["Unpack both sides"] < layout_idx
    assert layout_idx < names["Measure base against head"]

    step_timeouts = sum(s.get("timeout-minutes", 0) for s in steps)
    assert step.get("timeout-minutes", 0) > 0
    assert measure["timeout-minutes"] > step_timeouts

    assert (ROOT / LAYOUT_TEST).is_file()
    run = step["run"]
    assert "$RUNNER_TEMP/sides/head" in run
    assert "current.build" in run
    assert "IN_PROCESS=" in run
    assert "LAYOUT_VIOLATIONS=" in run
    assert re.search(r"\bJOBS=[1-9]\d*\b", run)
    assert f"python3 {LAYOUT_TEST}" in run


def test_layout_check_cells_are_gated_in_process_pull_request_cells(monkeypatch) -> None:
    workflow = load_workflow()
    _, _, step = layout_step(workflow)
    raw = step.get("env", {}).get("CELLS", "")
    named = raw.split(",")
    assert raw and all(named), f"CELLS must be a non-empty comma list, got {raw!r}"
    assert len(named) == len(set(named)), f"duplicate entries in CELLS: {named}"

    layout = load_layout_module()
    monkeypatch.delenv("CELLS", raising=False)
    gated = {cell["name"] for cell, _, _ in layout.gated_cells()}

    monkeypatch.setenv("CELLS", raw)
    selected = {cell["name"] for cell, _, _ in layout.gated_cells()}
    assert selected == set(named)
    assert selected <= gated, f"unsteady or ungated cells in CELLS: {sorted(selected - gated)}"


def test_workflow_triggers_on_changes_to_layout_check() -> None:
    workflow = load_workflow()
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    paths = triggers["pull_request"]["paths"]

    matched = False
    for entry in paths:
        negated = entry.startswith("!")
        pattern = entry[1:] if negated else entry
        if glob_matches(LAYOUT_TEST, pattern):
            matched = not negated
    assert matched, f"{LAYOUT_TEST} is excluded by on.pull_request.paths"
    assert (ROOT / LAYOUT_TEST).is_file()


def test_layout_step_passes_head_executable_and_propagates_failure(tmp_path: Path) -> None:
    workflow = load_workflow()
    _, _, step = layout_step(workflow)

    runner_temp = tmp_path / "runner-temp"
    head = runner_temp / "sides" / "head"
    build_dir = head / ".builds" / "1"
    build_dir.mkdir(parents=True)
    in_process = build_dir / "in_process"
    in_process.write_text("#!/bin/sh\n")
    (head / "current.build").write_text(".builds/1\n")

    record = tmp_path / "invocation.json"
    gh_output = tmp_path / "github_output.txt"
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    write_executable(
        stub_bin / "python3",
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['RECORD_FILE']).write_text(json.dumps({\n"
        "    'argv': sys.argv[1:],\n"
        "    'IN_PROCESS': os.environ.get('IN_PROCESS'),\n"
        "    'JOBS': os.environ.get('JOBS'),\n"
        "    'CELLS': os.environ.get('CELLS'),\n"
        "    'LAYOUT_VIOLATIONS': os.environ.get('LAYOUT_VIOLATIONS'),\n"
        "}))\n"
        "if os.environ.get('WRITE_VIOLATION') == '1' and os.environ.get('LAYOUT_VIOLATIONS'):\n"
        "    Path(os.environ['LAYOUT_VIOLATIONS']).write_text('round-robin: [500.0, 510.0]\\n')\n"
        "sys.exit(int(os.environ['STUB_EXIT']))\n",
    )

    base_env = {
        **os.environ,
        **{k: str(v) for k, v in step.get("env", {}).items()},
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(gh_output),
        "RECORD_FILE": str(record),
    }

    gh_output.write_text("")
    ok = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=ROOT,
        env={**base_env, "STUB_EXIT": "0", "WRITE_VIOLATION": "0"},
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr
    recorded = json.loads(record.read_text())
    assert recorded["argv"] == [LAYOUT_TEST]
    assert recorded["IN_PROCESS"] == str(in_process)
    assert recorded["JOBS"] is not None and re.fullmatch(r"[1-9]\d*", recorded["JOBS"])
    assert recorded["CELLS"] == step["env"]["CELLS"]
    assert recorded["LAYOUT_VIOLATIONS"] is not None and recorded["LAYOUT_VIOLATIONS"].startswith(
        str(runner_temp)
    )
    assert parse_github_output(gh_output) == {}

    record.unlink()
    gh_output.write_text("")
    violation = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=ROOT,
        env={**base_env, "STUB_EXIT": "1", "WRITE_VIOLATION": "1"},
        capture_output=True,
        text=True,
    )
    assert violation.returncode == 1
    assert json.loads(record.read_text())["IN_PROCESS"] == str(in_process)
    assert parse_github_output(gh_output).get("verdict") == "violation"

    record.unlink()
    gh_output.write_text("")
    exec_error = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=ROOT,
        env={**base_env, "STUB_EXIT": "1", "WRITE_VIOLATION": "0"},
        capture_output=True,
        text=True,
    )
    assert exec_error.returncode == 1
    assert parse_github_output(gh_output) == {}

    record.unlink()
    gh_output.write_text("")
    (head / "current.build").unlink()
    missing_build = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=ROOT,
        env={**base_env, "STUB_EXIT": "0", "WRITE_VIOLATION": "0"},
        capture_output=True,
        text=True,
    )
    assert missing_build.returncode != 0
    assert not record.exists()
    assert parse_github_output(gh_output) == {}


def test_layout_failure_is_reported_as_a_verdict_not_no_verdict(tmp_path: Path) -> None:
    workflow = load_workflow()
    steps, _, step = layout_step(workflow)
    assert step.get("id") == "layout"

    by_name = {s.get("name"): s for s in steps if s.get("name")}
    judge_run = by_name["Judge the head"]["run"]
    comment_script = by_name["Comment the summary on the pull request"]["with"]["script"]

    confirmed = run_judge_step(
        judge_run,
        tmp_path,
        layout_outcome="failure",
        layout_verdict="violation",
        measure_outcome="skipped",
    )
    assert confirmed.returncode == 1, confirmed.stdout + confirmed.stderr
    assert "::error::" in confirmed.stdout
    assert "layout check failed" in confirmed.stdout
    assert "no verdict" not in confirmed.stdout.lower()

    branch, body = evaluate_comment_branch(
        comment_script,
        layout_outcome="failure",
        layout_verdict="violation",
        measure_outcome="skipped",
    )
    assert branch == "layout"
    assert "layout" in body.lower()
    assert "no verdict" not in body.lower()
    assert "failed the gate" not in body.lower()

    for layout_outcome in ("failure", "skipped"):
        unconfirmed = run_judge_step(
            judge_run,
            tmp_path,
            layout_outcome=layout_outcome,
            layout_verdict="",
            measure_outcome="skipped",
        )
        assert unconfirmed.returncode == 2, unconfirmed.stdout + unconfirmed.stderr
        assert "no verdict" in unconfirmed.stdout.lower()

        branch, body = evaluate_comment_branch(
            comment_script,
            layout_outcome=layout_outcome,
            layout_verdict="",
            measure_outcome="skipped",
        )
        assert branch == "no_verdict"
        assert "no verdict" in body.lower()


@pytest.mark.parametrize(
    ("scenario", "expect_step_rc", "expect_verdict", "expect_judge_rc", "expect_comment_branch"),
    [
        ("clean_pass", 0, "", None, None),
        ("confirmed_moved_counts", 1, "violation", 1, "layout"),
        ("enough_steady_cells_with_moved_cell", 1, "violation", 1, "layout"),
        ("confirmed_missing_short_compare", 1, "violation", 1, "layout"),
        ("missing_current_build", 1, "", 2, "no_verdict"),
        ("nm_error", 1, "", 2, "no_verdict"),
        ("nm_stripped", 1, "", 2, "no_verdict"),
        ("nm_unparsable", 1, "", 2, "no_verdict"),
        ("valgrind_error", 1, "", 2, "no_verdict"),
        ("valgrind_no_irefs", 1, "", 2, "no_verdict"),
        ("too_few_steady_cells", 1, "", 2, "no_verdict"),
        ("too_few_steady_cells_with_moved_cell", 1, "", 2, "no_verdict"),
        ("stale_violations_with_valgrind_error", 1, "", 2, "no_verdict"),
    ],
)
def test_layout_check_signals_only_confirmed_violations_end_to_end(
    tmp_path: Path,
    scenario: str,
    expect_step_rc: int,
    expect_verdict: str,
    expect_judge_rc: int | None,
    expect_comment_branch: str | None,
) -> None:
    workflow = load_workflow()
    steps, _, step = layout_step(workflow)
    by_name = {s.get("name"): s for s in steps if s.get("name")}
    judge_run = by_name["Judge the head"]["run"]
    comment_script = by_name["Comment the summary on the pull request"]["with"]["script"]

    runner_temp = tmp_path / "runner-temp"
    head = runner_temp / "sides" / "head"
    build_dir = head / ".builds" / "1"
    build_dir.mkdir(parents=True)
    in_process = write_executable(build_dir / "in_process", "#!/bin/sh\nexit 0\n")
    if scenario != "missing_current_build":
        (head / "current.build").write_text(".builds/1\n")
    if scenario == "stale_violations_with_valgrind_error":
        (runner_temp / "layout-violations.txt").write_text("stale\n")

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    (stub_bin / "python3").symlink_to(sys.executable)

    nm_mode = {
        "confirmed_missing_short_compare": "missing",
        "nm_error": "error",
        "nm_stripped": "stripped",
        "nm_unparsable": "unparsable",
    }.get(scenario, "ok")
    write_executable(
        stub_bin / "nm",
        "#!/bin/sh\n"
        'case "$NM_MODE" in\n'
        "  ok)\n"
        "    printf '0000000000001000 T memcmp\\n0000000000001020 T bcmp\\n'\n"
        "    exit 0 ;;\n"
        "  missing)\n"
        "    printf '0000000000001000 T main\\n'\n"
        "    exit 0 ;;\n"
        "  stripped)\n"
        "    echo 'nm: in_process: no symbols' >&2\n"
        "    exit 0 ;;\n"
        "  unparsable)\n"
        "    printf 'unexpected nm output\\n'\n"
        "    exit 0 ;;\n"
        "  *)\n"
        "    printf '0000000000001000 T main\\n'\n"
        "    echo 'nm: bad binary' >&2\n"
        "    exit 1 ;;\n"
        "esac\n",
    )

    valgrind_mode = {
        "confirmed_moved_counts": "moved",
        "enough_steady_cells_with_moved_cell": "mixed_enough_steady",
        "valgrind_error": "error",
        "stale_violations_with_valgrind_error": "error",
        "valgrind_no_irefs": "no_irefs",
        "too_few_steady_cells": "unsteady",
        "too_few_steady_cells_with_moved_cell": "mixed_too_few_steady",
    }.get(scenario, "steady")
    state_dir = tmp_path / "vg-state"
    state_dir.mkdir()
    write_executable(
        stub_bin / "valgrind",
        "#!/bin/sh\n"
        "log=''\n"
        "cell=''\n"
        "decisions=0\n"
        "planted=0\n"
        'while [ "$#" -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    --log-file=*) log="${1#--log-file=}" ;;\n'
        '    --cell) shift; cell="$1" ;;\n'
        '    --decisions) shift; decisions="$1" ;;\n'
        '    --planted) shift; planted="$1" ;;\n'
        "  esac\n"
        "  shift\n"
        "done\n"
        'case "$VALGRIND_MODE" in\n'
        "  error)\n"
        "    per=500\n"
        '    if [ "$planted" -eq 64 ]; then per=510; fi\n'
        '    printf "==1== I   refs:      %d\\n" "$((decisions * per))" > "$log"\n'
        "    echo 'valgrind failed' >&2\n"
        "    exit 1 ;;\n"
        "  no_irefs)\n"
        '    printf "==1== no instruction refs\\n" > "$log"\n'
        "    exit 0 ;;\n"
        "  steady)\n"
        '    printf "==1== I   refs:      %d\\n" "$((decisions * 500))" > "$log"\n'
        "    exit 0 ;;\n"
        "  moved)\n"
        "    per=500\n"
        '    if [ "$planted" -eq 64 ]; then per=510; fi\n'
        '    printf "==1== I   refs:      %d\\n" "$((decisions * per))" > "$log"\n'
        "    exit 0 ;;\n"
        "  mixed_too_few_steady)\n"
        "    per=500\n"
        '    if [ "$cell" = round_robin ]; then\n'
        '      if [ "$planted" -eq 64 ]; then per=510; fi\n'
        '    elif [ "$decisions" -eq 60000 ] && ! mkdir "$VG_STATE/${cell}-${planted}-seen" 2>/dev/null; then\n'
        "      per=510\n"
        "    fi\n"
        '    printf "==1== I   refs:      %d\\n" "$((decisions * per))" > "$log"\n'
        "    exit 0 ;;\n"
        "  mixed_enough_steady)\n"
        "    per=500\n"
        '    if [ "$cell" = round_robin ]; then\n'
        '      if [ "$planted" -eq 64 ]; then per=510; fi\n'
        '    elif [ "$cell" = random ]; then\n'
        '      if [ "$decisions" -eq 60000 ] && ! mkdir "$VG_STATE/${cell}-${planted}-seen" 2>/dev/null; then\n'
        "        per=510\n"
        "      fi\n"
        "    fi\n"
        '    printf "==1== I   refs:      %d\\n" "$((decisions * per))" > "$log"\n'
        "    exit 0 ;;\n"
        "  unsteady)\n"
        "    per=500\n"
        '    if [ "$decisions" -eq 60000 ] && ! mkdir "$VG_STATE/${cell}-${planted}-seen" 2>/dev/null; then\n'
        "      per=510\n"
        "    fi\n"
        '    printf "==1== I   refs:      %d\\n" "$((decisions * per))" > "$log"\n'
        "    exit 0 ;;\n"
        "esac\n",
    )

    gh_output = tmp_path / "github_output.txt"
    gh_output.write_text("")
    step_env = {
        **os.environ,
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(gh_output),
        "CELLS": "round-robin,plain,random",
        "NM_MODE": nm_mode,
        "VALGRIND_MODE": valgrind_mode,
        "VG_STATE": str(state_dir),
    }

    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=ROOT,
        env=step_env,
        capture_output=True,
        text=True,
    )
    assert in_process.is_file()
    assert result.returncode == expect_step_rc, result.stdout + result.stderr
    verdict = parse_github_output(gh_output).get("verdict", "")
    assert verdict == expect_verdict, (
        f"scenario={scenario}: got verdict={verdict!r}, stdout={result.stdout}, stderr={result.stderr}"
    )
    expected_diagnostic = {
        "nm_error": "nm: bad binary",
        "nm_stripped": "no symbols",
        "nm_unparsable": "unexpected nm output",
        "too_few_steady_cells_with_moved_cell": "round-robin: [500.0, 500.0, 510.0]",
        "valgrind_error": "valgrind failed",
    }.get(scenario)
    if expected_diagnostic is not None:
        assert expected_diagnostic in (result.stdout + result.stderr)

    if expect_judge_rc is not None:
        judge = run_judge_step(
            judge_run,
            tmp_path,
            layout_outcome="failure",
            layout_verdict=verdict,
            measure_outcome="skipped",
        )
        assert judge.returncode == expect_judge_rc, judge.stdout + judge.stderr
        branch, body = evaluate_comment_branch(
            comment_script,
            layout_outcome="failure",
            layout_verdict=verdict,
            measure_outcome="skipped",
        )
        assert branch == expect_comment_branch
        if expect_comment_branch == "layout":
            assert "layout check failed" in judge.stdout
            assert "no verdict" not in judge.stdout.lower()
            assert "no verdict" not in body.lower()
            assert "failed the gate" not in body.lower()
        else:
            assert "no verdict" in judge.stdout.lower()
            assert "no verdict" in body.lower()


def test_layout_script_clears_stale_violations_file_on_entry(tmp_path: Path) -> None:
    stale = tmp_path / "violations.txt"
    stale.write_text("stale violation\n")
    env = {k: v for k, v in os.environ.items() if k != "IN_PROCESS"}
    env["LAYOUT_VIOLATIONS"] = str(stale)
    run = subprocess.run(
        [sys.executable, LAYOUT_TEST],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert not stale.exists()


def rust_str_const(source: str, name: str) -> str:
    match = re.search(rf'pub const {name}:\s*&str\s*=\s*"([^"]+)";', source)
    assert match is not None, f"missing Rust constant {name} in {CELLS_RS}"
    return match.group(1)


def test_upload_step_includes_head_cells_alongside_cells_and_results() -> None:
    cells_rs = CELLS_RS.read_text()
    cells_file = rust_str_const(cells_rs, "CELLS_FILE")
    head_cells_file = rust_str_const(cells_rs, "HEAD_CELLS_FILE")
    results_file = rust_str_const(cells_rs, "RESULTS_FILE")
    assert "write_json_atomic(&settings.out.join(HEAD_CELLS_FILE)," in cells_rs

    workflow = load_workflow()
    measure = workflow["jobs"]["measure"]
    out_env = measure["env"]["OUT"]
    prefix = "${{ github.workspace }}/"
    assert out_env.startswith(prefix), f"unexpected OUT env: {out_env!r}"
    out_dir = out_env.removeprefix(prefix)

    steps = measure["steps"]
    by_name = {s.get("name"): (i, s) for i, s in enumerate(steps) if s.get("name")}
    measure_idx, measure_step = by_name["Measure base against head"]
    upload_idx, upload_step = by_name["Upload the run"]
    assert measure_idx < upload_idx
    assert '--out "$OUT"' in measure_step["run"]
    assert upload_step.get("if") == "always()"
    assert upload_step.get("uses", "").startswith("actions/upload-artifact@")

    uploaded = [line.strip() for line in upload_step["with"]["path"].splitlines() if line.strip()]
    assert len(uploaded) == len(set(uploaded)), f"duplicate artifact paths: {uploaded}"
    for name in (cells_file, head_cells_file, results_file):
        expected = f"{out_dir}/{name}"
        assert expected in uploaded, f"{expected} missing from Upload the run paths: {uploaded}"
