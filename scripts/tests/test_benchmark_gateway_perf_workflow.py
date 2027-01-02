"""Contracts for `.github/workflows/benchmark-gateway-perf.yml`."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/benchmark-gateway-perf.yml"
DRIVER_MAIN = ROOT / "crates/gateway_perf/src/main.rs"
BENCH_GATE = ROOT / "scripts/bench_gate.py"
FRAME_POINTER_ENV = {
    "RUSTFLAGS": "-C force-frame-pointers=yes",
    "CFLAGS": "-fno-omit-frame-pointer",
}
EXCLUDED_DIRS = (
    "model_gateway/integration model_gateway/test_harness crates/gateway_api "
    "crates/gateway_e2e crates/grand_central_perf crates/symphony/fuzz"
).split()


def test_driver_gets_fresh_copies_of_both_gateways(tmp_path: Path) -> None:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["gateway-perf"]["steps"]
    measure = next(step["run"] for step in steps if step.get("id") == "measure")
    bed = tmp_path / "gateway-perf"
    for side in ("base", "pr"):
        built = tmp_path / side
        built.write_text(side)
        built.chmod(0o755)
        (bed / side).mkdir(parents=True)
        (bed / side / "smg").hardlink_to(built)  # One file until the step copies it.
    driver = bed / "gateway-perf"
    driver.write_text(
        "#!/bin/sh\n"
        "while [ $# -gt 0 ]; do\n"
        '  case $1 in --base | --head) [ -x "$2" ] && ! [ "$2" -ef "$(cat "$2")" ] && echo "$1 $(cat "$2")" ;; esac\n'
        "  shift\n"
        "done > copies\n"
    )
    driver.chmod(0o755)

    subprocess.run(
        ["bash", "-e", "-c", re.sub(r"\$\{\{.*?\}\}", "", measure)],
        cwd=tmp_path,
        env={
            "PATH": os.defpath,
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(tmp_path / "output"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        },
        check=True,
    )

    assert (tmp_path / "copies").read_text() == "--base base\n--head pr\n"


def clean_env(**overrides: str) -> dict[str, str]:
    base = {k: os.environ[k] for k in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH") if k in os.environ}
    return {**base, **overrides}


def gateway_perf_steps() -> list[dict]:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["gateway-perf"]["steps"]


def step_by_id(steps: list[dict], step_id: str) -> tuple[int, dict]:
    matches = [(idx, step) for idx, step in enumerate(steps) if step.get("id") == step_id]
    assert len(matches) == 1
    return matches[0]


def make_elf(image: bytes, build_id: bytes, unloaded: bytes = b"") -> bytes:
    spec = importlib.util.spec_from_file_location(
        "test_bench_gate", ROOT / "scripts/tests/test_bench_gate.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.elf(image, build_id, unloaded)


def linked_workspace_dirs(*roots: str) -> set[str]:
    root_toml = tomllib.loads((ROOT / "Cargo.toml").read_text())
    members = {
        (m := tomllib.loads((ROOT / d / "Cargo.toml").read_text()))["package"]["name"]: (d, m)
        for d in root_toml["workspace"]["members"]
    }
    by_dir = {d: name for name, (d, _) in members.items()}
    ws_deps = {
        k: v.get("package", k)
        for k, v in root_toml["workspace"]["dependencies"].items()
        if isinstance(v, dict) and "path" in v
    }
    visited, seen, queue = set(), set(roots), list(roots)
    while queue:
        cur_dir, manifest = members[queue.pop()]
        visited.add(cur_dir)
        feats = manifest.get("features", {})
        seen_f, stack, active = set(), list(feats.get("default", [])), set()
        while stack:
            if (tok := stack.pop()) in seen_f:
                continue
            seen_f.add(tok)
            if tok.startswith("dep:"):
                active.add(tok[4:])
            elif "/" in tok:
                if not (head := tok.split("/", 1)[0]).endswith("?"):
                    active.add(head)
            elif tok in feats:
                stack.extend(feats[tok])
            else:
                active.add(tok)
        for cfg in (manifest, *manifest.get("target", {}).values()):
            for key in ("dependencies", "build-dependencies"):
                for alias, spec in cfg.get(key, {}).items():
                    if isinstance(spec, dict) and spec.get("optional") and alias not in active:
                        continue
                    if isinstance(spec, dict) and spec.get("workspace"):
                        pkg = ws_deps.get(alias)
                    elif isinstance(spec, dict) and "path" in spec:
                        rel = (ROOT / cur_dir / spec["path"]).resolve().relative_to(ROOT).as_posix()
                        pkg = by_dir.get(rel)
                    else:
                        pkg = alias if alias in members else None
                    if pkg and pkg not in seen:
                        seen.add(pkg)
                        queue.append(pkg)
    return visited


def test_excluded_paths_are_unlinked_by_default_gateway_and_helpers() -> None:
    doc = yaml.safe_load(WORKFLOW.read_text())
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict)
    paths = set(triggers["pull_request"]["paths"])
    linked = linked_workspace_dirs("smg", "mock-worker", "gateway-perf")
    for excluded in EXCLUDED_DIRS:
        assert f"!{excluded}/**" in paths and (ROOT / excluded).is_dir() and excluded not in linked


def test_identical_gateway_elf_skips_unless_harness_or_ci_full(tmp_path: Path) -> None:
    steps = gateway_perf_steps()
    pr_idx, pr_step = step_by_id(steps, "pr")
    base_idx, base_step = step_by_id(steps, "base")
    image_idx, image_step = step_by_id(steps, "image")
    helpers_idx, helpers_step = step_by_id(steps, "helpers")
    measure_idx, measure_step = step_by_id(steps, "measure")

    assert pr_idx < base_idx < image_idx < helpers_idx < measure_idx
    assert pr_step["env"] == base_step["env"] == helpers_step["env"] == FRAME_POINTER_ENV
    assert image_step["if"] == (
        "github.event_name == 'pull_request' "
        "&& !contains(github.event.pull_request.labels.*.name, 'ci:full')"
    )
    assert helpers_step["if"] == measure_step["if"] == "steps.image.outputs.skip != 'true'"
    upload_step = next(s for s in steps if s.get("name") == "Upload the run")
    assert upload_step["if"] == "always() && steps.image.outputs.skip != 'true'"

    repo, rt = tmp_path / "repo", tmp_path / "rt"
    for d in (repo / "scripts", repo / "crates/worker", repo / "crates/gateway_perf/src"):
        d.mkdir(parents=True)
    for side in ("base", "pr"):
        (rt / "gateway-perf" / side).mkdir(parents=True)
    (repo / "scripts/bench_gate.py").write_bytes(BENCH_GATE.read_bytes())
    (repo / "crates/worker/lib.rs").write_text("pub fn v() -> u8 { 1 }\n")
    (repo / "crates/gateway_perf/src/main.rs").write_text("fn main() {}\n")

    git = ["git", "-c", "user.name=t", "-c", "user.email=t@e"]
    git_env = clean_env(PATH=os.environ.get("PATH", os.defpath))
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "base"]):
        subprocess.run([*git, *args], cwd=repo, env=git_env, check=True)
    base_sha = subprocess.check_output(
        [*git, "rev-parse", "HEAD"], cwd=repo, env=git_env, text=True
    ).strip()
    (repo / "crates/worker/lib.rs").write_text("pub fn v() -> u8 { 1 } // test-util\n")
    subprocess.run([*git, "commit", "-qam", "non-harness"], cwd=repo, env=git_env, check=True)

    out_f, sum_f = tmp_path / "gh-out", tmp_path / "gh-sum"
    img_env = clean_env(
        PATH=f"{Path(sys.executable).parent}:{os.environ.get('PATH', os.defpath)}",
        RUNNER_TEMP=str(rt),
        GITHUB_OUTPUT=str(out_f),
        GITHUB_STEP_SUMMARY=str(sum_f),
        BASE_SHA=base_sha,
        BASE_DESC="the base tip",
    )

    def run_image_check(base_bytes: bytes, pr_bytes: bytes) -> tuple[str, str]:
        (rt / "gateway-perf/base/smg").write_bytes(base_bytes)
        (rt / "gateway-perf/pr/smg").write_bytes(pr_bytes)
        out_f.write_text("")
        sum_f.write_text("")
        subprocess.run(["bash", "-e", "-c", image_step["run"]], cwd=repo, env=img_env, check=True)
        return out_f.read_text().strip(), sum_f.read_text()

    elf_a = make_elf(b"\x90" * 128, b"A" * 20, b"sym-a")
    out, summary = run_image_check(elf_a, make_elf(b"\x90" * 128, b"B" * 20, b"sym-b-longer"))
    assert out == "skip=true" and "[skip] compiled `smg` image identical" in summary
    elf_b = make_elf(b"\x90" * 127 + b"\xc3", b"A" * 20)
    assert run_image_check(elf_a, elf_b) == ("skip=false", "")

    (repo / "crates/gateway_perf/src/main.rs").write_text("fn main() { println!(); }\n")
    subprocess.run([*git, "commit", "-qam", "harness"], cwd=repo, env=git_env, check=True)
    assert run_image_check(elf_a, elf_a) == ("skip=false", "")


def test_build_and_measure_stage_warm_release_and_match_cpu_cli(tmp_path: Path) -> None:
    steps = gateway_perf_steps()
    _, pr_step = step_by_id(steps, "pr")
    _, helpers_step = step_by_id(steps, "helpers")
    _, measure_step = step_by_id(steps, "measure")

    home, bin_dir, work, rt = tmp_path / "h", tmp_path / "b", tmp_path / "w", tmp_path / "r"
    for d in (home / ".cargo", bin_dir, work):
        d.mkdir(parents=True)
    (home / ".cargo/env").write_text("")
    cargo_log, fake_cargo = tmp_path / "cargo.jsonl", bin_dir / "cargo"
    fake_cargo.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "a = sys.argv[1:]\n"
        "assert a[:2] == ['build', '--release'], a\n"
        "bins = [a[i + 1] for i, v in enumerate(a[:-1]) if v == '--bin']\n"
        "pkgs = [a[i + 1] for i, v in enumerate(a[:-1]) if v == '-p']\n"
        "for name in (bins or pkgs):\n"
        "    out = pathlib.Path('target/release') / name\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    s = 'printf \"%s\\\\n\" \"$@\" > driver-args' if name == 'gateway-perf' else f'echo {name}'\n"
        "    out.write_text(f'#!/bin/sh\\n{s}\\n'); out.chmod(0o755)\n"
        f"open({str(cargo_log)!r}, 'a').write(json.dumps([a, os.getenv('RUSTFLAGS'), os.getenv('CFLAGS')]) + '\\n')\n"
    )
    fake_cargo.chmod(0o755)

    env = clean_env(
        PATH=f"{bin_dir}:{os.defpath}",
        HOME=str(home),
        RUNNER_TEMP=str(rt),
        GITHUB_OUTPUT=str(tmp_path / "out"),
        GITHUB_STEP_SUMMARY=str(tmp_path / "sum"),
        **FRAME_POINTER_ENV,
    )
    subprocess.run(["bash", "-e", "-c", pr_step["run"]], cwd=work, env=env, check=True)
    subprocess.run(["bash", "-e", "-c", helpers_step["run"]], cwd=work, env=env, check=True)

    fp = [FRAME_POINTER_ENV["RUSTFLAGS"], FRAME_POINTER_ENV["CFLAGS"]]
    cmds = (
        "build --release -p smg --bin smg",
        "build --release -p mock-worker --bin mock-worker --bin stress_load",
        "build --release -p gateway-perf",
    )
    assert [json.loads(ln) for ln in cargo_log.read_text().splitlines()] == [
        [c.split(), *fp] for c in cmds
    ]

    staged = rt / "gateway-perf"
    (staged / "base/smg").write_text("#!/bin/sh\necho base\n")
    (staged / "base/smg").chmod(0o755)
    rendered = re.sub(r"\$\{\{.*?\}\}", "", measure_step["run"])
    subprocess.run(["bash", "-e", "-c", rendered], cwd=work, env=env, check=True)

    argv = (work / "driver-args").read_text().splitlines()
    assert argv[0] == "cpu"
    flags = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
    rels = ("base/smg", "pr/smg", "mock-worker", "stress_load")
    for flag, rel in zip(("--base", "--head", "--mock", "--load"), rels, strict=True):
        assert flags[flag] == str(staged / rel)

    src = DRIVER_MAIN.read_text()
    assert re.search(r"enum Cmd\s*\{[^}]*\bCpu\(CellCmd\)", src)
    bed_m = re.search(r"struct BedArgs\s*\{([^}]*)\}", src)
    cell_m = re.search(r"struct CellCmd\s*\{([^}]*)\}", src)
    assert bed_m and cell_m
    assert re.search(r"#\[command\(flatten\)\]\s*bed:\s*BedArgs\b", cell_m.group(1))
    assert re.search(r"#\[arg\(long\)\]\s*base:\s*Option<PathBuf>", cell_m.group(1))
    for field in ("head", "mock", "load"):
        assert re.search(rf"#\[arg\(long\)\]\s*{field}:\s*Option<PathBuf>", bed_m.group(1))


def test_comment_step_updates_only_existing_bot_comment_on_identical_skip(tmp_path: Path) -> None:
    if (node := shutil.which("node")) is None:
        pytest.skip("node not installed")
    raw = next(
        s for s in gateway_perf_steps() if s.get("name") == "Comment the tables on the pull request"
    )["with"]["script"]

    def run_comment(skip: str, existing: list[dict]) -> list[dict]:
        body = (
            raw.replace("${{ steps.image.outputs.skip }}", skip)
            .replace("${{ steps.base.outputs.sha }}", "base123")
            .replace("${{ steps.base.outputs.desc }}", "base tip")
            .replace("${{ steps.measure.outputs.gate_rc }}", "0")
        )
        js = (
            f"const calls = [], existing = {json.dumps(existing)};\n"
            "const context = { serverUrl: 'https://github.com', repo: { owner: 'o', repo: 'r' },\n"
            "  issue: { number: 7 }, runId: 99 };\n"
            "const github = { paginate: async () => existing, rest: { issues: { listComments: {},\n"
            "  updateComment: async (p) => calls.push({ op: 'update', id: p.comment_id, body: p.body }),\n"
            "  createComment: async (p) => calls.push({ op: 'create', body: p.body }) }}};\n"
            f"async function step() {{\n{body}\n}}\n"
            "step().then(() => console.log(JSON.stringify(calls)));\n"
        )
        return json.loads(subprocess.check_output([node, "-e", js], cwd=tmp_path, text=True))

    assert run_comment("true", []) == []
    prior = {"id": 42, "user": {"type": "Bot"}, "body": "<!-- benchmark-gateway-perf -->\nold"}
    updated = run_comment("true", [prior])
    assert len(updated) == 1 and updated[0]["id"] == 42
    assert "ELF image is identical" in updated[0]["body"]
    (tmp_path / "gateway-perf").mkdir()
    (tmp_path / "gateway-perf/numbers.md").write_text("| cell | delta |\n")
    (tmp_path / "gateway-perf/gate.md").write_text("PASS\n")
    created = run_comment("false", [])
    assert len(created) == 1 and created[0]["op"] == "create"
    assert "| cell | delta |" in created[0]["body"]
