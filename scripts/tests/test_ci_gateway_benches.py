"""Contracts for shared PR benchmark selection, deduplicated builds, and identical-image skips."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
SELECT = ROOT / "scripts/ci_gateway_benches.py"
SPEC = importlib.util.spec_from_file_location("ci_gateway_benches", SELECT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def select(repo: Path, base: str, suite: str = "gateway") -> list[dict]:
    out = subprocess.check_output(
        [sys.executable, str(SELECT), "--suite", suite, base], cwd=repo, text=True
    )
    return json.loads(out.removeprefix("plan="))


@pytest.mark.parametrize("suite", ("gateway", "grand-central"))
def test_pr_trigger_covers_every_gate_and_missing_verdict_builds_all(suite: str) -> None:
    cfg = MOD.SUITES[suite]
    pr_wf = yaml.safe_load((ROOT / cfg["pr_workflow"]).read_text())
    groups = select(ROOT, "", suite)
    include = pr_wf["jobs"]["benchmarks"]["strategy"]["matrix"]["include"]
    assert (
        json.loads(re.sub(r"\s+", "", re.search(r"'(\[.*\])'", include, flags=re.S).group(1)))
        == groups
    )
    trigger = pr_wf[True]["pull_request"]["paths"]
    for group in groups:
        for gate in group["gates"]:
            push_wf = yaml.safe_load((WORKFLOWS / MOD.gate_meta(cfg, gate)[0]).read_text())
            assert "pull_request" not in push_wf[True]
            patterns = push_wf[True]["push"]["paths"]
            assert patterns == sorted(patterns, key=lambda p: p.startswith("!"))
            assert all(p in trigger for p in patterns if not p.startswith("!"))


def test_reusable_workflow_guards_measure_and_falls_back_when_artifact_expires() -> None:
    jobs = yaml.safe_load((WORKFLOWS / "_gateway-benches.yml").read_text())["jobs"]
    assert "has_measure_gates" in jobs["build"]["outputs"]
    assert "needs.build.outputs.has_measure_gates == 'true'" in jobs["measure"]["if"]
    steps = jobs["measure"]["steps"]
    assert next(s for s in steps if s.get("id") == "download")["continue-on-error"] is True
    check_bins = next(s for s in steps if s.get("id") == "check-bins")
    assert check_bins["env"]["DOWNLOAD_OUTCOME"] == "${{ steps.download.outcome }}"
    assert '"$DOWNLOAD_OUTCOME" == success && -s "$pair/pr"' in check_bins["run"]
    assert 'rm -rf "$RUNNER_TEMP/$SUITE/bins"' in check_bins["run"]
    valgrind = next(s for s in steps if s.get("name") == "Install valgrind for instruction counts")
    assert "tomllib" in valgrind["run"]
    rebuild = next(s for s in steps if s.get("uses") == "./.github/actions/build-gateway-benches")
    assert "steps.check-bins.outputs.ready != 'true'" in rebuild["if"]


GC_ALL = list(MOD.SUITES["grand-central"]["groups"]["default"])
GW, GC = "gateway", "grand-central"
MP, RP, PS, SS = (
    "manual-policy",
    "request-processing",
    "policy-selection",
    "stream-state-machines",
)
SELECTED_CASES = [
    (GW, "crates/worker/src/identity/key.rs", {"default": [MP, RP]}),
    (GW, "crates/protocols/src/lib.rs", {"default": [RP], "test-util": [SS]}),
    (GW, "model_gateway/src/routers/grpc/mod.rs", {"test-util": [PS, SS]}),
    (GW, "crates/protocols/src/tests/request.rs", {}),
    (GW, "crates/worker/src/identity/basic_test.rs", {}),
    (GW, "model_gateway/src/routers/grpc/tokenizer_cache/mod.rs", {}),
    (GC, "crates/grand_central/src/lib.rs", {"default": GC_ALL}),
    (GC, "crates/grand_central/benches/store_journal.rs", {"default": ["policy-store-journal"]}),
    (GC, "crates/grand_central/benches/store_view.rs", {"default": ["policy-store"]}),
    (GC, "crates/grand_central/benches/affinity.rs", {"default": GC_ALL[:5]}),
    (GC, "crates/grand_central/src/store/tests/view.rs", {}),
    (GC, "crates/grand_central/docs/benchmarks.md", {}),
]


@pytest.mark.parametrize("suite,path,expected", SELECTED_CASES)
def test_selected_gates(tmp_path: Path, suite: str, path: str, expected: dict) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / ".github").symlink_to(ROOT / ".github")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.org")
    git("commit", "--allow-empty", "-qm", "base")
    file = tmp_path / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.touch()
    git("add", path)
    git("commit", "-qm", "head")
    assert {row["features"]: row["gates"] for row in select(tmp_path, "HEAD^", suite)} == expected


def test_shared_bench_dedup_identical_skip_moved_redirect_and_no_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    targets = [
        {"name": n, "kind": ["bench"], "src_path": str(tmp_path / f"crate/benches/{n}.rs")}
        for n in ("policy_store", "relocated", "moved")
    ]
    meta = {
        "packages": [
            {"name": "pkg", "manifest_path": str(tmp_path / "crate/Cargo.toml"), "targets": targets}
        ]
    }
    monkeypatch.setattr(subprocess, "check_output", lambda *_a, **_kw: json.dumps(meta))
    man, got = MOD.package_benches("pkg")
    assert man == "crate/Cargo.toml" and set(got) == {"policy_store", "relocated", "moved"}
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.org")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/bench_gate.py").write_text((ROOT / "scripts/bench_gate.py").read_text())
    (tmp_path / ".github/bench-gates").mkdir(parents=True)
    (tmp_path / "crate/benches/common").mkdir(parents=True)
    (tmp_path / "crate/benches/sub").mkdir(parents=True)
    (tmp_path / "crate/Cargo.toml").write_text(
        '[package]\nname = "pkg"\nversion = "0.1.0"\n\n'
        '[[bench]]\nname = "old_policy_store"\nharness = false\npath = "benches/store_entry.rs"\n'
        '[[bench]]\nname = "legacy_in_place"\nharness = false\npath = "benches/in_place.rs"\n'
        '  [[bench]]\nname = "relocated"\nharness = false\n'
    )
    for gate, srcs in (
        ("store_view", ["crate/benches/common/mod.rs", "crate/benches/store_entry.rs"]),
        ("store_journal", ["./crate/benches/common/mod.rs", "./crate/benches/store_entry.rs"]),
        ("relocated", ["crate/benches/common/mod.rs", "crate/benches/relocated.rs"]),
        ("in_place", ["./crate/benches/in_place.rs", "crate/Cargo.toml"]),
        ("moved", ["./crate/benches/sub/moved.rs"]),
        ("fresh_gate", ["crate/benches/common/mod.rs", "crate/benches/fresh.rs"]),
    ):
        (tmp_path / f".github/bench-gates/{gate}.toml").write_text(
            f'repeats = 1\nsources = {json.dumps(srcs)}\n[[gate]]\npattern = ".*"\nthreshold = 0.10\n'
        )
    (tmp_path / "crate/benches/common/mod.rs").write_text("// shared\n")
    (tmp_path / "crate/benches/store_entry.rs").write_text("// v1\n")
    (tmp_path / "crate/benches/relocated.rs").write_text("// old-relocated\n")
    (tmp_path / "crate/benches/in_place.rs").write_text("// base-in-place\n")
    (tmp_path / "crate/benches/moved.rs").write_text("// base-loc\n")
    git("add", ".")
    git("commit", "-qm", "base")
    git("mv", "crate/benches/relocated.rs", "crate/benches/sub/relocated.rs")
    (tmp_path / "crate/benches/sub/relocated.rs").write_text("// new-relocated\n")
    (tmp_path / "crate/benches/in_place.rs").write_text("// head-only-api\n")
    git("mv", "crate/benches/moved.rs", "crate/benches/sub/moved.rs")
    (tmp_path / "crate/benches/sub/moved.rs").write_text("// head-moved\n")
    (tmp_path / "crate/benches/fresh.rs").write_text("// new\n")
    (tmp_path / "crate/Cargo.toml").write_text(
        '[package]\nname = "pkg"\nversion = "0.1.0"\n\n'
        '[[bench]]\nname = "policy_store"\nharness = false\npath = "benches/store_entry.rs"\n'
        '[[bench]]\nname = "in_place"\nharness = false\npath = "benches/in_place.rs"\n'
        '[[bench]]\nname = "relocated"\nharness = false\npath = "benches/sub/relocated.rs"\n'
        '[[bench]]\nname = "moved"\nharness = false\npath = "benches/sub/moved.rs"\n'
    )
    git("add", ".")
    git("commit", "-qm", "head")

    out, summary, gh_out = tmp_path / "out", tmp_path / "summary.md", tmp_path / "gh_out"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    pr_exe, base_exe = tmp_path / "pr_exe", tmp_path / "base_exe"
    pr_exe.write_bytes(b"#!/bin/sh\nexit 0\n")
    base_exe.write_bytes(b"#!/bin/sh\necho different\n")
    gates = ["store_view", "store_journal", "relocated", "in_place", "moved", "fresh_gate"]
    suites = {"custom": {"package": "pkg", "cwd": "crate"}}
    calls: list[list[str]] = []
    fallback_in_place: list[str] = []
    real_load = MOD.load_bench_gate

    def fake_meta(_pkg: str):
        manifest = tomllib.loads((tmp_path / "crate/Cargo.toml").read_text())
        paths = {
            b["name"]: f"crate/{b.get('path', 'benches/' + b['name'] + '.rs')}"
            for b in manifest.get("bench", ())
        }
        for f in ("moved", "fresh"):
            if (tmp_path / f"crate/benches/{f}.rs").is_file():
                paths.setdefault(f, f"crate/benches/{f}.rs")
        return "crate/Cargo.toml", paths

    def fake_load(script: Path):
        bg = real_load(script)

        def fake_run(cargo: list[str]):
            calls.append(cargo)
            _, paths = fake_meta("pkg")
            benches = [cargo[i + 1] for i, a in enumerate(cargo) if a == "--bench"]
            assert set(benches) <= set(paths)
            on_base = not (tmp_path / "crate/benches/fresh.rs").is_file()
            if on_base and {"in_place", "legacy_in_place"} & set(benches):
                body = (tmp_path / "crate/benches/in_place.rs").read_text()
                if "head-only-api" in body:
                    return 101, []
                fallback_in_place.append(body)
            if on_base and "moved" in benches and (tmp_path / "crate/benches/moved.rs").is_file():
                assert not (tmp_path / "crate/benches/sub/moved.rs").exists()
            exes = {
                "policy_store": pr_exe,
                "old_policy_store": pr_exe,
                "relocated": pr_exe,
                "fresh": pr_exe,
                "in_place": base_exe if on_base else pr_exe,
                "legacy_in_place": base_exe,
                "moved": base_exe if on_base else pr_exe,
            }
            return 0, [
                {
                    "reason": "compiler-artifact",
                    "executable": str(exes[n]),
                    "target": {
                        "kind": ["bench"],
                        "name": n,
                        "src_path": str(
                            tmp_path
                            / ("crate/benches/moved.rs" if (on_base and n == "moved") else src)
                        ),
                    },
                }
                for n, src in paths.items()
                if n in exes
            ]

        bg.run_cargo = fake_run
        return bg

    monkeypatch.setattr(MOD, "load_bench_gate", fake_load)
    monkeypatch.setattr(MOD, "package_benches", fake_meta)
    assert (
        MOD.build_suite("custom", "default", out, gates, check_identical=True, suites=suites) == 0
    )
    assert calls[0].count("--bench") == 5 and calls[0].count("policy_store") == 1
    assert fallback_in_place == ["// base-in-place\n"]
    outputs = dict(line.split("=", 1) for line in gh_out.read_text().splitlines())
    assert json.loads(outputs["no_base_gates"]) == ["fresh_gate"]
    assert json.loads(outputs["measure_gates"]) == ["in_place", "moved", "fresh_gate"]
    reloc_rec = json.loads((out / "results/relocated/bench-gate/results.json").read_text())
    reloc_base = reloc_rec["sources"]["base"]
    assert reloc_base["applied"] is True and reloc_base["files"]["crate/benches/sub/relocated.rs"]
    red = MOD._redirect_manifest('  [[bench]]\nname = "relocated"\n', {"relocated": "x.rs"})
    assert [b["name"] for b in tomllib.loads(red)["bench"]] == ["relocated"]
    with pytest.raises(ValueError, match="0 bench targets"):
        MOD._resolve_bench("pkg", "g", None, ["crate/benches/common/mod.rs"], {"a": "x.rs"})
    with pytest.raises(ValueError, match="2 bench targets"):
        MOD._resolve_bench("pkg", "g", None, ["a.rs", "b.rs"], {"a": "a.rs", "b": "b.rs"})
    in_place_rec = json.loads((out / "bins/in_place/base.sources.json").read_text())
    assert in_place_rec["applied"] is False and "cargo exited with 101" in in_place_rec["reason"]
    moved_rec = json.loads((out / "bins/moved/base.sources.json").read_text())
    assert moved_rec["applied"] is False and moved_rec["files"]["crate/benches/moved.rs"]
    assert "expected crate/benches/sub/moved.rs" in moved_rec["reason"]
    assert (out / "results/store_view/bench-gate/results.json").is_file()

    m_sum = tmp_path / "m_sum.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(m_sum))
    assert MOD.measure_gate("custom", out / "bins", "fresh_gate", suites=suites) == 0
    assert "smoke run, no base target" in m_sum.read_text()
