"""Select, build, and run PR benchmark suites in shared Cargo target directories."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

GC_ENGINE_GATES = (
    "grand-central-engine",
    "grand-central-engine-power-of-two",
    "grand-central-engine-affinity",
    "grand-central-engine-prefix-hash",
    "grand-central-engine-bucket",
)
SUITES: dict[str, dict] = {
    "gateway": {
        "package": "smg-gateway-benches",
        "cwd": "model_gateway",
        "pr_workflow": ".github/workflows/benchmark-gateway-pr.yml",
        "groups": {
            "default": ("manual-policy", "request-processing"),
            "test-util": ("policy-selection", "stream-state-machines"),
        },
    },
    "grand-central": {
        "package": "smg-grand-central",
        "cwd": "crates/grand_central",
        "pr_workflow": ".github/workflows/benchmark-grand-central-pr.yml",
        "groups": {"default": (*GC_ENGINE_GATES, "policy-store", "policy-store-journal")},
        "gates": dict.fromkeys(GC_ENGINE_GATES, ("benchmark-grand-central-engine.yml", None)),
    },
}
COMMON_SHARED = [
    ".github/workflows/_gateway-benches.yml",
    ".github/actions/build-gateway-benches/action.yml",
    "scripts/ci_gateway_benches.py",
]


def gate_meta(suite: dict, gate: str) -> tuple[str, str | None]:
    return suite.get("gates", {}).get(gate, (f"benchmark-{gate}.yml", None))


def load_bench_gate(script: Path):
    spec = importlib.util.spec_from_file_location("bench_gate", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_gate"] = module
    spec.loader.exec_module(module)
    return module


def paths(suite: dict, gate: str) -> list[str]:
    """These filters list includes first and exclusions last, like git's glob pathspecs."""
    import yaml

    workflow = Path(".github/workflows") / gate_meta(suite, gate)[0]
    return yaml.safe_load(workflow.read_text(encoding="utf-8"))[True]["push"]["paths"]


def changed(base: str, patterns: list[str]) -> bool:
    """Consider both names of a rename. An unavailable base selects every gate."""
    if not base:
        return True
    specs = [":(glob,exclude)" + p[1:] if p.startswith("!") else ":(glob)" + p for p in patterns]
    cmd = ["git", "diff", "--quiet", "--no-renames", base, "HEAD", "--", *specs]
    return subprocess.run(cmd, check=False).returncode != 0


def plan(base: str, suite_name: str = "gateway") -> list[dict]:
    suite = SUITES[suite_name]
    shared = [suite["pr_workflow"], *COMMON_SHARED]
    groups = []
    for features, gates in suite["groups"].items():
        selected = [gate for gate in gates if changed(base, shared + paths(suite, gate))]
        if selected:
            groups.append({"features": features, "gates": selected})
    return groups


def package_benches(pkg: str) -> tuple[str, dict[str, str]]:
    cmd = ["cargo", "metadata", "--no-deps", "--format-version", "1"]
    packages = json.loads(subprocess.check_output(cmd, text=True))["packages"]
    root = Path.cwd().resolve()
    for p in packages:
        if p["name"] == pkg:
            manifest = Path(p["manifest_path"]).resolve().relative_to(root).as_posix()
            targets = {
                t["name"]: Path(t["src_path"]).resolve().relative_to(root).as_posix()
                for t in p["targets"]
                if "bench" in t["kind"]
            }
            return manifest, targets
    return "", {}


def _redirect_manifest(text: str, redirects: dict[str, str]) -> str:
    rem, out = dict(redirects), []
    for chunk in re.split(r"(?m)^(?=[ \t]*\[)", text):
        first = chunk.splitlines()[0] if chunk else ""
        if re.match(r"^[ \t]*\[\[bench\]\]\s*(?:#.*)?$", first):
            entry = tomllib.loads(chunk)["bench"][0]
            if (name := entry.get("name")) in rem:
                want = rem.pop(name)
                if "path" in entry:
                    pat = r"(?m)^(\s*path\s*=\s*).*$"
                    chunk = re.sub(pat, lambda m, w=want: f'{m.group(1)}"{w}"', chunk, count=1)
                else:
                    nl = chunk.find("\n")
                    chunk = chunk[: nl + 1] + f'path = "{want}"\n' + chunk[nl + 1 :]
        out.append(chunk)
    for name, want in rem.items():
        out.append(f'\n[[bench]]\nname = "{name}"\nharness = false\npath = "{want}"\n')
    return "".join(out)


def _select_bench(bg, msgs: list[dict], name: str, expected_src: str | None = None) -> str:
    exe = bg.select_bench_executable(msgs, name)
    if expected_src is not None:
        want = Path(expected_src).resolve()
        srcs = [
            m.get("target", {}).get("src_path")
            for m in msgs
            if m.get("reason") == "compiler-artifact"
            and m.get("executable")
            and "bench" in m.get("target", {}).get("kind", [])
            and m.get("target", {}).get("name") == name
        ]
        if not srcs or not srcs[-1] or Path(srcs[-1]).resolve() != want:
            raise ValueError(
                f"bench {name} compiled {srcs[-1] if srcs else None}, expected {expected_src}"
            )
    return exe


def _cargo_bench(pkg: str, flags: list[str], benches: list[str]) -> list[str]:
    dedup = [arg for name in dict.fromkeys(benches) for arg in ("--bench", name)]
    tail = ["--no-run", "--message-format=json-render-diagnostics"]
    return ["cargo", "bench", "-p", pkg, *flags, *dedup, *tail]


def _run_args(toml: str, base: Path, pr: Path, cwd: str, out: str) -> list[str]:
    pair = ["--base", str(base), "--pr", str(pr)]
    return ["run", "--gates", toml, *pair, "--cwd", cwd, "--out", out]


def _stage(bg, exe: str, dest: Path, record: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exe, dest)
    dest.chmod(dest.stat().st_mode | 0o111)
    bg.sources_record_path(dest).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


def _norm_path(path: str) -> str:
    return Path(os.path.normpath(path)).as_posix() if path else ""


def _resolve_bench(
    pkg: str, gate: str, explicit: str | None, srcs: list[str], targets: dict[str, str]
) -> str:
    if explicit:
        return explicit
    matches = [name for name, src in targets.items() if src in srcs]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        stems = [s for s in dict.fromkeys(Path(p).stem for p in srcs) if s in targets]
        if len(stems) == 1:
            return stems[0]
        matches = stems
    raise ValueError(f"gate {gate} matched {len(matches)} bench targets in {pkg}: {matches}")


def _append(path: str | None, text: str) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def build_suite(
    suite_name: str,
    features: str,
    out: Path,
    gates: list[str],
    *,
    check_identical: bool = False,
    suites: dict = SUITES,
) -> int:
    suite, out = suites[suite_name], out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2("scripts/bench_gate.py", out / "bench_gate.py")
    for g in gates:
        shutil.copy2(Path(".github/bench-gates") / f"{g}.toml", out / f"{g}.toml")
    bg = load_bench_gate(out / "bench_gate.py")
    cfg_srcs = {g: [_norm_path(s) for s in bg.load_gates(out / f"{g}.toml").sources] for g in gates}
    pr_targets = {k: _norm_path(v) for k, v in package_benches(suite["package"])[1].items()}
    bench_of = {
        g: _resolve_bench(suite["package"], g, gate_meta(suite, g)[1], cfg_srcs[g], pr_targets)
        for g in gates
    }
    pr_src_of = {g: pr_targets.get(bench_of[g], cfg_srcs[g][0]) for g in gates}
    sources_of = {g: list(dict.fromkeys([pr_src_of[g], *cfg_srcs[g]])) for g in gates}
    flags = [] if features == "default" else ["--features", features]
    bins = out / "bins"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    code, msgs = bg.run_cargo(_cargo_bench(suite["package"], flags, [bench_of[g] for g in gates]))
    if code != 0:
        return 2
    for g in gates:
        rec = {"rev": None, "applied": None, "files": bg.digests(sources_of[g])}
        _stage(bg, _select_bench(bg, msgs, bench_of[g]), bins / g / "pr", rec)

    no_base: list[str] = []
    subprocess.run(
        ["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", "HEAD^1"], check=True
    )
    try:
        legacy = suite_name == "gateway" and not Path("model_gateway/benches/Cargo.toml").is_file()
        if legacy:
            msg = "Base checkout lacks model_gateway/benches/Cargo.toml; building legacy smg."
            print(f"::notice::{msg}", flush=True)
        base_pkg = "smg" if legacy else suite["package"]
        raw_manifest, raw_targets = package_benches(base_pkg)
        base_manifest = _norm_path(raw_manifest)
        base_targets = {k: _norm_path(v) for k, v in raw_targets.items()}
        based, base_bench_of = [], {}
        for g in gates:
            same = [n for n, s in base_targets.items() if s == pr_src_of[g]]
            b_name = (
                bench_of[g] if bench_of[g] in base_targets else (same[0] if len(same) == 1 else "")
            )
            if not b_name:
                (bins / g).mkdir(parents=True, exist_ok=True)
                (bins / g / "no-base").touch()
                no_base.append(g)
                msg = f"The base branch has no {bench_of[g]} bench ({g}); skipping base build."
                print(f"::notice::{msg}", flush=True)
            else:
                base_bench_of[g] = b_name
                based.append(g)

        def overlay_build(sub_gates: list[str]) -> str | None:
            union = list(dict.fromkeys(s for g in sub_gates for s in sources_of[g]))
            overlay = bg.sources_at(union, head)
            head_man = bool(base_manifest and overlay.get(base_manifest) is not None)
            active = {g: bench_of[g] if head_man else base_bench_of[g] for g in sub_gates}
            redirects: dict[str, str] = {}
            for g in sub_gates:
                old_src, new_src = base_targets[base_bench_of[g]], pr_src_of[g]
                if old_src != new_src:
                    overlay.setdefault(old_src, None)
                    if base_manifest and not head_man:
                        rel = os.path.relpath(new_src, Path(base_manifest).parent)
                        redirects[base_bench_of[g]] = Path(rel).as_posix()
            if redirects and base_manifest and Path(base_manifest).is_file():
                text = Path(base_manifest).read_text(encoding="utf-8")
                overlay[base_manifest] = _redirect_manifest(text, redirects).encode("utf-8")
            lock = Path("Cargo.lock")
            before = bg.place_sources(overlay)
            before.setdefault("Cargo.lock", lock.read_bytes() if lock.exists() else None)
            try:
                digests = {g: bg.digests(sources_of[g]) for g in sub_gates}
                cmd = _cargo_bench(base_pkg, flags, [active[g] for g in sub_gates])
                code, msgs = bg.run_cargo(cmd)
            finally:
                bg.place_sources(before)
            if code != 0:
                return f"The bench sources of {head} did not build here (cargo exited with {code})"
            try:
                selected = {g: _select_bench(bg, msgs, active[g], pr_src_of[g]) for g in sub_gates}
            except ValueError as err:
                return str(err)
            for g, exe in selected.items():
                rec = {"rev": head, "applied": True, "files": digests[g]}
                _stage(bg, exe, bins / g / "base", rec)
            return None

        if based:
            if legacy:
                cmd = _cargo_bench(base_pkg, flags, [base_bench_of[g] for g in based])
                code, msgs = bg.run_cargo(cmd)
                if code != 0:
                    return 2
                for g in based:
                    rec = {"rev": None, "applied": None, "files": bg.digests(sources_of[g])}
                    _stage(bg, _select_bench(bg, msgs, base_bench_of[g]), bins / g / "base", rec)
            elif overlay_build(based) is not None:
                msg = "Shared base build with head bench sources failed; rebuilding each gate separately."
                print(f"::notice::{msg}", flush=True)
                for g in based:
                    if (reason := overlay_build([g])) is None:
                        continue
                    b_name = base_bench_of[g]
                    lock = Path("Cargo.lock")
                    lock_before = lock.read_bytes() if lock.exists() else None
                    try:
                        code, msgs = bg.run_cargo(_cargo_bench(base_pkg, flags, [b_name]))
                    finally:
                        bg.place_sources({"Cargo.lock": lock_before})
                    if code != 0:
                        return 2
                    exe = _select_bench(bg, msgs, b_name, base_targets[b_name])
                    tracked = list(dict.fromkeys([*sources_of[g], base_targets[b_name]]))
                    files = bg.digests(tracked)
                    rec = {"rev": head, "applied": False, "reason": reason, "files": files}
                    _stage(bg, exe, bins / g / "base", rec)
    finally:
        subprocess.run(["git", "checkout", "--quiet", head], check=True)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if check_identical and no_base:
        names = ", ".join(f"`{g}`" for g in no_base)
        _append(
            summary,
            "### Gates without a base target\n\n"
            f"Skipped baseline build and regression comparison for {names}: the base branch "
            "lacks the benchmark target, so `measure` runs the pull request binary alone.\n\n",
        )

    measure_gates, identical = [], []
    for g in gates:
        pair = bins / g
        if not check_identical or (pair / "no-base").is_file():
            measure_gates.append(g)
            continue
        b_bin, p_bin = pair / "base", pair / "pr"
        b_img = bg.image_of(b_bin)
        if bg.sha256_of(b_bin) == bg.sha256_of(p_bin) or (b_img and b_img == bg.image_of(p_bin)):
            res_root, md = out / "results" / g, out / "results" / g / "summary.md"
            repo_toml = Path(".github/bench-gates") / f"{g}.toml"
            toml = str(repo_toml if repo_toml.is_file() else out / f"{g}.toml")
            args = _run_args(toml, b_bin, p_bin, suite["cwd"], str(res_root / "bench-gate"))
            rc = bg.main([*args, "--summary", str(md)])
            if rc != 0:
                return rc
            text = md.read_text(encoding="utf-8")
            md.unlink(missing_ok=True)
            (res_root / "benchmark_output.txt").write_text(text, encoding="utf-8")
            _append(summary, f"## `{g}`\n\n{text}\n")
            shutil.rmtree(pair)
            identical.append(g)
        else:
            measure_gates.append(g)

    if measure_gates:
        bins.mkdir(parents=True, exist_ok=True)
        (bins / "gates.json").write_text(json.dumps(measure_gates) + "\n")
    _append(
        os.environ.get("GITHUB_OUTPUT"),
        f"measure_gates={json.dumps(measure_gates)}\n"
        f"has_measure_gates={'true' if measure_gates else 'false'}\n"
        f"has_identical_results={'true' if identical else 'false'}\n"
        f"no_base_gates={json.dumps(no_base)}\n",
    )
    return 0


def measure_gate(suite_name: str, bins: Path, gate: str, *, suites: dict = SUITES) -> int:
    cwd, pair = suites[suite_name]["cwd"], bins.resolve() / gate
    pr_bin = pair / "pr"
    pr_bin.chmod(pr_bin.stat().st_mode | 0o111)
    if (pair / "no-base").is_file():
        msg = (
            f"The base branch has no {gate} benchmark target, so baseline comparison and "
            "regression thresholds were skipped; the pull request binary ran alone."
        )
        print(f"::notice::{msg}", flush=True)
        _append(
            os.environ.get("GITHUB_STEP_SUMMARY"),
            f"## `{gate}` (smoke run, no base target)\n\n{msg}\n\n",
        )
        env = {**os.environ, "CRITERION_HOME": str(Path.cwd().resolve() / "target/criterion")}
        return subprocess.call([str(pr_bin), "--bench", "--noplot"], cwd=cwd, env=env)
    base_bin = pair / "base"
    base_bin.chmod(base_bin.stat().st_mode | 0o111)
    run = _run_args(f".github/bench-gates/{gate}.toml", base_bin, pr_bin, cwd, "bench-gate")
    return subprocess.call([sys.executable, "scripts/bench_gate.py", *run])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    if not argv or argv[0] not in ("build", "measure"):
        parser.add_argument("--suite", choices=tuple(SUITES), default="gateway")
        parser.add_argument("base")
        args = parser.parse_args(argv[1:] if argv[:1] == ["plan"] else argv)
        print("plan=" + json.dumps(plan(args.base, args.suite)))
        return 0
    sub = parser.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build")
    bp.add_argument("--suite", choices=tuple(SUITES), default="gateway")
    bp.add_argument("--features", required=True)
    bp.add_argument("--out", type=Path, required=True)
    bp.add_argument("--check-identical", action="store_true")
    bp.add_argument("gates", nargs="+")
    mp = sub.add_parser("measure")
    mp.add_argument("--suite", choices=tuple(SUITES), default="gateway")
    mp.add_argument("--bins", type=Path, required=True)
    mp.add_argument("gate")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        return build_suite(
            args.suite, args.features, args.out, args.gates, check_identical=args.check_identical
        )
    return measure_gate(args.suite, args.bins, args.gate)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
