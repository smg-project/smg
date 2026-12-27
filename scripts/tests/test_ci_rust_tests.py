"""The Rust test shards of PR Test (SMG) agree with the workspace.

scripts/ci_rust_tests.sh holds the shard table and the rust-* path filters of
detect-changes (pr-test-rust.yml) select the shards a pull request runs. These
tests pin what keeps that split a faithful partition of `cargo test` over the
workspace: every workspace package is tested by exactly one shard, a shard's
filter covers every crate its packages depend on (transitively, every
dependency kind) plus the build infrastructure, and the matrix step maps the
matched filters to the shards.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ci_rust_tests.sh"
WORKFLOW = REPO / ".github" / "workflows" / "pr-test-rust.yml"

INFRA_FILES = (
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".cargo/config.toml",
    ".github/actions/setup-rust/action.yml",
    "scripts/ci_rust_tests.sh",
    "scripts/ci_install_rust.sh",
    "scripts/ci_apt_mirror.sh",
    "scripts/ci_apt_install.sh",
    "scripts/ci_apt_update.sh",
    "scripts/ci_retry.sh",
    "scripts/ci_install_build_deps.sh",
    "scripts/ci_install_protoc.sh",
    ".github/workflows/pr-test-rust.yml",
)


def script(*args: str) -> str:
    return subprocess.run(
        ["bash", str(SCRIPT), *args], check=True, capture_output=True, text=True, cwd=REPO
    ).stdout


def shard_table() -> list[dict]:
    rows = []
    for line in script("list").splitlines():
        shard, filt, needs, timeout = line.split()
        rows.append({"shard": shard, "filter": filt, "needs": needs, "test_timeout": int(timeout)})
    return rows


def path_filters() -> dict[str, list[str]]:
    """The detect-changes filters, each flattened to its patterns (YAML anchors included)."""
    workflow = yaml.safe_load(WORKFLOW.read_text())
    steps = workflow["jobs"]["detect-changes"]["steps"]
    step = next(s for s in steps if str(s.get("uses", "")).startswith("dorny/paths-filter"))
    assert step["with"].get("predicate-quantifier") == "some-with-excludes", (
        "the `!` patterns need some-with-excludes"
    )

    def flatten(item):
        if isinstance(item, list):
            return [p for sub in item for p in flatten(sub)]
        return [item]

    return {
        name: flatten(patterns)
        for name, patterns in yaml.safe_load(step["with"]["filters"]).items()
    }


def glob_matches(pattern: str, path: str) -> bool:
    regex = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            regex += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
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
    return re.fullmatch(regex, path) is not None


def filter_matches(patterns: list[str], path: str) -> bool:
    """paths-filter under some-with-excludes: some positive pattern matches, no `!` pattern does."""
    positive = [p for p in patterns if not p.startswith("!")]
    negative = [p[1:] for p in patterns if p.startswith("!")]
    return any(glob_matches(p, path) for p in positive) and not any(
        glob_matches(p, path) for p in negative
    )


def shards_for_path(path: str) -> list[str]:
    """Run the PR matrix selection with the workflow filters matched by one file."""
    matched = [name for name, patterns in path_filters().items() if filter_matches(patterns, path)]
    return [row["shard"] for row in json.loads(script("matrix", json.dumps(matched), "false"))]


def workspace() -> dict[str, dict]:
    """Every workspace member: its directory and the member names it depends on through a path."""
    root = tomllib.loads((REPO / "Cargo.toml").read_text())
    members = {}
    by_dir = {}
    for member in root["workspace"]["members"]:
        manifest = tomllib.loads((REPO / member / "Cargo.toml").read_text())
        members[manifest["package"]["name"]] = {"dir": member, "manifest": manifest}
        by_dir[(REPO / member).resolve()] = manifest["package"]["name"]
    for name, info in members.items():
        deps = set()
        for dep_name, spec in table_items(info["manifest"]):
            if not isinstance(spec, dict):
                continue
            if "path" in spec:
                deps.add(by_dir[(REPO / info["dir"] / spec["path"]).resolve()])
            elif spec.get("workspace"):
                # A `workspace = true` dependency on a member goes through [workspace.dependencies].
                ws = root["workspace"]["dependencies"].get(dep_name)
                if isinstance(ws, dict) and "path" in ws:
                    deps.add(by_dir[(REPO / ws["path"]).resolve()])
        info["deps"] = deps - {name}
    return members


def table_items(manifest: dict):
    for k in ("dependencies", "dev-dependencies", "build-dependencies"):
        yield from manifest.get(k, {}).items()
    for target in manifest.get("target", {}).values():
        for k in ("dependencies", "dev-dependencies", "build-dependencies"):
            yield from target.get(k, {}).items()


def closure(members: dict[str, dict], names: list[str]) -> set[str]:
    seen, todo = set(), list(names)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo.extend(members[name]["deps"])
    return seen


def feature_closure(manifest: dict, seeds: list[str]) -> set[str]:
    features = manifest.get("features", {})
    todo, on = list(seeds), set()
    while todo:
        feature = todo.pop()
        if feature in on:
            continue
        on.add(feature)
        todo.extend(
            name
            for name in features.get(feature, [])
            if not name.startswith("dep:") and "/" not in name
        )
    return on


_RUST_NON_CODE = re.compile(
    r"//[^\n]*"
    r"|/\*(?:[^*]|\*(?!/))*\*/"
    r'|b?r(?P<h>#*)"[\s\S]*?"(?P=h)'
    r'|b?"(?:\\.|[^"\\])*"'
    r"|b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|[^\n])|[^'\\\n])'",
    re.DOTALL,
)
_RUST_MOD_TOKEN = re.compile(
    r'b?r(?P<h>#*)"[\s\S]*?"(?P=h)'
    r'|b?"(?:\\.|[^"\\])*"'
    r"|b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|[^\n])|[^'\\\n])'"
    r'|(?P<include>(?<![.#\w])include!\s*\(\s*"(?P<inc_path>[^"]+)"\s*\))'
    r"|(?P<attr>#\[)"
    r"|(?P<vis>(?<![.#\w])pub(?:\s*\([^)]*\)|\b))"
    r"|(?P<mod>(?<![.#\w])mod\s+(?P<mod_name>[A-Za-z_]\w*)\s*(?P<mod_end>[;{]))"
    r"|(?P<brace>[{}])"
    r"|(?P<other>[A-Za-z_]\w*|\S)",
    re.DOTALL,
)
_RUST_ITEM = re.compile(
    r"((?:#\[[^\]]*\]\s*)*)(pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)*"
    r"(?:fn\s+(\w+)|(impl)(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:<>,\s]+\s+for\s+)?(\w+)|mod\s+(\w+))"
)


def strip_rust_comments(src: str) -> str:
    """Strip Rust line and block comments while keeping string and char literals intact."""
    return _RUST_NON_CODE.sub(
        lambda m: " " if m.group(0).startswith(("//", "/*")) else m.group(0), src
    )


def _use_aliases(clean: str) -> tuple[dict[str, set[str]], list[tuple[str, str, str]]]:
    """Return alias->origins mappings from `use ... as ...` statements plus pub-use alias tuples."""
    aliases: dict[str, set[str]] = {}
    pub_aliases: list[tuple[str, str, str]] = []
    for m in re.finditer(r"(pub(?:\s*\([^)]*\))?\s+)?\buse\s+([^;]+);", clean):
        is_pub = bool(m.group(1))
        body = m.group(2)
        pairs: list[tuple[str, str]] = []
        for seg, alias in re.findall(
            r"\b([A-Za-z_]\w*)\s*::\s*\{[^{}]*\bself\s+as\s+([A-Za-z_]\w*)\b", body
        ):
            if alias != "_":
                pairs.append((seg, alias))
        for orig, alias in re.findall(r"\b([A-Za-z_]\w*)\s+as\s+([A-Za-z_]\w*)\b", body):
            if orig != "self" and alias != "_":
                pairs.append((orig, alias))
        for orig, alias in pairs:
            aliases.setdefault(alias, set()).add(orig)
            if is_pub:
                pub_aliases.append((body, orig, alias))
    return aliases, pub_aliases


def _expand_aliases(tokens: set[str], aliases: dict[str, set[str]]) -> set[str]:
    """Close a token set under `use ... as ...` aliases in the same file."""
    expanded = set(tokens)
    queue = list(tokens)
    while queue:
        tok = queue.pop()
        for orig in aliases.get(tok, ()):
            if orig not in expanded:
                expanded.add(orig)
                queue.append(orig)
    return expanded


def gc_hits_in_sources(
    sources: dict[str, str],
    pub_gc: set[tuple[str, str]],
    *,
    allow_env_decl_in: str | None = None,
) -> list[str]:
    """Return any SMG_TEST_GRAND_CENTRAL literal or pub_gc symbol references in Rust sources."""
    hits: set[str] = set()
    tokens: set[str] = set()
    for name, src in sources.items():
        env_check = strip_rust_comments(src)
        if name == allow_env_decl_in:
            env_check = re.sub(
                r'pub\s+const\s+GRAND_CENTRAL_ENV\s*:\s*&str\s*=\s*"SMG_TEST_GRAND_CENTRAL"\s*;',
                "",
                env_check,
                count=1,
            )
        if "SMG_TEST_GRAND_CENTRAL" in env_check:
            hits.add(f"SMG_TEST_GRAND_CENTRAL ({name})")
        tokens.update(re.findall(r"(?<!\.)\b[A-Za-z_]\w*\b", _RUST_NON_CODE.sub(" ", src)))
    for mod, item in pub_gc:
        if item in tokens and (mod == "lib" or mod in tokens):
            hits.add(f"{mod}::{item}")
    return sorted(hits)


def grand_central_skip_tests() -> list[str]:
    """Gateway integration binaries listed in GRAND_CENTRAL_SKIP_TESTS."""
    m = re.search(r"GRAND_CENTRAL_SKIP_TESTS='\n(.*?)\n'", SCRIPT.read_text(), re.S)
    assert m is not None, "ci_rust_tests.sh must define GRAND_CENTRAL_SKIP_TESTS"
    return [line.strip() for line in m.group(1).splitlines() if line.strip()]


def harness_gc_items(
    harness_src: Path = REPO / "model_gateway/test_harness/src",
) -> tuple[set[tuple[str, str]], list[tuple[str, str, list[str]]]]:
    """Fixed-point of smg-test-harness items reaching grand_central_forced, plus any test hits."""
    file_tokens: dict[str, set[str]] = {}
    lib_items: list[tuple[str, str, bool, set[str]]] = []
    test_items: list[tuple[str, str, set[str]]] = []
    pub_aliases: list[tuple[str, str, str, str]] = []
    lib_clean = _RUST_NON_CODE.sub(" ", (harness_src / "lib.rs").read_text())
    lib_reexports = " ".join(re.findall(r"pub\s+use\s+[^;]+;", lib_clean))
    cfg_test_mods = set(re.findall(r"#\[cfg\(test\)\]\s*mod\s+(\w+)\s*;", lib_clean))
    for path in sorted(harness_src.rglob("*.rs")):
        clean = _RUST_NON_CODE.sub(" ", path.read_text())
        mod_name = path.stem if path.name != "mod.rs" else path.parent.name
        file_aliases, file_pub_aliases = _use_aliases(clean)
        for body, orig, alias in file_pub_aliases:
            pub_aliases.append((mod_name, body, orig, alias))
        file_tokens.setdefault(mod_name, set()).update(
            _expand_aliases(set(re.findall(r"\b[A-Za-z_]\w*\b", clean)), file_aliases)
        )
        i, n, depth = 0, len(clean), 0
        while i < n:
            if depth == 0 and (m := _RUST_ITEM.match(clean, i)):
                is_pub = bool(m.group(2) or m.group(4))
                name = m.group(3) or m.group(5) or m.group(6)
                is_test = bool(re.search(r"#\[(?:cfg\(test\)|(?:tokio::)?test\b)", m.group(1)))
                j, nest = m.end(), 0
                while j < n and not (nest == 0 and clean[j] in "{;"):
                    nest = max(0, nest + (clean[j] in "([") - (clean[j] in ")]"))
                    j += 1
                if j < n and clean[j] == "{":
                    start, d, j = j, 1, j + 1
                    while j < n and d > 0:
                        d += (clean[j] == "{") - (clean[j] == "}")
                        j += 1
                    toks = _expand_aliases(
                        set(re.findall(r"(?<!\.)\b[A-Za-z_]\w*\b", clean[start:j])), file_aliases
                    )
                    if is_test or mod_name in cfg_test_mods:
                        test_items.append((mod_name, name, toks))
                    else:
                        lib_items.append((mod_name, name, is_pub, toks))
                    i = j
                    continue
            depth = max(0, depth + (clean[i] == "{") - (clean[i] == "}"))
            i += 1

    gc_items: dict[tuple[str, str], bool] = {
        ("lib", "GRAND_CENTRAL_ENV"): True,
        ("lib", "grand_central_forced"): True,
    }

    def calls(caller_mod: str, body_toks: set[str], target: tuple[str, str], pub: bool) -> bool:
        t_mod, t_name = target
        return t_name in body_toks and (
            t_mod == caller_mod or (pub and (t_mod == "lib" or t_mod in file_tokens[caller_mod]))
        )

    changed = True
    while changed:
        changed = False
        for mod_name, name, is_pub, toks in lib_items:
            if (mod_name, name) not in gc_items and any(
                calls(mod_name, toks, target, pub) for target, pub in gc_items.items()
            ):
                gc_items[(mod_name, name)] = is_pub
                changed = True
        for (src_mod, item), pub in list(gc_items.items()):
            if (
                pub
                and src_mod != "lib"
                and ("lib", item) not in gc_items
                and re.search(rf"\b{src_mod}\s*::\s*(?:\*|[^;]*\b{item}\b)", lib_reexports)
            ):
                gc_items[("lib", item)] = True
                changed = True
            for mod_name, body, orig, alias in pub_aliases:
                if not (pub or src_mod == mod_name):
                    continue
                if item == orig and (
                    src_mod in (mod_name, "lib") or re.search(rf"\b{src_mod}\b", body)
                ):
                    if (mod_name, alias) not in gc_items:
                        gc_items[(mod_name, alias)] = True
                        changed = True
                if pub and src_mod == orig and (alias, item) not in gc_items:
                    gc_items[(alias, item)] = True
                    changed = True

    pub_gc = {target for target, pub in gc_items.items() if pub}
    test_hits = [
        (mod, name, sorted(f"{t[0]}::{t[1]}" for t in gc_items if calls(mod, toks, t, gc_items[t])))
        for mod, name, toks in test_items
        if any(calls(mod, toks, t, gc_items[t]) for t in gc_items)
    ]
    return pub_gc, test_hits


def integration_binary_files(root_file: Path) -> set[Path]:
    """Transitive Rust source files included by one gateway integration binary."""
    root_resolved = root_file.resolve()
    seen: set[Path] = set()
    stack = [root_resolved]
    while stack:
        f = stack.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        txt = strip_rust_comments(f.read_text())
        if f == root_resolved or f.name == "mod.rs":
            dirs = [f.parent]
        else:
            dirs = [f.parent / f.stem, f.parent]
        i, n, depth = 0, len(txt), 0
        inline_mods: list[tuple[int, str]] = []
        pending_path: str | None = None
        while m := _RUST_MOD_TOKEN.search(txt, i):
            if m.group("attr"):
                j, bdepth = m.end(), 1
                while j < n and bdepth > 0:
                    if nm := _RUST_NON_CODE.match(txt, j):
                        j = nm.end()
                        continue
                    bdepth += (txt[j] == "[") - (txt[j] == "]")
                    j += 1
                if pm := re.search(r'\bpath\s*=\s*"([^"]+)"', txt[m.end() : max(m.end(), j - 1)]):
                    pending_path = pm.group(1)
                i = j
                continue
            if m.group("vis"):
                i = m.end()
                continue
            if m.group("mod"):
                mod_name = m.group("mod_name")
                mod_end = m.group("mod_end")
                path_attr = pending_path
                pending_path = None
                inline_rel = Path(*[seg for _, seg in inline_mods]) if inline_mods else Path()
                if mod_end == "{":
                    depth += 1
                    inline_mods.append((depth, path_attr or mod_name))
                else:
                    bases = [base / inline_rel for base in dirs]
                    if path_attr:
                        for base in bases:
                            if (cand := (base / path_attr).resolve()).is_file():
                                stack.append(cand)
                                break
                    else:
                        found = False
                        for base in bases:
                            for cand in (base / f"{mod_name}.rs", base / mod_name / "mod.rs"):
                                if cand.is_file():
                                    stack.append(cand.resolve())
                                    found = True
                                    break
                            if found:
                                break
                i = m.end()
                continue
            if m.group("include"):
                pending_path = None
                inc_path = m.group("inc_path")
                for base in (f.parent, *dirs):
                    if (cand := (base / inc_path).resolve()).is_file():
                        stack.append(cand)
                        break
                i = m.end()
                continue
            pending_path = None
            if brace := m.group("brace"):
                if brace == "{":
                    depth += 1
                else:
                    depth = max(0, depth - 1)
                    while inline_mods and inline_mods[-1][0] > depth:
                        inline_mods.pop()
            i = m.end()
    return seen


class ShardTableTests(unittest.TestCase):
    def test_every_package_is_tested_by_exactly_one_shard(self):
        members = workspace()
        owners: dict[str, set[str]] = {}
        for row in shard_table():
            for package in script("packages", row["shard"]).split():
                owners.setdefault(package, set()).add(row["shard"])
        self.assertEqual(
            set(owners),
            set(members),
            "a shard names a package outside the workspace, or a member has no shard",
        )
        for name in members:
            shards = owners[name]
            if name == "smg":
                self.assertEqual(shards, {"gateway-unit", "gateway-integration"})
            else:
                self.assertEqual(len(shards), 1, f"{name} is tested by {sorted(shards)}")

    def test_shard_filters_cover_the_dependency_closures(self):
        members = workspace()
        filters = path_filters()
        for row in shard_table():
            patterns = filters[row["filter"]]
            for name in sorted(closure(members, script("packages", row["shard"]).split())):
                crate = members[name]["dir"]
                probes = ["Cargo.toml", "src/lib.rs", "src/main.rs"]
                if crate == "model_gateway":
                    probes.append("src/cli/mod.rs")
                # The target directories cargo discovers, where the crate has Rust sources in them.
                probes += [
                    f"{d}/probe.rs"
                    for d in ("tests", "benches", "examples")
                    if any((REPO / crate / d).rglob("*.rs"))
                ]
                probes += ["build.rs"] if (REPO / crate / "build.rs").exists() else []
                for rel in probes:
                    path = f"{crate}/{rel}"
                    self.assertTrue(
                        filter_matches(patterns, path),
                        f"shard {row['shard']}: filter {row['filter']} misses {path} (a dependency of the shard)",
                    )

    def test_shard_filters_cover_the_build_infrastructure(self):
        # The workflow's rust-ci filter is its own copy of this list (it comes
        # before the rust-infra anchor, so it cannot reuse it) and the only
        # gate for rust-lint and the aarch64 job, so it is read beside the
        # shard filters.
        filters = path_filters()
        for name in sorted({row["filter"] for row in shard_table()} | {"rust-ci"}):
            for path in INFRA_FILES:
                self.assertTrue(filter_matches(filters[name], path), f"{name} misses {path}")
        missing = sorted(set(filters["rust-infra"]) - set(filters["rust-ci"]))
        self.assertEqual(missing, [], f"rust-ci misses rust-infra patterns: {missing}")

    def test_nextest_config_selects_the_shards_that_use_it(self):
        selected = [row["shard"] for row in shard_table() if "nextest" in row["needs"].split(",")]
        self.assertEqual(
            selected, ["gateway-integration", "tokenizer", "multimodal", "symphony", "engine", "kv"]
        )
        self.assertEqual(shards_for_path(".config/nextest.toml"), selected)

    def test_shard_filters_exclude_unrelated_crates(self):
        filters = path_filters()
        self.assertFalse(filter_matches(filters["rust-tokenizer"], "model_gateway/src/lib.rs"))
        self.assertFalse(filter_matches(filters["rust-multimodal"], "crates/tokenizer/src/lib.rs"))
        self.assertFalse(filter_matches(filters["rust-gateway"], "docs/README.md"))

    def test_the_kv_filter_covers_the_source_the_grand_central_crates_test_reads(self):
        # Grand Central's binary test holds its allocator settings to
        # the gateway's constant, read from this file by path: a change there
        # can change its result, so it runs the kv shard.
        path = "model_gateway/src/observability/metrics.rs"
        test = REPO / "crates" / "grand_central" / "tests" / "binary.rs"
        self.assertIn(f'"/../../{path}"', test.read_text())
        filters = path_filters()
        self.assertTrue(filter_matches(filters["rust-kv"], path), path)
        # Only that file: the rest of the gateway changes no test of the shard.
        self.assertFalse(filter_matches(filters["rust-kv"], "model_gateway/src/lib.rs"))

    def test_the_engine_filter_covers_the_schema_the_harness_coverage_test_reads(self):
        # The harness's coverage test holds its known gaps file to Grand
        # Central's spec schema, read from this file by path: a change there
        # can change its result, so it runs the engine shard.
        path = "crates/grand_central/policyspec.schema.json"
        source = REPO / "crates" / "gateway_e2e" / "src" / "coverage.rs"
        self.assertIn('"/../grand_central/policyspec.schema.json"', source.read_text())
        filters = path_filters()
        self.assertTrue(filter_matches(filters["rust-engine"], path), path)
        # Only that file: the rest of Grand Central changes no test of the shard.
        source = "crates/grand_central/src/lib.rs"
        self.assertFalse(filter_matches(filters["rust-engine"], source))

    def test_the_kv_filter_covers_the_gate_files_the_grand_central_crates_page_test_reads(self):
        # Grand Central's page test holds its benchmarks page's table of
        # gates to the gate files, read from this folder by path: a change
        # there can change its result, so it runs the kv shard.
        folder = ".github/bench-gates"
        case = REPO / "crates" / "grand_central" / "tests" / "readme_cases" / "benchmarks.rs"
        self.assertIn(f'"../../{folder}"', case.read_text())
        filters = path_filters()
        gates = sorted((REPO / folder).glob("*.toml"))
        self.assertTrue(gates, folder)
        for gate in gates:
            path = f"{folder}/{gate.name}"
            self.assertTrue(filter_matches(filters["rust-kv"], path), path)
        # Only that folder: a benchmark workflow's change runs no test of the shard.
        workflow = ".github/workflows/benchmark-policy-store.yml"
        self.assertFalse(filter_matches(filters["rust-kv"], workflow))

    def test_the_gateway_filter_covers_the_sources_its_integration_tests_read(self):
        # The metrics catalogue test walks these roots for recorder and family
        # names, and the dashboard test reads the chart: a change there can
        # change their result, so it runs the gateway shards.
        for path in (
            "bindings/python/src/lib.rs",
            "clients/rust/src/lib.rs",
            "examples/wasm/wasm-guest-storage-hook-passthrough/src/lib.rs",
            "deploy/helm/smg/templates/grafana-dashboard.yaml",
        ):
            self.assertIn("gateway-integration", shards_for_path(path), path)
        # Only the Rust sources under those roots: a Python client, a Java
        # client or a README there changes no Rust test's result.
        for path in (
            "bindings/python/src/smg/router_args.py",
            "clients/python/smg_client/client.py",
            "clients/java/pom.xml",
            "examples/rl/refit_from_disk.py",
            "examples/wasm/README.md",
        ):
            self.assertNotIn("gateway-integration", shards_for_path(path), path)

    def test_the_kv_shard_builds_the_example_policy_plugin_and_requires_it(self):
        # The Grand Central crate's tests load the example plugin as its own build
        # line wrote it: the shard that runs them builds it first, requires
        # it, and runs on a change to the example or to the tool's installer.
        row = next(r for r in shard_table() if r["shard"] == "kv")
        self.assertEqual(row["needs"], "policy-guest,policy-import,nextest")
        workflow = WORKFLOW.read_text()
        # The step: the pinned tool, the line a user runs, then, inside the
        # guest's directory, the repository's formatter (nightly) and the
        # pinned clippy, which the workspace's own runs do not reach.
        step = workflow.split("- name: Build the example policy plugin", 1)[1]
        step = step.split("\n      - name:", 1)[0]
        for line in (
            "bash scripts/ci_install_wasm_tools.sh",
            "bash examples/wasm/wasm-guest-policy/build.sh",
            "cd examples/wasm/wasm-guest-policy",
            "rustup toolchain install nightly --profile minimal --component rustfmt",
            "cargo +nightly fmt -- --check",
            "cargo clippy --locked --target wasm32-unknown-unknown --target-dir target -- -D warnings",
        ):
            self.assertIn(line, step)
        self.assertIn(
            "SMG_REQUIRE_POLICY_GUEST: ${{ contains(matrix.needs, 'policy-guest') && '1' || '' }}",
            workflow,
        )
        filters = path_filters()
        for path in (
            "examples/wasm/wasm-guest-policy/src/lib.rs",
            "examples/wasm/wasm-guest-policy/Cargo.lock",
            "examples/wasm/wasm-guest-policy/build.sh",
            "scripts/ci_install_wasm_tools.sh",
        ):
            self.assertTrue(filter_matches(filters["rust-kv"], path), path)
        # The other guests are the agentic shard's: they do not run this one.
        self.assertFalse(
            filter_matches(filters["rust-kv"], "examples/wasm/wasm-guest-storage-hook/src/lib.rs")
        )

    def test_the_kv_shard_turns_on_every_feature_a_policy_test_target_requires(self):
        # cargo skips a test target whose required features are off, in
        # silence: the shard's line turns each of them on.
        manifest = tomllib.loads((REPO / "crates/grand_central/Cargo.toml").read_text())
        package = manifest["package"]["name"]
        line = next(
            text
            for text in SCRIPT.read_text().splitlines()
            if f"-p {package} " in text and "--features" in text
        )
        todo = ["default"] + [
            feature.split("/", 1)[1]
            for feature in re.search(r"--features ([^\s\"]+)", line).group(1).split(",")
            if feature.startswith(f"{package}/")
        ]
        on = feature_closure(manifest, todo)
        for target in manifest.get("test", []):
            for need in target.get("required-features", []):
                self.assertIn(need, on, f"the kv shard would skip tests/{target['name']}.rs")

    def _assert_engine_shard_enables_test_target_features(self, manifest_rel: str) -> None:
        manifest = tomllib.loads((REPO / manifest_rel).read_text())
        package = manifest["package"]["name"]
        commands = script("commands", "engine").splitlines()
        line = next(text for text in commands if f"-p {package} " in text and "--features" in text)
        match = re.search(r"--features (\S+)", line)
        self.assertIsNotNone(match, f"the engine shard command for {package} lacks --features")
        todo = ["default"] + [
            feature.split("/", 1)[1]
            for feature in match.group(1).split(",")
            if feature.startswith(f"{package}/")
        ]
        on = feature_closure(manifest, todo)
        required = [
            (target["name"], need)
            for target in manifest.get("test", [])
            for need in target.get("required-features", [])
        ]
        self.assertTrue(required, f"{manifest_rel} has no [[test]] target with required-features")
        for target_name, need in required:
            self.assertIn(need, on, f"the engine shard would skip tests/{target_name}.rs")

    def test_the_engine_shard_turns_on_every_feature_a_grpc_client_test_target_requires(self):
        self._assert_engine_shard_enables_test_target_features("crates/grpc_client/Cargo.toml")

    def test_the_engine_shard_turns_on_every_feature_an_engine_servicer_test_target_requires(self):
        self._assert_engine_shard_enables_test_target_features("crates/engine_servicer/Cargo.toml")

    def test_the_kv_shard_builds_the_example_controller_outside_the_workspace(self):
        # The example controller is also built where a user stands: its own
        # script writes it outside the workspace with the crate named by
        # git from a snapshot of the checkout, and its cases run there.
        row = next(r for r in shard_table() if r["shard"] == "kv")
        self.assertIn("policy-import", row["needs"].split(","))
        workflow = WORKFLOW.read_text()
        step = workflow.split("- name: Build the example controller outside the workspace", 1)[1]
        step = step.split("\n      - name:", 1)[0]
        for line in (
            "if: contains(matrix.needs, 'policy-import')",
            "bash examples/grand-central/own-repository.sh "
            '"${RUNNER_TEMP}/own-controller" --snapshot',
            'cd "${RUNNER_TEMP}/own-controller"',
            "cargo test",
        ):
            self.assertIn(line, step)
        filters = path_filters()
        for path in (
            "examples/grand-central/own-repository.sh",
            "examples/grand-central/src/main.rs",
            "crates/grand_central/build.rs",
        ):
            self.assertTrue(filter_matches(filters["rust-kv"], path), path)

    def test_the_example_controllers_script_writes_a_repository_of_its_own(self):
        example = REPO / "examples" / "grand-central"
        own = example / "own-repository.sh"
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "own"
            subprocess.run(
                ["bash", str(own), str(dest), "file:///a/checkout"], check=True, capture_output=True
            )
            text = (dest / "Cargo.toml").read_text()
            manifest = tomllib.loads(text)
            # The crate by git from the source it is handed, and no key the
            # workspace alone resolves.
            self.assertEqual(
                manifest["dependencies"]["smg-grand-central"],
                {"git": "file:///a/checkout", "features": ["controller"]},
            )
            self.assertNotIn("workspace", text)
            # The test-only dependencies at the versions the workspace names.
            workspace = tomllib.loads((REPO / "Cargo.toml").read_text())["workspace"][
                "dependencies"
            ]
            dev = manifest["dev-dependencies"]
            self.assertEqual(dev["serde_yaml"], workspace["serde_yaml"])
            # The allocator the example registers, as the workspace names it
            # and under the target rule the example's own manifest names.
            own_manifest = tomllib.loads((example / "Cargo.toml").read_text())
            (rule,) = own_manifest["target"]
            self.assertEqual(
                manifest["target"][rule]["dependencies"]["tikv-jemallocator"],
                workspace["tikv-jemallocator"],
            )
            self.assertEqual(dev["tokio"]["version"], workspace["tokio"]["version"])
            # The door case's dependencies: the mock engine by git from the
            # crate's own source, the client's transport as the workspace
            # names it, and the runtime features the example's manifest asks.
            self.assertEqual(dev["mock-worker"], {"git": "file:///a/checkout"})
            self.assertEqual(dev["tonic"], workspace["tonic"])
            self.assertEqual(
                dev["tokio"]["features"],
                own_manifest["dev-dependencies"]["tokio"]["features"],
            )
            # The decide case's dependency: the engine's client by git from
            # the crate's own source, which holds requests on the mock engine.
            self.assertEqual(dev["smg-grpc-client"], {"git": "file:///a/checkout"})
            # The crate's reference client, which asks the started binary its
            # decisions: a feature the tests alone turn on, in the example's
            # manifest and in the copy's.
            follower = {"git": "file:///a/checkout", "features": ["follower"]}
            self.assertEqual(dev["smg-grand-central"], follower)
            ours = own_manifest["dev-dependencies"]["smg-grand-central"]
            self.assertEqual(ours["features"], ["follower"])
            # The release profile the stock controller is built with, without
            # its per-package entries: a copy with none builds on cargo's
            # default profile, not the stock build's full LTO in one unit.
            release = tomllib.loads((REPO / "Cargo.toml").read_text())["profile"]["release"]
            release.pop("package", None)
            self.assertEqual(manifest["profile"], {"release": release})
            # The allocator's page setting, as the workspace's cargo
            # configuration holds it: without it an aarch64 build of the
            # copy runs on its build host's page size alone.
            key = "AARCH64_UNKNOWN_LINUX_GNU_JEMALLOC_SYS_WITH_LG_PAGE"
            ours = tomllib.loads((REPO / ".cargo" / "config.toml").read_text())["env"][key]
            written = tomllib.loads((dest / ".cargo" / "config.toml").read_text())
            self.assertEqual(written, {"env": {key: ours}})
            for name in (
                "src/main.rs",
                "tests/serve.rs",
                "policy.yaml",
                "Cargo.lock",
                "rust-toolchain.toml",
            ):
                self.assertTrue((dest / name).is_file(), name)
            # A directory that exists is refused.
            again = subprocess.run(["bash", str(own), str(dest)], capture_output=True, text=True)
            self.assertEqual(again.returncode, 2, again.stderr)
            self.assertIn("exists", again.stderr)
            # With no source named, the line is the guide's own.
            plain = Path(tmp) / "plain"
            subprocess.run(["bash", str(own), str(plain)], check=True, capture_output=True)
            line = next(
                entry
                for entry in (plain / "Cargo.toml").read_text().splitlines()
                if entry.startswith("smg-grand-central")
            )
            self.assertIn(line, (example / "README.md").read_text())
            # With --snapshot the source is a repository of one revision
            # beside the copy, made from this checkout's tracked files. The
            # revision is the script's own: a host whose configuration signs
            # every revision (here with a program that fails) signs none.
            snap = Path(tmp) / "snap"
            count = int(os.environ.get("GIT_CONFIG_COUNT") or 0)
            signing = {
                **os.environ,
                "GIT_CONFIG_COUNT": str(count + 2),
                f"GIT_CONFIG_KEY_{count}": "commit.gpgsign",
                f"GIT_CONFIG_VALUE_{count}": "true",
                f"GIT_CONFIG_KEY_{count + 1}": "gpg.program",
                f"GIT_CONFIG_VALUE_{count + 1}": "false",
            }
            subprocess.run(
                ["bash", str(own), str(snap), "--snapshot"],
                check=True,
                capture_output=True,
                env=signing,
            )
            source = Path(tmp) / "snap-source"
            named = tomllib.loads((snap / "Cargo.toml").read_text())["dependencies"]
            self.assertEqual(named["smg-grand-central"]["git"], f"file://{source}")
            for args, expected in (
                (("rev-list", "--count", "HEAD"), "1"),
                (("status", "--short"), ""),
            ):
                read = subprocess.run(
                    ["git", "-C", str(source), *args], check=True, capture_output=True, text=True
                )
                self.assertEqual(read.stdout.strip(), expected, args)
            for name in (
                "crates/grand_central/Cargo.toml",
                "crates/worker/proto/common.proto",
            ):
                self.assertTrue((source / name).is_file(), name)
        # A directory inside the checkout is refused and never made: the
        # workspace would claim the package.
        inside = example / "own-repository-refused"
        refused = subprocess.run(["bash", str(own), str(inside)], capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2, refused.stderr)
        self.assertIn("inside this checkout", refused.stderr)
        self.assertFalse(inside.exists())

    def test_the_example_controllers_script_refuses_any_taken_folder_before_it_writes(self):
        own = REPO / "examples" / "grand-central" / "own-repository.sh"
        # (arguments after <directory>, the folders already there, how each is there)
        cases = (
            ((), ("own",), "dir"),
            ((), ("own",), "dangling link"),
            (("--snapshot",), ("own",), "dir"),
            (("--snapshot",), ("own-source",), "dir"),
            (("--snapshot",), ("own", "own-source"), "dir"),
            (("--snapshot",), ("own",), "dangling link"),
            (("--snapshot",), ("own-source",), "dangling link"),
        )
        for args, taken, kind in cases:
            with (
                self.subTest(args=args, taken=taken, kind=kind),
                tempfile.TemporaryDirectory() as tmp,
            ):
                parent = Path(tmp).resolve()
                written = [parent / "own"] + ([parent / "own-source"] if args else [])
                for name in taken:
                    if kind == "dir":
                        (parent / name).mkdir()
                    else:
                        (parent / name).symlink_to(parent / "nowhere")
                refused = subprocess.run(
                    ["bash", str(own), str(parent / "own"), *args], capture_output=True, text=True
                )
                self.assertEqual(refused.returncode, 2, refused.stderr)
                self.assertEqual(
                    refused.stderr.strip(),
                    f"own-repository.sh: {parent / taken[0]} exists; this run writes "
                    f"{' '.join(map(str, written))}, so choose a directory where none of them exists",
                )
                for folder in written:
                    if folder.name not in taken:
                        self.assertFalse(folder.exists(), folder)

    def test_every_shard_has_a_filter_and_setup_flags_the_workflow_knows(self):
        filters = path_filters()
        workflow = WORKFLOW.read_text()
        for row in shard_table():
            self.assertIn(row["filter"], filters)
            for need in [] if row["needs"] == "-" else row["needs"].split(","):
                self.assertIn(
                    f"contains(matrix.needs, '{need}')",
                    workflow,
                    f"{row['shard']} needs {need}; no step is conditioned on it",
                )
            self.assertGreater(row["test_timeout"], 0)

    def test_the_gateway_integration_shards_run_once_more_with_grand_central_on(self):
        # The gateway's test harness turns Grand Central on for a whole run
        # where one value of the environment says so. The step sets that
        # value by the harness's own name and word, read from its source: a
        # rename there fails here, where the step would otherwise run the
        # classic policies a second time in silence.
        harness = (REPO / "model_gateway/test_harness/src/lib.rs").read_text()
        name = re.search(r'pub const GRAND_CENTRAL_ENV: &str = "(\w+)";', harness)
        word = re.search(
            r'std::env::var\(GRAND_CENTRAL_ENV\)\.is_ok_and\(\|value\| value == "(\w+)"\)', harness
        )
        self.assertIsNotNone(name, "the harness names its value in GRAND_CENTRAL_ENV")
        self.assertIsNotNone(word, "the harness holds the value to one word")
        value = f"{name.group(1)}={word.group(1)}"
        steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["rust-tests"]["steps"]
        names = [step.get("name") for step in steps]
        at = names.index("Run the Rust tests")
        plain, forced = steps[at], steps[at + 1]
        # Right behind the plain run, so nothing is built again: the plain
        # run's command with the value in front, under the plain run's bound.
        self.assertEqual(forced["name"], "Run the gateway's tests with Grand Central on")
        run = "bash scripts/ci_rust_tests.sh run ${{ matrix.shard }}"
        self.assertEqual(plain["run"].count(run), 1)
        self.assertEqual(forced["run"], plain["run"].replace(run, f"{value} {run}"))
        self.assertEqual(forced["timeout-minutes"], plain["timeout-minutes"])
        # A red case fails its shard: the step is a gate, as the plain run is.
        self.assertNotIn("continue-on-error", forced)
        # A successful integration build enables the second run even when
        # a test fails in the first run.
        self.assertEqual(steps[at - 1]["id"], "build-rust-tests")
        self.assertEqual(
            forced["if"],
            "!cancelled() && matrix.shard == 'gateway-integration'"
            " && steps.build-rust-tests.outcome == 'success'",
        )
        gateway = [row for row in shard_table() if row["shard"].startswith("gateway-")]
        self.assertEqual([row["shard"] for row in gateway], ["gateway-unit", "gateway-integration"])
        self.assertEqual(
            script("packages", "gateway-integration").split(),
            ["smg", "smg-gateway-tests", "smg-test-harness"],
        )
        # Both runs inherit the same runner. No extra tools should enable
        # SMG_REQUIRE_* checks on the plain run alone.
        self.assertEqual(gateway[1]["needs"], "nextest")

    def test_grand_central_skip_list_excludes_only_gc_independent_targets(self):
        # Only smg-test-harness's canonical GRAND_CENTRAL_ENV declaration reads
        # SMG_TEST_GRAND_CENTRAL; no other Rust source outside
        # model_gateway/test_harness/ and non-skipped gateway integration tests
        # mentions it.
        env_var = "SMG_TEST_GRAND_CENTRAL"
        harness_root = (REPO / "model_gateway/test_harness").resolve()
        integration_root = (REPO / "model_gateway/integration").resolve()
        top_roots = sorted({REPO / Path(info["dir"]).parts[0] for info in workspace().values()})
        for root in top_roots:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d != "target")
                cur = Path(dirpath).resolve()
                if cur in (harness_root, integration_root):
                    dirnames.clear()
                    continue
                for filename in sorted(filenames):
                    if filename.endswith(".rs"):
                        path = cur / filename
                        self.assertNotIn(env_var, path.read_text(), str(path.relative_to(REPO)))
        harness_sources = {}
        for dirpath, dirnames, filenames in os.walk(harness_root):
            dirnames[:] = sorted(d for d in dirnames if d != "target")
            for filename in sorted(filenames):
                if filename.endswith(".rs"):
                    path = Path(dirpath) / filename
                    harness_sources[str(path.relative_to(REPO))] = path.read_text()
        self.assertEqual(
            gc_hits_in_sources(
                harness_sources,
                set(),
                allow_env_decl_in="model_gateway/test_harness/src/lib.rs",
            ),
            [],
            "SMG_TEST_GRAND_CENTRAL may appear only in GRAND_CENTRAL_ENV in test_harness/src/lib.rs",
        )

        # Skipping -p smg-test-harness --lib on the second pass preserves Cargo's
        # unified feature set only while smg-test-harness adds no default feature
        # or dev-dependencies beyond what smg-gateway-tests already enables.
        harness_manifest = tomllib.loads(
            (REPO / "model_gateway/test_harness/Cargo.toml").read_text()
        )
        self.assertNotIn("default", harness_manifest.get("features", {}))
        self.assertFalse(
            harness_manifest.get("dev-dependencies")
            or any(t.get("dev-dependencies") for t in harness_manifest.get("target", {}).values())
        )

        pub_gc, harness_test_hits = harness_gc_items()
        self.assertEqual(
            harness_test_hits,
            [],
            f"smg-test-harness unit tests reach grand_central_forced and cannot be skipped: {harness_test_hits}",
        )

        tests_dir = REPO / "model_gateway/integration/tests"
        all_bins = {p.stem for p in tests_dir.glob("*.rs")}
        skipped = grand_central_skip_tests()
        self.assertEqual(
            skipped, sorted(set(skipped)), "GRAND_CENTRAL_SKIP_TESTS must be sorted and unique"
        )
        self.assertTrue(
            set(skipped) <= all_bins, f"unknown skip entries: {sorted(set(skipped) - all_bins)}"
        )
        self.assertTrue(
            all_bins - set(skipped), "at least one gateway binary must run with Grand Central on"
        )

        for name in skipped:
            sources = {
                str(path.relative_to(REPO)): path.read_text()
                for path in sorted(integration_binary_files(tests_dir / f"{name}.rs"))
            }
            hits = gc_hits_in_sources(sources, pub_gc)
            self.assertEqual(
                hits,
                [],
                f"skipped gateway binary {name} reaches SMG_TEST_GRAND_CENTRAL via {hits}; "
                "remove it from GRAND_CENTRAL_SKIP_TESTS",
            )

    def test_grand_central_scanner_catches_continued_strings_and_direct_env_reads(self):
        pub_gc, _ = harness_gc_items()
        # A backslash-newline string continuation with `/*` must not swallow the
        # following Rust code as a fake block comment.
        continued = (
            'const GLOB: &str = "render/*";\n'
            'const NOTE: &str = "line one \\\n'
            '    line two /* still inside string";\n'
            "fn probe() { let _ = smg_test_harness::grand_central_forced(); }\n"
            'const END: &str = "*/";\n'
        )
        self.assertIn(
            "lib::grand_central_forced", gc_hits_in_sources({"probe.rs": continued}, pub_gc)
        )
        # Direct env reads of SMG_TEST_GRAND_CENTRAL in a skipped test must fail
        # even when no smg_test_harness helper is called.
        direct_env = 'fn probe() { let _ = std::env::var("SMG_TEST_GRAND_CENTRAL"); }\n'
        self.assertEqual(
            gc_hits_in_sources({"startup_tests.rs": direct_env}, pub_gc),
            ["SMG_TEST_GRAND_CENTRAL (startup_tests.rs)"],
        )
        # The module walker must keep string literals intact when stripping
        # comments so `#[path]`, `include!`, same-line attributed `mod`, and
        # external `mod` declarations inside inline modules (one-line and
        # multi-line) after a continued string containing `/*` are all discovered.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "probe_bin.rs"
            via_path = Path(tmp) / "via_path.rs"
            via_include = Path(tmp) / "via_include.rs"
            via_mod = Path(tmp) / "via_mod.rs"
            same_line_attr = Path(tmp) / "gc_child.rs"
            inline_one_line = Path(tmp) / "outer_inline" / "leaf.rs"
            inline_multi_line = Path(tmp) / "outer_multi" / "nested" / "deep.rs"
            inline_one_line.parent.mkdir(parents=True)
            inline_multi_line.parent.mkdir(parents=True)
            via_path.write_text(
                "pub fn hit() { let _ = smg_test_harness::grand_central_forced(); }\n"
            )
            via_include.write_text("const INCLUDED: usize = 1;\n")
            via_mod.write_text("pub fn noop() {}\n")
            same_line_attr.write_text(
                "pub fn attr_hit() { let _ = smg_test_harness::grand_central_forced(); }\n"
            )
            inline_one_line.write_text(
                "pub fn one_line_hit() { let _ = smg_test_harness::grand_central_forced(); }\n"
            )
            inline_multi_line.write_text(
                "pub fn multi_line_hit() { let _ = smg_test_harness::grand_central_forced(); }\n"
            )
            root.write_text(
                'const GLOB: &str = "granite/render/*";\n'
                'const NOTE: &str = "line one \\\n'
                '    line two /* still inside string";\n'
                'const UNBALANCED_BRACE: &str = "{";\n'
                '#[path = "via_path.rs"]\n'
                "mod routed;\n"
                'include!("via_include.rs");\n'
                "mod via_mod;\n"
                "#[cfg(test)] mod gc_child;\n"
                "mod outer_inline { mod leaf; }\n"
                "pub(crate) mod outer_multi {\n"
                "    fn helper() { if true { let _ = 1; } }\n"
                "    mod nested {\n"
                "        mod deep;\n"
                "    }\n"
                "}\n"
                'const END: &str = "*/render/common-0";\n'
            )
            discovered = integration_binary_files(root)
            self.assertEqual(
                discovered,
                {
                    root.resolve(),
                    via_path.resolve(),
                    via_include.resolve(),
                    via_mod.resolve(),
                    same_line_attr.resolve(),
                    inline_one_line.resolve(),
                    inline_multi_line.resolve(),
                },
            )
            sources = {p.name: p.read_text() for p in sorted(discovered)}
            self.assertIn("lib::grand_central_forced", gc_hits_in_sources(sources, pub_gc))
            # Verify each newly covered edge discovers a GC hit on its own too.
            for label, body, target in (
                (
                    "same-line attribute",
                    "#[cfg(test)] mod gc_child;\n",
                    same_line_attr,
                ),
                (
                    "one-line inline mod",
                    "mod outer_inline { mod leaf; }\n",
                    inline_one_line,
                ),
                (
                    "multi-line inline mod",
                    "mod outer_multi {\n    mod nested {\n        mod deep;\n    }\n}\n",
                    inline_multi_line,
                ),
            ):
                with self.subTest(edge=label):
                    single = Path(tmp) / f"single_{target.stem}.rs"
                    single.write_text(body)
                    found = integration_binary_files(single)
                    self.assertEqual(found, {single.resolve(), target.resolve()})
                    self.assertIn(
                        "lib::grand_central_forced",
                        gc_hits_in_sources({p.name: p.read_text() for p in sorted(found)}, pub_gc),
                    )

        # A harness helper with an array-typed signature (`[T; N]`) or calling
        # through `use ... as ...` import aliases (or re-exported via `pub use
        # ... as ...`) must stay in the Grand Central call graph.
        with tempfile.TemporaryDirectory() as tmp:
            fake_harness = Path(tmp)
            (fake_harness / "lib.rs").write_text(
                'pub const GRAND_CENTRAL_ENV: &str = "SMG_TEST_GRAND_CENTRAL";\n'
                "pub fn grand_central_forced() -> bool { false }\n"
                "use self::grand_central_forced as forced;\n"
                "pub use self::grand_central_forced as forced_export;\n"
                "pub fn with_array(prompts: [&str; 4]) -> [bool; 1] {\n"
                "    [grand_central_forced()]\n"
                "}\n"
                "pub fn gc_wrapper() -> bool {\n"
                "    forced()\n"
                "}\n"
            )
            synth_pub_gc, synth_test_hits = harness_gc_items(fake_harness)
            self.assertEqual(synth_test_hits, [])
            self.assertIn(("lib", "with_array"), synth_pub_gc)
            self.assertIn(("lib", "gc_wrapper"), synth_pub_gc)
            self.assertIn(("lib", "forced_export"), synth_pub_gc)
            self.assertIn(
                "lib::gc_wrapper",
                gc_hits_in_sources(
                    {"skipped.rs": "fn t() { let _ = smg_test_harness::gc_wrapper(); }\n"},
                    synth_pub_gc,
                ),
            )
            self.assertIn(
                "lib::forced_export",
                gc_hits_in_sources(
                    {"skipped.rs": "fn t() { let _ = smg_test_harness::forced_export(); }\n"},
                    synth_pub_gc,
                ),
            )

    def test_matrix_maps_matched_filters_to_shards(self):
        rows = shard_table()
        every = json.loads(script("matrix", "[]", "true"))
        self.assertEqual([r["shard"] for r in every], [r["shard"] for r in rows])
        self.assertEqual(every[0].keys(), {"shard", "filter", "needs", "test_timeout"})
        self.assertEqual(json.loads(script("matrix", '["docs","common"]', "false")), [])
        tokenizer = json.loads(script("matrix", '["rust-tokenizer","docs"]', "false"))
        self.assertEqual([r["shard"] for r in tokenizer], ["tokenizer"])
        self.assertEqual(
            shards_for_path("model_gateway/src/lib.rs"),
            ["gateway-unit", "gateway-integration", "bindings"],
        )
        multimodal = json.loads(script("matrix", '["rust-multimodal"]', "false"))
        self.assertEqual(
            multimodal,
            [
                {
                    "shard": "multimodal",
                    "filter": "rust-multimodal",
                    "needs": "golden,ffmpeg,turbojpeg,nextest",
                    "test_timeout": 20,
                }
            ],
        )

    def test_commands_only_name_the_packages_of_the_shard(self):
        for row in shard_table():
            if row["shard"] == "gateway-integration":
                continue  # this expands cargo metadata; the script's `check` mode covers it
            commands = script("commands", row["shard"]).splitlines()
            named = {m for c in commands for m in re.findall(r"-p (\S+)", c)}
            self.assertEqual(named, set(script("packages", row["shard"]).split()), row["shard"])

    @unittest.skipUnless(shutil.which("cargo"), "needs cargo for the workspace metadata")
    def test_check_mode_accepts_the_table(self):
        out = script("check")
        self.assertIn(": OK", out.strip().splitlines()[-1])


class RunModeTests(unittest.TestCase):
    """`run <shard>` runs every invocation of the shard and fails at the end if any did."""

    def run_shard(
        self, failing_calls: set[int], shard: str = "tokenizer", **env: str
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        """Run a shard without metadata reads under a cargo stub on PATH that
        records each call's arguments and exits 101 on the calls numbered in ``failing_calls``."""
        with tempfile.TemporaryDirectory() as tmp:
            stubs = Path(tmp) / "bin"
            stubs.mkdir()
            calls = Path(tmp) / "calls"
            calls.write_text("")
            stub = stubs / "cargo"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$CARGO_STUB_CALLS"\n'
                'n=$(wc -l < "$CARGO_STUB_CALLS")\n'
                'case " $CARGO_STUB_FAIL " in *" $n "*) exit 101 ;; esac\n'
                "exit 0\n"
            )
            stub.chmod(0o755)
            done = subprocess.run(
                ["bash", str(SCRIPT), "run", shard],
                capture_output=True,
                text=True,
                cwd=REPO,
                env={
                    "PATH": f"{stubs}:/usr/bin:/bin",
                    "CARGO_STUB_CALLS": str(calls),
                    "CARGO_STUB_FAIL": " ".join(str(n) for n in sorted(failing_calls)),
                    **env,
                },
            )
            return done, calls.read_text().splitlines()

    def test_a_red_invocation_does_not_stop_the_ones_after_it_and_the_shard_still_fails(self):
        done, calls = self.run_shard(failing_calls={1})
        self.assertEqual(
            calls,
            [
                "test --no-fail-fast -p llm-tokenizer",
                "test --no-fail-fast -p llm-tokenizer --features tokenizers-v1",
            ],
        )
        self.assertEqual(done.returncode, 101, done.stderr)

    def test_unselected_shards_keep_cargo_even_when_nextest_is_available(self):
        done, calls = self.run_shard(set(), "protocols", SMG_CI_NEXTEST="1")
        self.assertEqual(done.returncode, 0, done.stderr)
        args = script("commands", "protocols").splitlines()
        self.assertEqual(calls, [f"test --no-fail-fast {line}" for line in args])

    def test_kv_keeps_its_single_binary_runs_on_cargo(self):
        first, *single = script("commands", "kv").splitlines()
        done, calls = self.run_shard({1}, "kv", SMG_CI_NEXTEST="1", RUST_TEST_THREADS="4")
        self.assertEqual(done.returncode, 101, done.stderr)
        self.assertEqual(
            calls,
            [
                f"nextest run --no-fail-fast --test-threads=4 {first}",
                f"test --no-fail-fast --doc {first}",
                *(f"test --no-fail-fast {line}" for line in single),
            ],
        )

    def test_implicit_doctests_run_even_if_nextest_fails(self):
        for shard in ("tokenizer", "multimodal", "symphony", "engine"):
            with self.subTest(shard=shard):
                args = script("commands", shard).splitlines()
                done, calls = self.run_shard(set(), shard)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(calls, [f"test --no-fail-fast {line}" for line in args])
                expected = []
                for line in args:
                    expected.append(f"nextest run --no-fail-fast --test-threads=4 {line}")
                    expected.append(f"test --no-fail-fast --doc {line}")
                for failing in ({1}, {2}):
                    done, calls = self.run_shard(
                        failing, shard, SMG_CI_NEXTEST="1", RUST_TEST_THREADS="4"
                    )
                    self.assertEqual(calls, expected)
                    self.assertEqual(done.returncode, 101, done.stderr)

    @unittest.skipUnless(shutil.which("cargo"), "needs cargo for the workspace metadata")
    def test_grand_central_rerun_skips_doctests(self):
        real_cargo = shutil.which("cargo")
        with tempfile.TemporaryDirectory() as tmp:
            stubs = Path(tmp) / "bin"
            stubs.mkdir()
            calls = Path(tmp) / "calls"
            calls.write_text("")
            stub = stubs / "cargo"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${1:-}" = "metadata" ]; then exec "$REAL_CARGO" "$@"; fi\n'
                'printf "%s\\n" "$*" >> "$CARGO_STUB_CALLS"\n'
                "exit 0\n"
            )
            stub.chmod(0o755)
            base_env = {
                **os.environ,
                "PATH": f"{stubs}:{os.environ['PATH']}",
                "REAL_CARGO": real_cargo,
                "RUST_TEST_THREADS": "4",
                "CARGO_STUB_CALLS": str(calls),
            }
            base_env.pop("SMG_TEST_GRAND_CENTRAL", None)
            base_env.pop("SMG_CI_NEXTEST", None)
            targets, docs = script("commands", "gateway-integration").splitlines()
            skipped = set(grand_central_skip_tests())
            gc_selectors = " ".join(
                f"--test {t}" for t in re.findall(r"--test (\S+)", targets) if t not in skipped
            )
            gc_targets = f"-p smg-gateway-tests {gc_selectors}"
            for runner, command in (
                ({}, "test --no-fail-fast"),
                ({"SMG_CI_NEXTEST": "1"}, "nextest run --no-fail-fast --test-threads=4"),
            ):
                for mode in (None, "off", "on"):
                    with self.subTest(command=command, mode=mode):
                        env = {**base_env, **runner}
                        if mode is not None:
                            env["SMG_TEST_GRAND_CENTRAL"] = mode
                        calls.write_text("")
                        done = subprocess.run(
                            ["bash", str(SCRIPT), "run", "gateway-integration"],
                            capture_output=True,
                            text=True,
                            cwd=REPO,
                            env=env,
                        )
                        self.assertEqual(done.returncode, 0, done.stderr)
                        if mode == "on":
                            expected = [f"{command} {gc_targets}"]
                        else:
                            expected = [f"{command} {targets}", f"test --no-fail-fast {docs}"]
                        self.assertEqual(calls.read_text().splitlines(), expected)

    def test_grand_central_rerun_reports_diagnostic_when_every_target_is_skipped(self):
        fake_metadata = json.dumps(
            {
                "packages": [
                    {
                        "name": "smg-gateway-tests",
                        "targets": [{"name": "startup_tests", "kind": ["test"]}],
                    }
                ]
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            stubs = Path(tmp) / "bin"
            stubs.mkdir()
            meta = Path(tmp) / "metadata.json"
            meta.write_text(fake_metadata)
            stub = stubs / "cargo"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${1:-}" = "metadata" ]; then cat "$FAKE_METADATA"; exit 0; fi\n'
                "exit 0\n"
            )
            stub.chmod(0o755)
            done = subprocess.run(
                ["bash", str(SCRIPT), "run", "gateway-integration"],
                capture_output=True,
                text=True,
                cwd=REPO,
                env={
                    "PATH": f"{stubs}:/usr/bin:/bin",
                    "FAKE_METADATA": str(meta),
                    "SMG_TEST_GRAND_CENTRAL": "on",
                },
            )
            self.assertEqual(done.returncode, 2, done.stderr)
            self.assertIn("no Grand Central gateway integration test targets", done.stderr)


class LintModeTests(unittest.TestCase):
    """`lint default-build` checks `smg-grand-central` under the gateway's feature set."""

    def _run_lint_default_build(self) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            stubs = Path(tmp) / "bin"
            stubs.mkdir()
            calls = Path(tmp) / "calls"
            calls.write_text("")
            stub = stubs / "cargo"
            stub.write_text(
                '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$CARGO_STUB_CALLS"\nexit 0\n'
            )
            stub.chmod(0o755)
            done = subprocess.run(
                ["bash", str(SCRIPT), "lint", "default-build"],
                capture_output=True,
                text=True,
                cwd=REPO,
                env={
                    "PATH": f"{stubs}:/usr/bin:/bin",
                    "CARGO_STUB_CALLS": str(calls),
                },
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            return calls.read_text().splitlines()

    def test_default_build_lints_grand_central_under_the_gateways_feature_set(self):
        root = tomllib.loads((REPO / "Cargo.toml").read_text())
        ws_dep = root["workspace"]["dependencies"]["smg-grand-central"]
        gw_manifest = tomllib.loads((REPO / "model_gateway/Cargo.toml").read_text())
        gw_dep = gw_manifest["dependencies"]["smg-grand-central"]
        gc_manifest = tomllib.loads((REPO / "crates/grand_central/Cargo.toml").read_text())

        use_defaults = gw_dep.get("default-features", ws_dep.get("default-features", True))
        self.assertFalse(use_defaults, "gateway disables smg-grand-central default features")
        # A gateway default feature can name the crate's features too (`smg-grand-central/<f>`).
        forwarded = [
            entry.split("/", 1)[1]
            for feature in feature_closure(gw_manifest, ["default"])
            for entry in gw_manifest.get("features", {}).get(feature, [])
            if entry.split("/", 1)[0].rstrip("?") == "smg-grand-central"
        ]
        gw_seeds = list(ws_dep.get("features", [])) + list(gw_dep.get("features", [])) + forwarded
        gw_closure = feature_closure(gc_manifest, gw_seeds)
        self.assertNotIn("controller", gw_closure)

        calls = self._run_lint_default_build()
        operator_call = (
            "clippy -p smg-grand-central --no-default-features"
            " --features operator --all-targets -- -D warnings"
        )
        self.assertIn(operator_call, calls)
        pattern = (
            r"clippy -p smg-grand-central --no-default-features"
            r" --features (\S+) --all-targets -- -D warnings"
        )
        matched = []
        for call in calls:
            m = re.fullmatch(pattern, call)
            if m and feature_closure(gc_manifest, m.group(1).split(",")) == gw_closure:
                matched.append(call)
        self.assertTrue(
            matched,
            "lint default-build does not clippy smg-grand-central with --all-targets under the "
            f"gateway's feature set ({sorted(gw_closure)}); calls: {calls}",
        )

    def test_default_build_lints_engine_servicer_without_test_util(self):
        calls = self._run_lint_default_build()
        self.assertIn(
            "clippy -p engine-servicer --all-targets -- -D warnings",
            calls,
        )


class SetupRustParallelismTests(unittest.TestCase):
    """`setup-rust` caps Cargo parallelism using cgroup limits as well as host RAM."""

    def _run_cap_step(
        self,
        *,
        meminfo_kib: int,
        cpus: int,
        cg_files: dict[str, str],
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, str]:
        action = yaml.safe_load(
            (REPO / ".github" / "actions" / "setup-rust" / "action.yml").read_text()
        )
        step = next(
            s
            for s in action["runs"]["steps"]
            if s.get("name") == "Bound Cargo parallelism on constrained Linux runners"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meminfo = root / "meminfo"
            meminfo.write_text(f"MemTotal:       {meminfo_kib} kB\n")
            cg = root / "cgroup"
            cg.mkdir()
            for rel, content in cg_files.items():
                p = cg / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            gh_env = root / "github_env"
            gh_env.write_text("")
            env = {
                "PATH": os.environ["PATH"],
                "GITHUB_ENV": str(gh_env),
                "SMG_PROC_MEMINFO": str(meminfo),
                "SMG_CGROUP_ROOT": str(cg),
                "SMG_CPUS_OVERRIDE": str(cpus),
                **(extra_env or {}),
            }
            done = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", step["run"]],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            result = {}
            for line in gh_env.read_text().splitlines():
                k, v = line.split("=", 1)
                result[k] = v
            return result

    def test_cgroup_v2_memory_cap_bounds_parallelism_even_on_large_host(self):
        out = self._run_cap_step(
            meminfo_kib=256 * 1024 * 1024,
            cpus=223,
            cg_files={
                "memory.max": str(16 * 1024**3) + "\n",
                "cpu.max": "800000 100000\n",
            },
        )
        self.assertEqual(
            out,
            {
                "CARGO_BUILD_JOBS": "4",
                "RUST_TEST_THREADS": "4",
                "CARGO_PROFILE_TEST_DEBUG": "0",
                "CARGO_PROFILE_TEST_SPLIT_DEBUGINFO": "off",
            },
            "16 GiB / 8 vCPU cgroup v2 pod on large host must cap parallelism and disable test debuginfo",
        )

    def test_cgroup_v1_memory_cap_bounds_parallelism_when_v2_absent(self):
        out = self._run_cap_step(
            meminfo_kib=128 * 1024 * 1024,
            cpus=64,
            cg_files={
                "memory/memory.limit_in_bytes": str(16 * 1024**3) + "\n",
                "cpu/cpu.cfs_quota_us": "800000\n",
                "cpu/cpu.cfs_period_us": "100000\n",
            },
        )
        self.assertEqual(
            out,
            {
                "CARGO_BUILD_JOBS": "4",
                "RUST_TEST_THREADS": "4",
                "CARGO_PROFILE_TEST_DEBUG": "0",
                "CARGO_PROFILE_TEST_SPLIT_DEBUGINFO": "off",
            },
            "16 GiB / 8 vCPU cgroup v1 pod must cap parallelism and disable test debuginfo",
        )

    def test_hosted_4cpu_vm_and_unconstrained_hosts_are_not_throttled(self):
        hosted = self._run_cap_step(
            meminfo_kib=16 * 1024 * 1024,
            cpus=4,
            cg_files={"memory.max": "max\n", "cpu.max": "max 100000\n"},
        )
        self.assertEqual(hosted, {}, "4-CPU hosted runner should keep default parallelism")

        large_pod = self._run_cap_step(
            meminfo_kib=128 * 1024 * 1024,
            cpus=32,
            cg_files={"memory.max": str(64 * 1024**3) + "\n", "cpu.max": "1600000 100000\n"},
        )
        self.assertEqual(large_pod, {}, "64 GiB runner should not be throttled")

    def test_caller_cargo_overrides_are_preserved(self):
        out = self._run_cap_step(
            meminfo_kib=16 * 1024 * 1024,
            cpus=8,
            cg_files={},
            extra_env={
                "CARGO_BUILD_JOBS": "2",
                "CARGO_PROFILE_TEST_DEBUG": "line-tables-only",
                "CARGO_PROFILE_TEST_SPLIT_DEBUGINFO": "unpacked",
            },
        )
        self.assertEqual(
            out,
            {"RUST_TEST_THREADS": "4"},
            "pre-set CARGO_BUILD_JOBS and test debuginfo overrides must not be overwritten",
        )


if __name__ == "__main__":
    unittest.main()
