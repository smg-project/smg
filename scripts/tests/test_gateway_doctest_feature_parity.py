"""Feature parity between the `gateway-integration` test build and `smg` doctests.

`scripts/ci_rust_tests.sh` runs `gateway-integration` in two steps that share one
target directory; rustdoc reuses `libsmg.rlib` from step 1 only when every crate in
`smg`'s library dependency closure resolves to the same feature set in both builds.
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CI_RUST_TESTS = REPO / "scripts" / "ci_rust_tests.sh"
_BOOL_FLAGS = (
    "--all-targets --benches --bins --doc --examples --lib --locked --no-fail-fast --no-run --tests"
).split()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("-p", "--package", action="append", default=[])
    parser.add_argument("-F", "--features", action="append", default=[])
    parser.add_argument("--no-default-features", action="store_true")
    for flag in _BOOL_FLAGS:
        parser.add_argument(flag, action="store_true")
    for flag in ("--bench", "--bin", "--example", "--test"):
        parser.add_argument(flag, action="append", default=[])
    return parser


def parse_invocation_args(arg_line: str) -> tuple[list, dict[str, list[str]], tuple[str, ...]]:
    """Parse package and feature flags from one `ci_rust_tests.sh` command line."""
    try:
        ns, extra = _build_arg_parser().parse_known_args(shlex.split(arg_line.split(" :: ", 1)[0]))
    except (argparse.ArgumentError, SystemExit) as exc:
        raise ValueError(f"invalid flags in shard command {arg_line!r}: {exc}") from exc
    if extra or not ns.package:
        raise ValueError(f"unsupported or package-free shard command {arg_line!r}: {extra}")

    packages, use_default = list(ns.package), not ns.no_default_features
    raw_feats = [f for chunk in ns.features for f in re.split(r"[,\s]+", chunk) if f]
    root_feats: dict[str, list[str]] = {pkg: [] for pkg in packages}
    extra_feats: dict[str, list[str]] = {}
    for feat in raw_feats:
        if "/" in feat:
            pkg, sub = feat.split("/", 1)
            (root_feats[pkg] if pkg in root_feats else extra_feats.setdefault(pkg, [])).append(sub)
        elif len(packages) == 1:
            root_feats[packages[0]].append(feat)
        else:
            raise ValueError(f"unqualified feature {feat!r} across multiple packages {packages}")

    roots = [(pkg, use_default, root_feats[pkg]) for pkg in packages]
    tree_args = [x for pkg in packages for x in ("-p", pkg)]
    if not use_default:
        tree_args.append("--no-default-features")
    if raw_feats:
        tree_args.extend(("--features", ",".join(raw_feats)))
    return roots, extra_feats, tuple(tree_args)


def gateway_integration_invocations(script_path: Path = CI_RUST_TESTS):
    """Read the integration and `--doc` invocations from `scripts/ci_rust_tests.sh`."""
    commands_fn = script_path.read_text().split("commands_of()", 1)[1].split("\n}\n", 1)[0]
    case_body = commands_fn.split("gateway-integration)", 1)[1].split(";;", 1)[0]
    echoed = [
        re.sub(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", "", m.group(1)).strip()
        for m in re.finditer(r'^\s*echo\s+"([^"]+)"', case_body, flags=re.MULTILINE)
    ]
    if len(echoed) != 2 or "--doc" in echoed[0] or "--doc" not in echoed[1]:
        raise AssertionError(f"unexpected gateway-integration commands in {script_path}: {echoed}")
    return parse_invocation_args(echoed[0]), parse_invocation_args(echoed[1])


def load_workspace(repo: Path = REPO) -> dict:
    root = tomllib.loads((repo / "Cargo.toml").read_text())
    members, by_dir = {}, {}
    for rel_dir in root["workspace"]["members"]:
        mf = tomllib.loads((repo / rel_dir / "Cargo.toml").read_text())
        name = mf["package"]["name"]
        members[name] = {"dir": rel_dir, "manifest": mf}
        by_dir[(repo / rel_dir).resolve()] = name
    ws_deps = root["workspace"]["dependencies"]
    return {"repo": repo, "workspace_deps": ws_deps, "members": members, "by_dir": by_dir}


def _iter_dep_tables(manifest: dict, *, include_dev: bool):
    kinds = ("dependencies", "build-dependencies") + (("dev-dependencies",) if include_dev else ())
    for kind in kinds:
        for dep_key, spec in manifest.get(kind, {}).items():
            yield kind, dep_key, spec
    for cfg, target_table in manifest.get("target", {}).items():
        if 'target_env = "msvc"' not in cfg or "not(" in cfg:
            for kind in kinds:
                for dep_key, spec in target_table.get(kind, {}).items():
                    yield kind, dep_key, spec


def _resolve_workspace_edge(
    ws: dict, member_dir: str, dep_key: str, spec, *, is_dev: bool
) -> dict | None:
    if not isinstance(spec, dict):
        return None
    repo, by_dir = ws["repo"], ws["by_dir"]
    if "path" in spec:
        pkg = by_dir.get((repo / member_dir / spec["path"]).resolve())
        use_default = bool(spec.get("default-features", True))
        feats = list(spec.get("features", []))
    elif spec.get("workspace"):
        ws_spec = ws["workspace_deps"].get(dep_key)
        if not isinstance(ws_spec, dict) or "path" not in ws_spec:
            return None
        pkg = by_dir.get((repo / ws_spec["path"]).resolve())
        ws_def = bool(ws_spec.get("default-features", True))
        use_default = True if ws_def else bool(spec.get("default-features", False))
        feats = [*ws_spec.get("features", []), *spec.get("features", [])]
    else:
        return None
    if pkg is None:
        return None
    opt = bool(spec.get("optional", False))
    return {"pkg": pkg, "optional": opt, "default": use_default, "features": feats, "dev": is_dev}


def resolve_workspace_features(
    ws: dict,
    roots: list[tuple[str, bool, list[str]]],
    *,
    include_root_dev: bool,
    extra_pkg_features: dict[str, list[str]] | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Unify workspace crate features and activated non-dev dependency edges."""
    members, extra = ws["members"], (extra_pkg_features or {})
    root_pkgs = {pkg for pkg, _, _ in roots}
    active_pkgs: set[str] = set()
    enabled: dict[str, set[str]] = {}
    opt_keys_on: dict[str, set[str]] = {}
    normal_build_deps: dict[str, set[str]] = {}

    def activate(pkg: str, use_default: bool, features: list[str]) -> bool:
        was_active = pkg in active_pkgs
        active_pkgs.add(pkg)
        fset = enabled.setdefault(pkg, set())
        before = len(fset)
        if use_default and "default" in members[pkg]["manifest"].get("features", {}):
            fset.add("default")
        fset.update(features)
        fset.update(extra.get(pkg, ()))
        return (not was_active) or (len(fset) != before)

    for pkg, use_default, features in roots:
        activate(pkg, use_default, features)

    changed = True
    while changed:
        changed = False
        for pkg in list(active_pkgs):
            info = members[pkg]
            mf_feats = info["manifest"].get("features", {})
            explicit_dep = {t[4:] for rhs in mf_feats.values() for t in rhs if t.startswith("dep:")}
            edges_by_key: dict[str, list[dict]] = {}
            inc_dev = include_root_dev and pkg in root_pkgs
            for kind, dep_key, spec in _iter_dep_tables(info["manifest"], include_dev=inc_dev):
                is_dev = kind == "dev-dependencies"
                edge = _resolve_workspace_edge(ws, info["dir"], dep_key, spec, is_dev=is_dev)
                if edge is not None:
                    edges_by_key.setdefault(dep_key, []).append(edge)

            opt_keys = {k for k, es in edges_by_key.items() if any(e["optional"] for e in es)}
            pkg_opt = opt_keys_on.setdefault(pkg, set())
            nb_children = normal_build_deps.setdefault(pkg, set())

            def enable_opt(key: str, _opt=opt_keys, _on=pkg_opt) -> bool:
                if key in _opt and key not in _on:
                    _on.add(key)
                    return True
                return False

            def activate_edge(edge: dict, sub: str | None = None, _nb=nb_children) -> bool:
                if not edge["dev"]:
                    _nb.add(edge["pkg"])
                feats = [*edge["features"], sub] if sub else edge["features"]
                return activate(edge["pkg"], edge["default"], feats)

            for dep_key, edges in edges_by_key.items():
                for edge in edges:
                    if (not edge["optional"] or dep_key in pkg_opt) and activate_edge(edge):
                        changed = True

            fset = enabled.setdefault(pkg, set())
            for feat in list(fset):
                if feat not in explicit_dep and feat not in mf_feats and enable_opt(feat):
                    changed = True
                for token in mf_feats.get(feat, []):
                    if token.startswith("dep:"):
                        changed |= enable_opt(token[4:])
                    elif "/" in token:
                        lhs, sub = token.split("/", 1)
                        weak = lhs.endswith("?")
                        dep_key = lhs[:-1] if weak else lhs
                        if not weak:
                            changed |= enable_opt(dep_key)
                        for edge in edges_by_key.get(dep_key, ()):
                            if (not edge["optional"] or dep_key in pkg_opt) and activate_edge(
                                edge, sub
                            ):
                                changed = True
                    else:
                        if token not in fset:
                            fset.add(token)
                            changed = True
                        if token not in explicit_dep:
                            changed |= enable_opt(token)

    return enabled, normal_build_deps


def _reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    seen, stack = set(), ([start] if start in graph else [])
    while stack:
        if (pkg := stack.pop()) not in seen:
            seen.add(pkg)
            stack.extend(graph.get(pkg, ()))
    return seen


def smg_closure_feature_mismatches(
    ws: dict, *, integration_inv: tuple | None = None, doctest_inv: tuple | None = None
) -> dict[str, dict[str, list[str]]]:
    """Workspace crates in `libsmg.rlib`'s unified closure whose features differ."""
    if integration_inv is None or doctest_inv is None:
        int_default, doc_default = gateway_integration_invocations()
        integration_inv, doctest_inv = integration_inv or int_default, doctest_inv or doc_default

    doc, doc_nb = resolve_workspace_features(
        ws, doctest_inv[0], include_root_dev=True, extra_pkg_features=doctest_inv[1]
    )
    integ, int_nb = resolve_workspace_features(
        ws, integration_inv[0], include_root_dev=True, extra_pkg_features=integration_inv[1]
    )
    doc_smg, int_smg = _reachable(doc_nb, "smg"), _reachable(int_nb, "smg")

    mismatches: dict[str, dict[str, list[str]]] = {}
    for pkg in sorted(doc_smg | int_smg):
        doc_feats = doc.get(pkg) if pkg in doc_smg else None
        int_feats = integ.get(pkg) if pkg in int_smg else None
        if doc_feats != int_feats:
            mismatches[pkg] = {
                "missing_in_integration": sorted((doc_feats or set()) - (int_feats or set())),
                "extra_in_integration": sorted((int_feats or set()) - (doc_feats or set())),
            }
    return mismatches


class GatewayDoctestFeatureParityTests(unittest.TestCase):
    def _cargo_tree_offline(self, *args: str) -> str:
        proc = subprocess.run(
            ["cargo", "tree", "--locked", "--offline", *args],
            cwd=REPO,
            env={**os.environ, "RUSTC_WRAPPER": ""},
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return proc.stdout
        stderr = proc.stderr.strip()
        if "--offline" in stderr or "failed to get `" in stderr or "no matching package" in stderr:
            self.skipTest(f"cargo registry cache is not warm: {stderr.splitlines()[0]}")
        msg = f"`cargo tree --locked --offline {' '.join(args)}` failed ({proc.returncode}):\n{stderr}"
        raise AssertionError(msg)

    def test_workspace_features_in_smg_closure_match_between_integration_and_doctests(self):
        mismatches = smg_closure_feature_mismatches(load_workspace())
        self.assertEqual(
            mismatches, {}, f"align `model_gateway/integration/Cargo.toml`: {mismatches}"
        )

    def test_missing_transitive_dev_dependency_feature_is_detected(self):
        ws = copy.deepcopy(load_workspace())
        dev_deps = ws["members"]["smg-gateway-tests"]["manifest"]["dev-dependencies"]
        dev_deps.pop("engine-zmq-adapter", None)
        dev_deps["engine-zmq-client"] = {"workspace": True, "features": ["mock-engine"]}
        dev_deps["smg-grpc-client"] = {"workspace": True}
        want = {"missing_in_integration": ["test-util"], "extra_in_integration": []}
        got = smg_closure_feature_mismatches(ws)
        self.assertEqual(
            got, {"engine-zmq-adapter": want, "engine-zmq-client": want, "smg-grpc-client": want}
        )

    def test_optional_edge_isolation_and_shard_flag_variants_are_handled(self):
        ws = copy.deepcopy(load_workspace())
        for pkg in ("smg", "smg-gateway-tests"):
            ws["members"][pkg]["manifest"]["dev-dependencies"]["smg-gateway-api"] = {
                "workspace": True
            }
        self.assertEqual(smg_closure_feature_mismatches(ws), {})

        gc_mf = ws["members"]["smg-grand-central"]["manifest"]
        gc_mf["dependencies"]["engine-servicer"] = {"workspace": True, "optional": True}
        gc_mf["features"]["controller"] = [*gc_mf["features"]["controller"], "dep:engine-servicer"]
        self.assertEqual(
            smg_closure_feature_mismatches(ws).get("engine-servicer"),
            {"missing_in_integration": ["test-util"], "extra_in_integration": []},
        )

        with tempfile.TemporaryDirectory() as tmp:
            mod_script = Path(tmp) / "ci_rust_tests.sh"
            text = CI_RUST_TESTS.read_text().replace(
                "--lib$selectors", "--lib$selectors --features=smg-gateway-tests/gateway-api"
            )
            mod_script.write_text(text.replace("--features smg/test-util", "-F smg/test-util"))
            int_inv, doc_inv = gateway_integration_invocations(mod_script)
            self.assertIn("--features", int_inv[2])
            mismatches = smg_closure_feature_mismatches(
                load_workspace(), integration_inv=int_inv, doctest_inv=doc_inv
            )
            self.assertIn("smg-gateway-api", mismatches)
        with self.assertRaises(ValueError):
            parse_invocation_args("-p smg --doc --all-features")

    @unittest.skipUnless(shutil.which("cargo"), "needs cargo for full-tree feature parity")
    def test_full_dependency_tree_features_match_under_cargo_tree(self):
        (*_, int_tree_args), (*_, doc_tree_args) = gateway_integration_invocations()
        doc_indent = self._cargo_tree_offline(
            *doc_tree_args, "--prefix", "indent", "--charset", "ascii", "-f", "{p}\t{f}"
        )
        self.assertIn("\n[dev-dependencies]\n", doc_indent)
        smg_closure_pkgs = {
            line.partition("\t")[0].lstrip("|`- ").strip()
            for line in doc_indent.split("\n[dev-dependencies]\n", 1)[0].splitlines()
            if (stripped := line.lstrip("|`- ")) and not stripped.startswith("[")
        }
        self.assertGreater(len(smg_closure_pkgs), 100)
        self.assertTrue(any(pkg.startswith("tonic-health ") for pkg in smg_closure_pkgs))

        def collect(tree_text: str) -> dict[str, set[str]]:
            by_pkg: dict[str, set[str]] = {}
            for raw in tree_text.splitlines():
                pkg_part, sep, feat_part = raw.rstrip("\r\n").removesuffix(" (*)").partition("\t")
                if sep and (pkg := pkg_part.lstrip("|`- 0123456789").strip()) in smg_closure_pkgs:
                    by_pkg.setdefault(pkg, set()).add(feat_part.strip())
            return by_pkg

        doctest = collect(doc_indent)
        int_depth = self._cargo_tree_offline(*int_tree_args, "--prefix", "depth", "-f", "{p}\t{f}")
        integration = collect(int_depth)
        diffs = {
            pkg: (sorted(integration.get(pkg, set())), sorted(doctest.get(pkg, set())))
            for pkg in sorted(smg_closure_pkgs)
            if integration.get(pkg) != doctest.get(pkg)
        }
        self.assertEqual(diffs, {}, f"Cargo tree feature mismatch for `libsmg.rlib`: {diffs}")


if __name__ == "__main__":
    unittest.main()
