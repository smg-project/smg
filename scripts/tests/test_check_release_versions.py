"""Tests for scripts/check_release_versions.py.

The verdicts run against a throwaway repository built here: a tag, then one crate bumped
and synced, one changed but unbumped, one with a version-only manifest edit, one new, one
moved under crates/ without a content change, the gateway with a breaking change, and two
Python packages, one changed. Nothing here touches the real repository.
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "check_release_versions.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_release_versions", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_release_versions"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load()


# --- the version lines --------------------------------------------------------


def test_reads_the_first_version_line_of_a_manifest(mod):
    text = '[package]\nname = "a"\nversion = "1.2.3"\n[dependencies]\nb = { version = "9.9.9" }\n'
    assert mod.read_version("cargo", text, "a/Cargo.toml") == "1.2.3"
    assert mod.read_version("pyproject", 'name = "p"\nversion = "0.4.0"\n', "p.toml") == "0.4.0"
    assert mod.read_version("python", '__version__ = "2.0.1"\n', "v.py") == "2.0.1"
    assert (
        mod.read_version(
            "helm", 'apiVersion: v2\nversion: 1.5.0\nappVersion: "1.4.0"\n', "Chart.yaml"
        )
        == "1.5.0"
    )
    assert mod.read_version("workflow", "env:\n  SMG_RELEASE_TAG: v1.13.0\n", "w.yml") == "1.13.0"


def test_workspace_versioning_is_refused(mod):
    with pytest.raises(mod.Fatal, match="workspace versioning"):
        mod.read_version("cargo", "[package]\nversion.workspace = true\n", "a/Cargo.toml")


def test_rewrites_touch_only_the_version(mod):
    manifest = '[package]\nversion = "1.0.0"\n[dependencies]\nb = { version = "1.0.0" }\n'
    assert mod.write_version("cargo", manifest, "1.0.0", "1.1.0") == manifest.replace(
        'version = "1.0.0"\n[', 'version = "1.1.0"\n['
    )
    chart = 'version: 1.0.0\nappVersion: "0.9.0"\n'
    assert (
        mod.write_version("helm", chart, "1.0.0", "1.1.0")
        == 'version: 1.1.0\nappVersion: "1.1.0"\n'
    )
    workflow = "# e.g. smg=v1.0.0-vllm\nenv:\n  SMG_RELEASE_TAG: v1.0.0\n"
    assert mod.write_version("workflow", workflow, "1.0.0", "1.1.0") == workflow.replace(
        "SMG_RELEASE_TAG: v1.0.0", "SMG_RELEASE_TAG: v1.1.0"
    )
    assert mod.write_version("workflow", "nothing here\n", "1.0.0", "1.1.0") is None
    root = 'a = { version = "1.0.0", path = "crates/a" }\nab = { version = "1.0.0", path = "crates/ab" }\n'
    assert mod.workspace_dep_version(root, "a") == "1.0.0"
    assert mod.write_workspace_dep_version(root, "a", "1.0.0", "2.0.0") == root.replace(
        'a = { version = "1.0.0"', 'a = { version = "2.0.0"', 1
    )


# --- the bump -----------------------------------------------------------------


def test_bump_level_follows_conventional_commits(mod):
    assert mod.bump_level([("fix(a): x", ""), ("refactor: y", "")], "1.2.0") == "patch"
    assert mod.bump_level([("fix: x", ""), ("feat(a): y", "")], "1.2.0") == "minor"
    assert mod.bump_level([("feat(a)!: y", "")], "1.2.0") == "major"
    assert mod.bump_level([("fix: x", "body\n\nBREAKING CHANGE: z")], "1.2.0") == "major"
    assert mod.bump_level([("feat(a): y", "body\n\nBREAKING CHANGE: z")], "1.2.0") == "major"
    assert mod.bump_level([("fix(a)!: z", ""), ("feat(a): y", "")], "1.2.0") == "major"
    assert mod.bump_level([("feat(a): y", ""), ("fix(a)!: z", "")], "1.2.0") == "major"
    assert mod.bump_level([], "1.2.0") == "patch"
    # below 1.0, breaking commits step by breaking_level (0.y -> minor, 0.0.z -> patch),
    # while feat always asks at least minor
    assert mod.bump_level([("feat(a)!: y", "")], "0.1.0") == "minor"
    assert mod.bump_level([("fix: x", "body\n\nBREAKING CHANGE: z")], "0.1.0") == "minor"
    assert mod.bump_level([("feat(a): y", "body\n\nBREAKING CHANGE: z")], "0.1.0") == "minor"
    assert mod.bump_level([("fix(a)!: y", "")], "0.0.3") == "patch"
    assert mod.bump_level([("fix: x", "body\n\nBREAKING CHANGE: z")], "0.0.3") == "patch"
    assert mod.bump_level([("feat(a)!: y", "")], "0.0.3") == "minor"
    assert mod.bump_level([("feat(a): y", "body\n\nBREAKING CHANGE: z")], "0.0.3") == "minor"
    assert mod.bump_level([("feat(a): y", ""), ("fix(a)!: z", "")], "0.0.3") == "minor"
    assert mod.bump_level([("fix(a)!: z", ""), ("feat(a): y", "")], "0.0.3") == "minor"
    assert mod.bump_level([("feat(a)!: y", "")], "0.4.0-rc.1") == "minor"
    assert mod.bump_level([("fix(a)!: y", "")], "0.0.3-rc.1") == "patch"
    assert mod.bump_level([("feat(a)!: y", "")], "0.0.3-rc.1") == "minor"
    assert mod.bump_level([("feat(a)!: y", "")], "1.2.0-rc.1") == "major"
    with pytest.raises(mod.Fatal):
        mod.bump_level([("feat(a)!: y", "")], "1.2")


def test_bumped_versions(mod):
    assert mod.bumped("1.2.3", "major") == "2.0.0"
    assert mod.bumped("1.2.3", "minor") == "1.3.0"
    assert mod.bumped("1.2.3", "patch") == "1.2.4"
    with pytest.raises(mod.Fatal):
        mod.bumped("1.2", "patch")


# --- a throwaway repository ---------------------------------------------------


def git(root: Path, *args: str, date: str = "2026-01-01T00:00:00Z") -> str:
    env = {
        "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_DATE": date,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "HOME": str(root),
        "PATH": "/usr/bin:/bin",
    }
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True, env=env
    ).stdout


def put(root: Path, path: str, text: str) -> None:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)


def manifest(name: str, version: str) -> str:
    return f'[package]\nname = "{name}"\nversion = "{version}"\nedition = "2021"\n'


def root_manifest(pins: dict[str, str]) -> str:
    lines = [f'{k} = {{ version = "{v}", path = "crates/{k}" }}' for k, v in pins.items()]
    return (
        '[workspace]\nmembers = ["crates/*", "model_gateway"]\n\n[workspace.dependencies]\n'
        + "\n".join(lines)
        + "\n"
    )


@pytest.fixture
def repo(tmp_path, mod):
    """A tagged repository and the changes since the tag the check must judge."""
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    pins = {"alpha": "1.0.0", "beta": "1.0.0", "gamma": "1.0.0", "moved": "1.0.0"}
    put(root, "Cargo.toml", root_manifest(pins))
    for name in ("alpha", "beta", "gamma"):
        put(root, f"crates/{name}/Cargo.toml", manifest(name, "1.0.0"))
        put(root, f"crates/{name}/src/lib.rs", f"// {name}\n")
    put(root, "moved/Cargo.toml", manifest("moved", "1.0.0"))  # lives at the legacy path at the tag
    put(root, "moved/src/lib.rs", "// moved\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    put(root, "model_gateway/src/cli/mod.rs", "fn read_args() {}\n")
    put(root, "pkg/pyproject.toml", '[project]\nname = "pkg"\nversion = "0.1.0"\n')
    put(root, "pkg/pkg.py", "x = 1\n")
    put(root, "quiet/pyproject.toml", '[project]\nname = "quiet"\nversion = "0.1.0"\n')
    put(root, "quiet/quiet.py", "y = 1\n")
    put(root, "bindings/Cargo.toml", manifest("smg-binding", "1.0.0"))
    put(root, "bindings/pyproject.toml", '[project]\nname = "smg"\nversion = "1.0.0"\n')
    put(root, "bindings/smg/version.py", '__version__ = "1.0.0"\n')
    put(
        root, "chart/Chart.yaml", 'apiVersion: v2\nname: smg\nversion: 1.0.0\nappVersion: "1.0.0"\n'
    )
    put(
        root,
        "wf.yml",
        "run-name: smg=${{ env.SMG_RELEASE_TAG }}\nenv:\n  SMG_RELEASE_TAG: v1.0.0\n",
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore: initial")
    git(root, "tag", "v1.0.0")

    # alpha: changed, bumped, and the root pin follows
    put(root, "crates/alpha/src/lib.rs", "// alpha 2\n")
    put(root, "crates/alpha/Cargo.toml", manifest("alpha", "1.1.0"))
    pins["alpha"] = "1.1.0"
    put(root, "Cargo.toml", root_manifest(pins))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(alpha): more")
    # beta: changed, not bumped, by a fix
    put(root, "crates/beta/src/lib.rs", "// beta 2\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(beta): less")
    # gamma: only its version line moved (a bump without a change is not a change)
    put(root, "crates/gamma/Cargo.toml", manifest("gamma", "1.0.1"))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore(gamma): version only")
    # moved: under crates/ now, byte-identical
    git(root, "mv", "moved", "crates/moved")
    git(root, "commit", "-q", "-m", "refactor: move the crate")
    # delta: new since the tag, with a root pin that disagrees
    put(root, "crates/delta/Cargo.toml", manifest("delta", "0.2.0"))
    put(root, "crates/delta/src/lib.rs", "// delta\n")
    pins["delta"] = "0.1.0"
    put(root, "Cargo.toml", root_manifest(pins))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(delta): new crate")
    # the gateway: a breaking change, not bumped
    put(root, "model_gateway/src/cli/mod.rs", "fn read_args() { println!(); }\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(gateway)!: a new wire")
    # pkg: a feat and then a fix, not bumped (the older feat still decides); quiet: untouched
    put(root, "pkg/pkg.py", "x = 2\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(pkg): more")
    put(root, "pkg/pkg.py", "x = 3\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(pkg): typo")
    return root


def tables(mod):
    # the gateway first: the mirror target is found by its name, not by its place in the table
    crates = (
        mod.crate("smg", "model_gateway"),
        mod.crate("alpha", "crates/alpha", "alpha"),
        mod.crate("beta", "crates/beta", "beta"),
        mod.crate("gamma", "crates/gamma", "gamma"),
        mod.crate("moved", "crates/moved", "moved"),
        mod.crate("delta", "crates/delta", "delta"),
    )
    packages = (
        mod.package("pkg", "pkg", "pkg/pyproject.toml"),
        mod.package("quiet", "quiet", "quiet/pyproject.toml"),
    )
    mirrors = (
        mod.Mirror("binding", "bindings/Cargo.toml", "cargo"),
        mod.Mirror("pyproject", "bindings/pyproject.toml", "pyproject"),
        mod.Mirror("version.py", "bindings/smg/version.py", "python"),
        mod.Mirror("chart", "chart/Chart.yaml", "helm"),
        mod.Mirror("workflow", "wf.yml", "workflow"),
    )
    return crates, packages, mirrors


def run(mod, root, *, mode="check", tag=None, override=None, answer="n", ask=None):
    stream = io.StringIO()
    crates, packages, mirrors = tables(mod)
    code = mod.run(
        root,
        tag,
        mode,
        override,
        mod.Out(stream),
        ask=ask or (lambda _prompt: answer),
        crates=crates,
        packages=packages,
        mirrors=mirrors,
    )
    return code, stream.getvalue()


def test_the_repo_reads_its_root_whatever_git_variables_the_caller_carries(mod, repo, monkeypatch):
    """A hook's GIT_DIR / GIT_WORK_TREE would point every git call at another repository
    regardless of ``cwd``; the tool's calls drop them and read the root they were given."""
    monkeypatch.setenv("GIT_DIR", "/nonexistent/.git")
    monkeypatch.setenv("GIT_WORK_TREE", "/nonexistent")
    r = mod.Repo(repo)
    assert "GIT_DIR" not in r.env and "GIT_WORK_TREE" not in r.env
    assert r.newest_tag() is not None
    assert r.has_ref("HEAD")
    assert r.show("HEAD", "Cargo.toml") is not None


@pytest.mark.parametrize("variable", ["GIT_SHALLOW_FILE", "GIT_GRAFT_FILE"])
def test_a_shallow_or_graft_file_the_caller_carries_does_not_cut_the_history(
    mod, repo, monkeypatch, tmp_path, variable
):
    """`GIT_SHALLOW_FILE` and `GIT_GRAFT_FILE` make git treat the listed commits as roots
    (a graft line naming HEAD alone gives it no parents), so an inherited one would cut
    the commits between the tag and HEAD from the history and with them the bump they
    ask for; the tool drops both."""
    head = git(repo, "rev-parse", "HEAD").strip()
    roots = tmp_path / "roots"
    roots.write_text(head + "\n")
    monkeypatch.setenv(variable, str(roots))
    subjects = [subject for subject, _ in mod.Repo(repo).commits_since("v1.0.0", ["crates/alpha/"])]
    assert any(subject.startswith("feat(alpha)") for subject in subjects), subjects


def test_the_verdicts(mod, repo):
    code, out = run(mod, repo)
    assert code == 1
    assert "  ✓ alpha (crates/alpha/) — v1.0.0 → v1.1.0 (1 file(s) changed)" in out
    assert (
        "  ! beta (crates/beta/) — 1 file(s) changed but version not bumped (v1.0.0) [patch]" in out
    )
    assert "gamma" not in out, "a version-only manifest edit is not a change"
    assert "moved" not in out, "a pure move under crates/ is not a change"
    assert "  ✓ delta (crates/delta/) — new crate (v0.2.0), 2 file(s) changed" in out
    assert "    ✗ workspace Cargo.toml has delta v0.1.0, expected v0.2.0" in out
    assert (
        "  ! smg (model_gateway/) — 1 file(s) changed but version not bumped (v1.0.0) [major]"
        in out
    )
    assert "  ! pkg (pkg/) — 1 file(s) changed but version not bumped (v0.1.0) [minor]" in out
    assert "quiet" not in out
    for label, file in (
        ("binding", "bindings/Cargo.toml"),
        ("version.py", "bindings/smg/version.py"),
        ("chart", "chart/Chart.yaml"),
        ("workflow", "wf.yml"),
    ):
        assert f"  ! {label} ({file}) — v1.0.0, expected v2.0.0" in out
    assert (
        "Summary: 4 crate(s) with changes, 2 unchanged; 1 Python package(s) with changes, 1 unchanged"
        in out
    )
    assert "9 issue(s) found." in out
    assert "Proposed fixes" not in out, "--check never proposes"


def test_a_held_crate_moves_when_a_dependencys_new_version_leaves_its_published_requirement(
    mod, tmp_path
):
    """A crate unchanged since the tag can still be unpublishable: its published copy requires
    a workspace dependency at the version the root pinned at the tag (a caret), and the cut moves
    that dependency past it. The plan moves such a crate at a patch step, or at its own breaking
    step when its public API carries the dependency (a 0.x crate at minor, a 1.x crate at
    major); every requirement is judged and the highest step wins, on later passes too; a crate
    already moving for its own commits takes at least that step; a patch move of a dependency,
    and a dev-dependency, move nothing. The sources name a dependency by its library name
    (``kap`` for the package ``kappa`` here) or by the key of a rename (``kap_alias``), and carry
    it in a public position through its path, a whole-crate re-export, or a name a private
    ``use`` brought in (a trait imported ``as _`` brings in none), across wrapped lines, in the
    bodies of public enums and traits and the associated types of trait impls, with operators
    not read as brackets; a crate held at another line's tag is read at that tag and its stale
    pin written once; a target table is a dependency table; a manifest that is not TOML is
    fatal."""
    root = tmp_path / "deps"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    pins = {
        "kappa": "0.2.0",
        "lambda": "1.0.0",
        "omega": "0.3.0",
        "sigma": "0.1.0",
        "rho": "1.0.0",
        "tau": "0.1.0",
        "phi": "0.4.0",
        "chi": "1.2.0",
        "psi": "0.2.0",
        "nu": "0.3.0",
        "eta": "0.5.0",
        "iota": "0.2.0",
        "theta": "1.1.0",
        "mu": "0.1.0",
        "pi": "1.3.0",
        "upsilon": "0.6.0",
        "zeta": "0.2.0",
        "omicron": "1.0.0",
    }
    xi_pin = 'smg-xi = {{ package = "xi", version = "{}", path = "crates/xi" }}\n'
    put(root, "Cargo.toml", root_manifest(pins) + xi_pin.format("0.1.0"))
    put(root, "crates/xi/Cargo.toml", manifest("xi", "0.1.0"))
    put(root, "crates/xi/src/lib.rs", "// xi\n")
    put(root, "crates/kappa/Cargo.toml", manifest("kappa", "0.2.0") + '\n[lib]\nname = "kap"\n')
    put(root, "crates/kappa/src/lib.rs", "pub struct Thing;\n")
    put(root, "crates/lambda/Cargo.toml", manifest("lambda", "1.0.0"))
    put(root, "crates/lambda/src/lib.rs", "// lambda\n")
    deps = "\n[dependencies]\nkappa = { workspace = true }\n"
    sources = {
        "omega": "pub(crate) fn uses(_thing: impl Fn(&kap::Thing)) {}\n",
        "sigma": "pub use kap::Thing;\n",
        "phi": "use kap::Thing;\n\npub struct Holder {\n    pub thing: Thing,\n}\n",
        "chi": "use kap::Thing;\n\npub fn make(\n    first: u8,\n    _thing: Thing,\n) -> u8 {\n    first\n}\n",
        "eta": "fn uses(_thing: kap::Thing) {}\n",
        "iota": "pub use kap;\n",
        "theta": "use kap::Ext as _;\n\npub fn f(e: &Event<'_>) -> u8 {\n    0\n}\n",
        "mu": "use kap::types::{self, Other};\n\npub fn f(x: types::Thing) -> u8 {\n    0\n}\n",
        "pi": "use kap::Thing;\n\npub const SIZE: usize = kap::SIZE << 20;\n\nfn private(_thing: Thing) {}\n",
        "upsilon": (
            "use kap::Thing;\n\npub struct It;\n\nimpl Iterator for It {\n    type Item = Thing;\n\n"
            "    fn next(&mut self) -> Option<Thing> {\n        None\n    }\n}\n"
        ),
        "zeta": "pub use kap::Thing;\n",
    }
    for name, source in sources.items():
        put(root, f"crates/{name}/Cargo.toml", manifest(name, pins[name]) + deps)
        put(root, f"crates/{name}/src/lib.rs", source)
    put(
        root,
        "crates/omicron/Cargo.toml",
        manifest("omicron", "1.0.0")
        + '\n[dependencies]\nxi = { path = "../xi", version = "0.1.0" }\n',
    )
    put(root, "crates/omicron/src/lib.rs", "pub struct O;\n")
    dev = '\n[dev-dependencies]\nxi = { path = "../xi", version = "0.1.0" }\n'
    put(root, "crates/pi/Cargo.toml", manifest("pi", pins["pi"]) + deps + dev)
    renamed = '\n[dependencies]\nkap_alias = { package = "kappa", path = "../kappa", version = "0.2.0" }\n'
    put(root, "crates/tau/Cargo.toml", manifest("tau", "0.1.0") + renamed)
    put(root, "crates/tau/src/lib.rs", "pub use kap_alias::Thing;\n")
    both = "\n[dependencies]\nkappa = { workspace = true }\nsigma = { workspace = true }\n"
    put(root, "crates/psi/Cargo.toml", manifest("psi", "0.2.0") + both)
    put(root, "crates/psi/src/lib.rs", "fn uses(_thing: kap::Thing) {}\npub use sigma::Thing;\n")
    unix = "\n[target.'cfg(unix)'.dependencies]\nkappa = { workspace = true }\n"
    put(root, "crates/nu/Cargo.toml", manifest("nu", "0.3.0") + unix)
    put(root, "crates/nu/src/lib.rs", "pub use kap::Thing;\n")
    put(
        root,
        "crates/rho/Cargo.toml",
        manifest("rho", "1.0.0")
        + "\n[dependencies]\nlambda = { workspace = true }\n\n[dev-dependencies]\nkappa = { workspace = true }\n",
    )
    put(root, "crates/rho/src/lib.rs", "pub use kap::Thing;\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore: initial")
    git(root, "tag", "v1.0.0")
    # eta's patch went out on another line's tag with a change of its own, the root pin left behind
    put(root, "crates/eta/Cargo.toml", manifest("eta", "0.5.1") + deps)
    put(root, "crates/eta/src/lib.rs", "fn uses(_thing: kap::Thing) {}\n// patched\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(eta): 0.5.1")
    git(root, "tag", "v1.0.1")
    put(root, "crates/kappa/src/lib.rs", "pub struct Thing;\npub struct More;\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(kappa): more")
    put(root, "crates/lambda/src/lib.rs", "// lambda 2\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(lambda): less")
    put(root, "crates/zeta/src/lib.rs", "pub use kap::Thing;\n// tidy\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(zeta): tidy")
    put(root, "crates/xi/src/lib.rs", "// xi 2\n")
    put(root, "crates/xi/Cargo.toml", manifest("xi", "0.2.0"))
    put(root, "Cargo.toml", root_manifest(pins) + xi_pin.format("0.2.0"))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(xi): more")

    assert mod.caret_accepts("1.0.0", "1.0.1") and mod.caret_accepts("1.2.0", "1.9.9")
    assert not mod.caret_accepts("1.2.0", "2.0.0") and not mod.caret_accepts("1.2.0", "1.1.9")
    assert mod.caret_accepts("0.2.0", "0.2.5") and not mod.caret_accepts("0.2.0", "0.3.0")
    assert mod.caret_accepts("0.0.3", "0.0.3") and not mod.caret_accepts("0.0.3", "0.0.4")
    assert mod.breaking_level("1.2.3") == "major"
    assert mod.breaking_level("0.3.1") == "minor"
    assert mod.breaking_level("0.0.3") == "patch"
    uses = "use kap::{Thing, Other as O};\nuse kap::table::Table;\nuse x::Y;\n"
    assert mod.imported_names(uses, "kap") == {"Thing", "O", "Table"}
    assert mod.imported_names("use kap::prelude::*;\n", "kap") is None
    assert mod.imported_names("use kap::Ext as _;\n", "kap") == set()
    assert mod.imported_names("use kap::types::{self, Other};\n", "kap") == {"types", "Other"}
    assert mod.imported_names("use kap::{self, a::{B, c::{self}}};\n", "kap") == {"B", "c"}
    spans = mod.public_spans(
        "pub(crate) fn hidden() {}\npub fn shown(\n    a: Vec<(u8, u8)>,\n) -> Result<X, Y> {}\n"
        "pub enum E {\n    A(Z),\n}\nimpl From<W> for E {}\n"
    )
    assert [span.split()[0] for span in spans] == ["fn", "enum", "From<W>"]
    assert "Result<X, Y>" in spans[0] and "A(Z)" in spans[1]
    shift = "pub const SIZE: usize = 256 << 20;\nfn private(_t: Thing) {}\n"
    assert mod.public_spans(shift) == [" const SIZE: usize "]
    assert mod.public_spans("pub fn f(x: Vec<<T as Tr>::A>, y: kap::Thing) {}\n") == [
        " fn f(x: Vec<<T as Tr>::A>, y: kap::Thing) "
    ]
    table = 'pub const TAGS: &[&str] = &["<a", "<b"];\nfn p(_t: Thing) {}\n'
    assert mod.public_spans(table) == [" const TAGS: &[&str] "]
    const_fn = "pub const fn f(x: kap::T) -> u8 {\n    1\n}\n"
    assert mod.public_spans(const_fn) == [" const fn f(x: kap::T) -> u8 "]
    assert mod.public_spans("use kap::Thing;\npub(crate) fn f(x: impl Fn(&Thing)) {}\n") == []
    assert (
        mod.public_spans("fn g() -> impl Iterator<Item = kap::T> {\n    [].into_iter()\n}\n") == []
    )
    assert mod.public_spans("pub fn h(x: impl Into<kap::T>) {}\n") == [
        " fn h(x: impl Into<kap::T>) "
    ]
    nested = (
        "mod m {\n    unsafe impl Send for It {}\n    impl Iterator for It {\n"
        "        type Item = Thing;\n    }\n}\n"
    )
    spans = mod.public_spans(nested)
    assert [span.split()[0] for span in spans] == ["Send", "Iterator"]
    assert "type Item = Thing;" in spans[1]
    assert mod.public_spans("pub fn le(a: u8) -> bool {\n    a <= 2\n}\nfn p(_t: Thing) {}\n") == [
        " fn le(a: u8) -> bool "
    ]
    assoc = (
        "impl Iterator for It {\n    type Item = Thing;\n    fn next(&mut self) -> u8 {\n 0 }\n}\n"
    )
    assert "type Item = Thing;" in mod.public_spans(assoc)[0]

    crates = (
        mod.crate("smg", "model_gateway"),
        mod.crate("kappa", "crates/kappa", "kappa"),
        mod.crate("lambda", "crates/lambda", "lambda"),
        mod.crate("omega", "crates/omega", "omega"),
        # psi before sigma: its requirement on sigma fails on a later pass only
        mod.crate("psi", "crates/psi", "psi"),
        mod.crate("sigma", "crates/sigma", "sigma"),
        mod.crate("rho", "crates/rho", "rho"),
        mod.crate("tau", "crates/tau", "tau"),
        mod.crate("phi", "crates/phi", "phi"),
        mod.crate("chi", "crates/chi", "chi"),
        mod.crate("nu", "crates/nu", "nu"),
        mod.crate("eta", "crates/eta", "eta"),
        mod.crate("iota", "crates/iota", "iota"),
        mod.crate("theta", "crates/theta", "theta"),
        mod.crate("mu", "crates/mu", "mu"),
        mod.crate("pi", "crates/pi", "pi"),
        mod.crate("upsilon", "crates/upsilon", "upsilon"),
        mod.crate("zeta", "crates/zeta", "zeta"),
        mod.crate("xi", "crates/xi", "smg-xi"),
        mod.crate("omicron", "crates/omicron", "omicron"),
    )
    by_name = {c.name: c for c in crates}
    repo = mod.Repo(root)
    for name in ("omega", "tau", "nu"):
        requirements = mod.published_requirements(repo, "v1.0.0", by_name[name], crates)
        assert requirements == {"kappa": "0.2.0"}, name
    assert mod.published_requirements(repo, "v1.0.0", by_name["rho"], crates) == {"lambda": "1.0.0"}
    # a published direct entry names the package, whatever the root's key for it
    assert mod.published_requirements(repo, "v1.0.0", by_name["omicron"], crates) == {"xi": "0.1.0"}
    assert mod.published_requirements(repo, "v1.0.0", by_name["pi"], crates) == {"kappa": "0.2.0"}
    assert mod.source_name(repo, by_name["sigma"], by_name["kappa"]) == "kap"
    assert mod.source_name(repo, by_name["tau"], by_name["kappa"]) == "kap_alias"
    assert mod.source_name(repo, by_name["rho"], by_name["lambda"]) == "lambda"
    assert mod.source_name(repo, by_name["omicron"], by_name["xi"]) == "xi"
    expected = {
        "omega": False,
        "sigma": True,
        "phi": True,
        "chi": True,
        "iota": True,
        "theta": False,
        "mu": True,
        "pi": False,
        "upsilon": True,
    }
    for name, carried in expected.items():
        assert mod.carries_in_public_api(repo, by_name[name], by_name["kappa"]) is carried, name

    def check(mode="check"):
        stream = io.StringIO()
        code = mod.run(
            root, "v1.0.0", mode, None, mod.Out(stream), crates=crates, packages=(), mirrors=()
        )
        return code, stream.getvalue()

    code, out = check()
    assert code == 1
    assert (
        "  ! kappa (crates/kappa/) — 1 file(s) changed but version not bumped (v0.2.0) [minor]"
        in out
    )
    left = "unchanged, but its published requirement kappa ^0.2.0 does not accept v0.3.0"
    for name, step in (("omega", "patch"), ("eta", "patch"), ("theta", "patch"), ("pi", "patch")):
        assert f"  ! {name} (crates/{name}/) — {left} [{step}]" in out, name
    assert (
        "  ! omicron (crates/omicron/) — unchanged, but its published requirement xi ^0.1.0 does not"
        " accept v0.2.0 [patch]\n    ✗ crates/omicron/Cargo.toml has xi v0.1.0, expected v0.2.0\n"
    ) in out
    for name, step in (
        ("sigma", "minor"),
        ("tau", "minor"),
        ("phi", "minor"),
        ("chi", "major"),
        ("nu", "minor"),
        ("iota", "minor"),
        ("mu", "minor"),
        ("upsilon", "minor"),
    ):
        assert f"  ! {name} (crates/{name}/) — {left}, carried in its public API [{step}]" in out, (
            name
        )
    assert (
        "  ! psi (crates/psi/) — unchanged, but its published requirements kappa ^0.2.0 does not"
        " accept v0.3.0; sigma ^0.1.0 does not accept v0.2.0, carried in its public API [minor]"
        in out
    )
    assert (
        "  ! zeta (crates/zeta/) — 1 file(s) changed but version not bumped (v0.2.0) [minor]\n"
        "    ! and its published requirement kappa ^0.2.0 does not accept v0.3.0, carried in its"
        " public API\n" in out
    )
    assert "workspace Cargo.toml has eta" not in out, "the move's own pin write supersedes the sync"
    assert "rho" not in out, (
        "lambda 1.0.1 sits inside ^1.0.0, and a dev-dependency is not published"
    )
    # tau's own requirement on kappa (a version beside the path) is what cargo reads: an issue until it holds
    assert "crates/tau/Cargo.toml has kap_alias v0.2.0, expected v0.3.0" in out
    # pi's dev entry names xi by its package name, under a root key that differs (smg-xi): read, and left behind
    assert "crates/pi/Cargo.toml has xi v0.1.0, expected v0.2.0" in out
    assert "crates/rho/Cargo.toml has" not in out, "rho's entries are the root's (workspace = true)"
    assert "Summary: 18 crate(s) with changes, 2 unchanged" in out
    assert "20 issue(s) found." in out

    code, out = check("plan")
    assert code == 0
    for line in (
        "  patch omega v0.3.0 → v0.3.1 (crates/omega/Cargo.toml)",
        "  minor sigma v0.1.0 → v0.2.0 (crates/sigma/Cargo.toml)",
        "  minor tau v0.1.0 → v0.2.0 (crates/tau/Cargo.toml)",
        "  minor phi v0.4.0 → v0.5.0 (crates/phi/Cargo.toml)",
        "  major chi v1.2.0 → v2.0.0 (crates/chi/Cargo.toml)",
        "  minor psi v0.2.0 → v0.3.0 (crates/psi/Cargo.toml)",
        "  minor nu v0.3.0 → v0.4.0 (crates/nu/Cargo.toml)",
        "  patch eta v0.5.1 → v0.5.2 (crates/eta/Cargo.toml)",
        "  minor iota v0.2.0 → v0.3.0 (crates/iota/Cargo.toml)",
        "  patch theta v1.1.0 → v1.1.1 (crates/theta/Cargo.toml)",
        "  minor mu v0.1.0 → v0.2.0 (crates/mu/Cargo.toml)",
        "  patch pi v1.3.0 → v1.3.1 (crates/pi/Cargo.toml)",
        "  minor upsilon v0.6.0 → v0.7.0 (crates/upsilon/Cargo.toml)",
        "  minor zeta v0.2.0 → v0.3.0 (crates/zeta/Cargo.toml)",
        "  minor kappa v0.2.0 → v0.3.0 (crates/kappa/Cargo.toml)",
        "  sync crates/tau/Cargo.toml kap_alias v0.2.0 → v0.3.0",
        "  sync crates/pi/Cargo.toml xi v0.1.0 → v0.2.0",
        "  patch omicron v1.0.0 → v1.0.1 (crates/omicron/Cargo.toml)",
        "  sync crates/omicron/Cargo.toml xi v0.1.0 → v0.2.0",
    ):
        assert line in out, line
    assert out.count("sync workspace Cargo.toml eta") == 1, out

    code, out = check("fix")
    assert code == 0, out
    root_toml = (root / "Cargo.toml").read_text()
    for name, version in (
        ("kappa", "0.3.0"),
        ("lambda", "1.0.1"),
        ("omega", "0.3.1"),
        ("sigma", "0.2.0"),
        ("tau", "0.2.0"),
        ("phi", "0.5.0"),
        ("chi", "2.0.0"),
        ("psi", "0.3.0"),
        ("nu", "0.4.0"),
        ("eta", "0.5.2"),
        ("iota", "0.3.0"),
        ("theta", "1.1.1"),
        ("mu", "0.2.0"),
        ("pi", "1.3.1"),
        ("upsilon", "0.7.0"),
        ("zeta", "0.3.0"),
        ("omicron", "1.0.1"),
    ):
        assert (
            mod.read_version("cargo", (root / f"crates/{name}/Cargo.toml").read_text(), "")
            == version
        ), name
        assert mod.workspace_dep_version(root_toml, name) == version, name
    assert mod.read_version("cargo", (root / "crates/rho/Cargo.toml").read_text(), "") == "1.0.0"
    # the fix moved tau's requirement with kappa, so cargo's read of the tree holds; the check behind it is clean
    tau = (root / "crates/tau/Cargo.toml").read_text()
    assert 'kap_alias = { package = "kappa", path = "../kappa", version = "0.3.0" }' in tau, tau
    assert mod.write_dep_version(tau, "kap_alias", "0.3.0", "0.4.0") == tau.replace(
        "0.3.0", "0.4.0"
    )
    assert mod.write_dep_version(tau, "kappa", "0.3.0", "0.4.0") is None
    pi = (root / "crates/pi/Cargo.toml").read_text()
    assert 'xi = { path = "../xi", version = "0.2.0" }' in pi, pi
    assert mod.workspace_dep_version(root_toml, "smg-xi") == "0.2.0"
    omicron = (root / "crates/omicron/Cargo.toml").read_text()
    assert 'xi = { path = "../xi", version = "0.2.0" }' in omicron, omicron
    code, out = check()
    assert code == 0, out
    assert "All versions consistent." in out

    put(root, "crates/xi/Cargo.toml", "[package\nname = 'xi'\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore(xi): a manifest that is not TOML")
    with pytest.raises(mod.Fatal, match="crates/xi/Cargo.toml at HEAD is not TOML"):
        mod.manifest_at(repo, "HEAD", mod.crate("xi", "crates/xi"))


def test_the_installed_packages_version_file_is_a_checked_mirror(mod):
    """smg.__version__ is read from bindings/python/src/smg/version.py; the bump writes it and this check reads it."""
    mirror = next(m for m in mod.MIRRORS if m.file == "bindings/python/src/smg/version.py")
    assert mirror.kind == "python"
    assert mod.read_version(mirror.kind, '__version__ = "1.2.3"\n', mirror.file) == "1.2.3"
    assert (
        mod.write_version(mirror.kind, '__version__ = "1.2.3"\n', "1.2.3", "1.3.0")
        == '__version__ = "1.3.0"\n'
    )


def test_the_prompt_declined_changes_nothing(mod, repo):
    before = (repo / "Cargo.toml").read_text()
    code, out = run(mod, repo, mode="prompt", answer="n")
    assert code == 1
    assert "  patch beta v1.0.0 → v1.0.1 (crates/beta/Cargo.toml)" in out
    assert "       sync workspace Cargo.toml beta → v1.0.1" in out
    assert "  sync workspace Cargo.toml delta v0.1.0 → v0.2.0" in out
    assert "  major smg v1.0.0 → v2.0.0 (model_gateway/Cargo.toml)" in out
    assert "  minor pkg v0.1.0 → v0.2.0 (pkg/pyproject.toml)" in out
    assert "  sync chart v1.0.0 → v2.0.0 (chart/Chart.yaml)" in out
    assert out.rstrip().endswith("No changes made.")
    assert (repo / "Cargo.toml").read_text() == before


def test_a_closed_stdin_at_the_prompt_is_a_no(mod, repo):
    def closed(_prompt):
        raise EOFError

    before = (repo / "Cargo.toml").read_text()
    code, out = run(mod, repo, mode="prompt", ask=closed)
    assert code == 1
    assert out.rstrip().endswith("No changes made.")
    assert (repo / "Cargo.toml").read_text() == before


def test_the_fixes_make_the_tree_consistent(mod, repo):
    code, out = run(mod, repo, mode="fix")
    assert code == 0, out
    assert "Done. Re-run to verify." in out
    assert mod.read_version("cargo", (repo / "crates/beta/Cargo.toml").read_text(), "") == "1.0.1"
    root = (repo / "Cargo.toml").read_text()
    assert mod.workspace_dep_version(root, "beta") == "1.0.1"
    assert mod.workspace_dep_version(root, "delta") == "0.2.0"
    assert mod.workspace_dep_version(root, "alpha") == "1.1.0"
    assert mod.read_version("cargo", (repo / "model_gateway/Cargo.toml").read_text(), "") == "2.0.0"
    assert mod.read_version("pyproject", (repo / "pkg/pyproject.toml").read_text(), "") == "0.2.0"
    assert (repo / "bindings/smg/version.py").read_text() == '__version__ = "2.0.0"\n'
    assert (
        repo / "chart/Chart.yaml"
    ).read_text() == 'apiVersion: v2\nname: smg\nversion: 2.0.0\nappVersion: "2.0.0"\n'
    assert (
        repo / "wf.yml"
    ).read_text() == "run-name: smg=${{ env.SMG_RELEASE_TAG }}\nenv:\n  SMG_RELEASE_TAG: v2.0.0\n"
    code, out = run(mod, repo)
    assert code == 0, out
    assert "All versions consistent." in out


def lock_file(*packages: tuple[str, str, str | None]) -> str:
    """A Cargo.lock of (name, version, source) entries; a None source is a package reached by path."""
    entries = [
        f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
        + (f'source = "{source}"\n' if source else "")
        for name, version, source in packages
    ]
    return "version = 4\n\n" + "\n".join(entries)


@pytest.mark.parametrize(
    "ref,location", [(None, "bench/Cargo.lock"), ("HEAD", "bench/Cargo.lock at HEAD")]
)
def test_a_malformed_lock_names_its_path_and_ref(mod, repo, ref, location):
    put(repo, "bench/Cargo.lock", "[[package\n")
    git(repo, "add", "bench/Cargo.lock")
    git(repo, "commit", "-q", "-m", "chore: a broken lock")
    with pytest.raises(mod.Fatal) as caught:
        mod.standalone_locks(mod.Repo(repo), ref=ref)
    assert str(caught.value).startswith(f"{location} is not TOML: ")
    assert "line 1" in str(caught.value)


def test_a_lock_file_of_its_own_that_records_a_workspace_crate_follows_its_manifest(mod, repo):
    """A tracked Cargo.lock outside the root (a harness built with --locked) that records a workspace crate by path
    fails the check, named, while it records another version than the crate's manifest; a crate it takes from a
    registry, the root's lock and an untracked lock are not judged. The fix names the refresh and leaves the lock to
    cargo; a plan does not judge locks."""
    assert run(mod, repo, mode="fix")[0] == 0
    registry = "registry+https://github.com/rust-lang/crates.io-index"
    stale = lock_file(
        ("harness", "0.1.0", None), ("alpha", "1.0.0", None), ("beta", "0.9.0", registry)
    )
    put(repo, "benches/harness/Cargo.lock", stale)
    put(repo, "Cargo.lock", lock_file(("alpha", "0.1.0", None)))
    put(repo, "untracked/Cargo.lock", lock_file(("alpha", "0.1.0", None)))
    git(repo, "add", "benches/harness/Cargo.lock", "Cargo.lock")
    git(repo, "commit", "-q", "-m", "chore: the lock files")

    code, out = run(mod, repo)
    assert code == 1, out
    assert "  ✗ benches/harness/Cargo.lock — alpha v1.0.0, expected v1.1.0" in out
    assert "Cargo.lock — beta" not in out and "untracked" not in out
    assert "  ✗ Cargo.lock" not in out
    assert "1 issue(s) found." in out

    code, out = run(mod, repo, mode="fix")
    assert code == 0, out
    assert (
        "  refresh benches/harness/Cargo.lock: run cargo update --workspace --manifest-path"
        " benches/harness/Cargo.toml" in out
    )
    assert (repo / "benches/harness/Cargo.lock").read_text() == stale
    code, out = run(mod, repo, mode="plan", tag="v1.0.0")
    assert code == 0 and "Nothing to bump" in out and "Cargo.lock" not in out

    put(repo, "benches/harness/Cargo.lock", stale.replace('"1.0.0"', '"1.1.0"'))
    code, out = run(mod, repo)
    assert code == 0, out
    assert "  ✓ benches/harness/Cargo.lock — alpha v1.1.0" in out


def test_the_fix_names_the_refresh_of_a_lock_file_its_own_edits_leave_behind(mod, repo):
    """A lock file of its own that records a crate the fix moves reads consistent before the fix: the proposal
    names its refresh all the same, as the check after the fix fails on it."""
    harness = lock_file(("harness", "0.1.0", None), ("beta", "1.0.0", None))
    put(repo, "bench/harness/Cargo.lock", harness)
    git(repo, "add", "bench/harness/Cargo.lock")
    git(repo, "commit", "-q", "-m", "chore: the harness lock")

    code, out = run(mod, repo, mode="fix")
    assert code == 0, out
    assert "  ✓ bench/harness/Cargo.lock — beta v1.0.0" in out
    assert (
        "  refresh bench/harness/Cargo.lock: run cargo update --workspace --manifest-path"
        " bench/harness/Cargo.toml" in out
    )
    code, out = run(mod, repo)
    assert code == 1, out
    assert "  ✗ bench/harness/Cargo.lock — beta v1.0.0, expected v1.0.1" in out


@pytest.mark.parametrize(
    "key,value",
    [
        ("color.ui", "always"),
        ("core.bigFileThreshold", "64"),
        ("diff.external", "echo"),
        ("diff.lock.textconv", "grep '^version = '"),
    ],
)
def test_a_lock_file_inside_a_crate_moving_only_versions_is_no_change_of_it(
    mod, tmp_path, key, value
):
    """A bump's refresh of a lock file inside a crate's directory, stale at the tag, moves versions
    alone: the crate is unchanged. A lock file that moves more is a change."""
    root = tmp_path / "harness"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", key, value)
    if key == "diff.lock.textconv":
        put(root, ".gitattributes", "Cargo.lock diff=lock\n")
    put(root, "Cargo.toml", root_manifest({"tok": "3.0.0"}))
    put(root, "crates/tok/Cargo.toml", manifest("tok", "3.0.0"))
    put(root, "crates/tok/src/lib.rs", "// tok\n")
    harness = "crates/tok/harness/Cargo.lock"
    put(root, harness, lock_file(("harness", "0.1.0", None), ("tok", "2.0.0", None)))
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore: initial")
    git(root, "tag", "v1.0.0")
    crates = (mod.crate("smg", "model_gateway"), mod.crate("tok", "crates/tok", "tok"))

    def check():
        stream = io.StringIO()
        code = mod.run(
            root, "v1.0.0", "check", None, mod.Out(stream), crates=crates, packages=(), mirrors=()
        )
        return code, stream.getvalue()

    put(root, harness, lock_file(("harness", "0.1.0", None), ("tok", "3.0.0", None)))
    git(root, "commit", "-q", "-am", "chore(release): bump versions")
    code, out = check()
    assert code == 0, out
    assert "  ✓ crates/tok/harness/Cargo.lock — tok v3.0.0" in out
    assert "tok (crates/tok/)" not in out

    registry = "registry+https://github.com/rust-lang/crates.io-index"
    more = lock_file(
        ("harness", "0.1.0", None), ("serde", "1.0.0", registry), ("tok", "3.0.0", None)
    )
    put(root, harness, more)
    git(root, "commit", "-q", "-am", "chore(bench): a dependency more")
    if key == "core.bigFileThreshold":
        assert git(root, "diff", "--numstat", "HEAD^", "HEAD", "--", harness).strip() == (
            f"-\t-\t{harness}"
        )
    code, out = check()
    assert code == 1, out
    assert (
        "  ! tok (crates/tok/) — 1 file(s) changed but version not bumped (v3.0.0) [patch]" in out
    )


def test_the_plan_lists_the_bump_quietly_and_changes_nothing(mod, repo):
    """Before a cut, main reads every changed crate as unbumped by design: the plan names what the
    cut's bump writes, without the verdicts and the issue count, and exits 0."""
    files = ("Cargo.toml", "crates/beta/Cargo.toml", "model_gateway/Cargo.toml", "chart/Chart.yaml")
    before = {path: (repo / path).read_text() for path in files}
    code, out = run(mod, repo, mode="plan", tag="v1.0.0")
    assert code == 0
    assert (
        "The bump the next cut writes against v1.0.0: the crates and packages by their conventional"
        " commits since it, the gateway and its mirrors by the checker's own step (the cut writes the"
        " VERSION it is given there: pass it as VERSION_OVERRIDE for those lines). Nothing is changed here"
        in out
    )
    assert "  patch beta v1.0.0 → v1.0.1 (crates/beta/Cargo.toml)" in out
    assert "       sync workspace Cargo.toml beta → v1.0.1" in out
    assert "  sync workspace Cargo.toml delta v0.1.0 → v0.2.0" in out
    assert "  major smg v1.0.0 → v2.0.0 (model_gateway/Cargo.toml)" in out
    assert "  minor pkg v0.1.0 → v0.2.0 (pkg/pyproject.toml)" in out
    assert "  sync chart v1.0.0 → v2.0.0 (chart/Chart.yaml)" in out
    assert out.rstrip().endswith(
        "9 component(s) and mirror(s) move (a crate's workspace pin follows it)."
        " Bumped already since v1.0.0, left as they are: alpha v1.1.0, delta v0.2.0 (new)."
    )
    for quiet in ("not bumped", "issue(s) found", "Checking workspace", "Summary:", "✓", "!"):
        assert quiet not in out, quiet
    assert {path: (repo / path).read_text() for path in files} == before
    # the cut's own version for the gateway and its mirrors: a candidate is allowed here, and only here; the gateway
    # is set to it whatever its conventional commits say (the fixture's are breaking: the checker alone says major)
    code, out = run(mod, repo, mode="plan", tag="v1.0.0", override="1.1.0-rc.1")
    assert code == 0
    assert "the gateway and its mirrors to 1.1.0-rc.1. Nothing is changed here" in out
    assert "  set smg v1.0.0 → v1.1.0-rc.1 (model_gateway/Cargo.toml)" in out
    assert "major smg" not in out
    assert "  sync chart v1.0.0 → v1.1.0-rc.1 (chart/Chart.yaml)" in out
    assert "  patch beta v1.0.0 → v1.0.1 (crates/beta/Cargo.toml)" in out
    assert "9 component(s) and mirror(s) move" in out
    with pytest.raises(mod.Fatal, match="X.Y.Z format"):
        run(mod, repo, override="1.1.0-rc.1")
    with pytest.raises(mod.Fatal, match="X.Y.Z or X.Y.Z-rc.N format"):
        run(mod, repo, mode="plan", override="1.1.0-rc1")
    assert {path: (repo / path).read_text() for path in files} == before
    # once the tree is consistent there is nothing to plan, still exit 0
    assert run(mod, repo, mode="fix")[0] == 0
    code, out = run(mod, repo, mode="plan", tag="v1.0.0")
    assert code == 0
    assert out.startswith(
        "Nothing to bump against v1.0.0: every crate and package changed since it is bumped already ("
    )
    assert "alpha v1.1.0" in out and "beta v1.0.1" in out and "smg v2.0.0" in out
    # a gateway bumped already (2.0.0 against v1.0.0) is still set to the cut's version, with its mirrors: the cut
    # writes that version unconditionally, so the plan never lists the gateway as left alone when it is given one
    code, out = run(mod, repo, mode="plan", tag="v1.0.0", override="2.1.0-rc.1")
    assert code == 0
    assert "  set smg v2.0.0 → v2.1.0-rc.1 (model_gateway/Cargo.toml)" in out
    assert "  sync chart v2.0.0 → v2.1.0-rc.1 (chart/Chart.yaml)" in out
    assert "smg v2.0.0" not in out.split("Bumped already")[-1]
    assert "6 component(s) and mirror(s) move" in out


def test_the_plan_reads_the_candidate_from_mains_development_version(mod, repo):
    """Between cuts main reads the next development version (1.1.0-dev once release/1.0 is cut): without
    VERSION_OVERRIDE the plan takes its first candidate as what the cut writes, and says where it read it."""
    assert mod.first_candidate("1.15.0-dev") == "1.15.0-rc.1"
    assert mod.first_candidate("1.15.0") is None and mod.first_candidate("1.15.0-rc.1") is None
    put(repo, "model_gateway/Cargo.toml", manifest("smg", "1.1.0-dev"))
    for path, text in (
        ("bindings/Cargo.toml", manifest("smg-binding", "1.1.0-dev")),
        ("bindings/pyproject.toml", '[project]\nname = "smg"\nversion = "1.1.0-dev"\n'),
        ("bindings/smg/version.py", '__version__ = "1.1.0-dev"\n'),
        (
            "chart/Chart.yaml",
            'apiVersion: v2\nname: smg\nversion: 1.1.0-dev\nappVersion: "1.1.0-dev"\n',
        ),
        (
            "wf.yml",
            "run-name: smg=${{ env.SMG_RELEASE_TAG }}\nenv:\n  SMG_RELEASE_TAG: v1.1.0-dev\n",
        ),
    ):
        put(repo, path, text)
    code, out = run(mod, repo, mode="plan", tag="v1.0.0")
    assert code == 0
    assert (
        "the gateway and its mirrors to 1.1.0-rc.1 (the first candidate of main's development version"
        " 1.1.0-dev; VERSION_OVERRIDE names another). Nothing is changed here" in out
    )
    assert "  set smg v1.1.0-dev → v1.1.0-rc.1 (model_gateway/Cargo.toml)" in out
    assert "  sync chart v1.1.0-dev → v1.1.0-rc.1 (chart/Chart.yaml)" in out
    assert "major smg" not in out and "smg v1.1.0-dev" not in out.split("Bumped already")[-1]
    # a version given still wins, and the plan does not say it was read from main
    code, out = run(mod, repo, mode="plan", tag="v1.0.0", override="1.2.0-rc.1")
    assert code == 0
    assert "the gateway and its mirrors to 1.2.0-rc.1. Nothing is changed here" in out
    assert "  set smg v1.1.0-dev → v1.2.0-rc.1 (model_gateway/Cargo.toml)" in out
    assert "development version" not in out
    # the check reads a development version as consistent: no release tag carries it, the mirrors carry the string
    code, out = run(mod, repo, mode="check", tag="v1.0.0")
    assert code == 1, "the fixture's other crates are still unbumped"
    assert "✓ smg (model_gateway/) — v1.0.0 → v1.1.0-dev" in out
    for mirror in ("binding", "pyproject", "version.py", "chart", "workflow"):
        assert f"✓ {mirror} (" in out, mirror
    assert "expected v1.1" not in out, "no mirror disagrees with the development version"


def test_the_plan_lists_a_gateway_already_at_the_cuts_version_among_the_bumped(mod, repo):
    """After a local ``make bump-version VERSION=<cut>`` the gateway carries the cut's version: the plan prints no
    ``set`` line for it and names it among the components bumped already, in both closing lines."""
    put(repo, "model_gateway/Cargo.toml", manifest("smg", "1.1.0-rc.1"))
    code, out = run(mod, repo, mode="plan", tag="v1.0.0", override="1.1.0-rc.1")
    assert code == 0
    assert "set smg" not in out and "major smg" not in out
    assert "  sync chart v1.0.0 → v1.1.0-rc.1 (chart/Chart.yaml)" in out
    assert out.rstrip().endswith(
        "8 component(s) and mirror(s) move (a crate's workspace pin follows it)."
        " Bumped already since v1.0.0, left as they are: smg v1.1.0-rc.1, alpha v1.1.0, delta v0.2.0 (new)."
    )
    # the whole tree at the cut's version (the crates bumped, the gateway and its mirrors set): nothing to bump,
    # the gateway named among the bumped
    assert run(mod, repo, mode="fix")[0] == 0
    put(repo, "model_gateway/Cargo.toml", manifest("smg", "2.1.0-rc.1"))
    put(repo, "bindings/Cargo.toml", manifest("smg-binding", "2.1.0-rc.1"))
    put(repo, "bindings/pyproject.toml", '[project]\nname = "smg"\nversion = "2.1.0-rc.1"\n')
    put(repo, "bindings/smg/version.py", '__version__ = "2.1.0-rc.1"\n')
    put(
        repo,
        "chart/Chart.yaml",
        'apiVersion: v2\nname: smg\nversion: 2.1.0-rc.1\nappVersion: "2.1.0-rc.1"\n',
    )
    put(
        repo,
        "wf.yml",
        "run-name: smg=${{ env.SMG_RELEASE_TAG }}\nenv:\n  SMG_RELEASE_TAG: v2.1.0-rc.1\n",
    )
    code, out = run(mod, repo, mode="plan", tag="v1.0.0", override="2.1.0-rc.1")
    assert code == 0
    assert out.rstrip() == (
        "Nothing to bump against v1.0.0: every crate and package changed since it is bumped already"
        " (smg v2.1.0-rc.1, alpha v1.1.0, beta v1.0.1, delta v0.2.0 (new), pkg v0.2.0); the mirrors agree."
    )


def test_a_candidate_steps_a_carried_dependency_as_its_line_does(mod, repo):
    """The gateway at a candidate, a dependency it carries in its public API crossing its caret: the
    dependency rule steps the candidate as a final of its line (major from 1.0 on) instead of refusing
    the suffix, so a plan to the next candidate (the version the cut writes) completes."""
    assert (
        mod.breaking_level("1.1.0-rc.1") == "major" and mod.breaking_level("0.4.0-rc.2") == "minor"
    )
    put(
        repo,
        "model_gateway/Cargo.toml",
        manifest("smg", "1.1.0-rc.1") + "\n[dependencies]\nalpha = { workspace = true }\n",
    )
    put(repo, "model_gateway/src/main.rs", "pub fn uses(_x: alpha::Thing) {}\nfn main() {}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore: the first candidate")
    git(repo, "tag", "v1.1.0-rc.1")
    put(repo, "crates/alpha/src/lib.rs", "pub struct Thing;\npub struct More;\n")
    put(repo, "crates/alpha/Cargo.toml", manifest("alpha", "2.0.0"))
    root = (
        (repo / "Cargo.toml")
        .read_text()
        .replace('alpha = { version = "1.1.0"', 'alpha = { version = "2.0.0"')
    )
    put(repo, "Cargo.toml", root)
    put(
        repo,
        "model_gateway/src/main.rs",
        "pub fn uses(_x: alpha::Thing) {}\nfn main() {\n    println!();\n}\n",
    )
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "feat(alpha)!: more")
    code, out = run(mod, repo, mode="plan", tag="v1.1.0-rc.1", override="1.1.0-rc.2")
    assert code == 0, out
    assert "  set smg v1.1.0-rc.1 → v1.1.0-rc.2 (model_gateway/Cargo.toml)" in out


def test_the_plan_compares_against_the_highest_final_tag_by_default(mod, repo):
    put(repo, "crates/beta/src/lib.rs", "// beta 3\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore: a candidate", date="2026-06-01T00:00:00Z")
    git(
        repo, "tag", "v1.1.0-rc.1"
    )  # the newest tag by date, a candidate: not what a cut compares against
    code, out = run(mod, repo, mode="plan")
    assert code == 0 and "against v1.0.0" in out
    assert "against tag: v1.1.0-rc.1" in run(mod, repo)[1], (
        "--check keeps the newest tag as its default"
    )
    git(
        repo, "tag", "v1.0.9", "v1.0.0"
    )  # a patch of an older line, lower than v1.1.0-rc.1 by date and by value
    assert "against v1.0.9" in run(mod, repo, mode="plan")[1]


def test_the_override_applies_to_the_gateway_only(mod, repo):
    code, out = run(mod, repo, mode="prompt", override="3.5.0")
    assert "Version override: 3.5.0" in out
    assert "  major smg v1.0.0 → v3.5.0 (model_gateway/Cargo.toml)" in out
    assert "  patch beta v1.0.0 → v1.0.1 (crates/beta/Cargo.toml)" in out
    assert "  ! chart (chart/Chart.yaml) — v1.0.0, expected v3.5.0" in out


def test_a_bad_tag_or_override_is_refused(mod, repo):
    with pytest.raises(mod.Fatal, match="does not exist"):
        run(mod, repo, tag="v9.9.9")
    with pytest.raises(mod.Fatal, match="X.Y.Z"):
        run(mod, repo, override="3.5")


def test_the_newest_tag_is_the_default(mod, repo):
    put(repo, "crates/beta/src/lib.rs", "// beta 3\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore: tagged state", date="2026-06-01T00:00:00Z")
    git(repo, "tag", "v1.1.0")
    code, out = run(mod, repo)
    assert "against tag: v1.1.0" in out
    assert (
        "Summary: 0 crate(s) with changes, 6 unchanged; 0 Python package(s) with changes, 2 unchanged"
        in out
    )


# --- the versions release tags carry ----------------------------------------------


def test_version_keys_order_candidates_below_their_finals(mod):
    versions = ("1.9.0", "1.10.0-rc.1", "1.10.0-rc.2", "1.10.0", "1.10.1")
    keys = [mod.version_key(v) for v in versions]
    assert keys == sorted(keys)
    assert mod.version_key("1.2") is None and mod.version_key("v1.2.3") is None


def test_texts_at_reads_every_ref_and_path_in_one_call(mod, repo):
    wanted = [
        ("v1.0.0", "crates/alpha/Cargo.toml"),
        ("v1.0.0", "crates/delta/Cargo.toml"),  # not at the tag
        ("HEAD", "crates/delta/Cargo.toml"),
    ]
    texts = mod.Repo(repo).texts_at(wanted)
    assert set(texts) == {wanted[0], wanted[2]}
    assert mod.read_version("cargo", texts[wanted[0]], "") == "1.0.0"
    assert mod.read_version("cargo", texts[wanted[2]], "") == "0.2.0"


def side_line(repo):
    """Another release line's tag, off v1.0.0: beta patched to 1.0.1 there, alpha at the 1.1.0
    main gave it (with v1.0.0's code), gamma at the 1.0.1 main gave it with the very code main
    carries (the same fix picked), and a tag of another shape that published nothing."""
    put(repo, "crates/gamma/src/lib.rs", "// gamma fixed\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "fix(gamma): real")
    git(repo, "switch", "-q", "-c", "release/1.0", "v1.0.0")
    put(repo, "crates/beta/src/lib.rs", "// beta patched on the line\n")
    put(repo, "crates/beta/Cargo.toml", manifest("beta", "1.0.1"))
    put(repo, "crates/alpha/Cargo.toml", manifest("alpha", "1.1.0"))
    put(repo, "crates/gamma/src/lib.rs", "// gamma fixed\n")
    put(repo, "crates/gamma/Cargo.toml", manifest("gamma", "1.0.1"))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore(release): bump versions for v1.0.9")
    git(repo, "tag", "v1.0.9")
    put(repo, "crates/alpha/Cargo.toml", manifest("alpha", "1.2.0"))  # never published
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore: a trial tag")
    git(repo, "tag", "v1.0.9-qa")
    git(repo, "switch", "-q", "main")


def test_a_version_any_release_tag_carries_is_not_a_bump(mod, repo):
    """Two release lines share the crate versions and a registry takes a version once. Against
    v1.0.0: beta, unbumped there, is proposed 1.0.2, past the 1.0.1 the other line's tag carries;
    alpha, raised to 1.1.0 since v1.0.0 but at the version that tag carries with other code,
    reads unbumped too and its minor bump lands on 1.2.0 (the 1.2.0 of a tag of another shape
    counts for nothing); gamma, changed since v1.0.0 but at the version that tag carries with
    this very code, needs no bump, and its workspace pin, still at 1.0.0, is the one thing it
    needs (the comparison tag's path reads the pin of every changed crate; this path must too).
    Against the other line's tag, beta's 1.0.0 sits below its 1.0.1, a difference the equality
    rule read as a bump: it is v1.0.0's version, so unbumped."""
    side_line(repo)
    assert mod.Repo(repo).release_tags() == ["v1.0.0", "v1.0.9"]
    code, out = run(mod, repo, tag="v1.0.0")
    assert code == 1
    assert (
        "  ! beta (crates/beta/) — 1 file(s) changed but version not bumped (v1.0.0) [patch]" in out
    )
    assert (
        "  ! alpha (crates/alpha/) — 1 file(s) changed but version not bumped (v1.1.0, v1.0.9's) [minor]"
        in out
    )
    assert "gamma (crates/gamma/) — v1.0.1 is v1.0.9's, with this code" in out
    assert "    ✗ workspace Cargo.toml has gamma v1.0.0, expected v1.0.1" in out
    assert "not bumped (v1.0.1" not in out, "the tag's copy of gamma is this very code: no bump"
    assert "Summary: 5 crate(s) with changes, 1 unchanged" in out, (
        "gamma's pin counts it as changed"
    )
    code, out = run(mod, repo, tag="v1.0.9")
    assert (
        "  ! beta (crates/beta/) — 1 file(s) changed but version not bumped (v1.0.0, v1.0.0's) [patch]"
        in out
    )
    code, out = run(mod, repo, tag="v1.0.0", mode="prompt", answer="n")
    assert "  patch beta v1.0.0 → v1.0.2 (crates/beta/Cargo.toml; v1.0.1 is v1.0.9's)" in out
    assert "       sync workspace Cargo.toml beta → v1.0.2" in out
    assert "  minor alpha v1.1.0 → v1.2.0 (crates/alpha/Cargo.toml)" in out
    assert "  sync workspace Cargo.toml gamma v1.0.0 → v1.0.1" in out
    code, out = run(mod, repo, tag="v1.0.0", mode="fix")
    assert code == 0, out
    assert mod.read_version("cargo", (repo / "crates/beta/Cargo.toml").read_text(), "") == "1.0.2"
    assert mod.read_version("cargo", (repo / "crates/alpha/Cargo.toml").read_text(), "") == "1.2.0"
    root = (repo / "Cargo.toml").read_text()
    assert mod.workspace_dep_version(root, "beta") == "1.0.2"
    assert mod.workspace_dep_version(root, "alpha") == "1.2.0"
    assert mod.workspace_dep_version(root, "gamma") == "1.0.1"
    code, out = run(mod, repo, tag="v1.0.0")
    assert code == 0, out
    assert "All versions consistent." in out


def test_a_component_whose_files_went_is_named_loudly(mod, repo):
    """A crate deleted since the tag but still in the table: its files read as changed and its
    version file is gone; the check says which entry to drop rather than printing a green line."""
    git(repo, "rm", "-q", "-r", "crates/beta")
    git(repo, "commit", "-q", "-m", "refactor: beta goes")
    with pytest.raises(mod.Fatal, match="crates/beta/Cargo.toml is gone: drop beta from the table"):
        run(mod, repo, tag="v1.0.0")


# --- files a component ships from outside its directory -----------------------


@pytest.fixture
def licensed_repo(repo):
    root = (repo / "Cargo.toml").read_text() + '\n[workspace.package]\nlicense-file = "COPYING"\n'
    put(repo, "Cargo.toml", root)
    put(
        repo,
        "crates/beta/Cargo.toml",
        manifest("beta", "1.0.0") + "license-file.workspace = true\n",
    )
    put(repo, "legal/terms.txt", "original terms\n")
    put(repo, "legal/other.txt", "different terms\n")
    (repo / "COPYING").symlink_to("legal/terms.txt")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore: beta inherits the workspace license")
    git(repo, "tag", "v1.2.0")
    return repo


@pytest.mark.parametrize("path", ["missing", "legal"])
def test_a_workspace_license_must_resolve_to_a_regular_file_at_head(mod, licensed_repo, path):
    repo = licensed_repo
    root = (repo / "Cargo.toml").read_text()
    put(repo, "Cargo.toml", root.replace("COPYING", path))
    git(repo, "commit", "-qam", "chore: point at an invalid license")
    # An uncommitted file cannot repair the release at HEAD.
    if path == "missing":
        put(repo, path, "untracked terms\n")
    with pytest.raises(mod.Fatal, match=rf"{path}.*regular file"):
        mod.component_paths(mod.Repo(repo), mod.crate("beta", "crates/beta"))


def test_a_failed_manifest_read_cannot_change_the_workspace_license(mod, licensed_repo, tmp_path):
    tree = mod.Repo(licensed_repo)
    beta = mod.crate("beta", "crates/beta")
    shim = tmp_path / "git"
    shim.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = show ] && [ "$2" = v1.2.0:Cargo.toml ]; then exit 128; fi\n'
        'exec /usr/bin/git "$@"\n'
    )
    shim.chmod(0o755)
    tree.env["PATH"] = f"{tmp_path}:{tree.env['PATH']}"
    with pytest.raises(mod.Fatal, match="v1.2.0:Cargo.toml"):
        mod.files_changed(tree, "v1.2.0", beta)
    shim.unlink()
    assert mod.files_changed(tree, "v1.2.0", beta) == 0
    assert tree.workspace_license_file("v1.0.0") is None
    assert tree.show("v1.2.0", "missing.toml") is None


@pytest.mark.parametrize("change,level", [("contents", "patch"), ("path", "minor")])
def test_a_license_only_change_moves_the_crates_that_inherit_it(mod, licensed_repo, change, level):
    repo = licensed_repo
    root = (repo / "Cargo.toml").read_text()
    if change == "contents":
        put(repo, "legal/terms.txt", "updated terms\n")
        git(repo, "commit", "-qam", "fix(license): update the shared terms")
    else:
        root = root.replace("COPYING", "legal/other.txt")
        put(repo, "Cargo.toml", root)
        git(repo, "commit", "-qam", "feat(license): switch to another license file")
        git(repo, "config", "core.bigFileThreshold", "64")
    put(repo, "Cargo.toml", root + "# unrelated workspace edit\n")
    git(repo, "commit", "-qam", "feat(other)!: change another component")
    tree = mod.Repo(repo)
    beta = mod.crate("beta", "crates/beta")
    verdict = mod.check(tree, "v1.2.0", beta, root, {})
    assert verdict.files_changed == 1
    assert verdict.unbumped and verdict.level == level
    assert mod.files_changed(tree, "v1.2.0", mod.crate("alpha", "crates/alpha")) == 0


def test_what_a_components_symlinks_point_at_is_its_content(mod, tmp_path):
    """A package that ships another directory's files through a link (the proto package ships
    the .proto files that way) ships their changes: they count as the package's, with the
    level of the commits that made them. A link that points at a link, a target directory
    holding one, or a link whose path runs through a directory link is followed to the end of
    the chain; a directory link crossed on the way counts, what lies behind it beyond the path
    does not, and a directory reached through crossed links is read for the links it holds; a
    link crossed twice on one path is no loop, a loop ends at the hop limit. A link into the
    package itself or out of the repository adds nothing."""
    import os

    root = tmp_path / "linked"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    put(root, "Cargo.toml", root_manifest({}))
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    put(root, "pkg/pyproject.toml", '[project]\nname = "pkg"\nversion = "0.1.0"\n')
    put(root, "pkg/pkg.py", "x = 1\n")
    put(root, "shared/schema.proto", 'syntax = "proto3";\n')
    put(root, "LICENSE", "license\n")
    os.symlink("../shared", root / "pkg" / "schema")
    os.symlink("pkg.py", root / "pkg" / "alias.py")
    os.symlink("../../elsewhere", root / "pkg" / "outside")
    os.symlink("/etc/hostname", root / "pkg" / "absolute")
    put(root, "real/x", "x\n")
    put(root, "real/y", "y\n")
    put(root, "real/w", "w\n")  # in the linked directory, shipped by nothing
    os.symlink("../real/x", root / "shared" / "chain")  # a link inside the target directory
    os.symlink("real", root / "hop")  # a directory link ...
    os.symlink("../hop/y", root / "pkg" / "p")  # ... with a path that runs through it
    os.symlink("../hop/y", root / "real" / "z")  # a link that crosses the directory link again
    os.symlink("../hop/z", root / "pkg" / "q")  # ... reached through it twice
    os.symlink("loop_b", root / "loop_a")
    os.symlink("loop_a", root / "loop_b")
    os.symlink("../loop_a", root / "pkg" / "l")  # a genuine loop
    put(root, "real2/a", "a\n")
    put(root, "real3/f", "f\n")
    put(root, "real3/g", "g\n")  # shipped by nothing
    os.symlink("real2", root / "hop2")
    os.symlink("../hop2", root / "pkg" / "through")  # a link to a link to a directory ...
    os.symlink("../real3/f", root / "real2" / "inner")  # ... that holds a link
    put(
        root, "shared/pyproject.toml", '[project]\nname = "shared"\nversion = "9.9.9"\n'
    )  # same name, content
    put(root, "real/x ", "sp\n")  # a target with whitespace at its end, read as written
    os.symlink("../real/x ", root / "pkg" / "sp")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore: initial")
    git(root, "tag", "v1.0.0")
    repo = mod.Repo(root)
    assert repo.resolve_path("pkg/../hop/y") == ("real/y", ["hop"])
    assert repo.resolve_path("pkg/../hop/z") == ("real/y", ["hop", "real/z", "hop"])
    assert repo.resolve_path("pkg/../hop2") == ("real2", ["hop2"])
    assert repo.resolve_path("pkg/../../elsewhere") == (None, [])
    looped, crossed = repo.resolve_path("pkg/../loop_a")
    assert looped is None and len(crossed) == 40 and set(crossed) == {"loop_a", "loop_b"}
    chain = [
        "loop_a",
        "loop_b",
        "hop",
        "real/y",
        "real/z",
        "shared",
        "real/x ",
        "hop2",
        "real2",
        "real/x",
        "real3/f",
    ]
    assert repo.symlink_targets("pkg") == chain
    assert repo.symlink_targets("pkg/") == chain
    assert mod.component_paths(repo, mod.package("pkg", "pkg", "pkg/pyproject.toml")) == [
        "pkg/",
        *chain,
    ]
    assert repo.symlink_targets("model_gateway") == []

    crates = (mod.crate("smg", "model_gateway"),)
    packages = (mod.package("pkg", "pkg", "pkg/pyproject.toml"),)
    stream = io.StringIO()
    assert (
        mod.run(
            root,
            "v1.0.0",
            "check",
            None,
            mod.Out(stream),
            crates=crates,
            packages=packages,
            mirrors=(),
        )
        == 0
    )
    assert "pkg" not in stream.getvalue(), "nothing changed since the tag"

    put(root, "shared/schema.proto", 'syntax = "proto3";\nmessage M {}\n')
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(shared): a message")
    stream = io.StringIO()
    code = mod.run(
        root, "v1.0.0", "check", None, mod.Out(stream), crates=crates, packages=packages, mirrors=()
    )
    out = stream.getvalue()
    assert code == 1
    assert "  ! pkg (pkg/) — 1 file(s) changed but version not bumped (v0.1.0) [minor]" in out
    assert "1 Python package(s) with changes, 0 unchanged" in out

    # a change at the end of a chain of links is the package's as much as a direct target's
    put(root, "real/x", "x2\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(real): x")
    stream = io.StringIO()
    code = mod.run(
        root, "v1.0.0", "check", None, mod.Out(stream), crates=crates, packages=packages, mirrors=()
    )
    out = stream.getvalue()
    assert code == 1
    assert "  ! pkg (pkg/) — 2 file(s) changed but version not bumped (v0.1.0) [minor]" in out

    # and so is a change behind a link whose path runs through a directory link
    put(root, "real/y", "y2\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(real): y")
    stream = io.StringIO()
    mod.run(
        root, "v1.0.0", "check", None, mod.Out(stream), crates=crates, packages=packages, mirrors=()
    )
    assert "  ! pkg (pkg/) — 3 file(s) changed but version not bumped (v0.1.0) [minor]" in (
        stream.getvalue()
    )

    # but not a change elsewhere in the directory behind that link: the package ships one file of it
    put(root, "real/w", "w2\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(real): w")
    stream = io.StringIO()
    mod.run(
        root, "v1.0.0", "check", None, mod.Out(stream), crates=crates, packages=packages, mirrors=()
    )
    assert "  ! pkg (pkg/) — 3 file(s) changed but version not bumped (v0.1.0) [minor]" in (
        stream.getvalue()
    )

    # a manifest of the version file's name in the linked directory is content, not the version file
    put(root, "shared/pyproject.toml", '[project]\nname = "shared"\nversion = "9.9.10"\n')
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(shared): the manifest")
    stream = io.StringIO()
    mod.run(
        root, "v1.0.0", "check", None, mod.Out(stream), crates=crates, packages=packages, mirrors=()
    )
    assert "  ! pkg (pkg/) — 4 file(s) changed but version not bumped (v0.1.0) [minor]" in (
        stream.getvalue()
    )

    # a target with whitespace at its end is the file of that name, not its trimmed neighbour
    put(root, "real/x ", "sp2\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix(real): the spaced file")
    stream = io.StringIO()
    mod.run(
        root, "v1.0.0", "check", None, mod.Out(stream), crates=crates, packages=packages, mirrors=()
    )
    assert "  ! pkg (pkg/) — 5 file(s) changed but version not bumped (v0.1.0) [minor]" in (
        stream.getvalue()
    )


def test_a_change_of_a_crates_wire_files_steps_it_past_its_own_caret(mod, tmp_path):
    """A dependent builds the messages a crate's wire files declare, so a field more breaks the
    dependent's published copy, which a patch of the crate would reach: whatever the commits
    ask, the crate steps past its own caret (a 0.x crate at minor), and its dependent follows by
    the dependency rule. A bump by hand that stays inside the tagged version's caret is an
    issue, and the fix steps past it. A crate that declares no wire files keeps the step its
    commits ask, whatever its layout."""
    root = tmp_path / "wire"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    pins = {"wire": "0.1.0", "plain": "0.1.0", "user": "0.3.0"}
    put(root, "Cargo.toml", root_manifest(pins))
    for name in ("wire", "plain"):
        put(root, f"crates/{name}/Cargo.toml", manifest(name, "0.1.0"))
        put(root, f"crates/{name}/src/lib.rs", f"// {name}\n")
        put(root, f"crates/{name}/proto/common.proto", "message A { int32 a = 1; }\n")
    uses = "\n[dependencies]\nwire = { workspace = true }\n"
    put(root, "crates/user/Cargo.toml", manifest("user", "0.3.0") + uses)
    put(root, "crates/user/src/lib.rs", "fn build() {}\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore: initial")
    git(root, "tag", "v1.0.0")
    for name in ("wire", "plain"):
        put(root, f"crates/{name}/proto/common.proto", "message A { int32 a = 1; int32 b = 2; }\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fix: a field more")

    crates = (
        mod.crate("smg", "model_gateway"),
        mod.crate("wire", "crates/wire", "wire", wire=("crates/wire/proto/",)),
        mod.crate("plain", "crates/plain", "plain"),
        mod.crate("user", "crates/user", "user"),
    )

    def check(mode="check"):
        stream = io.StringIO()
        code = mod.run(
            root, "v1.0.0", mode, None, mod.Out(stream), crates=crates, packages=(), mirrors=()
        )
        return code, stream.getvalue()

    code, out = check()
    assert code == 1
    unbumped = "1 file(s) changed but version not bumped (v0.1.0)"
    assert (
        f"  ! wire (crates/wire/) — {unbumped} [minor]\n"
        "    ! and its wire files changed: the step leaves ^0.1.0\n"
    ) in out
    assert f"  ! plain (crates/plain/) — {unbumped} [patch]\n" in out
    assert "plain (crates/plain/) — " + unbumped + " [patch]\n    ! and its wire" not in out
    assert (
        "  ! user (crates/user/) — unchanged, but its published requirement wire ^0.1.0 does not"
        " accept v0.2.0 [patch]"
    ) in out

    # A patch written by hand: the tagged version's caret accepts it, so does a published copy.
    put(root, "crates/wire/Cargo.toml", manifest("wire", "0.1.1"))
    pins["wire"] = "0.1.1"
    put(root, "Cargo.toml", root_manifest(pins))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore(wire): 0.1.1")
    code, out = check()
    assert code == 1
    assert (
        "  ! wire (crates/wire/) — 1 file(s) changed, its wire files among them, but v0.1.1 is"
        " inside ^0.1.0 [minor]"
    ) in out

    code, out = check("fix")
    assert "minor wire v0.1.1 → v0.2.0 (crates/wire/Cargo.toml)" in out
    assert 'version = "0.2.0"' in (root / "crates/wire/Cargo.toml").read_text()
    assert 'wire = { version = "0.2.0", path = "crates/wire" }' in (root / "Cargo.toml").read_text()
    code, out = check()
    assert code == 0, out
    assert "  ✓ wire (crates/wire/) — v0.1.0 → v0.2.0 (1 file(s) changed)" in out


def test_a_crates_wire_files_are_read_against_every_published_copy_a_version_reaches(mod, tmp_path):
    """Another release line can publish a later version of a crate with wire files of its own.
    A tree that carries that version with other wire files is compared with that line's tag, not
    with the comparison tag: the step leaves the carried version's caret. A version written by
    hand inside the caret of a version any line published, with other wire files, is an issue,
    with or without another file changed beside the version."""
    root = tmp_path / "lines"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    pins = {"wire": "0.1.0"}

    def write(version, proto, subject):
        pins["wire"] = version
        put(root, "Cargo.toml", root_manifest(pins))
        put(root, "crates/wire/Cargo.toml", manifest("wire", version))
        put(root, "crates/wire/proto/common.proto", proto)
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", subject)

    put(root, "crates/wire/src/lib.rs", "// wire\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    write("0.1.0", "message A { int32 a = 1; }\n", "chore: initial")
    git(root, "tag", "v1.0.0")
    # Another line publishes 0.2.0 with a field more.
    git(root, "checkout", "-q", "-b", "line")
    write("0.2.0", "message A { int32 a = 1; int32 b = 2; }\n", "feat(wire): a field more")
    git(root, "tag", "v1.1.0")
    # Main takes the line's version and not its field: its wire files are the comparison tag's.
    git(root, "checkout", "-q", "main")
    write("0.2.0", "message A { int32 a = 1; }\n", "chore(wire): 0.2.0")

    crates = (
        mod.crate("smg", "model_gateway"),
        mod.crate("wire", "crates/wire", "wire", wire=("crates/wire/proto/",)),
    )

    def check(mode="check"):
        stream = io.StringIO()
        code = mod.run(
            root, "v1.0.0", mode, None, mod.Out(stream), crates=crates, packages=(), mirrors=()
        )
        return code, stream.getvalue()

    code, out = check()
    assert code == 1
    assert (
        "  ! wire (crates/wire/) — 1 file(s) changed but version not bumped (v0.2.0, v1.1.0's)"
        " [minor]\n"
        "    ! and its wire files changed: the step leaves ^0.2.0\n"
    ) in out

    # A patch written by hand over the comparison tag's own files: nothing but the version
    # differs from v1.0.0, and ^0.2.0 accepts it over other wire files than v1.1.0 published.
    write("0.2.1", "message A { int32 a = 1; }\n", "chore(wire): 0.2.1 alone")
    code, out = check()
    assert code == 1, out
    assert (
        "  ! wire (crates/wire/) — 1 file(s) changed, its wire files among them, but v0.2.1 is"
        " inside ^0.2.0 [minor]"
    ) in out

    # A patch written by hand, with a field of its own: ^0.1.0 refuses it and ^0.2.0 accepts it.
    write("0.2.1", "message A { int32 a = 1; int32 c = 3; }\n", "chore(wire): 0.2.1")
    code, out = check()
    assert code == 1
    assert (
        "  ! wire (crates/wire/) — 1 file(s) changed, its wire files among them, but v0.2.1 is"
        " inside ^0.2.0 [minor]"
    ) in out

    code, out = check("fix")
    assert "minor wire v0.2.1 → v0.3.0 (crates/wire/Cargo.toml)" in out
    code, out = check()
    assert code == 0, out


def test_a_renamed_wire_file_does_not_hide_an_older_lines_copy(mod, tmp_path):
    """A version written by hand alone is read against the copies other lines published, and the
    comparison tag's own copy is no candidate there. With its version the newest one a caret
    accepts, a wire file renamed with nothing else changed would otherwise answer for an older
    line's copy whose wire files really differ."""
    root = tmp_path / "renamed"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    one, two = "message A { int32 a = 1; }\n", "message A { int32 a = 1; int32 b = 2; }\n"

    def write(version, proto, subject):
        put(root, "Cargo.toml", root_manifest({"wire": version}))
        put(root, "crates/wire/Cargo.toml", manifest("wire", version))
        put(root, "crates/wire/proto/common.proto", proto)
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", subject)

    def check(mode="check"):
        crates = (
            mod.crate("smg", "model_gateway"),
            mod.crate("wire", "crates/wire", "wire", wire=("crates/wire/proto/",)),
        )
        stream = io.StringIO()
        code = mod.run(
            root, "v1.0.0", mode, None, mod.Out(stream), crates=crates, packages=(), mirrors=()
        )
        return code, stream.getvalue()

    put(root, "crates/wire/src/lib.rs", "// wire\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    write("0.2.0", one, "chore: initial")
    git(root, "tag", "v0.9.0")
    # An older line publishes 0.2.1 with a field more.
    git(root, "checkout", "-q", "-b", "line")
    write("0.2.1", two, "feat(wire): a field more")
    git(root, "tag", "v0.9.1")
    # Main publishes 0.2.2 without it, then writes 0.2.3 by hand over those very files.
    git(root, "checkout", "-q", "main")
    write("0.2.2", one, "chore(wire): 0.2.2")
    git(root, "tag", "v1.0.0")
    write("0.2.3", one, "chore(wire): 0.2.3 alone")

    code, out = check()
    assert code == 1, out
    assert "but v0.2.3 is inside ^0.2.1 [minor]" in out

    # The wire file renamed and nothing else: ^0.2.1 still accepts 0.2.3 without the field.
    git(root, "mv", "crates/wire/proto/common.proto", "crates/wire/proto/renamed.proto")
    git(root, "commit", "-q", "-m", "chore(wire): a file renamed")
    code, out = check()
    assert code == 1, out
    assert "but v0.2.3 is inside ^0.2.1 [minor]" in out

    # A newer line publishes 0.2.4 differing only by that pure rename: back at 0.2.3 over v1.0.0's
    # files, ^0.2.3 overlaps 0.2.4 first, but 0.2.4 has zero non-rename file changes and must not
    # hide v0.9.1's incompatible 0.2.1.
    git(root, "checkout", "-q", "-b", "rename_line")
    put(root, "Cargo.toml", root_manifest({"wire": "0.2.4"}))
    put(root, "crates/wire/Cargo.toml", manifest("wire", "0.2.4"))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore(wire): 0.2.4 with renamed proto")
    git(root, "tag", "v1.1.0")
    git(root, "checkout", "-q", "main")
    git(root, "mv", "crates/wire/proto/renamed.proto", "crates/wire/proto/common.proto")
    git(root, "commit", "-q", "-m", "chore(wire): restore common.proto")
    code, out = check()
    assert code == 1, out
    assert "but v0.2.3 is inside ^0.2.1 [minor]" in out
    code, out = check("fix")
    assert code == 0, out
    assert mod.read_version("cargo", (root / "crates/wire/Cargo.toml").read_text(), "") == "0.3.0"
    code, out = check()
    assert code == 0, out
    assert "All versions consistent." in out


def test_breaking_commits_step_by_breaking_level(mod, tmp_path):
    """A breaking commit (! or BREAKING CHANGE) steps a component by breaking_level(version):
    0.y.z at minor, 0.0.z at patch (or minor for a breaking feat), 1.x at major. A crate below
    1.0 reaches 1.0.0 only when bumped there by hand, and dependents carrying a 0.x crate still
    move when its step leaves their published caret."""
    root = tmp_path / "breaking"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    pins = {
        "zy_bang": "0.1.0",
        "zy_footer": "0.1.0",
        "zz_bang": "0.0.3",
        "zz_footer": "0.0.3",
        "zz_feat": "0.0.3",
        "one_bang": "1.2.0",
        "one_footer": "1.2.0",
        "promoted": "0.1.0",
        "dep_y": "0.2.0",
        "dep_z": "0.0.5",
    }
    put(root, "Cargo.toml", root_manifest(pins))
    for name in (
        "zy_bang",
        "zy_footer",
        "zz_bang",
        "zz_footer",
        "zz_feat",
        "one_bang",
        "one_footer",
        "promoted",
    ):
        put(root, f"crates/{name}/Cargo.toml", manifest(name, pins[name]))
        put(root, f"crates/{name}/src/lib.rs", "pub struct Thing;\n")
    put(
        root,
        "crates/dep_y/Cargo.toml",
        manifest("dep_y", "0.2.0") + "\n[dependencies]\nzy_bang = { workspace = true }\n",
    )
    put(root, "crates/dep_y/src/lib.rs", "pub use zy_bang::Thing;\n")
    put(
        root,
        "crates/dep_z/Cargo.toml",
        manifest("dep_z", "0.0.5") + "\n[dependencies]\nzz_bang = { workspace = true }\n",
    )
    put(root, "crates/dep_z/src/lib.rs", "pub use zz_bang::Thing;\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    put(root, "zpkg/pyproject.toml", '[project]\nname = "zpkg"\nversion = "0.1.0"\n')
    put(root, "zpkg/pkg.py", "x = 1\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore: initial")
    git(root, "tag", "v1.0.0")

    changes = (
        ("crates/zy_bang/src/lib.rs", "feat(zy_bang)!: breaking api"),
        ("crates/zy_footer/src/lib.rs", "fix(zy_footer): drop field\n\nBREAKING CHANGE: removed"),
        ("crates/zz_bang/src/lib.rs", "fix(zz_bang)!: breaking api"),
        ("crates/zz_footer/src/lib.rs", "fix(zz_footer): drop field\n\nBREAKING CHANGE: removed"),
        ("crates/zz_feat/src/lib.rs", "feat(zz_feat)!: breaking feature"),
        ("crates/one_bang/src/lib.rs", "feat(one_bang)!: breaking api"),
        ("crates/one_footer/src/lib.rs", "fix(one_footer): drop field\n\nBREAKING CHANGE: removed"),
        ("zpkg/pkg.py", "feat(zpkg)!: breaking api"),
    )
    for path, message in changes:
        put(root, path, "pub struct Thing; // changed\n" if path.endswith(".rs") else "x = 2\n")
        git(root, "add", path)
        git(root, "commit", "-q", "-m", message)

    # Explicit choice to promote a 0.x crate to 1.0.0 is accepted.
    put(root, "crates/promoted/src/lib.rs", "pub struct Thing; // 1.0\n")
    put(root, "crates/promoted/Cargo.toml", manifest("promoted", "1.0.0"))
    pins["promoted"] = "1.0.0"
    put(root, "Cargo.toml", root_manifest(pins))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(promoted)!: stabilize 1.0")

    crates = (
        mod.crate("smg", "model_gateway"),
        *(mod.crate(name, f"crates/{name}", name) for name in pins),
    )
    packages = (mod.package("zpkg", "zpkg", "zpkg/pyproject.toml"),)

    def check(mode="check"):
        stream = io.StringIO()
        code = mod.run(
            root,
            "v1.0.0",
            mode,
            None,
            mod.Out(stream),
            crates=crates,
            packages=packages,
            mirrors=(),
        )
        return code, stream.getvalue()

    code, out = check()
    assert code == 1, out
    for name, version, level in (
        ("zy_bang", "0.1.0", "minor"),
        ("zy_footer", "0.1.0", "minor"),
        ("zz_bang", "0.0.3", "patch"),
        ("zz_footer", "0.0.3", "patch"),
        ("zz_feat", "0.0.3", "minor"),
        ("one_bang", "1.2.0", "major"),
        ("one_footer", "1.2.0", "major"),
    ):
        assert (
            f"  ! {name} (crates/{name}/) — 1 file(s) changed but version not bumped"
            f" (v{version}) [{level}]" in out
        ), out
    assert "  ! zpkg (zpkg/) — 1 file(s) changed but version not bumped (v0.1.0) [minor]" in out
    assert "  ✓ promoted (crates/promoted/) — v0.1.0 → v1.0.0 (1 file(s) changed)" in out
    assert (
        "  ! dep_y (crates/dep_y/) — unchanged, but its published requirement zy_bang ^0.1.0"
        " does not accept v0.2.0, carried in its public API [minor]" in out
    )
    assert (
        "  ! dep_z (crates/dep_z/) — unchanged, but its published requirement zz_bang ^0.0.3"
        " does not accept v0.0.4, carried in its public API [patch]" in out
    )

    code, out = check("plan")
    assert code == 0, out
    for line in (
        "  minor zy_bang v0.1.0 → v0.2.0 (crates/zy_bang/Cargo.toml)",
        "  minor zy_footer v0.1.0 → v0.2.0 (crates/zy_footer/Cargo.toml)",
        "  patch zz_bang v0.0.3 → v0.0.4 (crates/zz_bang/Cargo.toml)",
        "  patch zz_footer v0.0.3 → v0.0.4 (crates/zz_footer/Cargo.toml)",
        "  minor zz_feat v0.0.3 → v0.1.0 (crates/zz_feat/Cargo.toml)",
        "  major one_bang v1.2.0 → v2.0.0 (crates/one_bang/Cargo.toml)",
        "  major one_footer v1.2.0 → v2.0.0 (crates/one_footer/Cargo.toml)",
        "  minor dep_y v0.2.0 → v0.3.0 (crates/dep_y/Cargo.toml)",
        "  patch dep_z v0.0.5 → v0.0.6 (crates/dep_z/Cargo.toml)",
        "  minor zpkg v0.1.0 → v0.2.0 (zpkg/pyproject.toml)",
    ):
        assert line in out, out

    code, out = check("fix")
    assert code == 0, out
    root_toml = (root / "Cargo.toml").read_text()
    for name, expected in (
        ("zy_bang", "0.2.0"),
        ("zy_footer", "0.2.0"),
        ("zz_bang", "0.0.4"),
        ("zz_footer", "0.0.4"),
        ("zz_feat", "0.1.0"),
        ("one_bang", "2.0.0"),
        ("one_footer", "2.0.0"),
        ("promoted", "1.0.0"),
        ("dep_y", "0.3.0"),
        ("dep_z", "0.0.6"),
    ):
        assert (
            mod.read_version("cargo", (root / f"crates/{name}/Cargo.toml").read_text(), "")
            == expected
        ), name
        assert mod.workspace_dep_version(root_toml, name) == expected, name
    assert mod.read_version("pyproject", (root / "zpkg/pyproject.toml").read_text(), "") == "0.2.0"

    code, out = check()
    assert code == 0, out
    assert "All versions consistent." in out


def test_a_wire_bump_skips_published_carets_with_other_wire_files(mod, tmp_path):
    """When another release line already published the target minor with different wire files,
    --fix must step past that published caret rather than picking a patch inside it that --check
    immediately rejects. A published version carrying the same wire files still steps by patch."""
    root = tmp_path / "wire_skip"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    proto_a = "message A { int32 a = 1; }\n"
    proto_b = "message A { int32 a = 1; int32 b = 2; }\n"
    proto_c = "message A { int32 a = 1; int32 c = 3; }\n"
    proto_d = "message A { int32 a = 1; int32 d = 4; }\n"
    pins = {"wire": "0.1.0", "same": "0.1.0", "multi": "0.1.0", "user": "0.3.0"}
    put(root, "Cargo.toml", root_manifest(pins))
    for name in ("wire", "same", "multi"):
        put(root, f"crates/{name}/Cargo.toml", manifest(name, "0.1.0"))
        put(root, f"crates/{name}/src/lib.rs", "pub struct Thing;\n")
        put(root, f"crates/{name}/proto/common.proto", proto_a)
    put(
        root,
        "crates/user/Cargo.toml",
        manifest("user", "0.3.0") + "\n[dependencies]\nwire = { workspace = true }\n",
    )
    put(root, "crates/user/src/lib.rs", "pub use wire::Thing;\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "chore: initial")
    git(root, "tag", "v1.0.0")

    # Another release line publishes 0.2.0 with proto_b for all three wire crates, then 0.3.0
    # with proto_d for multi.
    git(root, "checkout", "-q", "-b", "line")
    for name in ("wire", "same", "multi"):
        pins[name] = "0.2.0"
        put(root, f"crates/{name}/Cargo.toml", manifest(name, "0.2.0"))
        put(root, f"crates/{name}/proto/common.proto", proto_b)
    put(root, "Cargo.toml", root_manifest(pins))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(wire)!: line 0.2.0")
    git(root, "tag", "v1.1.0")

    pins["multi"] = "0.3.0"
    put(root, "crates/multi/Cargo.toml", manifest("multi", "0.3.0"))
    put(root, "crates/multi/proto/common.proto", proto_d)
    put(root, "Cargo.toml", root_manifest(pins))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feat(multi)!: line 0.3.0")
    git(root, "tag", "v1.2.0")

    # Back on main at v1.0.0 (all three held at 0.1.0): wire and multi get proto_c (different
    # from v1.1.0's proto_b and v1.2.0's proto_d); same picks proto_b (matching v1.1.0) plus a
    # code edit.
    git(root, "checkout", "-q", "main")
    put(root, "crates/wire/proto/common.proto", proto_c)
    git(root, "add", "crates/wire/proto/common.proto")
    git(root, "commit", "-q", "-m", "feat(wire)!: main wire change")

    put(root, "crates/multi/proto/common.proto", proto_c)
    git(root, "add", "crates/multi/proto/common.proto")
    git(root, "commit", "-q", "-m", "feat(multi)!: main wire change")

    put(root, "crates/same/proto/common.proto", proto_b)
    put(root, "crates/same/src/lib.rs", "pub struct Thing; // extra\n")
    git(root, "add", "crates/same/")
    git(root, "commit", "-q", "-m", "feat(same)!: match line proto")

    crates = (
        mod.crate("smg", "model_gateway"),
        mod.crate("wire", "crates/wire", "wire", wire=("crates/wire/proto/",)),
        mod.crate("same", "crates/same", "same", wire=("crates/same/proto/",)),
        mod.crate("multi", "crates/multi", "multi", wire=("crates/multi/proto/",)),
        mod.crate("user", "crates/user", "user"),
    )

    def check(mode="check"):
        stream = io.StringIO()
        code = mod.run(
            root, "v1.0.0", mode, None, mod.Out(stream), crates=crates, packages=(), mirrors=()
        )
        return code, stream.getvalue()

    code, out = check("plan")
    assert code == 0, out
    assert (
        "  minor wire v0.1.0 → v0.3.0 (crates/wire/Cargo.toml;"
        " ^0.2.0 is v1.2.0's with other wire files)" in out
    ), out
    assert "  minor same v0.1.0 → v0.2.1 (crates/same/Cargo.toml; v0.2.0 is v1.2.0's)" in out, out
    assert (
        "  minor multi v0.1.0 → v0.4.0 (crates/multi/Cargo.toml;"
        " ^0.2.0 is v1.1.0's with other wire files,"
        " ^0.3.0 is v1.2.0's with other wire files)" in out
    ), out
    assert "  minor user v0.3.0 → v0.4.0 (crates/user/Cargo.toml)" in out, out

    code, out = check("fix")
    assert code == 0, out
    root_toml = (root / "Cargo.toml").read_text()
    for name, expected in (
        ("wire", "0.3.0"),
        ("same", "0.2.1"),
        ("multi", "0.4.0"),
        ("user", "0.4.0"),
    ):
        assert (
            mod.read_version("cargo", (root / f"crates/{name}/Cargo.toml").read_text(), "")
            == expected
        ), name
        assert mod.workspace_dep_version(root_toml, name) == expected, name

    # A single --fix must leave --check clean immediately.
    code, out = check()
    assert code == 0, out
    assert "All versions consistent." in out


def test_a_wire_bump_skips_published_versions_accepted_by_the_proposals_caret(mod, tmp_path):
    """When conflicting releases exist at 0.2.0 and 0.3.1 (no 0.3.0), proposing 0.3.0 would let
    new dependents pinned at ^0.3.0 resolve to v0.3.1's incompatible wire files. Both --check
    and --fix must check caret overlap in both directions and step past 0.3.x to 0.4.0."""
    root = tmp_path / "wire_reverse"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    proto_a = "message A { int32 a = 1; }\n"
    proto_b = "message A { int32 a = 1; int32 b = 2; }\n"
    proto_c = "message A { int32 a = 1; int32 c = 3; }\n"
    proto_d = "message A { int32 a = 1; int32 d = 4; }\n"

    def write(version, proto, subject):
        put(root, "Cargo.toml", root_manifest({"wire": version}))
        put(root, "crates/wire/Cargo.toml", manifest("wire", version))
        put(root, "crates/wire/proto/common.proto", proto)
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", subject)

    put(root, "crates/wire/src/lib.rs", "pub struct Thing;\n")
    put(root, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    put(root, "model_gateway/src/main.rs", "fn main() {}\n")
    write("0.1.0", proto_a, "chore: initial")
    git(root, "tag", "v1.0.0")

    git(root, "checkout", "-q", "-b", "line")
    write("0.2.0", proto_b, "feat(wire)!: line 0.2.0")
    git(root, "tag", "v1.1.0")
    write("0.3.1", proto_d, "feat(wire)!: line 0.3.1")
    git(root, "tag", "v1.2.0")

    git(root, "checkout", "-q", "main")
    put(root, "crates/wire/proto/common.proto", proto_c)
    git(root, "add", "crates/wire/proto/common.proto")
    git(root, "commit", "-q", "-m", "feat(wire)!: main wire change")

    crates = (
        mod.crate("smg", "model_gateway"),
        mod.crate("wire", "crates/wire", "wire", wire=("crates/wire/proto/",)),
    )

    def check(mode="check"):
        stream = io.StringIO()
        code = mod.run(
            root, "v1.0.0", mode, None, mod.Out(stream), crates=crates, packages=(), mirrors=()
        )
        return code, stream.getvalue()

    code, out = check("plan")
    assert code == 0, out
    assert (
        "  minor wire v0.1.0 → v0.4.0 (crates/wire/Cargo.toml;"
        " ^0.2.0 is v1.1.0's with other wire files,"
        " ^0.3.0 accepts v0.3.1 (v1.2.0's) with other wire files)" in out
    ), out

    code, out = check("fix")
    assert code == 0, out
    assert mod.read_version("cargo", (root / "crates/wire/Cargo.toml").read_text(), "") == "0.4.0"
    assert mod.workspace_dep_version((root / "Cargo.toml").read_text(), "wire") == "0.4.0"
    code, out = check()
    assert code == 0, out
    assert "All versions consistent." in out

    # A manual 0.3.0 whose caret ^0.3.0 accepts v1.2.0's 0.3.1 must also fail --check.
    put(root, "crates/wire/Cargo.toml", manifest("wire", "0.3.0"))
    put(root, "Cargo.toml", root_manifest({"wire": "0.3.0"}))
    code, out = check()
    assert code == 1, out
    assert "but ^0.3.0 accepts v0.3.1 [minor]" in out
    code, out = check("fix")
    assert code == 0, out
    assert mod.read_version("cargo", (root / "crates/wire/Cargo.toml").read_text(), "") == "0.4.0"
    code, out = check()
    assert code == 0, out
    assert "All versions consistent." in out

    assert mod.wire_caret_overlaps("0.3.1", "0.3.0")
    assert mod.wire_caret_overlaps("1.2.0", "1.0.0")
    assert not mod.wire_caret_overlaps("0.3.1", "0.4.0")
    assert not mod.wire_caret_overlaps("0.0.4", "0.0.3")
    assert not mod.wire_caret_overlaps("0.3.1-rc.1", "0.3.0")
    assert not mod.wire_caret_overlaps("0.3.1", "0.3.0-dev")


def test_a_malformed_manifest_version_is_refused_before_any_write(mod, repo):
    """A malformed version in any component manifest (such as 1.18.x on the gateway) must raise
    Fatal before --fix propagates it to mirrors or --check reports success."""
    mirrors = (
        "bindings/Cargo.toml",
        "bindings/pyproject.toml",
        "bindings/smg/version.py",
        "chart/Chart.yaml",
        "wf.yml",
    )
    before = {path: (repo / path).read_text() for path in mirrors}
    put(repo, "model_gateway/Cargo.toml", manifest("smg", "1.18.x"))
    for mode in ("check", "fix", "plan"):
        with pytest.raises(
            mod.Fatal, match=r"model_gateway/Cargo\.toml: invalid version '1\.18\.x'"
        ):
            run(mod, repo, mode=mode, tag="v1.0.0")
    assert {path: (repo / path).read_text() for path in mirrors} == before

    # Restore valid gateway version, then verify non-wire crate and package manifests also fail.
    put(repo, "model_gateway/Cargo.toml", manifest("smg", "1.18.0-dev"))
    put(repo, "crates/beta/Cargo.toml", manifest("beta", "1.2"))
    with pytest.raises(mod.Fatal, match=r"crates/beta/Cargo\.toml: invalid version '1\.2'"):
        run(mod, repo, mode="check", tag="v1.0.0")

    put(repo, "crates/beta/Cargo.toml", manifest("beta", "1.0.0"))
    put(repo, "pkg/pyproject.toml", '[project]\nname = "pkg"\nversion = "0.1.x"\n')
    with pytest.raises(mod.Fatal, match=r"pkg/pyproject\.toml: invalid version '0\.1\.x'"):
        run(mod, repo, mode="check", tag="v1.0.0")

    # Gateway-only malformed version with zero changed files since the tag is also refused.
    put(repo, "pkg/pyproject.toml", '[project]\nname = "pkg"\nversion = "0.1.0"\n')
    put(repo, "model_gateway/Cargo.toml", manifest("smg", "1.0.0"))
    assert run(mod, repo, mode="fix", tag="v1.0.0")[0] == 0
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chore(release): v2.0.0")
    git(repo, "tag", "v2.0.0")
    before_clean = {path: (repo / path).read_text() for path in mirrors}
    put(repo, "model_gateway/Cargo.toml", manifest("smg", "2.1.x"))
    for mode in ("check", "fix"):
        with pytest.raises(
            mod.Fatal, match=r"model_gateway/Cargo\.toml: invalid version '2\.1\.x'"
        ):
            run(mod, repo, mode=mode, tag="v2.0.0")
    assert {path: (repo / path).read_text() for path in mirrors} == before_clean
