"""Tests for scripts/ci_comments_only.py.

Every verdict runs against a throwaway repository built here: a base commit holding a plain Rust
file, a file that derives a clap parser and a README, and a head commit per case. Nothing here
touches the real repository.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "ci_comments_only.py"
WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "pr-test-rust.yml"
# The loader variable a shared-libpython build needs in a child started with an environment built
# from scratch (see test_ci_version_only.py).
INTERPRETER_ENV = {
    name: os.environ[name]
    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
    if name in os.environ
}

PLAIN = """\
//! The crate's root.

/// Says hello.
#[doc = "An attribute, not a comment."]
pub fn hello<'a>(name: &'a str, greeting: &'a str) -> String {
    // greet the caller
    let quote = '"'; /* a "quote" */
    let url = "https://example.invalid//path";
    let raw = r#"a "quote // not a comment"#;
    let bytes = b"// bytes";
    let c_string = c"/* c */";
    let raw_bytes = br##"a "# // b"##;
    let r#type = "kind"; // a raw identifier
    /* outer /* nested */ still a comment */
    'outer: loop {
        break 'outer;
    }
    format!("{greeting}{quote}{name}{url}{raw}{type}", type = r#type)
}
"""
CLI = """\
use clap::Parser;

/// The gateway's flags.
#[derive(Debug, Parser)]
pub struct Cli {
    /// The port to listen on.
    #[arg(long, default_value_t = 30000)]
    pub port: u16, // the default port
    //// Four slashes: a plain comment.
    /** A block doc comment. */
    pub host: String, /*** three stars: a plain comment */
}
"""
BASE = {"src/lib.rs": PLAIN, "src/cli.rs": CLI, "README.md": "# The crate\n"}
ONE_FILE = "1 file(s) differ in comments alone"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load(SCRIPT, "ci_comments_only")


class Tree:
    """A repository with the base files committed; ``head`` commits an edit and names it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "--quiet", "-b", "main")
        self.write(BASE)
        self.base = self.commit("the base")

    def git(self, *args: str) -> str:
        env = {
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "HOME": str(self.root),
            "PATH": "/usr/bin:/bin",
        }
        done = subprocess.run(
            ["git", *args], cwd=self.root, env=env, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def write(self, files: dict[str, str | bytes | None]) -> None:
        for path, content in files.items():
            file = self.root / path
            if content is None:
                file.unlink()
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                file.write_bytes(content)
            else:
                file.write_text(content)

    def commit(self, subject: str) -> str:
        self.git("add", "-A")
        self.git("commit", "--quiet", "--allow-empty", "-m", subject)
        return self.git("rev-parse", "HEAD")

    def head(self, files: dict[str, str | bytes | None]) -> str:
        """A commit on the base with these files written (None removes one)."""
        self.git("checkout", "--quiet", self.base)
        self.write(files)
        return self.commit("the head")


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return Tree(tmp_path)


def edited(path: str, old: str, new: str) -> dict[str, str]:
    """The base file at ``path`` with its first ``old`` replaced."""
    assert old in BASE[path], old
    return {path: BASE[path].replace(old, new, 1)}


def verdict(mod, tree: Tree, head: str):
    return mod.classify(tree.root, tree.base, head)


# --- the code of a Rust file: comments out, literals whole ----------------------------------

CODE_CASES = [
    # (id, file, old, new, the reason, or None for comment-only)
    ("a line comment removed", "src/lib.rs", "    // greet the caller\n", "", None),
    ("a comment after a lifetime", "src/lib.rs", "// greet the caller", "// it's me", None),
    ("a block comment after the char '\"'", "src/lib.rs", '/* a "quote" */', "/* a */", None),
    ("a nested block comment", "src/lib.rs", "still a comment */", "still one */", None),
    ("a comment after a raw identifier", "src/lib.rs", "// a raw identifier", "// r#type", None),
    ("a doc comment in a plain file", "src/lib.rs", "/// Says hello.", "/// Greets.", None),
    ("an inner doc comment in a plain file", "src/lib.rs", "//! The crate's", "//! A", None),
    ("a plain comment in a clap file", "src/cli.rs", "// the default port", "// 30000", None),
    ("four slashes in a clap file", "src/cli.rs", "//// Four slashes", "//// 4 slashes", None),
    ("three stars in a clap file", "src/cli.rs", "/*** three stars", "/*** 3 stars", None),
    (
        "a string holding //",
        "src/lib.rs",
        "example.invalid//path",
        "example.invalid//other",
        "the code changed",
    ),
    ("a raw string holding a quote", "src/lib.rs", 'a comment"#', 'a remark"#', "the code changed"),
    ("a byte string", "src/lib.rs", 'b"// bytes"', 'b"// other"', "the code changed"),
    ("a C string", "src/lib.rs", 'c"/* c */"', 'c"/* d */"', "the code changed"),
    ("a raw byte string with two #", "src/lib.rs", '"# // b"##', '"# // c"##', "the code changed"),
    (
        "a doc attribute",
        "src/lib.rs",
        '"An attribute, not a comment."',
        '"An attribute."',
        "the code changed",
    ),
    ("a lifetime", "src/lib.rs", "&'a str)", "&'static str)", "the code changed"),
    ("a label", "src/lib.rs", "break 'outer;", "continue 'outer;", "the code changed"),
    ("words joined", "src/lib.rs", "-> String {", "->String {", "the code changed"),
    (
        "a doc comment in a clap file",
        "src/cli.rs",
        "/// The port to listen on.",
        "/// The port.",
        "a doc comment changed where Parser reads it (clap: the --help text)",
    ),
    (
        "a block doc comment in a clap file",
        "src/cli.rs",
        "/** A block doc comment. */",
        "/** A host. */",
        "a doc comment changed where Parser reads it (clap: the --help text)",
    ),
    (
        "a doc comment made a plain one in a clap file",
        "src/cli.rs",
        "/// The gateway's flags.",
        "// The gateway's flags.",
        "a doc comment changed where Parser reads it (clap: the --help text)",
    ),
    (
        "an unterminated block comment",
        "src/lib.rs",
        "/* outer /* nested */",
        "/* outer /* nested /*",
        "not readable as Rust: an unterminated block comment",
    ),
    (
        "an unterminated string",
        "src/lib.rs",
        '{type}", type',
        "{type}, type",
        "not readable as Rust: an unterminated string",
    ),
]


@pytest.mark.parametrize(
    "path,old,new,reason", [case[1:] for case in CODE_CASES], ids=[case[0] for case in CODE_CASES]
)
def test_a_file_is_comment_only_when_its_code_is_the_same(
    mod, tree: Tree, path: str, old: str, new: str, reason: str | None
) -> None:
    done = verdict(mod, tree, tree.head(edited(path, old, new)))
    if reason is None:
        assert done.comment_only, done.reason
        assert done.reason == ONE_FILE
    else:
        assert not done.comment_only
        assert done.reason == f"{path}: {reason}"


def test_one_code_token_among_comment_edits_is_not(mod, tree: Tree) -> None:
    text = (
        PLAIN.replace("// greet the caller", "// greets whoever calls")
        .replace("/// Says hello.", "/// Greets.")
        .replace("break 'outer;", "break 'outer ;")
    )
    done = verdict(mod, tree, tree.head({"src/lib.rs": text}))
    assert done.reason == "src/lib.rs: the code changed"


def test_two_files_of_comments_alone_are_comment_only(mod, tree: Tree) -> None:
    head = tree.head(
        {
            **edited("src/lib.rs", "// greet the caller", "// greet"),
            **edited("src/cli.rs", "// the default port", "// the port"),
        }
    )
    done = verdict(mod, tree, head)
    assert done.comment_only
    assert done.reason == "2 file(s) differ in comments alone"


def test_a_reader_is_found_as_a_derive_an_attribute_by_its_path_or_behind_cfg_attr(
    mod,
) -> None:
    assert mod.DOC_READERS["Parser"] == "clap: the --help text"
    for written, name in [
        ("#[derive(Debug, clap::Parser)]", "Parser"),
        ("#[derive(\n    Debug,\n    JsonSchema,\n)]", "JsonSchema"),
        ('#[cfg_attr(feature = "py", pyo3::pyclass)]', "pyclass"),
        ('#[tool(description = "x")]', "tool"),
        ('#[utoipa::path(get, path = "/")]', "utoipa"),
        ('#![doc(html_root_url = "x")]\n#[pymodule]', "pymodule"),
    ]:
        assert name in mod.read(f"/// a doc\n{written}\nfn f() {{}}\n").attribute_names, written
    # a name in a literal, a comment or plain code is no attribute's
    code = mod.read('#[serde(rename = "tool")] // #[tool]\nfn tool(parser: Parser) {}\n')
    assert not code.attribute_names & mod.DOC_READERS.keys()


def cli(use: str, derive: str = "Options") -> str:
    """The clap file with its `use clap::Parser;` and its derive's `Parser` written otherwise."""
    return CLI.replace("use clap::Parser;", use).replace("Debug, Parser", f"Debug, {derive}")


def read_by(name: str) -> str:
    return f"a doc comment changed where {name} reads it (clap: the --help text)"


FLAGS = {"src/flags.rs": "pub use clap::Parser as Options;\n"}
RENAMED_CASES = [
    # (id, the files, why a doc edit in src/cli.rs is refused, or None for comment-only)
    (
        "in its own use item",
        {"src/cli.rs": cli("use clap::Parser as Options;")},
        read_by("Options"),
    ),
    (
        "in a use tree",
        {"src/cli.rs": cli("use clap::{Parser as Options, ValueEnum};")},
        read_by("Options"),
    ),
    (
        "in another file",
        {**FLAGS, "src/cli.rs": cli("use crate::flags::Options;")},
        read_by("Options"),
    ),
    (
        "twice",
        {**FLAGS, "src/cli.rs": cli("use crate::flags::Options as Flags;", "Flags")},
        read_by("Flags"),
    ),
    ("a crate", {"src/cli.rs": cli("use clap as flags;", "flags::Parser")}, read_by("Parser")),
    (
        "behind a block comment",
        {"src/cli.rs": cli("use clap::Parser /* CLI */ as Options;")},
        read_by("Options"),
    ),
    (
        "across lines and a line comment",
        {"src/cli.rs": cli("use clap::{\n    Parser // the derive\n    as Options,\n};")},
        read_by("Options"),
    ),
    (
        "behind a left-to-right mark, which Rust reads as a space",
        {"src/cli.rs": cli("use clap::Parser\u200eas Options;")},
        read_by("Options"),
    ),
    (
        "as a raw identifier",
        {"src/cli.rs": cli("use clap::Parser as r#Options;", "r#Options")},
        read_by("Options"),
    ),
    (
        "as a name beyond ASCII",
        {"src/cli.rs": cli("use clap::Parser as Флаги;", "Флаги")},
        read_by("Флаги"),
    ),
    (
        "in another normal form, which rustc reads as the same name",
        {"src/cli.rs": cli("use clap::Parser as R\u00e9sum\u00e9;", "R\u00e9sume\u0301")},
        read_by("R\u00e9sum\u00e9"),
    ),
    (
        "twice, through a Kelvin sign that rustc reads as K",
        {
            "src/flags.rs": "pub use clap::Parser as \u212aey;\n",
            "src/cli.rs": cli("use crate::flags::Key as Options;"),
        },
        read_by("Options"),
    ),
    (
        "twice, through a name with a middle dot inside",
        {
            "src/flags.rs": "pub use clap::Parser as Col\u00b7lecci\u00f3;\n",
            "src/cli.rs": cli("use crate::flags::Col\u00b7lecci\u00f3 as Options;"),
        },
        read_by("Options"),
    ),
    (
        "in a file whose path holds a line break",
        {
            "src/lib.rs\nflags.rs": "pub use clap::Parser as Options;\n",
            "src/cli.rs": cli("use crate::flags::Options;"),
        },
        read_by("Options"),
    ),
    (
        "in a file the lexer cannot read",
        {
            "src/script.rs": "#!/usr/bin/env run\npub use clap::Parser as Options;\n",
            "src/cli.rs": cli("use crate::script::Options;"),
        },
        "a doc comment changed, and src/script.rs is not readable"
        " as Rust: a shebang line, which the compiler skips whole",
    ),
    ("in a comment alone", {"src/cli.rs": cli("use other::Options; // Parser as Options")}, None),
    ("a macro that is no reader", {"src/cli.rs": cli("use other::Derive as Options;")}, None),
]


@pytest.mark.parametrize(
    "files,reason", [case[1:] for case in RENAMED_CASES], ids=[case[0] for case in RENAMED_CASES]
)
def test_a_reader_renamed_by_a_use_item_reads_doc_comments_by_its_new_name(
    mod, tree: Tree, files: dict[str, str], reason: str | None
) -> None:
    tree.base = tree.head(files)
    doc_edit = files["src/cli.rs"].replace("/// The port to listen on.", "/// The port.")
    done = verdict(mod, tree, tree.head({"src/cli.rs": doc_edit}))
    if reason is None:
        assert done.comment_only, done.reason
    else:
        assert done.reason == f"src/cli.rs: {reason}"


@pytest.mark.parametrize("returncode", [-9, 2, 128], ids=["killed", "an error", "fatal"])
def test_a_reader_scan_that_git_does_not_finish_exits_2(
    mod, tree: Tree, monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    files = {**FLAGS, "src/cli.rs": cli("use crate::flags::Options;")}
    tree.base = tree.head(files)
    doc_edit = files["src/cli.rs"].replace("/// The port to listen on.", "/// The port.")
    head = tree.head({"src/cli.rs": doc_edit})
    real = subprocess.run

    def stopped_scan(args: list[str], **kwargs):
        if "ls-tree" in args:
            return subprocess.CompletedProcess(args, returncode, b"", b"")
        return real(args, **kwargs)

    monkeypatch.setattr(mod.subprocess, "run", stopped_scan)
    assert mod.main(["-C", str(tree.root), tree.base, head]) == 2


def test_a_name_two_modules_give_to_different_readers_is_refused_with_both_named(
    tree: Tree,
) -> None:
    files = {
        "src/a.rs": "pub use clap::Parser as Options;\n",
        "src/b.rs": "pub use schemars::JsonSchema as Options;\n",
        "src/cli.rs": cli("use crate::a::Options;"),
    }
    tree.base = tree.head(files)
    doc_edit = files["src/cli.rs"].replace("/// The port to listen on.", "/// The port.")
    head = tree.head({"src/cli.rs": doc_edit})
    reports = {}
    for seed in range(8):
        done = run(tree, tree.base, head, PYTHONHASHSEED=str(seed))
        assert done.returncode == 1, done.stdout
        reports[seed] = done.stdout
    assert len(set(reports.values())) == 1, reports
    assert (
        "where Options reads it (clap: the --help text or schemars: the JSON schema's descriptions)"
        in reports[0]
    )


def test_a_blob_is_read_once_however_many_passes_judge_its_file(
    mod, tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = tree.head(edited("src/lib.rs", "/// Says hello.", "/// Greets."))
    reads, scans = [], []
    real = mod.git

    def counting(repository, *args, **kwargs):
        if args[:2] == ("cat-file", "blob"):
            reads.append(args[2])
        elif args[:2] == ("cat-file", "--batch"):
            batch = kwargs["stdin"].decode().split()
            assert batch, "a git process started with nothing to read"
            reads.extend(batch)
        elif args[:2] == ("ls-tree", "-r"):
            scans.append(args)
        return real(repository, *args, **kwargs)

    monkeypatch.setattr(mod, "git", counting)
    assert verdict(mod, tree, head).comment_only
    assert scans, "the doc edit must reach the scan, the second pass"
    edited_head = tree.git("rev-parse", f"{head}:src/lib.rs")
    assert reads.count(edited_head) == 1, reads
    assert len(reads) == len(set(reads)), reads
    kept = {blob for repository, blob in mod.PARSED if repository == tree.root}
    assert kept == {tree.git("rev-parse", f"{rev}:src/lib.rs") for rev in (tree.base, head)}, kept


def test_a_doc_edit_is_judged_by_the_cheap_rules_before_the_scan_of_every_file(
    mod, tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scan of every Rust file runs last: a code change, or a reader written by its own
    name, never waits for it."""

    def no_scan(*_: object) -> dict[str, str]:
        raise AssertionError("every Rust file was scanned")

    tree.base = tree.head({"src/zzz.rs": "pub fn last() {}\n"})
    monkeypatch.setattr(mod, "doc_readers", no_scan)
    lib_doc = edited("src/lib.rs", "/// Says hello.", "/// Greets.")
    code = tree.head({**lib_doc, "src/zzz.rs": "pub fn last() { first() }\n"})
    assert verdict(mod, tree, code).reason == "src/zzz.rs: the code changed"
    cli_doc = edited("src/cli.rs", "/// The port to listen on.", "/// The port.")
    assert verdict(mod, tree, tree.head(cli_doc)).reason == f"src/cli.rs: {read_by('Parser')}"


def test_a_rust_file_whose_blob_git_cannot_find_exits_2(mod, tree: Tree) -> None:
    tree.base = tree.head({"src/other.rs": "pub fn other() {}\n"})
    head = tree.head(edited("src/lib.rs", "/// Says hello.", "/// Greets."))
    blob = tree.git("rev-parse", f"{tree.base}:src/other.rs")
    (tree.root / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    assert mod.main(["-C", str(tree.root), tree.base, head]) == 2


def test_a_file_that_is_not_a_rust_file_modified_in_place_is_not(mod, tree: Tree) -> None:
    added = tree.head({"src/new.rs": "// new\nfn new() {}\n"})
    assert verdict(mod, tree, added).reason == "src/new.rs: added"
    removed = tree.head({"src/cli.rs": None})
    assert verdict(mod, tree, removed).reason == "src/cli.rs: removed"
    renamed = tree.head({"src/lib.rs": None, "src/core.rs": PLAIN})
    assert verdict(mod, tree, renamed).reason == "src/core.rs: added"
    readme = tree.head({"README.md": "# The crate, with a comment\n"})
    assert verdict(mod, tree, readme).reason == "README.md: not a Rust file"


def test_a_mode_change_or_a_link_is_not(mod, tree: Tree) -> None:
    tree.git("checkout", "--quiet", tree.base)
    (tree.root / "src/lib.rs").chmod(0o755)
    executable = tree.commit("the head")
    assert verdict(mod, tree, executable).reason == (
        "src/lib.rs: its mode changed (100644 -> 100755)"
    )
    tree.git("checkout", "--quiet", tree.base)
    (tree.root / "src/link.rs").symlink_to("lib.rs")
    tree.base = tree.commit("a link")
    (tree.root / "src/link.rs").unlink()
    (tree.root / "src/link.rs").symlink_to("cli.rs")
    retargeted = tree.commit("the link retargeted")
    assert verdict(mod, tree, retargeted).reason == "src/link.rs: not a regular file (120000)"


def test_a_text_the_lexer_cannot_read_to_its_end_is_not(mod, tree: Tree) -> None:
    tree.base = tree.head({"src/raw.rs": b"// \xff\nfn f() {}\n"})
    head = tree.head({"src/raw.rs": b"// \xfe\nfn f() {}\n"})
    assert verdict(mod, tree, head).reason == "src/raw.rs: not readable as Rust: not UTF-8"
    # the compiler drops a byte order mark before it looks for a shebang line
    for bom in ("", "\ufeff"):
        tree.base = tree.head(
            {"src/main.rs": f"{bom}#!/usr/bin/env run\n#[cfg(any())]\nfn f() {{}}\n"}
        )
        head = tree.head({"src/main.rs": f"{bom}#!/usr/bin/env run #[cfg(any())]\nfn f() {{}}\n"})
        assert verdict(mod, tree, head).reason == (
            "src/main.rs: not readable as Rust: a shebang line, which the compiler skips whole"
        ), repr(bom)


def test_nothing_changed_is_not(mod, tree: Tree) -> None:
    done = verdict(mod, tree, tree.base)
    assert not done.comment_only and done.reason.startswith("nothing changed between")


# --- the command line -----------------------------------------------------------------------


def run(tree: Tree, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "-C", str(tree.root), *args],
        capture_output=True,
        text=True,
        env={
            **INTERPRETER_ENV,
            **env,
            "PATH": "/usr/bin:/bin",
            "HOME": str(tree.root),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )


def test_the_command_line_exits_0_for_comment_only_1_for_not_and_2_when_it_cannot_read(
    tree: Tree,
) -> None:
    comments = tree.head(edited("src/lib.rs", "// greet the caller", "// greet"))
    done = run(tree, tree.base, comments)
    assert done.returncode == 0, done.stderr
    assert done.stdout == f"comment-only: {ONE_FILE}\n"
    # the head defaults to HEAD: the checkout is at the edit
    assert run(tree, tree.base).returncode == 0
    code = tree.head(edited("src/lib.rs", "break 'outer;", "continue 'outer;"))
    done = run(tree, tree.base, code)
    assert done.returncode == 1
    assert done.stdout == "not comment-only: src/lib.rs: the code changed\n"
    unknown = run(tree, "0000000000000000000000000000000000000001", comments)
    assert unknown.returncode == 2 and unknown.stdout == ""
    assert unknown.stderr.startswith("ci_comments_only: fatal:")


# --- the workflow: the classify steps and the lanes step of detect-changes ------------------

CARD_AREAS = (
    "chat-one-engine",
    "chat-completions",
    "completions",
    "embeddings",
    "realtime",
    "agentic",
    "go-bindings",
)
BASE_SHA = "b" * 40


@pytest.fixture(scope="module")
def workflow():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    steps = [step.get("id") or step.get("name") for step in jobs["detect-changes"]["steps"]]
    by_id = {step.get("id") or step.get("name"): step for step in jobs["detect-changes"]["steps"]}
    return jobs, steps, by_id


def test_the_comment_only_step_stands_beside_the_version_only_one(workflow) -> None:
    """Same guards and base as the version-only step, and before it: that step's lookup of a
    passed run serves a comment-only push. The verdict is a job output."""
    jobs, order, steps = workflow
    assert order.index("comment-only") < order.index("version-only") < order.index("lanes")
    classify, version_only = steps["comment-only"], steps["version-only"]
    assert classify["name"] == "Classify a comment-only change"
    assert classify["env"]["FORCE_FULL"] == version_only["env"]["FORCE_FULL"]
    assert classify["env"]["FORCE_FULL"] == steps["lanes"]["env"]["FORCE_FULL"]
    assert classify["env"]["BASE"] == version_only["env"]["BASE"]
    script = classify["run"]
    assert (
        script.index('"$FORCE_FULL" = "true"')
        < script.index("git fetch --quiet --depth=1 origin")
        < script.index('python3 scripts/ci_comments_only.py "$BASE" HEAD')
    )
    assert "gh " not in script, "the lookup of a passed run is the version-only step's"
    assert jobs["detect-changes"]["outputs"]["comment-only"] == (
        "${{ steps.comment-only.outputs.comment-only }}"
    )
    assert version_only["env"]["COMMENT_ONLY_PUSH"] == (
        "${{ github.event_name == 'push' && steps.comment-only.outputs.comment-only == 'true' }}"
    )
    assert steps["lanes"]["env"]["COMMENT_ONLY"] == "${{ steps.comment-only.outputs.comment-only }}"


def run_step(
    script: str, tmp_path: Path, stubs: dict[str, str], **env: str
) -> tuple[subprocess.CompletedProcess[str], str, str]:
    """A step's shell as Actions runs it, with git, gh and python3 replaced by ``stubs`` (a body
    each) or by a stub that fails loudly; the step's output and summary files' text."""
    bin_dir = tmp_path / "stubs"
    bin_dir.mkdir(exist_ok=True)
    for name in ("git", "gh", "python3"):
        body = stubs.get(name, 'echo "$(basename "$0") called" >&2\nexit 99')
        stub = bin_dir / name
        stub.write_text(f"#!/usr/bin/env bash\n{body}\n")
        stub.chmod(0o755)
    output, summary = tmp_path / "output", tmp_path / "summary"
    output.write_text("")
    summary.write_text("")
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        capture_output=True,
        text=True,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
            "GITHUB_REPOSITORY": "example/repo",
            **env,
        },
    )
    assert done.returncode == 0, done.stderr
    return done, output.read_text(), summary.read_text()


def test_the_comment_only_step_keeps_every_lane_under_the_label_or_without_a_base(
    workflow, tmp_path: Path
) -> None:
    script = workflow[2]["comment-only"]["run"]
    labelled, output, summary = run_step(script, tmp_path, {}, FORCE_FULL="true", BASE=BASE_SHA)
    assert "the label ci:full: every lane" in labelled.stdout
    assert "called" not in labelled.stderr
    assert (output, summary) == ("comment-only=false\n", "")
    for base in ("", "0" * 40, "main"):
        plain, output, summary = run_step(script, tmp_path, {}, FORCE_FULL="false", BASE=base)
        assert "no commit to classify against" in plain.stdout, base
        assert "called" not in plain.stderr
        assert (output, summary) == ("comment-only=false\n", ""), base
    unfetched, output, summary = run_step(script, tmp_path, {}, FORCE_FULL="false", BASE=BASE_SHA)
    assert "git called" in unfetched.stderr and "python3 called" not in unfetched.stderr
    assert "cannot fetch" in unfetched.stdout
    assert (output, summary) == ("comment-only=false\n", "")


def test_the_comment_only_step_writes_the_classifiers_verdict(workflow, tmp_path: Path) -> None:
    script = workflow[2]["comment-only"]["run"]
    fetched = {"git": "exit 0"}
    yes = f'echo "$*" >&2\necho "comment-only: {ONE_FILE}"\nexit 0'
    done, output, summary = run_step(
        script, tmp_path, {**fetched, "python3": yes}, FORCE_FULL="false", BASE=BASE_SHA
    )
    assert f"scripts/ci_comments_only.py {BASE_SHA} HEAD" in done.stderr
    assert output == "comment-only=true\n"
    assert summary == f"comment-only: {ONE_FILE}\n"
    no = 'echo "not comment-only: src/lib.rs: the code changed"\nexit 1'
    done, output, summary = run_step(
        script, tmp_path, {**fetched, "python3": no}, FORCE_FULL="false", BASE=BASE_SHA
    )
    assert "not comment-only: src/lib.rs: the code changed" in done.stdout
    assert (output, summary) == ("comment-only=false\n", "")
    unreadable = 'echo "ci_comments_only: fatal: bad object" >&2\nexit 2'
    _, output, summary = run_step(
        script, tmp_path, {**fetched, "python3": unreadable}, FORCE_FULL="false", BASE=BASE_SHA
    )
    assert (output, summary) == ("comment-only=false\n", "")


LOOKUP_CASES = [
    # (id, the gh stub's body, whether the card tier is inherited, the log line)
    ("a passed run", 'echo "https://example.invalid/runs/7"', True, "card tier inherited from"),
    ("no passed run", "exit 0", False, "no passed non-PR run of this workflow: every lane"),
    (
        "an error reply",
        'echo \'{"message": "Not Found", "status": "404"}\'\nexit 1',
        False,
        "cannot read the runs of",
    ),
    (
        "a run, then a failure",
        'echo "https://example.invalid/runs/7"\nexit 1',
        False,
        "cannot read",
    ),
]


@pytest.mark.parametrize(
    "gh,inherited,line", [case[1:] for case in LOOKUP_CASES], ids=[case[0] for case in LOOKUP_CASES]
)
def test_the_card_tier_is_inherited_only_from_a_run_the_lookup_read_and_found(
    workflow, tmp_path: Path, gh: str, inherited: bool, line: str
) -> None:
    """One lookup serves a version-only change and a comment-only push, which is not classified
    again: a failed read inherits nothing, whatever it printed."""
    script = workflow[2]["version-only"]["run"]
    callers = {
        "version-only": ({"python3": "exit 0"}, "false"),
        "comment-only push": ({}, "true"),
    }
    for caller, (stubs, comment_only_push) in callers.items():
        done, output, summary = run_step(
            script,
            tmp_path,
            {**stubs, "git": "exit 0", "gh": gh},
            FORCE_FULL="false",
            BASE=BASE_SHA,
            COMMENT_ONLY_PUSH=comment_only_push,
        )
        assert "python3 called" not in done.stderr, caller
        assert line in done.stdout, caller
        if inherited:
            assert output == f"card-tier-from={BASE_SHA}\n", caller
            assert summary == (
                f"card tier inherited from {BASE_SHA} (https://example.invalid/runs/7)\n"
            ), caller
        else:
            assert (output, summary) == ("card-tier-from=\n", ""), caller


def run_lanes_step(script: str, tmp_path: Path, **env: str) -> dict[str, str]:
    """The lanes step's Python with the given step outputs in its environment: the decisions."""
    assert script.startswith("python3 - <<'EOF'\n")
    body = script[len("python3 - <<'EOF'\n") : script.rstrip().rfind("EOF")]
    output = tmp_path / "lanes-output"
    output.write_text("")
    done = subprocess.run(
        [sys.executable, "-"],
        input=body,
        capture_output=True,
        text=True,
        env={**INTERPRETER_ENV, "PATH": "/usr/bin:/bin", "GITHUB_OUTPUT": str(output), **env},
    )
    assert done.returncode == 0, done.stderr
    return dict(line.split("=", 1) for line in output.read_text().splitlines())


def test_a_comment_only_pull_request_skips_the_lanes_on_gpu_runners_alone(
    workflow, tmp_path: Path
) -> None:
    """The vendor lanes run as the tier table says, as for a docs-only change; a push skips
    nothing on the verdict alone (it inherits through the version-only lookup)."""
    script = workflow[2]["lanes"]["run"]
    # a path the tier table sends to the agentic and vendor lanes
    files = json.dumps(["examples/wasm/wasm-guest-storage-hook/src/lib.rs"])
    pull = {
        "PULL_REQUEST": "true",
        "FORCE_FULL": "false",
        "CHANGED_FILES": files,
        "DOCS": "false",
        "NON_DOCS": "true",
        "TESTS": "false",
        "CARD_TIER_FROM": "",
    }
    plain = run_lanes_step(script, tmp_path, **pull, COMMENT_ONLY="false")
    assert plain["skip-agentic"] == plain["skip-vendor"] == "false"
    comments = run_lanes_step(script, tmp_path, **pull, COMMENT_ONLY="true")
    assert all(comments[f"skip-{area}"] == "true" for area in CARD_AREAS)
    assert comments["skip-vendor"] == "false" and comments["docs-only"] == "false"
    push = run_lanes_step(
        script,
        tmp_path,
        PULL_REQUEST="false",
        FORCE_FULL="false",
        CARD_TIER_FROM="",
        COMMENT_ONLY="true",
    )
    assert all(value == "false" for key, value in push.items() if key.startswith("skip-"))


def test_every_script_with_a_shebang_is_executable() -> None:
    """The pre-commit hook `check-shebang-scripts-are-executable` fails the job otherwise."""
    root = SCRIPT.parents[1].parent
    listing = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-s", "-z", "--", "scripts"],
        capture_output=True,
        check=True,
    ).stdout
    unmarked = []
    for entry in filter(None, listing.split(b"\0")):
        info, _, name = entry.partition(b"\t")
        path = root / name.decode()
        if info.startswith(b"100644") and path.read_bytes().startswith(b"#!"):
            unmarked.append(name.decode())
    assert unmarked == []
