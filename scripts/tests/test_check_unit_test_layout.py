"""The layout rule of a package's tests: each file under tests is built by a
target, and a package that keeps its unit tests under tests/unit holds them there.

Each case builds a small package in a scratch folder and asks the check for its
faults. The last cases hold the repository's own tree and the hook's entry.
"""

import ast
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_unit_test_layout as layout  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
POINTER = '#[cfg(test)]\n#[path = "{path}"]\nmod {name};\n'
UNNAMED = "no pointer under src and no module of a named file names it: its cases run nowhere"
CARGO = shutil.which("cargo")
needs_cargo = pytest.mark.skipif(CARGO is None, reason="cargo is not installed")


def pointer(path, name="tests"):
    return POINTER.format(path=path, name=name)


def faults(root, files):
    """The faults of the package `pkg` that holds `files`, without the package's name."""
    files = {"Cargo.toml": '[package]\nname = "pkg"\n', **files}
    for name, text in files.items():
        path = root / "pkg" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return [fault.removeprefix("pkg/") for fault in layout.check(root)]


VIEW = {
    "src/lib.rs": "mod view;\n",
    "src/view.rs": "pub fn width() -> usize {\n    4\n}\n\n"
    + pointer("../tests/unit/view/tests.rs"),
    "tests/unit/view/tests.rs": "#[test]\nfn width_is_four() {}\n",
}


@pytest.mark.parametrize("prefix", ["", "r#"])
def test_a_pointer_at_the_rules_place_passes(tmp_path, prefix):
    files = {**VIEW, "src/view.rs": VIEW["src/view.rs"].replace("#[cfg(", f"#[{prefix}cfg(")}
    assert faults(tmp_path, files) == []


def test_a_folder_named_like_a_source_file_is_no_source_file(tmp_path):
    files = dict(VIEW)
    files["src/shape.rs/note.txt"] = ""
    files["tests/unit/view/tests.rs/note.txt"] = ""
    del files["tests/unit/view/tests.rs"]
    files["src/view.rs"] = "pub fn width() -> usize {\n    4\n}\n"
    assert faults(tmp_path, files) == []


def test_a_package_without_the_unit_folder_is_not_bound(tmp_path):
    files = {"src/lib.rs": "#[cfg(test)]\nmod tests {\n    #[test]\n    fn holds() {}\n}\n"}
    assert faults(tmp_path, files) == []


@pytest.mark.parametrize("prefix", ["", "r#"])
def test_a_case_and_a_test_modules_body_under_src_are_faults(tmp_path, prefix):
    files = dict(VIEW)
    files["src/lib.rs"] = (
        f"mod view;\n#[{prefix}cfg(test)]\nmod tests {{\n    #[test]\n    fn inside() {{}}\n}}\n"
        f'#[{prefix}tokio::{prefix}test(flavor = "multi_thread")]\nasync fn loose() {{}}\n'
        f"#[{prefix}test]\nfn second() {{}}\n"
    )
    assert faults(tmp_path, files) == [
        "src/lib.rs:2: a test module's body under src: it stands in a file under tests/unit",
        "src/lib.rs:7: 2 cases, the first here, under src: a case stands in its module's file under tests/unit",
    ]


NOT_MOVED_YET = {
    **VIEW,
    "src/lib.rs": "mod view;\nmod shape;\nmod wide {\n    #[cfg(test)]\n    mod tests {\n"
    "        #[test]\n        fn inside() {}\n    }\n}\n"
    "#[cfg(test)]\nmod tests {\n    #[test]\n    fn inside() {}\n}\n#[test]\nfn loose() {}\n"
    '#[cfg(test)]\n#[path = "cases.rs"]\nmod cases;\n',
    "src/cases.rs": "#[test]\nfn holds() {}\n",
    "src/shape.rs": "#[cfg(test)]\nmod tests;\n",
    "src/shape/tests.rs": "#[test]\nfn holds() {}\n",
}


def test_a_package_in_mid_move_may_hold_what_has_not_moved_yet(tmp_path):
    assert faults(tmp_path / "plain", NOT_MOVED_YET) == [
        "src/cases.rs:1: a case under src: a case stands in its module's file under tests/unit",
        "src/lib.rs:4: a test module inside the inline module `wide`: that module becomes a file "
        "of its own, and the pointer stands at that file's first level",
        "src/lib.rs:10: a test module's body under src: it stands in a file under tests/unit",
        'src/lib.rs:17: `mod cases` names "cases.rs": the rule\'s path is "../tests/unit/cases.rs"',
        "src/lib.rs:15: a case under src: a case stands in its module's file under tests/unit",
        "src/shape/tests.rs:1: a case under src: a case stands in its module's file under tests/unit",
        "src/shape.rs:1: `mod tests` holds no path attribute: "
        'the rule\'s is #[path = "../tests/unit/shape/tests.rs"]',
    ]
    moving = {
        **NOT_MOVED_YET,
        "tests/unit/MOVING.md": "The unit tests of this package are moving.\n",
    }
    assert faults(tmp_path / "moving", moving) == []


def test_a_package_in_mid_move_is_held_to_every_other_rule(tmp_path):
    files = {**VIEW, "tests/unit/MOVING.md": "The unit tests of this package are moving.\n"}
    files["src/lib.rs"] = "mod view;\n#[test]\nfn waits() {}\n"
    files["src/view.rs"] = "pub fn width() -> usize {\n    4\n}\n\n" + pointer(
        "../tests/unit/view/cases.rs"
    )
    files["tests/unit/view/cases.rs"] = "#[test]\nfn width_is_four() {}\n"
    assert faults(tmp_path, files) == [
        'src/view.rs:5: `mod tests` names "../tests/unit/view/cases.rs": '
        'the rule\'s path is "../tests/unit/view/tests.rs"',
        f"tests/unit/view/cases.rs: {UNNAMED}",
        f"tests/unit/view/tests.rs: {UNNAMED}",
    ]


def test_a_package_in_mid_move_holds_a_pointer_inside_an_inline_module_to_its_cure(tmp_path):
    files = {**VIEW, "tests/unit/MOVING.md": "The unit tests of this package are moving.\n"}
    files["src/lib.rs"] = (
        "mod view;\nmod wide {\n    #[cfg(test)]\n"
        '    #[path = "../../tests/private/cases.rs"]\n    mod tests;\n}\n'
        "#[test]\nfn waits() {}\n"
    )
    files["tests/private/cases.rs"] = "#[test]\nfn holds() {}\n"
    assert faults(tmp_path, files) == [
        "src/lib.rs:3: a test module inside the inline module `wide`: that module becomes a file "
        "of its own, and the pointer stands at that file's first level",
    ]


def test_a_package_whose_move_is_done_holds_no_mark_of_mid_move(tmp_path):
    files = {**VIEW, "tests/unit/MOVING.md": "The unit tests of this package are moving.\n"}
    assert faults(tmp_path, files) == [
        "tests/unit/MOVING.md: nothing under src waits to move, so the move is done: this file goes",
    ]


def test_an_attribute_is_read_to_its_closing_bracket(tmp_path):
    wrapped = '#[expect(\n    clippy::too_many_lines,\n    reason = "one long [table]"\n)]\n'
    body = dict(VIEW)
    body["src/view.rs"] = f"#[cfg(test)]\n{wrapped}mod tests {{\n}}\n"
    found = faults(tmp_path / "body", body)
    assert found[0].startswith("src/view.rs:1: a test module's body under src"), found
    gate = dict(VIEW)
    gate["src/view.rs"] = '#[cfg(all(\n    test,\n    feature = "in-process"\n))]\nmod tests {\n}\n'
    found = faults(tmp_path / "gate", gate)
    assert found[0].startswith("src/view.rs:1: a test module's body under src"), found
    behind = dict(VIEW)
    behind["src/view.rs"] = (
        f'#[cfg(test)]\n{wrapped}#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "behind", behind) == []
    elsewhere = dict(VIEW)
    elsewhere["src/view.rs"] = (
        f'#[cfg(test)]\n{wrapped}#[path = "../unit/view/tests.rs"]\nmod tests;\n'
    )
    found = faults(tmp_path / "elsewhere", elsewhere)
    assert 'the rule\'s path is "../tests/unit/view/tests.rs"' in found[0], found


@pytest.mark.parametrize(
    "gate",
    [
        'all(not(test), feature = "in-process")',
        'any(test, feature = "test-util")',
        'all(feature = "runtime", any(test, feature = "test-util"))',
        "not(test)",
        'feature = "test"',
    ],
)
@pytest.mark.parametrize("prefix", ["", "r#"])
def test_a_gate_that_holds_without_test_is_product_codes(tmp_path, gate, prefix):
    files = dict(VIEW)
    files["src/lib.rs"] = (
        f"mod view;\n#[{prefix}cfg({gate})]\nmod support {{\n    pub fn helper() {{}}\n}}\n"
    )
    assert faults(tmp_path, files) == []


@pytest.mark.parametrize(
    "gate",
    [
        "test",
        'all(test, not(feature = "wasm"))',
        'all(feature = "a", all(test, feature = "b"))',
        "any(test)",
    ],
)
def test_a_gate_that_cannot_hold_without_test_is_a_test_gate(tmp_path, gate):
    files = dict(VIEW)
    files["src/lib.rs"] = f"mod view;\n#[cfg({gate})]\nmod tests {{\n}}\n"
    assert faults(tmp_path, files) == [
        "src/lib.rs:2: a test module's body under src: it stands in a file under tests/unit"
    ]


@pytest.mark.parametrize(
    "source,string,file",
    [
        ("src/lib.rs", "../tests/unit/tests.rs", "tests/unit/tests.rs"),
        ("src/main.rs", "../tests/unit/main/tests.rs", "tests/unit/main/tests.rs"),
        (
            "src/bin/replay.rs",
            "../../tests/unit/bin/replay/tests.rs",
            "tests/unit/bin/replay/tests.rs",
        ),
        (
            "src/engine/view.rs",
            "../../tests/unit/engine/view/tests/mod.rs",
            "tests/unit/engine/view/tests/mod.rs",
        ),
        (
            "src/document/operator/mod.rs",
            "../../../tests/unit/document/operator/tests.rs",
            "tests/unit/document/operator/tests.rs",
        ),
    ],
)
def test_the_rules_place_is_counted_from_the_source_file(tmp_path, source, string, file):
    parents = {
        "src/engine/view.rs": {"src/lib.rs": "mod engine;\n", "src/engine/mod.rs": "mod view;\n"},
        "src/document/operator/mod.rs": {
            "src/lib.rs": "mod document;\n",
            "src/document/mod.rs": "mod operator;\n",
        },
    }
    files = {**parents.get(source, {}), source: pointer(string), file: ""}
    assert faults(tmp_path, files) == []


def test_a_root_that_is_not_the_library_takes_a_folder_of_its_own_name(tmp_path):
    files = {"src/main.rs": pointer("../tests/unit/tests.rs"), "tests/unit/tests.rs": ""}
    assert faults(tmp_path, files) == [
        'src/main.rs:1: `mod tests` names "../tests/unit/tests.rs": the rule\'s path is "../tests/unit/main/tests.rs"',
        f"tests/unit/tests.rs: {UNNAMED}",
    ]


def test_a_test_module_inside_an_inline_module_is_a_fault_that_names_the_cure(tmp_path):
    inside = (
        "src/metrics.rs:2: a test module inside the inline module `handles`: that module "
        "becomes a file of its own, and the pointer stands at that file's first level"
    )
    files = {
        "src/lib.rs": "mod metrics;\n",
        "src/metrics.rs": "pub mod handles {\n"
        '    #[cfg(test)]\n    #[path = "../../../tests/unit/metrics/handles/tests.rs"]\n    mod tests;\n}\n',
        "tests/unit/metrics/handles/tests.rs": "",
    }
    lost = f"tests/unit/metrics/handles/tests.rs: {UNNAMED}"
    assert faults(tmp_path / "pointer", files) == [inside, lost]
    # A body there is that one fault, and so is each case and module it holds.
    files["src/metrics.rs"] = (
        "pub mod handles {\n    #[cfg(test)]\n    mod tests {\n        #[test]\n"
        "        fn holds() {}\n        #[cfg(test)]\n        mod deeper {}\n    }\n}\n"
    )
    assert faults(tmp_path / "body", files) == [inside, lost]
    # The cure: the inline module in a file of its own. The test file's place stays.
    files["src/metrics.rs"] = "pub mod handles;\n"
    files["src/metrics/handles.rs"] = pointer("../../tests/unit/metrics/handles/tests.rs")
    assert faults(tmp_path / "lifted", files) == []


def test_a_test_module_without_a_path_attribute_is_named_with_the_rules_path(tmp_path):
    files = dict(VIEW)
    files["src/view.rs"] = "#[cfg(test)]\nmod tests;\n"
    files["src/view/tests.rs"] = ""
    assert faults(tmp_path, files) == [
        'src/view.rs:1: `mod tests` holds no path attribute: the rule\'s is #[path = "../tests/unit/view/tests.rs"]',
        f"tests/unit/view/tests.rs: {UNNAMED}",
    ]


def test_a_pointer_names_a_file_that_stands(tmp_path):
    files = dict(VIEW)
    del files["tests/unit/view/tests.rs"]
    files["tests/unit/other/tests.rs"] = ""
    found = faults(tmp_path, files)
    assert (
        found[0] == "src/view.rs:5: `mod tests` names tests/unit/view/tests.rs, which is no file"
    ), found


def test_a_test_file_that_nothing_names_is_a_fault(tmp_path):
    taken_out = dict(VIEW)
    taken_out["src/view.rs"] = "pub fn width() -> usize {\n    4\n}\n"
    lost = f"tests/unit/view/tests.rs: {UNNAMED}"
    assert faults(tmp_path / "pointer", taken_out) == [lost]
    deleted = dict(VIEW)
    del deleted["src/view.rs"]
    deleted["src/lib.rs"] = ""
    assert faults(tmp_path / "source", deleted) == [lost]
    # A line that lost its test gate is no pointer.
    ungated = dict(VIEW)
    ungated["src/view.rs"] = '#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    assert faults(tmp_path / "gate", ungated) == [lost]


COMPILES_NOTHING = (
    "no target that `cargo test` builds with cfg(test) loads this source file, "
    "so its pointer compiles nothing"
)


def test_a_source_file_that_no_module_names_compiles_no_pointer(tmp_path):
    files = dict(VIEW)
    files["src/lib.rs"] = "// `mod view;` was taken out\n"
    found = faults(tmp_path, files)
    assert found[0].startswith(f"src/view.rs:5: {COMPILES_NOTHING}"), found
    assert found[1].startswith("tests/unit/view/tests.rs: no pointer under src"), found


# The manifest's words for the one target that loads a pointer's source file,
# and whether `cargo test` builds that target with cfg(test).
POINTER_TARGETS = [
    pytest.param('\n[[test]]\nname = "suite"\npath = "src/suite.rs"\n', True, id="a test program"),
    pytest.param('\n[[bench]]\nname = "suite"\npath = "src/suite.rs"\n', False, id="a bench"),
    pytest.param(
        '\n[[bench]]\nname = "suite"\npath = "src/suite.rs"\ntest = true\n',
        True,
        id="a bench whose test key is on",
    ),
    pytest.param('\n[[example]]\nname = "suite"\npath = "src/suite.rs"\n', False, id="an example"),
    pytest.param(
        '\n[[example]]\nname = "suite"\npath = "src/suite.rs"\ntest = true\n',
        True,
        id="an example whose test key is on",
    ),
    pytest.param(
        '\n[[bin]]\nname = "suite"\npath = "src/suite.rs"\ntest = false\n',
        False,
        id="a binary whose test key is off",
    ),
    pytest.param(
        '\n[lib]\npath = "src/suite.rs"\ntest = false\n',
        False,
        id="a library whose test key is off",
    ),
    pytest.param('build = "src/suite.rs"\n', False, id="the build script"),
]


@pytest.mark.parametrize(("target", "compiled"), POINTER_TARGETS)
def test_a_pointer_compiles_where_cargo_test_builds_its_source_file_with_cfg_test(
    tmp_path, target, compiled
):
    files = {
        "Cargo.toml": f'[package]\nname = "pkg"\n{target}',
        "src/lib.rs": "",
        "src/suite.rs": pointer("../tests/unit/suite/tests.rs"),
        "tests/unit/suite/tests.rs": "",
    }
    lost = [
        f"src/suite.rs:1: {COMPILES_NOTHING}: the cases of tests/unit/suite/tests.rs run nowhere",
        f"tests/unit/suite/tests.rs: {UNNAMED}",
    ]
    assert faults(tmp_path, files) == ([] if compiled else lost)


def test_the_walk_follows_a_child_to_the_place_where_the_compiler_looks(tmp_path):
    files = {
        "src/lib.rs": "mod kept;\nmod pointed;\n",
        "src/kept.rs": pointer("../tests/unit/kept/tests/mod.rs"),
        "src/pointed.rs": pointer("../tests/unit/pointed/tests.rs"),
        # A pointer's file owns its folder, whatever its name: its child stands beside it.
        "tests/unit/pointed/tests.rs": "mod beside; // a comment behind the line\n",
        "tests/unit/pointed/beside.rs": "",
        "tests/unit/pointed/tests/beside.rs": "",
        # A body adds its name to the folder, and gives it back where it closes.
        "tests/unit/kept/tests/mod.rs": "mod child;\nmod inner {\n    fn helper() {\n    }\n    mod deep;\n}\n"
        "mod after;\nmod folder;\n"
        'mod r#type;\n#[path = "elsewhere/named.rs"]\nmod by_path;\n',
        "tests/unit/kept/tests/child.rs": "mod below;\n",
        "tests/unit/kept/tests/child/below.rs": "",
        "tests/unit/kept/tests/inner/deep.rs": "",
        "tests/unit/kept/tests/after.rs": "",
        "tests/unit/kept/tests/inner/after.rs": "",
        "tests/unit/kept/tests/folder/mod.rs": "mod leaf;\n",
        "tests/unit/kept/tests/folder/leaf.rs": "",
        "tests/unit/kept/tests/type.rs": "",
        "tests/unit/kept/tests/elsewhere/named.rs": "mod beside_a_path;\n",
        "tests/unit/kept/tests/elsewhere/beside_a_path.rs": "",
        # A file that nothing names gives its own child no name.
        "tests/unit/kept/tests/lost.rs": "mod kid;\n",
        "tests/unit/kept/tests/lost/kid.rs": "",
    }
    assert sorted(fault.split(":")[0] for fault in faults(tmp_path, files)) == [
        "tests/unit/kept/tests/inner/after.rs",
        "tests/unit/kept/tests/lost.rs",
        "tests/unit/kept/tests/lost/kid.rs",
        "tests/unit/pointed/tests/beside.rs",
    ]


def test_a_comment_and_a_string_are_not_read_as_code(tmp_path):
    files = dict(VIEW)
    files["src/view.rs"] = (
        "/// ```\n/// #[test]\n/// fn in_a_doc() {}\n/// ```\n"
        'pub const TEXT: &str = "\n#[cfg(test)]\nmod tests {\n#[test]\n";\n'
        'pub const RAW: &str = r#"\n#[test]\nmod ghost;\n"#;\n'
        "/*\n#[cfg(test)]\nmod tests {\n*/\n"
        "pub const QUOTE: char = '\"';\n"
        # A bracket in a comment behind the gate closes no attribute.
        '#[cfg(test)] // [\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    files["tests/unit/view/tests.rs"] = (
        'const TEXT: &str = "\nmod ghost;\n";\n/* mod ghost;\nmod ghost { */\n// mod ghost;\n'
        "fn lifetime<'a>(text: &'a str) -> &'a str {\n    text\n}\n"
    )
    # The file that only a comment and a string name is compiled by nobody.
    files["tests/unit/view/ghost.rs"] = ""
    assert faults(tmp_path, files) == [f"tests/unit/view/ghost.rs: {UNNAMED}"]


def test_a_case_that_a_macro_quotes_is_no_case_under_src(tmp_path):
    files = dict(VIEW)
    files["src/lib.rs"] = (
        "mod view;\n#[macro_export]\nmacro_rules! cases {\n    ($name:ident) => {\n"
        "        #[test]\n        fn $name() {}\n    };\n}\n"
        "pub const TEXT: &str = stringify!(\n    #[test]\n    fn quoted() {}\n);\n"
    )
    assert faults(tmp_path, files) == []


def test_a_pointer_outside_the_unit_folder_needs_a_test_program_that_loads_its_file(tmp_path):
    files = dict(VIEW)
    files["src/lib.rs"] = (
        'mod view;\n#[cfg(test)]\n#[path = "../tests/common/mod.rs"]\nmod fixtures;\n'
    )
    files["tests/common/mod.rs"] = "pub fn fixture() {}\n"
    alone = faults(tmp_path / "alone", files)
    assert alone == [
        "src/lib.rs:2: `mod fixtures` names tests/common/mod.rs: a pointer outside tests/unit stands only "
        "where a test program of the package loads the same file"
    ]
    files["tests/parity.rs"] = "mod common;\n"
    assert faults(tmp_path / "shared", files) == []


def test_an_include_names_no_file_under_the_unit_folder(tmp_path):
    files = dict(VIEW)
    files["tests/unit/view/tests.rs"] = 'include!("other.rs");\n'
    files["tests/unit/view/other.rs"] = "#[test]\nfn holds() {}\n"
    assert faults(tmp_path, files) == [f"tests/unit/view/other.rs: {UNNAMED}"]


def test_a_main_file_under_the_unit_folder_is_a_test_program_of_its_own(tmp_path):
    files = dict(VIEW)
    files["tests/unit/main.rs"] = ""
    found = faults(tmp_path, files)
    assert found == ["tests/unit/main.rs: cargo reads this file as a test program of its own"]


UNBUILT = "no target of the package loads it, so cargo builds it into nothing"
DISABLED_LOAD = "a never-true cfg disables this load of"
DISABLED_FILE = "a never-true cfg disables this test file"


def test_a_file_under_tests_that_no_target_loads_is_a_fault(tmp_path):
    files = {
        "Cargo.toml": '[package]\nname = "pkg"\nedition = "2021"\n\n[[test]]\nname = "nested"\n'
        'path = "tests/nested/program.rs"\n',
        "tests/parity.rs": "mod common;\n",
        "tests/common/mod.rs": "",
        "tests/document/main.rs": "mod kept;\n",
        "tests/document/kept.rs": "",
        "tests/document/dropped.rs": "",
        "tests/nested/program.rs": "",
        "benches/speed.rs": '#[path = "../tests/shared/slices.rs"]\nmod slices;\n',
        "tests/shared/slices.rs": "",
        "examples/demo/main.rs": '#[path = "../../tests/shared/demo.rs"]\nmod demo;\n',
        "tests/shared/demo.rs": "",
        "tests/unit/lost.rs": "",
    }
    # Without `src`, the unit rule binds nothing: a file under tests/unit is any test file.
    assert faults(tmp_path, files) == [
        f"tests/document/dropped.rs: {UNBUILT}",
        f"tests/unit/lost.rs: {UNBUILT}",
    ]


def test_a_path_attribute_on_an_inline_module_names_its_childrens_folder(tmp_path):
    files = {
        "tests/plugin/main.rs": "mod cases;\n",
        "tests/plugin/cases.rs": '#[path = "../support"]\nmod support {\n    pub mod said;\n'
        "    mod inner {\n        mod deep;\n    }\n}\n",
        "tests/support/said.rs": "",
        "tests/support/inner/deep.rs": "",
        "tests/plugin/cases/support/said.rs": "",
    }
    assert faults(tmp_path, files) == [f"tests/plugin/cases/support/said.rs: {UNBUILT}"]


def test_a_path_attribute_on_a_nested_inline_module_counts_from_its_parents_folder(tmp_path):
    files = {
        "tests/plugin/main.rs": 'mod outer {\n    #[path = "../../shared"]\n    mod inner {\n'
        "        mod said;\n    }\n}\n",
        "tests/shared/said.rs": "",
        "tests/plugin/shared/said.rs": "",
    }
    assert faults(tmp_path, files) == [f"tests/plugin/shared/said.rs: {UNBUILT}"]


# Each way a root reaches a file, or does not: the files, and the expected faults
# (a bare path expects UNBUILT).
LOADS = [
    pytest.param(
        {
            "tests/plain/main.rs": '#[cfg(feature = "extra")]\nmod on;\n#[cfg(unix)]\n'
            "mod outer {\n    mod inner;\n}\n#[cfg(debug_assertions)]\n"
            'std::include!("cases.rs");\nmod gated;\n',
            "tests/plain/on.rs": "",
            "tests/plain/outer/inner.rs": "",
            "tests/plain/cases.rs": "",
            "tests/plain/gated.rs": '#![cfg(feature = "extra")]\nmod deep;\n',
            "tests/plain/gated/deep.rs": "",
        },
        [],
        id="a line loads its file under a cfg that can hold",
    ),
    pytest.param(
        {
            "tests/plain/main.rs": "#[cfg(any())]\nmod off;\n#[cfg(false)]\nmod outer {\n"
            '    mod inner;\n}\n#[cfg(any())]\nstd::include!("cases.rs");\nmod gated;\n',
            "tests/plain/off.rs": "",
            "tests/plain/outer/inner.rs": "",
            "tests/plain/cases.rs": "",
            "tests/plain/gated.rs": "#![cfg(any())]\nmod deep;\n",
            "tests/plain/gated/deep.rs": "",
        },
        [
            f"tests/plain/gated.rs:1: {DISABLED_FILE}",
            f"tests/plain/main.rs:1: {DISABLED_LOAD} tests/plain/off.rs",
            f"tests/plain/main.rs:3: {DISABLED_LOAD} tests/plain/outer/inner.rs",
            f"tests/plain/main.rs:7: {DISABLED_LOAD} tests/plain/cases.rs",
        ],
        id="a never-true cfg on a load line or at a test file's head is a fault",
    ),
    pytest.param(
        {
            "tests/a.rs": "mod common;\n",
            "tests/b.rs": "#[cfg(any())]\nmod common;\n",
            "tests/common/mod.rs": "#[test]\nfn shared() {}\n",
        },
        [f"tests/b.rs:1: {DISABLED_LOAD} tests/common/mod.rs"],
        id="a never-true cfg on a load of a shared file is still a fault",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": '#[cfg_attr(all(), path = "other.rs")]\nmod cases;\n',
            "tests/suite/other.rs": "",
            "tests/suite/cases.rs": "",
        },
        ["tests/suite/cases.rs"],
        id="an always-true cfg_attr path leaves the module's own name unread",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": '#[cfg_attr(all(), path = "missing.rs")]\n#[cfg(any())]\n'
            'mod cases;\ninclude!("cases.rs");\n',
            "tests/suite/cases.rs": "",
        },
        [],
        id="an always-true cfg_attr path on a disabled mod does not mask an included file",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": '#[cfg(any())]\ninclude!("cases.rs");\n'
            '#[cfg_attr(unix, path = "unix.rs")]\n#[cfg_attr(not(unix), path = "other.rs")]\n'
            "mod cases;\n",
            "tests/suite/unix.rs": "",
            "tests/suite/other.rs": "",
            "tests/suite/cases.rs": "",
        },
        [f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"],
        id="complementary cfg_attr paths do not cancel a disabled include of the default file",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": "#[cfg(any(a, b, c, d, e, f, g, h, i))]\n"
            '#[path = "picked.rs"]\nmod cases;\n',
            "tests/suite/picked.rs": "",
            "tests/suite/cases.rs": "",
        },
        ["tests/suite/cases.rs"],
        id="an unconditional path attribute behind many cfg atoms leaves the module name unread",
    ),
    pytest.param(
        {
            "src/lib.rs": "#[cfg(any())]\nmod helper;\n",
            "src/helper.rs": '#[path = "../tests/hidden/cases.rs"]\nmod hidden;\n',
            "tests/hidden/cases.rs": "",
        },
        ["tests/hidden/cases.rs"],
        id="a never-true cfg on a non-test module does not load a test file behind it",
    ),
    pytest.param(
        {
            "tests/all.rs": "mod api;\n",
            "tests/api.rs": "mod common;\n",
            "tests/common.rs": "",
            "tests/api/common.rs": "",
        },
        [],
        id="a file that is a root and a module",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": 'include!("cases.rs");\n// include!("ghost.rs");\n'
            'my_include!("other.rs");\n',
            "tests/suite/cases.rs": "mod deep;\n",
            "tests/suite/deep.rs": "",
            "tests/suite/ghost.rs": "",
            "tests/suite/other.rs": "",
        },
        ["tests/suite/ghost.rs", "tests/suite/other.rs"],
        id="include",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": "mod a;\n",
            "tests/suite/a.rs": 'include!("sub/cases.rs");\n',
            "tests/suite/sub/cases.rs": "mod deep;\n",
            "tests/suite/sub/deep.rs": "",
            "tests/suite/a/deep.rs": "",
            "tests/suite/a/sub/deep.rs": "",
        },
        ["tests/suite/a/deep.rs", "tests/suite/a/sub/deep.rs"],
        id="an include into another folder from a module file",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": "mod a;\n",
            "tests/suite/a.rs": 'include!("cases.rs");\n',
            "tests/suite/cases.rs": "mod deep;\n",
            "tests/suite/deep.rs": "",
            "tests/suite/a/deep.rs": "",
        },
        ["tests/suite/a/deep.rs"],
        id="an include beside a module file",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": 'mod m {\n    include!("sub/x.rs");\n}\n',
            "tests/suite/sub/x.rs": "mod deep;\n",
            "tests/suite/sub/deep.rs": "",
            "tests/suite/m/deep.rs": "",
        },
        ["tests/suite/m/deep.rs"],
        id="an include inside an inline module",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": 'mod m {\n    include!(r"x.rs");\n}\ninclude!(r#"y.rs"#);\n'
            'include!("z\\u{2e}rs");\n#[path = r"w.rs"]\nmod w;\n',
            "tests/suite/x.rs": "",
            "tests/suite/y.rs": "",
            "tests/suite/z.rs": "",
            "tests/suite/w.rs": "",
        },
        [],
        id="a raw or escaped string literal",
    ),
    pytest.param(
        {
            # Each program holds that line alone, so no other line has the file read.
            "tests/one/main.rs": 'include!(/* shared */ "cases.rs");\n',
            "tests/one/cases.rs": "",
            "tests/two/main.rs": 'include /* shared */ ! ("parted.rs");\n',
            "tests/two/parted.rs": "",
            "tests/three/main.rs": "mod /* shared */ kept;\n",
            "tests/three/kept.rs": "",
            "tests/four/main.rs": '#[path = /* shared */ "shared.rs"]\nmod cases;\n',
            "tests/four/shared.rs": "",
            "tests/four/cases.rs": "",
        },
        ["tests/four/cases.rs"],
        id="a comment between the parts of a line",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": 'include! { "braced.rs" }\ninclude!["bracketed.rs"];\n',
            "tests/suite/braced.rs": "",
            "tests/suite/bracketed.rs": "",
        },
        [],
        id="an include in a brace or a square bracket",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": 'const A: &str = stringify!(include!("dead.rs"));\n'
            "const B: &str = core::stringify! { mod gone; };\n"
            'macro_rules! later {\n    () => {\n        mod made;\n        include!("drawn.rs");\n'
            "    };\n}\n",
            "tests/suite/dead.rs": "",
            "tests/suite/gone.rs": "",
            "tests/suite/made.rs": "",
            "tests/suite/drawn.rs": "",
        },
        [
            "tests/suite/dead.rs",
            "tests/suite/drawn.rs",
            "tests/suite/gone.rs",
            "tests/suite/made.rs",
        ],
        id="a line that stringify or the rules of a macro quote",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": "macro_rules! each {\n"
            "    ($($item:item)*) => { $($item)* };\n}\n"
            'each! {\n    mod kept;\n    include!("also.rs");\n}\n',
            "tests/suite/kept.rs": "",
            "tests/suite/also.rs": "",
        },
        [],
        id="a line in the input of any other macro",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": 'include!("shared.inc");\n#[path = "part.in"]\nmod part;\n',
            "tests/suite/shared.inc": "mod deep;\n",
            "tests/suite/deep.rs": "",
            "tests/suite/part.in": "mod below;\n",
            "tests/suite/below.rs": "",
        },
        [],
        id="a file read by its path whatever its name",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": '#[cfg_attr(unix, path = "unix.rs")]\n'
            '#[cfg_attr(windows, path = "windows.rs")]\nmod platform;\n'
            '#[cfg_attr(unix, path = "sys")]\nmod inline {\n    mod deep;\n}\n',
            "tests/suite/unix.rs": "",
            "tests/suite/windows.rs": "",
            "tests/suite/platform.rs": "",
            "tests/suite/sys/deep.rs": "",
            "tests/suite/inline/deep.rs": "",
        },
        [],
        id="each path a cfg_attr gives, and the name where none holds",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": '#[cfg_attr(unix, path = "unix.rs")]\n#[path = "other.rs"]\n'
            "mod platform;\n",
            "tests/suite/unix.rs": "",
            "tests/suite/other.rs": "",
            "tests/suite/platform.rs": "",
        },
        ["tests/suite/platform.rs"],
        id="a path attribute beside a cfg_attr leaves the module's own name unread",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": '#[r#path = "signals.rs"]\nmod channel;\n'
            '#[r#cfg_attr(all(), r#path = "more.rs")]\nmod other;\n',
            "tests/suite/signals.rs": "",
            "tests/suite/more.rs": "",
        },
        [],
        id="a raw identifier names an attribute",
    ),
    pytest.param(
        {
            "tests/suite/main.rs": '#[cfg_attr(path = "lost.rs", allow(dead_code))]\nmod live;\n',
            "tests/suite/live.rs": "",
            "tests/suite/lost.rs": "",
        },
        ["tests/suite/lost.rs"],
        id="a cfg_attr's predicate names no path",
    ),
    pytest.param(
        {
            "Cargo.toml": '[package]\nname = "pkg"\n\n[[test]]\nname = "runner"\n'
            'path = "../runner.rs"\n',
            "../runner.rs": '#[path = "pkg/tests/shared/cases.rs"]\nmod cases;\n',
            "tests/shared/cases.rs": "",
        },
        [],
        id="a path that leaves the package and comes back",
    ),
]

# Each string literal as written, and its value as the compiler reads it.
LITERALS = [
    ('"cases.rs"', "cases.rs"),
    ('"a\\"b.rs" + 1', 'a"b.rs'),
    ('"x\\u{2e}rs"', "x.rs"),
    ('"x\\x2Ers"', "x.rs"),
    ('"a\\\\b\\n\\t"', "a\\b\n\t"),
    ('"a\\\n    b.rs"', "ab.rs"),
    ('r"x\\y.rs"', "x\\y.rs"),
    ('r#"say "x".rs"#', 'say "x".rs'),
    ("cases", None),
    ('"open', None),
]


@pytest.mark.parametrize(("written", "value"), LITERALS)
def test_a_string_literal_is_read_as_the_compiler_reads_it(written, value):
    assert layout.string_at(written, 0) == value


# Each attribute of a `mod` line, the paths it may give the module, and
# whether it gives one under every cfg.
ATTRIBUTES = [
    ('#[path = "a.rs"]', ["a.rs"], True),
    ('#[path = /* why */ r"a.rs"]', ["a.rs"], True),
    ('#[cfg_attr(unix, path = "a.rs")]', ["a.rs"], False),
    ('#[cfg_attr(unix, allow(dead_code), path = "a.rs",)]', ["a.rs"], False),
    ('#[cfg_attr(unix, cfg_attr(test, path = "a.rs"))]', ["a.rs"], False),
    ('#[cfg_attr(all(), path = "a.rs")]', ["a.rs"], True),
    ('#[cfg_attr(all(), cfg_attr(unix, path = "a.rs"))]', ["a.rs"], False),
    ('#[cfg_attr(unix, cfg(any()), path = "off.rs")]', [], False),
    ('#[r#path = "a.rs"]', ["a.rs"], True),
    ('#[r#cfg_attr(unix, r#path = "a.rs")]', ["a.rs"], False),
    ('#[cfg_attr(path = "lost.rs", allow(dead_code))]', [], False),
    ('#[cfg_attr(all(unix, path = "lost.rs"), path = "a.rs")]', ["a.rs"], False),
    ('#[cfg_attr(unix, generated(path = "lost.rs"))]', [], False),
    ('#[generated(path = "lost.rs")]', [], False),
    ('#[doc = "path = \\"lost.rs\\""]', [], False),
]


@pytest.mark.parametrize(("attribute", "paths", "always"), ATTRIBUTES)
def test_a_module_takes_a_path_from_a_path_attribute_alone(attribute, paths, always):
    assert layout.paths_of([attribute]) == (paths, always)


@pytest.mark.parametrize(("files", "expected"), LOADS)
def test_a_file_is_loaded_where_the_compiler_reads_it_from_a_root(tmp_path, files, expected):
    want = [item if ": " in item else f"{item}: {UNBUILT}" for item in expected]
    assert faults(tmp_path, files) == want


NEVER_TRUE_GATES = [
    pytest.param("#[cfg(any())]", id="any-empty"),
    pytest.param("#[cfg(any(),)]", id="trailing-comma"),
    pytest.param("#[cfg(false)]", id="false"),
    pytest.param("#[r#cfg(any())]", id="raw-cfg"),
    pytest.param("#[cfg(all(test, any()))]", id="all-with-any-empty"),
    pytest.param("#[cfg(all(unix, false))]", id="all-with-false"),
    pytest.param("#[cfg(not(all()))]", id="not-all-empty"),
    pytest.param("#[cfg(not(true))]", id="not-true"),
    pytest.param("#[cfg(any(false, any()))]", id="any-of-never-true"),
    pytest.param("#[cfg_attr(all(), cfg(false))]", id="cfg-attr-always-false"),
]


@pytest.mark.parametrize("gate", NEVER_TRUE_GATES)
def test_a_never_true_cfg_on_mod_or_include_is_a_fault(tmp_path, gate):
    mod_files = {
        "tests/suite/main.rs": f"#[allow(dead_code)]\n{gate}\nmod off;\n",
        "tests/suite/off.rs": "",
    }
    assert faults(tmp_path / "mod", mod_files) == [
        f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/off.rs"
    ]
    inc_files = {
        "tests/suite/main.rs": f'{gate}\n::core::include!("cases.rs");\n',
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "include", inc_files) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"
    ]


@pytest.mark.parametrize(
    "call",
    [
        pytest.param('r#include!("cases.rs");', id="bare-raw-include"),
        pytest.param('::core::r#include!("cases.rs");', id="qualified-raw-include"),
    ],
)
def test_a_never_true_cfg_on_a_raw_include_is_a_fault(tmp_path, call):
    files = {
        "tests/suite/main.rs": f"#[cfg(any())]\n{call}\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path, files) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"
    ]


@pytest.mark.parametrize(
    ("head", "line"),
    [
        pytest.param("#![cfg(any())]\n", 1, id="inner-any-empty"),
        pytest.param("#![cfg(any(),)]\n", 1, id="inner-trailing-comma"),
        pytest.param("#![cfg(false)]\n", 1, id="inner-false"),
        pytest.param(
            "//! doc\n#![allow(dead_code)]\n#![r#cfg(false)]\n", 3, id="after-doc-and-attr"
        ),
        pytest.param("#!/usr/bin/env rust\n#![cfg(any())]\n", 2, id="after-shebang"),
        pytest.param("#![cfg(test)]\n#![cfg(not(test))]\n", 2, id="inner-stacked-test-not-test"),
        pytest.param(
            "#![cfg(test,)]\n#![cfg(not(test))]\n", 2, id="inner-trailing-comma-test-not-test"
        ),
        pytest.param("#![cfg(all(test, not(test)))]\n", 1, id="inner-all-test-not-test"),
    ],
)
def test_a_test_file_opening_with_a_never_true_inner_cfg_is_a_fault(tmp_path, head, line):
    files = {"tests/solo.rs": f"{head}#[test]\nfn holds() {{}}\n"}
    assert faults(tmp_path, files) == [f"tests/solo.rs:{line}: {DISABLED_FILE}"]


def test_a_never_true_inner_cfg_in_an_inline_module_or_cfg_attr_path_is_caught(tmp_path):
    inline_files = {
        "tests/suite/main.rs": "mod outer {\n    #![cfg(false)]\n    mod inner;\n}\n",
        "tests/suite/outer/inner.rs": "",
    }
    assert faults(tmp_path / "inline", inline_files) == [
        f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/outer/inner.rs"
    ]
    cfg_attr_files = {
        "tests/suite/main.rs": '#[cfg_attr(any(), path = "off.rs")]\nmod real;\n',
        "tests/suite/real.rs": "",
        "tests/suite/off.rs": "",
    }
    assert faults(tmp_path / "cfg_attr", cfg_attr_files) == [f"tests/suite/off.rs: {UNBUILT}"]
    sibling_dead = {
        "tests/suite/main.rs": '#[cfg_attr(unix, cfg(any()), path = "off.rs")]\nmod real;\n',
        "tests/suite/real.rs": "",
        "tests/suite/off.rs": "",
    }
    assert faults(tmp_path / "cfg_attr_sibling", sibling_dead) == [f"tests/suite/off.rs: {UNBUILT}"]
    always_dead = {
        "tests/suite/main.rs": '#[cfg_attr(all(), cfg(any()), path = "off.rs")]\nmod real;\n',
        "tests/suite/real.rs": "",
        "tests/suite/off.rs": "",
    }
    assert faults(tmp_path / "cfg_attr_always", always_dead) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/off.rs",
        f"tests/suite/real.rs: {UNBUILT}",
    ]


def test_a_contradictory_test_gate_on_a_unit_test_pointer_is_a_fault(tmp_path):
    combined = dict(VIEW)
    combined["src/view.rs"] = (
        '#[cfg(all(test, not(test)))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "combined", combined) == [
        f"src/view.rs:1: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]
    stacked = dict(VIEW)
    stacked["src/view.rs"] = (
        '#[cfg(test)]\n#[cfg(not(test))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "stacked", stacked) == [
        f"src/view.rs:2: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]
    cfg_attr_dead = dict(VIEW)
    cfg_attr_dead["src/view.rs"] = (
        "#[cfg(test)]\n#[cfg_attr(test, cfg(any()))]\n"
        '#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "cfg-attr", cfg_attr_dead) == [
        f"src/view.rs:2: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]


def test_a_contradictory_test_gate_with_trailing_comma_or_inner_cfg_is_a_fault(tmp_path):
    trailing_comma = {
        "tests/suite/main.rs": "#[cfg(test,)]\n#[cfg(not(test))]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "trailing-comma", trailing_comma) == [
        f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"
    ]
    inline_inner = {
        "tests/suite/main.rs": "mod outer {\n    #![cfg(test)]\n    #[cfg(not(test))]\n"
        "    mod inner;\n}\n",
        "tests/suite/outer/inner.rs": "",
    }
    assert faults(tmp_path / "inline-inner", inline_inner) == [
        f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/outer/inner.rs"
    ]
    file_inner = {
        "tests/suite/main.rs": "#![cfg(test)]\n#[cfg(not(test))]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "file-inner", file_inner) == [
        f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"
    ]


def test_file_level_not_test_guard_contradicts_test_gated_item(tmp_path):
    for name, gate in [("plain", "#[cfg(test)]"), ("trailing-comma", "#[cfg(test,)]")]:
        files = {
            "src/lib.rs": (
                f'#![cfg(not(test))]\n{gate}\n#[path = "../tests/unit/cases.rs"]\nmod cases;\n'
            ),
            "tests/unit/cases.rs": "#[test]\nfn holds() {}\n",
        }
        assert faults(tmp_path / name, files) == [
            f"src/lib.rs:1: {DISABLED_LOAD} tests/unit/cases.rs"
        ]
    file_dead = {
        "tests/suite/main.rs": "#![cfg(any())]\n#[cfg(test)]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "file-dead", file_dead) == [f"tests/suite/main.rs:1: {DISABLED_FILE}"]
    file_contradictory = {
        "tests/suite/main.rs": "#![cfg(test)]\n#![cfg(not(test))]\n#[cfg(test)]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "file-contradictory", file_contradictory) == [
        f"tests/suite/main.rs:2: {DISABLED_FILE}"
    ]


def test_inferred_test_context_propagates_to_cfg_attr_path_resolution(tmp_path):
    repro = {
        "tests/suite/main.rs": (
            '#![cfg(test)]\n#[cfg_attr(test, path = "missing.rs", cfg(any()))]\n'
            'mod cases;\ninclude!("cases.rs");\n'
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "repro", repro) == []
    without_include = {
        "tests/suite/main.rs": (
            '#![cfg(test)]\n#[cfg_attr(test, path = "missing.rs", cfg(any()))]\nmod cases;\n'
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "without-include", without_include) == [
        f"tests/suite/cases.rs: {UNBUILT}"
    ]
    wrong_target = {
        "tests/suite/main.rs": (
            '#![cfg(test)]\n#[cfg_attr(test, path = "real.rs")]\n'
            '#[cfg(not(test))]\nmod cases;\ninclude!("cases.rs");\n'
        ),
        "tests/suite/real.rs": "",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "wrong-target", wrong_target) == [
        f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/real.rs"
    ]
    nested_cfg_attr = {
        "tests/suite/main.rs": (
            '#![cfg(test)]\n#[cfg_attr(test, cfg_attr(test, path = "missing.rs"), cfg(any()))]\n'
            'mod cases;\ninclude!("cases.rs");\n'
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "nested-cfg-attr", nested_cfg_attr) == []
    inline_path = {
        "tests/suite/main.rs": (
            '#![cfg(test)]\n#[cfg_attr(test, path = "missing")]\n'
            'mod sub {\n    #[cfg(any())]\n    mod cases;\n}\ninclude!("sub/cases.rs");\n'
        ),
        "tests/suite/sub/cases.rs": "",
    }
    assert faults(tmp_path / "inline-path", inline_path) == []
    sibling_not_test = {
        "tests/suite/main.rs": (
            '#![cfg(test)]\n#[cfg_attr(unix, cfg(not(test)), path = "off.rs")]\nmod real;\n'
        ),
        "tests/suite/real.rs": "",
        "tests/suite/off.rs": "",
    }
    assert faults(tmp_path / "sibling-not-test", sibling_not_test) == [
        f"tests/suite/off.rs: {UNBUILT}"
    ]


def test_a_never_true_cfg_is_flagged_locally_even_when_another_load_reaches_the_file(tmp_path):
    files = dict(VIEW)
    files["tests/unit/view/tests.rs"] = "mod a;\nmod b;\n"
    files["tests/unit/view/a.rs"] = '#[path = "shared.rs"]\nmod shared;\n'
    files["tests/unit/view/b.rs"] = '#[cfg(any())]\n#[path = "shared.rs"]\nmod shared;\n'
    files["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "sibling", files) == [
        f"tests/unit/view/b.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]
    twin = dict(VIEW)
    twin["src/view.rs"] = (
        pointer("../tests/unit/view/tests.rs")
        + '#[cfg(all(test, not(test)))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "twin-pointer", twin) == [
        f"src/view.rs:4: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]
    twin_contradicting_inner = dict(VIEW)
    twin_contradicting_inner["src/view.rs"] = (
        '#[cfg(all(test, not(test)))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
        '#[cfg(all(test, unix))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    twin_contradicting_inner["tests/unit/view/tests.rs"] = (
        "#![cfg(not(unix))]\n#[test]\nfn width_is_four() {}\n"
    )
    assert faults(tmp_path / "twin-contradicting-inner", twin_contradicting_inner) == [
        f"src/view.rs:1: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]
    beside_not_test = dict(VIEW)
    beside_not_test["tests/unit/view/tests.rs"] = (
        "#[cfg(any())]\nmod shared;\n#[cfg(not(test))]\nmod shared;\n"
    )
    beside_not_test["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "beside-not-test", beside_not_test) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]


def test_outer_and_inner_never_true_cfgs_are_both_reported(tmp_path):
    suite = {
        "tests/suite/main.rs": "#[cfg(any())]\nmod a;\n",
        "tests/suite/a.rs": "#![cfg(any())]\n#[test]\nfn x() {}\n",
    }
    assert faults(tmp_path / "suite", suite) == [
        f"tests/suite/a.rs:1: {DISABLED_FILE}",
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/a.rs",
    ]
    unit = dict(VIEW)
    unit["src/view.rs"] = (
        '#[cfg(all(test, any()))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    unit["tests/unit/view/tests.rs"] = "#![cfg(false)]\n#[test]\nfn x() {}\n"
    assert faults(tmp_path / "unit", unit) == [
        f"src/view.rs:1: {DISABLED_LOAD} tests/unit/view/tests.rs",
        f"tests/unit/view/tests.rs:1: {DISABLED_FILE}",
    ]


def test_cfg_not_test_source_and_conditional_pointer_path_keep_base_behavior(tmp_path):
    replaced = {
        "src/lib.rs": "#[cfg(not(test))]\nmod view;\n"
        '#[cfg(test)]\n#[path = "../tests/unit/view/mod.rs"]\nmod view;\n',
        "src/view.rs": "pub fn width() -> usize {\n    4\n}\n\n"
        + pointer("../tests/unit/view/tests.rs"),
        "tests/unit/view/mod.rs": "mod tests;\n",
        "tests/unit/view/tests.rs": "#[test]\nfn width_is_four() {}\n",
    }
    assert faults(tmp_path / "replaced", replaced) == []
    conditional_shared = dict(VIEW)
    conditional_shared["src/lib.rs"] = (
        'mod view;\n#[cfg(test)]\n#[cfg_attr(test, path = "../tests/common/mod.rs")]\nmod common;\n'
    )
    conditional_shared["tests/it.rs"] = "#[cfg(not(test))]\nmod common;\n"
    conditional_shared["tests/common/mod.rs"] = "pub fn fixture() {}\n"
    assert faults(tmp_path / "conditional-shared", conditional_shared) == [
        'src/lib.rs:2: `mod common` holds no path attribute: the rule\'s is #[path = "../tests/unit/common.rs"]'
    ]


def test_a_never_true_cfg_on_a_unit_test_pointer_or_file_is_a_fault(tmp_path):
    all_false = dict(VIEW)
    all_false["src/view.rs"] = (
        '#[cfg(all(test, any()))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "pointer-all", all_false) == [
        f"src/view.rs:1: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]
    stacked = dict(VIEW)
    stacked["src/view.rs"] = (
        '#[cfg(test)]\n#[cfg(false)]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "pointer-stacked", stacked) == [
        f"src/view.rs:2: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]
    inner = dict(VIEW)
    inner["tests/unit/view/tests.rs"] = "#![cfg(false)]\n#[test]\nfn width_is_four() {}\n"
    assert faults(tmp_path / "unit-inner", inner) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_FILE}"
    ]
    child = dict(VIEW)
    child["tests/unit/view/tests.rs"] = "#[cfg(any())]\nmod sub;\n"
    child["tests/unit/view/sub.rs"] = "#[test]\nfn sub() {}\n"
    assert faults(tmp_path / "unit-child", child) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/sub.rs"
    ]
    dead_parent = dict(VIEW)
    dead_parent["src/lib.rs"] = "#[cfg(any())]\nmod view;\n"
    found = faults(tmp_path / "dead-parent", dead_parent)
    assert found[0].startswith(f"src/view.rs:5: {COMPILES_NOTHING}"), found
    assert found[1] == f"tests/unit/view/tests.rs: {UNNAMED}", found
    dead_source = dict(VIEW)
    dead_source["src/view.rs"] = "#![cfg(any())]\n" + VIEW["src/view.rs"]
    found = faults(tmp_path / "dead-source", dead_source)
    assert found[0].startswith(f"src/view.rs:6: {COMPILES_NOTHING}"), found
    assert found[1] == f"tests/unit/view/tests.rs: {UNNAMED}", found


@pytest.mark.parametrize(
    "gate",
    [
        "#[cfg(all())]",
        "#[cfg(true)]",
        "#[cfg(not(false))]",
        "#[cfg(not(any()))]",
        "#[cfg(any(false, test))]",
        '#[cfg(feature = "false")]',
        "#[cfg_attr(unix, cfg(any()))]",
    ],
)
def test_a_cfg_that_can_hold_still_loads_its_test_file(tmp_path, gate):
    files = {
        "tests/suite/main.rs": f"{gate}\nmod kept;\n",
        "tests/suite/kept.rs": "",
    }
    assert faults(tmp_path, files) == []


def test_a_never_true_cfg_on_non_test_code_or_missing_file_is_not_a_fault(tmp_path):
    files = {
        "src/lib.rs": "#[cfg(any())]\nmod dead_product;\n",
        "src/dead_product.rs": "pub fn unused() {}\n",
        "tests/suite/main.rs": "#[cfg(any())]\nmod empty {\n    fn helper() {}\n}\n"
        "#[cfg(false)]\nmod missing;\n",
    }
    assert faults(tmp_path / "non-test", files) == []
    dead_lib = {
        "src/lib.rs": '#![cfg(any())]\n#[path = "../tests/hidden/cases.rs"]\nmod hidden;\n',
        "tests/hidden/cases.rs": "",
    }
    assert faults(tmp_path / "dead-lib", dead_lib) == [f"tests/hidden/cases.rs: {UNBUILT}"]


# A manifest under `tests`, and whether it makes its folder a package of its own.
NESTED = [
    pytest.param('[package]\nname = "inner"\n', True, id="a package"),
    pytest.param('[project]\nname = "inner"\n', True, id="a package by the older name"),
    pytest.param("[workspace]\nmembers = []\n", False, id="a workspace alone"),
]


@pytest.mark.parametrize(("manifest", "package"), NESTED)
def test_only_a_package_nested_under_tests_holds_its_own_files(tmp_path, manifest, package):
    inner = "tests/fixtures/inner"
    files = {
        f"{inner}/Cargo.toml": manifest,
        f"{inner}/beside.rs": "",
        f"{inner}/tests/program.rs": "",
    }
    # Without a package nothing builds either file, and each is a fault once.
    unbuilt = [] if package else ["beside.rs", "tests/program.rs"]
    assert faults(tmp_path, files) == [f"{inner}/{path}: {UNBUILT}" for path in unbuilt]


CACHE_TAG = "Signature: 8a477f597d28d172789f06886806bc55\n"
# Each tree and the files the check reports in it: the walk passes by what tools write.
WALKED = [
    pytest.param(
        {
            "tests/.fixtures/inner/Cargo.toml": '[package]\nname = "inner"\n',
            "tests/.fixtures/inner/src/lib.rs": "",
            "tests/.old/lost.rs": "",
            "tests/fixtures/lost.rs": "",
        },
        ["tests/fixtures/lost.rs"],
        id="a folder whose name begins with a dot",
    ),
    pytest.param(
        {
            "tests/fixtures/Cargo.toml": "[workspace]\n",
            "tests/fixtures/target/debug/build/out/generated.rs": "",
            "tests/fixtures/lost.rs": "",
        },
        ["tests/fixtures/lost.rs"],
        id="the build output beside a manifest",
    ),
    pytest.param(
        {
            "target/package/dep-0.1.0/Cargo.toml": '[package]\nname = "dep"\n',
            "target/package/dep-0.1.0/tests/fixtures/lost.rs": "",
        },
        [],
        id="the build output beside the package's manifest",
    ),
    pytest.param(
        {
            "tests/target/CACHEDIR.TAG": CACHE_TAG,
            "tests/target/debug/build/pkg/out/groups.rs": "",
            "tests/fixtures/lost.rs": "",
        },
        ["tests/fixtures/lost.rs"],
        id="the tagged build output away from a manifest",
    ),
    pytest.param(
        {
            **VIEW,
            "tests/unit/build-cache/CACHEDIR.TAG": CACHE_TAG,
            "tests/unit/build-cache/debug/build/pkg/out/groups.rs": "",
            "tests/unit/build-cache/package/dep-0.1.0/Cargo.toml": '[package]\nname = "dep"\n',
            "tests/unit/build-cache/package/dep-0.1.0/tests/fixtures/lost.rs": "",
        },
        [],
        id="the tagged build output under unit tests",
    ),
    pytest.param(
        {
            "tests/build-cache/debug/.cargo-lock": "",
            "tests/build-cache/debug/build/pkg/out/groups.rs": "",
            "tests/build-cache/lost.rs": "",
        },
        ["tests/build-cache/lost.rs"],
        id="the build profile with a lock and no tag",
    ),
    pytest.param(
        {"tests/web/node_modules/dep/lost.rs": "", "tests/web/__pycache__/lost.rs": ""},
        [],
        id="what other tools install",
    ),
    pytest.param(
        {
            "tests/controller/main.rs": "mod target;\n",
            "tests/controller/target/mod.rs": "mod pick;\n",
            "tests/controller/target/pick.rs": "",
            "tests/controller/target/lost.rs": "",
        },
        ["tests/controller/target/lost.rs"],
        id="a module folder named target",
    ),
    pytest.param(
        {
            "tests/target/CACHEDIR.TAG": "a fixture\n",
            "tests/target/main.rs": "",
            "tests/target/lost.rs": "",
        },
        ["tests/target/lost.rs"],
        id="a test program named target with a file named CACHEDIR.TAG",
    ),
]


@pytest.mark.parametrize(("files", "unbuilt"), WALKED)
def test_the_walk_passes_by_what_tools_write_and_enters_the_rest(tmp_path, files, unbuilt):
    assert faults(tmp_path, files) == [f"{path}: {UNBUILT}" for path in unbuilt]


def test_a_manifest_that_does_not_parse_stops_the_check_with_its_path(tmp_path):
    files = {"tests/fixtures/inner/Cargo.toml": "[package\n"}
    with pytest.raises(SystemExit, match="inner/Cargo.toml: the check cannot parse"):
        faults(tmp_path, files)


def test_a_manifest_that_declares_no_package_makes_no_package(tmp_path):
    files = {
        "Cargo.toml": '[workspace]\nmembers = ["member"]\n',
        "member/Cargo.toml": '[package]\nname = "member"\n\n[[test]]\nname = "shared"\n'
        'path = "../tests/shared.rs"\n',
        "tests/shared.rs": "",
    }
    # A workspace's manifest declares no package, so its `tests` folder is no package's.
    assert faults(tmp_path, files) == []


PACKAGE = '[package]\nname = "pkg"\nversion = "0.1.0"\n'
EDITION = PACKAGE + 'edition = "2021"\n'
# Each package: its manifest, its files, and the paths of its targets as `cargo metadata` gives them.
TARGETS = [
    pytest.param(
        EDITION,
        [
            "src/lib.rs",
            "src/main.rs",
            "src/bin/a.rs",
            "src/bin/b/main.rs",
            "tests/t.rs",
            "tests/u/main.rs",
            "tests/u/child.rs",
            "benches/s.rs",
            "examples/e.rs",
            "build.rs",
        ],
        [
            "benches/s.rs",
            "build.rs",
            "examples/e.rs",
            "src/bin/a.rs",
            "src/bin/b/main.rs",
            "src/lib.rs",
            "src/main.rs",
            "tests/t.rs",
            "tests/u/main.rs",
        ],
        id="each-kind-found-by-itself",
    ),
    pytest.param(
        EDITION,
        ["src/lib.rs", "tests/.hidden.rs", "tests/.folder/main.rs"],
        ["src/lib.rs"],
        id="a-name-that-begins-with-a-dot-is-not-found",
    ),
    pytest.param(
        EDITION + "autolib = false\nautobins = false\nautotests = false\nautobenches = false\n"
        'autoexamples = false\n\n[[test]]\nname = "named"\n',
        [
            "src/lib.rs",
            "src/main.rs",
            "src/bin/a.rs",
            "tests/t.rs",
            "tests/named/main.rs",
            "benches/s.rs",
            "examples/e.rs",
        ],
        ["tests/named/main.rs"],
        id="each-auto-key-off",
    ),
    pytest.param(
        EDITION + "autolib = false\n\n[lib]\n",
        ["src/lib.rs", "src/main.rs"],
        ["src/lib.rs", "src/main.rs"],
        id="a-named-library-with-autolib-off",
    ),
    pytest.param(
        EDITION + '\n[[test]]\nname = "foo"\npath = "tests/foo/real.rs"\n\n[[bin]]\nname = "pkg"\n'
        'path = "src/other.rs"\n\n[[test]]\nname = "x"\npath = "tests/a.rs"\n',
        [
            "src/lib.rs",
            "src/main.rs",
            "src/other.rs",
            "src/bin/y.rs",
            "tests/foo.rs",
            "tests/foo/real.rs",
            "tests/a.rs",
            "tests/kept.rs",
        ],
        [
            "src/bin/y.rs",
            "src/lib.rs",
            "src/other.rs",
            "tests/a.rs",
            "tests/foo/real.rs",
            "tests/kept.rs",
        ],
        id="a-named-target-hides-what-is-found-by-its-name-or-path",
    ),
    pytest.param(
        EDITION + '\n[[bin]]\nname = "pkg"\n\n[[test]]\nname = "t"\n',
        ["src/main.rs", "src/bin/y.rs", "tests/t/main.rs", "tests/k.rs"],
        ["src/bin/y.rs", "src/main.rs", "tests/k.rs", "tests/t/main.rs"],
        id="a-target-without-a-path-stands-where-it-is-found",
    ),
    pytest.param(
        EDITION + '\n[lib]\npath = "./src/lib.rs"\n\n[[test]]\nname = "a"\n'
        "path = './tests/x/a.rs'\n\n[[test]]\n"
        'name = "b"\npath = "tests/../tests/x/b.rs"\n',
        ["src/lib.rs", "tests/x/a.rs", "tests/x/b.rs"],
        ["src/lib.rs", "tests/x/a.rs", "tests/x/b.rs"],
        id="a-path-is-read-as-toml-and-as-a-path",
    ),
    pytest.param(
        EDITION + '\n[[test]]\nname = "t"\npath = "..hidden/t.rs"\n\n[[test]]\nname = "out"\n'
        'path = "../outside.rs"\n',
        ["src/lib.rs", "..hidden/t.rs"],
        ["../outside.rs", "..hidden/t.rs", "src/lib.rs"],
        id="a-path-that-begins-with-two-dots",
    ),
    pytest.param(
        EDITION,
        ["src/lib.rs", "build.rs"],
        ["build.rs", "src/lib.rs"],
        id="the-build-script-found-by-itself",
    ),
    pytest.param(
        EDITION + 'build = "tools/generate.rs"\n',
        ["src/lib.rs", "build.rs", "tools/generate.rs"],
        ["src/lib.rs", "tools/generate.rs"],
        id="the-build-script-at-its-path",
    ),
    pytest.param(
        EDITION + "build = false\n",
        ["src/lib.rs", "build.rs"],
        ["src/lib.rs"],
        id="no-build-script",
    ),
    pytest.param(
        PACKAGE + '\n[[test]]\nname = "a"\n\n[[bench]]\nname = "a"\n',
        ["src/lib.rs", "tests/a.rs", "tests/b.rs", "benches/a.rs", "benches/b.rs", "examples/e.rs"],
        ["benches/a.rs", "examples/e.rs", "src/lib.rs", "tests/a.rs"],
        id="2015-a-named-target-turns-finding-off-for-its-kind",
    ),
    pytest.param(
        PACKAGE + 'autotests = true\n\n[[test]]\nname = "a"\n',
        ["src/lib.rs", "tests/a.rs", "tests/b.rs"],
        ["src/lib.rs", "tests/a.rs", "tests/b.rs"],
        id="2015-an-auto-key-turns-finding-on",
    ),
    pytest.param(
        "test = []\n\n" + PACKAGE,
        ["src/lib.rs", "tests/b.rs"],
        ["src/lib.rs"],
        id="2015-an-empty-list-turns-finding-off",
    ),
    pytest.param(
        PACKAGE + "edition.workspace = true\n\n[workspace]\n\n[workspace.package]\n"
        'edition = "2015"\n\n[[test]]\nname = "a"\n',
        ["src/lib.rs", "tests/a.rs", "tests/b.rs"],
        ["src/lib.rs", "tests/a.rs"],
        id="2015-read-from-the-workspace",
    ),
    pytest.param(
        PACKAGE + '\n[lib]\nname = "named"\n',
        ["src/named.rs"],
        ["src/named.rs"],
        id="2015-a-library-at-its-name",
    ),
    pytest.param(
        PACKAGE + '\n[[bin]]\nname = "x"\n',
        ["src/x.rs"],
        ["src/x.rs"],
        id="2015-a-binary-at-its-name-without-a-library",
    ),
    pytest.param(
        PACKAGE + '\n[[bin]]\nname = "x"\n',
        ["src/lib.rs", "src/x.rs", "src/bin/main.rs"],
        ["src/bin/main.rs", "src/lib.rs"],
        id="2015-a-binary-at-the-bin-folders-main",
    ),
    pytest.param(
        PACKAGE + '\n[[bench]]\nname = "bench"\n',
        ["src/lib.rs", "src/bench.rs"],
        ["src/bench.rs", "src/lib.rs"],
        id="2015-the-bench-named-bench",
    ),
    pytest.param(
        '[project]\nname = "pkg"\nversion = "0.1.0"\nedition = "2021"\n',
        ["src/lib.rs", "tests/a.rs"],
        ["src/lib.rs", "tests/a.rs"],
        id="the-package-table-by-its-older-name",
    ),
    pytest.param(
        EDITION,
        ["src/lib.rs", "other/main.rs", "tests/link -> ../other"],
        ["src/lib.rs"],
        id="a-link-to-a-folder-is-not-found",
    ),
    pytest.param(
        EDITION + '\n[[test]]\nname = "x"\npath = "{folder}/tests/a.rs"\n',
        ["src/lib.rs", "tests/a.rs"],
        ["src/lib.rs", "tests/a.rs"],
        id="a-written-path-hides-what-is-found-where-both-join-to-one-path",
    ),
    pytest.param(
        PACKAGE + 'autobins = true\n\n[[bin]]\nname = "x"\n',
        ["src/lib.rs", "src/main.rs"],
        ["src/lib.rs", "src/main.rs", "src/main.rs"],
        id="2015-a-path-that-cargo-looks-up-hides-nothing",
    ),
    pytest.param(
        EDITION + "build = true\n",
        ["src/lib.rs"],
        ["build.rs", "src/lib.rs"],
        id="the-build-script-turned-on-without-its-file",
    ),
]


def package_of(root, manifest, files):
    """The package `pkg` under `root`, alone in its workspace, with empty files.
    A file written `name -> target` is a link, and `{folder}` in the manifest
    is the package's folder."""
    package = root / "pkg"
    for file in files:
        name, _, target = file.partition(" -> ")
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        if target:
            (package / name).symlink_to(target)
        else:
            (package / name).write_text("")
    workspace = "" if "\n[workspace]\n" in manifest else "\n[workspace]\n"
    manifest = manifest.replace("{folder}", package.as_posix())
    (package / "Cargo.toml").write_text(manifest + workspace)
    return package


# Each package: its manifest, its files, and the paths of the targets that
# `cargo test` builds with cfg(test).
TESTED = [
    pytest.param(
        EDITION,
        ["src/lib.rs", "src/main.rs", "tests/t.rs", "benches/b.rs", "examples/e.rs", "build.rs"],
        ["src/lib.rs", "src/main.rs", "tests/t.rs"],
        id="each-kind-by-default",
    ),
    pytest.param(
        EDITION + '\n[lib]\ntest = false\n\n[[bin]]\nname = "pkg"\ntest = false\n\n'
        '[[test]]\nname = "t"\ntest = false\n\n[[bench]]\nname = "b"\ntest = true\n\n'
        '[[example]]\nname = "e"\ntest = true\n',
        ["src/lib.rs", "src/main.rs", "tests/t.rs", "benches/b.rs", "examples/e.rs"],
        ["benches/b.rs", "examples/e.rs"],
        id="each-test-key-turned",
    ),
]


def targets(package, tested=False):
    """The paths of the package's targets as the check reads them, sorted;
    where `tested`, only those that `cargo test` builds with cfg(test)."""
    return sorted(
        target.path for target in layout.targets_of(package) if target.tested or not tested
    )


def targets_by_cargo(package, tested=False):
    """The paths of the targets of each package that `cargo metadata` reads from
    this one's manifest, by each one's folder, sorted; None where it cannot.
    Where `tested`, only those that `cargo test` builds with cfg(test)."""
    manifest = str(package / "Cargo.toml")
    command = [CARGO, "metadata", "--no-deps", "--offline", "--format-version", "1"]
    run = subprocess.run(
        [*command, "--manifest-path", manifest], capture_output=True, text=True, check=False
    )
    if run.returncode:
        return None
    found = {}
    for member in json.loads(run.stdout)["packages"]:
        folder = os.path.realpath(Path(member["manifest_path"]).parent)
        found[folder] = sorted(
            os.path.relpath(os.path.realpath(target["src_path"]), folder)
            for target in member["targets"]
            if target["test"] or not tested
        )
    return found


@pytest.mark.parametrize(("manifest", "files", "expected"), TARGETS)
def test_the_check_finds_each_target_where_cargo_does(tmp_path, manifest, files, expected):
    assert targets(package_of(tmp_path, manifest, files)) == expected


@needs_cargo
@pytest.mark.parametrize(("manifest", "files", "expected"), TARGETS)
def test_cargo_finds_each_target_where_the_table_says(tmp_path, manifest, files, expected):
    package = package_of(tmp_path, manifest, files)
    assert targets_by_cargo(package)[os.path.realpath(package)] == expected


@pytest.mark.parametrize(("manifest", "files", "expected"), TESTED)
def test_the_check_knows_which_targets_cargo_test_builds_with_cfg_test(
    tmp_path, manifest, files, expected
):
    assert targets(package_of(tmp_path, manifest, files), tested=True) == expected


@needs_cargo
@pytest.mark.parametrize(("manifest", "files", "expected"), TESTED)
def test_cargo_test_builds_with_cfg_test_the_targets_the_table_says(
    tmp_path, manifest, files, expected
):
    package = package_of(tmp_path, manifest, files)
    assert targets_by_cargo(package, tested=True)[os.path.realpath(package)] == expected


def test_a_file_dropped_from_the_document_programs_mod_list_is_a_fault(tmp_path):
    crate = ROOT / "crates" / "grand_central"
    files = {"Cargo.toml": (crate / "Cargo.toml").read_text()}
    for path in sorted((crate / "tests" / "document").glob("*.rs")):
        files[f"tests/document/{path.name}"] = path.read_text()
    assert faults(tmp_path / "whole", files) == []
    program = files["tests/document/main.rs"]
    assert "\nmod signals;\n" in program
    files["tests/document/main.rs"] = program.replace("\nmod signals;\n", "\n")
    assert faults(tmp_path / "dropped", files) == [f"tests/document/signals.rs: {UNBUILT}"]


def test_the_script_prints_each_fault_and_ends_with_one(tmp_path, capsys):
    files = dict(VIEW)
    files["tests/unit/lost.rs"] = ""
    files["tests/unit/lost_too.rs"] = ""
    faults(tmp_path, files)
    assert layout.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("pkg/tests/unit/lost.rs: no pointer under src"), out
    assert out[1].startswith("pkg/tests/unit/lost_too.rs: no pointer under src"), out
    assert out[2].startswith("2 faults of the test layout") and len(out) == 3, out
    (tmp_path / "pkg" / "tests" / "unit" / "lost_too.rs").unlink()
    assert layout.main([str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines()[-1].startswith("1 fault of the test layout")
    (tmp_path / "pkg" / "tests" / "unit" / "lost.rs").unlink()
    assert layout.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out == ""


def test_the_script_with_no_argument_reads_the_folder_that_holds_its_folder(tmp_path):
    # The hook hands the script no argument.
    files = dict(VIEW)
    files["tests/unit/lost.rs"] = ""
    faults(tmp_path, files)
    copy = tmp_path / "scripts" / "check_unit_test_layout.py"
    copy.parent.mkdir()
    copy.write_text(Path(layout.__file__).read_text())
    run = subprocess.run(
        [sys.executable, str(copy)],
        cwd=tmp_path.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run
    assert run.stdout.startswith("pkg/tests/unit/lost.rs: no pointer under src"), run.stdout


def test_the_script_runs_where_python_has_no_tomllib(tmp_path):
    # Python 3.9 and 3.10 have no tomllib; there the hook installs tomli.
    script = Path(layout.__file__)
    ast.parse(script.read_text(), feature_version=(3, 9))
    faults(tmp_path, {"tests/lost/inner.rs": ""})
    # From Python 3.11 on, the run hides tomllib and stands it in for tomli.
    hide = (
        "import runpy, sys\n"
        "try:\n"
        "    import tomllib\n"
        "    sys.modules['tomli'], sys.modules['tomllib'] = tomllib, None\n"
        "except ImportError:\n"
        "    pass\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", hide, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run
    assert run.stdout.startswith(f"pkg/tests/lost/inner.rs: {UNBUILT}"), run.stdout


def test_the_repositorys_own_tree_holds_the_layout():
    # A walk that binds no package finds no fault either: the package that
    # holds the rule today is bound.
    bound = [
        package
        for package in layout.packages(ROOT)
        if (package / layout.UNIT).is_dir() and (package / "src").is_dir()
    ]
    assert ROOT / "crates" / "grand_central" in bound, bound
    assert layout.check(ROOT) == []


def standing_alone(package, folder):
    """A copy of the package in `folder`, out of every workspace and without its
    dependencies, for a package that cargo cannot read where it stands."""
    shutil.copytree(package, folder, ignore=shutil.ignore_patterns("target"))
    tables = re.split(r"(?m)^(?=\[)", (folder / "Cargo.toml").read_text())
    kept = [table for table in tables if not re.match(r"\[[^\]]*(dependencies|workspace)", table)]
    (folder / "Cargo.toml").write_text("".join(kept) + "\n[workspace]\n")
    return folder


@needs_cargo
@pytest.mark.parametrize("tested", [False, True])
def test_the_check_finds_the_targets_cargo_does_in_every_package_of_the_tree(tmp_path, tested):
    read = {}
    ours = {}
    theirs = {}
    for package in layout.packages(ROOT):
        label = package.relative_to(ROOT).as_posix()
        folder = os.path.realpath(package)
        if folder not in read:
            found = targets_by_cargo(package, tested)
            if found is None:
                copy = standing_alone(package, tmp_path / label)
                found = {folder: targets_by_cargo(copy, tested)[os.path.realpath(copy)]}
            read.update(found)
        ours[label] = targets(package, tested)
        theirs[label] = read[folder]
    assert ours == theirs


def test_the_hook_set_runs_the_script_and_the_hosted_job_does_not_skip_it():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hooks = [hook for repo in config["repos"] if repo["repo"] == "local" for hook in repo["hooks"]]
    hook = next(hook for hook in hooks if hook["id"] == "unit-test-layout")
    assert hook["entry"] == "python scripts/check_unit_test_layout.py"
    assert hook["language"] == "python"
    assert hook["additional_dependencies"] == ["tomli"]
    assert hook["pass_filenames"] is False
    # A manifest decides which targets build a test file.
    assert hook["types_or"] == ["rust", "toml"]
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "pr-test-rust.yml").read_text())
    steps = workflow["jobs"]["pre-commit"]["steps"]
    step = next(step for step in steps if step.get("name") == "Run pre-commit checks")
    assert "unit-test-layout" not in step["env"]["SKIP"].split(",")
    assert "--all-files" in step["run"]


@pytest.mark.parametrize(
    "gate",
    [
        "r#test",
        "r#all(r#test)",
        'r#all(r#test, feature = "a")',
        "r#any(r#test)",
        "r#not(r#not(r#test))",
        "any(false, r#test)",
        "r#not(r#any(r#not(r#test), unix))",
    ],
)
def test_raw_identifier_and_equivalent_test_gates_are_caught_under_src(tmp_path, gate):
    files = dict(VIEW)
    files["src/lib.rs"] = f"mod view;\n#[cfg({gate})]\nmod tests {{\n}}\n"
    assert faults(tmp_path, files) == [
        "src/lib.rs:2: a test module's body under src: it stands in a file under tests/unit"
    ]


@pytest.mark.parametrize(
    "gate",
    [
        "r#not(r#test)",
        'r#any(r#test, feature = "test-util")',
        "any(r#false, r#test)",
        "all(unix, not(unix))",
        "any()",
        "false",
    ],
)
def test_raw_product_and_dead_non_test_gates_are_not_test_modules_under_src(tmp_path, gate):
    files = dict(VIEW)
    files["src/lib.rs"] = f"mod view;\n#[cfg({gate})]\nmod support {{\n    fn helper() {{}}\n}}\n"
    assert faults(tmp_path, files) == []


def test_raw_identifier_cfg_predicates_and_true_false_literal_semantics(tmp_path):
    raw_ptr = dict(VIEW)
    raw_ptr["src/view.rs"] = (
        '#[cfg(r#all(r#test, r#not(r#test)))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "raw-ptr", raw_ptr) == [
        f"src/view.rs:1: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]

    nested_not_raw_test = {
        "tests/suite/main.rs": (
            "#![cfg(r#test)]\n"
            '#[cfg_attr(r#test, cfg(r#any()), cfg_attr(r#not(r#test), path = "cases.rs"))]\n'
            'mod other;\ninclude!("cases.rs");\n'
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "nested-raw-test", nested_not_raw_test) == []

    # r#true and r#false are cfg atoms, not boolean literals.
    raw_atoms_live = {
        "tests/suite/main.rs": (
            "#[cfg(r#false)]\nmod a;\n"
            "#[cfg(r#not(r#true))]\nmod b;\n"
            '#[cfg_attr(r#true, path = "picked.rs")]\nmod c;\n'
            '#[cfg(all(r#true = "x", not(r#true = "y")))]\nmod d;\n'
        ),
        "tests/suite/a.rs": "",
        "tests/suite/b.rs": "",
        "tests/suite/picked.rs": "",
        "tests/suite/c.rs": "",
        "tests/suite/d.rs": "",
    }
    assert faults(tmp_path / "raw-atoms-live", raw_atoms_live) == []

    raw_atoms_dead = {
        "tests/suite/main.rs": (
            "#[cfg(r#all(r#true, r#not(r#true)))]\nmod a;\n"
            "#[cfg(r#all(r#false, r#not(r#false)))]\nmod b;\n"
            "#[cfg(r#not(true))]\nmod c;\n"
            "#[cfg(r#any())]\nmod d;\n"
            '#[cfg(r#all(r#true = "x", r#not(r#true = "x")))]\nmod e;\n'
        ),
        "tests/suite/a.rs": "",
        "tests/suite/b.rs": "",
        "tests/suite/c.rs": "",
        "tests/suite/d.rs": "",
        "tests/suite/e.rs": "",
    }
    assert faults(tmp_path / "raw-atoms-dead", raw_atoms_dead) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/a.rs",
        f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/b.rs",
        f"tests/suite/main.rs:5: {DISABLED_LOAD} tests/suite/c.rs",
        f"tests/suite/main.rs:7: {DISABLED_LOAD} tests/suite/d.rs",
        f"tests/suite/main.rs:9: {DISABLED_LOAD} tests/suite/e.rs",
    ]

    raw_all_path = {
        "tests/suite/main.rs": '#[cfg_attr(r#all(), path = "other.rs")]\nmod cases;\n',
        "tests/suite/other.rs": "",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "raw-all-path", raw_all_path) == [f"tests/suite/cases.rs: {UNBUILT}"]


def test_cfg_key_value_string_spans_and_malformed_predicates(tmp_path):
    contradictions = {
        "tests/suite/main.rs": (
            '#[cfg(all(feature = "a", not(feature = "a")))]\nmod same;\n'
            '#[cfg(all(feature = "a", not(r#feature = "\\x61")))]\nmod escaped;\n'
            '#[cfg(all(feature = r#"a, b"#, not(feature = "a, b")))]\nmod raw_comma;\n'
            '#[cfg(all(feature = "a" /* c */, not(feature = /* c */ "a")))]\nmod commented;\n'
        ),
        "tests/suite/same.rs": "",
        "tests/suite/escaped.rs": "",
        "tests/suite/raw_comma.rs": "",
        "tests/suite/commented.rs": "",
    }
    assert faults(tmp_path / "contradictions", contradictions) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/same.rs",
        f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/escaped.rs",
        f"tests/suite/main.rs:5: {DISABLED_LOAD} tests/suite/raw_comma.rs",
        f"tests/suite/main.rs:7: {DISABLED_LOAD} tests/suite/commented.rs",
    ]

    distinct_and_opaque = {
        "tests/suite/main.rs": (
            '#[cfg(all(feature = "a", not(feature = "b")))]\nmod diff_val;\n'
            '#[cfg(all(feature = "a", not(feature = "a, b")))]\nmod comma_val;\n'
            '#[cfg(all(feature = "a", not(feature)))]\nmod bare_vs_kv;\n'
            '#[cfg(all(feature = "a" extra, not(feature = "a" extra)))]\nmod trailing;\n'
            "#[cfg(all(unknown(x), not(unknown(x))))]\nmod unknown_call;\n"
            '#[cfg(all(true = "x", not(true = "x")))]\nmod bad_true_kv;\n'
            "#[cfg(all(not(), not(not())))]\nmod bad_not;\n"
            "#[cfg(all(unix\n)]\nmod unclosed;\n"
            '#[cfg(feature = "\\u{80000000}")]\nmod huge_unicode;\n'
        ),
        "tests/suite/diff_val.rs": "",
        "tests/suite/comma_val.rs": "",
        "tests/suite/bare_vs_kv.rs": "",
        "tests/suite/trailing.rs": "",
        "tests/suite/unknown_call.rs": "",
        "tests/suite/bad_true_kv.rs": "",
        "tests/suite/bad_not.rs": "",
        "tests/suite/unclosed.rs": "",
        "tests/suite/huge_unicode.rs": "",
    }
    assert faults(tmp_path / "distinct", distinct_and_opaque) == []


@pytest.mark.parametrize(
    "gate",
    [
        "#[cfg(all(unix, not(unix)))]",
        "#[cfg(all(not(any(unix, windows)), unix))]",
        "#[cfg(all(not(all(a, b)), a, b))]",
        "#[cfg(any(all(a, not(a)), false))]",
        "#[cfg(not(any(a, not(a))))]",
        "#[cfg(all(any(a, b), any(a, not(b)), any(not(a), b), any(not(a), not(b))))]",
    ],
)
def test_non_constant_boolean_contradictions_are_faults(tmp_path, gate):
    mod_files = {
        "tests/suite/main.rs": f"{gate}\nmod off;\n",
        "tests/suite/off.rs": "",
    }
    assert faults(tmp_path / "mod", mod_files) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/off.rs"
    ]
    inc_files = {
        "tests/suite/main.rs": f'{gate}\ninclude!("cases.rs");\n',
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "inc", inc_files) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"
    ]


def test_stacked_and_scoped_non_constant_contradictions_are_faults(tmp_path):
    stacked = {
        "tests/suite/main.rs": "#[cfg(unix)]\n#[cfg(not(unix))]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "stacked", stacked) == [
        f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"
    ]

    file_and_item = {
        "tests/suite/main.rs": "#![cfg(unix)]\n#[cfg(not(unix))]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "file-item", file_and_item) == [
        f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"
    ]

    file_head = {
        "tests/solo.rs": "#![cfg(unix)]\n#![cfg(not(unix))]\n#[test]\nfn x() {}\n",
    }
    assert faults(tmp_path / "file-head", file_head) == [f"tests/solo.rs:2: {DISABLED_FILE}"]

    inline_scope = {
        "tests/suite/main.rs": "#[cfg(unix)]\nmod outer {\n    #[cfg(not(unix))]\n    mod inner;\n}\n",
        "tests/suite/outer/inner.rs": "",
    }
    assert faults(tmp_path / "inline", inline_scope) == [
        f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/outer/inner.rs"
    ]

    cfg_attr_pair = {
        "tests/suite/main.rs": (
            "#[cfg_attr(unix, cfg(any()))]\n#[cfg_attr(not(unix), cfg(any()))]\nmod cases;\n"
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "cfg-attr-pair", cfg_attr_pair) == [
        f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"
    ]

    unit_ptr = dict(VIEW)
    unit_ptr["src/view.rs"] = (
        '#[cfg(test)]\n#[cfg(unix)]\n#[cfg(not(unix))]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    )
    assert faults(tmp_path / "unit-ptr", unit_ptr) == [
        f"src/view.rs:3: {DISABLED_LOAD} tests/unit/view/tests.rs"
    ]


def test_complementary_cfg_attr_paths_skip_unreachable_default_files(tmp_path):
    two_way = {
        "tests/suite/main.rs": (
            '#[cfg_attr(unix, path = "unix.rs")]\n'
            '#[cfg_attr(not(unix), path = "other.rs")]\n'
            "mod cases;\n"
        ),
        "tests/suite/unix.rs": "",
        "tests/suite/other.rs": "",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "two-way", two_way) == [f"tests/suite/cases.rs: {UNBUILT}"]

    three_way = {
        "tests/suite/main.rs": (
            '#[cfg_attr(all(a, b), path = "ab.rs")]\n'
            '#[cfg_attr(all(a, not(b)), path = "anb.rs")]\n'
            '#[cfg_attr(not(a), path = "na.rs")]\n'
            "mod cases;\n"
        ),
        "tests/suite/ab.rs": "",
        "tests/suite/anb.rs": "",
        "tests/suite/na.rs": "",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "three-way", three_way) == [f"tests/suite/cases.rs: {UNBUILT}"]

    gate_implied = {
        "tests/suite/main.rs": (
            "#[cfg(any(unix, windows))]\n"
            '#[cfg_attr(unix, path = "unix.rs")]\n'
            '#[cfg_attr(windows, path = "windows.rs")]\n'
            "mod cases;\n"
        ),
        "tests/suite/unix.rs": "",
        "tests/suite/windows.rs": "",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "gate-implied", gate_implied) == [f"tests/suite/cases.rs: {UNBUILT}"]

    inline_comp = {
        "tests/suite/main.rs": (
            '#[cfg_attr(unix, path = "u")]\n'
            '#[cfg_attr(not(unix), path = "o")]\n'
            "mod p {\n    mod deep;\n}\n"
        ),
        "tests/suite/u/deep.rs": "",
        "tests/suite/o/deep.rs": "",
        "tests/suite/p/deep.rs": "",
    }
    assert faults(tmp_path / "inline-comp", inline_comp) == [f"tests/suite/p/deep.rs: {UNBUILT}"]

    non_comp = {
        "tests/suite/main.rs": (
            '#[cfg_attr(feature = "a", path = "a.rs")]\n'
            '#[cfg_attr(not(feature = "b"), path = "nb.rs")]\n'
            "mod cases;\n"
        ),
        "tests/suite/a.rs": "",
        "tests/suite/nb.rs": "",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "non-comp", non_comp) == []


def test_dead_attribute_preserves_later_compatible_guards_for_path_selection(tmp_path):
    for name, first, second in [
        ("dead-first", "#[cfg(all(windows, not(windows)))]", "#[cfg(unix)]"),
        ("live-first", "#[cfg(unix)]", "#[cfg(all(windows, not(windows)))]"),
        ("any-empty-first", "#[cfg(any())]", "#[cfg(unix)]"),
        ("any-empty-second", "#[cfg(unix)]", "#[cfg(any())]"),
    ]:
        files = {
            "tests/suite/main.rs": (
                f"{first}\n{second}\n"
                '#[cfg_attr(unix, path = "missing.rs")]\n'
                'mod cases;\ninclude!("cases.rs");\n'
            ),
            "tests/suite/cases.rs": "",
        }
        assert faults(tmp_path / name, files) == []


def test_mutually_exclusive_inline_folder_and_child_path_guards_are_not_combined(tmp_path):
    live = {
        "tests/suite/main.rs": (
            '#[cfg_attr(unix, path = "u")]\n'
            "mod outer {\n"
            '    #[cfg_attr(not(unix), path = "other.rs")]\n'
            "    mod inner;\n"
            "}\n"
        ),
        "tests/suite/u/inner.rs": "",
        "tests/suite/outer/other.rs": "",
        "tests/suite/u/other.rs": "",
        "tests/suite/outer/inner.rs": "",
    }
    assert faults(tmp_path / "live", live) == [
        f"tests/suite/outer/inner.rs: {UNBUILT}",
        f"tests/suite/u/other.rs: {UNBUILT}",
    ]

    disabled_no_false_blame = {
        "tests/suite/main.rs": (
            '#[cfg_attr(unix, path = "u")]\n'
            "mod outer {\n"
            "    #[cfg(any())]\n"
            '    #[cfg_attr(not(unix), path = "other.rs")]\n'
            "    mod inner;\n"
            "}\n"
            'include!("u/other.rs");\n'
        ),
        "tests/suite/u/other.rs": "",
    }
    assert faults(tmp_path / "disabled", disabled_no_false_blame) == []

    # Large multi-atom folder guard must stay exact and not fabricate a disabled target.
    many = ", ".join(f"not(f{i})" for i in range(29))
    large_folder_guard = {
        "tests/suite/main.rs": (
            f'#[cfg_attr(all(a, {many}), path = "u")]\n'
            '#[cfg_attr(all(not(a), b), path = "u")]\n'
            "mod outer {\n"
            "    #[cfg(any())]\n"
            '    #[cfg_attr(all(not(a), not(b)), path = "other.rs")]\n'
            "    mod inner;\n"
            "}\n"
            'include!("u/other.rs");\n'
        ),
        "tests/suite/u/other.rs": "",
    }
    assert faults(tmp_path / "large-guard", large_folder_guard) == []

    # Cross-layer contradiction across nested inline modules.
    cross_layer = {
        "tests/suite/main.rs": (
            '#[cfg_attr(unix, path = "a")]\n'
            '#[cfg_attr(not(unix), path = "b")]\n'
            "mod outer {\n"
            '    #[cfg_attr(unix, path = "x")]\n'
            '    #[cfg_attr(not(unix), path = "y")]\n'
            "    mod inner {\n"
            "        mod leaf;\n"
            "    }\n"
            "}\n"
        ),
        "tests/suite/a/x/leaf.rs": "",
        "tests/suite/b/y/leaf.rs": "",
        "tests/suite/a/y/leaf.rs": "",
        "tests/suite/b/x/leaf.rs": "",
    }
    assert faults(tmp_path / "cross-layer", cross_layer) == [
        f"tests/suite/a/y/leaf.rs: {UNBUILT}",
        f"tests/suite/b/x/leaf.rs: {UNBUILT}",
    ]


def test_nested_inline_cfg_attr_folders_do_not_grow_exponentially():
    depth = 12
    parts = []
    for i in range(depth):
        parts.append(
            f'#[cfg_attr(f{i}, path = ".")]\n#[cfg_attr(not(f{i}), path = "d")]\nmod m{i} {{\n'
        )
    parts.append("mod cases;\n")
    parts.append("}\n" * depth)
    src = layout.Source("".join(parts))
    at = src.mods[-1][0]
    layers = src.inline_layers(at, "tests/suite", "tests/suite")
    assert len(layers[-1]) == depth + 1
    total_edges = sum(len(edges) for layer in layers for _, edges in layer)
    assert total_edges <= (depth + 1) * (depth + 2)
    targets = layout.mod_targets(
        src,
        at,
        "cases",
        [f"m{i}" for i in range(depth)],
        "tests/suite",
        "tests/suite",
        False,
        layout.CONST_TRUE,
    )
    assert len(targets) == 2 * (depth + 1)


def test_repeated_flag_nested_inline_modules_prune_unreachable_folders(tmp_path):
    depth = 14
    repeated = (
        "".join(f'#[cfg_attr(unix, path = "u")]\nmod m{i} {{\n' for i in range(depth))
        + "mod cases;\n"
        + "}\n" * depth
    )
    src = layout.Source(repeated)
    at = src.mods[-1][0]
    layers = src.inline_layers(at, "tests/suite", "tests/suite")
    assert len(layers[-1]) == 2
    assert sum(len(edges) for layer in layers for _, edges in layer) == 2 * depth
    targets = layout.mod_targets(
        src,
        at,
        "cases",
        [f"m{i}" for i in range(depth)],
        "tests/suite",
        "tests/suite",
        False,
        layout.CONST_TRUE,
    )
    all_u = "/".join(["u"] * depth)
    all_m = "/".join(f"m{i}" for i in range(depth))
    assert {path for path, _ in targets} == {
        f"tests/suite/{all_u}/cases.rs",
        f"tests/suite/{all_u}/cases/mod.rs",
        f"tests/suite/{all_m}/cases.rs",
        f"tests/suite/{all_m}/cases/mod.rs",
    }

    mixed = "/".join(["u", *(f"m{i}" for i in range(1, depth))])
    files = {
        "tests/suite/main.rs": repeated,
        f"tests/suite/{all_u}/cases.rs": "",
        f"tests/suite/{all_m}/cases.rs": "",
        f"tests/suite/{mixed}/cases.rs": "",
    }
    assert faults(tmp_path / "repeated", files) == [f"tests/suite/{mixed}/cases.rs: {UNBUILT}"]

    disjunctive = (
        "".join(
            f'#[cfg_attr(a, path = "u")]\n#[cfg_attr(b, path = "u")]\nmod m{i} {{\n'
            for i in range(depth)
        )
        + "mod cases;\n"
        + "}\n" * depth
    )
    disj_src = layout.Source(disjunctive)
    disj_layers = disj_src.inline_layers(disj_src.mods[-1][0], "tests/suite", "tests/suite")
    assert len(disj_layers[-1]) == 2
    assert sum(len(edges) for layer in disj_layers for _, edges in layer) == 3 * depth


def test_shared_predecessor_conjuncts_factor_before_invariant_size_cutoff(tmp_path):
    def xnor_level(p, q, idx):
        return (
            f'#[cfg_attr(all({p}, {q}), path = "x")]\n'
            f'#[cfg_attr(all(not({p}), not({q})), path = "x")]\n'
            f'#[cfg_attr(all({p}, not({q})), path = "y")]\n'
            f'#[cfg_attr(all(not({p}), {q}), path = "y")]\n'
            f"mod m{idx} {{\n"
        )

    levels = [("a", "b")] * 3 + [("c", "d")] * 8
    code = (
        "".join(xnor_level(p, q, i) for i, (p, q) in enumerate(levels))
        + "mod cases;\n"
        + "}\n" * len(levels)
    )
    src = layout.Source(code)
    at = src.mods[-1][0]
    layers = src.inline_layers(at, "tests/suite", "tests/suite")
    assert len(layers[-1]) == 4
    targets = layout.mod_targets(
        src,
        at,
        "cases",
        [f"m{i}" for i in range(len(levels))],
        "tests/suite",
        "tests/suite",
        False,
        layout.CONST_TRUE,
    )
    expected_folders = [
        "tests/suite/" + "/".join([first] * 3 + [second] * 8)
        for first in ("x", "y")
        for second in ("x", "y")
    ]
    assert {path for path, _ in targets} == {
        f"{folder}/cases{suffix}" for folder in expected_folders for suffix in (".rs", "/mod.rs")
    }

    unreachable = "tests/suite/" + "/".join(["x"] * 4 + ["y"] + ["x"] * 6) + "/cases.rs"
    files = {
        "tests/suite/main.rs": code,
        **{f"{folder}/cases.rs": "" for folder in expected_folders},
        unreachable: "",
    }
    assert faults(tmp_path / "xnor", files) == [f"{unreachable}: {UNBUILT}"]

    # Even with a >64-node outer guard, factoring preserves the repeated XNOR condition.
    big_guard = ", ".join(f"f{i}" for i in range(70))
    big_code = f"#[cfg(all({big_guard}))]\n" + code
    big_src = layout.Source(big_code)
    big_at = big_src.mods[-1][0]
    _, big_in_test, big_gate = big_src.item_gate(big_at)
    big_layers = big_src.inline_layers(big_at, "tests/suite", "tests/suite", big_in_test, big_gate)
    assert len(big_layers[-1]) == 4

    # Distinct large predecessors converging on one folder still retain the new layer's edge guard.
    g1 = ", ".join(f"g{i}" for i in range(40))
    g2 = ", ".join(f"h{i}" for i in range(40))
    converge = (
        f'#[cfg_attr(all({g1}), path = "p")]\n'
        f'#[cfg_attr(all({g2}), path = "q")]\n'
        "mod m0 {\n"
        '#[cfg_attr(all(c, d), path = "../m")]\n'
        '#[cfg_attr(all(not(c), not(d)), path = "../m")]\n'
        "mod m1 {\n"
        + "".join(xnor_level("c", "d", i + 2) for i in range(6))
        + "mod cases;\n"
        + "}\n" * 8
    )
    conv_src = layout.Source(converge)
    conv_layers = conv_src.inline_layers(conv_src.mods[-1][0], "tests/suite", "tests/suite")
    m_finals = [place for place, _ in conv_layers[-1] if place.startswith("tests/suite/m/")]
    assert m_finals == ["tests/suite/m/" + "/".join(["x"] * 6)]


def test_redundant_cfg_attr_tautology_does_not_exhaust_sat_budget(tmp_path):
    p_terms = [f"all(a{i}, b{i})" for i in range(8)]
    p_pred = f"any({', '.join(p_terms)})"
    g_pred = "any(all(x, y), all(z, w))"
    h_pred = "any(all(not(x), not(z)), all(not(y), not(w)))"
    single = {
        "tests/suite/main.rs": (
            f'#[cfg_attr({g_pred}, path = "g")]\n'
            "mod m0 {\n"
            f'    #[cfg_attr({p_pred}, path = "s")]\n'
            "    mod s {\n"
            f'        #[cfg_attr({h_pred}, path = "h")]\n'
            "        mod m2 {\n"
            "            mod cases;\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        "tests/suite/g/s/h/cases.rs": "",
    }
    assert faults(tmp_path / "single", single) == [f"tests/suite/g/s/h/cases.rs: {UNBUILT}"]

    p_ast = layout.simplify(layout.parse_cfg(p_pred, layout.blanked(p_pred)))
    assert layout.simplify(("any", (p_ast, ("not", p_ast)))) == layout.CONST_TRUE
    q_pred = f"all({', '.join(f'a{i}' for i in range(8))})"
    q_ast = layout.simplify(layout.parse_cfg(q_pred, layout.blanked(q_pred)))
    assert layout.simplify(("all", (q_ast, ("not", q_ast)))) == layout.CONST_FALSE

    p1 = f"any({', '.join(p_terms[:4])})"
    p2 = f"any({', '.join(p_terms[4:])})"
    two_branch = {
        "tests/suite/main.rs": (
            f'#[cfg_attr({g_pred}, path = "g")]\n'
            "mod m0 {\n"
            f'    #[cfg_attr({p1}, path = "s")]\n'
            f'    #[cfg_attr({p2}, path = "s")]\n'
            "    mod s {\n"
            f'        #[cfg_attr({h_pred}, path = "h")]\n'
            "        mod m2 {\n"
            "            mod cases;\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        "tests/suite/g/s/h/cases.rs": "",
    }
    assert faults(tmp_path / "two-branch", two_branch) == [f"tests/suite/g/s/h/cases.rs: {UNBUILT}"]

    # When the leaf's own guard completes the contradiction and P shares `x` with the contradiction,
    # parallel (P, not(P)) edges reach _dag_reaches and must collapse to stay within SAT_STEP_LIMIT.
    p_coupled = (
        "any(all(x, a0), "
        + ", ".join(f"all(a{i}, b{i}), all(a{i}, c{i})" for i in range(1, 9))
        + ")"
    )
    h_u_pred = "any(all(not(x), not(z)), all(not(y), not(w)), u)"
    grouped = {
        "tests/suite/main.rs": (
            f'#[cfg_attr({g_pred}, path = "g")]\n'
            "mod m0 {\n"
            f'    #[cfg_attr({p_coupled}, path = "s")]\n'
            "    mod s {\n"
            f'        #[cfg_attr({h_u_pred}, path = "h")]\n'
            "        mod m2 {\n"
            '            #[cfg_attr(not(u), path = "c.rs")]\n'
            "            mod cases;\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        "tests/suite/g/s/h/c.rs": "",
    }
    assert faults(tmp_path / "grouped", grouped) == [f"tests/suite/g/s/h/c.rs: {UNBUILT}"]


def test_variable_disjoint_conjunction_components_do_not_exhaust_sat_budget(tmp_path):
    g_pred = "any(all(x, y), all(z, w))"
    h_pred = "any(all(not(x), not(z)), all(not(y), not(w)))"
    pairs = [f"any(all(a{i}, b{i}), all(not(a{i}), not(b{i})))" for i in range(8)]
    gate = ", ".join(["any(x, z, all(not(x), not(z)))", g_pred, h_pred, *pairs])
    files = {
        "tests/suite/main.rs": f"#[cfg(all({gate}))]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path, files) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"
    ]


def test_non_tautological_parallel_edges_preserve_per_edge_dag_encoding(tmp_path):
    p_pred = f"any({', '.join(f'all(a{i}, b{i})' for i in range(8))})"
    files = {
        "tests/suite/main.rs": (
            '#[cfg_attr(any(x, y), path = "g1")]\n'
            "mod m0 {\n"
            '    #[cfg_attr(any(not(x), y), path = "g2")]\n'
            "    mod m1 {\n"
            '        #[cfg_attr(w, path = ".")]\n'
            "        mod d {\n"
            f'            #[cfg_attr(all(p, {p_pred}), path = ".")]\n'
            f'            #[cfg_attr(all(q, not({p_pred})), path = ".")]\n'
            f'            #[cfg_attr(all(not(p), q, {p_pred}), path = ".")]\n'
            '            #[cfg_attr(all(not(p), not(q)), path = "d")]\n'
            "            mod m3 {\n"
            '                #[cfg_attr(not(y), path = "h.rs")]\n'
            "                mod cases;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        "tests/suite/g1/g2/d/h.rs": "",
    }
    assert faults(tmp_path, files) == [f"tests/suite/g1/g2/d/h.rs: {UNBUILT}"]


def test_solver_is_deterministic_across_python_hash_seeds():
    p_coupled = (
        "any(all(x, a0), "
        + ", ".join(f"all(a{i}, b{i}), all(a{i}, c{i})" for i in range(1, 9))
        + ")"
    )
    pred = (
        "all("
        "any(all(p, q), all(not(p), not(q))), "
        "any(a, y), any(a, not(y)), any(not(a), z), any(not(a), not(z)), "
        "any(all(any(all(y, z), x), t), a0), "
        "any(all(any(not(a), b1), b2), a1), "
        f"any({p_coupled}, t), any(not({p_coupled}), not(t))"
        ")"
    )
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import check_unit_test_layout as m; "
        "txt = sys.argv[2]; "
        "print(m.is_sat(m.parse_cfg(txt, m.blanked(txt))))"
    )
    script_dir = str(Path(layout.__file__).resolve().parent)
    for seed in ("0", "1", "4"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        run = subprocess.run(
            [sys.executable, "-c", probe, script_dir, pred],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert run.stdout.strip() == "False", (seed, run.stdout)


def test_hard_satisfiable_component_does_not_starve_easy_contradiction(tmp_path):
    def four_clauses(u, v):
        return [
            f"any({u}, {v})",
            f"any({u}, not({v}))",
            f"any(not({u}), {v})",
            f"any(not({u}), not({v}))",
        ]

    p_pred = f"any({', '.join(f'all(a{i}, b{i})' for i in range(8))})"
    f_pred = f"all({', '.join(f'f{i}' for i in range(17))})"
    guarded = [
        f"any({p_pred}, t, not(k))",
        f"any({p_pred}, not(t), not(k))",
        f"any(not({p_pred}), t, not(k))",
        f"any(not({p_pred}), not(t), not(k))",
    ]
    gate = ", ".join(
        [
            *four_clauses("s", "v"),
            f"any(s, {f_pred})",
            f"any(s, not({f_pred}))",
            "any(k, t)",
            *guarded,
        ]
    )
    files = {
        "tests/suite/main.rs": f"#[cfg(all({gate}))]\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path, files) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"
    ]


def test_single_predecessor_parallel_edges_factor_mandatory_predecessor_and_common_guard(tmp_path):
    p_coupled = (
        "any(all(x, a0), "
        + ", ".join(f"all(a{i}, b{i}), all(a{i}, c{i})" for i in range(1, 9))
        + ")"
    )
    files = {
        "tests/suite/main.rs": (
            '#[cfg_attr(any(y, z), path = "g")]\n'
            "mod m0 {\n"
            f'    #[cfg_attr(all(not(z), {p_coupled}), path = "s")]\n'
            f'    #[cfg_attr(all(not(z), not({p_coupled})), path = "s")]\n'
            "    mod m1 {\n"
            '        #[cfg_attr(not(y), path = "h.rs")]\n'
            "        mod cases;\n"
            "    }\n"
            "}\n"
        ),
        "tests/suite/g/s/h.rs": "",
    }
    assert faults(tmp_path, files) == [f"tests/suite/g/s/h.rs: {UNBUILT}"]


def test_solver_budget_exhaustion_falls_back_conservatively(tmp_path, monkeypatch):
    # Unsatisfiable 2-variable 4-clause CNF requires branching; SAT_STEP_LIMIT = 0 accepts safely.
    four_clause = {
        "tests/suite/main.rs": (
            "#[cfg(all(any(a, b), any(a, not(b)), any(not(a), b), any(not(a), not(b))))]\n"
            "mod cases;\n"
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "default-cap", four_clause) == [
        f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"
    ]
    monkeypatch.setattr(layout, "SAT_STEP_LIMIT", 0)
    assert faults(tmp_path / "zero-cap", four_clause) == []
    # Unconditional #[path] still leaves the module name unread even at zero SAT budget.
    unconditional = {
        "tests/suite/main.rs": '#[cfg(any(a, b, c, d))]\n#[path = "picked.rs"]\nmod cases;\n',
        "tests/suite/picked.rs": "",
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "unconditional", unconditional) == [f"tests/suite/cases.rs: {UNBUILT}"]
    monkeypatch.undo()

    # Pigeonhole PHP(8, 7) is UNSAT and genuinely exhausts the default 256-split cap.
    pigeons, holes = 8, 7
    clauses = [
        ("any", tuple(("var", (f"p{p}h{h}", None)) for h in range(holes))) for p in range(pigeons)
    ]
    clauses += [
        ("any", (("not", ("var", (f"p{a}h{h}", None))), ("not", ("var", (f"p{b}h{h}", None)))))
        for h in range(holes)
        for a, b in itertools.combinations(range(pigeons), 2)
    ]
    budget = [layout.SAT_STEP_LIMIT]
    assert layout._dpll(layout.to_nnf(layout.simplify(("all", tuple(clauses)))), budget) is True
    assert budget[0] == 0


def test_is_sat_matches_truth_table_on_small_formulas():
    atoms = [(name, None) for name in ("a", "b", "c", "d", "test")]
    rng = random.Random(13063)

    def make_expr(depth):
        if depth <= 0 or rng.random() < 0.3:
            choice = rng.random()
            if choice < 0.1:
                return layout.CONST_TRUE
            if choice < 0.2:
                return layout.CONST_FALSE
            return ("var", rng.choice(atoms))
        op = rng.choice(("not", "all", "any"))
        if op == "not":
            return ("not", make_expr(depth - 1))
        return (op, tuple(make_expr(depth - 1) for _ in range(rng.randint(0, 3))))

    def eval_expr(expr, assignment):
        kind, payload = expr
        if kind == "const":
            return payload
        if kind == "var":
            return assignment[payload]
        if kind == "not":
            return not eval_expr(payload, assignment)
        if kind == "all":
            return all(eval_expr(item, assignment) for item in payload)
        return any(eval_expr(item, assignment) for item in payload)

    all_assignments = [
        dict(zip(atoms, bits)) for bits in itertools.product((False, True), repeat=len(atoms))
    ]
    for _ in range(400):
        expr = make_expr(3)
        for test_val in (None, False, True):
            env = None if test_val is None else {layout.TEST_ATOM: test_val}
            expected = any(
                eval_expr(expr, assign)
                for assign in all_assignments
                if test_val is None or assign[layout.TEST_ATOM] is test_val
            )
            assert layout.is_sat(expr, env) is expected, (expr, env)
            nnf = layout.to_nnf(layout.simplify(expr, env))
            for assign in all_assignments:
                if test_val is None or assign[layout.TEST_ATOM] is test_val:
                    assert eval_expr(nnf, assign) is eval_expr(expr, assign)


def test_parse_cfg_normalizes_raw_identifiers_and_string_literals():
    def parse(text):
        return layout.parse_cfg(text, layout.blanked(text))

    assert parse("true") == layout.CONST_TRUE
    assert parse("false") == layout.CONST_FALSE
    assert parse("r#true") == ("var", ("true", None))
    assert parse("r#false") == ("var", ("false", None))
    assert parse("r#test") == ("var", layout.TEST_ATOM)
    assert parse('r#feature = "\\x61"') == ("var", ("feature", "a"))
    assert parse('feature = r#"a, b"# /* c */') == ("var", ("feature", "a, b"))
    assert parse('r#true = "x"') == ("var", ("true", "x"))
    assert parse("r#all(r#any(r#test), r#not(unix,))") == (
        "all",
        (("any", (("var", layout.TEST_ATOM),)), ("not", ("var", ("unix", None)))),
    )
    for bad in (
        'true = "x"',
        "all(unix",
        "not()",
        "not(a, b)",
        'feature = "\\u{110000}"',
        'feature = "\\u{80000000}"',
        'feature = "\\u{FFFFFFFFFFFFFFFF}"',
        "",
    ):
        parsed = parse(bad)
        assert parsed[0] == "var" and parsed[1][0] == "?", (bad, parsed)
