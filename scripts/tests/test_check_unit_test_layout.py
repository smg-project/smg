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
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs",
        f"tests/unit/view/tests.rs:3: {DISABLED_LOAD} tests/unit/view/shared.rs",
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


@pytest.mark.parametrize(
    "gate",
    [
        "r#test",
        "r#all(r#test)",
        "r#any(r#test)",
        'r#all(feature = "a", r#test)',
        "r#all(r#any(r#test))",
    ],
)
def test_raw_identifier_test_gates_are_recognized(tmp_path, gate):
    body = dict(VIEW)
    body["src/lib.rs"] = f"mod view;\n#[cfg({gate})]\nmod tests {{\n}}\n"
    assert faults(tmp_path / "body", body) == [
        "src/lib.rs:2: a test module's body under src: it stands in a file under tests/unit"
    ]
    valid = dict(VIEW)
    valid["src/view.rs"] = f'#[cfg({gate})]\n#[path = "../tests/unit/view/tests.rs"]\nmod tests;\n'
    assert faults(tmp_path / "pointer", valid) == []


@pytest.mark.parametrize(
    "gate",
    [
        "r#true",
        "r#false",
        "r#not(r#test)",
        'r#any(r#test, feature = "test-util")',
    ],
)
def test_raw_identifier_non_test_gates_stay_product_code(tmp_path, gate):
    files = dict(VIEW)
    files["src/lib.rs"] = (
        f"mod view;\n#[cfg({gate})]\nmod support {{\n    pub fn helper() {{}}\n}}\n"
    )
    assert faults(tmp_path, files) == []


@pytest.mark.parametrize(
    ("gate", "disabled"),
    [
        pytest.param("#[cfg(r#any())]", True, id="raw-any-empty"),
        pytest.param("#[cfg(r#not(true))]", True, id="raw-not-true"),
        pytest.param("#[cfg(r#not(r#all()))]", True, id="raw-not-raw-all"),
        pytest.param("#[cfg(r#all(r#test, r#not(r#test)))]", True, id="raw-test-contradiction"),
        pytest.param("#[cfg(r#all(r#unix, r#not(unix)))]", True, id="raw-unix-contradiction"),
        pytest.param("#[cfg(all(r#true, not(r#true)))]", True, id="raw-true-contradiction"),
        pytest.param("#[cfg(all(r#false, not(r#false)))]", True, id="raw-false-contradiction"),
        pytest.param("#[cfg(r#false)]", False, id="raw-false-is-atom"),
        pytest.param("#[cfg(not(r#true))]", False, id="not-raw-true-is-atom"),
        pytest.param("#[cfg(r#not(r#true))]", False, id="raw-not-raw-true-is-atom"),
        pytest.param("#[cfg(r#true)]", False, id="raw-true-is-atom"),
        pytest.param(
            "#[cfg(all(r#false, not(false)))]", False, id="raw-false-distinct-from-literal"
        ),
    ],
)
def test_raw_identifier_cfg_predicates_preserve_boolean_literal_semantics(tmp_path, gate, disabled):
    files = {
        "tests/suite/main.rs": f"{gate}\nmod cases;\n",
        "tests/suite/cases.rs": "",
    }
    want = [f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"] if disabled else []
    assert faults(tmp_path, files) == want


def test_raw_identifier_not_test_inside_nested_cfg_attr_drops_unreachable_path(tmp_path):
    with_include = {
        "tests/suite/main.rs": (
            "#![cfg(r#test)]\n"
            '#[cfg_attr(r#test, cfg(r#any()), cfg_attr(r#not(r#test), path = "cases.rs"))]\n'
            'mod other;\ninclude!("cases.rs");\n'
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "with-include", with_include) == []
    without_include = {
        "tests/suite/main.rs": (
            "#![cfg(r#test)]\n"
            '#[cfg_attr(r#test, cfg(r#any()), cfg_attr(r#not(r#test), path = "cases.rs"))]\n'
            "mod other;\n"
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "without-include", without_include) == [
        f"tests/suite/cases.rs: {UNBUILT}"
    ]


def test_cfg_not_test_inside_test_only_unit_files_is_flagged(tmp_path):
    mod_load = dict(VIEW)
    mod_load["tests/unit/view/tests.rs"] = "#[cfg(not(test))]\nmod shared;\n"
    mod_load["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "mod-load", mod_load) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]

    raw_load = dict(VIEW)
    raw_load["tests/unit/view/tests.rs"] = "#[cfg(r#not(r#test))]\nmod shared;\n"
    raw_load["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "raw-load", raw_load) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]

    transitive = dict(VIEW)
    transitive["tests/unit/view/tests.rs"] = "mod sub;\n"
    transitive["tests/unit/view/sub.rs"] = "#[cfg(not(test))]\nmod leaf;\n"
    transitive["tests/unit/view/sub/leaf.rs"] = ""
    assert faults(tmp_path / "transitive", transitive) == [
        f"tests/unit/view/sub.rs:1: {DISABLED_LOAD} tests/unit/view/sub/leaf.rs"
    ]

    file_head = dict(VIEW)
    file_head["tests/unit/view/tests.rs"] = "#![cfg(not(test))]\n#[test]\nfn dead() {}\n"
    assert faults(tmp_path / "file-head", file_head) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_FILE}"
    ]

    child_head = dict(VIEW)
    child_head["tests/unit/view/tests.rs"] = "mod sub;\n"
    child_head["tests/unit/view/sub.rs"] = "#![cfg(not(test))]\n#[test]\nfn dead() {}\n"
    assert faults(tmp_path / "child-head", child_head) == [
        f"tests/unit/view/sub.rs:1: {DISABLED_FILE}"
    ]

    cfg_attr_not_test = dict(VIEW)
    cfg_attr_not_test["tests/unit/view/tests.rs"] = (
        '#[cfg_attr(not(test), path = "shared.rs")]\nmod real;\n'
    )
    cfg_attr_not_test["tests/unit/view/real.rs"] = ""
    cfg_attr_not_test["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "cfg-attr-not-test", cfg_attr_not_test) == [
        f"tests/unit/view/shared.rs: {UNNAMED}"
    ]

    cfg_attr_test = dict(VIEW)
    cfg_attr_test["tests/unit/view/tests.rs"] = '#[cfg_attr(test, path = "real.rs")]\nmod cases;\n'
    cfg_attr_test["tests/unit/view/real.rs"] = ""
    cfg_attr_test["tests/unit/view/cases.rs"] = ""
    assert faults(tmp_path / "cfg-attr-test", cfg_attr_test) == [
        f"tests/unit/view/cases.rs: {UNNAMED}"
    ]

    still_live = dict(VIEW)
    still_live["tests/unit/view/tests.rs"] = "#[cfg(any(not(test), unix))]\nmod shared;\n"
    still_live["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "still-live", still_live) == []


def test_cfg_not_test_in_unit_file_also_loaded_by_non_test_target_is_not_flagged(tmp_path):
    via_example = dict(VIEW)
    via_example["examples/demo.rs"] = '#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'
    via_example["tests/unit/view/tests.rs"] = "#[cfg(not(test))]\nmod shared;\n"
    via_example["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "example", via_example) == []

    via_bench_head = dict(VIEW)
    via_bench_head["benches/speed.rs"] = (
        '#[path = "../tests/unit/view/tests.rs"]\nmod bench_view;\n'
    )
    via_bench_head["tests/unit/view/tests.rs"] = "mod shared;\n"
    via_bench_head["tests/unit/view/shared.rs"] = "#![cfg(not(test))]\npub fn helper() {}\n"
    assert faults(tmp_path / "bench-head", via_bench_head) == []

    via_feature_gate = dict(VIEW)
    via_feature_gate["src/view.rs"] = (
        '#[cfg(any(test, feature = "bench"))]\n#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n'
        + pointer("../tests/unit/view/tests.rs")
    )
    via_feature_gate["tests/unit/view/tests.rs"] = "#[cfg(not(test))]\nmod helper;\n"
    via_feature_gate["tests/unit/view/helper.rs"] = ""
    assert faults(tmp_path / "feature-gate", via_feature_gate) == []

    gated_example = dict(VIEW)
    gated_example["examples/demo.rs"] = (
        '#[cfg(test)]\n#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'
    )
    gated_example["tests/unit/view/tests.rs"] = "#[cfg(not(test))]\nmod shared;\n"
    gated_example["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "gated-example", gated_example) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]

    test_only_child = dict(VIEW)
    test_only_child["examples/demo.rs"] = (
        '#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'
    )
    test_only_child["tests/unit/view/tests.rs"] = "#[cfg(test)]\nmod only_test;\n"
    test_only_child["tests/unit/view/only_test.rs"] = "#[cfg(not(test))]\nmod dead;\n"
    test_only_child["tests/unit/view/only_test/dead.rs"] = ""
    assert faults(tmp_path / "test-only-child", test_only_child) == [
        f"tests/unit/view/only_test.rs:1: {DISABLED_LOAD} tests/unit/view/only_test/dead.rs"
    ]

    via_integration_test = dict(VIEW)
    via_integration_test["tests/it.rs"] = '#[path = "unit/view/tests.rs"]\nmod view_tests;\n'
    via_integration_test["tests/unit/view/tests.rs"] = "#[cfg(not(test))]\nmod shared;\n"
    via_integration_test["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "integration-test", via_integration_test) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            {
                "tests/suite/main.rs": "#[cfg(all(unix, not(unix)))]\nmod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="single-all-contradiction",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": "#[cfg(unix)]\n#[cfg(not(unix))]\nmod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="stacked-contradiction",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": "#![cfg(unix)]\n#[cfg(not(unix))]\nmod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="file-inner-and-item-contradiction",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": "#![cfg(unix)]\n#![cfg(not(unix))]\nmod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:2: {DISABLED_FILE}"],
            id="file-inner-contradiction-reported-once",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": "#[cfg(unix)]\nmod outer {\n    #[cfg(not(unix))]\n"
                "    mod inner;\n}\n",
                "tests/suite/outer/inner.rs": "",
            },
            [f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/outer/inner.rs"],
            id="inline-module-and-child-contradiction",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": '#[cfg(all(unix, not(unix)))]\ninclude!("cases.rs");\n',
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="contradictory-include",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": '#[cfg(all(feature = "a", not(feature = "a")))]\n'
                "mod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="same-string-literal-value-contradiction",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": '#[cfg(all(r#feature = r#"a"#, not(feature = "a")))]\n'
                "mod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="raw-ident-and-raw-string-value-contradiction",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": '#[cfg(all(feature = "a", not(feature = "b")))]\n'
                "mod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [],
            id="distinct-string-literal-values-stay-live",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": '#[cfg(all(feature = "a", not(feature)))]\nmod cases;\n',
                "tests/suite/cases.rs": "",
            },
            [],
            id="key-value-and-bare-key-stay-distinct",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": "#[cfg(any(unix, windows))]\n#[cfg(not(unix))]\n"
                "#[cfg(not(windows))]\nmod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="resolution-contradiction",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": "#[cfg_attr(unix, cfg(any()))]\n"
                "#[cfg_attr(not(unix), cfg(any()))]\nmod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="complementary-cfg-attr-disables",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": "#[cfg(unix)]\n#[cfg_attr(unix, cfg(any()))]\nmod cases;\n",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:2: {DISABLED_LOAD} tests/suite/cases.rs"],
            id="cfg-and-cfg-attr-disable",
        ),
        pytest.param(
            {
                **VIEW,
                "src/view.rs": (
                    '#[cfg(all(test, unix, not(unix)))]\n#[path = "../tests/unit/view/tests.rs"]\n'
                    "mod tests;\n"
                ),
            },
            [f"src/view.rs:1: {DISABLED_LOAD} tests/unit/view/tests.rs"],
            id="unit-pointer-non-constant-contradiction",
        ),
        pytest.param(
            {
                **VIEW,
                "src/lib.rs": "mod view;\n#[cfg(all(unix, not(unix)))]\nmod dead_product;\n",
                "src/dead_product.rs": "pub fn unused() {}\n",
            },
            [],
            id="non-constant-contradiction-on-product-code-is-not-a-test-gate",
        ),
    ],
)
def test_contradictory_non_constant_cfg_gates_are_flagged(tmp_path, files, expected):
    assert faults(tmp_path, files) == expected


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            {
                "tests/suite/main.rs": (
                    '#[cfg_attr(unix, path = "unix.rs")]\n'
                    '#[cfg_attr(not(unix), path = "other.rs")]\nmod cases;\n'
                ),
                "tests/suite/unix.rs": "",
                "tests/suite/other.rs": "",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/cases.rs: {UNBUILT}"],
            id="complementary-unix-not-unix",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    '#[cfg_attr(r#feature = r"a", path = "a.rs")]\n'
                    '#[cfg_attr(not(feature = "a"), path = "other.rs")]\nmod cases;\n'
                ),
                "tests/suite/a.rs": "",
                "tests/suite/other.rs": "",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/cases.rs: {UNBUILT}"],
            id="complementary-raw-ident-and-raw-string",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    '#[cfg_attr(feature = "a", path = "a.rs")]\n'
                    '#[cfg_attr(not(feature = "b"), path = "b.rs")]\nmod cases;\n'
                ),
                "tests/suite/a.rs": "",
                "tests/suite/b.rs": "",
                "tests/suite/cases.rs": "",
            },
            [],
            id="distinct-string-values-leave-default-reachable",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    "#[cfg(any(unix, windows))]\n"
                    '#[cfg_attr(unix, path = "u.rs")]\n'
                    '#[cfg_attr(windows, path = "w.rs")]\nmod cases;\n'
                ),
                "tests/suite/u.rs": "",
                "tests/suite/w.rs": "",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/cases.rs: {UNBUILT}"],
            id="gated-complementary-paths",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    '#[cfg_attr(unix, path = "sys_u")]\n'
                    '#[cfg_attr(not(unix), path = "sys_o")]\nmod platform {\n    mod deep;\n}\n'
                ),
                "tests/suite/sys_u/deep.rs": "",
                "tests/suite/sys_o/deep.rs": "",
                "tests/suite/platform/deep.rs": "",
            },
            [f"tests/suite/platform/deep.rs: {UNBUILT}"],
            id="inline-module-complementary-paths",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    '#[cfg_attr(unix, path = "off.rs")]\n#[cfg_attr(unix, cfg(any()))]\nmod real;\n'
                ),
                "tests/suite/off.rs": "",
                "tests/suite/real.rs": "",
            },
            [f"tests/suite/off.rs: {UNBUILT}"],
            id="split-sibling-cfg-attr-disables-path",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    "#![cfg(not(test))]\n#[cfg(test)]\n"
                    '#[cfg_attr(unix, path = "u.rs")]\n'
                    '#[cfg_attr(not(unix), path = "v.rs")]\n'
                    'mod cases;\ninclude!("cases.rs");\n'
                ),
                "tests/suite/u.rs": "",
                "tests/suite/v.rs": "",
                "tests/suite/cases.rs": "",
            },
            [
                f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/u.rs",
                f"tests/suite/main.rs:1: {DISABLED_LOAD} tests/suite/v.rs",
            ],
            id="dead-mod-complementary-paths-do-not-blame-default",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    "#![cfg(unix)]\n"
                    '#[cfg_attr(unix, path = "missing.rs", cfg(any()))]\n'
                    'mod cases;\ninclude!("cases.rs");\n'
                ),
                "tests/suite/cases.rs": "",
            },
            [],
            id="dead-mod-under-enclosing-non-constant-cfg-uses-enclosing-path",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    "#![cfg(unix)]\n"
                    '#[cfg_attr(unix, path = "real.rs")]\n'
                    "#[cfg(not(unix))]\n"
                    'mod cases;\ninclude!("cases.rs");\n'
                ),
                "tests/suite/real.rs": "",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/real.rs"],
            id="contradictory-non-constant-mod-blames-active-cfg-attr-path-only",
        ),
        pytest.param(
            {
                "tests/suite/main.rs": (
                    "#[cfg(any(" + ", ".join(f"f{i}" for i in range(25)) + "))]\n"
                    '#[path = "picked.rs"]\nmod cases;\n'
                ),
                "tests/suite/picked.rs": "",
                "tests/suite/cases.rs": "",
            },
            [f"tests/suite/cases.rs: {UNBUILT}"],
            id="unconditional-path-behind-many-cfg-atoms",
        ),
    ],
)
def test_complementary_cfg_attr_paths_skip_unreachable_default_file(tmp_path, files, expected):
    assert faults(tmp_path, files) == expected


def test_dead_attribute_preserves_later_compatible_guards_for_path_selection(tmp_path):
    dead_first = {
        "tests/suite/main.rs": (
            "#[cfg(all(windows, not(windows)))]\n"
            "#[cfg(unix)]\n"
            '#[cfg_attr(unix, path = "missing.rs")]\n'
            'mod cases;\ninclude!("cases.rs");\n'
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "dead-first", dead_first) == []

    unix_first = {
        "tests/suite/main.rs": (
            "#[cfg(unix)]\n"
            "#[cfg(all(windows, not(windows)))]\n"
            '#[cfg_attr(unix, path = "missing.rs")]\n'
            'mod cases;\ninclude!("cases.rs");\n'
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "unix-first", unix_first) == []

    without_include = {
        "tests/suite/main.rs": (
            "#[cfg(all(windows, not(windows)))]\n"
            "#[cfg(unix)]\n"
            '#[cfg_attr(unix, path = "missing.rs")]\n'
            "mod cases;\n"
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "without-include", without_include) == [
        f"tests/suite/cases.rs: {UNBUILT}"
    ]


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

    dead = {
        "tests/suite/main.rs": (
            '#[cfg_attr(unix, path = "u")]\n'
            "mod outer {\n"
            "    #[cfg(any())]\n"
            '    #[cfg_attr(not(unix), path = "other.rs")]\n'
            "    mod inner;\n"
            "}\n"
            'include!("u/other.rs");\n'
        ),
        "tests/suite/u/inner.rs": "",
        "tests/suite/outer/other.rs": "",
        "tests/suite/u/other.rs": "",
    }
    assert faults(tmp_path / "dead", dead) == [
        f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/outer/other.rs",
        f"tests/suite/main.rs:3: {DISABLED_LOAD} tests/suite/u/inner.rs",
    ]


def test_cfg_not_test_include_or_path_from_test_only_unit_file_to_outside_tests_is_flagged(
    tmp_path,
):
    via_include = dict(VIEW)
    via_include["tests/unit/view/tests.rs"] = (
        '#[cfg(not(test))]\ninclude!("../../common/helper.rs");\n'
    )
    via_include["tests/common/helper.rs"] = ""
    assert faults(tmp_path / "include", via_include) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/common/helper.rs"
    ]

    via_mod_path = dict(VIEW)
    via_mod_path["tests/unit/view/tests.rs"] = (
        '#[cfg(not(test))]\n#[path = "../../common/helper.rs"]\nmod helper;\n'
    )
    via_mod_path["tests/common/helper.rs"] = ""
    assert faults(tmp_path / "mod-path", via_mod_path) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/common/helper.rs"
    ]

    transitive = dict(VIEW)
    transitive["tests/unit/view/tests.rs"] = 'include!("../../common/mid.rs");\n'
    transitive["tests/common/mid.rs"] = '#[cfg(not(test))]\ninclude!("helper.rs");\n'
    transitive["tests/common/helper.rs"] = ""
    assert faults(tmp_path / "transitive", transitive) == [
        f"tests/common/mid.rs:1: {DISABLED_LOAD} tests/common/helper.rs"
    ]

    exempt_by_example = dict(via_include)
    exempt_by_example["examples/demo.rs"] = (
        '#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'
    )
    assert faults(tmp_path / "exempt", exempt_by_example) == []


def test_non_test_exemption_carries_cfg_predicates_across_module_boundaries(tmp_path):
    contradictory = dict(VIEW)
    contradictory["src/lib.rs"] = '#[cfg(not(feature = "bench"))]\nmod view;\n'
    contradictory["src/view.rs"] = (
        '#[cfg(any(test, feature = "bench"))]\n#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n'
        + pointer("../tests/unit/view/tests.rs")
    )
    contradictory["tests/unit/view/tests.rs"] = "#[cfg(not(test))]\nmod helper;\n"
    contradictory["tests/unit/view/helper.rs"] = ""
    assert faults(tmp_path / "contradictory", contradictory) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]

    alternative_route = dict(contradictory)
    alternative_route["src/lib.rs"] = (
        '#[cfg(not(feature = "bench"))]\nmod view;\n'
        '#[cfg(feature = "bench")]\n#[path = "view.rs"]\nmod view_bench;\n'
    )
    assert faults(tmp_path / "alternative", alternative_route) == []

    contradicts_non_test_guard = dict(alternative_route)
    contradicts_non_test_guard["tests/unit/view/tests.rs"] = (
        '#[cfg(all(not(test), not(feature = "bench")))]\nmod helper;\n'
    )
    assert faults(tmp_path / "contradicts-guard", contradicts_non_test_guard) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]


def test_non_test_exemption_tracks_child_directory_per_file(tmp_path):
    mod_child = dict(VIEW)
    mod_child["examples/demo.rs"] = '#[path = "../tests/unit/view/helper.rs"]\nmod helper;\n'
    mod_child["tests/unit/view/tests.rs"] = "mod cases;\nmod helper;\n"
    mod_child["tests/unit/view/helper.rs"] = "#[cfg(not(test))]\nmod cases;\n"
    mod_child["tests/unit/view/cases.rs"] = ""
    mod_child["tests/unit/view/helper/cases.rs"] = ""
    assert faults(tmp_path / "mod-child", mod_child) == [
        f"tests/unit/view/helper.rs:1: {DISABLED_LOAD} tests/unit/view/helper/cases.rs"
    ]

    explicit_sibling = dict(VIEW)
    explicit_sibling["examples/demo.rs"] = '#[path = "../tests/unit/view/helper.rs"]\nmod helper;\n'
    explicit_sibling["tests/unit/view/tests.rs"] = "mod helper;\n"
    explicit_sibling["tests/unit/view/helper.rs"] = (
        '#[cfg(not(test))]\n#[path = "sibling.rs"]\nmod sibling;\n'
    )
    explicit_sibling["tests/unit/view/sibling.rs"] = ""
    assert faults(tmp_path / "explicit-sibling", explicit_sibling) == []

    inner_not_test = dict(VIEW)
    inner_not_test["examples/demo.rs"] = '#[path = "../tests/unit/view/helper.rs"]\nmod helper;\n'
    inner_not_test["tests/unit/view/tests.rs"] = "mod cases;\nmod helper;\n"
    inner_not_test["tests/unit/view/helper.rs"] = "#![cfg(not(test))]\nmod cases;\n"
    inner_not_test["tests/unit/view/cases.rs"] = ""
    inner_not_test["tests/unit/view/helper/cases.rs"] = ""
    assert faults(tmp_path / "inner-not-test", inner_not_test) == [
        f"tests/unit/view/helper.rs:1: {DISABLED_LOAD} tests/unit/view/helper/cases.rs"
    ]


def test_inline_module_path_reset_uses_non_test_load_without_false_fault(tmp_path):
    with_example = dict(VIEW)
    with_example["examples/demo.rs"] = '#[path = "../tests/unit/view/helper.rs"]\nmod helper;\n'
    with_example["tests/unit/view/tests.rs"] = "mod helper;\n"
    with_example["tests/unit/view/helper.rs"] = (
        '#[path = "."]\nmod outer {\n    #[cfg(not(test))]\n    mod sibling;\n}\n'
    )
    with_example["tests/unit/view/sibling.rs"] = ""
    assert faults(tmp_path / "with-example", with_example) == []

    without_example = dict(with_example)
    del without_example["examples/demo.rs"]
    assert faults(tmp_path / "without-example", without_example) == [
        f"tests/unit/view/helper.rs:3: {DISABLED_LOAD} tests/unit/view/sibling.rs"
    ]

    conditional_reset = dict(with_example)
    conditional_reset["tests/unit/view/helper.rs"] = (
        '#[cfg_attr(unix, path = ".")]\nmod outer {\n    #[cfg(not(test))]\n    mod sibling;\n}\n'
    )
    conditional_reset["tests/unit/view/helper/outer/sibling.rs"] = ""
    assert faults(tmp_path / "conditional-reset", conditional_reset) == [
        f"tests/unit/view/helper.rs:3: {DISABLED_LOAD} tests/unit/view/helper/outer/sibling.rs"
    ]


def test_conditional_cfg_attr_path_hitting_default_target_in_non_test_build_is_not_flagged(
    tmp_path,
):
    with_example = dict(VIEW)
    with_example["examples/demo.rs"] = '#[path = "../tests/unit/view/helper.rs"]\nmod helper;\n'
    with_example["tests/unit/view/tests.rs"] = "mod helper;\n"
    with_example["tests/unit/view/helper.rs"] = (
        '#[cfg(not(test))]\n#[cfg_attr(not(test), path = "helper/cases.rs")]\nmod cases;\n'
    )
    with_example["tests/unit/view/helper/cases.rs"] = ""
    assert faults(tmp_path / "with-example", with_example) == []

    without_example = dict(with_example)
    del without_example["examples/demo.rs"]
    assert faults(tmp_path / "without-example", without_example) == [
        f"tests/unit/view/helper.rs:1: {DISABLED_LOAD} tests/unit/view/helper/cases.rs"
    ]


def test_integration_test_program_route_does_not_grant_non_test_exemption(tmp_path):
    gated_program = dict(VIEW)
    gated_program["tests/unit/view/tests.rs"] = 'include!("../../common/mid.rs");\n'
    gated_program["tests/common/mid.rs"] = '#[cfg(not(test))]\ninclude!("helper.rs");\n'
    gated_program["tests/common/helper.rs"] = ""
    gated_program["tests/it.rs"] = '#[cfg(test)]\ninclude!("common/mid.rs");\n'
    assert faults(tmp_path / "gated-program", gated_program) == [
        f"tests/common/mid.rs:1: {DISABLED_LOAD} tests/common/helper.rs"
    ]

    ungated_program = dict(gated_program)
    ungated_program["tests/it.rs"] = 'include!("common/mid.rs");\n'
    assert faults(tmp_path / "ungated-program", ungated_program) == [
        f"tests/common/mid.rs:1: {DISABLED_LOAD} tests/common/helper.rs"
    ]

    with_example = dict(gated_program)
    with_example["examples/demo.rs"] = 'include!("../tests/common/mid.rs");\n'
    assert faults(tmp_path / "with-example", with_example) == []


def test_non_test_route_merging_preserves_common_constraints_regardless_of_order(tmp_path):
    aliases = "".join(
        f'#[cfg(all(feature = "bench", feature = "opt{i}"))]\n'
        '#[path = "../tests/unit/view/tests.rs"]\n'
        f"mod alias{i};\n"
        for i in range(9)
    )
    shared = (
        '#[cfg(any(test, feature = "bench"))]\n#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n'
        + pointer("../tests/unit/view/tests.rs")
    )
    base = dict(VIEW)
    base["tests/unit/view/tests.rs"] = (
        '#[cfg(all(not(test), not(feature = "bench")))]\nmod helper;\n'
    )
    base["tests/unit/view/helper.rs"] = ""

    after = {**base, "src/view.rs": shared + aliases}
    assert faults(tmp_path / "aliases-after", after) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]

    before = {**base, "src/view.rs": aliases + shared}
    assert faults(tmp_path / "aliases-before", before) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]

    multi_hop = dict(base)
    multi_hop["src/lib.rs"] = "mod view;\n" + "".join(f"mod a{i};\n" for i in range(10))
    multi_hop["src/view.rs"] = pointer("../tests/unit/view/tests.rs")
    for i in range(10):
        multi_hop[f"src/a{i}.rs"] = (
            f'#[cfg(all(feature = "bench", feature = "opt{i}"))]\n'
            '#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n'
        )
    assert faults(tmp_path / "multi-hop", multi_hop) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]

    staggered = dict(base)
    staggered["src/lib.rs"] = "mod view;\nmod c0;\n"
    staggered["src/view.rs"] = pointer("../tests/unit/view/tests.rs")
    staggered["tests/unit/view/tests.rs"] = (
        '#[cfg(all(not(test), not(feature = "a"), not(feature = "b")))]\nmod helper;\n'
    )
    for i in range(11):
        next_mod = f'#[path = "c{i + 1}.rs"]\nmod c{i + 1};\n' if i < 10 else ""
        staggered[f"src/c{i}.rs"] = (
            f'#[cfg(all(any(feature = "a", feature = "b"), feature = "opt{i}"))]\n'
            '#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n' + next_mod
        )
    assert faults(tmp_path / "staggered", staggered) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]


def test_non_test_guard_widening_terminates_when_sat_budget_exhausts(tmp_path):
    conj = ", ".join(f"any(a{i}, b{i})" for i in range(10))
    guard = f"all({conj})"
    files = dict(VIEW)
    files["src/lib.rs"] = f"mod view;\n#[cfg({guard})]\nmod again;\n"
    files["src/again.rs"] = f'#[cfg(not({guard}))]\ninclude!("again.rs");\n'
    assert faults(tmp_path, files) == []


def test_disabled_cfg_attr_not_test_path_in_shared_unit_file_is_flagged(tmp_path):
    shared = dict(VIEW)
    shared["examples/demo.rs"] = '#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'
    shared["tests/unit/view/tests.rs"] = (
        '#[cfg(any())]\n#[cfg_attr(not(test), path = "helper.rs")]\nmod hidden;\nmod helper;\n'
    )
    shared["tests/unit/view/helper.rs"] = ""
    assert faults(tmp_path / "shared", shared) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]

    live_in_example = dict(VIEW)
    live_in_example["examples/demo.rs"] = (
        '#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'
    )
    live_in_example["tests/unit/view/tests.rs"] = (
        '#[cfg(not(test))]\n#[cfg_attr(not(test), path = "helper.rs")]\nmod hidden;\n'
        '#[path = "hidden.rs"]\nmod real_hidden;\n'
    )
    live_in_example["tests/unit/view/helper.rs"] = ""
    live_in_example["tests/unit/view/hidden.rs"] = ""
    assert faults(tmp_path / "live-in-example", live_in_example) == []

    guarded = dict(VIEW)
    guarded["src/view.rs"] = (
        '#[cfg(any(test, feature = "bench"))]\n#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n'
        + pointer("../tests/unit/view/tests.rs")
    )
    guarded["tests/unit/view/tests.rs"] = (
        "#[cfg(any())]\n"
        '#[cfg_attr(all(not(test), not(feature = "bench")), path = "helper.rs")]\n'
        "mod hidden;\nmod helper;\n"
    )
    guarded["tests/unit/view/helper.rs"] = ""
    assert faults(tmp_path / "unreachable-non-test-branch", guarded) == []

    reachable = dict(guarded)
    reachable["tests/unit/view/tests.rs"] = (
        "#[cfg(any())]\n"
        '#[cfg_attr(all(not(test), feature = "bench"), path = "helper.rs")]\n'
        "mod hidden;\nmod helper;\n"
    )
    assert faults(tmp_path / "reachable-non-test-branch", reachable) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]


def test_live_file_relative_cfg_attr_path_survives_different_non_test_child_dir(tmp_path):
    with_example = dict(VIEW)
    with_example["examples/demo.rs"] = '#[path = "../tests/unit/view/helper.rs"]\nmod helper;\n'
    with_example["tests/unit/view/tests.rs"] = "mod helper;\n"
    with_example["tests/unit/view/helper.rs"] = (
        '#[cfg_attr(not(test), path = "sibling.rs")]\nmod cases;\n'
    )
    with_example["tests/unit/view/sibling.rs"] = ""
    with_example["tests/unit/view/helper/cases.rs"] = ""
    assert faults(tmp_path / "with-example", with_example) == []

    without_example = dict(with_example)
    del without_example["examples/demo.rs"]
    assert faults(tmp_path / "without-example", without_example) == [
        f"tests/unit/view/sibling.rs: {UNNAMED}"
    ]


def test_widening_preserves_common_disjunction_with_reordered_operands(tmp_path):
    files = dict(VIEW)
    files["src/lib.rs"] = "mod view;\nmod c0;\n"
    files["tests/unit/view/tests.rs"] = (
        '#[cfg(all(not(test), not(feature = "a"), not(feature = "b")))]\nmod helper;\n'
    )
    files["tests/unit/view/helper.rs"] = ""
    for i in range(10):
        disj = (
            'any(feature = "b", feature = "a")' if i == 9 else 'any(feature = "a", feature = "b")'
        )
        next_mod = f'#[path = "c{i + 1}.rs"]\nmod c{i + 1};\n' if i < 9 else ""
        files[f"src/c{i}.rs"] = (
            f'#[cfg(all({disj}, feature = "opt{i}"))]\n'
            '#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n' + next_mod
        )
    assert faults(tmp_path, files) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]


def test_pending_route_guards_do_not_grow_exponentially_across_complementary_hops(tmp_path):
    hops = 16
    files = dict(VIEW)
    files["src/lib.rs"] = 'mod view;\n#[cfg(feature = "bench")]\nmod a0;\n'
    files["tests/unit/view/tests.rs"] = (
        '#[cfg(all(not(test), not(feature = "bench")))]\nmod helper;\n'
    )
    files["tests/unit/view/helper.rs"] = ""
    for i in range(hops):
        files[f"src/a{i}.rs"] = (
            f'#[cfg(feature = "f{i}")]\n#[path = "a{i + 1}.rs"]\nmod left;\n'
            f'#[cfg(not(feature = "f{i}"))]\n#[path = "a{i + 1}.rs"]\nmod right;\n'
        )
    files[f"src/a{hops}.rs"] = '#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n'
    assert faults(tmp_path / "complementary", files) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]

    non_complementary = dict(files)
    for i in range(hops):
        non_complementary[f"src/a{i}.rs"] = (
            f'#[cfg(feature = "f{i}")]\n#[path = "a{i + 1}.rs"]\nmod left;\n'
            f'#[cfg(feature = "g{i}")]\n#[path = "a{i + 1}.rs"]\nmod right;\n'
        )
    assert faults(tmp_path / "non-complementary", non_complementary) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]


def test_shared_unit_file_reports_actual_never_true_attribute_not_test_gate(tmp_path):
    base = dict(VIEW)
    base["examples/demo.rs"] = '#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'

    cfg_test_first = dict(base)
    cfg_test_first["tests/unit/view/tests.rs"] = "#[cfg(test)]\n#[cfg(any())]\nmod shared;\n"
    cfg_test_first["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "cfg-test-first", cfg_test_first) == [
        f"tests/unit/view/tests.rs:2: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]

    inline_outer = dict(base)
    inline_outer["tests/unit/view/tests.rs"] = (
        "#[cfg(test)]\nmod outer {\n    #[cfg(any())]\n    mod shared;\n    mod live;\n}\n"
    )
    inline_outer["tests/unit/view/outer/shared.rs"] = ""
    inline_outer["tests/unit/view/outer/live.rs"] = ""
    assert faults(tmp_path / "inline-outer", inline_outer) == [
        f"tests/unit/view/tests.rs:3: {DISABLED_LOAD} tests/unit/view/outer/shared.rs"
    ]

    not_test_first = dict(base)
    not_test_first["tests/unit/view/tests.rs"] = "#[cfg(not(test))]\n#[cfg(any())]\nmod shared;\n"
    not_test_first["tests/unit/view/shared.rs"] = ""
    assert faults(tmp_path / "not-test-first", not_test_first) == [
        f"tests/unit/view/tests.rs:2: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]

    cfg_test_include = dict(base)
    cfg_test_include["tests/unit/view/tests.rs"] = (
        '#[cfg(test)]\n#[cfg(any())]\ninclude!("../../common/helper.rs");\n'
    )
    cfg_test_include["tests/common/helper.rs"] = ""
    assert faults(tmp_path / "cfg-test-include", cfg_test_include) == [
        f"tests/unit/view/tests.rs:2: {DISABLED_LOAD} tests/common/helper.rs"
    ]


def test_file_reached_only_under_non_test_path_flags_cfg_test_children(tmp_path):
    only_non_test = dict(VIEW)
    only_non_test["examples/demo.rs"] = '#[path = "../tests/unit/view/helper.rs"]\nmod helper;\n'
    only_non_test["tests/unit/view/tests.rs"] = "mod helper;\n"
    only_non_test["tests/unit/view/helper.rs"] = (
        '#[cfg_attr(not(test), path = "sibling.rs")]\nmod cases;\n'
    )
    only_non_test["tests/unit/view/sibling.rs"] = "#[cfg(test)]\nmod dead;\n"
    only_non_test["tests/unit/view/helper/cases.rs"] = ""
    only_non_test["tests/unit/view/dead.rs"] = ""
    assert faults(tmp_path / "only-non-test", only_non_test) == [
        f"tests/unit/view/sibling.rs:1: {DISABLED_LOAD} tests/unit/view/dead.rs"
    ]

    also_in_test = dict(only_non_test)
    also_in_test["tests/unit/view/tests.rs"] = 'mod helper;\n#[path = "sibling.rs"]\nmod sibling;\n'
    assert faults(tmp_path / "also-in-test", also_in_test) == []


def test_explicit_cfg_test_on_disabled_mod_in_shared_unit_file_does_not_invent_non_test_load(
    tmp_path,
):
    base = dict(VIEW)
    base["examples/demo.rs"] = '#[path = "../tests/unit/view/tests.rs"]\nmod demo_view;\n'
    base["tests/unit/view/helper.rs"] = ""
    base["tests/unit/view/hidden.rs"] = ""

    test_first = dict(base)
    test_first["tests/unit/view/tests.rs"] = (
        "#[cfg(test)]\n#[cfg(any())]\n"
        '#[cfg_attr(not(test), path = "helper.rs")]\nmod hidden;\nmod helper;\n'
    )
    assert faults(tmp_path / "test-first", test_first) == [
        f"tests/unit/view/tests.rs:2: {DISABLED_LOAD} tests/unit/view/hidden.rs"
    ]

    any_first = dict(base)
    any_first["tests/unit/view/tests.rs"] = (
        "#[cfg(any())]\n#[cfg(test)]\n"
        '#[cfg_attr(not(test), path = "helper.rs")]\nmod hidden;\nmod helper;\n'
    )
    assert faults(tmp_path / "any-first", any_first) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/hidden.rs"
    ]

    combined_test_any = dict(base)
    combined_test_any["tests/unit/view/tests.rs"] = (
        '#[cfg(all(test, any()))]\n#[cfg_attr(not(test), path = "helper.rs")]\n'
        "mod hidden;\nmod helper;\n"
    )
    assert faults(tmp_path / "combined-test-any", combined_test_any) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/hidden.rs"
    ]


def test_contradictory_non_test_parent_guard_retains_compatible_item_guards(tmp_path):
    files = dict(VIEW)
    files["src/view.rs"] = (
        '#[cfg(any(test, feature = "bench"))]\n#[path = "../tests/unit/view/tests.rs"]\nmod shared;\n'
        + pointer("../tests/unit/view/tests.rs")
    )
    files["tests/unit/view/tests.rs"] = (
        '#[cfg(all(not(test), not(feature = "bench")))]\n'
        "#[cfg(unix)]\n"
        '#[cfg_attr(not(unix), path = "helper.rs")]\n'
        "mod hidden;\nmod helper;\n"
    )
    files["tests/unit/view/helper.rs"] = ""
    assert faults(tmp_path / "no-hidden", files) == []

    with_hidden = dict(files)
    with_hidden["tests/unit/view/hidden.rs"] = ""
    assert faults(tmp_path / "with-hidden", with_hidden) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/hidden.rs"
    ]


def test_complementary_aliases_factor_before_size_widening_regardless_of_order(tmp_path):
    big = "all(" + ", ".join(f"not(f{i})" for i in range(15)) + ")"
    a_pos = f'#[cfg(all(a, {big}))]\n#[path = "../tests/unit/view/tests.rs"]\nmod a_pos;\n'
    b_only = '#[cfg(b)]\n#[path = "../tests/unit/view/tests.rs"]\nmod b_only;\n'
    a_neg = f'#[cfg(all(a, not({big})))]\n#[path = "../tests/unit/view/tests.rs"]\nmod a_neg;\n'
    ptr = pointer("../tests/unit/view/tests.rs")

    base = dict(VIEW)
    base["tests/unit/view/tests.rs"] = "#[cfg(all(not(test), not(a), not(b)))]\nmod helper;\n"
    base["tests/unit/view/helper.rs"] = ""

    interleaved = {**base, "src/view.rs": a_pos + b_only + a_neg + ptr}
    assert faults(tmp_path / "interleaved", interleaved) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]

    grouped = {**base, "src/view.rs": a_pos + a_neg + b_only + ptr}
    assert faults(tmp_path / "grouped", grouped) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/helper.rs"
    ]


def test_inline_module_folder_guard_does_not_widen_and_fabricate_disabled_target(tmp_path):
    many = ", ".join(f"not(f{i})" for i in range(29))
    files = {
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
    assert faults(tmp_path, files) == []


def test_disabled_test_target_does_not_exempt_unit_file_from_cfg_test(tmp_path):
    files = {
        **VIEW,
        "Cargo.toml": '[package]\nname = "pkg"\n\n[[test]]\nname = "it"\n'
        'path = "tests/it.rs"\ntest = false\n',
        "tests/it.rs": '#[path = "unit/view/tests.rs"]\nmod view_tests;\n',
        "tests/unit/view/tests.rs": "#[cfg(not(test))]\nmod shared;\n",
        "tests/unit/view/shared.rs": "",
    }
    assert faults(tmp_path, files) == [
        f"tests/unit/view/tests.rs:1: {DISABLED_LOAD} tests/unit/view/shared.rs"
    ]


def test_solver_budget_exhaustion_falls_back_conservatively(tmp_path, monkeypatch):
    unsat = {
        "tests/suite/main.rs": (
            "#[cfg(any(a, b))]\n"
            "#[cfg(any(a, not(b)))]\n"
            "#[cfg(any(not(a), b))]\n"
            "#[cfg(any(not(a), not(b)))]\n"
            "mod cases;\n"
        ),
        "tests/suite/cases.rs": "",
    }
    assert faults(tmp_path / "default-cap", unsat) == [
        f"tests/suite/main.rs:4: {DISABLED_LOAD} tests/suite/cases.rs"
    ]
    monkeypatch.setattr(layout, "SAT_STEP_LIMIT", 0)
    assert faults(tmp_path / "zero-cap", unsat) == []
    monkeypatch.undo()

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
    atoms = [("a", None), ("b", None), ("c", None), ("d", None), ("test", None)]
    rng = random.Random(2026)

    def gen(depth):
        if depth == 0 or rng.random() < 0.35:
            if rng.random() < 0.15:
                return ("const", rng.choice([True, False]))
            return ("var", rng.choice(atoms))
        if rng.random() < 0.3:
            return ("not", gen(depth - 1))
        op = rng.choice(["all", "any"])
        return (op, tuple(gen(depth - 1) for _ in range(rng.randint(0, 3))))

    def evaluate(expr, assign):
        kind, payload = expr
        if kind == "const":
            return payload
        if kind == "var":
            return assign[payload]
        if kind == "not":
            return not evaluate(payload, assign)
        if kind == "all":
            return all(evaluate(item, assign) for item in payload)
        return any(evaluate(item, assign) for item in payload)

    assignments = [dict(zip(atoms, bits)) for bits in itertools.product([False, True], repeat=5)]
    for _ in range(300):
        expr = gen(3)
        for tv in (None, True, False):
            env = layout.env_for(tv)
            want = any(
                evaluate(expr, assign)
                for assign in assignments
                if tv is None or assign[layout.TEST_ATOM] == tv
            )
            assert layout.is_sat(expr, env) is want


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
