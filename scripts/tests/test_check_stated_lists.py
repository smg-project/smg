"""The lists of what Grand Central promises an operator: each test a row names exists.

Each case builds a small tree in a scratch folder and asks the check for its
faults. The first case holds the repository's own lists: it is the check that
CI runs on every pull request.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_stated_lists as stated  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LISTS = "crates/grand_central/tests/lists"
PAGE = "crates/grand_central/docs/page.md"
BOUNDS_HEADER = "id\tsays\tpages\ttests\tstate\n"
EDGE_HEADER = "id\tsays\tpages\thand\ttests\tstate\n"
SETTINGS_HEADER = "id\tsays\tpages\toutcome\ttests\tstate\n"
LIBRARY_TESTS = "#[test]\nfn a_bound_holds() {}\n\n#[tokio::test]\nasync fn a_wait_ends() {}\n"


def tree(root, bounds="", edges="", settings="", library=LIBRARY_TESTS, gateway=""):
    """A repository in `root` with the three lists, whose rows are given."""
    files = {
        f"{LISTS}/fault-bounds.tsv": BOUNDS_HEADER + bounds,
        f"{LISTS}/edge-cases.tsv": EDGE_HEADER + edges,
        f"{LISTS}/wrong-settings.tsv": SETTINGS_HEADER + settings,
        "crates/grand_central/src/lib.rs": library,
        "model_gateway/src/lib.rs": gateway,
        PAGE: "A page.\n",
        "crates/gateway_e2e/cells/a-cell/cell.yaml": "name: a-cell\n",
        "crates/gateway_e2e/documents/a-group/a-case/case.yaml": "name: a-case\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def faults(root):
    readings, found = stated.check(root)
    return found


def bounds_faults(tmp_path, row, **files):
    return faults(tree(tmp_path, bounds=row, **files))


def not_defined(test):
    """The fault of row 1 of the bounds when the source does not define `test`."""
    return (
        f"{LISTS}/fault-bounds.tsv:2: row 1 names {test}, which the source does not define: "
        f"rename it in `{LISTS}/fault-bounds.tsv`, or drop it and mark the row `part` or `none`"
    )


def test_the_repositorys_own_lists_have_no_fault():
    assert faults(ROOT) == []


def test_a_tree_whose_rows_hold_is_counted(tmp_path):
    rows = f"1\tOne.\t{PAGE}\tlib:a_bound_holds lib:a_wait_ends\theld\n2\tTwo.\t\t\tnone\n"
    readings, found = stated.check(tree(tmp_path, bounds=rows))
    assert found == []
    assert [(reading.held, reading.counted) for reading in readings] == [(1, 2), (0, 0), (0, 0)]


def test_the_script_exits_one_and_prints_each_fault(tmp_path, capsys):
    tree(tmp_path, bounds="1\tOne.\t\tlib:a_test_nobody_wrote\tpart\n")
    assert stated.main([str(tmp_path)]) == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith(f"{LISTS}/fault-bounds.tsv:2: row 1 names lib:a_test_nobody_wrote")
    assert (
        printed[-1] == f"1 fault of the stated lists: the rule stands at the head of {stated.RULE}"
    )


def test_the_script_exits_zero_and_prints_the_counts(tmp_path, capsys):
    tree(tmp_path, bounds=f"1\tOne.\t{PAGE}\tlib:a_bound_holds\theld\n")
    assert stated.main([str(tmp_path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[:3] == [
        "bounds held: 1 of 1",
        "edge cases held with no hand: 0 of 0",
        "wrong settings held: 0 of 0",
    ]
    assert "RESULT metric=gc_fault_bounds_held value=1 unit=rows spread=0" in printed


def test_the_verdicts_are_written_where_asked(tmp_path):
    root = tree(
        tmp_path / "repo",
        edges="1\tOne.\t\town-act\t\tnone\n2\tTwo.\t\tyes\tlib:a_bound_holds\theld\n",
    )
    where = tmp_path / "verdicts.tsv"
    assert stated.main(["--verdicts", str(where), str(root)]) == 0
    assert (
        where.read_text()
        == "edge-cases.tsv\t1\town act, not counted\nedge-cases.tsv\t2\theld, with a hand\n"
    )
    joined = tmp_path / "joined.tsv"
    assert stated.main([str(root), f"--verdicts={joined}"]) == 0
    assert joined.read_text() == where.read_text()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--verdicts"],
        ["--verdicts="],
        ["--verdicts", ""],
        [""],
        [".", "another"],
        ["--counts", "out.tsv"],
    ],
    ids=["no-file", "empty-file", "empty-file-apart", "empty-root", "two-roots", "unknown-flag"],
)
def test_arguments_the_script_does_not_take_are_refused(arguments, capsys):
    with pytest.raises(SystemExit) as refused:
        stated.main(arguments)
    assert refused.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("tests", "found"),
    [
        ("lib:a_bound_holds", True),
        ("lib:a_wait_ends", True),
        ("lib:a_helper", False),
        ("lib:a_test_nobody_wrote", False),
        ("gw:a_bound_holds", False),
    ],
)
def test_a_named_test_is_found_where_its_prefix_says(tmp_path, tests, found):
    library = LIBRARY_TESTS + "fn a_helper() {}\n"
    got = bounds_faults(tmp_path, f"1\tOne.\t\t{tests}\tpart\n", library=library)
    assert got == ([] if found else [not_defined(tests)])


@pytest.mark.parametrize(
    ("test", "found"),
    [
        ("e2e:a-cell", True),
        ("e2e:a-group/a-cell", True),
        ("e2e:no-cell", False),
        ("e2e:a-group", False),
        ("e2e:a-cell/inside", False),
        ("e2e:a-group/../a-cell", False),
        ("e2e:./a-cell", False),
        ("e2e:a-group//a-cell", False),
        ("e2e:/a-cell", False),
        ("doc:a-group/a-case", True),
        ("doc:a-case", False),
        ("doc:a-group/a-case/inside", False),
        ("doc:a-group/../a-group/a-case", False),
        ("doc:a-group/no-case", False),
        ("doc:a-group/a-cell", False),
    ],
)
def test_a_cell_or_a_document_case_is_found_only_where_the_harness_looks(tmp_path, test, found):
    for folder, file in [
        ("cells/a-group/a-cell", "cell.yaml"),
        ("cells/a-cell/inside", "cell.yaml"),
        ("documents/a-case", "case.yaml"),
        ("documents/a-group/a-case/inside", "case.yaml"),
    ]:
        path = tmp_path / "crates/gateway_e2e" / folder / file
        path.parent.mkdir(parents=True)
        path.write_text("name: a-case\n")
    got = bounds_faults(tmp_path, f"1\tOne.\t\t{test}\tpart\n")
    assert got == ([] if found else [not_defined(test)])


def test_a_test_of_the_gateway_is_found_under_the_gateways_folder(tmp_path):
    got = bounds_faults(
        tmp_path,
        "1\tOne.\t\tgw:a_gateway_case\tpart\n",
        gateway="#[test]\nfn a_gateway_case() {}\n",
    )
    assert got == []


def test_a_name_without_a_known_place_is_a_fault(tmp_path):
    got = bounds_faults(tmp_path, "1\tOne.\t\telsewhere:a_bound_holds nowhere\tpart\n")
    assert got == [
        f"{LISTS}/fault-bounds.tsv:2: row 1 names elsewhere:a_bound_holds, which is not "
        "`<where>:<name>` with `lib`, `gw`, `e2e` or `doc`",
        f"{LISTS}/fault-bounds.tsv:2: row 1 names nowhere, which is not "
        "`<where>:<name>` with `lib`, `gw`, `e2e` or `doc`",
    ]


@pytest.mark.parametrize(
    "library",
    [
        "// #[test]\n// fn only_a_comment_holds() {}\n",
        "/* #[test] fn only_a_comment_holds() {} /* nested */ */\n",
        '#[test]\nfn another() { let _ = "#[test] fn only_a_comment_holds() {}"; }\n',
        'const TEXT: &str = r#"#[test]\nfn only_a_comment_holds() {}"#;\n',
        "fn only_a_comment_holds() {}\n",
        "#[cfg(test)]\nfn only_a_comment_holds() {}\n",
        "#[test]\nfn only_a_comment_holds_not() {}\n",
        "#[test]\nfn prefix_only_a_comment_holds() {}\n",
        "const TEXT: &str = stringify!(\n    #[test]\n    fn only_a_comment_holds() {}\n);\n",
        "macro_rules! cases {\n    () => {\n        #[test]\n        fn only_a_comment_holds() {}\n"
        "    };\n}\n",
    ],
    ids=[
        "line-comment",
        "block-comment",
        "string",
        "raw-string",
        "no-attribute",
        "other-attribute",
        "longer-name",
        "name-with-a-prefix",
        "stringify",
        "macro-rules",
    ],
)
def test_a_name_that_only_a_comment_or_a_string_or_a_plain_function_holds_is_not_a_test(
    tmp_path, library
):
    got = bounds_faults(tmp_path, "1\tOne.\t\tlib:only_a_comment_holds\tpart\n", library=library)
    assert [fault.split(", which")[0] for fault in got] == [
        f"{LISTS}/fault-bounds.tsv:2: row 1 names lib:only_a_comment_holds"
    ]


@pytest.mark.parametrize(
    "library",
    [
        "#[test]\nfn a_case() {}\n",
        '#[test]\n#[ignore = "slow"]\nfn a_case() {}\n',
        "#[cfg(test)]\n#[test]\nasync fn a_case() {}\n",
        '#[tokio::test(flavor = "multi_thread")]\npub async fn a_case() {}\n',
        "#[test]\n// a note between\nfn a_case() {}\n",
        "#[rstest::test]\nunsafe fn a_case() {}\n",
        "'a: loop {}\n#[test]\nfn a_case() {}\n",
        "#[test]\nfn a_case<'a>(_: &'a str) {}\n",
        "const TEXT: &str = stringify!(fn x() {});\n#[test]\nfn a_case() {}\n",
        "macro_rules! m {\n    () => {};\n}\n#[test]\nfn a_case() {}\n",
    ],
)
def test_a_function_that_a_test_attribute_marks_is_a_test(tmp_path, library):
    assert bounds_faults(tmp_path, "1\tOne.\t\tlib:a_case\tpart\n", library=library) == []


def test_a_page_that_is_not_there_is_a_fault(tmp_path):
    row = f"1\tOne.\t{PAGE} crates/grand_central/docs/gone.md\tlib:a_bound_holds\tpart\n"
    assert bounds_faults(tmp_path, row) == [
        f"{LISTS}/fault-bounds.tsv:2: row 1 names the page crates/grand_central/docs/gone.md, which is not there"
    ]


@pytest.mark.parametrize(
    ("row", "state"),
    [
        ("1\tOne.\t\tlib:a_bound_holds\tnone\n", "none"),
        ("1\tOne.\t\t\tpart\n", "part"),
        ("1\tOne.\t\t\theld\n", "held"),
    ],
)
def test_a_none_row_names_no_test_and_any_other_row_names_one(tmp_path, row, state):
    assert bounds_faults(tmp_path, row) == [
        f"{LISTS}/fault-bounds.tsv:2: row 1 is `{state}`; a `none` row names no test and any other names one"
    ]


@pytest.mark.parametrize(
    ("name", "kind", "row", "column", "word"),
    [
        ("fault-bounds.tsv", "bounds", "1\tOne.\t\tlib:a_bound_holds\tmostly\n", "state", "mostly"),
        ("fault-bounds.tsv", "bounds", "1\t\t\tlib:a_bound_holds\tpart\n", "says", ""),
        ("fault-bounds.tsv", "bounds", "\tOne.\t\tlib:a_bound_holds\tpart\n", "id", ""),
        ("fault-bounds.tsv", "bounds", "1\tOne.\t\tlib:a_bound_holds\t\n", "state", ""),
        (
            "edge-cases.tsv",
            "edges",
            "1\tOne.\t\tsometimes\tlib:a_bound_holds\tpart\n",
            "hand",
            "sometimes",
        ),
        ("edge-cases.tsv", "edges", "1\tOne.\t\t\tlib:a_bound_holds\tpart\n", "hand", ""),
        (
            "wrong-settings.tsv",
            "settings",
            "1\tOne.\t\tignored\tlib:a_bound_holds\tpart\n",
            "outcome",
            "ignored",
        ),
        ("wrong-settings.tsv", "settings", "1\tOne.\t\t\tlib:a_bound_holds\tpart\n", "outcome", ""),
    ],
)
def test_a_wrong_word_in_a_fixed_column_is_a_fault(tmp_path, name, kind, row, column, word):
    got = faults(tree(tmp_path, **{kind: row}))
    assert got == [f"{LISTS}/{name}:2: `{column}` cannot be `{word}`"]


@pytest.mark.parametrize(
    ("row", "fields"),
    [
        ("1\tOne.\t\tlib:a_bound_holds\n", 4),
        ("1\tOne.\t\tlib:a_bound_holds\tpart\textra\n", 6),
        ("1 One. part\n", 1),
        ("\n", 1),
    ],
)
def test_a_missing_or_extra_field_is_a_fault(tmp_path, row, fields):
    assert bounds_faults(tmp_path, row) == [
        f"{LISTS}/fault-bounds.tsv:2: {fields} fields where the header names 5"
    ]


def test_an_id_stated_twice_is_refused_at_the_second_naming_both_lines(tmp_path):
    rows = "1\tOne.\t\t\tnone\n2\tTwo.\t\t\tnone\n1\tOne again.\t\t\tnone\n"
    assert bounds_faults(tmp_path, rows) == [
        f"{LISTS}/fault-bounds.tsv:4: row 1 is stated again; it first stands at {LISTS}/fault-bounds.tsv:2"
    ]


def test_the_same_id_in_two_lists_is_no_fault(tmp_path):
    root = tree(tmp_path, bounds="1\tOne.\t\t\tnone\n", edges="1\tOne.\t\tno\t\tnone\n")
    assert faults(root) == []


@pytest.mark.parametrize(
    "header",
    [
        "id\tsays\tpages\ttests\n",
        "id says pages tests state\n",
        "state\tid\tsays\tpages\ttests\n",
        "",
    ],
)
def test_a_header_that_is_not_the_lists_columns_is_a_fault(tmp_path, header):
    root = tree(tmp_path)
    (root / LISTS / "fault-bounds.tsv").write_text(header)
    assert faults(root) == [
        f"{LISTS}/fault-bounds.tsv:1: the header is not `id says pages tests state` separated by tabs"
    ]


def test_a_list_that_is_not_there_is_a_fault(tmp_path):
    root = tree(tmp_path)
    (root / LISTS / "edge-cases.tsv").unlink()
    [fault] = faults(root)
    assert fault.startswith(f"{LISTS}/edge-cases.tsv: ")


def test_the_lines_end_at_a_line_feed_with_or_without_a_carriage_return(tmp_path):
    root = tree(tmp_path)
    (root / LISTS / "fault-bounds.tsv").write_text(
        BOUNDS_HEADER.replace("\n", "\r\n") + "1\tOne.\t\t\tnone\r\n2\tTwo.\t\t\tnone"
    )
    assert faults(root) == []


def test_a_fault_of_each_list_is_found_in_one_run(tmp_path):
    root = tree(
        tmp_path,
        bounds="1\tOne.\t\tlib:gone\tpart\n",
        edges="1\tOne.\t\tno\tlib:gone\tpart\n",
        settings="1\tOne.\t\trefused\tlib:gone\tpart\n",
    )
    assert [fault.split(" row ")[0] for fault in faults(root)] == [
        f"{LISTS}/fault-bounds.tsv:2:",
        f"{LISTS}/edge-cases.tsv:2:",
        f"{LISTS}/wrong-settings.tsv:2:",
    ]


def test_a_tree_without_the_gateway_is_a_fault(tmp_path):
    root = tree(tmp_path)
    (root / "model_gateway/src/lib.rs").unlink()
    (root / "model_gateway/src").rmdir()
    (root / "model_gateway").rmdir()
    [fault] = faults(root)
    assert "model_gateway" in fault


def test_a_source_file_that_is_not_utf_8_is_a_fault_that_names_it(tmp_path):
    root = tree(tmp_path)
    unread = root / "model_gateway/src/fixture.rs"
    unread.write_bytes(b"\xff")
    [fault] = faults(root)
    assert fault.startswith(f"{unread}: ")
