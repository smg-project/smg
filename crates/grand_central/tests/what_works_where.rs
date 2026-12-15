//! The table of `docs/what-works-where.md` under `## Spec features`, counted:
//! how many of its features every program runs. Two counts over its rows:
//!
//! - every program: the cells of the gateway alone, the gateway under a
//!   controller and the controller each begin with "Yes", and the library's
//!   cell begins with "Yes" or names in backticks a call that the catalog's
//!   table in `docs/extending.md` lists;
//! - without a condition: of those, the rows where no cell of the four
//!   programs, the library's included, holds "not yet proved", "No" or a
//!   flag that the program must run without (``without `--flag` ``) after
//!   its first word. A cell that lists only some plans of a binding holds no
//!   condition by this reading.
//!
//! A table runs to the first blank line, as GitHub reads it, and every line of
//! it must be a row of the expected shape.
//!
//! The test holds the table's shape and prints both counts. It holds neither
//! to a number, so a row added to the page moves a count and breaks nothing.
#![expect(
    clippy::panic,
    reason = "a page of another shape stops the count, naming its line"
)]

use std::{fmt, fs, mem, path::Path};

const PAGE: &str = "docs/what-works-where.md";
const CATALOG_PAGE: &str = "docs/extending.md";
const COLUMNS: [&str; 5] = [
    "Feature",
    "Gateway alone",
    "Gateway under a controller",
    "Controller",
    "Library",
];

/// A line of a table: its line number on the page and its cells.
struct Row {
    line: usize,
    cells: Vec<String>,
}

/// A table: its header and the rows under the delimiter row.
struct Table {
    header: Row,
    rows: Vec<Row>,
}

/// A row of the spec features' table.
struct Feature {
    line: usize,
    name: String,
    /// The cells of the three programs, in the order of `COLUMNS`.
    programs: [String; 3],
    library: String,
}

/// What a row says of the programs: the column that keeps it out of the
/// count, or the first that holds a condition, with its cell.
enum Verdict<'row> {
    KeptOut(&'static str, &'row str),
    WithACondition(&'static str, &'row str),
    WithoutACondition,
}

impl fmt::Display for Verdict<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KeptOut(column, cell) => {
                write!(f, "kept out by {column}: {}", first_words(cell))
            }
            Self::WithACondition(column, cell) => write!(
                f,
                "every program, with a condition in {column}: {}",
                first_words(cell)
            ),
            Self::WithoutACondition => f.write_str("every program, without a condition"),
        }
    }
}

impl Feature {
    fn verdict(&self, calls: &[String]) -> Verdict<'_> {
        let programs = || COLUMNS[1..4].iter().copied().zip(&self.programs);
        let every_cell = || programs().chain([(COLUMNS[4], &self.library)]);
        if let Some((column, cell)) = programs().find(|(_, cell)| first_word(cell) != "Yes") {
            return Verdict::KeptOut(column, cell);
        }
        if first_word(&self.library) != "Yes"
            && !code_spans(&self.library).any(|span| calls.iter().any(|call| call == span))
        {
            return Verdict::KeptOut(COLUMNS[4], &self.library);
        }
        match every_cell().find(|(_, cell)| holds_a_condition(cell)) {
            Some((column, cell)) => Verdict::WithACondition(column, cell),
            None => Verdict::WithoutACondition,
        }
    }
}

/// The first table in the section that `heading` opens on the page at
/// `path`, under the crate. Its delimiter row must have the header's cells.
fn table(path: &str, heading: &str) -> Table {
    let page = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
        .unwrap_or_else(|error| panic!("{path}: {error}"));
    table_in(&page, path, heading)
}

/// `table`, over a page already read.
fn table_in(page: &str, path: &str, heading: &str) -> Table {
    let start = page
        .lines()
        .position(|line| line == heading)
        .unwrap_or_else(|| panic!("{path}: no heading `{heading}`"));
    let mut lines = page
        .lines()
        .enumerate()
        .skip(start + 1)
        .take_while(|(_, line)| !line.starts_with('#'))
        .skip_while(|(_, line)| !line.trim_start().starts_with('|'))
        .take_while(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| Row {
            line: index + 1,
            cells: cells(line),
        });
    let header = lines
        .next()
        .unwrap_or_else(|| panic!("{path}: no table under `{heading}`"));
    let delimiter = lines.next();
    assert!(
        delimiter.as_ref().is_some_and(|row| {
            row.cells.len() == header.cells.len()
                && row
                    .cells
                    .iter()
                    .all(|cell| !cell.is_empty() && cell.chars().all(|c| c == '-' || c == ':'))
        }),
        "{path}:{}: no delimiter row of {} cells under the header",
        header.line + 1,
        header.cells.len()
    );
    Table {
        header,
        rows: lines.collect(),
    }
}

/// A row's cells, trimmed. A cell ends at each pipe that no backslash
/// escapes, inside backticks too, as GitHub splits a table's row.
fn cells(line: &str) -> Vec<String> {
    let line = line.trim();
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cell.push('|');
                chars.next();
            }
            '|' => cells.push(mem::take(&mut cell)),
            c => cell.push(c),
        }
    }
    if !cell.is_empty() {
        cells.push(cell);
    }
    cells
        .iter()
        .skip(usize::from(line.starts_with('|')))
        .map(|cell| cell.trim().to_owned())
        .collect()
}

fn spec_features() -> Vec<Feature> {
    features(table(PAGE, "## Spec features"))
}

fn features(table: Table) -> Vec<Feature> {
    assert_eq!(
        table.header.cells, COLUMNS,
        "{PAGE}:{}: the table's columns",
        table.header.line
    );
    table
        .rows
        .into_iter()
        .map(|row| {
            let line = row.line;
            let [name, alone, under, controller, library]: [String; 5] =
                row.cells.try_into().unwrap_or_else(|cells: Vec<String>| {
                    panic!("{PAGE}:{line}: a row of {} cells, not 5", cells.len())
                });
            Feature {
                line,
                name,
                programs: [alone, under, controller],
                library,
            }
        })
        .collect()
}

/// The calls a host says on its catalog, from the first column of the
/// catalog's table.
fn catalog_calls() -> Vec<String> {
    calls_in(&table(CATALOG_PAGE, "### What a host says on its catalog"))
}

fn calls_in(table: &Table) -> Vec<String> {
    assert_eq!(
        table.header.cells.first().map(String::as_str),
        Some("Call"),
        "{CATALOG_PAGE}:{}: the catalog table's first column",
        table.header.line
    );
    let calls: Vec<String> = table
        .rows
        .iter()
        .map(|row| {
            row.cells
                .first()
                .and_then(|cell| code_spans(cell).next())
                .unwrap_or_else(|| panic!("{CATALOG_PAGE}:{}: no call in the first cell", row.line))
                .to_owned()
        })
        .collect();
    assert!(
        !calls.is_empty(),
        "{CATALOG_PAGE}:{}: no call in the catalog table",
        table.header.line
    );
    calls
}

fn first_word(cell: &str) -> &str {
    cell.split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or_default()
}

/// Whether a cell says, after its first word, that some case is not yet
/// proved or refused, or that the program must run without a flag.
fn holds_a_condition(cell: &str) -> bool {
    let rest = cell.strip_prefix(first_word(cell)).unwrap_or(cell);
    rest.to_lowercase().contains("not yet proved")
        || rest.contains("without `--")
        || rest
            .split(|c: char| !c.is_alphanumeric())
            .any(|word| word == "No")
}

fn code_spans(cell: &str) -> impl Iterator<Item = &str> {
    cell.split('`').skip(1).step_by(2)
}

fn first_words(cell: &str) -> String {
    const WORDS: usize = 8;
    let words: Vec<&str> = cell.split_whitespace().collect();
    if words.len() > WORDS {
        format!("{} ...", words[..WORDS].join(" "))
    } else {
        words.join(" ")
    }
}

#[test]
#[expect(clippy::print_stdout, reason = "the counts are the test's report")]
fn the_spec_features_every_program_runs_are_counted() {
    let calls = catalog_calls();
    let features = spec_features();
    assert!(
        !features.is_empty(),
        "{PAGE}: no row under `## Spec features`"
    );
    let verdicts: Vec<(&Feature, Verdict<'_>)> = features
        .iter()
        .map(|feature| (feature, feature.verdict(&calls)))
        .collect();
    let without_a_condition = verdicts
        .iter()
        .filter(|(_, verdict)| matches!(verdict, Verdict::WithoutACondition))
        .count();
    let every_program = verdicts
        .iter()
        .filter(|(_, verdict)| !matches!(verdict, Verdict::KeptOut(..)))
        .count();
    let report: Vec<String> = verdicts
        .iter()
        .map(|(feature, verdict)| format!("{PAGE}:{} {}\n  {verdict}", feature.line, feature.name))
        .collect();
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("what-works-where-verdicts.txt");
    fs::write(&path, report.join("\n") + "\n").expect("the verdicts are written");
    println!("each row's verdict: {}", path.display());
    println!(
        "RESULT metric=gc_spec_features_every_program_runs value={every_program} unit=rows spread=0"
    );
    println!(
        "RESULT metric=gc_spec_features_every_program_runs_without_a_condition \
         value={without_a_condition} unit=rows spread=0"
    );
    println!(
        "RESULT metric=gc_spec_features_rows value={} unit=rows spread=0",
        features.len()
    );
}

const SPEC_HEADING: &str = "## Spec features";

fn page_with(lines: &[&str]) -> String {
    format!("{SPEC_HEADING}\n\nProse.\n\n{}\n", lines.join("\n"))
}

const HEADER: &str =
    "| Feature | Gateway alone | Gateway under a controller | Controller | Library |";
const DELIMITER: &str = "|---|---|---|---|---|";

#[test]
fn a_table_runs_to_its_first_blank_line_whatever_the_form_of_a_row() {
    let page = page_with(&[
        HEADER,
        DELIMITER,
        "| a | Yes | Yes | Yes | Yes |",
        "  | b | Yes | Yes | Yes | Yes |",
        "c | Yes | Yes | Yes | Yes",
        "| d | Yes | Yes | Yes | Yes |",
        "",
        "| e | Yes | Yes | Yes | Yes |",
    ]);
    let names: Vec<String> = features(table_in(&page, PAGE, SPEC_HEADING))
        .into_iter()
        .map(|feature| feature.name)
        .collect();
    assert_eq!(names, ["a", "b", "c", "d"]);
}

#[test]
#[should_panic(expected = "a row of 1 cells, not 5")]
fn a_line_under_the_table_that_is_no_row_fails_the_shape() {
    let page = page_with(&[
        HEADER,
        DELIMITER,
        "| a | Yes | Yes | Yes | Yes |",
        "A stray line.",
    ]);
    features(table_in(&page, PAGE, SPEC_HEADING));
}

#[test]
#[should_panic(expected = "no call in the first cell")]
fn a_catalog_row_without_a_call_fails() {
    let page = "### Catalog\n\n| Call | What |\n|---|---|\n| `a_call` | x |\n| a_call | x |\n";
    calls_in(&table_in(page, CATALOG_PAGE, "### Catalog"));
}

#[test]
fn a_cell_holds_a_condition_by_its_words_after_the_first() {
    for (cell, holds) in [
        ("Yes", false),
        ("Yes over gRPC", false),
        ("Yes. On an `epd` binding: not yet proved", true),
        ("Yes on single. No on epd", true),
        ("Yes, without `--priority-scheduler-enabled`", true),
        ("`stating_tenants`", false),
        ("Yes, for a gateway that holds requests", false),
    ] {
        assert_eq!(holds_a_condition(cell), holds, "{cell}");
    }
}

#[test]
fn a_condition_in_the_library_cell_alone_keeps_a_row_from_the_count() {
    let row = |library: &str| Feature {
        line: 1,
        name: "a".to_owned(),
        programs: ["Yes".to_owned(), "Yes".to_owned(), "Yes".to_owned()],
        library: library.to_owned(),
    };
    let calls = ["a_call".to_owned()];
    assert!(matches!(
        row("Yes").verdict(&calls),
        Verdict::WithoutACondition
    ));
    assert!(matches!(
        row("Yes on single. No on epd").verdict(&calls),
        Verdict::WithACondition("Library", _)
    ));
}
