//! The lists of what Grand Central promises an operator, held against the
//! tests that show each promise.
//!
//! Each file under `tests/lists/` is tab-separated: a header line, then one
//! row a line, each under an id of its own.
//! - `fault-bounds.tsv`: `id says pages tests state`, the time bounds the
//!   pages state in numbers.
//! - `edge-cases.tsv`: `id says pages hand tests state`, the fleet's edge
//!   cases. `hand` is `no`, `yes` where the design asks a step, or `own-act`
//!   where the case is itself the operator's act, such as a step-down or a
//!   refused spec; an `own-act` row is counted in no total.
//! - `wrong-settings.tsv`: `id says pages outcome tests state`, what a wrong
//!   setting does: `refused` or `taken`.
//!
//! `state` is `held` where the tests named would fail if the row were false,
//! numbers included, `part` where they hold some of it and `none` where no
//! test does. It comes last, so that no line ends in an empty field.
//! `pages` names the pages that state the row, from the repository's root.
//! `tests` names each test as `<where>:<name>`: `lib` for a test function
//! under `crates/grand_central`, `gw` for one under `model_gateway`, `e2e`
//! for a cell under `crates/gateway_e2e/cells` and `doc` for a case under
//! `crates/gateway_e2e/documents`, each by its folder. Both lists are
//! separated by spaces.

use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
};

/// A list's file and the columns its header names.
struct List {
    file: &'static str,
    columns: &'static [&'static str],
}

const FAULT_BOUNDS: List = List {
    file: "fault-bounds.tsv",
    columns: &["id", "says", "pages", "tests", "state"],
};
const EDGE_CASES: List = List {
    file: "edge-cases.tsv",
    columns: &["id", "says", "pages", "hand", "tests", "state"],
};
const WRONG_SETTINGS: List = List {
    file: "wrong-settings.tsv",
    columns: &["id", "says", "pages", "outcome", "tests", "state"],
};

/// The words a column takes, where it takes a fixed few.
fn words_of(column: &str) -> Option<&'static [&'static str]> {
    match column {
        "state" => Some(&["held", "part", "none"]),
        "hand" => Some(&["no", "yes", "own-act"]),
        "outcome" => Some(&["refused", "taken"]),
        _ => None,
    }
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A row of a list: the file and line it stands on, and its fields by column.
struct Row {
    place: String,
    fields: HashMap<&'static str, String>,
}

impl Row {
    /// The row's field under `column`, empty where its list has no such column.
    fn field(&self, column: &str) -> &str {
        self.fields.get(column).map_or("", String::as_str)
    }

    fn named(&self, column: &str) -> impl Iterator<Item = &str> {
        self.field(column)
            .split(' ')
            .filter(|word| !word.is_empty())
    }

    fn counted(&self) -> bool {
        self.field("hand") != "own-act"
    }

    /// Whether the row counts as held, or what keeps it from counting.
    fn verdict(&self) -> &str {
        match (self.field("hand"), self.field("state")) {
            ("own-act", _) => "own act, not counted",
            ("yes", "held") => "held, with a hand",
            (_, state) => state,
        }
    }
}

/// The rows of `list`, or the place of the first line that does not read as one.
fn rows(list: &List) -> Result<Vec<Row>, String> {
    let shown = format!("tests/lists/{}", list.file);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(&shown);
    let text = fs::read_to_string(path).map_err(|error| format!("{shown}: {error}"))?;
    rows_in(list, &shown, &text)
}

/// The rows `text` states as `list`, `shown` naming its file, or the place
/// of the first line that does not read as one or states an id again.
fn rows_in(list: &List, shown: &str, text: &str) -> Result<Vec<Row>, String> {
    let mut first_of_id = HashMap::new();
    let mut lines = text.lines().zip(1..);
    if lines.next().map(|(header, _)| header) != Some(list.columns.join("\t").as_str()) {
        return Err(format!(
            "{shown}:1: the header is not `{}` separated by tabs",
            list.columns.join(" ")
        ));
    }
    lines
        .map(|(line, number)| {
            let place = format!("{shown}:{number}");
            let cells: Vec<&str> = line.split('\t').collect();
            if cells.len() != list.columns.len() {
                return Err(format!(
                    "{place}: {} fields where the header names {}",
                    cells.len(),
                    list.columns.len()
                ));
            }
            for (column, field) in list.columns.iter().zip(&cells) {
                let free = matches!(*column, "pages" | "tests");
                let takes = words_of(column).is_none_or(|words| words.contains(field));
                if (field.is_empty() && !free) || !takes {
                    return Err(format!("{place}: `{column}` cannot be `{field}`"));
                }
            }
            if let Some(first) = first_of_id.insert(cells[0], place.clone()) {
                return Err(format!(
                    "{place}: row {} is stated again; it first stands at {first}",
                    cells[0]
                ));
            }
            let fields = list.columns.iter().copied();
            let fields = fields.zip(cells.into_iter().map(str::to_owned)).collect();
            Ok(Row { place, fields })
        })
        .collect()
}

/// The test functions of the library's tree and of the gateway's.
struct Sources {
    library: HashSet<String>,
    gateway: HashSet<String>,
}

impl Sources {
    /// The trees' tests, or the path that could not be read and why.
    fn read() -> Result<Self, String> {
        Ok(Self {
            library: tests_under(Path::new(env!("CARGO_MANIFEST_DIR")))?,
            gateway: tests_under(&repository().join("model_gateway"))?,
        })
    }

    /// Whether the test named `<where>:<name>` exists, or `None` where the
    /// name does not read so.
    fn has(&self, test: &str) -> Option<bool> {
        let (place, name) = test.split_once(':').filter(|(_, name)| !name.is_empty())?;
        let e2e = repository().join("crates/gateway_e2e");
        match place {
            "lib" => Some(self.library.contains(name)),
            "gw" => Some(self.gateway.contains(name)),
            "e2e" => Some(e2e.join("cells").join(name).join("cell.yaml").is_file()),
            "doc" => Some(e2e.join("documents").join(name).join("case.yaml").is_file()),
            _ => None,
        }
    }
}

/// The names of the test functions in the Rust files under `folder`.
fn tests_under(folder: &Path) -> Result<HashSet<String>, String> {
    let unread = |path: &Path, error: io::Error| format!("{}: {error}", path.display());
    let mut names = HashSet::new();
    for entry in fs::read_dir(folder).map_err(|error| unread(folder, error))? {
        let path = entry.map_err(|error| unread(folder, error))?.path();
        if path.is_dir() {
            names.extend(tests_under(&path)?);
        } else if path.extension().is_some_and(|kind| kind == "rs") {
            let text = fs::read_to_string(&path).map_err(|error| unread(&path, error))?;
            names.extend(tests_in(&code_of(&text)));
        }
    }
    Ok(names)
}

fn in_a_name(letter: char) -> bool {
    letter.is_alphanumeric() || letter == '_'
}

/// The functions of `code` that an attribute such as `#[test]` or
/// `#[tokio::test]` marks.
fn tests_in(code: &str) -> Vec<String> {
    code.match_indices("fn ")
        .filter(|(at, _)| !code[..*at].ends_with(in_a_name) && marked_a_test(&code[..*at]))
        .map(|(at, _)| {
            code[at + 3..]
                .trim_start()
                .chars()
                .take_while(|c| in_a_name(*c))
                .collect()
        })
        .filter(|name: &String| !name.is_empty())
        .collect()
}

/// Whether the attributes that end `before` mark the function after them a test.
fn marked_a_test(mut before: &str) -> bool {
    loop {
        before = before.trim_end();
        if let Some(inside) = before.strip_suffix(']') {
            let Some(open) = attribute_start(inside) else {
                return false;
            };
            let path = inside[open + 2..]
                .split(['(', '='])
                .next()
                .unwrap_or_default();
            let path = path.trim();
            if path == "test" || path.ends_with("::test") {
                return true;
            }
            before = &inside[..open];
        } else if let Some(word) = ["async", "unsafe", "const", "pub"]
            .into_iter()
            .find(|word| {
                before
                    .strip_suffix(word)
                    .is_some_and(|rest| !rest.ends_with(in_a_name))
            })
        {
            before = &before[..before.len() - word.len()];
        } else {
            return false;
        }
    }
}

/// Where the `#[` stands whose `]` ends `inside`.
fn attribute_start(inside: &str) -> Option<usize> {
    let mut depth = 1;
    for (at, letter) in inside.char_indices().rev() {
        depth += match letter {
            ']' => 1,
            '[' => -1,
            _ => 0,
        };
        if depth == 0 {
            return inside[..at].strip_suffix('#').map(str::len);
        }
    }
    None
}

/// `text` with its comments and the insides of its string and character
/// literals blanked, so that a name quoted in either is not read as code.
fn code_of(text: &str) -> String {
    let mut code = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(letter) = rest.chars().next() {
        let literal = if rest.starts_with("//") {
            rest.find('\n').unwrap_or(rest.len())
        } else if rest.starts_with("/*") {
            block_comment(rest)
        } else if letter == '"' {
            quoted(rest)
        } else if letter == 'r'
            && matches!(code.rsplit(|c| !in_a_name(c)).next(), Some("" | "b" | "c"))
        {
            raw_string(rest).unwrap_or(0)
        } else if letter == '\'' {
            character(rest).unwrap_or(0)
        } else {
            0
        };
        if literal == 0 {
            code.push(letter);
            rest = &rest[letter.len_utf8()..];
        } else {
            code.push(' ');
            rest = &rest[literal..];
        }
    }
    code
}

/// The length of the block comment `rest` starts with, nested ones included.
fn block_comment(rest: &str) -> usize {
    let mut depth = 0;
    let mut at = 0;
    while at < rest.len() {
        if rest[at..].starts_with("/*") {
            depth += 1;
            at += 2;
        } else if rest[at..].starts_with("*/") {
            depth -= 1;
            at += 2;
            if depth == 0 {
                return at;
            }
        } else {
            at += rest[at..].chars().next().map_or(1, char::len_utf8);
        }
    }
    rest.len()
}

/// The length of the string literal `rest` starts with.
fn quoted(rest: &str) -> usize {
    let mut letters = rest.char_indices().skip(1);
    while let Some((at, letter)) = letters.next() {
        match letter {
            '\\' => {
                letters.next();
            }
            '"' => return at + 1,
            _ => {}
        }
    }
    rest.len()
}

/// The length of the raw string `rest` starts with, if it starts with one
/// rather than a name such as `r#type`.
fn raw_string(rest: &str) -> Option<usize> {
    let hashes = rest[1..].len() - rest[1..].trim_start_matches('#').len();
    let body = rest[1 + hashes..].strip_prefix('"')?;
    let end = format!("\"{}", "#".repeat(hashes));
    Some(
        body.find(&end)
            .map_or(rest.len(), |at| rest.len() - body.len() + at + end.len()),
    )
}

/// The length of the character literal `rest` starts with, if it starts
/// with one rather than a lifetime.
fn character(rest: &str) -> Option<usize> {
    let mut letters = rest.char_indices().skip(1);
    let (_, first) = letters.next()?;
    if first == '\\' {
        letters.next();
        return letters
            .find(|(_, letter)| *letter == '\'')
            .map(|(at, _)| at + 1);
    }
    letters
        .next()
        .filter(|(_, letter)| *letter == '\'')
        .map(|(at, _)| at + 1)
}

/// What a row claims that the source does not hold.
fn faults_of(row: &Row, file: &str, sources: &Sources) -> Vec<String> {
    let (place, id) = (&row.place, row.field("id"));
    let mut faults = Vec::new();
    for page in row.named("pages") {
        if !repository().join(page).is_file() {
            faults.push(format!(
                "{place}: row {id} names the page {page}, which is not there"
            ));
        }
    }
    let state = row.field("state");
    if (state == "none") != (row.named("tests").next().is_none()) {
        faults.push(format!(
            "{place}: row {id} is `{state}`; a `none` row names no test and any other names one"
        ));
    }
    for test in row.named("tests") {
        match sources.has(test) {
            Some(true) => {}
            Some(false) => faults.push(format!(
                "{place}: row {id} names {test}, which the source does not define: rename it in \
                 `tests/lists/{file}`, or drop it and mark the row `part` or `none`"
            )),
            None => faults.push(format!(
                "{place}: row {id} names {test}, which is not `<where>:<name>` with `lib`, `gw`, \
                 `e2e` or `doc`"
            )),
        }
    }
    faults
}

/// What a list's rows show: the faults found, each row's verdict, and how
/// many rows are held of those counted.
#[derive(Default)]
struct Reading {
    faults: Vec<String>,
    verdicts: String,
    held: usize,
    counted: usize,
}

fn read(list: &List, sources: &Sources) -> Reading {
    let rows = match rows(list) {
        Ok(rows) => rows,
        Err(fault) => {
            return Reading {
                faults: vec![fault],
                ..Reading::default()
            }
        }
    };
    let file = list.file;
    Reading {
        faults: rows
            .iter()
            .flat_map(|row| faults_of(row, file, sources))
            .collect(),
        verdicts: rows
            .iter()
            .map(|row| format!("{file}\t{}\t{}\n", row.field("id"), row.verdict()))
            .collect(),
        held: rows.iter().filter(|row| row.verdict() == "held").count(),
        counted: rows.iter().filter(|row| row.counted()).count(),
    }
}

#[test]
fn a_list_that_states_an_id_twice_is_refused_at_the_second() {
    let text = "id\tsays\tpages\ttests\tstate\n1\tOne.\t\t\tnone\n1\tOne again.\t\t\tnone\n";
    let refused = rows_in(&FAULT_BOUNDS, "fault-bounds.tsv", text).err();
    assert_eq!(
        refused.as_deref(),
        Some("fault-bounds.tsv:3: row 1 is stated again; it first stands at fault-bounds.tsv:2")
    );
}

#[test]
#[expect(clippy::print_stdout, reason = "the counts are the test's report")]
fn every_test_a_stated_list_names_exists_and_its_held_rows_are_counted() {
    let sources = Sources::read().unwrap_or_else(|fault| panic!("{fault}"));
    let [bounds, edge_cases, settings] =
        [FAULT_BOUNDS, EDGE_CASES, WRONG_SETTINGS].map(|list| read(&list, &sources));
    let readings = [&bounds, &edge_cases, &settings];

    let verdicts = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("stated-lists.tsv");
    let written: String = readings
        .iter()
        .map(|reading| reading.verdicts.as_str())
        .collect();
    fs::write(&verdicts, written).expect("the verdicts are written");
    println!("each row's verdict: {}", verdicts.display());

    let faults: Vec<&str> = readings
        .iter()
        .flat_map(|reading| reading.faults.iter().map(String::as_str))
        .collect();
    assert!(faults.is_empty(), "{}", faults.join("\n"));

    println!("bounds held: {} of {}", bounds.held, bounds.counted);
    println!(
        "edge cases held with no hand: {} of {}",
        edge_cases.held, edge_cases.counted
    );
    println!(
        "wrong settings held: {} of {}",
        settings.held, settings.counted
    );
    for (metric, value) in [
        ("gc_fault_bounds_held", bounds.held),
        ("gc_fleet_edge_cases_held", edge_cases.held),
        ("gc_fleet_edge_cases_counted", edge_cases.counted),
        ("gc_wrong_settings_held", settings.held),
    ] {
        println!("RESULT metric={metric} value={value} unit=rows spread=0");
    }
}
