use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::{cells_between, fence, guarantees};

type Limit = (
    &'static str,
    &'static str,
    &'static [(&'static str, &'static str)],
);

const LIMITS: [Limit; 25] = [
    (
        "An incoming `Decide` frame, unknown fields included",
        "64 KiB",
        &[(
            "service/protocol/frame_ranges.rs",
            "pub(crate) const MAX_FRAME: usize = 64 * 1024;",
        )],
    ),
    (
        "A request ID",
        "1 to 256 bytes",
        &[(
            "service/protocol/frame_ranges.rs",
            "pub(crate) const MAX_REQUEST_ID: usize = 256;",
        )],
    ),
    (
        "The headers of a request",
        "256, at positions 0 to 255",
        &[("document/spec.rs", "pub const MAX_HEADERS: usize = 256;")],
    ),
    (
        "The credits of a decide stream",
        "1,024",
        &[(
            "service/controller/decide.rs",
            "pub(crate) const WINDOW: u32 = 1_024;",
        )],
    ),
    (
        "The decide streams of a gateway",
        "256",
        &[(
            "service/controller/decide.rs",
            "pub(crate) const MAX_STREAMS: u32 = 256;",
        )],
    ),
    (
        "The wait for `Hello`",
        "5 seconds",
        &[(
            "service/controller/session.rs",
            "pub(crate) const HELLO_DEADLINE: Duration = Duration::from_secs(5);",
        )],
    ),
    (
        "The wait for each `HelloPage` behind a `Hello` that counts a lease or a pin",
        "5 seconds",
        &[(
            "service/controller/session.rs",
            "pub(crate) const HELLO_DEADLINE: Duration = Duration::from_secs(5);",
        )],
    ),
    (
        "The wait for all the pages of a `Hello`",
        "30 seconds",
        &[
            (
                "service/controller/session.rs",
                "pub(crate) const HELLO_DEADLINE: Duration = Duration::from_secs(5);",
            ),
            (
                "service/controller/session.rs",
                "const PAGES_DEADLINES: u32 = 6;",
            ),
        ],
    ),
    (
        "The leases a `Hello` counts for its pages",
        "65,536, held until the last page in 6.5 MiB",
        &[
            (
                "service/controller/hello_pages.rs",
                "pub(crate) const LEASES_MAX: u32 = HELLO_LEASES;",
            ),
            (
                "service/protocol/frame_ranges.rs",
                "pub(crate) const HELLO_LEASES: u32 = 65_536;",
            ),
        ],
    ),
    (
        "The pins a `Hello` counts for its pages",
        "65,536, held until the last page in 2 MiB",
        &[
            (
                "service/controller/hello_pages.rs",
                "pub(crate) const LEASES_MAX: u32 = HELLO_LEASES;",
            ),
            (
                "service/protocol/frame_ranges.rs",
                "pub(crate) const HELLO_LEASES: u32 = 65_536;",
            ),
        ],
    ),
    (
        "A gateway's grace after a disconnect",
        "10 seconds",
        &[(
            "service/controller/session.rs",
            "pub(crate) const GRACE_PERIOD: Duration = Duration::from_secs(10);",
        )],
    ),
    (
        "The gateways in the table",
        "4,096",
        &[(
            "service/controller/session.rs",
            "pub(crate) const PRESENT_MAX: usize = 4_096;",
        )],
    ),
    (
        "The vetoes of a gateway",
        "4,096, and 8 kinds a worker",
        &[
            (
                "service/protocol/frame_ranges.rs",
                "pub(crate) const VETOES_MAX: usize = 4_096;",
            ),
            (
                "service/controller/gateways.rs",
                "pub(crate) const KINDS_MAX: usize = 8;",
            ),
        ],
    ),
    (
        "The watches of a principal at a replica",
        "4",
        &[(
            "service/controller/workers/watch_workers.rs",
            "pub(crate) const WATCHES_MAX: usize = 4;",
        )],
    ),
    (
        "A watch page",
        "128 rows and 2 MiB of row data",
        &[
            (
                "service/controller/workers/watch_workers.rs",
                "const PAGE: usize = 128;",
            ),
            (
                "document/operator/snapshot.rs",
                "pub(crate) const PAGE_BYTES: usize = 2 * 1024 * 1024;",
            ),
        ],
    ),
    (
        "The model IDs of a watch or a snapshot",
        "128",
        &[(
            "document/operator/snapshot.rs",
            "pub(crate) const MODELS: usize = 128;",
        )],
    ),
    (
        "The snapshots that wait",
        "32",
        &[(
            "service/controller/snapshot.rs",
            "pub(crate) const SNAPSHOTS_WAITING: usize = 32;",
        )],
    ),
    (
        "The lease rows of a snapshot",
        "3,000, and 1 MiB",
        &[
            (
                "service/controller/snapshot.rs",
                "const LEASE_ROWS: usize = 3_000;",
            ),
            (
                "service/controller/snapshot.rs",
                "const LEASES_BYTES: usize = snapshot::PAGE_BYTES / 2;",
            ),
        ],
    ),
    (
        "The sides a snapshot reads of one file of leases",
        "4,096",
        &[(
            "store/memory/on_file.rs",
            "pub(crate) const SIDES_A_TURN: usize = 4_096;",
        )],
    ),
    (
        "The leases one hold of a file reads for those a `Hello`'s pages omit",
        "4,096",
        &[(
            "store/memory/on_file.rs",
            "pub(crate) const SIDES_A_TURN: usize = 4_096;",
        )],
    ),
    (
        "The leases one file remembers behind their dispatch deadline or a repeat",
        "4,096, in under 2 MiB without their preemption offers",
        &[(
            "tracking/lease.rs",
            "pub(crate) const REMEMBERED: usize = 4_096;",
        )],
    ),
    (
        "How long a file remembers such a lease",
        "120 seconds from that end",
        &[(
            "tracking/lease.rs",
            "pub(crate) const REMEMBERED_FOR: std::time::Duration = std::time::Duration::from_secs(120);",
        )],
    ),
    (
        "The gateway rows of a snapshot",
        "512 KiB",
        &[(
            "service/controller/snapshot.rs",
            "const GATEWAYS_BYTES: usize = snapshot::PAGE_BYTES / 4;",
        )],
    ),
    (
        "The watched events kept for replication",
        "4,096",
        &[(
            "service/controller/replication/mod.rs",
            "pub(crate) const WATCHED_EVENTS: usize = 4_096;",
        )],
    ),
    (
        "The snapshot restores a leader holds at once",
        "4",
        &[(
            "service/controller/replication/mod.rs",
            "const RESTORES: usize = 4;",
        )],
    ),
];

fn source() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn framed_cells(row: &str, count: usize) -> Option<Vec<String>> {
    let inner = row.strip_prefix('|')?.strip_suffix('|')?;
    if inner.ends_with('\\') {
        return None;
    }
    let cells = cells_between(inner);
    (cells.len() == count).then_some(cells)
}

fn limits_table(page: &str, faults: &mut Vec<String>) -> Vec<Vec<String>> {
    let mut fenced = false;
    let mut lines = page
        .lines()
        .map(|line| {
            if fence(line).is_some() {
                fenced = !fenced;
                return "";
            }
            if fenced {
                ""
            } else {
                line.trim_end()
            }
        })
        .skip_while(|line| *line != "| Limit | Value |");
    if lines.nth(1) != Some("|---|---|") {
        faults.push("the table of limits has no header with its ruled line".to_owned());
        return Vec::new();
    }
    let mut rows = Vec::new();
    for row in lines.take_while(|line| !line.is_empty()) {
        match framed_cells(row, 2) {
            Some(cells) => rows.push(cells),
            None => faults.push(format!(
                "a line of the table of limits is not two cells between three bars: {row:?}"
            )),
        }
    }
    rows
}

#[test]
fn the_guarantees_page_states_each_limit_as_the_crates_source_holds_it() {
    let page = fs::read_to_string(guarantees()).expect("the guarantees page is readable");
    let mut faults = Vec::new();
    let rows = limits_table(&page, &mut faults);
    let shown: Vec<(&str, &str)> = rows
        .iter()
        .map(|row| {
            (
                row.first().map_or("", String::as_str),
                row.get(1).map_or("", String::as_str),
            )
        })
        .collect();
    let held: Vec<(&str, &str)> = LIMITS
        .iter()
        .map(|(limit, value, _)| (*limit, *value))
        .collect();
    if shown != held {
        faults.push(format!(
            "the table shows {shown:?}, and this case holds {held:?}"
        ));
    }
    // Each value at its constant: the constant's line, trimmed, stands once in its file.
    for (limit, _, constants) in LIMITS {
        for (file, line) in constants {
            let text = fs::read_to_string(source().join(file))
                .expect("a source file of the crate is readable");
            let found = text.lines().filter(|read| read.trim() == *line).count();
            if found != 1 {
                faults.push(format!(
                    "the limit {limit:?}: `{line}` stands {found} times in src/{file}"
                ));
            }
        }
    }
    assert!(
        faults.is_empty(),
        "the guarantees page's limits are not the source's:\n{}",
        faults.join("\n")
    );
}

#[test]
fn a_row_of_two_cells_stands_between_three_bars_of_its_own() {
    for row in ["| a | b |", "|a|b|", "| a \\| c | b |"] {
        assert!(
            framed_cells(row, 2).is_some(),
            "a row of two cells: {row:?}"
        );
    }
    assert_eq!(
        framed_cells("| a \\| c | b |", 2),
        Some(vec!["a \\| c".to_owned(), "b".to_owned()]),
        "a bar behind a backslash is its cell's own"
    );
    for row in [
        "a | b |",
        "| a | b",
        " | a | b |",
        "|| a | b |",
        "| a | b ||",
        "| a | b | c |",
        "| a |",
        "| a | b |\\|",
    ] {
        assert!(
            framed_cells(row, 2).is_none(),
            "no row of two cells: {row:?}"
        );
    }
}

#[test]
fn the_walk_of_the_table_of_limits_reads_a_whole_table_and_nothing_else() {
    let read = |page: &str| {
        let mut faults = Vec::new();
        let rows = limits_table(page, &mut faults).len();
        (rows, faults.len())
    };
    let table = "| Limit | Value |\n|---|---|\n| a | 1 |\n| b | 2 |\n";
    let set_in = format!("    {}", table.replace("\n|", "\n    |"));
    let pages = [
        (table.to_owned(), (2, 0), "a table at the page's end"),
        (
            format!("Before.\n\n{table}\nBehind.\n"),
            (2, 0),
            "a table between two blank lines",
        ),
        (
            "| Limit | Value | \n|---|---| \n| a | 1 | \n".to_owned(),
            (1, 0),
            "blanks behind each line",
        ),
        (
            format!("```text\n| x | y |\n```\n{table}"),
            (2, 0),
            "a closed block ahead of the table",
        ),
        (
            format!("{table}```text\n```\n | Other | Value |\n |---|---|\n"),
            (2, 0),
            "a fenced block right behind the table",
        ),
        (
            format!("{table}extra | 9\n"),
            (2, 1),
            "a line right behind the last row",
        ),
        (format!("{table} | c | 3 |\n"), (2, 1), "a row set in"),
        (
            table.replace("| a | 1 |", "|| a | 1 |"),
            (1, 1),
            "a bar too many ahead of a row",
        ),
        (
            table.replace("|---|---|\n", "```text\n```\n|---|---|\n"),
            (0, 1),
            "a block between the header and its ruled line",
        ),
        (
            format!("```text\n{table}```\n"),
            (0, 1),
            "a table inside a block",
        ),
        (set_in, (0, 1), "a table set in by four blanks"),
        (
            "| Limit | Value |\n\nOutside.\n| x | 1 |\n".to_owned(),
            (0, 1),
            "a row further down behind a header with no ruled line",
        ),
    ];
    for (page, counts, what) in pages {
        assert_eq!(read(&page), counts, "{what}");
    }
    let mut faults = Vec::new();
    assert_eq!(
        limits_table(table, &mut faults),
        [["a", "1"], ["b", "2"]],
        "the rows of a whole table"
    );
    assert!(faults.is_empty(), "a whole table has no fault: {faults:?}");
}
