use std::{fs, path::Path};

use super::*;

/// A small table's text: its head, then `cells`.
fn table(cells: &str) -> String {
    format!(
        "sizes = [8, 64]\ncounts = [100, 300]\n\n\
         [program.engine]\npackage = \"a-package\"\nbench = \"a_bench\"\ncounted = \"decisions\"\n\n\
         {cells}"
    )
}

/// One cell's text: its name, its line, and more lines of its own.
fn cell(name: &str, args: &str, more: &str) -> String {
    format!(
        "[[cell]]\nname = \"{name}\"\npart = \"A part.\"\nprogram = \"engine\"\nargs = \"{args}\"\n{more}\n"
    )
}

const LINE: &str = "--workers {workers} --decisions {count}";

fn refused(text: &str) -> String {
    format!("{:#}", Table::parse(text).unwrap_err())
}

#[test]
fn the_harness_own_table_names_its_cells_and_what_each_is_read_beside() {
    let table = Table::builtin().unwrap();
    assert_eq!(table.sizes, [8, 64, 512]);
    let cells: Vec<(&str, Option<&str>)> = table
        .cells
        .iter()
        .map(|cell| (cell.name.as_str(), cell.control.as_deref()))
        .collect();
    assert_eq!(
        cells,
        [
            ("plain", None),
            ("rate-limit", Some("plain")),
            ("rate-limit-refused", None),
            ("pair", None),
            ("has-capacity", Some("pair")),
            ("all-overloaded", Some("plain")),
            ("admitted", Some("plain")),
            ("ticket", None),
            ("scheduler-pass", Some("ticket")),
            ("turn-fifo", Some("plain")),
            ("turn-first-fit", Some("plain")),
            ("turn-best-fit", Some("plain")),
            ("turn-smallest-first", Some("plain")),
            ("turn-tenant-fair", Some("plain")),
            ("eviction", None),
            ("sessions", None),
            ("sessions-first", None),
        ]
    );
    // A cell that meets a new key at every counted decision runs past the untimed
    // first ones: 4,096 of them or eight a worker, and 256 more of its caller. Each
    // cell's shorter run stands over that.
    let untimed = 4_096.max(8 * u64::from(*table.sizes.iter().max().unwrap())) + 256;
    for cell in &table.cells {
        assert!(table.counts_of(cell, None)[0] > untimed, "{}", cell.name);
    }
    // Such a cell states its lengths as its own: a run that is asked shorter ones
    // leaves them, and so still reads a new key a counted decision.
    let fresh = |cell: &&Cell| cell.args.contains("--new-keys");
    let short = Some([100, 200]);
    assert!(table.cells.iter().any(|cell| fresh(&cell)));
    for cell in table.cells.iter().filter(fresh) {
        assert!(table.counts_of(cell, short)[0] > untimed, "{}", cell.name);
    }
}

#[test]
fn a_line_takes_the_pool_size_and_the_run_length() {
    let table = Table::parse(&table(&cell("plain", LINE, ""))).unwrap();
    let plain = table.cell("plain").unwrap();
    assert_eq!(
        plain.line(64, 300),
        ["--workers", "64", "--decisions", "300"]
    );
}

#[test]
fn a_table_is_refused_by_what_is_wrong_in_it() {
    let plain = cell("plain", LINE, "");
    let cases = [
        (table(&cell("plain", LINE, "colour = 1")), "unknown field"),
        (
            table(&plain).replace("\"engine\"\nargs", "\"other\"\nargs"),
            "no program",
        ),
        (
            table(&cell("plain", "--decisions {count}", "")),
            "{workers} once",
        ),
        (
            table(&cell("plain", "--workers {workers}", "")),
            "{count} once",
        ),
        (
            table(&cell("plain", &format!("{LINE} --more {{count}}"), "")),
            "{count} once",
        ),
        // A bench takes the last: the row of 512 workers would run eight.
        (
            table(&cell("plain", &format!("{LINE} --workers 8"), "")),
            "names --workers twice",
        ),
        (table(&format!("{plain}{plain}")), "stands twice"),
        (table(&cell("Plain cell", LINE, "")), "lower-case"),
        (
            table(&cell("plain", LINE, "control = \"plain\"")),
            "no other cell",
        ),
        (
            table(&cell("plain", LINE, "control = \"absent\"")),
            "no other cell",
        ),
        (
            table(&cell("plain", LINE, "counts = [300, 100]")),
            "the shorter first",
        ),
        (
            table(&plain).replace("[100, 300]", "[300, 300]"),
            "the shorter first",
        ),
        (table(&plain).replace("[8, 64]", "[]"), "sizes"),
        (table(&plain).replace("[8, 64]", "[8, 8]"), "none twice"),
        // A side's folder keeps its commit under this name.
        (table(&plain).replace("engine", "commit"), "not `commit`"),
        (
            table(&plain)
                .replace("[program.engine]", "[program.\"an/engine\"]")
                .replace("program = \"engine\"", "program = \"an/engine\""),
            "digits, `-` and `_`",
        ),
        (table(""), "missing field"),
    ];
    for (text, word) in cases {
        let error = refused(&text);
        assert!(error.contains(word), "{error:?} lacks {word:?}");
    }
}

#[test]
fn a_named_cell_brings_the_cell_it_is_read_beside() {
    let cells = [
        cell("plain", LINE, ""),
        cell("turn", LINE, "control = \"plain\""),
        cell("eviction", LINE, "control = \"turn\""),
        cell("sessions", LINE, "counts = [1000, 3000]"),
    ];
    let table = Table::parse(&table(&cells.concat())).unwrap();
    let names = |asked: &[&str]| -> Vec<String> {
        let asked: Vec<String> = asked.iter().map(ToString::to_string).collect();
        let cells = table.selected(&asked).unwrap();
        cells.into_iter().map(|cell| cell.name.clone()).collect()
    };
    assert_eq!(names(&[]), ["plain", "turn", "eviction", "sessions"]);
    // A control's control comes too, and the table's order stays.
    assert_eq!(names(&["eviction"]), ["plain", "turn", "eviction"]);
    assert_eq!(names(&["sessions", "turn"]), ["plain", "turn", "sessions"]);
    let error = table.selected(&["absent".to_string()]).unwrap_err();
    assert!(format!("{error:#}").contains("plain, turn, eviction, sessions"));
    // A cell runs by its own two lengths where it has them. The lengths a run is asked
    // take the table's place, and no cell's own.
    let (plain, sessions) = (
        table.cell("plain").unwrap(),
        table.cell("sessions").unwrap(),
    );
    assert_eq!(table.counts_of(plain, None), [100, 300]);
    assert_eq!(table.counts_of(plain, Some([10, 20])), [10, 20]);
    assert_eq!(table.counts_of(sessions, None), [1000, 3000]);
    assert_eq!(table.counts_of(sessions, Some([10, 20])), [1000, 3000]);
}

/// The text of a bench target's sources under `dir`: the file of the target's name,
/// and every file of a folder of that name.
fn sources(dir: &Path, bench: &str, inside: bool, text: &mut String) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            let named = path.file_name().is_some_and(|name| name == bench);
            sources(&path, bench, inside || named, text);
        } else if path.extension().is_some_and(|extension| extension == "rs")
            && (inside || path.file_stem().is_some_and(|stem| stem == bench))
        {
            text.push_str(&fs::read_to_string(&path).unwrap());
        }
    }
}

/// A change that retires a switch of a bench, or a cell of it, turns the table's line
/// in the same change: every switch a line names is an arm of its program's reader, and
/// every cell it names is one the program has. Whether a line runs, a run alone shows.
#[test]
fn every_switch_of_a_line_is_one_its_bench_program_reads() {
    let table = Table::builtin().unwrap();
    let benches = Path::new(env!("CARGO_MANIFEST_DIR")).join("../grand_central/benches");
    for (name, program) in &table.programs {
        assert_eq!(
            program.package, "smg-grand-central",
            "{name}: this check reads the benches of the Grand Central crate alone"
        );
        let mut source = String::new();
        sources(&benches, &program.bench, false, &mut source);
        assert!(
            !source.is_empty(),
            "no source of the bench {}",
            program.bench
        );
        for cell in table.cells.iter().filter(|cell| &cell.program == name) {
            let words: Vec<&str> = cell.args.split_whitespace().collect();
            for (at, word) in words.iter().enumerate() {
                if !word.starts_with("--") {
                    continue;
                }
                // The arm that takes the switch: a comment or a refusal that still
                // names a retired one is no arm.
                assert!(
                    source.contains(&format!("\"{word}\" =>")),
                    "cell {}: the bench {} reads no switch {word}",
                    cell.name,
                    program.bench
                );
                if *word == "--cell" {
                    let named = format!("name: \"{}\"", words[at + 1]);
                    assert!(
                        source.contains(&named),
                        "cell {}: the bench has no cell {}",
                        cell.name,
                        words[at + 1]
                    );
                }
            }
        }
    }
}
