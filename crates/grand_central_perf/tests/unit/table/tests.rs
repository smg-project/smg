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
            ("rate-limit-kinds", Some("rate-limit")),
            ("rate-limit-refused", None),
            ("pair", None),
            ("has-capacity", Some("pair")),
            ("has-capacity-set", Some("pair")),
            ("pair-two", None),
            ("half-full", Some("pair-two")),
            ("all-but-one-full", Some("pair-two")),
            ("gate-flip", Some("pair-two")),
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
            ("sessions-no-key", None),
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

#[test]
fn gate_flip_times_both_updates_below_the_draw_floor_and_with_block_counts() {
    let table = Table::builtin().expect("the built-in table");
    let control = table.cell("pair-two").expect("the control");
    let flips = table.cell("gate-flip").expect("the two flips");
    for workers in [4, 8, 64, 512, 513, 1024, 1025] {
        let mut expected = control.line(workers, 100);
        expected.extend(["--flips".to_owned(), "1".to_owned()]);
        assert_eq!(flips.line(workers, 100), expected);
    }
    // At four workers the engine never asks for the sets. The timed call must flip them itself.
    let bench = include_str!("../../../../grand_central/benches/in_process/pair.rs");
    let mut updates = bench.split("measure(").skip(1).filter_map(|call| {
        let (call, _) = call.split_once("});")?;
        let (_, turn) = call.split_once("|seed| {")?;
        let (before_placement, _) = turn.split_once("decide(seed)")?;
        before_placement.split_once(".refuse(")
    });
    assert!(
        updates.any(|(_, rest)| rest.starts_with("0)") && rest.contains(".open(0)")),
        "a measured turn must refuse and reopen the first place before placing"
    );
}

#[test]
fn the_refused_set_cells_request_their_live_gate_workloads() {
    let table = Table::builtin().expect("the built-in table");
    for (name, policy, no_room) in [
        ("has-capacity-set", "pair_round_robin", None),
        ("pair-two", "pair_power_of_two", None),
        ("half-full", "pair_power_of_two", Some("half")),
        ("all-but-one-full", "pair_power_of_two", Some("all-but-one")),
        ("gate-flip", "pair_power_of_two", None),
    ] {
        let line = table.cell(name).expect("the refusal cell").line(8, 100);
        let value = |key: &str| {
            line.windows(2)
                .find(|pair| pair[0] == key)
                .map(|pair| pair[1].as_str())
        };
        assert_eq!(value("--cell"), Some(policy), "{name}");
        assert_eq!(value("--live-gates"), Some("1"), "{name}");
        assert_eq!(value("--refused-set"), Some("1"), "{name}");
        assert_eq!(value("--no-room"), no_room, "{name}");
    }
}

/// The bench's mix of a turn's number into its seed, letter for letter.
fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// The `sessions` cell against a base whose bench is from before the untimed request of
/// every session. On such a bench a caller's turn states the key of its seed among
/// 4,096, the list's untimed first requests state the keys of its first 4,096 turns, and
/// its first 256 turns are untimed too: 2,611 keys are met ahead of the counted
/// requests, and the last key at the 37,894th of them. The cell's own two lengths stand
/// over that request, so the requests between them all come back on such a base, as
/// they do on the head: the two sides' differences count one workload. A run that is
/// asked shorter lengths leaves the cell's own.
#[test]
fn the_sessions_cell_runs_past_the_last_first_request_of_an_older_bench() {
    const SESSIONS: usize = 4_096;
    const CALLER_WARM: u64 = 256;
    // This replay is of the bench as its source stands: its mix, its sessions, the
    // seed of a caller's turn, and the untimed turns of the list and of a caller.
    let benches = Path::new(env!("CARGO_MANIFEST_DIR")).join("../grand_central/benches");
    let mut source = String::new();
    sources(&benches, "in_process", false, &mut source);
    let letters = [
        "value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);",
        "value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);",
        "value ^ (value >> 31)",
        "(0..4_096).map(one).collect()",
        "(seed % sessions.len() as u64) as usize",
        "let seed = |turn: u64| mix(caller << 40 | turn);",
        "for turn in 0..(run.workers as u64 * 8).max(4_096) {",
        "const CALLER_WARM: u64 = 256;",
        "for at in CALLER_WARM..CALLER_WARM + decisions {",
    ];
    for letters in letters {
        assert!(source.contains(letters), "the bench has no `{letters}`");
    }
    // The first caller's turn `at` takes the seed `mix(at)`, and so did the list's
    // untimed request `at`: the keys are met in the order of the turns.
    let mut met = vec![false; SESSIONS];
    let (mut left, mut turns, mut ahead) = (SESSIONS, 0_u64, 0);
    while left > 0 {
        if turns == SESSIONS as u64 {
            ahead = SESSIONS - left;
        }
        let key = (mix(turns) % SESSIONS as u64) as usize;
        left -= usize::from(!std::mem::replace(&mut met[key], true));
        turns += 1;
    }
    let last_first = turns - CALLER_WARM;
    assert_eq!((ahead, last_first), (2_611, 37_894));

    let table = Table::builtin().unwrap();
    let sessions = table.cell("sessions").unwrap();
    assert!(sessions.args.contains("--callers 1 ") && !sessions.args.contains("--new-keys"));
    // At the table's sizes the list's untimed requests are those 4,096: eight a worker
    // is no more.
    assert!(table.sizes.iter().all(|&workers| workers * 8 <= 4_096));
    for asked in [None, Some([100, 200])] {
        let shorter = table.counts_of(sessions, asked)[0];
        assert!(shorter >= last_first, "{shorter} of {asked:?}");
    }
}
