use std::{cell::Cell as Counter, fs, path::Path};

use super::*;
use crate::programs::Side;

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
    let table = Table::current().expect("the current table");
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
            ("has-capacity-one-in-eight", Some("has-capacity")),
            ("has-capacity-half", Some("has-capacity")),
            ("has-capacity-all-but-one", Some("has-capacity")),
            ("has-capacity-all", Some("has-capacity")),
            ("has-capacity-set", Some("pair")),
            ("pair-two", None),
            ("half-full", Some("pair-two")),
            ("all-but-one-full", Some("pair-two")),
            ("all-full", Some("pair-two")),
            ("gate-flip", Some("pair-two")),
            ("pair-decode-later", None),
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
            ("sessions-held", None),
            ("sessions-ruled", None),
            ("consistent-hashing", None),
            ("consistent-hashing-no-key", None),
            ("consistent-hashing-by-header", Some("consistent-hashing")),
            (
                "consistent-hashing-by-header-no-key",
                Some("consistent-hashing-no-key"),
            ),
            ("random", None),
            ("round-robin", None),
            ("passthrough", None),
            ("least-load", Some("plain")),
            ("bucket", Some("plain")),
            ("pair-bucket", None),
            ("prefix-hash", None),
            ("manual", None),
            ("cache-aware", None),
            ("cache-aware-held", None),
            ("cache-aware-no-holder", None),
            ("pick-random", None),
            ("pick-round-robin", Some("pick-random")),
            ("pick-passthrough", Some("pick-random")),
            ("pick-best", Some("pick-random")),
            ("pick-best-sample", Some("pick-best")),
            ("pick-best-with-temperature", Some("pick-best")),
            ("pick-count-first", Some("pick-best")),
            ("pick-power-of-two", Some("pick-random")),
            ("pick-power-of-two-count-first", Some("pick-power-of-two")),
            ("filter-healthy", Some("pick-best")),
            ("filter-not-overloaded", Some("pick-best")),
            ("filter-has-capacity", Some("pick-best")),
            ("filter-has-room", Some("pick-best")),
            ("filter-not-tried", Some("pick-best")),
            ("score-least-load", Some("pick-best")),
            ("score-least-requests", Some("pick-best")),
            ("score-fewest-sessions", Some("pick-best")),
            ("score-session-affinity", Some("pick-best")),
            (
                "score-session-affinity-pinned",
                Some("score-session-affinity"),
            ),
            ("score-prefix-affinity", Some("pick-best")),
            ("score-kv-pressure", Some("pick-best")),
            ("score-warmup-slice", Some("pick-best")),
            ("score-bucket", Some("pick-best")),
            ("score-consistent-hash", Some("pick-best")),
            ("score-resident-work", Some("pick-best")),
            ("score-least-cost", Some("pick-best")),
            ("plugins-1", Some("pick-best")),
            ("plugins-4", Some("pick-best")),
            ("plugins-16", Some("pick-best")),
            ("filters-16", Some("pick-best")),
            ("plugins-16-plain-stages", Some("plugins-16")),
            ("compose-prefix-least-load-sample", Some("plain")),
            ("compose-least-load-sample", Some("plain")),
            ("limit-requests", Some("plain")),
            ("limit-tokens", Some("limit-requests")),
            ("limit-kinds", Some("limit-tokens")),
            ("limit-both", Some("plain")),
            ("tenants-1", Some("plain")),
            ("tenants-1000", Some("plain")),
            ("tenants-50000", Some("plain")),
            ("tenants-new", Some("tenants-1")),
            ("canary-half", Some("decide-at")),
            ("shadow-twin", Some("plain")),
            ("bindings-16", Some("plain")),
            ("bindings-256", Some("bindings-16")),
            ("decide-at", None),
            ("spec-validate", Some("list-new")),
            ("spec-apply", Some("spec-validate")),
            ("list-new", Some("decide-at")),
            ("sessions-million", None),
            ("served", None),
        ]
    );
    // Even the shorter run must outlast the list's warm-up and the caller's.
    let untimed = 4_096.max(8 * u64::from(*table.sizes.iter().max().unwrap())) + 256;
    for cell in &table.cells {
        assert!(table.counts_of(cell, None)[0] > untimed, "{}", cell.name);
    }
    // For new keys even an override must leave the difference past the warm-up.
    let fresh = |cell: &&Cell| cell.args.contains("--new-keys");
    let short = Some([100, 200]);
    assert!(table.cells.iter().any(|cell| fresh(&cell)));
    for cell in table.cells.iter().filter(fresh) {
        assert!(table.counts_of(cell, short)[0] > untimed, "{}", cell.name);
    }
}

#[test]
fn a_checkout_and_a_folder_without_a_table_only_run_the_original_cells() {
    let current = include_str!("../../../cells.toml");
    let head = Table::current().expect("the current table");
    let original = Table::builtin().expect("the original table");
    let names = original.cells.iter().map(|cell| cell.name.as_str());
    assert_eq!(
        names.collect::<Vec<_>>(),
        [
            "plain",
            "rate-limit",
            "rate-limit-refused",
            "pair",
            "has-capacity",
            "all-overloaded",
            "admitted",
            "ticket",
            "scheduler-pass",
            "turn-fifo",
            "turn-first-fit",
            "turn-best-fit",
            "turn-smallest-first",
            "turn-tenant-fair",
            "eviction",
            "sessions",
            "sessions-first",
        ]
    );
    assert!(original
        .cells
        .iter()
        .all(|cell| !cell.args.contains("composed")));
    for (text, expected) in [
        (None, &original),
        (Some(BUILTIN), &original),
        (Some(current), &head),
    ] {
        let dir = tempfile::tempdir().expect("a programs folder");
        if let Some(text) = text {
            fs::write(dir.path().join(FILE), text).expect("the table copied by a build");
        }
        let side = Side::open("base", dir.path()).expect("the base");
        assert_eq!(&side.table, expected);
    }
}

#[test]
fn each_rebuild_adds_one_step_to_the_same_decision() {
    let table = Table::current().expect("the current table");
    let plain = table.cell("decide-at").expect("the plain decision");
    let steps = [
        ("list-new", "list", "decide-at"),
        ("spec-validate", "validate", "list-new"),
        ("spec-apply", "apply", "spec-validate"),
    ];
    for (name, mode, control) in steps {
        let cell = table.cell(name).expect("a rebuild");
        assert_eq!(cell.control.as_deref(), Some(control), "{name}");
        assert_eq!(cell.program, plain.program, "{name}");
        assert_eq!(cell.args, format!("{} --rebuild {mode}", plain.args));
        assert_eq!(cell.counts, Some([5_000, 15_000]), "{name}");
    }
}

#[test]
fn sessions_ruled_cell_covers_ruled_sticky_pin_hits() {
    let table = Table::current().expect("the current table");
    let cell = table
        .cell("sessions-ruled")
        .expect("the sessions-ruled cell");
    assert_eq!(cell.set, CellSet::PullRequest);
    assert_eq!(cell.control, None);
    assert_eq!(cell.program, "in_process");
    assert_eq!(
        cell.line(64, 20_000),
        [
            "--cell",
            "session_affinity_sessions",
            "--workers",
            "64",
            "--callers",
            "1",
            "--decisions",
            "20000",
            "--entry",
            "place_keyed_ruled",
            "--upkeep-thread",
            "0",
        ]
    );
}

#[test]
fn score_session_affinity_pinned_cell_covers_keyed_armed_scoring() {
    let table = Table::current().expect("the current table");
    let cell = table
        .cell("score-session-affinity-pinned")
        .expect("the score-session-affinity-pinned cell");
    assert_eq!(cell.set, CellSet::PullRequest);
    assert_eq!(cell.control.as_deref(), Some("score-session-affinity"));
    assert_eq!(cell.program, "in_process");
    assert_eq!(
        cell.line(64, 20_000),
        [
            "--cell",
            "session_affinity_pinned",
            "--workers",
            "64",
            "--callers",
            "1",
            "--decisions",
            "20000",
            "--entry",
            "place_keyed",
            "--upkeep-thread",
            "0",
        ]
    );
}

#[test]
fn consistent_hashing_cells_cover_keyed_and_unkeyed_ring_decisions() {
    let table = Table::current().expect("the current table");
    assert_eq!(table.sizes, [8, 64, 512]);
    let cases = [
        (
            "consistent-hashing",
            "consistent_hashing",
            "decide_at",
            None,
        ),
        (
            "consistent-hashing-no-key",
            "consistent_hashing_no_key",
            "place",
            None,
        ),
        (
            "consistent-hashing-by-header",
            "consistent_hashing_by_header",
            "decide_at",
            Some("consistent-hashing"),
        ),
        (
            "consistent-hashing-by-header-no-key",
            "consistent_hashing_by_header_no_key",
            "place",
            Some("consistent-hashing-no-key"),
        ),
    ];
    for (name, bench_cell, entry, control) in cases {
        let cell = table.cell(name).expect("a consistent-hashing cell");
        assert_eq!(cell.set, CellSet::PullRequest, "{name}");
        assert_eq!(cell.control.as_deref(), control, "{name}");
        assert_eq!(cell.program, "in_process", "{name}");
        assert_eq!(
            cell.line(64, 20_000),
            [
                "--cell",
                bench_cell,
                "--workers",
                "64",
                "--callers",
                "1",
                "--decisions",
                "20000",
                "--entry",
                entry,
                "--upkeep-thread",
                "0",
            ],
            "{name}"
        );
    }
}

/// The word behind `switch` in a cell's line.
fn word_behind<'a>(cell: &'a Cell, switch: &str) -> Option<&'a str> {
    let mut words = cell.args.split_whitespace();
    words.find(|word| *word == switch)?;
    words.next()
}

const BENCH: &str = include_str!("../../../../grand_central/benches/in_process.rs");

/// What the bench states of the cell a line names: its fields, up to `..Cell::PLAIN`.
fn bench_fields(cell: &Cell) -> Option<&'static str> {
    let named = format!("name: \"{}\",", word_behind(cell, "--cell")?);
    let (_, rest) = BENCH.split_once(&named)?;
    Some(rest.split_once("..Cell::PLAIN")?.0)
}

/// The switches of a line that runs a bench cell as the bench states it. Any other changes
/// the cell's document, its workers or its request: a shadow, a limit, other models' bindings.
const AS_STATED: [&str; 7] = [
    "--cell",
    "--workers",
    "--callers",
    "--decisions",
    "--entry",
    "--upkeep-thread",
    "--prepared",
];

/// The presets of `shipped` that no pull-request cell of `table` runs as the preset's own
/// document by a placing call.
fn presets_with_no_cell<'p>(table: &Table, shipped: &[&'p str]) -> Vec<&'p str> {
    let runs = |cell: &Cell, preset: &str| {
        let mut switches = cell.args.split_whitespace().filter(|w| w.starts_with("--"));
        let placed = matches!(word_behind(cell, "--entry"), Some("place" | "place_keyed"));
        let own = format!("document: || preset(\"{preset}\"),");
        cell.set == CellSet::PullRequest
            && cell.program == "in_process"
            && placed
            && switches.all(|switch| AS_STATED.contains(&switch))
            && bench_fields(cell).is_some_and(|fields| fields.contains(&own))
    };
    let has_none = |preset: &&str| !table.cells.iter().any(|cell| runs(cell, preset));
    shipped.iter().copied().filter(has_none).collect()
}

/// A gate holds the cells that exist: a preset with no cell gets slower unseen.
#[test]
fn every_shipped_preset_runs_as_its_own_document_by_a_placing_call() {
    let presets = include_str!("../../../../grand_central/src/names.rs");
    let (_, list) = presets
        .split_once("pub const PRESETS")
        .expect("the presets' list");
    let (_, list) = list.split_once("= [").expect("the list's start");
    let (list, _) = list.split_once("];").expect("the list's end");
    let shipped: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
    assert!(shipped.contains(&"cache_aware"), "{shipped:?}");
    let table = Table::current().expect("the current table");
    let without = presets_with_no_cell(&table, &shipped);
    assert!(
        without.is_empty(),
        "presets no pull-request cell runs: {without:?}"
    );
}

#[test]
fn a_cell_that_changes_its_presets_run_or_takes_the_engines_own_entry_is_no_cell_of_the_preset() {
    let current = Table::current().expect("the current table");
    let only = |names: &[&str]| {
        let own = |name: &&str| Cell {
            control: None,
            ..current.cell(name).expect("a cell of the table").clone()
        };
        Table {
            cells: names.iter().map(own).collect(),
            ..current.clone()
        }
    };
    // Each names the bench cell of `power_of_two`: under a shadow, a limit, other models'
    // bindings, or by the engine's own entry.
    let changed = only(&["shadow-twin", "rate-limit", "bindings-16", "decide-at"]);
    assert_eq!(
        presets_with_no_cell(&changed, &["power_of_two"]),
        ["power_of_two"]
    );
    assert!(presets_with_no_cell(&only(&["plain"]), &["power_of_two"]).is_empty());
}

/// Else the difference of the two runs keeps the preparing, and reads it as a decision's cost.
#[test]
fn a_cell_whose_callers_prepare_their_prompts_prepares_the_longer_runs_in_both_runs() {
    let table = Table::current().expect("the current table");
    let mut prepared = Vec::new();
    for cell in &table.cells {
        let prepares = bench_fields(cell).is_some_and(|fields| fields.contains("caller: Some("));
        if !prepares {
            assert_eq!(word_behind(cell, "--prepared"), None, "{}", cell.name);
            continue;
        }
        // Its own lengths: a run's lengths would take the table's place, and not the line's.
        let long = cell.counts.map(|[_, long]| long.to_string());
        assert!(long.is_some(), "{}: its own lengths", cell.name);
        assert_eq!(
            word_behind(cell, "--prepared"),
            long.as_deref(),
            "{}",
            cell.name
        );
        prepared.push(cell.name.as_str());
    }
    assert_eq!(prepared, ["cache-aware", "cache-aware-held"]);
}

/// A run asked a pool that a cell's bench refuses would stop mid-way, so the cell states
/// the pools it runs at. A bench refuses by one of three rules.
#[test]
fn a_cell_states_the_sizes_outside_which_its_bench_refuses_a_pool() {
    let table = Table::current().expect("the current table");
    let tickets =
        ["issue", "turn", "stopped", "reach", "full"].map(|kind| format!("enforced-{kind}"));
    for cell in &table.cells {
        // A single caller's ticket: one request must exceed a worker's share of the limit.
        let admission = word_behind(cell, "--admission").unwrap_or_default();
        let ticket = tickets.iter().any(|word| word == admission);
        assert_eq!(cell.smallest_size, ticket.then_some(2), "{}", cell.name);
        let tenants = word_behind(cell, "--tenants").and_then(|word| word.parse::<u64>().ok());
        let largest = if tenants.is_some_and(|tenants| tenants > 65_536) {
            // Past 65,536 tenants, the shorter run and a caller's 256 untimed requests
            // cover eight requests a worker.
            let [short, _] = table.counts_of(cell, None);
            Some((short + 256) / 8)
        } else {
            // Such a bench cell numbers every worker in an index, which numbers 1,024.
            let holds = "behind: indexed::holds,";
            let numbered = bench_fields(cell).is_some_and(|fields| fields.contains(holds));
            numbered.then_some(1_024)
        };
        assert_eq!(cell.largest_size.map(u64::from), largest, "{}", cell.name);
    }
}

/// A count follows no layout only while the bench compares short strings by its own routine.
/// `tests/test_layout.py` reads a built bench, and this the source every build takes.
#[test]
fn the_in_process_bench_defines_its_own_compare_of_short_strings() {
    let loaded = concat!(
        "#[cfg(all(\n",
        "    target_os = \"linux\",\n",
        "    target_env = \"gnu\",\n",
        "    not(target_feature = \"crt-static\")\n",
        "))]\n",
        "#[path = \"common/short_compare.rs\"]\n",
        "mod short_compare;",
    );
    assert!(BENCH.contains(loaded));
    let routine = include_str!("../../../../grand_central/benches/common/short_compare.rs");
    for name in ["memcmp", "bcmp"] {
        let defined = format!("#[no_mangle]\nunsafe extern \"C\" fn {name}(");
        assert!(routine.contains(&defined), "{name}");
    }
}

#[test]
fn the_default_presets_cells_cover_a_holder_in_a_tree_one_in_an_index_and_none() {
    let table = Table::current().expect("the current table");
    let cases = [
        ("cache-aware", "cache_aware", &["--prepared", "60000"][..]),
        (
            "cache-aware-held",
            "cache_aware_held",
            &["--prepared", "60000"],
        ),
        (
            "cache-aware-no-holder",
            "cache_aware_one_prompt_beside",
            &[],
        ),
    ];
    for (name, bench_cell, more) in cases {
        let cell = table.cell(name).expect("a cell of the default preset");
        assert_eq!(cell.set, CellSet::PullRequest, "{name}");
        assert_eq!(cell.program, "in_process", "{name}");
        let mut line = vec![
            "--cell",
            bench_cell,
            "--workers",
            "64",
            "--callers",
            "1",
            "--decisions",
            "20000",
            "--entry",
            "place",
            "--upkeep-thread",
            "0",
        ];
        line.extend(more);
        assert_eq!(cell.line(64, 20_000), line, "{name}");
    }
}

#[test]
fn a_cell_runs_for_every_pull_request_unless_its_set_says_nightly() {
    let text = table(&format!(
        "{}{}",
        cell("plain", LINE, ""),
        cell("long", LINE, "set = \"nightly\"")
    ));
    let table = Table::parse(&text).unwrap();
    assert_eq!(table.of_set(CellSet::PullRequest), ["plain"]);
    assert_eq!(table.of_set(CellSet::Nightly), ["long"]);
    let unknown = text.replace("\"nightly\"", "\"weekly\"");
    assert!(
        refused(&unknown).contains("unknown variant"),
        "{}",
        refused(&unknown)
    );
}

#[test]
fn a_run_that_names_no_cell_is_the_whole_run_of_the_pull_request_set() {
    let cells = [
        cell("plain", LINE, ""),
        cell("turn", LINE, "control = \"plain\""),
        cell("long", LINE, "control = \"plain\"\nset = \"nightly\""),
    ];
    let parsed = Table::parse(&table(&cells.concat())).unwrap();
    let long = || vec!["long".to_string()];
    // What a run names, what it asks for, and the cells it reads. A run that asks for
    // no name also reads every cell the head's table dropped.
    let cases = [
        (None, vec![], vec![], ["plain", "turn"]),
        (
            Some(CellSet::PullRequest),
            vec![],
            vec![],
            ["plain", "turn"],
        ),
        (Some(CellSet::Nightly), vec![], long(), ["plain", "long"]),
        (None, long(), long(), ["plain", "long"]),
    ];
    for (set, names, asked, read) in cases {
        let got = parsed.asked(set, &names).unwrap();
        assert_eq!(got, asked, "{set:?} {names:?}");
        let plan = parsed.plan(&parsed, &got).unwrap();
        let names: Vec<&str> = plan.cells.iter().map(|cell| cell.name.as_str()).collect();
        assert_eq!(names, read, "{set:?}");
    }
    let daily = Table::parse(&table(&cells[..2].concat())).unwrap();
    let error = daily.asked(Some(CellSet::Nightly), &[]).unwrap_err();
    assert!(
        format!("{error:#}").contains("no cell of that set"),
        "{error:#}"
    );
}

#[test]
fn the_base_alone_reads_only_the_cells_the_head_leaves_out() {
    let plain = || cell("plain", LINE, "");
    let beside = |name: &str, control: &str| cell(name, LINE, &format!("control = \"{control}\""));
    let nightly = |name: &str, more: &str| cell(name, LINE, &format!("{more}\nset = \"nightly\""));
    let replacement = || {
        vec![
            plain(),
            nightly("turn", "control = \"new\""),
            nightly("old", "control = \"turn\""),
            nightly("new", ""),
        ]
    };
    let competing = |first| {
        vec![
            plain(),
            first,
            beside("b", "x"),
            beside("c", "y"),
            nightly("x", ""),
            nightly("y", ""),
        ]
    };
    // What the head changed, the base's cells, the head's, the cells a run names, the
    // cells both sides read, and the cells the base alone reads.
    let cases = [
        (
            "moved a gated cell to the nightly set",
            vec![plain(), beside("turn", "plain")],
            vec![plain(), nightly("turn", "control = \"plain\"")],
            vec![],
            vec!["plain"],
            vec!["turn"],
        ),
        (
            "deleted a nightly cell",
            vec![plain(), nightly("long", "")],
            vec![plain()],
            vec![],
            vec!["plain"],
            vec![],
        ),
        (
            "dropped a cell and moved its control to the nightly set",
            vec![
                plain(),
                cell("pair", LINE, ""),
                beside("has-capacity", "pair"),
            ],
            vec![plain(), nightly("pair", "")],
            vec![],
            vec!["plain"],
            vec!["pair", "has-capacity"],
        ),
        (
            "dropped a cell's control and moved that control to the nightly set",
            vec![
                plain(),
                cell("pair", LINE, ""),
                beside("has-capacity", "pair"),
            ],
            vec![plain(), nightly("pair", ""), cell("has-capacity", LINE, "")],
            vec![],
            vec!["plain", "has-capacity"],
            vec!["pair"],
        ),
        (
            "dropped the control of a named cell and kept that control nightly",
            vec![
                plain(),
                cell("admitted", LINE, ""),
                beside("gated", "admitted"),
            ],
            vec![plain(), nightly("admitted", ""), cell("gated", LINE, "")],
            vec!["gated"],
            vec!["admitted", "gated"],
            vec![],
        ),
        (
            "a control found through the base needs a control moved to nightly",
            vec![
                plain(),
                nightly("admitted", "control = \"plain\""),
                beside("gated", "admitted"),
            ],
            vec![
                nightly("plain", ""),
                nightly("admitted", "control = \"plain\""),
                cell("gated", LINE, ""),
            ],
            vec![],
            vec!["plain", "admitted", "gated"],
            vec![],
        ),
        (
            "a deleted cell leads to a shared control with a new chain on the head",
            vec![
                plain(),
                beside("old", "middle"),
                nightly("middle", ""),
                beside("slow", "retired"),
                nightly("retired", ""),
                cell("unused", LINE, ""),
                cell("last", LINE, ""),
            ],
            vec![
                plain(),
                nightly("last", ""),
                nightly("slow", "control = \"last\""),
                nightly("retired", "control = \"unused\""),
                nightly("unused", ""),
                nightly("middle", "control = \"slow\""),
            ],
            vec![],
            vec!["plain", "last", "slow", "middle"],
            vec!["old", "unused"],
        ),
        (
            "a demoted cell uses only its base control until the head needs it",
            vec![plain(), beside("slow", "plain"), nightly("other", "")],
            vec![
                plain(),
                nightly("slow", "control = \"other\""),
                nightly("other", ""),
            ],
            vec![],
            vec!["plain"],
            vec!["slow"],
        ),
        (
            "a new head control cannot replace a base-only comparison",
            vec![plain(), beside("slow", "plain")],
            vec![
                plain(),
                nightly("slow", "control = \"new\""),
                nightly("new", ""),
            ],
            vec![],
            vec!["plain"],
            vec!["slow"],
        ),
        (
            "a control cycle across the two tables runs each cell once",
            vec![beside("turn", "plain"), nightly("plain", "")],
            vec![
                cell("turn", LINE, ""),
                nightly("plain", "control = \"turn\""),
            ],
            vec![],
            vec!["turn", "plain"],
            vec![],
        ),
        (
            "a moved cell drops its control but the base still needs that comparison",
            vec![plain(), beside("turn", "old"), nightly("old", "")],
            vec![
                plain(),
                nightly("turn", ""),
                nightly("old", "control = \"turn\""),
            ],
            vec![],
            vec!["plain", "turn", "old"],
            vec![],
        ),
        (
            "the replacement control still reaches the original comparison",
            vec![
                plain(),
                beside("turn", "old"),
                nightly("old", ""),
                nightly("new", "control = \"old\""),
            ],
            replacement(),
            vec![],
            vec!["plain", "turn", "old", "new"],
            vec![],
        ),
        (
            "a cycle with no consumer keeps the moved cell on the base",
            vec![
                plain(),
                cell("turn", LINE, ""),
                nightly("old", ""),
                nightly("new", "control = \"old\""),
            ],
            replacement(),
            vec![],
            vec!["plain"],
            vec!["turn"],
        ),
        (
            "only the surviving comparison through y needs a moved cell",
            competing(cell("a", LINE, "")),
            vec![
                plain(),
                nightly("a", "control = \"b\""),
                nightly("b", "control = \"plain\""),
                nightly("c", "control = \"a\""),
                nightly("x", "control = \"c\""),
                nightly("y", "control = \"b\""),
            ],
            vec![],
            vec!["plain", "b", "y"],
            vec!["a", "c"],
        ),
        (
            "a chain through x rules out the competing chain through y",
            competing(cell("a", LINE, "")),
            vec![
                plain(),
                nightly("a", "control = \"c\""),
                nightly("b", "control = \"c\""),
                nightly("c", "control = \"plain\""),
                nightly("x", "control = \"a\""),
                nightly("y", "control = \"b\""),
            ],
            vec![],
            vec!["plain", "a", "c", "x"],
            vec!["b"],
        ),
        (
            "only b still needs x after x brings c and a onto the head",
            competing(beside("a", "x")),
            vec![
                plain(),
                nightly("a", "control = \"plain\""),
                nightly("b", "control = \"plain\""),
                nightly("c", "control = \"a\""),
                nightly("x", "control = \"c\""),
                nightly("y", "control = \"b\""),
            ],
            vec![],
            vec!["plain", "a", "c", "x"],
            vec!["b"],
        ),
        (
            "the chain from d replaces both comparisons that need y",
            vec![
                plain(),
                beside("a", "y"),
                beside("b", "x"),
                beside("c", "y"),
                beside("d", "x"),
                nightly("x", ""),
                nightly("y", ""),
            ],
            vec![
                plain(),
                nightly("a", "control = \"b\""),
                nightly("b", "control = \"c\""),
                nightly("c", "control = \"plain\""),
                nightly("d", "control = \"plain\""),
                nightly("x", "control = \"a\""),
                nightly("y", "control = \"d\""),
            ],
            vec![],
            vec!["plain", "a", "b", "c", "x"],
            vec!["d"],
        ),
        (
            "deleted the control of a named cell, whose own control the head keeps",
            vec![plain(), beside("b", "plain"), beside("a", "b")],
            vec![plain(), cell("a", LINE, "")],
            vec!["a"],
            vec!["plain", "a"],
            vec!["b"],
        ),
        (
            "deleted a cell's control, whose own control the head keeps",
            vec![plain(), beside("b", "plain"), beside("a", "b")],
            vec![plain(), cell("a", LINE, "")],
            vec![],
            vec!["plain", "a"],
            vec!["b"],
        ),
        (
            "dropped a cell whose control both sides keep nightly",
            vec![plain(), nightly("ring", ""), beside("by-ring", "ring")],
            vec![plain(), nightly("ring", "")],
            vec![],
            vec!["plain", "ring"],
            vec!["by-ring"],
        ),
        (
            "dropped a cell whose control it reads",
            vec![plain(), beside("turn", "plain")],
            vec![plain()],
            vec![],
            vec!["plain"],
            vec!["turn"],
        ),
        (
            "made a cell's control nightly",
            vec![plain(), cell("slow", LINE, "")],
            vec![plain(), nightly("slow", ""), beside("fast", "slow")],
            vec![],
            vec!["plain", "slow", "fast"],
            vec![],
        ),
        (
            "dropped the control of a named cell",
            vec![plain(), cell("extra", LINE, ""), beside("turn", "extra")],
            vec![plain(), cell("turn", LINE, "")],
            vec!["turn"],
            vec!["turn"],
            vec!["extra"],
        ),
        (
            "dropped a cell no named cell is read beside",
            vec![plain(), cell("old", LINE, ""), beside("turn", "plain")],
            vec![plain(), beside("turn", "plain")],
            vec!["turn"],
            vec!["plain", "turn"],
            vec![],
        ),
    ];
    let parsed = |cells: &[String]| Table::parse(&table(&cells.concat())).unwrap();
    let names =
        |cells: &[&Cell]| -> Vec<String> { cells.iter().map(|cell| cell.name.clone()).collect() };
    for (what, base, head, asked, both, alone) in cases {
        let (base, head) = (parsed(&base), parsed(&head));
        let asked: Vec<String> = asked.into_iter().map(ToString::to_string).collect();
        let plan = head.plan(&base, &asked).unwrap();
        assert_eq!(names(&plan.cells), both, "{what}: both sides");
        assert_eq!(names(&plan.gone), alone, "{what}: the base alone");
        for cell in plan.cells.iter().chain(&plan.gone) {
            let name = cell.name.as_str();
            let control = cell.control.as_deref();
            let on_head = control.filter(|_| both.contains(&name));
            let on_base = control.or_else(|| base.cell(name)?.control.as_deref());
            assert_eq!(plan.control(name, false), on_head, "{what}: head {name}");
            assert_eq!(plan.control(name, true), on_base, "{what}: base {name}");
            if let Some(id) = on_head {
                assert!(both.contains(&id), "{what}: head needs {id}");
            }
            if let Some(id) = on_base {
                assert!(
                    both.contains(&id) || alone.contains(&id),
                    "{what}: base needs {id}"
                );
            }
            let moved = cell.set == CellSet::Nightly
                && base
                    .cell(name)
                    .is_some_and(|old| old.set == CellSet::PullRequest);
            if asked.is_empty() && moved {
                let needs = |other: &&Cell| other.control.as_deref() == Some(name);
                assert!(
                    plan.cells.iter().any(needs),
                    "{what}: no head cell needs {name}"
                );
            }
        }
    }
}

#[test]
fn the_search_propagates_common_controls_and_never_branches_on_leaves() {
    let chain: Vec<_> = (0..=30).map(|i| format!("z{i}")).collect();
    let leaves: Vec<_> = (0..30).map(|i| format!("a{i}")).collect();
    let moved: CellNames<'_> = chain.iter().chain(&leaves).map(String::as_str).collect();
    // Each base path reaches a leaf through a nightly control, except the last which reaches z0.
    for (back_to, walks_per_cell) in [(0, 4), (1, 6)] {
        let limit = walks_per_cell * moved.len();
        let calls = Counter::new(0);
        let shared = required_on_head(&moved, |both, alone| {
            let walks = calls.get() + 1;
            assert!(
                walks <= limit,
                "last control z{back_to} took {walks} walks, limit {limit}"
            );
            calls.set(walks);
            let mut needed = BTreeSet::new();
            for (i, name) in chain.iter().enumerate() {
                if both.contains(name.as_str()) {
                    needed.insert(chain.get(i + 1).unwrap_or(&chain[back_to]).as_str());
                }
                if alone.contains(name.as_str()) {
                    needed.insert(leaves.get(i).unwrap_or(&chain[0]).as_str());
                }
            }
            needed
        })
        .expect("one plan");
        let expected = chain[back_to..]
            .iter()
            .chain(&leaves[..back_to])
            .map(String::as_str)
            .collect::<CellNames<'_>>();
        assert_eq!(shared, expected, "last control z{back_to}");
    }
}

#[test]
fn excluding_a_control_rules_out_comparisons_on_either_side_before_branching() {
    // Rows give each cell's shared and base-only paths to moved controls. Prefixes vary search order.
    let shared_needs_b = [
        ("b", None, "a"),
        ("p", Some("b"), "q"),
        ("q", Some("b"), "p"),
    ];
    let base_needs_b = [
        ("b", Some("q"), "a"),
        ("p", Some("q"), "b"),
        ("q", Some("a"), "p"),
    ];
    let least = Some(["a", "b", "q"]);
    for (prefix, paths, linked, expected, walks_per_cell) in [
        ("c", shared_needs_b, false, None, 6),
        ("c", base_needs_b, false, least, 6),
        ("aa", shared_needs_b, false, None, 12),
        ("aa", base_needs_b, false, least, 12),
        ("c", shared_needs_b, true, None, 6),
        ("c", base_needs_b, true, None, 6),
    ] {
        let cycles: Vec<_> = (0..30).map(|i| format!("{prefix}{i}")).collect();
        let mut controls = paths.to_vec();
        let mut target = "a";
        for name in cycles.iter().map(String::as_str) {
            controls.push((name, Some(name), target));
            if linked {
                target = name;
            }
        }
        let moved: CellNames<'_> = controls.iter().map(|row| row.0).chain(["a"]).collect();
        let limit = walks_per_cell * moved.len();
        let calls = Counter::new(0);
        let plan = required_on_head(&moved, |both, alone| {
            let walks = calls.get() + 1;
            assert!(
                walks <= limit,
                "{paths:?} with {prefix} cycles, linked={linked}, took {walks} walks, limit {limit}"
            );
            calls.set(walks);
            let mut needed = BTreeSet::new();
            for &(name, shared, base) in &controls {
                if both.contains(name) {
                    needed.extend(shared);
                }
                if alone.contains(name) {
                    needed.insert(base);
                }
            }
            needed
        });
        if let Some(required) = expected {
            assert_eq!(plan.expect("one minimal plan"), BTreeSet::from(required));
        } else {
            let error = plan.expect_err("two incomparable plans").to_string();
            assert!(error.contains("ambiguous controls"), "{error}");
        }
    }
}

#[test]
fn a_search_past_its_bound_stops_and_names_its_group() {
    // Rows give each cell's shared and base-only paths to moved controls.
    let chain = |pairs: usize| {
        let named = |name: &str| Some(name.to_string());
        let mut rows = vec![
            ("a".to_string(), named("y"), None),
            ("b".to_string(), Some(format!("d{pairs:02}")), named("d00")),
            ("y".to_string(), named("z"), named("s")),
            ("s".to_string(), None, named("b")),
            ("z".to_string(), None, named("b")),
            ("d00".to_string(), None, None),
        ];
        for i in 1..=pairs {
            let (c, d) = (format!("c{i:02}"), format!("d{i:02}"));
            rows.push((c.clone(), Some(c), Some(d.clone())));
            rows.push((d, Some(format!("d{:02}", i - 1)), named("a")));
        }
        rows
    };
    for (pairs, planned) in [(10, true), (30, false)] {
        let rows = chain(pairs);
        let moved: CellNames<'_> = rows.iter().map(|row| row.0.as_str()).collect();
        let limit = 2 * (moved.len() + SEARCH_STEPS);
        let calls = Counter::new(0);
        let plan = required_on_head(&moved, |both, alone| {
            calls.set(calls.get() + 1);
            assert!(
                calls.get() <= limit,
                "{pairs} pairs took over {limit} walks"
            );
            let mut needed = BTreeSet::new();
            for (name, shared, base) in &rows {
                if both.contains(name.as_str()) {
                    needed.extend(shared.as_deref());
                }
                if alone.contains(name.as_str()) {
                    needed.extend(base.as_deref());
                }
            }
            needed
        });
        if planned {
            let on_head = |name: &&str| name.starts_with('d') || ["b", "s"].contains(name);
            let expected: CellNames<'_> = moved.iter().copied().filter(on_head).collect();
            assert_eq!(plan.expect("one plan"), expected);
        } else {
            let error = plan.expect_err("a search past its bound").to_string();
            let bound = SEARCH_STEPS.to_string();
            assert!(
                error.contains("\"c30\"") && error.contains(&bound),
                "{error}"
            );
        }
    }
}

#[test]
fn a_moved_cell_cannot_be_required_only_by_the_control_it_would_replace() {
    let plain = cell("plain", LINE, "");
    let quiet = cell("quiet", LINE, "control = \"kept\"");
    let kept = cell("kept", LINE, "set = \"nightly\"");
    let moved = cell("slow", LINE, "control = \"old\"");
    let old = cell("old", LINE, "set = \"nightly\"");
    let base =
        Table::parse(&table(&format!("{plain}{quiet}{kept}{moved}{old}"))).expect("the base table");
    let quiet = cell("quiet", LINE, "set = \"nightly\"");
    let kept = cell("kept", LINE, "set = \"nightly\"\ncontrol = \"quiet\"");
    let moved = cell("slow", LINE, "set = \"nightly\"\ncontrol = \"plain\"");
    let old = cell("old", LINE, "set = \"nightly\"\ncontrol = \"slow\"");
    let head =
        Table::parse(&table(&format!("{plain}{quiet}{kept}{moved}{old}"))).expect("the head table");
    let error = head
        .plan(&base, &[])
        .expect_err("conflicting controls")
        .to_string();
    assert!(
        error.contains("slow") && error.contains("control"),
        "{error}"
    );
    assert!(!error.contains("quiet"), "{error}");
}

#[test]
fn ambiguous_controls_cannot_hide_a_missing_result() {
    let plain = cell("plain", LINE, "");
    let base = [
        plain.clone(),
        cell("a", LINE, "control = \"x\""),
        cell("b", LINE, "control = \"y\""),
        cell("x", LINE, "set = \"nightly\""),
        cell("y", LINE, "set = \"nightly\""),
    ];
    let head = [
        plain,
        cell("a", LINE, "set = \"nightly\"\ncontrol = \"plain\""),
        cell("b", LINE, "set = \"nightly\"\ncontrol = \"plain\""),
        cell("x", LINE, "set = \"nightly\"\ncontrol = \"b\""),
        cell("y", LINE, "set = \"nightly\"\ncontrol = \"a\""),
    ];
    let base = Table::parse(&table(&base.concat())).expect("the base table");
    let head = Table::parse(&table(&head.concat())).expect("the head table");
    let error = head
        .plan(&base, &[])
        .expect_err("ambiguous controls")
        .to_string();
    assert!(error.contains("ambiguous controls"), "{error}");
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
        (
            table(&cell("long", LINE, "set = \"nightly\"")),
            "no cell of the pull-request set",
        ),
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
        // A cell runs at every size of its table.
        (
            table(&cell("plain", LINE, "smallest_size = 9")),
            "cell plain runs at 9 workers at the least, not at 8",
        ),
        (
            table(&cell("plain", LINE, "largest_size = 63")),
            "cell plain runs at 63 workers at the most, not at 64",
        ),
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
        let cells = table.plan(&table, &asked).unwrap().cells;
        cells.into_iter().map(|cell| cell.name.clone()).collect()
    };
    assert_eq!(names(&[]), ["plain", "turn", "eviction", "sessions"]);
    // A control's control comes too, and the table's order stays.
    assert_eq!(names(&["eviction"]), ["plain", "turn", "eviction"]);
    assert_eq!(names(&["sessions", "turn"]), ["plain", "turn", "sessions"]);
    let error = table.plan(&table, &["absent".to_string()]).unwrap_err();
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

/// This checks names. Only a run can check values and combinations.
#[test]
fn every_switch_of_a_line_is_one_its_bench_program_reads() {
    let table = Table::current().expect("the current table");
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

/// The files under `dir`, at any depth, whose text holds `text`, in order.
fn files_saying(dir: &Path, text: &str) -> Vec<String> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(files_saying(&path, text));
        } else if fs::read_to_string(&path).is_ok_and(|source| source.contains(text)) {
            files.push(path.display().to_string());
        }
    }
    files.sort();
    files
}

/// Counted and clock runs share the same output for limits and tenants.
#[test]
fn the_tenants_word_is_said_by_the_file_of_the_limits_words() {
    let benches = Path::new(env!("CARGO_MANIFEST_DIR")).join("../grand_central/benches");
    let limits = files_saying(&benches, "\" limit=tenant\"");
    assert_eq!(limits.len(), 1, "{limits:?}");
    assert_eq!(files_saying(&benches, "\" tenants="), limits);
}

/// A repeatable split needs the run's seeds because `place` draws its own.
#[test]
fn a_cell_split_by_a_share_runs_at_the_entry_that_states_the_runs_seeds() {
    let table = Table::current().expect("the current table");
    for cell in &table.cells {
        let words: Vec<&str> = cell.args.split_whitespace().collect();
        let share = words
            .windows(2)
            .any(|pair| pair[0] == "--canary" && pair[1] != "100");
        assert!(
            !share || !words.contains(&"--entry"),
            "cell {}: a share drawn at an entry that draws its own seed",
            cell.name
        );
    }
}

#[test]
fn each_tenant_cell_measures_only_lookups_or_only_new_counters() {
    const COUNTERS: u64 = 65_536;
    const CALLER_WARM: u64 = 256;
    let table = Table::current().expect("the current table");
    let largest = *table.sizes.iter().max().expect("a worker count");
    let warm = 4_096.max(8 * u64::from(largest));
    for cell in &table.cells {
        let words: Vec<&str> = cell.args.split_whitespace().collect();
        let flag = |name: &str| words.windows(2).find(|w| w[0] == name).map(|w| w[1]);
        let Some(kind) = cell.name.strip_prefix("tenants-") else {
            assert_eq!(flag("--tenants"), None, "{}", cell.name);
            continue;
        };
        let tenants = flag("--tenants")
            .expect("a tenant count")
            .parse::<u64>()
            .expect("a number");
        assert_eq!(flag("--entry"), Some("place"));
        assert_eq!(flag("--limit"), Some("tenant"));
        assert_eq!(flag("--callers"), Some("1"));
        assert_eq!(flag("--upkeep-thread"), Some("0"));
        if kind != "new" {
            assert_eq!(cell.name, format!("tenants-{tenants}"));
            assert!((1..=COUNTERS).contains(&tenants), "{}", cell.name);
            continue;
        }
        assert!(tenants > COUNTERS);
        let [short, long] = cell.counts.expect("tenants-new needs fixed lengths");
        for asked in [None, Some([100, 200]), Some([10_000, 100_000])] {
            assert_eq!(table.counts_of(cell, asked), [short, long]);
        }
        // Caller zero replays the list's first seeds before drawing any new ones.
        assert!(short + CALLER_WARM >= warm);
        assert!(long + CALLER_WARM <= COUNTERS);
        let distinct = |count: u64| {
            (0..count + CALLER_WARM)
                .map(|turn| mix(turn) % tenants)
                .collect::<BTreeSet<_>>()
                .len() as u64
        };
        assert_eq!(distinct(long) - distinct(short), long - short);
    }
}

#[test]
fn gate_flip_times_both_updates_below_the_draw_floor_and_with_block_counts() {
    let table = Table::current().expect("the current table");
    let control = table.cell("pair-two").expect("the control");
    let flips = table.cell("gate-flip").expect("the two flips");
    for workers in [4, 8, 64, 512, 513, 1024, 1025] {
        let mut expected = control.line(workers, 100);
        expected.extend(["--flips".to_owned(), "1".to_owned()]);
        assert_eq!(flips.line(workers, 100), expected);
    }
    // At four workers the engine never asks for the sets. The timed call must flip them itself.
    let bench = include_str!("../../../../grand_central/benches/in_process/lists/pair.rs");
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
fn the_refused_set_bench_leaves_whole_passes_to_live_gates() {
    let bench = include_str!("../../../../grand_central/benches/in_process/lists/pair.rs");
    let (_, kept) = bench
        .split_once("impl PairAdmission for KeptGates {")
        .expect("the host with sets");
    let (kept, _) = kept.split_once("\n}\n").expect("end of the implementation");
    assert!(kept.contains("fn refused_places("));
    assert!(!kept.contains("fn open_sides("), "sets are draw hints");
}

#[test]
fn the_refused_set_bench_rejects_a_host_without_sets() {
    let bench = include_str!("../../../../grand_central/benches/in_process/lists/pair.rs");
    assert!(
        bench.contains("!run.refused_set || (run.live_gates && run.refused != Refused::Limit)"),
        "every accepted --refused-set run must use the host with sets"
    );
}

#[test]
fn has_capacity_shares_and_all_full_extend_their_control_lines() {
    let table = Table::current().expect("the current table");
    let capacity = table.cell("has-capacity").expect("has-capacity");
    for (name, share) in [
        ("has-capacity-one-in-eight", "one-in-eight"),
        ("has-capacity-half", "half"),
        ("has-capacity-all-but-one", "all-but-one"),
        ("has-capacity-all", "all"),
    ] {
        let cell = table.cell(name).expect(name);
        assert_eq!(cell.control.as_deref(), Some("has-capacity"), "{name}");
        let mut expected = capacity.line(64, 100);
        expected.extend(["--no-capacity".to_owned(), share.to_owned()]);
        assert_eq!(cell.line(64, 100), expected, "{name}");
    }
    let pair_two = table.cell("pair-two").expect("pair-two");
    let all_full = table.cell("all-full").expect("all-full");
    assert_eq!(all_full.control.as_deref(), Some("pair-two"));
    let mut expected = pair_two.line(64, 100);
    expected.extend(["--no-room".to_owned(), "all".to_owned()]);
    assert_eq!(all_full.line(64, 100), expected);
}

/// The bench's mix of a turn's number into its seed, letter for letter.
fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Both lengths must reach every key even on a base that warmed only a sample.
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
        "let warm = (run.workers as u64 * 8).max(4_096);",
        "for turn in 0..warm {",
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

    let table = Table::current().expect("the current table");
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
