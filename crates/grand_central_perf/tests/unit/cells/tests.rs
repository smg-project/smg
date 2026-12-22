use std::{fs::Permissions, os::unix::fs::PermissionsExt};

use gateway_perf::gate;

use super::*;

fn memory(anon_kb: u64, samples: u32) -> Memory {
    Memory {
        anon_kb,
        rss_kb: anon_kb + 4_096,
        file_kb: 4_096,
        hwm_kb: anon_kb + 5_120,
        samples,
    }
}

fn figures(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
    pairs
        .iter()
        .map(|(metric, value)| (metric.to_string(), *value))
        .collect()
}

#[test]
fn one_decision_costs_the_difference_of_two_runs_over_the_difference_of_their_lengths() {
    let counted = Counted {
        counts: [20_000, 60_000],
        // 30,000 calls in the short run and 72,000 in the long one: 42,000 more for
        // 40,000 more decisions.
        allocations: Some([1.5, 1.2]),
        nanos: Some(392.3),
        memory: [memory(5_120, 9), memory(6_144, 30)],
        instructions: Some(Executed {
            counter: Counter::Perf,
            counts: [20_000, 60_000],
            instructions: [78_234_658.0, 198_734_658.0],
        }),
    };
    let values = per_decision(&counted);
    assert_eq!(values["user_instructions_per_decision"], 3_012.5);
    assert_eq!(values["allocation_calls_per_decision"], 1.05);
    assert_eq!(values["ns_per_decision"], 392.3);
    assert_eq!(values["rss_anon_peak_mb"], 6.0);
    assert_eq!(values["rss_file_mb"], 4.0);
    assert_eq!(values["hwm_mb"], 11.0);
    assert_eq!(values["rss_anon_kb_per_10k_decisions"], 256.0);
    assert_eq!(values.len(), 7);
}

#[test]
fn counted_runs_by_lengths_of_their_own_give_the_instructions_by_those() {
    let counted = Counted {
        counts: [20_000, 60_000],
        allocations: Some([1.5, 1.2]),
        instructions: Some(Executed {
            counter: Counter::Valgrind,
            counts: [2_000, 6_000],
            instructions: [16_000_000.0, 28_050_000.0],
        }),
        ..Counted::default()
    };
    let values = per_decision(&counted);
    assert_eq!(values["valgrind_instructions_per_decision"], 3_012.5);
    assert_eq!(values["allocation_calls_per_decision"], 1.05);
    assert!(!values.contains_key("user_instructions_per_decision"));
}

#[test]
fn a_figure_nothing_read_is_no_figure() {
    let bare = Counted {
        counts: [100, 300],
        ..Counted::default()
    };
    assert!(per_decision(&bare).is_empty());
    let half = Counted {
        memory: [memory(5_120, 0), memory(6_144, 3)],
        ..bare
    };
    let values = per_decision(&half);
    assert_eq!(values.len(), 3);
    assert!(!values.contains_key("rss_anon_kb_per_10k_decisions"));
}

#[test]
fn two_runs_of_no_longer_a_second_give_no_difference() {
    for counts in [[4, 4], [4, 3]] {
        let counted = Counted {
            counts,
            allocations: Some([1.0, 2.0]),
            nanos: Some(7.5),
            memory: [memory(5_120, 2), memory(6_144, 2)],
            instructions: Some(Executed {
                counter: Counter::Perf,
                counts,
                instructions: [10.0, 11.0],
            }),
        };
        let values = per_decision(&counted);
        let named: Vec<&str> = values.keys().map(String::as_str).collect();
        assert_eq!(
            named,
            [
                "hwm_mb",
                "ns_per_decision",
                "rss_anon_peak_mb",
                "rss_file_mb"
            ],
            "{counts:?}"
        );
    }
}

#[test]
fn a_part_adds_what_its_cell_has_over_its_control() {
    let own = figures(&[
        ("user_instructions_per_decision", 6_500.25),
        ("ns_per_decision", 880.0),
        ("rss_anon_peak_mb", 6.0),
    ]);
    let control = figures(&[
        ("user_instructions_per_decision", 3_000.0),
        ("allocation_calls_per_decision", 1.0),
        ("ns_per_decision", 400.0),
        ("rss_anon_peak_mb", 5.0),
    ]);
    let more = added(&own, &control);
    assert_eq!(
        more,
        figures(&[
            ("user_instructions_added_per_decision", 3_500.25),
            ("ns_added_per_decision", 480.0),
        ])
    );
}

#[test]
fn a_figure_keeps_what_its_runs_said() {
    let calls = |short: f64, long: f64| {
        let counted = Counted {
            counts: [20_000, 60_000],
            allocations: Some([short, long]),
            ..Counted::default()
        };
        per_decision(&counted)["allocation_calls_per_decision"]
    };
    assert_eq!(calls(0.012, 0.012), 0.012);
    assert_eq!(calls(0.0100, 0.0104), 0.011);
    // Two calls in the short run print as 0.0001 a decision, and two in the long one
    // as 0.0000: the difference reads two calls fewer, which is the print's own step.
    assert_eq!(calls(0.0001, 0.0).to_string(), "0");
    let own = figures(&[("user_instructions_per_decision", 100.000_525)]);
    let control = figures(&[("user_instructions_per_decision", 100.000_475)]);
    let more = added(&own, &control);
    assert_eq!(more["user_instructions_added_per_decision"], 0.000_05);
    assert_eq!(kept(-1e-9).to_string(), "0");
}

fn stand_in(calls: &str) -> String {
    format!(
        "#!/bin/sh\ncount=0\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in --decisions) count=$2; shift ;; esac\n  shift\ndone\n\
         sleep 0.1\necho \"cell=stand_in decisions=$count allocations_per_decision={calls} ns_per_decision=100.0\"\n"
    )
}

fn side(name: &'static str, dir: &Path, cells: &str, program: &str) -> Side {
    fs::create_dir_all(dir).unwrap();
    let head = "sizes = [4]\ncounts = [100, 300]\n\
                [program.engine]\npackage = \"p\"\nbench = \"b\"\ncounted = \"decisions\"\n\
                allocations = \"allocations_per_decision\"\nnanos = \"ns_per_decision\"\n";
    fs::write(dir.join("cells.toml"), format!("{head}{cells}")).unwrap();
    fs::write(dir.join("engine"), program).unwrap();
    fs::set_permissions(dir.join("engine"), Permissions::from_mode(0o755)).unwrap();
    Side::open(name, dir).unwrap()
}

fn cell(name: &str, more: &str, keys: &str) -> String {
    format!(
        "[[cell]]\nname = \"{name}\"\npart = \"A part.\"\nprogram = \"engine\"\n\
         args = \"--workers {{workers}} --decisions {{count}}{more}\"\n{keys}\n"
    )
}

fn settings(out: &Path, base: Side, head: Side) -> Settings {
    Settings {
        out: out.to_path_buf(),
        base,
        head,
        cells: Vec::new(),
        sizes: Vec::new(),
        repeats: 2,
        counters: None,
        counters_note: "instructions not counted, by request".to_string(),
        counts: None,
        counted_counts: None,
        counted_repeats: None,
        confirm_counted: false,
        counted_jobs: None,
        cores: None,
        failing: FailingMetrics::default(),
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_run_reads_each_side_by_its_own_table_and_judges_the_head() {
    let dir = tempfile::tempdir().unwrap();
    let old = [
        cell("plain", " --old 1", ""),
        cell("turn", "", "control = \"plain\"\ncounts = [50, 150]"),
        cell("retired", "", "control = \"plain\""),
    ]
    .concat();
    let new = [
        cell("plain", "", ""),
        cell("turn", "", "control = \"plain\""),
        cell("fresh", "", ""),
    ]
    .concat();
    let base = side("base", &dir.path().join("base"), &old, &stand_in("2.0000"));
    let head = side("pr", &dir.path().join("head"), &new, &stand_in("3.0000"));
    let out = dir.path().join("out");
    let asked = settings(&out, base, head);
    let gates = dir.path().join("gates.toml");
    let more = "[[gate]]\npattern = \"/allocation_calls_added_per_decision$\"\nthreshold = 0.01\n";
    fs::write(&gates, format!("{}\n{more}", report::GATES)).unwrap();
    let code = run_cells(&asked, Some(&gates), None, None).unwrap();
    assert_eq!(code, 1);

    let read = |name: &str| fs::read_to_string(out.join(name)).unwrap();
    let results: Results = serde_json::from_str(&read(RESULTS_FILE)).unwrap();
    assert_eq!(results.order, ["base-1", "pr-1", "pr-2", "base-2"]);
    assert_eq!((results.base.runs.len(), results.pr.runs.len()), (2, 2));
    for (side, calls) in [(&results.base, 2.0), (&results.pr, 3.0)] {
        for run in &side.runs {
            assert_eq!(run["plain/4/allocation_calls_per_decision"], calls);
            assert_eq!(run["plain/4/ns_per_decision"], 100.0);
            assert_eq!(run["turn/4/allocation_calls_added_per_decision"], 0.0);
            assert!(run["plain/4/rss_anon_peak_mb"] > 0.0);
            assert!(!run.contains_key("plain/4/user_instructions_per_decision"));
        }
    }
    assert!(!results.base.runs[0].contains_key("fresh/4/ns_per_decision"));
    assert_eq!(
        results.pr.runs[1]["fresh/4/allocation_calls_per_decision"],
        3.0
    );
    assert_eq!(
        results.base.runs[1]["retired/4/allocation_calls_per_decision"],
        2.0
    );
    assert!(!results.pr.runs[0].contains_key("retired/4/ns_per_decision"));

    let records: Vec<CellRecord> = serde_json::from_str(&read(CELLS_FILE)).unwrap();
    assert_eq!(records.len(), 2 * 3 + 2 * 3);
    assert_eq!(warnings(&records), 0);
    let line_of = |side: &str, cell: &str| {
        let found = records
            .iter()
            .find(|record| record.side == side && record.cell == cell);
        found.unwrap().line.join(" ")
    };
    assert_eq!(
        line_of("base", "plain"),
        "--workers 4 --decisions 300 --old 1"
    );
    assert_eq!(line_of("pr", "plain"), "--workers 4 --decisions 300");
    assert_eq!(line_of("base", "turn"), "--workers 4 --decisions 300");
    assert_eq!(differing(&records), ["plain"]);
    assert_eq!(order_of(&records), ["plain", "turn", "fresh", "retired"]);
    let first = &records[0];
    assert_eq!(
        (first.side.as_str(), first.cell.as_str(), first.repeat),
        ("base", "plain", 1)
    );
    assert_eq!(first.counts, [100, 300]);
    assert_eq!(first.words[1]["decisions"], "300");
    assert!(first.warnings.is_empty() && first.instructions.is_empty());

    let numbers = read("numbers.md");
    assert!(numbers.contains("| fresh | 3.000 (new) |"), "{numbers}");
    assert!(numbers.contains("| retired | 2.000 -> - |"), "{numbers}");
    let row = |cell: &str| numbers.find(&format!("| {cell} |")).unwrap();
    assert!(row("fresh") < row("retired"), "{numbers}");
    let gate = read("gate.md");
    let turned = "Ran by a different line or program on the two sides: plain.";
    assert!(numbers.contains(turned) && gate.contains(turned));
    let verdict = |id: &str| {
        let row = gate.lines().find(|line| line.starts_with(id));
        row.unwrap_or_else(|| panic!("no row {id} in:\n{gate}"))
    };
    assert!(verdict("| plain/4/allocation_calls_per").ends_with("| FAIL regression |"));
    assert!(verdict("| fresh/4/allocation_calls_per").ends_with("| new |"));
    assert!(verdict("| retired/4/allocation_calls_per").ends_with("| FAIL missing |"));
    assert!(verdict("| retired/4/allocation_calls_added").ends_with("| FAIL missing |"));
    assert!(verdict("| turn/4/allocation_calls_added").ends_with("| ok |"));
    assert!(read("bars.md").contains("### Speed bar: PASS"));

    let (again, warned) =
        finished(&out, Some(&gates), None, None, &FailingMetrics::default()).unwrap();
    assert_eq!((again.code, warned), (1, 0));
    assert_eq!(again.numbers, numbers);
    assert_eq!(again.gate, gate);
    assert_eq!(again.bars, read("bars.md"));
    assert_eq!(again.failures, read("failures.md"));
    assert_eq!(again.scaling, read("scaling.md"));
    assert_eq!(again.results, read("results.txt"));

    let error = run_cells(&asked, None, None, None).unwrap_err();
    assert!(format!("{error:#}").contains("holds a finished run"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_run_fails_on_a_count_over_its_gate_and_not_on_a_time() {
    let cells = cell("plain", "", "");
    let slower = stand_in("2.0000").replace("ns_per_decision=100.0", "ns_per_decision=900.0");
    let calls = FailingMetrics::new(vec!["allocation_calls_per_decision".to_string()]);
    let timed = "[[gate]]\npattern = \"/ns_per_decision$\"\nthreshold = 0.01\n";
    let cases = [
        (
            stand_in("3.0000"),
            calls.clone(),
            1,
            "- `plain/4/allocation_calls_per_decision`: 2.000 -> 3.000 (+1.000), gate 1 % **over its gate**",
        ),
        (
            slower.clone(),
            calls,
            0,
            "### Grand Central perf: 0 over a gate that fails the run",
        ),
        (slower, FailingMetrics::default(), 1, "- `plain/4/ns_per_decision`: "),
    ];
    for (program, failing, code, said) in cases {
        let dir = tempfile::tempdir().unwrap();
        let base = side(
            "base",
            &dir.path().join("base"),
            &cells,
            &stand_in("2.0000"),
        );
        let head = side("pr", &dir.path().join("head"), &cells, &program);
        let gates = dir.path().join("gates.toml");
        fs::write(&gates, format!("{}\n{timed}", report::GATES)).unwrap();
        let out = dir.path().join("out");
        let asked = Settings {
            failing,
            ..settings(&out, base, head)
        };
        assert_eq!(run_cells(&asked, Some(&gates), None, None).unwrap(), code);
        let failures = fs::read_to_string(out.join("failures.md")).unwrap();
        assert!(failures.contains(said), "{failures}");
    }
}

#[test]
fn a_run_is_refused_before_its_first_process_by_what_is_wrong_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let cells = cell("plain", "", "");
    let whole = side(
        "base",
        &dir.path().join("whole"),
        &cells,
        &stand_in("1.0000"),
    );
    let bare = dir.path().join("bare");
    fs::create_dir_all(&bare).unwrap();
    fs::write(
        bare.join("cells.toml"),
        fs::read(whole.dir.join("cells.toml")).unwrap(),
    )
    .unwrap();
    let out = dir.path().join("out");
    let refused =
        |asked: Settings| format!("{:#}", run_cells(&asked, None, None, None).unwrap_err());

    let head = Side::open("pr", &bare).unwrap();
    let error = refused(settings(&out, whole.clone(), head));
    assert!(error.contains("holds no program `engine`"), "{error}");

    // An empty base would read every cell as new, and pass.
    let base = Side::open("base", &bare).unwrap();
    let head = Side::open("pr", &whole.dir).unwrap();
    let error = refused(settings(&out, base, head.clone()));
    assert!(
        error.contains("the base's folder") && error.contains("`engine` of its own table"),
        "{error}"
    );

    let twice = Settings {
        sizes: vec![4, 4],
        ..settings(&out, whole.clone(), head.clone())
    };
    assert!(refused(twice).contains("a pool size stands twice"));
    assert!(!out.exists());

    let cells = cell("plain", "", "smallest_size = 4\nlargest_size = 4");
    let bounded = side(
        "pr",
        &dir.path().join("bounded"),
        &cells,
        &stand_in("1.0000"),
    );
    let past = Settings {
        sizes: vec![4, 5],
        ..settings(&out, whole.clone(), bounded.clone())
    };
    let said = "cell plain runs at 4 workers at the most, not at 5";
    assert!(refused(past).contains(said));
    let under = Settings {
        sizes: vec![3],
        ..settings(
            &out,
            Side::open("base", &bounded.dir).unwrap(),
            head.clone(),
        )
    };
    let said = "cell plain runs at 4 workers at the least, not at 3";
    assert!(refused(under).contains(said));
    assert!(!out.exists());

    let bad_growth = dir.path().join("bad-growth.toml");
    fs::write(&bad_growth, "flat_under = 0\n").unwrap();
    let error = format!(
        "{:#}",
        run_cells(
            &settings(&out, whole.clone(), head.clone()),
            None,
            None,
            Some(&bad_growth),
        )
        .unwrap_err()
    );
    assert!(error.contains("over zero"), "{error}");
    assert!(!out.exists());

    for counted_repeats in [None, Some(2)] {
        let asked = Settings {
            counted_repeats,
            confirm_counted: true,
            ..settings(&out, whole.clone(), head.clone())
        };
        let error = refused(asked);
        assert!(error.contains("--confirm-counted"), "{error}");
        assert!(!out.exists());
    }

    fs::create_dir_all(&out).unwrap();
    let held = lock(&out.join(LOCK_FILE), "the case holds the folder").unwrap();
    let error = refused(settings(&out, whole, head));
    assert!(error.contains("another run writes this folder"), "{error}");
    drop(held);
}

#[test]
fn a_runs_setup_names_the_commit_of_each_sides_build() {
    let dir = tempfile::tempdir().unwrap();
    let cells = cell("plain", "", "");
    let base_dir = dir.path().join("base");
    let build = base_dir.join(".builds/1");
    side("base", &build, &cells, &stand_in("1.0000"));
    fs::write(build.join("commit"), "0123abc\n").unwrap();
    fs::write(build.join("held.lock"), "").unwrap();
    fs::write(base_dir.join("current.build"), ".builds/1\n").unwrap();
    let base = Side::open("base", &base_dir).unwrap();
    let head = side("pr", &dir.path().join("head"), &cells, &stand_in("1.0000"));
    let setup = settings(&dir.path().join("out"), base, head).setup_text();
    assert!(
        setup.starts_with("base 0123abc, head no commit named, "),
        "{setup}"
    );
}

#[test]
fn a_run_that_did_not_make_the_decisions_it_was_asked_fails() {
    let dir = tempfile::tempdir().unwrap();
    let deaf = "#!/bin/sh\necho cell=stand_in decisions=7\n";
    let cells = cell("plain", "", "");
    let base = side("base", &dir.path().join("base"), &cells, deaf);
    let head = side("pr", &dir.path().join("head"), &cells, deaf);
    let asked = settings(&dir.path().join("out"), base, head);
    let error = run_cells(&asked, None, None, None).unwrap_err();
    let error = format!("{error:#}");
    assert!(error.contains("cell base/plain/4/r1"), "{error}");
    assert!(
        error.contains("the run says `decisions=7`, asked 100"),
        "{error}"
    );
}

#[test]
fn the_lengths_a_run_is_asked_leave_a_cells_own() {
    let dir = tempfile::tempdir().unwrap();
    let cells = [
        cell("plain", "", ""),
        cell("keyed", "", "counts = [500, 700]"),
    ]
    .concat();
    let base = side(
        "base",
        &dir.path().join("base"),
        &cells,
        &stand_in("1.0000"),
    );
    let head = side("pr", &dir.path().join("head"), &cells, &stand_in("1.0000"));
    let asked = Settings {
        repeats: 1,
        counts: Some([20, 40]),
        ..settings(&dir.path().join("out"), base, head)
    };
    run_cells(&asked, None, None, None).unwrap();
    let records = fs::read_to_string(asked.out.join(CELLS_FILE)).unwrap();
    let records: Vec<CellRecord> = serde_json::from_str(&records).unwrap();
    let ran = |record: &CellRecord| (record.cell.clone(), record.counts.clone());
    let lengths: Vec<(String, Vec<u64>)> = records.iter().map(ran).collect();
    let (plain, keyed) = (
        ("plain".to_string(), vec![20, 40]),
        ("keyed".to_string(), vec![500, 700]),
    );
    assert_eq!(lengths, [plain.clone(), keyed.clone(), plain, keyed]);
}

#[test]
fn a_cell_that_moved_to_another_program_is_named_beside_one_whose_line_turned() {
    let record = |side: &str, cell: &str, bench: &str, line: &str| CellRecord {
        side: side.to_string(),
        cell: cell.to_string(),
        workers: 8,
        program: format!("-p a-package --bench {bench} []"),
        line: vec![line.to_string()],
        ..CellRecord::default()
    };
    let records = [
        record("base", "same", "engine", "--x"),
        record("base", "moved", "engine", "--x"),
        record("base", "turned", "engine", "--x"),
        record("base", "gone", "engine", "--x"),
        record("pr", "same", "engine", "--x"),
        record("pr", "moved", "another", "--x"),
        record("pr", "turned", "engine", "--y"),
        record("pr", "new", "engine", "--x"),
    ];
    assert_eq!(differing(&records), ["moved", "turned"]);
    assert_eq!(
        order_of(&records),
        ["same", "moved", "turned", "new", "gone"]
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_control_that_the_head_drops_is_read_on_the_base_and_its_gate_fails() {
    const ID: &str = "has-capacity/4/allocation_calls_added_per_decision";
    let pair = cell("pair", "", "");
    let with = format!("{pair}{}", cell("has-capacity", "", "control = \"pair\""));
    let bare = format!("{pair}{}", cell("has-capacity", "", ""));
    let program = stand_in("1.0000");
    let gate = format!("[[gate]]\npattern = \"^{ID}$\"\nthreshold = 0.01\n");
    for (old, new, dropped) in [(&with, &bare, true), (&bare, &with, false)] {
        let dir = tempfile::tempdir().unwrap();
        let base = side("base", &dir.path().join("base"), old, &program);
        let head = side("pr", &dir.path().join("head"), new, &program);
        let out = dir.path().join("out");
        let asked = Settings {
            cells: vec!["has-capacity".to_string()],
            ..settings(&out, base, head)
        };
        let gates = dir.path().join("gates.toml");
        fs::write(&gates, format!("{}\n{gate}", report::GATES)).unwrap();
        let code = run_cells(&asked, Some(&gates), None, None).unwrap();
        let read = |name: &str| fs::read_to_string(out.join(name)).unwrap();
        let results: Results = serde_json::from_str(&read(RESULTS_FILE)).unwrap();
        for run in &results.base.runs {
            assert_eq!(run[ID], 0.0);
        }
        for run in &results.pr.runs {
            assert_eq!(run.contains_key(ID), !dropped);
        }
        if dropped {
            let page = read("gate.md");
            let start = format!("| {ID} |");
            let row = page.lines().find(|line| line.starts_with(&start));
            assert!(
                row.is_some_and(|row| row.ends_with("| FAIL missing |")),
                "{page}"
            );
            assert_eq!(code, 1);
        }
    }
}

#[test]
fn a_dropped_control_comes_with_its_own_control_into_a_run_of_named_cells() {
    const DROPPED: &str = "gated/4/allocation_calls_added_per_decision";
    let both = [
        cell("plain", "", ""),
        cell("admitted", "", "control = \"plain\""),
    ]
    .concat();
    let old = format!("{both}{}", cell("gated", "", "control = \"admitted\""));
    let new = format!("{both}{}", cell("gated", "", ""));
    let dir = tempfile::tempdir().unwrap();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &old, &program);
    let head = side("pr", &dir.path().join("head"), &new, &program);
    let out = dir.path().join("out");
    let asked = Settings {
        cells: vec!["gated".to_string()],
        repeats: 1,
        ..settings(&out, base, head)
    };
    run_cells(&asked, None, None, None).unwrap();
    let read = |name: &str| fs::read_to_string(out.join(name)).unwrap();
    let results: Results = serde_json::from_str(&read(RESULTS_FILE)).unwrap();
    for (side, runs) in [("base", &results.base.runs), ("pr", &results.pr.runs)] {
        for metric in ["allocation_calls", "ns"] {
            let id = format!("admitted/4/{metric}_added_per_decision");
            assert_eq!(runs[0].get(&id), Some(&0.0), "{side} {id}");
        }
        assert_eq!(runs[0].contains_key(DROPPED), side == "base", "{side}");
    }
    let bars = read("bars.md");
    let row = bars
        .lines()
        .find(|line| line.starts_with("| admitted/4/ns_added_per_decision |"));
    assert!(row.is_some_and(|row| row.ends_with("| within |")), "{bars}");
    assert!(bars.contains("### Speed bar: PASS"), "{bars}");
}

#[test]
fn a_control_that_the_head_replaced_is_read_by_neither_side() {
    let plain = cell("plain", "", "");
    let old = format!(
        "{plain}{}{}",
        cell("old", "", ""),
        cell("turn", "", "control = \"old\"")
    );
    let new = format!("{plain}{}", cell("turn", "", "control = \"plain\""));
    let dir = tempfile::tempdir().unwrap();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &old, &program);
    let head = side("pr", &dir.path().join("head"), &new, &program);
    let out = dir.path().join("out");
    let asked = Settings {
        cells: vec!["turn".to_string()],
        repeats: 1,
        ..settings(&out, base, head)
    };
    run_cells(&asked, None, None, None).unwrap();
    let read = |name: &str| fs::read_to_string(out.join(name)).unwrap();
    let results: Results = serde_json::from_str(&read(RESULTS_FILE)).unwrap();
    for (side, runs) in [("base", &results.base.runs), ("pr", &results.pr.runs)] {
        assert!(!runs[0].keys().any(|id| id.starts_with("old/")), "{side}");
        let beside = "turn/4/allocation_calls_added_per_decision";
        assert_eq!(runs[0].get(beside), Some(&0.0), "{side}");
        assert!(runs[0].contains_key("plain/4/allocation_calls_per_decision"));
    }
    let gate = read("gate.md");
    assert!(
        !gate.contains("| old/") && !gate.contains("missing"),
        "{gate}"
    );
}

#[test]
fn the_lengths_both_sides_run_by_are_the_deciding_cells() {
    let dir = tempfile::tempdir().unwrap();
    let cells = [
        cell("plain", "", ""),
        cell("keyed", "", "counts = [500, 700]"),
    ]
    .concat();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &cells, &program);
    let head = side("pr", &dir.path().join("head"), &cells, &program);
    let run = settings(&dir.path().join("out"), base, head);
    let table = [
        ("plain", None, None, [100, 300], [100, 300]),
        ("plain", Some([20, 40]), None, [20, 40], [20, 40]),
        ("plain", None, Some([2, 6]), [100, 300], [2, 6]),
        ("plain", Some([20, 40]), Some([2, 6]), [20, 40], [2, 6]),
        ("keyed", None, None, [500, 700], [500, 700]),
        ("keyed", None, Some([2, 6]), [500, 700], [500, 700]),
        (
            "keyed",
            Some([20, 40]),
            Some([2, 6]),
            [500, 700],
            [500, 700],
        ),
    ];
    let deciding = &run.head.table;
    for (name, counts, counted_counts, plain, counted) in table {
        let asked = Settings {
            counts,
            counted_counts,
            ..run.clone()
        };
        let found = lengths_of(deciding, deciding.cell(name).unwrap(), &asked);
        let case = (name, counts, counted_counts);
        assert_eq!(found, Lengths { plain, counted }, "{case:?}");
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn the_base_counts_by_the_head_cells_lengths_in_the_counted_repeats() {
    let dir = tempfile::tempdir().unwrap();
    let program = stand_in("1.0000");
    let base = side(
        "base",
        &dir.path().join("base"),
        &cell("keyed", "", ""),
        &program,
    );
    let own = cell("keyed", "", "counts = [500, 700]");
    let head = side("pr", &dir.path().join("head"), &own, &program);
    let asked = Settings {
        counters: Some(Counter::Valgrind),
        counted_counts: Some([20, 40]),
        counted_repeats: Some(1),
        counted_jobs: Some(1),
        ..settings(&dir.path().join("out"), base, head)
    };
    let lengths = lengths_of(&asked.head.table, &asked.head.table.cells[0], &asked);
    let base_cell = &asked.base.table.cells[0];
    let (_, count) = measure(&asked, &asked.base, base_cell, lengths, 4, 1).unwrap();
    assert_eq!(count.map(|count| count.lengths), Some([500, 700]));
    let (_, count) = measure(&asked, &asked.base, base_cell, lengths, 4, 2).unwrap();
    assert!(count.is_none());
}

fn owed_count(lengths: [u64; 2]) -> Count {
    Count {
        name: "base/plain/4/r1".to_string(),
        counter: Counter::Valgrind,
        exe: PathBuf::from("engine"),
        lines: [Vec::new(), Vec::new()],
        lengths,
        counted: "decisions".to_string(),
    }
}

#[test]
fn each_count_joins_the_record_it_was_owed_by() {
    let dir = tempfile::tempdir().unwrap();
    let count = |owed: &Count, folder: &Path| {
        let [short, long] = owed.lengths;
        assert!(folder.ends_with(format!("counted-{short}")), "{folder:?}");
        let executed = Executed {
            counter: owed.counter,
            counts: owed.lengths,
            instructions: [short as f64, long as f64],
        };
        Ok((executed, 1.0))
    };
    let (sent, mut taken) = count_beside(3, dir.path(), count, |owed| {
        for index in 0..20 {
            owed.send(index, owed_count([index as u64, index as u64 + 1]))?;
        }
        Ok(20)
    })
    .unwrap();
    taken.sort_by_key(|(index, _, _)| *index);
    assert_eq!(taken.len(), sent);
    for (index, executed, _) in taken {
        let short = index as u64;
        assert_eq!(executed.counts, [short, short + 1]);
        assert_eq!(executed.instructions, [short as f64, short as f64 + 1.0]);
    }
}

#[test]
fn a_failed_count_stops_the_plain_runs_by_its_error() {
    let dir = tempfile::tempdir().unwrap();
    let broken = |_: &Count, _: &Path| -> Result<(Executed, f64)> { bail!("the counter broke") };
    let error = count_beside(1, dir.path(), broken, |owed| {
        owed.send(0, owed_count([1, 2]))?;
        while owed.going().is_ok() {
            thread::yield_now();
        }
        owed.send(1, owed_count([1, 2]))
    })
    .unwrap_err();
    assert_eq!(format!("{error:#}"), "the counter broke");
}

#[test]
fn a_run_refuses_an_instruction_bar_it_counts_in_fewer_repeats() {
    let dir = tempfile::tempdir().unwrap();
    let program = stand_in("1.0000");
    let base = side(
        "base",
        &dir.path().join("base"),
        &cell("plain", "", ""),
        &program,
    );
    let head = side(
        "pr",
        &dir.path().join("head"),
        &cell("plain", "", ""),
        &program,
    );
    let bars = dir.path().join("bars.toml");
    let bar = "[[bar]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nunder = 9000\n";
    fs::write(&bars, bar).unwrap();
    let out = dir.path().join("out");
    let asked = Settings {
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        ..settings(&out, base, head)
    };
    let error = run_cells(&asked, None, Some(&bars), None).unwrap_err();
    let error = format!("{error:#}");
    assert!(
        error.contains("bar plain/valgrind_instructions_per_decision reads every repeat, and --counted-repeats 1"),
        "{error}"
    );
    assert!(!out.exists());
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_bar_on_a_cell_the_run_leaves_out_refuses_no_run() {
    let dir = tempfile::tempdir().unwrap();
    let program = stand_in("1.0000");
    let cells = format!("{}{}", cell("plain", "", ""), cell("turn", " --turn", ""));
    let base = side("base", &dir.path().join("base"), &cells, &program);
    let head = side("pr", &dir.path().join("head"), &cells, &program);
    let bars = dir.path().join("bars.toml");
    let bar =
        "[[bar]]\ncell = \"turn\"\nmetric = \"valgrind_instructions_per_decision\"\nunder = 9000\n";
    fs::write(&bars, bar).unwrap();
    let asked = Settings {
        cells: vec!["plain".to_string()],
        counted_repeats: Some(1),
        ..settings(&dir.path().join("out"), base, head)
    };
    assert_eq!(run_cells(&asked, None, Some(&bars), None).unwrap(), 0);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_counted_runs_error_beside_the_plain_runs_names_its_cell() {
    let dir = tempfile::tempdir().unwrap();
    // Asked 999 decisions, the program makes 7.
    let program = stand_in("1.0000").replace(
        "sleep 0.1\n",
        "sleep 0.1\n[ \"$count\" = 999 ] && count=7\n",
    );
    let cells = cell("plain", "", "");
    let base = side("base", &dir.path().join("base"), &cells, &program);
    let head = side("pr", &dir.path().join("head"), &cells, &program);
    let asked = Settings {
        counters: Some(Counter::Valgrind),
        counted_counts: Some([999, 1500]),
        counted_jobs: Some(1),
        ..settings(&dir.path().join("out"), base, head)
    };
    let error = format!("{:#}", run_cells(&asked, None, None, None).unwrap_err());
    assert!(error.contains("/plain/4/r1"), "{error}");
}

#[test]
fn a_counted_run_of_another_length_fails_naming_its_cell() {
    let made_seven = |_: &[String]| -> Result<(f64, Ran)> {
        let ran = Ran {
            words: [("decisions".to_string(), "7".to_string())].into(),
            memory: Memory::default(),
            seconds: 0.0,
        };
        Ok((1.0, ran))
    };
    let error = owed_count([999, 1500]).run_by(made_seven).unwrap_err();
    assert_eq!(
        format!("{error:#}"),
        "cell base/plain/4/r1: the run says `decisions=7`, asked 999"
    );
}

#[test]
fn a_bar_is_counted_short_only_on_instructions_of_a_cell_the_head_runs() {
    let bar = |cell: &str, metric: &str| Bar {
        cell: cell.to_string(),
        metric: metric.to_string(),
        under: 9000.0,
        note: String::new(),
    };
    let counted = "valgrind_instructions_per_decision";
    let table = [
        (bar("plain", counted), vec!["plain"], Some(1), 3, true),
        (
            bar("plain", "user_instructions_added_per_decision"),
            vec!["plain"],
            Some(2),
            3,
            true,
        ),
        (bar("turn", counted), vec!["plain"], Some(1), 3, false),
        (
            bar("plain", "ns_per_decision"),
            vec!["plain"],
            Some(1),
            3,
            false,
        ),
        (bar("plain", counted), vec!["plain"], Some(3), 3, false),
        (bar("plain", counted), vec!["plain"], None, 3, false),
        (bar("plain", counted), Vec::new(), Some(1), 3, false),
    ];
    for (bar, ran, first, repeats, refused) in table {
        let bars = Bars {
            bars: vec![bar.clone()],
        };
        let short = bar_counted_short(&bars, &ran, first, repeats);
        assert_eq!(
            short.is_some(),
            refused,
            "{bar:?} on {ran:?}, {first:?} of {repeats}"
        );
    }
}

#[test]
fn confirm_targets_selects_only_failing_instruction_and_growth_cells() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [
        cell("plain", "", ""),
        cell("admitted", "", "control = \"plain\""),
        cell("ticket", "", ""),
        cell("pair", "", ""),
        cell("turn-fifo", "", ""),
    ]
    .concat();
    let program = stand_in("1.0000");
    let base_side = side("base", &dir.path().join("base"), &table_cells, &program);
    let head_side = side("pr", &dir.path().join("head"), &table_cells, &program);
    let plan = head_side.table.plan(&base_side.table, &[]).unwrap();
    let growth = Growth::builtin().unwrap();
    let failing = FailingMetrics::new(vec![
        "allocation_calls_per_decision".to_string(),
        "valgrind_instructions_per_decision".to_string(),
    ]);
    let run = report::tests::results(
        &[
            ("plain/64/valgrind_instructions_per_decision", &[3_000.0]),
            ("admitted/64/valgrind_instructions_per_decision", &[7_000.0]),
            (
                "turn-fifo/64/valgrind_instructions_per_decision",
                &[10_000.0],
            ),
            ("retired/64/valgrind_instructions_per_decision", &[3_000.0]),
            ("plain/64/allocation_calls_per_decision", &[1.0]),
            ("ticket/64/valgrind_instructions_per_decision", &[4_000.0]),
            ("ticket/512/valgrind_instructions_per_decision", &[4_200.0]),
            ("pair/64/valgrind_instructions_per_decision", &[3_890.0]),
            ("pair/512/valgrind_instructions_per_decision", &[5_915.0]),
        ],
        &[
            ("plain/64/valgrind_instructions_per_decision", &[3_062.0]),
            ("admitted/64/valgrind_instructions_per_decision", &[7_005.0]),
            (
                "turn-fifo/64/valgrind_instructions_per_decision",
                &[12_000.0],
            ),
            ("plain/64/allocation_calls_per_decision", &[2.0]),
            ("ticket/64/valgrind_instructions_per_decision", &[4_000.0]),
            ("ticket/512/valgrind_instructions_per_decision", &[4_200.0]),
            ("pair/64/valgrind_instructions_per_decision", &[3_890.0]),
            ("pair/512/valgrind_instructions_per_decision", &[5_915.0]),
        ],
    );
    let gates = report::gates_of(None).unwrap();
    let targets = confirm_targets(&run, &gates, &growth, &failing, &plan).unwrap();
    let expected: BTreeSet<(String, String, u32)> = [
        ("base", "plain", 64),
        ("pr", "plain", 64),
        ("pr", "ticket", 64),
        ("pr", "ticket", 512),
    ]
    .into_iter()
    .map(|(s, c, w)| (s.to_string(), c.to_string(), w))
    .collect();
    assert_eq!(targets, expected);

    let asked = Settings {
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        confirm_counted: true,
        ..settings(&dir.path().join("out"), base_side, head_side)
    };
    let make_rec = |s: &str, c: &str, w: u32, r: usize| CellRecord {
        side: s.to_string(),
        cell: c.to_string(),
        workers: w,
        repeat: r,
        ..CellRecord::default()
    };
    let records = vec![
        make_rec("base", "plain", 64, 1),
        make_rec("base", "plain", 64, 2),
        make_rec("pr", "plain", 64, 2),
        make_rec("pr", "admitted", 64, 2),
    ];
    let pending = pending_confirms(&asked, &records, &targets, Counter::Valgrind, 2);
    let names: Vec<(usize, &str)> = pending
        .iter()
        .map(|(idx, count)| (*idx, count.name.as_str()))
        .collect();
    assert_eq!(names, [(1, "base/plain/64/r2"), (2, "pr/plain/64/r2")]);
    assert!(asked
        .setup_text()
        .contains("(a failing cell confirmed by a second)"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_run_reads_its_growth_gates_and_bars_once_before_measuring() {
    let dir = tempfile::tempdir().unwrap();
    let gates = dir.path().join("gates.toml");
    let bars = dir.path().join("bars.toml");
    let growth = dir.path().join("growth.toml");
    fs::write(
        &gates,
        "repeats = 2\n[[gate]]\npattern = \"/allocation_calls_per_decision$\"\nthreshold = 0.01\n",
    )
    .unwrap();
    fs::write(
        &bars,
        "[[bar]]\ncell = \"plain\"\nmetric = \"ns_per_decision\"\nunder = 50.0\n",
    )
    .unwrap();
    fs::write(&growth, "flat_under = 1.02\n").unwrap();
    let drain = format!(
        "#!/bin/sh\ncount=0\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in --decisions) count=$2; shift ;; esac\n  shift\ndone\n\
         : > '{}'\n: > '{}'\n: > '{}'\nsleep 0.1\n\
         echo \"cell=stand_in decisions=$count allocations_per_decision=2.0000 ns_per_decision=100.0\"\n",
        gates.display(),
        bars.display(),
        growth.display(),
    );
    let cells = cell("plain", "", "");
    let base = side(
        "base",
        &dir.path().join("base"),
        &cells,
        &stand_in("1.0000"),
    );
    let head = side("pr", &dir.path().join("head"), &cells, &drain);
    let out = dir.path().join("out");
    let asked = Settings {
        repeats: 2,
        ..settings(&out, base, head)
    };
    let code = run_cells(&asked, Some(&gates), Some(&bars), Some(&growth)).unwrap();
    assert_eq!(code, 1);
    let scaling = fs::read_to_string(out.join("scaling.md")).unwrap();
    assert!(scaling.contains("### Growth gate:"), "{scaling}");
    let failures = fs::read_to_string(out.join("failures.md")).unwrap();
    assert!(
        failures.contains("plain/4/allocation_calls_per_decision"),
        "{failures}"
    );
    let bars_md = fs::read_to_string(out.join("bars.md")).unwrap();
    assert!(bars_md.contains("FAIL over"), "{bars_md}");
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_reporting_error_keeps_cells_and_results_files_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let cells = cell("plain", "", "");
    let base = side(
        "base",
        &dir.path().join("base"),
        &cells,
        &stand_in("1.0000"),
    );
    let head = side("pr", &dir.path().join("head"), &cells, &stand_in("1.0000"));
    let out = dir.path().join("out");
    let asked = Settings {
        repeats: 1,
        failing: FailingMetrics::new(vec!["ns_per_decision".to_string()]),
        ..settings(&out, base, head)
    };
    let err = format!("{:#}", run_cells(&asked, None, None, None).unwrap_err());
    assert!(err.contains("ns_per_decision"), "{err}");
    assert!(out.join(CELLS_FILE).exists(), "cells.json must survive");
    assert!(out.join(RESULTS_FILE).exists(), "results.json must survive");
    let calls = FailingMetrics::new(vec!["allocation_calls_per_decision".to_string()]);
    let (pages, _) = finished(&out, None, None, None, &calls).unwrap();
    assert_eq!(pages.code, 0);
}

fn executed_per_decision(count: &Count, per_decision: f64) -> Executed {
    let [short, long] = count.lengths;
    let delta = (long - short) as f64 * per_decision;
    Executed {
        counter: count.counter,
        counts: count.lengths,
        instructions: [1_000_000.0, 1_000_000.0 + delta],
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn confirm_counted_recounts_failing_cells_and_updates_verdict() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [
        cell("plain", "", ""),
        cell("admitted", "", "control = \"plain\""),
    ]
    .concat();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::builtin().unwrap();
    let failing = FailingMetrics::new(vec![
        "allocation_calls_per_decision".to_string(),
        "valgrind_instructions_per_decision".to_string(),
    ]);

    let out_flip = dir.path().join("out-flip");
    let asked_flip = Settings {
        sizes: vec![64],
        repeats: 2,
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        confirm_counted: true,
        counted_jobs: Some(2),
        failing: failing.clone(),
        ..settings(&out_flip, base.clone(), head.clone())
    };
    let seen = Mutex::new(Vec::new());
    let counting_flip = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        seen.lock().unwrap().push(count.name.clone());
        let rate = match count.name.as_str() {
            "base/plain/64/r1" | "pr/plain/64/r2" => 3_000.0,
            "pr/plain/64/r1" => 3_062.0,
            "base/plain/64/r2" => 3_005.0,
            "base/admitted/64/r1" | "pr/admitted/64/r1" => 7_000.0,
            other => bail!("unexpected count {other}"),
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let code = run_cells_with(&asked_flip, &gates, &bars, &growth, &counting_flip).unwrap();
    assert_eq!(code, 0);
    let mut confirmed: Vec<String> = seen
        .into_inner()
        .unwrap()
        .into_iter()
        .filter(|name| name.ends_with("/r2"))
        .collect();
    confirmed.sort();
    assert_eq!(confirmed, ["base/plain/64/r2", "pr/plain/64/r2"]);
    let records: Vec<CellRecord> =
        serde_json::from_str(&fs::read_to_string(out_flip.join(CELLS_FILE)).unwrap()).unwrap();
    let pr_r2 = records
        .iter()
        .find(|r| r.side == "pr" && r.cell == "plain" && r.repeat == 2)
        .unwrap();
    assert_eq!(pr_r2.values["allocation_calls_per_decision"], 1.0);
    assert!(pr_r2.values["rss_anon_peak_mb"] > 0.0);
    assert_eq!(pr_r2.values["valgrind_instructions_per_decision"], 3_000.0);
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let (reprinted, warned) = finished(&out_flip, None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!((reprinted.code, warned), (0, 0));

    let added_gates = gate::parse_gates(&format!(
        "{}\n[[gate]]\npattern = \"/valgrind_instructions_added_per_decision$\"\nthreshold = 0.01\n",
        report::GATES
    ))
    .unwrap();
    let out_stay = dir.path().join("out-stay");
    let asked_stay = Settings {
        sizes: vec![64],
        repeats: 2,
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        confirm_counted: true,
        counted_jobs: Some(2),
        failing: FailingMetrics::new(vec!["valgrind_instructions_added_per_decision".to_string()]),
        ..settings(&out_stay, base, head)
    };
    let counting_stay = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        let rate = match count.name.as_str() {
            "base/plain/64/r1" | "base/plain/64/r2" | "pr/plain/64/r1" | "pr/plain/64/r2" => {
                3_000.0
            }
            "base/admitted/64/r1" | "base/admitted/64/r2" => 7_000.0,
            "pr/admitted/64/r1" | "pr/admitted/64/r2" => 7_100.0,
            other => bail!("unexpected count {other}"),
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let code = run_cells_with(&asked_stay, &added_gates, &bars, &growth, &counting_stay).unwrap();
    assert_eq!(code, 1);
    let records: Vec<CellRecord> =
        serde_json::from_str(&fs::read_to_string(out_stay.join(CELLS_FILE)).unwrap()).unwrap();
    let admitted_r2 = records
        .iter()
        .find(|r| r.side == "pr" && r.cell == "admitted" && r.repeat == 2)
        .unwrap();
    assert_eq!(
        admitted_r2.values["valgrind_instructions_added_per_decision"],
        4_100.0
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn confirm_counted_growth_recounts_head_only_and_preserves_pass_one_on_error() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::builtin().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let failing = FailingMetrics::new(vec!["valgrind_instructions_per_decision".to_string()]);

    let out_ok = dir.path().join("out-growth-ok");
    let asked_ok = Settings {
        sizes: vec![64, 512],
        repeats: 2,
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        confirm_counted: true,
        counted_jobs: Some(2),
        failing: failing.clone(),
        ..settings(&out_ok, base.clone(), head.clone())
    };
    let seen = Mutex::new(Vec::new());
    let counting_ok = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        seen.lock().unwrap().push(count.name.clone());
        let rate = match count.name.as_str() {
            "base/plain/64/r1" | "pr/plain/64/r1" | "pr/plain/64/r2" => 3_000.0,
            "base/plain/512/r1" | "pr/plain/512/r1" => 3_150.0,
            "pr/plain/512/r2" => 3_030.0,
            other => bail!("unexpected count {other}"),
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let code = run_cells_with(&asked_ok, &gates, &bars, &growth, &counting_ok).unwrap();
    assert_eq!(code, 0);
    let mut confirmed: Vec<String> = seen
        .into_inner()
        .unwrap()
        .into_iter()
        .filter(|name| name.ends_with("/r2"))
        .collect();
    confirmed.sort();
    assert_eq!(confirmed, ["pr/plain/512/r2", "pr/plain/64/r2"]);

    let out_err = dir.path().join("out-growth-err");
    let asked_err = Settings {
        out: out_err.clone(),
        ..asked_ok.clone()
    };
    let counting_err = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        if count.name.ends_with("/r2") {
            bail!("simulated confirm failure");
        }
        let rate = if count.name.contains("/512/") {
            3_150.0
        } else {
            3_000.0
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let err = format!(
        "{:#}",
        run_cells_with(&asked_err, &gates, &bars, &growth, &counting_err).unwrap_err()
    );
    assert!(err.contains("simulated confirm failure"), "{err}");
    assert!(out_err.join(CELLS_FILE).exists());
    assert!(out_err.join(RESULTS_FILE).exists());
    let (pass1, warned) = finished(&out_err, None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!((pass1.code, warned), (1, 2));
    let err_records: Vec<CellRecord> =
        serde_json::from_str(&fs::read_to_string(out_err.join(CELLS_FILE)).unwrap()).unwrap();
    let pending_warned: Vec<(String, u32, usize)> = err_records
        .iter()
        .filter(|r| !r.warnings.is_empty())
        .map(|r| (r.side.clone(), r.workers, r.repeat))
        .collect();
    assert_eq!(
        pending_warned,
        [("pr".to_string(), 64, 2), ("pr".to_string(), 512, 2)]
    );

    let out_warn = dir.path().join("out-warn");
    let asked_warn = Settings {
        out: out_warn,
        ..asked_ok
    };
    let counting_warn = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        if count.name.ends_with("/r2") {
            bail!("must not confirm when warned > 0");
        }
        let rate = match count.name.as_str() {
            "pr/plain/64/r1" => 0.0,
            "pr/plain/512/r1" => 3_300.0,
            "base/plain/512/r1" => 3_150.0,
            _ => 3_000.0,
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let code = run_cells_with(&asked_warn, &gates, &bars, &growth, &counting_warn).unwrap();
    assert_eq!(code, 2);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn head_only_growth_confirm_keeps_relative_instruction_gate_paired() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::builtin().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let failing = FailingMetrics::new(vec!["valgrind_instructions_per_decision".to_string()]);
    let out = dir.path().join("out");
    let asked = Settings {
        sizes: vec![64, 512],
        repeats: 2,
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        confirm_counted: true,
        counted_jobs: Some(2),
        failing: failing.clone(),
        ..settings(&out, base, head)
    };
    let seen = Mutex::new(Vec::new());
    let counting = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        seen.lock().unwrap().push(count.name.clone());
        let rate = match count.name.as_str() {
            "base/plain/64/r1" => 1_000.0,
            "pr/plain/64/r1" => 1_005.0,
            "base/plain/512/r1" | "pr/plain/512/r1" | "pr/plain/512/r2" => 1_040.0,
            "pr/plain/64/r2" => 1_020.0,
            other => bail!("unexpected count {other}"),
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let code = run_cells_with(&asked, &gates, &bars, &growth, &counting).unwrap();
    assert_eq!(code, 0);
    let mut confirmed: Vec<String> = seen
        .into_inner()
        .unwrap()
        .into_iter()
        .filter(|name| name.ends_with("/r2"))
        .collect();
    confirmed.sort();
    assert_eq!(confirmed, ["pr/plain/512/r2", "pr/plain/64/r2"]);
    let gate_md = fs::read_to_string(out.join("gate.md")).unwrap();
    assert!(
        gate_md.contains(
            "Fewer runs a side than the 2 repeats: valgrind_instructions_per_decision 1."
        ),
        "{gate_md}"
    );
    let (reprinted, warned) = finished(&out, None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!((reprinted.code, warned), (0, 0));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn confirmation_checkpoint_replaces_cells_atomically_and_publishes_results_first() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::builtin().unwrap();
    let failing = FailingMetrics::new(vec!["valgrind_instructions_per_decision".to_string()]);
    let out = dir.path().join("out");
    let asked = Settings {
        sizes: vec![64, 512],
        repeats: 2,
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        confirm_counted: true,
        counted_jobs: Some(1),
        failing: failing.clone(),
        ..settings(&out, base, head)
    };
    let counting = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        if count.name == "pr/plain/64/r2" {
            let checkpoint: Vec<CellRecord> =
                serde_json::from_str(&fs::read_to_string(out.join(CELLS_FILE))?)?;
            assert_eq!(warnings(&checkpoint), 2);
            // Mark both files read-only after the checkpoint: in-place truncation fails
            // with PermissionDenied, while atomic rename into `out` succeeds.
            fs::set_permissions(out.join(CELLS_FILE), Permissions::from_mode(0o444))?;
            fs::set_permissions(out.join(RESULTS_FILE), Permissions::from_mode(0o444))?;
        }
        let rate = match count.name.as_str() {
            "base/plain/64/r1" | "pr/plain/64/r1" | "pr/plain/64/r2" => 3_000.0,
            "base/plain/512/r1" | "pr/plain/512/r1" => 3_150.0,
            "pr/plain/512/r2" => 3_030.0,
            other => bail!("unexpected count {other}"),
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let code = run_cells_with(&asked, &gates, &bars, &growth, &counting).unwrap();
    assert_eq!(code, 0);
    assert!(!out.join("cells.json.tmp").exists());
    assert!(!out.join("results.json.tmp").exists());

    let out_fail = dir.path().join("out-publish-fail");
    let asked_fail = Settings {
        out: out_fail.clone(),
        ..asked
    };
    let counting_fail = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        if count.name == "pr/plain/64/r2" {
            fs::remove_file(out_fail.join(RESULTS_FILE))?;
            fs::create_dir_all(out_fail.join(RESULTS_FILE).join("keep"))?;
        }
        let rate = match count.name.as_str() {
            "base/plain/64/r1" | "pr/plain/64/r1" | "pr/plain/64/r2" => 3_000.0,
            "base/plain/512/r1" | "pr/plain/512/r1" => 3_150.0,
            "pr/plain/512/r2" => 3_030.0,
            other => bail!("unexpected count {other}"),
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    assert!(run_cells_with(&asked_fail, &gates, &bars, &growth, &counting_fail).is_err());
    let records: Vec<CellRecord> =
        serde_json::from_str(&fs::read_to_string(out_fail.join(CELLS_FILE)).unwrap()).unwrap();
    assert_eq!(warnings(&records), 2);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn failed_initial_cells_write_does_not_publish_results_json() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let out = dir.path().join("out");
    fs::create_dir_all(out.join(CELLS_FILE).join("keep")).unwrap();
    let asked = Settings {
        repeats: 1,
        ..settings(&out, base, head)
    };
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::default();
    let no_counts = |_: &Count, _: &Path| -> Result<(Executed, f64)> { bail!("no counters") };
    assert!(run_cells_with(&asked, &gates, &bars, &growth, &no_counts).is_err());
    assert!(
        !out.join(RESULTS_FILE).exists(),
        "results.json must not be published when the initial cells.json write fails"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn initial_snapshot_records_pending_confirm_warnings_before_publishing_results() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::builtin().unwrap();
    let failing = FailingMetrics::new(vec!["valgrind_instructions_per_decision".to_string()]);
    let out = dir.path().join("out");
    let asked = Settings {
        sizes: vec![64, 512],
        repeats: 2,
        counters: Some(Counter::Valgrind),
        counted_repeats: Some(1),
        confirm_counted: true,
        counted_jobs: Some(1),
        failing: failing.clone(),
        ..settings(&out, base.clone(), head.clone())
    };
    let counting = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        if count.name == "pr/plain/512/r1" {
            fs::create_dir_all(out.join(RESULTS_FILE).join("keep"))?;
        }
        let rate = if count.name.contains("/512/") {
            3_150.0
        } else {
            3_000.0
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    assert!(run_cells_with(&asked, &gates, &bars, &growth, &counting).is_err());
    let records: Vec<CellRecord> =
        serde_json::from_str(&fs::read_to_string(out.join(CELLS_FILE)).unwrap()).unwrap();
    assert_eq!(warnings(&records), 2);

    let out_report_err = dir.path().join("out-report-err");
    let asked_report_err = Settings {
        out: out_report_err.clone(),
        failing: FailingMetrics::new(vec!["ns_per_decision".to_string()]),
        ..asked
    };
    let counting_ok = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        let rate = if count.name.contains("/512/") {
            3_150.0
        } else {
            3_000.0
        };
        Ok((executed_per_decision(count, rate), 0.01))
    };
    let err = format!(
        "{:#}",
        run_cells_with(&asked_report_err, &gates, &bars, &growth, &counting_ok).unwrap_err()
    );
    assert!(err.contains("ns_per_decision"), "{err}");
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let (pages, warned) = finished(&out_report_err, None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!((pages.code, warned), (1, 0));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn exact_one_percent_instruction_change_stays_ok_through_json_replay() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::default();
    let no_bars = dir.path().join("no-bars.toml");
    let no_growth = dir.path().join("no-growth.toml");
    fs::write(&no_bars, "").unwrap();
    fs::write(&no_growth, "").unwrap();
    let failing = FailingMetrics::new(vec!["valgrind_instructions_per_decision".to_string()]);
    let run_pair = |name: &str, head_delta: f64| -> (i32, i32, usize) {
        let out = dir.path().join(name);
        let asked = Settings {
            sizes: vec![64],
            repeats: 2,
            counted_counts: Some([12_000, 24_000]),
            counters: Some(Counter::Valgrind),
            counted_repeats: Some(2),
            counted_jobs: Some(1),
            failing: failing.clone(),
            ..settings(&out, base.clone(), head.clone())
        };
        let counting = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
            let delta = if count.name.starts_with("base/") {
                36_002_600.0
            } else {
                head_delta
            };
            Ok((
                Executed {
                    counter: count.counter,
                    counts: count.lengths,
                    instructions: [0.0, delta],
                },
                0.01,
            ))
        };
        let live_code = run_cells_with(&asked, &gates, &bars, &growth, &counting).unwrap();
        let (replayed, warned) =
            finished(&out, None, Some(&no_bars), Some(&no_growth), &failing).unwrap();
        (live_code, replayed.code, warned)
    };
    assert_eq!(run_pair("exact-1pct", 36_362_626.0), (0, 0, 0));
    assert_eq!(run_pair("over-1-insn", 36_362_627.0), (1, 1, 0));
}

#[test]
fn a_run_refuses_an_explicit_growth_bound_for_an_unknown_cell() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [cell("plain", "", ""), cell("cache-aware-held", "", "")].concat();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let out = dir.path().join("out");
    let bad_growth = dir.path().join("bad-growth.toml");
    fs::write(
        &bad_growth,
        "[[bound]]\ncell = \"cache-aware-hled\"\nunder = 1.12\n",
    )
    .unwrap();
    for cells in [Vec::new(), vec!["plain".to_string()]] {
        let asked = Settings {
            cells,
            repeats: 1,
            ..settings(&out, base.clone(), head.clone())
        };
        let err = format!(
            "{:#}",
            run_cells(&asked, None, None, Some(&bad_growth)).unwrap_err()
        );
        assert!(
            err.contains("cache-aware-hled") && err.contains("bound"),
            "{err}"
        );
        assert!(!out.exists());
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_filtered_run_accepts_an_explicit_growth_bound_for_another_head_table_cell() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [cell("plain", "", ""), cell("cache-aware-held", "", "")].concat();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let out = dir.path().join("out");
    let no_bars = dir.path().join("no-bars.toml");
    let good_growth = dir.path().join("good-growth.toml");
    fs::write(&no_bars, "").unwrap();
    fs::write(
        &good_growth,
        "[[bound]]\ncell = \"cache-aware-held\"\nunder = 1.12\n",
    )
    .unwrap();
    let asked = Settings {
        cells: vec!["plain".to_string()],
        repeats: 1,
        ..settings(&out, base, head)
    };
    let code = run_cells(&asked, None, Some(&no_bars), Some(&good_growth)).unwrap();
    assert_eq!(code, 0);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_filtered_custom_head_run_replays_its_explicit_growth_file_through_finished() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [cell("plain", "", ""), cell("custom-cell", "", "")].concat();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let out = dir.path().join("out");
    let no_bars = dir.path().join("no-bars.toml");
    let bound_growth = dir.path().join("bound-growth.toml");
    let full_pass_growth = dir.path().join("full-pass-growth.toml");
    let bad_full_pass = dir.path().join("bad-full-pass.toml");
    let other_table_growth = dir.path().join("other-table-growth.toml");
    fs::write(&no_bars, "").unwrap();
    fs::write(
        &bound_growth,
        "[[bound]]\ncell = \"custom-cell\"\nunder = 1.12\n",
    )
    .unwrap();
    fs::write(
        &full_pass_growth,
        "per_candidate_under = 1.02\nfull_pass = [\"custom-cell\"]\n",
    )
    .unwrap();
    fs::write(
        &bad_full_pass,
        "per_candidate_under = 1.02\nfull_pass = [\"custom-cel\"]\n",
    )
    .unwrap();
    fs::write(
        &other_table_growth,
        "[[bound]]\ncell = \"cache-aware-held\"\nunder = 1.12\n",
    )
    .unwrap();

    let asked = Settings {
        cells: vec!["plain".to_string()],
        repeats: 1,
        ..settings(&out, base.clone(), head.clone())
    };
    let code = run_cells(&asked, None, Some(&no_bars), Some(&bound_growth)).unwrap();
    assert_eq!(code, 0);

    let failing = FailingMetrics::default();
    let (replayed, warned) =
        finished(&out, None, Some(&no_bars), Some(&bound_growth), &failing).unwrap();
    assert_eq!((replayed.code, warned), (0, 0));

    let (replayed_full, warned) = finished(
        &out,
        None,
        Some(&no_bars),
        Some(&full_pass_growth),
        &failing,
    )
    .unwrap();
    assert_eq!((replayed_full.code, warned), (0, 0));

    let (replayed_default, warned) = finished(&out, None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!((replayed_default.code, warned), (0, 0));

    let other_err = format!(
        "{:#}",
        finished(
            &out,
            None,
            Some(&no_bars),
            Some(&other_table_growth),
            &failing
        )
        .err()
        .unwrap()
    );
    assert!(
        other_err.contains("cache-aware-held") && other_err.contains("bound"),
        "{other_err}"
    );

    let bad_fp_err = format!(
        "{:#}",
        finished(&out, None, Some(&no_bars), Some(&bad_full_pass), &failing)
            .err()
            .unwrap()
    );
    assert!(
        bad_fp_err.contains("custom-cel") && bad_fp_err.contains("full_pass"),
        "{bad_fp_err}"
    );

    let bad_out = dir.path().join("bad-out");
    let bad_asked = Settings {
        cells: vec!["plain".to_string()],
        repeats: 1,
        ..settings(&bad_out, base, head)
    };
    let run_err = format!(
        "{:#}",
        run_cells(&bad_asked, None, Some(&no_bars), Some(&bad_full_pass)).unwrap_err()
    );
    assert!(
        run_err.contains("custom-cel") && run_err.contains("full_pass"),
        "{run_err}"
    );
    assert!(!bad_out.exists());

    fs::write(out.join(HEAD_CELLS_FILE), "not json").unwrap();
    let corrupt_err = format!(
        "{:#}",
        finished(&out, None, Some(&no_bars), Some(&bound_growth), &failing)
            .err()
            .unwrap()
    );
    assert!(corrupt_err.contains(HEAD_CELLS_FILE), "{corrupt_err}");
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn legacy_filtered_run_without_head_cells_replays_custom_full_pass_through_finished() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [cell("plain", "", ""), cell("custom-cell", "", "")].concat();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let out = dir.path().join("out");
    let no_bars = dir.path().join("no-bars.toml");
    let full_pass_only = dir.path().join("full-pass-only.toml");
    let full_pass_with_flat = dir.path().join("full-pass-with-flat.toml");
    let bad_bound = dir.path().join("bad-bound.toml");
    fs::write(&no_bars, "").unwrap();
    fs::write(
        &full_pass_only,
        "per_candidate_under = 1.02\nfull_pass = [\"custom-cell\"]\n",
    )
    .unwrap();
    fs::write(
        &full_pass_with_flat,
        "flat_under = 1.02\nper_candidate_under = 1.02\nfull_pass = [\"custom-cell\"]\n",
    )
    .unwrap();
    fs::write(
        &bad_bound,
        "[[bound]]\ncell = \"cache-aware-hled\"\nunder = 1.12\n",
    )
    .unwrap();

    let asked = Settings {
        cells: vec!["plain".to_string()],
        repeats: 1,
        ..settings(&out, base, head)
    };
    assert_eq!(
        run_cells(&asked, None, Some(&no_bars), Some(&full_pass_only)).unwrap(),
        0
    );
    fs::remove_file(out.join(HEAD_CELLS_FILE)).unwrap();

    let failing = FailingMetrics::default();
    let (replayed, warned) =
        finished(&out, None, Some(&no_bars), Some(&full_pass_only), &failing).unwrap();
    assert_eq!((replayed.code, warned), (0, 0));

    let (with_flat, warned) = finished(
        &out,
        None,
        Some(&no_bars),
        Some(&full_pass_with_flat),
        &failing,
    )
    .unwrap();
    assert_eq!((with_flat.code, warned), (0, 0));

    let bad_err = format!(
        "{:#}",
        finished(&out, None, Some(&no_bars), Some(&bad_bound), &failing)
            .err()
            .unwrap()
    );
    assert!(
        bad_err.contains("cache-aware-hled") && bad_err.contains("bound"),
        "{bad_err}"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn failed_initial_head_cells_write_does_not_publish_results_json() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let ran = dir.path().join("ran");
    let program = format!(
        "#!/bin/sh\n: > '{}'\n{}",
        ran.display(),
        stand_in("1.0000").strip_prefix("#!/bin/sh\n").unwrap()
    );
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let out = dir.path().join("out");
    fs::create_dir_all(out.join(HEAD_CELLS_FILE).join("keep")).unwrap();
    let asked = Settings {
        repeats: 1,
        ..settings(&out, base, head)
    };
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let growth = Growth::default();
    let no_counts = |_: &Count, _: &Path| -> Result<(Executed, f64)> { bail!("no counters") };
    let err = format!(
        "{:#}",
        run_cells_with(&asked, &gates, &bars, &growth, &no_counts).unwrap_err()
    );
    assert!(err.contains(HEAD_CELLS_FILE), "{err}");
    assert!(!ran.exists(), "must fail before measuring any cell");
    assert!(!out.join(CELLS_FILE).exists());
    assert!(!out.join(RESULTS_FILE).exists());
}

#[test]
fn confirm_targets_selects_explicit_growth_from_and_to_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let base_side = side("base", &dir.path().join("base"), &table_cells, &program);
    let head_side = side("pr", &dir.path().join("head"), &table_cells, &program);
    let plan = head_side.table.plan(&base_side.table, &[]).unwrap();
    let growth = Growth::builtin().unwrap();
    let gates = report::gates_of(None).unwrap();
    let failing = FailingMetrics::new(vec!["valgrind_instructions_per_decision".to_string()]);
    let run = report::tests::results(
        &[
            ("plain/8/valgrind_instructions_per_decision", &[2_300.0]),
            ("plain/64/valgrind_instructions_per_decision", &[2_390.0]),
            ("plain/512/valgrind_instructions_per_decision", &[2_400.0]),
        ],
        &[
            ("plain/8/valgrind_instructions_per_decision", &[2_300.0]),
            ("plain/64/valgrind_instructions_per_decision", &[2_390.0]),
            ("plain/512/valgrind_instructions_per_decision", &[2_400.0]),
        ],
    );
    let targets = confirm_targets(&run, &gates, &growth, &failing, &plan).unwrap();
    let expected: BTreeSet<(String, String, u32)> = [("pr", "plain", 8), ("pr", "plain", 512)]
        .into_iter()
        .map(|(s, c, w)| (s.to_string(), c.to_string(), w))
        .collect();
    assert_eq!(targets, expected);
}

#[test]
fn a_run_refuses_an_explicit_growth_rule_with_unknown_cell_or_out_of_range_size() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [
        cell("plain", "", ""),
        cell("ticket", "", "smallest_size = 2"),
        cell("cache-aware-held", "", "largest_size = 1024"),
    ]
    .concat();
    let program = stand_in("1.0000");
    let base = side("base", &dir.path().join("base"), &table_cells, &program);
    let head = side("pr", &dir.path().join("head"), &table_cells, &program);
    let out = dir.path().join("out");
    let cases = [
        (
            "[[growth]]\ncell = \"unknown-cell\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n",
            "unknown-cell",
        ),
        (
            "[[growth]]\ncell = \"ticket\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 1\nto = 512\nunder = 1.02\n",
            "2 workers at the least",
        ),
        (
            "[[growth]]\ncell = \"cache-aware-held\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 64\nto = 4096\nunder = 1.12\n",
            "1024 workers at the most",
        ),
    ];
    for (index, (text, word)) in cases.into_iter().enumerate() {
        let file = dir.path().join(format!("bad-growth-{index}.toml"));
        fs::write(&file, text).unwrap();
        let asked = Settings {
            cells: vec!["plain".to_string()],
            repeats: 1,
            ..settings(&out, base.clone(), head.clone())
        };
        let err = format!(
            "{:#}",
            run_cells(&asked, None, None, Some(&file)).unwrap_err()
        );
        assert!(err.contains(word), "{text:?} -> {err:?} lacks {word:?}");
        assert!(!out.exists());
    }
}

#[test]
fn a_run_refuses_an_explicit_growth_rule_whose_sizes_or_metric_are_not_measured() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = [cell("plain", "", ""), cell("admitted", "", "")].concat();
    let program = stand_in("1.0000");
    let make_side = |name: &'static str, folder: &Path| {
        fs::create_dir_all(folder).unwrap();
        let head = "sizes = [8, 64, 512]\ncounts = [100, 300]\n\
                    [program.engine]\npackage = \"p\"\nbench = \"b\"\ncounted = \"decisions\"\n\
                    allocations = \"allocations_per_decision\"\nnanos = \"ns_per_decision\"\n";
        fs::write(folder.join("cells.toml"), format!("{head}{table_cells}")).unwrap();
        fs::write(folder.join("engine"), &program).unwrap();
        fs::set_permissions(folder.join("engine"), Permissions::from_mode(0o755)).unwrap();
        Side::open(name, folder).unwrap()
    };
    let base = make_side("base", &dir.path().join("base"));
    let head = make_side("pr", &dir.path().join("head"));

    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let no_counts = |_: &Count, _: &Path| -> Result<(Executed, f64)> { bail!("must not measure") };

    let rule_16 = dir.path().join("rule-16.toml");
    fs::write(
        &rule_16,
        "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 16\nto = 512\nunder = 1.02\n",
    )
    .unwrap();
    let loaded_16 = Growth::load_for_run(Some(&rule_16), &head.table).unwrap();
    let out_16 = dir.path().join("out-16");
    let asked_16 = Settings {
        repeats: 1,
        counters: Some(Counter::Valgrind),
        ..settings(&out_16, base.clone(), head.clone())
    };
    let err_16 = format!(
        "{:#}",
        run_cells_with(&asked_16, &gates, &bars, &loaded_16, &no_counts).unwrap_err()
    );
    assert!(
        err_16.contains("plain") && err_16.contains("16") && err_16.contains("[8, 64, 512]"),
        "{err_16}"
    );
    assert!(!out_16.exists());

    let rule_8 = dir.path().join("rule-8.toml");
    fs::write(
        &rule_8,
        "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n",
    )
    .unwrap();
    let loaded_8 = Growth::load_for_run(Some(&rule_8), &head.table).unwrap();
    let out_subset = dir.path().join("out-subset");
    let asked_subset = Settings {
        sizes: vec![64, 512],
        repeats: 1,
        counters: Some(Counter::Valgrind),
        ..settings(&out_subset, base.clone(), head.clone())
    };
    let err_subset = format!(
        "{:#}",
        run_cells_with(&asked_subset, &gates, &bars, &loaded_8, &no_counts).unwrap_err()
    );
    assert!(
        err_subset.contains("plain")
            && err_subset.contains("8")
            && err_subset.contains("[64, 512]"),
        "{err_subset}"
    );
    assert!(!out_subset.exists());

    let out_counter = dir.path().join("out-counter");
    let asked_counter = Settings {
        repeats: 1,
        counters: Some(Counter::Perf),
        ..settings(&out_counter, base, head)
    };
    let err_counter = format!(
        "{:#}",
        run_cells_with(&asked_counter, &gates, &bars, &loaded_8, &no_counts).unwrap_err()
    );
    assert!(
        err_counter.contains("valgrind_instructions_per_decision")
            && err_counter.contains("user_instructions_per_decision"),
        "{err_counter}"
    );
    assert!(!out_counter.exists());

    // Filtering `--cells admitted` leaves the rule for `plain` out of this run.
    assert!(loaded_16
        .check_run(
            &["admitted"],
            &[8, 64, 512],
            Some(Counter::Valgrind.metric()),
            "",
        )
        .is_ok());
}

#[test]
fn mixed_metric_explicit_growth_file_runs_under_either_counter_and_marks_other_not_judged() {
    let dir = tempfile::tempdir().unwrap();
    let mixed_path = dir.path().join("mixed-growth.toml");
    let mixed_toml = "\
        [[growth]]\n\
        cell = \"plain\"\n\
        metric = \"valgrind_instructions_per_decision\"\n\
        from = 8\n\
        to = 512\n\
        under = 1.02\n\
        [[growth]]\n\
        cell = \"plain\"\n\
        metric = \"user_instructions_per_decision\"\n\
        from = 8\n\
        to = 512\n\
        under = 1.02\n";
    fs::write(&mixed_path, mixed_toml).unwrap();
    let mixed = Growth::parse(mixed_toml).unwrap();

    assert!(mixed
        .check_run(&["plain"], &[8, 64, 512], Some(Counter::Perf.metric()), "")
        .is_ok());
    assert!(mixed
        .check_run(
            &["plain"],
            &[8, 64, 512],
            Some(Counter::Valgrind.metric()),
            "",
        )
        .is_ok());

    let no_counter_err = mixed
        .check_run(&["plain"], &[8, 64, 512], None, "perf is not installed")
        .unwrap_err()
        .to_string();
    assert!(
        no_counter_err.contains("perf is not installed"),
        "{no_counter_err}"
    );

    let mismatched_sizes = Growth::parse(
        "[[growth]]\n\
         cell = \"plain\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n\
         [[growth]]\n\
         cell = \"plain\"\n\
         metric = \"user_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n",
    )
    .unwrap();
    assert!(mismatched_sizes
        .check_run(&["plain"], &[8, 64, 512], Some(Counter::Perf.metric()), "")
        .is_err());

    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let perf_run = report::tests::results(
        &[],
        &[
            ("plain/8/user_instructions_per_decision", &[2_300.0]),
            ("plain/64/user_instructions_per_decision", &[2_310.0]),
            ("plain/512/user_instructions_per_decision", &[2_320.0]),
        ],
    );
    let perf_rows = Scaling::of(&perf_run).judge(&mixed);
    assert_eq!(perf_rows.len(), 2, "{perf_rows:?}");
    assert_eq!(
        perf_rows
            .iter()
            .find(|r| r.metric == "user_instructions_per_decision")
            .unwrap()
            .verdict,
        crate::scaling::GrowthVerdict::Within
    );
    assert_eq!(
        perf_rows
            .iter()
            .find(|r| r.metric == "valgrind_instructions_per_decision")
            .unwrap()
            .verdict,
        crate::scaling::GrowthVerdict::NotJudged
    );
    let perf_pages = report::pages(
        &perf_run,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&mixed_path),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(perf_pages.code, 0, "{}", perf_pages.failures);
    assert!(
        perf_pages.scaling.contains("### Growth gate: PASS")
            && perf_pages.scaling.contains("Not judged:")
            && perf_pages
                .scaling
                .contains("`plain` (512/8, valgrind_instructions_per_decision):")
            && !perf_pages.scaling.contains("(FAIL missing)"),
        "{}",
        perf_pages.scaling
    );

    let valgrind_run = report::tests::results(
        &[],
        &[
            ("plain/8/valgrind_instructions_per_decision", &[2_300.0]),
            ("plain/64/valgrind_instructions_per_decision", &[2_310.0]),
            ("plain/512/valgrind_instructions_per_decision", &[2_320.0]),
        ],
    );
    let valgrind_pages = report::pages(
        &valgrind_run,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&mixed_path),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(valgrind_pages.code, 0, "{}", valgrind_pages.failures);
    assert!(
        valgrind_pages.scaling.contains("### Growth gate: PASS")
            && valgrind_pages
                .scaling
                .contains("`plain` (512/8, user_instructions_per_decision):")
            && !valgrind_pages.scaling.contains("(FAIL missing)"),
        "{}",
        valgrind_pages.scaling
    );

    let uncounted_run = report::tests::results(
        &[],
        &[
            ("plain/8/allocation_calls_per_decision", &[1.0]),
            ("plain/64/allocation_calls_per_decision", &[1.0]),
            ("plain/512/allocation_calls_per_decision", &[1.0]),
        ],
    );
    let uncounted_pages = report::pages(
        &uncounted_run,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&mixed_path),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(uncounted_pages.code, 1, "{}", uncounted_pages.scaling);
    assert!(
        uncounted_pages.scaling.contains("(FAIL missing)"),
        "{}",
        uncounted_pages.scaling
    );
}

#[test]
fn a_run_with_unavailable_counter_includes_counters_note_in_growth_error() {
    let dir = tempfile::tempdir().unwrap();
    let table_cells = cell("plain", "", "");
    let program = stand_in("1.0000");
    let make_side = |name: &'static str, folder: &Path| {
        fs::create_dir_all(folder).unwrap();
        let head = "sizes = [8, 64, 512]\ncounts = [100, 300]\n\
                    [program.engine]\npackage = \"p\"\nbench = \"b\"\ncounted = \"decisions\"\n\
                    allocations = \"allocations_per_decision\"\nnanos = \"ns_per_decision\"\n";
        fs::write(folder.join("cells.toml"), format!("{head}{table_cells}")).unwrap();
        fs::write(folder.join("engine"), &program).unwrap();
        fs::set_permissions(folder.join("engine"), Permissions::from_mode(0o755)).unwrap();
        Side::open(name, folder).unwrap()
    };
    let base = make_side("base", &dir.path().join("base"));
    let head = make_side("pr", &dir.path().join("head"));
    let gates = report::gates_of(None).unwrap();
    let bars = Bars::default();
    let no_counts = |_: &Count, _: &Path| -> Result<(Executed, f64)> { bail!("must not measure") };
    let rule = dir.path().join("rule.toml");
    fs::write(
        &rule,
        "[[growth]]\ncell = \"plain\"\nmetric = \"user_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n",
    )
    .unwrap();
    let loaded = Growth::load_for_run(Some(&rule), &head.table).unwrap();

    for (note, expected) in [
        ("perf is not installed", "perf is not installed"),
        (
            "instructions not counted, by request",
            "instructions not counted, by request",
        ),
        ("", "no counter available"),
    ] {
        let out = dir.path().join(format!("out-{}", expected.len()));
        let asked = Settings {
            repeats: 1,
            counters: None,
            counters_note: note.to_string(),
            ..settings(&out, base.clone(), head.clone())
        };
        let err = format!(
            "{:#}",
            run_cells_with(&asked, &gates, &bars, &loaded, &no_counts).unwrap_err()
        );
        assert!(
            err.contains("user_instructions_per_decision")
                && err.contains(expected)
                && !err.contains("(none)"),
            "note={note:?} -> {err:?}"
        );
        assert!(!out.exists());
    }
}
