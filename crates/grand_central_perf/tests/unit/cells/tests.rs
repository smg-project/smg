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
    // 1,024 kB more for 40,000 more decisions.
    assert_eq!(values["rss_anon_kb_per_10k_decisions"], 256.0);
    assert_eq!(values.len(), 7);
}

/// Counted runs by lengths of their own, under valgrind: the instructions are their
/// difference over those lengths, under valgrind's id, and the calls stay the plain
/// runs'.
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
    // A long run whose memory was read beside a short one's that was not: its sets,
    // and no growth.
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
    // A run's word of four decimals gives the calls to a thousandth, and no finer.
    assert_eq!(calls(0.012, 0.012), 0.012);
    assert_eq!(calls(0.0100, 0.0104), 0.011);
    // Two calls in the short run print as 0.0001 a decision, and two in the long one
    // as 0.0000: the difference reads two calls fewer, which is the print's own step.
    assert_eq!(calls(0.0001, 0.0).to_string(), "0");
    // A part's difference is of the figures, not of their prints.
    let own = figures(&[("user_instructions_per_decision", 100.000_525)]);
    let control = figures(&[("user_instructions_per_decision", 100.000_475)]);
    let more = added(&own, &control);
    assert_eq!(more["user_instructions_added_per_decision"], 0.000_05);
    // Under a millionth there is nothing, and nothing has no sign.
    assert_eq!(kept(-1e-9).to_string(), "0");
}

/// A stand-in for a bench program: it says the run length it was asked, and `calls`
/// allocation calls a decision. It lives a tenth of a second, so that its memory is read.
fn stand_in(calls: &str) -> String {
    format!(
        "#!/bin/sh\ncount=0\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in --decisions) count=$2; shift ;; esac\n  shift\ndone\n\
         sleep 0.1\necho \"cell=stand_in decisions=$count allocations_per_decision={calls} ns_per_decision=100.0\"\n"
    )
}

/// A side's folder: its table of `cells` and its program.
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

/// A cell of the stand-in's table: `more` is the rest of its line, `keys` its other keys.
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
    // The base's tree runs `plain` by an older line and `turn` by lengths of its own,
    // and has a cell the head's dropped, read beside a control.
    let old = [
        cell("plain", " --old 1", ""),
        cell("turn", "", "control = \"plain\"\ncounts = [50, 150]"),
        cell("retired", "", "control = \"plain\""),
    ]
    .concat();
    // The head's tree has a cell more, and its program allocates more.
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
    // The run's gate file gates a figure beside a control too, as a file of a user's may.
    let gates = dir.path().join("gates.toml");
    let more = "[[gate]]\npattern = \"/allocation_calls_added_per_decision$\"\nthreshold = 0.01\n";
    fs::write(&gates, format!("{}\n{more}", report::GATES)).unwrap();
    let code = run_cells(&asked, Some(&gates), None, None).unwrap();
    // Three calls a decision against two, in every repeat: the gate's regression.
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
    // The base's tree has no such cell: it is new, and no failure.
    assert!(!results.base.runs[0].contains_key("fresh/4/ns_per_decision"));
    assert_eq!(
        results.pr.runs[1]["fresh/4/allocation_calls_per_decision"],
        3.0
    );
    // The head's tree dropped a cell: the base ran it, and the head has no figure of it.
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
    // Each side ran the cell by the line of its own table.
    assert_eq!(
        line_of("base", "plain"),
        "--workers 4 --decisions 300 --old 1"
    );
    assert_eq!(line_of("pr", "plain"), "--workers 4 --decisions 300");
    // Both sides ran `turn` by the head's two lengths, so their memory is of one run.
    assert_eq!(line_of("base", "turn"), "--workers 4 --decisions 300");
    assert_eq!(differing(&records), ["plain"]);
    // The head's cells stand first, in its table's order, then the cell the base ran alone.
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
    // The pages say which cell's two sides are two lines.
    let turned = "Ran by a different line or program on the two sides: plain.";
    assert!(numbers.contains(turned) && gate.contains(turned));
    let verdict = |id: &str| {
        let row = gate.lines().find(|line| line.starts_with(id));
        row.unwrap_or_else(|| panic!("no row {id} in:\n{gate}"))
    };
    assert!(verdict("| plain/4/allocation_calls_per").ends_with("| FAIL regression |"));
    assert!(verdict("| fresh/4/allocation_calls_per").ends_with("| new |"));
    // The dropped cell's figures are missing on the head, the one beside its control too.
    assert!(verdict("| retired/4/allocation_calls_per").ends_with("| FAIL missing |"));
    assert!(verdict("| retired/4/allocation_calls_added").ends_with("| FAIL missing |"));
    assert!(verdict("| turn/4/allocation_calls_added").ends_with("| ok |"));
    assert!(read("bars.md").contains("### Speed bar: PASS"));

    // The folder's two files give the run's pages and its code again, as `report` prints
    // them, under the run's own gate file.
    let (again, warned) =
        finished(&out, Some(&gates), None, None, &FailingMetrics::default()).unwrap();
    assert_eq!((again.code, warned), (1, 0));
    assert_eq!(again.numbers, numbers);
    assert_eq!(again.gate, gate);
    assert_eq!(again.bars, read("bars.md"));
    assert_eq!(again.failures, read("failures.md"));
    assert_eq!(again.scaling, read("scaling.md"));
    assert_eq!(again.results, read("results.txt"));

    // The folder holds a finished run: a second run does not write over it.
    let error = run_cells(&asked, None, None, None).unwrap_err();
    assert!(format!("{error:#}").contains("holds a finished run"));
}

/// A run that fails on allocation calls exits 1 on more calls, and 0 on a time over its gate.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn a_run_fails_on_a_count_over_its_gate_and_not_on_a_time() {
    let cells = cell("plain", "", "");
    let slower = stand_in("2.0000").replace("ns_per_decision=100.0", "ns_per_decision=900.0");
    let calls = FailingMetrics::new(vec!["allocation_calls_per_decision".to_string()]);
    // The time is gated too, so only the run's failing metrics keep a slower one from failing.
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
    // A folder with the table and no program.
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

    // A size outside the pools a cell's bench runs, by the table of either side.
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

    // A folder that another run holds: a second run stops at its first look into it.
    fs::create_dir_all(&out).unwrap();
    let held = lock(&out.join(LOCK_FILE), "the case holds the folder").unwrap();
    let error = refused(settings(&out, whole, head));
    assert!(error.contains("another run writes this folder"), "{error}");
    drop(held);
}

/// The commit lives in the build the side's folder names, not at the folder's top.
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
    // A cell states its own lengths where the table's do not fit it.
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
    // The head's cells in its order, then the cell the base ran alone.
    assert_eq!(
        order_of(&records),
        ["same", "moved", "turned", "new", "gone"]
    );
}

/// A control that the head's table drops from a cell it keeps is read on the base
/// still, in a run of that cell alone too: the cell's figure beside the control is then
/// missing on the head, and a gate of a user's on that id fails. A control that the
/// head's table adds is read on both sides, and the id has a figure on each.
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
        // The base read the cell beside its control, by the one table or the other.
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

/// A run of named cells reads what each of its cells is read beside, by either side's
/// table, and what that control is read beside in turn. So a control that the head's
/// table dropped comes with its own control: its figures beside that one stand on both
/// sides, and the bar that reads one of them finds it.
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
        // The control beside its own control: its calls and its time, on each side.
        for metric in ["allocation_calls", "ns"] {
            let id = format!("admitted/4/{metric}_added_per_decision");
            assert_eq!(runs[0].get(&id), Some(&0.0), "{side} {id}");
        }
        // The named cell beside the control that the head's table dropped: the base's.
        assert_eq!(runs[0].contains_key(DROPPED), side == "base", "{side}");
    }
    // The harness's own bar on the control's time reads a figure, and is kept.
    let bars = read("bars.md");
    let row = bars
        .lines()
        .find(|line| line.starts_with("| admitted/4/ns_added_per_decision |"));
    assert!(row.is_some_and(|row| row.ends_with("| within |")), "{bars}");
    assert!(bars.contains("### Speed bar: PASS"), "{bars}");
}

/// A control that the head's table put another in the place of is read by neither side:
/// both read the cell beside the head's. So a run of that cell leaves the old control
/// out, where the head's table dropped it too, and no id of it is missing on the head.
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
        // Each side read the cell beside the head's control.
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

/// Both sides run a cell by the lengths of one cell, the head's: a side's own cell never
/// decides them. `--counted-counts` stands in for the plain lengths where the cell states
/// none of its own.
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
    // (cell, --counts, --counted-counts) -> (plain, counted); the table's are [100, 300].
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

/// A base whose own cell states no lengths counts by the head cell's, and only in the
/// repeats `--counted-repeats` names.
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

/// The plain runs stop at their next cell once a counted run failed, and the run gives
/// back the counted run's error, not theirs.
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

/// A bar reads every repeat of the head, so a run that counts instructions in fewer
/// refuses a bar on them before its first process.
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

/// A bar judges only a cell the head runs, so a bar on a cell this run leaves out
/// refuses nothing.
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

/// A counted run beside the plain runs names its cell in its error, as one in its
/// cell's turn does.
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

/// A run refuses a bar only where the bar reads instructions of a cell the head runs,
/// counted in fewer repeats than the run's.
#[test]
fn a_bar_is_counted_short_only_on_instructions_of_a_cell_the_head_runs() {
    let bar = |cell: &str, metric: &str| Bar {
        cell: cell.to_string(),
        metric: metric.to_string(),
        under: 9000.0,
        note: String::new(),
    };
    let counted = "valgrind_instructions_per_decision";
    // (bar, cells the head runs, --counted-repeats, repeats, refused)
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
            // Steady +2% regression -> confirm plain at 64.
            ("plain/64/valgrind_instructions_per_decision", &[3_062.0]),
            // Steady within gate -> skip.
            ("admitted/64/valgrind_instructions_per_decision", &[7_005.0]),
            // Unsteady report-only +20% -> skip.
            (
                "turn-fifo/64/valgrind_instructions_per_decision",
                &[12_000.0],
            ),
            // Allocation-only regression -> skip instruction confirm.
            ("plain/64/allocation_calls_per_decision", &[2.0]),
            // Flat growth over 1.02 on ticket -> confirm ticket at 64 and 512.
            ("ticket/64/valgrind_instructions_per_decision", &[4_000.0]),
            ("ticket/512/valgrind_instructions_per_decision", &[4_200.0]),
            // Allowlisted offender -> skip.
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

    // Match repeat-2 records into pending Count tasks.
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
    // Only the calls fail this report: the memory gate and a warning follow real memory readings.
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

    // Case 1: repeat 1 regresses +2% on `plain`; repeat 2 overlaps base -> exit flips 1 -> 0.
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

    // Case 2: repeat 2 confirms a +2% regression on `admitted` (and its control on added gate).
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

    // Growth-only failure confirms `pr` at 64 and 512 alone and flips exit 1 -> 0 when r2 passes.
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

    // An error during confirmation still leaves pass-1 cells.json and results.json on disk.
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

    // A pass-1 warning skips confirmation even when a gate fails, and returns exit 2.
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
    // Pass 1: base (1000, 1040) vs head (1005, 1040) passes instruction gates (+0.5%, 0%)
    // and fails growth (1040/1005 = 1.0348 > 1.02). Head repeat 2 (1020, 1040) clears growth
    // (1040/1020 = 1.0196 <= 1.02) and must not create a +1.25% instruction regression against
    // the lone base repeat of 1000.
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

    // If publishing results.json fails after confirmation, cells.json must still hold
    // CONFIRM_PENDING so `finished()` exits with warnings rather than stale pass-1 data.
    let out_fail = dir.path().join("out-publish-fail");
    let asked_fail = Settings {
        out: out_fail.clone(),
        ..asked
    };
    let counting_fail = |count: &Count, _: &Path| -> Result<(Executed, f64)> {
        if count.name == "pr/plain/64/r2" {
            // Block publishing results.json (both in-place write and atomic rename).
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
            // Block publishing results.json on the initial snapshot after the startup lock check.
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

    // Reporting errors still preserve the raw pass-1 snapshot when confirm_counted is enabled.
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
    // Exact 1% increase (36,002,600 -> 36,362,626 over 12,000 extra decisions) stays ok on replay.
    assert_eq!(run_pair("exact-1pct", 36_362_626.0), (0, 0, 0));
    // One extra instruction over 1% fails both live and on replay.
    assert_eq!(run_pair("over-1-insn", 36_362_627.0), (1, 1, 0));
}
