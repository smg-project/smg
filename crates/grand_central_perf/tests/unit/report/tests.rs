use std::fs;

use gateway_perf::cells::SideResults;

use super::*;
use crate::table::Table;

fn side(ids: &[(&str, &[f64])]) -> SideResults {
    let repeats = ids
        .iter()
        .map(|(_, values)| values.len())
        .max()
        .unwrap_or(0);
    let run = |repeat: usize| {
        let of = |(id, values): &(&str, &[f64])| Some((id.to_string(), *values.get(repeat)?));
        ids.iter().filter_map(of).collect()
    };
    SideResults {
        runs: (0..repeats).map(run).collect(),
        ..SideResults::default()
    }
}

pub(crate) fn results(base: &[(&str, &[f64])], head: &[(&str, &[f64])]) -> Results {
    Results {
        base: side(base),
        pr: side(head),
        repeats: 3,
        note: "a setup".to_string(),
        unit: Some(String::new()),
        ..Results::default()
    }
}

#[test]
fn an_id_is_a_cell_a_pool_size_and_a_metric() {
    assert_eq!(
        parts("turn-fifo/512/ns_added_per_decision"),
        Some(("turn-fifo", 512, "ns_added_per_decision"))
    );
    assert_eq!(parts("turn-fifo/many/ns_per_decision"), None);
    assert_eq!(parts("turn-fifo/512"), None);
}

#[test]
fn a_numbers_table_is_a_metric_with_a_row_a_cell_and_a_column_a_size() {
    let results = results(
        &[
            (
                "plain/8/user_instructions_per_decision",
                &[3000.0, 3000.0, 3003.0],
            ),
            (
                "plain/64/user_instructions_per_decision",
                &[3010.0, 3010.0, 3010.0],
            ),
            (
                "plain/512/user_instructions_per_decision",
                &[3100.0, 3100.0, 3100.0],
            ),
            (
                "level/8/user_instructions_per_decision",
                &[3000.0, 3000.0, 3000.0],
            ),
            ("plain/8/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
            ("gone/8/allocation_calls_per_decision", &[3.0, 3.0, 3.0]),
            ("turn/8/allocation_calls_per_decision", &[0.0, 0.0, 0.0]),
        ],
        &[
            (
                "plain/8/user_instructions_per_decision",
                &[2700.0, 2700.0, 2700.0],
            ),
            (
                "plain/64/user_instructions_per_decision",
                &[3010.0, 3010.0, 3010.0],
            ),
            (
                "plain/512/user_instructions_per_decision",
                &[3131.0, 3131.0, 3131.0],
            ),
            (
                "level/8/user_instructions_per_decision",
                &[2999.9999, 2999.9999, 2999.9999],
            ),
            ("plain/8/allocation_calls_per_decision", &[2.0, 2.0, 2.0]),
            ("admitted/8/allocation_calls_per_decision", &[4.0, 4.0, 4.0]),
            (
                "turn/8/allocation_calls_per_decision",
                &[-0.00005, -0.00005, -0.00005],
            ),
            ("clock/8/turned_per_s", &[81000.0, 82000.0, 83000.0]),
        ],
    );
    let text = numbers(&results, &["plain", "admitted"]);
    let wanted = [
        "## Numbers",
        "**user instructions per decision** (before -> after)",
        "| cell | 8 workers | 64 workers | 512 workers |",
        "| plain | 3,000.0 -> 2,700.0 (-10.0 %) | 3,010.0 -> 3,010.0 (+0.0 %) | 3,100.0 -> 3,131.0 (+1.0 %) |",
        // A change under the table's decimals prints as none, with no minus sign.
        "| level | 3,000.0 -> 3,000.0 (+0.0 %) | - | - |",
        "| turn | 0.000 -> 0.000 (+0.000) |",
        "Largest spread of one side's repeats in this table: 0.10 %.",
        "| plain | 1.000 -> 2.000 (+1.000) |\n| admitted | 4.000 (new) |\n| gone | 3.000 -> - |",
        "**turned_per_s** (before -> after)",
        "| clock | 82,000.0 (new) |",
        "Setup: a setup.",
    ];
    for line in wanted {
        assert!(text.contains(line), "no {line:?} in:\n{text}");
    }
    let instructions = text.find("user instructions per decision").unwrap();
    assert!(instructions < text.find("allocation calls per decision").unwrap());
}

#[test]
fn the_harness_own_gate_fails_a_separated_change_of_a_count_and_a_count_that_is_gone() {
    let results = results(
        &[
            (
                "plain/64/user_instructions_per_decision",
                &[3000.0, 3001.0, 3002.0],
            ),
            ("plain/64/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
            ("plain/64/ns_per_decision", &[400.0, 410.0, 420.0]),
            (
                "admitted/64/user_instructions_added_per_decision",
                &[500.0, 500.0, 500.0],
            ),
            ("plain/64/rss_anon_peak_mb", &[5.0, 5.0, 5.0]),
            ("retired/64/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
            ("retired/64/ns_per_decision", &[400.0, 410.0, 420.0]),
        ],
        &[
            (
                "plain/64/user_instructions_per_decision",
                &[3061.0, 3062.0, 3063.0],
            ),
            ("plain/64/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
            ("plain/64/ns_per_decision", &[800.0, 810.0, 820.0]),
            (
                "admitted/64/user_instructions_added_per_decision",
                &[900.0, 900.0, 900.0],
            ),
            ("plain/64/rss_anon_peak_mb", &[5.2, 5.2, 5.2]),
        ],
    );
    let (page, code) = gate_page(&results, None).unwrap();
    assert_eq!(code, 1);
    let verdict = |id: &str| {
        let row = page.lines().find(|line| line.contains(id)).unwrap();
        row.rsplit('|').nth(1).unwrap().trim().to_string()
    };
    assert_eq!(
        verdict("plain/64/user_instructions_per_decision"),
        "FAIL regression"
    );
    assert_eq!(verdict("plain/64/allocation_calls_per_decision"), "ok");
    assert_eq!(verdict("plain/64/rss_anon_peak_mb"), "ok");
    assert_eq!(verdict("plain/64/ns_per_decision"), "report only");
    assert_eq!(
        verdict("admitted/64/user_instructions_added_per_decision"),
        "report only"
    );
    assert_eq!(
        verdict("retired/64/allocation_calls_per_decision"),
        "FAIL missing"
    );
    assert_eq!(
        verdict("retired/64/ns_per_decision"),
        "missing (report only)"
    );
}

#[test]
fn a_gate_file_gives_a_runs_repeats_and_chooses_no_cells() {
    assert_eq!(gates_of(None).unwrap().repeats, 3);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("gates.toml");
    let gate = "[[gate]]\npattern = \"/ns_per_decision$\"\nthreshold = 0.5\n";
    fs::write(&file, format!("repeats = 5\n{gate}")).unwrap();
    let gates = gates_of(Some(&file)).unwrap();
    assert_eq!((gates.repeats, gates.gates.len()), (5, 1));
    for word in ["filter = \"plain\"", "bench_args = [\"--quick\"]"] {
        fs::write(&file, format!("{word}\n{gate}")).unwrap();
        let error = format!("{:#}", gates_of(Some(&file)).unwrap_err());
        assert!(error.contains("are not read here"), "{error}");
    }
}

#[test]
fn a_runs_code_is_the_worse_of_the_gates_and_the_bars() {
    let calls: (&str, &[f64]) = (
        "admitted/64/allocation_calls_per_decision",
        &[1.0, 1.0, 1.0],
    );
    let slow = results(
        &[
            calls,
            ("admitted/64/ns_added_per_decision", &[400.0, 410.0, 420.0]),
        ],
        &[
            calls,
            (
                "admitted/64/ns_added_per_decision",
                &[1400.0, 1410.0, 1420.0],
            ),
        ],
    );
    let turned = ["admitted".to_string()];
    let failing = FailingMetrics::new(vec!["allocation_calls_per_decision".to_string()]);
    let pages = pages(&slow, &["admitted"], &turned, None, None, None, &failing).unwrap();
    assert_eq!(pages.code, 1);
    assert!(pages.gate.contains("### Benchmark gate: PASS"));
    assert!(pages.bars.contains("### Speed bar: FAIL"));
    // A missed bar fails the run whatever `--fail-on` names, and the failures page says so.
    let failures = &pages.failures;
    let missed = "A speed bar is missed, which fails the run too: the speed bar's table names it.";
    assert!(failures.contains(missed), "{failures}");
    assert!(pages
        .numbers
        .contains("| admitted | 410.0 -> 1,410.0 (+243.9 %) |"));
    let said = "Ran by a different line or program on the two sides: admitted.";
    assert!(pages.numbers.contains(said) && pages.gate.contains(said));
    assert!(!pages.bars.contains(said));
    let level = results(
        &[("admitted/64/ns_added_per_decision", &[400.0, 410.0, 420.0])],
        &[("admitted/64/ns_added_per_decision", &[400.0, 410.0, 420.0])],
    );
    let pages = super::pages(
        &level,
        &[],
        &[],
        None,
        None,
        None,
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(pages.code, 0);
    assert!(!pages.numbers.contains("different line"));
    assert!(!pages.failures.contains("speed bar"), "{}", pages.failures);
}

#[test]
fn the_summary_puts_the_rows_over_a_gate_first_and_folds_the_rest() {
    let results = results(
        &[
            (
                "plain/8/valgrind_instructions_per_decision",
                &[3000.0, 3000.0, 3000.0],
            ),
            ("plain/8/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
            ("plain/8/rss_anon_peak_mb", &[5.0, 5.0, 5.0]),
            (
                "admitted/8/valgrind_instructions_per_decision",
                &[9000.0, 9000.0, 9000.0],
            ),
            (
                "admitted/64/valgrind_instructions_per_decision",
                &[9100.0, 9100.0, 9100.0],
            ),
            (
                "admitted/64/allocation_calls_per_decision",
                &[4.0, 4.0, 4.0],
            ),
            ("admitted/64/ns_per_decision", &[900.0, 900.0, 900.0]),
        ],
        &[
            (
                "plain/8/valgrind_instructions_per_decision",
                &[3001.0, 3001.0, 3001.0],
            ),
            ("plain/8/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
            ("plain/8/rss_anon_peak_mb", &[5.1, 5.0, 5.2]),
            (
                "admitted/8/valgrind_instructions_per_decision",
                &[8000.0, 8000.0, 8000.0],
            ),
            (
                "admitted/64/valgrind_instructions_per_decision",
                &[9500.0, 9500.0, 9500.0],
            ),
            (
                "admitted/64/allocation_calls_per_decision",
                &[5.0, 5.0, 5.0],
            ),
            ("admitted/64/ns_per_decision", &[9000.0, 9000.0, 9000.0]),
        ],
    );
    let rows = verdicts(&results, None).unwrap();
    let page = summary(&["plain", "admitted"], &rows);
    let lines: Vec<&str> = page.lines().collect();
    assert_eq!(
        lines[0], "### Grand Central perf: 1 of 3 over their gate",
        "{page}"
    );
    let head = "| cell | workers | instructions / decision (valgrind), gate 1 % | allocation calls / decision, gate 1 % | anonymous memory, MB, gate 35 % |";
    assert!(page.contains(head), "{page}");
    assert!(!page.contains("perf stat"), "{page}");
    let over = "| **admitted** | 64 | 9,100.0 -> 9,500.0 (+4.4 %) **over its gate** | 4.000 -> 5.000 (+1.000) **over its gate** | - |";
    let better = "| admitted | 8 | 9,000.0 -> 8,000.0 (-11.1 %) (better) | - | - |";
    let within = "| plain | 8 | 3,000.0 -> 3,001.0 (+0.0 %) | 1.000 -> 1.000 (+0.000) | 5.00 -> 5.10 (+2.0 %) |";
    let at = |line: &str| {
        page.find(line)
            .unwrap_or_else(|| panic!("no {line:?} in:\n{page}"))
    };
    let folded = at("<details><summary>1 within every gate</summary>");
    assert!(at(over) < at(better) && at(better) < folded && folded < at(within));
}

#[test]
fn a_summary_with_every_row_within_its_gates_has_only_the_folded_table() {
    let level = results(
        &[("plain/8/allocation_calls_per_decision", &[1.0, 1.0, 1.0])],
        &[("plain/8/allocation_calls_per_decision", &[1.0, 1.0, 1.0])],
    );
    let pages = pages(
        &level,
        &["plain"],
        &[],
        None,
        None,
        None,
        &FailingMetrics::default(),
    )
    .unwrap();
    assert!(pages
        .summary
        .starts_with("### Grand Central perf: 0 of 1 over their gate"));
    assert_eq!(pages.summary.matches("| cell | workers |").count(), 1);
    assert!(pages
        .summary
        .contains("<details><summary>1 within every gate</summary>"));
    assert!(pages.summary.contains("Setup: a setup."));
}

#[test]
fn a_row_over_a_gated_metric_beyond_the_first_columns_stands_over_its_gate() {
    let results = results(
        &[(
            "turn/8/allocation_calls_added_per_decision",
            &[1.0, 1.0, 1.0],
        )],
        &[(
            "turn/8/allocation_calls_added_per_decision",
            &[2.0, 2.0, 2.0],
        )],
    );
    let dir = tempfile::tempdir().unwrap();
    let gates = dir.path().join("gates.toml");
    let more = "[[gate]]\npattern = \"/allocation_calls_added_per_decision$\"\nthreshold = 0.01\n";
    fs::write(&gates, format!("{GATES}\n{more}")).unwrap();
    let rows = verdicts(&results, Some(&gates)).unwrap();
    let page = summary(&["turn"], &rows);
    assert!(
        page.starts_with("### Grand Central perf: 1 of 1 over their gate"),
        "{page}"
    );
    let heading = "| allocation calls a part adds to its control's decision, gate 1 % |";
    assert!(page.contains(heading), "{page}");
    assert!(page.contains("| **turn** | 8 | 1.000 -> 2.000 (+1.000) **over its gate** |"));
}

#[test]
fn the_gate_page_names_the_metrics_of_fewer_runs_than_the_repeats() {
    let results = results(
        &[
            ("plain/8/valgrind_instructions_per_decision", &[3000.0]),
            ("plain/8/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
        ],
        &[
            ("plain/8/valgrind_instructions_per_decision", &[3000.0]),
            ("plain/8/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
        ],
    );
    let pages = pages(
        &results,
        &["plain"],
        &[],
        None,
        None,
        None,
        &FailingMetrics::default(),
    )
    .unwrap();
    let said = "Fewer runs a side than the 3 repeats: valgrind_instructions_per_decision 1.";
    assert!(pages.gate.contains(said), "{}", pages.gate);
}

#[test]
fn a_column_whose_rows_differ_in_threshold_names_each_beside_its_entry() {
    let ids: &[(&str, &[f64])] = &[
        ("plain/8/ns_per_decision", &[100.0, 100.0, 100.0]),
        ("turn/8/ns_per_decision", &[100.0, 100.0, 100.0]),
    ];
    let results = results(ids, ids);
    let dir = tempfile::tempdir().unwrap();
    let gates = dir.path().join("gates.toml");
    let more = "[[gate]]\npattern = \"^plain/.*/ns_per_decision$\"\nthreshold = 0.01\n\
                [[gate]]\npattern = \"^turn/.*/ns_per_decision$\"\nthreshold = 0.1\n";
    fs::write(&gates, format!("{GATES}\n{more}")).unwrap();
    let rows = verdicts(&results, Some(&gates)).unwrap();
    let page = summary(&["plain", "turn"], &rows);
    assert!(
        page.contains(
            "| cell | workers | nanoseconds per decision (a time: it follows the machine's load) |"
        ),
        "{page}"
    );
    assert!(
        page.contains("| plain | 8 | 100.0 -> 100.0 (+0.0 %), gate 1 % |"),
        "{page}"
    );
    assert!(
        page.contains("| turn | 8 | 100.0 -> 100.0 (+0.0 %), gate 10 % |"),
        "{page}"
    );
}

#[test]
fn a_run_fails_on_the_gates_of_the_metrics_it_names_alone() {
    let base: &[(&str, &[f64])] = &[
        (
            "plain/64/allocation_calls_per_decision",
            &[0.010, 0.010, 0.010],
        ),
        ("plain/64/valgrind_instructions_per_decision", &[3000.0]),
        ("plain/64/rss_anon_peak_mb", &[5.0, 5.0, 5.0]),
        ("plain/64/ns_per_decision", &[400.0, 410.0, 420.0]),
    ];
    let head = |calls: &'static [f64]| -> [(&'static str, &'static [f64]); 4] {
        [
            ("plain/64/allocation_calls_per_decision", calls),
            ("plain/64/valgrind_instructions_per_decision", &[3300.0]),
            ("plain/64/rss_anon_peak_mb", &[8.0, 8.0, 8.0]),
            ("plain/64/ns_per_decision", &[4000.0, 4000.0, 4000.0]),
        ]
    };
    let judged = |calls: &'static [f64], failing: &FailingMetrics| {
        let results = results(base, &head(calls));
        pages(&results, &["plain"], &[], None, None, None, failing).unwrap()
    };
    let calls = FailingMetrics::new(vec!["allocation_calls_per_decision".to_string()]);

    // A thousandth of a call is the figure's step: the page shows it.
    let more_calls = judged(&[0.011, 0.011, 0.011], &calls);
    assert_eq!(more_calls.code, 1);
    let failures = &more_calls.failures;
    assert!(
        failures.starts_with("### Grand Central perf: 1 over a gate that fails the run"),
        "{failures}"
    );
    let named = "- `plain/64/allocation_calls_per_decision`: 0.010 -> 0.011 (+0.001), gate 1 % **over its gate**";
    assert!(failures.contains(named), "{failures}");
    assert!(
        !failures.contains("valgrind") && !failures.contains("rss"),
        "{failures}"
    );

    let level_calls = judged(&[0.010, 0.010, 0.010], &calls);
    assert_eq!(level_calls.code, 0);
    assert!(level_calls
        .failures
        .starts_with("### Grand Central perf: 0 over a gate that fails the run"));
    let gate = &level_calls.gate;
    assert!(gate.contains("### Benchmark gate: FAIL"), "{gate}");
    let said = "Of the gates, only those of allocation_calls_per_decision fail the run; the verdicts of the others are reported.";
    assert!(gate.contains(said) && level_calls.failures.contains(said));

    let every = judged(&[0.010, 0.010, 0.010], &FailingMetrics::default());
    assert_eq!(every.code, 1);
    assert!(every
        .failures
        .starts_with("### Grand Central perf: 2 over a gate that fails the run"));
    assert!(every.failures.contains("`plain/64/rss_anon_peak_mb`"));
    assert!(!every.failures.contains("`plain/64/ns_per_decision`"));
}

#[test]
fn a_run_refuses_to_fail_on_a_metric_no_gate_judges_in_it() {
    let results = results(
        &[
            ("plain/64/allocation_calls_per_decision", &[1.0, 1.0, 1.0]),
            ("plain/64/valgrind_instructions_per_decision", &[3000.0]),
            ("plain/64/ns_per_decision", &[400.0, 410.0, 420.0]),
        ],
        &[
            ("plain/64/allocation_calls_per_decision", &[2.0, 2.0, 2.0]),
            ("plain/64/valgrind_instructions_per_decision", &[6000.0]),
            ("plain/64/ns_per_decision", &[800.0, 800.0, 800.0]),
            ("plain/64/rss_anon_peak_mb", &[9.0, 9.0, 9.0]),
        ],
    );
    for metric in [
        "ns_per_decision",
        "user_instructions_per_decision",
        "rss_anon_peak_mb",
    ] {
        let named = vec![
            "allocation_calls_per_decision".to_string(),
            metric.to_string(),
        ];
        let Err(error) = pages(
            &results,
            &["plain"],
            &[],
            None,
            None,
            None,
            &FailingMetrics::new(named),
        ) else {
            panic!("a run that fails on {metric} gave a verdict");
        };
        assert!(format!("{error:#}").contains(metric), "{error:#}");
    }
}

#[test]
fn a_result_line_is_a_head_ids_middle_and_spread_rounded_as_its_table_rounds() {
    let run = results(
        &[("plain/64/allocation_calls_per_decision", &[9.0])],
        &[
            ("plain/64/allocation_calls_per_decision", &[2.0, 2.5, 2.25]),
            ("plain/64/rss_anon_peak_mb", &[1.0, 1.125, 1.25]),
            ("plain/512/ns_per_decision", &[40.0]),
        ],
    );
    assert_eq!(
        result_lines(&run, &Scaling::of(&run)),
        "RESULT metric=gc_perf.plain.512.ns_per_decision value=40.0 unit=ns\n\
         RESULT metric=gc_perf.plain.64.allocation_calls_per_decision value=2.250 unit=count spread=0.500\n\
         RESULT metric=gc_perf.plain.64.rss_anon_peak_mb value=1.13 unit=MB spread=0.25\n"
    );
    assert!(numbers(&run, &[]).contains("| plain | 1.13 (new) |"));
}

#[test]
fn the_pages_print_the_result_lines_first_and_end_on_the_failures() {
    let pages = Pages {
        summary: "summary".to_string(),
        numbers: "numbers".to_string(),
        scaling: "scaling".to_string(),
        gate: "gate".to_string(),
        bars: "bars".to_string(),
        failures: "failures".to_string(),
        results: "results".to_string(),
        code: 0,
    };
    assert_eq!(
        pages.printed(),
        "results\nnumbers\nscaling\ngate\nbars\nsummary\nfailures"
    );
}

#[test]
fn valgrind_gate_excludes_unsteady_cells_and_fails_a_steady_two_percent_regression() {
    let dir = tempfile::tempdir().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let unsteady = [
        "eviction",
        "ticket",
        "scheduler-pass",
        "rate-limit-refused",
        "turn-fifo",
        "turn-first-fit",
        "turn-best-fit",
        "turn-smallest-first",
        "turn-tenant-fair",
    ];
    let mut base_ids: Vec<(String, Vec<f64>)> = Vec::new();
    let mut head_ids: Vec<(String, Vec<f64>)> = Vec::new();
    for cell in unsteady {
        let id = format!("{cell}/64/valgrind_instructions_per_decision");
        base_ids.push((id.clone(), vec![10_000.0, 10_000.0]));
        head_ids.push((id, vec![12_000.0, 12_000.0]));
        let alloc = format!("{cell}/64/allocation_calls_per_decision");
        base_ids.push((alloc.clone(), vec![2.0, 2.0, 2.0]));
        head_ids.push((alloc, vec![2.0, 2.0, 2.0]));
    }
    for cell in ["plain", "rate-limit", "rate-limit-kinds", "admitted"] {
        let id = format!("{cell}/64/valgrind_instructions_per_decision");
        base_ids.push((id.clone(), vec![3_000.0, 3_003.0]));
        head_ids.push((id, vec![3_001.0, 3_004.0]));
        let alloc = format!("{cell}/64/allocation_calls_per_decision");
        base_ids.push((alloc.clone(), vec![1.0, 1.0, 1.0]));
        head_ids.push((alloc, vec![1.0, 1.0, 1.0]));
    }
    fn to_refs(items: &[(String, Vec<f64>)]) -> Vec<(&str, &[f64])> {
        items
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect()
    }
    let failing = FailingMetrics::new(vec![
        "allocation_calls_per_decision".to_string(),
        "valgrind_instructions_per_decision".to_string(),
    ]);
    let identical = results(&to_refs(&base_ids), &to_refs(&head_ids));
    let out = pages(&identical, &[], &[], None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!(
        out.code, 0,
        "identical steady + unsteady jump must pass:\n{}",
        out.failures
    );
    for cell in unsteady {
        let id = format!("{cell}/64/valgrind_instructions_per_decision");
        let row = out.gate.lines().find(|line| line.contains(&id)).unwrap();
        assert!(row.ends_with("| report only |"), "{row}");
    }

    // A planted 2% regression on a steady cell across 2 separated repeats must fail.
    let replace = |target: &str, vals: Vec<f64>| -> Vec<(String, Vec<f64>)> {
        head_ids
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    if k == target { vals.clone() } else { v.clone() },
                )
            })
            .collect()
    };
    let regressed_head = replace(
        "plain/64/valgrind_instructions_per_decision",
        vec![3_062.0, 3_064.0],
    );
    let regressed = results(&to_refs(&base_ids), &to_refs(&regressed_head));
    let out = pages(&regressed, &[], &[], None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!(
        out.code, 1,
        "planted 2% regression must fail:\n{}",
        out.failures
    );
    assert!(
        out.failures
            .contains("- `plain/64/valgrind_instructions_per_decision`: 3,001.5 -> 3,063.0 (+2.0 %), gate 1 % **over its gate**"),
        "{}",
        out.failures
    );

    // Overlapping repeats with a +2% median shift stay suspect and do not fail.
    let overlap_head = replace(
        "plain/64/valgrind_instructions_per_decision",
        vec![3_002.0, 3_124.0],
    );
    let overlap = results(&to_refs(&base_ids), &to_refs(&overlap_head));
    let out = pages(&overlap, &[], &[], None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!(
        out.code, 0,
        "overlapping repeats must stay suspect:\n{}",
        out.failures
    );
    assert!(out.gate.contains("suspect (runs overlap)"), "{}", out.gate);

    // Unsteady cells stay gated under perf stat (`user_instructions_per_decision`).
    let perf_run = results(
        &[(
            "turn-fifo/64/user_instructions_per_decision",
            &[10_000.0, 10_000.0],
        )],
        &[(
            "turn-fifo/64/user_instructions_per_decision",
            &[10_200.0, 10_200.0],
        )],
    );
    let (_, code) = gate_page(&perf_run, None).unwrap();
    assert_eq!(code, 1);
}

#[test]
fn valgrind_gate_judges_both_text_cells_at_three_percent_for_eight_workers_and_one_percent_for_sixty_four(
) {
    for cell in ["cache-aware-text", "cache-aware-text-shared"] {
        let id8 = format!("{cell}/8/valgrind_instructions_per_decision");
        let pass_two = results(
            &[(&id8, &[10_000.0, 10_000.0])],
            &[(&id8, &[10_200.0, 10_200.0])],
        );
        let (page, code) = gate_page(&pass_two, None).unwrap();
        assert_eq!(code, 0, "{id8} at +2% must pass 3% gate:\n{page}");
        assert!(page.contains("| 3.0% |"), "{page}");

        let fail_four = results(
            &[(&id8, &[10_000.0, 10_000.0])],
            &[(&id8, &[10_400.0, 10_400.0])],
        );
        let (page, code) = gate_page(&fail_four, None).unwrap();
        assert_eq!(code, 1, "{id8} at +4% must fail 3% gate:\n{page}");
        assert!(page.contains("| 3.0% |"), "{page}");

        let id64 = format!("{cell}/64/valgrind_instructions_per_decision");
        let fail_two = results(
            &[(&id64, &[10_000.0, 10_000.0])],
            &[(&id64, &[10_200.0, 10_200.0])],
        );
        let (page, code) = gate_page(&fail_two, None).unwrap();
        assert_eq!(code, 1, "{id64} at +2% must fail 1% gate:\n{page}");
        assert!(page.contains("| 1.0% |"), "{page}");
    }
}

#[test]
fn growth_gate_fails_a_flat_cell_that_grows_past_1_02_from_64_to_512() {
    let dir = tempfile::tempdir().unwrap();
    let no_growth = dir.path().join("no-growth.toml");
    fs::write(&no_growth, "").unwrap();
    let same_sides = results(
        &[
            (
                "plain/64/valgrind_instructions_per_decision",
                &[3_000.0, 3_001.0],
            ),
            (
                "plain/512/valgrind_instructions_per_decision",
                &[3_120.0, 3_121.0],
            ),
            (
                "all-overloaded/64/valgrind_instructions_per_decision",
                &[30_000.0, 30_000.0],
            ),
            (
                "all-overloaded/512/valgrind_instructions_per_decision",
                &[195_000.0, 195_000.0],
            ),
            (
                "pair/64/valgrind_instructions_per_decision",
                &[3_890.0, 3_890.0],
            ),
            (
                "pair/512/valgrind_instructions_per_decision",
                &[5_915.0, 5_915.0],
            ),
        ],
        &[
            (
                "plain/64/valgrind_instructions_per_decision",
                &[3_000.0, 3_001.0],
            ),
            (
                "plain/512/valgrind_instructions_per_decision",
                &[3_120.0, 3_121.0],
            ),
            (
                "all-overloaded/64/valgrind_instructions_per_decision",
                &[30_000.0, 30_000.0],
            ),
            (
                "all-overloaded/512/valgrind_instructions_per_decision",
                &[195_000.0, 195_000.0],
            ),
            (
                "pair/64/valgrind_instructions_per_decision",
                &[3_890.0, 3_890.0],
            ),
            (
                "pair/512/valgrind_instructions_per_decision",
                &[5_915.0, 5_915.0],
            ),
        ],
    );
    let out = pages(
        &same_sides,
        &["plain", "all-overloaded", "pair"],
        &[],
        None,
        None,
        None,
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(
        out.code, 1,
        "512/64 flat ratio 1.04 must fail:\n{}",
        out.failures
    );
    assert!(
        out.failures
            .starts_with("### Grand Central perf: 1 over a gate that fails the run\n"),
        "{}",
        out.failures
    );
    assert!(
        out.failures
            .contains("Growth gate (1 over bound; fails the run regardless of --fail-on):"),
        "{}",
        out.failures
    );
    assert!(
        out.failures.contains("- `plain` (flat, 512/64):"),
        "{}",
        out.failures
    );
    assert!(
        out.scaling.contains("### Growth gate: FAIL"),
        "{}",
        out.scaling
    );
    assert!(out.scaling.contains("allowed (#11332)"), "{}", out.scaling);

    let disabled = pages(
        &same_sides,
        &["plain"],
        &[],
        None,
        None,
        Some(&no_growth),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(disabled.code, 0);
    assert!(!disabled.scaling.contains("### Growth gate:"));
}

#[test]
fn valgrind_gate_pins_exact_nine_unsteady_cells_against_table() {
    let (gates, table) = (gates_of(None).unwrap(), Table::current().unwrap());
    let mut excluded: Vec<&str> = table
        .cells
        .iter()
        .filter(|cell| {
            let id = format!("{}/64/valgrind_instructions_per_decision", cell.name);
            gates.threshold_for(&id).unwrap().is_none()
        })
        .map(|cell| cell.name.as_str())
        .collect();
    excluded.sort_unstable();
    assert_eq!(
        excluded,
        [
            "eviction",
            "rate-limit-refused",
            "scheduler-pass",
            "ticket",
            "turn-best-fit",
            "turn-fifo",
            "turn-first-fit",
            "turn-smallest-first",
            "turn-tenant-fair",
        ]
    );
    // A future steady cell with a `turn-` prefix must stay gated.
    assert!(gates
        .threshold_for("turn-steady/64/valgrind_instructions_per_decision")
        .unwrap()
        .is_some());
}

#[test]
fn growth_only_failure_counts_in_failures_header_and_names_pool_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let run = results(
        &[
            (
                "plain/64/valgrind_instructions_per_decision",
                &[3_000.0, 3_000.0],
            ),
            (
                "plain/512/valgrind_instructions_per_decision",
                &[3_120.0, 3_120.0],
            ),
        ],
        &[
            (
                "plain/64/valgrind_instructions_per_decision",
                &[3_000.0, 3_000.0],
            ),
            (
                "plain/512/valgrind_instructions_per_decision",
                &[3_120.0, 3_120.0],
            ),
        ],
    );
    let failing = FailingMetrics::new(vec!["valgrind_instructions_per_decision".to_string()]);
    let out = pages(&run, &["plain"], &[], None, Some(&no_bars), None, &failing).unwrap();
    assert_eq!(out.code, 1);
    assert!(
        out.failures
            .starts_with("### Grand Central perf: 1 over a gate that fails the run\n"),
        "{}",
        out.failures
    );
    assert!(
        out.failures
            .contains("- `plain` (flat, 512/64): 64 workers 3,000.0, 512 workers 3,120.0, ratio 1.0400 over bound 1.02"),
        "{}",
        out.failures
    );
    assert!(
        out.failures.contains("regardless of --fail-on"),
        "{}",
        out.failures
    );
}

#[test]
fn fewer_runs_reports_each_side_separately_when_counts_are_asymmetric() {
    let make_row = |id: &str, base: &[f64], pr: &[f64]| Row {
        bench_id: id.to_string(),
        base: base.to_vec(),
        pr: pr.to_vec(),
        gate: None,
        verdict: "report only".to_string(),
    };
    let mut two = results(&[], &[]);
    two.repeats = 2;
    let asym_two = fewer_runs(
        &two,
        &[make_row(
            "plain/64/valgrind_instructions_per_decision",
            &[1_000.0],
            &[1_005.0, 1_020.0],
        )],
    );
    assert!(
        asym_two.contains(
            "Fewer runs a side than the 2 repeats: valgrind_instructions_per_decision (base 1, head 2)."
        ),
        "{asym_two:?}"
    );

    let three = results(&[], &[]);
    let asym_three = fewer_runs(
        &three,
        &[
            make_row(
                "plain/8/valgrind_instructions_per_decision",
                &[1_000.0],
                &[1_000.0],
            ),
            make_row(
                "plain/64/valgrind_instructions_per_decision",
                &[1_000.0],
                &[1_005.0, 1_020.0],
            ),
        ],
    );
    assert!(
        asym_three.contains(
            "Fewer runs a side than the 3 repeats: valgrind_instructions_per_decision (base 1, head 1-2)."
        ),
        "{asym_three:?}"
    );

    let mixed_sym = fewer_runs(
        &three,
        &[
            make_row(
                "plain/8/valgrind_instructions_per_decision",
                &[1_000.0],
                &[1_000.0],
            ),
            make_row(
                "plain/64/valgrind_instructions_per_decision",
                &[1_000.0, 1_001.0],
                &[1_000.0, 1_001.0],
            ),
        ],
    );
    assert!(
        mixed_sym.contains(
            "Fewer runs a side than the 3 repeats: valgrind_instructions_per_decision 1-2."
        ),
        "{mixed_sym:?}"
    );
}

#[test]
fn sparse_non_instruction_metrics_stay_unpaired_while_instructions_stay_paired() {
    let mut run = results(
        &[
            ("plain/64/rss_anon_kb_per_10k_decisions", &[100.0]),
            ("plain/64/valgrind_instructions_per_decision", &[1_000.0]),
            ("plain/512/valgrind_instructions_per_decision", &[1_040.0]),
        ],
        &[
            ("plain/64/rss_anon_kb_per_10k_decisions", &[120.0, 100.0]),
            (
                "plain/64/valgrind_instructions_per_decision",
                &[1_005.0, 1_020.0],
            ),
            (
                "plain/512/valgrind_instructions_per_decision",
                &[1_040.0, 1_040.0],
            ),
        ],
    );
    run.repeats = 2;
    let gates = gate::parse_gates(
        "[[gate]]\npattern = \"/rss_anon_kb_per_10k_decisions$\"\nthreshold = 0.01\n\
         [[gate]]\npattern = \"/valgrind_instructions_per_decision$\"\nthreshold = 0.01\n",
    )
    .unwrap();
    let growth = Growth::builtin().unwrap();
    let out = pages_with(
        &run,
        &["plain"],
        &[],
        &gates,
        &Bars::default(),
        &growth,
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(
        out.code, 0,
        "failures:\n{}\ngate:\n{}",
        out.failures, out.gate
    );
    assert!(
        out.gate.contains("plain/64/rss_anon_kb_per_10k_decisions") && out.gate.contains("suspect"),
        "{}",
        out.gate
    );
    assert!(
        out.gate
            .contains("rss_anon_kb_per_10k_decisions (base 1, head 2)"),
        "{}",
        out.gate
    );
    assert!(
        out.gate.contains("valgrind_instructions_per_decision 1"),
        "{}",
        out.gate
    );
}

#[test]
fn report_refuses_an_explicit_growth_bound_for_an_unknown_cell() {
    let dir = tempfile::tempdir().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    let bad_growth = dir.path().join("bad-growth.toml");
    let good_growth = dir.path().join("good-growth.toml");
    let custom_growth = dir.path().join("custom-growth.toml");
    fs::write(&no_bars, "").unwrap();
    fs::write(
        &bad_growth,
        "[[bound]]\ncell = \"cache-aware-hled\"\nunder = 1.12\n",
    )
    .unwrap();
    fs::write(
        &good_growth,
        "[[bound]]\ncell = \"cache-aware-held\"\nunder = 1.12\n",
    )
    .unwrap();
    fs::write(
        &custom_growth,
        "[[bound]]\ncell = \"custom-cell\"\nunder = 1.12\n",
    )
    .unwrap();
    let over = results(
        &[],
        &[
            (
                "cache-aware-held/64/valgrind_instructions_per_decision",
                &[33_842.0],
            ),
            (
                "cache-aware-held/512/valgrind_instructions_per_decision",
                &[38_918.3],
            ),
        ],
    );
    let err = match pages(
        &over,
        &["cache-aware-held"],
        &[],
        None,
        Some(&no_bars),
        Some(&bad_growth),
        &FailingMetrics::default(),
    ) {
        Ok(out) => panic!(
            "misspelled bound must fail, got code {}:\n{}",
            out.code, out.scaling
        ),
        Err(err) => format!("{err:#}"),
    };
    assert!(
        err.contains("cache-aware-hled") && err.contains("bound"),
        "{err}"
    );

    let failed = pages(
        &over,
        &["cache-aware-held"],
        &[],
        None,
        Some(&no_bars),
        Some(&good_growth),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(failed.code, 1);

    let subset = results(
        &[],
        &[
            ("plain/64/valgrind_instructions_per_decision", &[3_000.0]),
            ("plain/512/valgrind_instructions_per_decision", &[3_000.0]),
        ],
    );
    let ok = pages(
        &subset,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&good_growth),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(ok.code, 0);

    let custom = results(
        &[],
        &[
            (
                "custom-cell/64/valgrind_instructions_per_decision",
                &[1_000.0],
            ),
            (
                "custom-cell/512/valgrind_instructions_per_decision",
                &[1_100.0],
            ),
        ],
    );
    let custom_ok = pages(
        &custom,
        &[],
        &[],
        None,
        Some(&no_bars),
        Some(&custom_growth),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(custom_ok.code, 0);
}

#[test]
fn report_preserves_legacy_full_pass_for_an_unselected_custom_cell() {
    let dir = tempfile::tempdir().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    let custom_full_pass = dir.path().join("custom-full-pass.toml");
    let custom_with_flat = dir.path().join("custom-with-flat.toml");
    let good_full_pass = dir.path().join("good-full-pass.toml");
    fs::write(&no_bars, "").unwrap();
    fs::write(
        &custom_full_pass,
        "per_candidate_under = 1.02\nfull_pass = [\"custom-cell\"]\n",
    )
    .unwrap();
    fs::write(
        &custom_with_flat,
        "flat_under = 1.02\nper_candidate_under = 1.02\nfull_pass = [\"custom-cell\"]\n",
    )
    .unwrap();
    fs::write(
        &good_full_pass,
        "per_candidate_under = 1.02\nfull_pass = [\"admitted\"]\n",
    )
    .unwrap();

    let plain_over = results(
        &[],
        &[
            ("plain/64/valgrind_instructions_per_decision", &[1_000.0]),
            ("plain/512/valgrind_instructions_per_decision", &[1_200.0]),
        ],
    );
    let unselected_ok = pages(
        &plain_over,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&custom_full_pass),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(unselected_ok.code, 0);

    let flat_fails = pages(
        &plain_over,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&custom_with_flat),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(flat_fails.code, 1);

    let over = results(
        &[],
        &[
            ("admitted/64/valgrind_instructions_per_decision", &[1_000.0]),
            (
                "admitted/512/valgrind_instructions_per_decision",
                &[8_800.0],
            ),
        ],
    );
    let failed = pages(
        &over,
        &["admitted"],
        &[],
        None,
        Some(&no_bars),
        Some(&good_full_pass),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(failed.code, 1);

    let custom = results(
        &[],
        &[
            (
                "custom-cell/64/valgrind_instructions_per_decision",
                &[1_000.0],
            ),
            (
                "custom-cell/512/valgrind_instructions_per_decision",
                &[8_000.0],
            ),
        ],
    );
    let custom_ok = pages(
        &custom,
        &[],
        &[],
        None,
        Some(&no_bars),
        Some(&custom_full_pass),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(custom_ok.code, 0);
}

#[test]
fn growth_rule_512_over_8_fails_report_even_when_512_over_64_is_within() {
    let dir = tempfile::tempdir().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let mut run = results(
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
    run.base.binary = "base".to_string();
    run.pr.binary = "head".to_string();
    let out = pages(
        &run,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        None,
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(out.code, 1, "{}", out.failures);
    assert!(
        out.failures.contains(
            "- `plain` (flat, 512/8): 8 workers 2,300.0, 512 workers 2,400.0, ratio 1.0435 over bound 1.02 (valgrind_instructions_per_decision)"
        ),
        "{}",
        out.failures
    );
    assert!(
        out.scaling.contains("### Growth gate: FAIL"),
        "{}",
        out.scaling
    );
    assert!(
        out.scaling.contains(
            "| cell | sizes | kind | instructions at from | instructions at to | ratio | spread | bound | verdict |"
        ),
        "{}",
        out.scaling
    );
    assert!(
        out.scaling.contains(
            "| plain | 512/8 | flat | 2,300.0 | 2,400.0 | 1.0435 | - | <= 1.02 | FAIL over |"
        ),
        "{}",
        out.scaling
    );

    let bad_growth = dir.path().join("bad-growth.toml");
    fs::write(
        &bad_growth,
        "[[growth]]\ncell = \"unknown-cell\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n",
    )
    .unwrap();
    let err = format!(
        "{:#}",
        pages(
            &run,
            &["plain"],
            &[],
            None,
            Some(&no_bars),
            Some(&bad_growth),
            &FailingMetrics::default(),
        )
        .err()
        .unwrap()
    );
    assert!(
        err.contains("growth") && err.contains("unknown-cell"),
        "{err}"
    );
}

#[test]
fn report_diagnoses_missing_explicit_growth_pairs_and_distinguishes_filtered_checks() {
    let dir = tempfile::tempdir().unwrap();
    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let explicit_16 = dir.path().join("explicit-16.toml");
    fs::write(
        &explicit_16,
        "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 16\nto = 512\nunder = 1.02\n",
    )
    .unwrap();
    let other_cell = dir.path().join("other-cell.toml");
    fs::write(
        &other_cell,
        "[[growth]]\ncell = \"admitted\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 16\nto = 512\nunder = 1.02\n",
    )
    .unwrap();

    let valgrind_8_64_512 = results(
        &[],
        &[
            ("plain/8/valgrind_instructions_per_decision", &[2_300.0]),
            ("plain/64/valgrind_instructions_per_decision", &[2_310.0]),
            ("plain/512/valgrind_instructions_per_decision", &[2_320.0]),
        ],
    );
    let missing = pages(
        &valgrind_8_64_512,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&explicit_16),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(missing.code, 1, "{}", missing.scaling);
    assert!(
        missing.scaling.contains("### Growth gate: FAIL"),
        "{}",
        missing.scaling
    );
    assert!(
        missing.scaling.contains("Not judged:")
            && missing.scaling.contains("not run at 16 workers"),
        "{}",
        missing.scaling
    );
    assert!(
        missing.failures.contains("`plain` (512/16, valgrind_instructions_per_decision): not judged (not run at 16 workers)"),
        "{}",
        missing.failures
    );

    let filtered = pages(
        &valgrind_8_64_512,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        Some(&other_cell),
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(filtered.code, 0, "{}", filtered.failures);

    let perf_only = results(
        &[],
        &[
            ("plain/8/user_instructions_per_decision", &[2_300.0]),
            ("plain/64/user_instructions_per_decision", &[2_310.0]),
            ("plain/512/user_instructions_per_decision", &[2_320.0]),
        ],
    );
    let perf_out = pages(
        &perf_only,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        None,
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(perf_out.code, 0, "{}", perf_out.failures);
    assert!(
        perf_out.scaling.contains("Not judged:")
            && perf_out
                .scaling
                .contains("`plain` (512/8, valgrind_instructions_per_decision):"),
        "{}",
        perf_out.scaling
    );

    let broken_valgrind = results(
        &[],
        &[
            ("plain/8/valgrind_instructions_per_decision", &[0.0]),
            ("plain/64/valgrind_instructions_per_decision", &[2_310.0]),
            ("plain/512/valgrind_instructions_per_decision", &[2_320.0]),
        ],
    );
    let broken_out = pages(
        &broken_valgrind,
        &["plain"],
        &[],
        None,
        Some(&no_bars),
        None,
        &FailingMetrics::default(),
    )
    .unwrap();
    assert_eq!(broken_out.code, 1, "{}", broken_out.scaling);
    assert!(
        broken_out.scaling.contains("### Growth gate: FAIL"),
        "{}",
        broken_out.scaling
    );
    assert!(
        broken_out
            .failures
            .contains("`plain` (512/8, valgrind_instructions_per_decision):"),
        "{}",
        broken_out.failures
    );
}
