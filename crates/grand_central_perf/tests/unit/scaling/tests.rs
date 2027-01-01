use super::*;
use crate::{report::tests::results, table::Table};

const SMALL: &str = "plain/64/valgrind_instructions_per_decision";
const LARGE: &str = "plain/512/valgrind_instructions_per_decision";

#[test]
fn a_cells_ratio_is_the_middle_of_its_repeats_and_its_spread_their_width() {
    let head: &[(&str, &[f64])] = &[
        (SMALL, &[1000.0, 1000.0, 1000.0]),
        (LARGE, &[8000.0, 10_000.0, 9000.0]),
    ];
    let base: &[(&str, &[f64])] = &[(SMALL, &[1000.0]), (LARGE, &[6000.0])];
    let mut run = results(base, head);
    run.base.binary = "base programs".to_string();
    run.pr.binary = "head programs".to_string();
    assert_eq!(
        Scaling::of(&run).lines()[0],
        "RESULT metric=gc_perf.plain.instructions_a_candidate_512_over_64 value=1.1250 unit=ratio spread=0.2500"
    );
    run.base.binary.clone_from(&run.pr.binary);
    assert_eq!(
        Scaling::of(&run).lines()[0],
        "RESULT metric=gc_perf.plain.instructions_a_candidate_512_over_64 value=1.1250 unit=ratio spread=0.5000"
    );
}

#[test]
fn a_cell_without_its_512_figure_has_no_ratio_and_says_why() {
    let head: &[(&str, &[f64])] = &[
        (SMALL, &[1000.0]),
        ("plain/512/allocation_calls_per_decision", &[2.0]),
        ("pick-best/64/valgrind_instructions_per_decision", &[1000.0]),
    ];
    let scaling = Scaling::of(&results(&[], head));
    assert!(scaling.lines().is_empty());
    let page = scaling.page();
    assert!(page.contains("- `plain`: no instructions counted at 512 workers."));
    assert!(page.contains("- `pick-best`: not run at 512 workers."));
}

#[test]
fn the_largest_line_names_the_largest_cell() {
    let head: &[(&str, &[f64])] = &[
        (SMALL, &[1000.0]),
        (LARGE, &[8000.0]),
        ("pick-best/64/valgrind_instructions_per_decision", &[1000.0]),
        (
            "pick-best/512/valgrind_instructions_per_decision",
            &[10_000.0],
        ),
    ];
    let scaling = Scaling::of(&results(&[], head));
    assert_eq!(
        scaling.lines().last().map(String::as_str),
        Some("RESULT metric=gc_perf.instructions_a_candidate_512_over_64_largest value=1.2500 unit=ratio cell=pick-best")
    );
    let page = scaling.page();
    assert!(page.contains("Largest: `pick-best`, 1.2500."));
    let first_row = page
        .lines()
        .find(|line| line.starts_with("| ") && !line.starts_with("| cell"));
    assert_eq!(
        first_row,
        Some("| pick-best | 1,000.0 | 10,000.0 | 1.2500 | - |")
    );
}

#[test]
fn a_spread_is_said_of_two_figures_or_more() {
    let cases: &[(&[f64], Option<f64>)] = &[
        (&[], None),
        (&[1.0], None),
        (&[1.0, 1.0], Some(0.0)),
        (&[1.0, 3.0, 2.0], Some(2.0)),
    ];
    for (values, spread) in cases {
        assert_eq!(width(values), *spread, "{values:?}");
    }
}

#[test]
fn a_repeat_with_a_count_of_zero_or_less_or_not_finite_gives_no_ratio() {
    let cases: &[(&str, [f64; 2], Option<&str>)] = &[
        ("counted", [1000.0, 8000.0], Some("1.0000")),
        ("zero-at-64", [0.0, 8000.0], None),
        ("zero-at-512", [1000.0, 0.0], None),
        ("negative", [-1000.0, 8000.0], None),
        ("not-a-number", [f64::NAN, 8000.0], None),
        ("infinite", [1000.0, f64::INFINITY], None),
    ];
    let ids: Vec<(String, f64)> = cases
        .iter()
        .flat_map(|(cell, [small, large], _)| {
            [
                (
                    format!("{cell}/64/valgrind_instructions_per_decision"),
                    *small,
                ),
                (
                    format!("{cell}/512/valgrind_instructions_per_decision"),
                    *large,
                ),
            ]
        })
        .collect();
    let values: Vec<[f64; 1]> = ids.iter().map(|(_, value)| [*value]).collect();
    let head: Vec<(&str, &[f64])> = ids
        .iter()
        .zip(&values)
        .map(|((id, _), value)| (id.as_str(), value.as_slice()))
        .collect();
    let scaling = Scaling::of(&results(&[], &head));
    let lines = scaling.lines();
    let page = scaling.page();
    for (cell, _, ratio) in cases {
        let line = format!("RESULT metric=gc_perf.{cell}.instructions_a_candidate_512_over_64 ");
        let found = lines.iter().find(|found| found.starts_with(&line));
        let value = found.and_then(|found| found.split("value=").nth(1)?.split(' ').next());
        assert_eq!(value, *ratio, "{cell}");
        if ratio.is_none() {
            let why = format!(
                "- `{cell}`: no repeat counted instructions above zero at both 64 and 512 workers."
            );
            assert!(page.contains(&why), "{cell}: {page}");
        }
    }
    assert_eq!(
        lines.last().map(String::as_str),
        Some("RESULT metric=gc_perf.instructions_a_candidate_512_over_64_largest value=1.0000 unit=ratio cell=counted")
    );
}

#[test]
fn a_failed_repeat_leaves_the_ratio_to_the_counted_ones() {
    let head: &[(&str, &[f64])] = &[(SMALL, &[0.0, 1000.0]), (LARGE, &[8000.0, 9000.0])];
    assert_eq!(
        Scaling::of(&results(&[], head)).lines()[0],
        "RESULT metric=gc_perf.plain.instructions_a_candidate_512_over_64 value=1.1250 unit=ratio"
    );
}

#[test]
fn the_harness_own_growth_file_names_cells_of_its_table() {
    let (growth, table) = (Growth::builtin().unwrap(), Table::current().unwrap());
    assert_eq!(growth.flat_under, Some(1.02));
    assert_eq!(growth.per_candidate_under, Some(1.02));
    assert_eq!(growth.bound.len(), 1);
    assert_eq!(growth.allow.len(), 12);
    assert_eq!(growth.growth.len(), 40);
    for entry in &growth.growth {
        let cell = table
            .cell(&entry.cell)
            .unwrap_or_else(|| panic!("growth cell {:?} not in cells.toml", entry.cell));
        cell.runs_at(&[entry.from, entry.to]).unwrap();
        assert!(
            table.sizes.contains(&entry.from) && table.sizes.contains(&entry.to),
            "growth {} sizes {}/{} must be in table.sizes {:?}",
            entry.cell,
            entry.to,
            entry.from,
            table.sizes
        );
        assert!(
            !growth.full_pass.iter().any(|c| c == &entry.cell),
            "growth cell {} must not also be full_pass",
            entry.cell
        );
        assert_eq!(
            entry.kind,
            GrowthKind::Flat,
            "growth cell {} must be flat",
            entry.cell
        );
        assert!(
            growth.allow_for(&entry.cell, &entry.metric).is_none(),
            "growth cell {} must not also be allowlisted",
            entry.cell
        );
    }
    for cell in &growth.full_pass {
        assert!(
            table.cell(cell).is_some(),
            "full_pass cell {cell:?} not in cells.toml"
        );
    }
    assert!(
        growth.full_pass.iter().any(|c| c == "least-load-unread"),
        "least-load-unread must be judged as a full_pass cell"
    );
    for entry in &growth.bound {
        assert!(
            table.cell(&entry.cell).is_some(),
            "bound cell {:?} not in cells.toml",
            entry.cell
        );
        assert!(
            !entry.note.is_empty(),
            "bound entry {} has no note",
            entry.cell
        );
    }
    for entry in &growth.allow {
        assert!(
            table.cell(&entry.cell).is_some(),
            "allow cell {:?} not in cells.toml",
            entry.cell
        );
        assert!(
            !entry.note.is_empty(),
            "allow entry {} has no note",
            entry.cell
        );
    }
    for flat_cell in [
        "pick-best",
        "ticket",
        "scheduler-pass",
        "rate-limit-refused",
    ] {
        assert!(
            !growth.full_pass.iter().any(|cell| cell == flat_cell)
                && growth.bound_for(flat_cell).is_none()
                && growth
                    .allow_for(flat_cell, "valgrind_instructions_per_decision")
                    .is_none(),
            "{flat_cell} must stay covered by the growth gate"
        );
    }
    for cell in [
        "eviction",
        "turn-fifo",
        "turn-first-fit",
        "turn-best-fit",
        "turn-smallest-first",
        "turn-tenant-fair",
    ] {
        let allow = growth
            .allow_for(cell, "valgrind_instructions_per_decision")
            .unwrap();
        assert_eq!(allow.issue, "#12016", "{cell}");
    }
    assert!(growth
        .allow_for("cache-aware-held", "valgrind_instructions_per_decision")
        .is_none());
    assert_eq!(
        growth
            .bound_for("cache-aware-held")
            .map(|bound| bound.under),
        Some(1.12)
    );
    for flat_cell in [
        "pick-best-sample",
        "compose-least-load-sample",
        "cache-aware",
        "cache-aware-no-holder",
    ] {
        assert!(
            !growth.full_pass.iter().any(|cell| cell == flat_cell)
                && growth.bound_for(flat_cell).is_none()
                && growth
                    .allow_for(flat_cell, "valgrind_instructions_per_decision")
                    .is_none(),
            "{flat_cell} must stay covered by the flat growth gate"
        );
    }
}

#[test]
fn a_growth_file_is_refused_by_what_is_wrong_in_it() {
    assert_eq!(Growth::parse("").unwrap(), Growth::default());
    assert!(!Growth::default().is_enabled());
    let cases = [
        ("colour = 1\n", "unknown field"),
        ("flat_under = 0\n", "over zero"),
        ("flat_under = nan\n", "over zero"),
        ("per_candidate_under = inf\n", "over zero"),
        ("full_pass = [\"\"]\n", "invalid cell"),
        ("full_pass = [\"pick-best \"]\n", "invalid cell"),
        ("full_pass = [\"a\", \"a\"]\n", "stands twice"),
        ("[[bound]]\ncell = \"\"\nunder = 1.12\n", "invalid cell"),
        (
            "[[bound]]\ncell = \"pick-best \"\nunder = 1.12\n",
            "invalid cell",
        ),
        ("[[bound]]\ncell = \"a\"\nunder = 0\n", "over zero"),
        ("[[bound]]\ncell = \"a\"\nunder = nan\n", "over zero"),
        ("[[bound]]\ncell = \"a\"\nunder = inf\n", "over zero"),
        (
            "[[bound]]\ncell = \"a\"\nunder = 1.12\n[[bound]]\ncell = \"a\"\nunder = 1.15\n",
            "stands twice",
        ),
        (
            "flat_under = 1.02\n[[bound]]\ncell = \"a\"\nunder = 1.12\n[[allow]]\ncell = \"a\"\nissue = \"#1\"\n",
            "also stands in `bound`",
        ),
        ("[[allow]]\ncell = \"\"\nissue = \"#1\"\n", "invalid cell"),
        ("[[allow]]\ncell = \"   \"\nissue = \"#1\"\n", "invalid cell"),
        ("[[allow]]\ncell = \"a\"\nissue = \"123\"\n", "#<digits>"),
        ("[[allow]]\ncell = \"a\"\nissue = \"#\"\n", "#<digits>"),
        ("[[allow]]\ncell = \"a\"\nissue = \"#0\"\n", "#<digits>"),
        ("[[allow]]\ncell = \"a\"\nissue = \"#01\"\n", "#<digits>"),
        (
            "[[allow]]\ncell = \"a\"\nissue = \"#1\"\nmetric = \"ns_per_decision\"\n",
            "unknown instruction metric",
        ),
        (
            "[[allow]]\ncell = \"a\"\nissue = \"#1\"\n[[allow]]\ncell = \"a\"\nissue = \"#2\"\n",
            "overlapping",
        ),
        (
            "[[allow]]\ncell = \"a\"\nissue = \"#1\"\n[[allow]]\ncell = \"a\"\nissue = \"#2\"\nmetric = \"valgrind_instructions_per_decision\"\n",
            "overlapping",
        ),
    ];
    for (text, word) in cases {
        let error = format!("{:#}", Growth::parse(text).unwrap_err());
        assert!(error.contains(word), "{text:?} -> {error:?} lacks {word:?}");
    }
}

#[test]
fn growth_judges_flat_full_pass_suspect_and_allowlisted_cells() {
    let growth = Growth::builtin().unwrap();
    let head: &[(&str, &[f64])] = &[
        (
            "admitted/64/valgrind_instructions_per_decision",
            &[7_000.0, 7_000.0],
        ),
        (
            "admitted/512/valgrind_instructions_per_decision",
            &[7_035.0, 7_035.0],
        ),
        (
            "rate-limit/64/valgrind_instructions_per_decision",
            &[5_000.0, 5_000.0],
        ),
        (
            "rate-limit/512/valgrind_instructions_per_decision",
            &[5_100.0, 5_100.0],
        ),
        (
            "plain/64/valgrind_instructions_per_decision",
            &[3_000.0, 3_000.0],
        ),
        (
            "plain/512/valgrind_instructions_per_decision",
            &[3_150.0, 3_150.0],
        ),
        (
            "ticket/64/valgrind_instructions_per_decision",
            &[4_000.0, 4_000.0],
        ),
        (
            "ticket/512/valgrind_instructions_per_decision",
            &[4_020.0, 4_200.0],
        ),
        (
            "scheduler-pass/64/valgrind_instructions_per_decision",
            &[8_000.0, 8_000.0],
        ),
        (
            "scheduler-pass/512/valgrind_instructions_per_decision",
            &[8_400.0, 8_400.0],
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
            "pick-best/64/valgrind_instructions_per_decision",
            &[30_000.0, 30_000.0],
        ),
        (
            "pick-best/512/valgrind_instructions_per_decision",
            &[250_000.0, 250_000.0],
        ),
        (
            "pair/64/valgrind_instructions_per_decision",
            &[3_890.0, 3_890.0],
        ),
        (
            "pair/512/valgrind_instructions_per_decision",
            &[5_915.0, 5_915.0],
        ),
    ];
    let rows = Scaling::of(&results(&[], head)).judge(&growth);
    let by_cell = |name: &str| rows.iter().find(|row| row.cell == name).unwrap();
    assert_eq!(by_cell("admitted").verdict, GrowthVerdict::Within);
    assert_eq!(by_cell("rate-limit").verdict, GrowthVerdict::Within);
    assert_eq!(by_cell("plain").verdict, GrowthVerdict::Over);
    assert_eq!(by_cell("ticket").verdict, GrowthVerdict::Suspect);
    assert_eq!(by_cell("scheduler-pass").verdict, GrowthVerdict::Over);
    assert_eq!(by_cell("all-overloaded").verdict, GrowthVerdict::Within);
    assert_eq!(by_cell("pick-best").verdict, GrowthVerdict::Over);
    assert_eq!(by_cell("pair").verdict, GrowthVerdict::Allowed);
    assert_eq!(by_cell("pair").allowed.as_deref(), Some("#11332"));

    let md = growth_markdown(&rows);
    assert!(md.starts_with("### Growth gate: FAIL"), "{md}");
    assert!(
        md.contains("8 cells judged, 3 over, 1 allowed, 1 suspect."),
        "{md}"
    );
    assert!(
        md.contains(
            "| pair | flat | 3,890.0 | 5,915.0 | 1.5206 | 0.0000 | <= 1.02 | allowed (#11332) |"
        ),
        "{md}"
    );
    assert!(
        by_cell("plain")
            .failure_line()
            .contains("- `plain` (flat, 512/64): 64 workers 3,000.0, 512 workers 3,150.0, ratio 1.0500 over bound 1.02"),
        "{}",
        by_cell("plain").failure_line()
    );

    let scoped = Growth::parse(
        "flat_under = 1.02\n\
         [[allow]]\ncell = \"plain\"\nissue = \"#42\"\nmetric = \"valgrind_instructions_per_decision\"\n",
    )
    .unwrap();
    let valgrind = results(
        &[],
        &[
            ("plain/64/valgrind_instructions_per_decision", &[3_000.0]),
            ("plain/512/valgrind_instructions_per_decision", &[3_300.0]),
        ],
    );
    let perf = results(
        &[],
        &[
            ("plain/64/user_instructions_per_decision", &[3_000.0]),
            ("plain/512/user_instructions_per_decision", &[3_300.0]),
        ],
    );
    assert_eq!(
        Scaling::of(&valgrind).judge(&scoped)[0].verdict,
        GrowthVerdict::Allowed
    );
    assert_eq!(
        Scaling::of(&perf).judge(&scoped)[0].verdict,
        GrowthVerdict::Over
    );
}

#[test]
fn a_growth_file_with_no_usable_rule_is_refused() {
    assert_eq!(Growth::parse("").unwrap(), Growth::default());
    assert_eq!(Growth::parse("# disabled\n").unwrap(), Growth::default());
    assert!(!Growth::default().is_enabled());
    let cases = [
        ("per_candidate_under = 1.02\n", "full_pass"),
        (
            "flat_under = 1.02\nper_candidate_under = 1.02\n",
            "full_pass",
        ),
        ("full_pass = [\"pick-best\"]\n", "per_candidate_under"),
        (
            "flat_under = 1.02\nfull_pass = [\"pick-best\"]\n",
            "per_candidate_under",
        ),
        (
            "[[allow]]\ncell = \"plain\"\nissue = \"#1\"\n",
            "flat_under",
        ),
        (
            "[[bound]]\ncell = \"cache-aware-held\"\nunder = 1.12\n[[allow]]\ncell = \"plain\"\nissue = \"#1\"\n",
            "flat_under",
        ),
    ];
    for (text, word) in cases {
        let error = format!("{:#}", Growth::parse(text).unwrap_err());
        assert!(error.contains(word), "{text:?} -> {error:?} lacks {word:?}");
    }
}

#[test]
fn exact_two_percent_growth_is_within_and_one_instruction_over_fails() {
    let growth = Growth::builtin().unwrap();
    // 120,428,000 -> 122,836,560 over 40,000 extra decisions is exact +2% (3010.7 -> 3070.914);
    // one instruction more is 3070.914025.
    let head: &[(&str, &[f64])] = &[
        (
            "plain/64/valgrind_instructions_per_decision",
            &[3_010.7, 3_010.7],
        ),
        (
            "plain/512/valgrind_instructions_per_decision",
            &[3_070.914, 3_070.914],
        ),
        (
            "admitted/64/valgrind_instructions_per_decision",
            &[3_010.7, 3_010.7],
        ),
        (
            "admitted/512/valgrind_instructions_per_decision",
            &[3_070.914_025, 3_070.914_025],
        ),
        (
            "filter-healthy/64/valgrind_instructions_per_decision",
            &[3_010.7, 3_010.7],
        ),
        (
            "filter-healthy/512/valgrind_instructions_per_decision",
            &[24_567.312, 24_567.312],
        ),
        (
            "all-overloaded/64/valgrind_instructions_per_decision",
            &[3_010.7, 3_010.7],
        ),
        (
            "all-overloaded/512/valgrind_instructions_per_decision",
            &[24_567.312_025, 24_567.312_025],
        ),
        // 125,000,000,000 -> 1,020,000,000,001 over 1,000,000 extra decisions is ratio
        // 1.020000000001 (one instruction over exact 1.02 after 6-decimal rounding).
        (
            "plugins-1/64/valgrind_instructions_per_decision",
            &[125_000.0, 125_000.0],
        ),
        (
            "plugins-1/512/valgrind_instructions_per_decision",
            &[1_020_000.0, 1_020_000.0],
        ),
        (
            "plugins-4/64/valgrind_instructions_per_decision",
            &[125_000.0, 125_000.0],
        ),
        (
            "plugins-4/512/valgrind_instructions_per_decision",
            &[1_020_000.000_001, 1_020_000.000_001],
        ),
    ];
    let rows = Scaling::of(&results(&[], head)).judge(&growth);
    let verdict = |cell: &str| rows.iter().find(|row| row.cell == cell).unwrap().verdict;
    assert_eq!(verdict("plain"), GrowthVerdict::Within);
    assert_eq!(verdict("admitted"), GrowthVerdict::Over);
    assert_eq!(verdict("filter-healthy"), GrowthVerdict::Within);
    assert_eq!(verdict("all-overloaded"), GrowthVerdict::Over);
    assert_eq!(verdict("plugins-1"), GrowthVerdict::Within);
    assert_eq!(verdict("plugins-4"), GrowthVerdict::Over);
}

#[test]
fn exact_two_percent_growth_through_per_decision_at_custom_counted_lengths() {
    use crate::{
        cells::{per_decision, Counted, Executed},
        run::Counter,
    };

    let rate = |delta: f64| {
        let counted = Counted {
            instructions: Some(Executed {
                counter: Counter::Valgrind,
                counts: [4_096, 8_192],
                instructions: [0.0, delta],
            }),
            ..Counted::default()
        };
        per_decision(&counted)["valgrind_instructions_per_decision"]
    };
    let growth = Growth::builtin().unwrap();
    // 122,880,350 -> 125,337,957 over 4,096 extra decisions is exact flat ratio 1.02;
    // one instruction more (125,337,958) exceeds 1.02.
    let small = rate(122_880_350.0);
    let exact = rate(125_337_957.0);
    let over = rate(125_337_958.0);
    let head: &[(&str, &[f64])] = &[
        (
            "plain/64/valgrind_instructions_per_decision",
            &[small, small],
        ),
        (
            "plain/512/valgrind_instructions_per_decision",
            &[exact, exact],
        ),
        (
            "admitted/64/valgrind_instructions_per_decision",
            &[small, small],
        ),
        (
            "admitted/512/valgrind_instructions_per_decision",
            &[over, over],
        ),
    ];
    let rows = Scaling::of(&results(&[], head)).judge(&growth);
    let verdict = |cell: &str| rows.iter().find(|row| row.cell == cell).unwrap().verdict;
    assert_eq!(verdict("plain"), GrowthVerdict::Within);
    assert_eq!(verdict("admitted"), GrowthVerdict::Over);
}

#[test]
fn cache_aware_held_passes_at_1_11_and_fails_past_1_12() {
    let growth = Growth::builtin().unwrap();
    let judge = |large: &[f64]| {
        let head: &[(&str, &[f64])] = &[
            (
                "cache-aware-held/64/valgrind_instructions_per_decision",
                &[33_842.0, 33_842.0],
            ),
            (
                "cache-aware-held/512/valgrind_instructions_per_decision",
                large,
            ),
        ];
        Scaling::of(&results(&[], head)).judge(&growth)
    };

    let within = judge(&[37_602.0, 37_602.0]);
    assert_eq!(within[0].verdict, GrowthVerdict::Within);
    assert_eq!(within[0].under, 1.12);
    assert_eq!(within[0].allowed, None);
    let md = growth_markdown(&within);
    assert!(
        md.contains("`[[bound]]` replaces the default of its kind"),
        "{md}"
    );
    assert!(
        md.contains(
            "| cache-aware-held | flat | 33,842.0 | 37,602.0 | 1.1111 | 0.0000 | <= 1.12 | within |"
        ),
        "{md}"
    );

    let exact = judge(&[37_903.04, 37_903.04]);
    assert_eq!(exact[0].verdict, GrowthVerdict::Within);

    let suspect = judge(&[37_602.0, 38_500.0]);
    assert_eq!(suspect[0].verdict, GrowthVerdict::Suspect);

    let over = judge(&[38_000.0, 38_000.0]);
    assert_eq!(over[0].verdict, GrowthVerdict::Over);
    assert!(
        over[0].failure_line().contains(
            "- `cache-aware-held` (flat, 512/64): 64 workers 33,842.0, 512 workers 38,000.0, ratio 1.1229 over bound 1.12"
        ),
        "{}",
        over[0].failure_line()
    );
}

#[test]
fn a_bound_judges_its_cell_alone_and_replaces_a_full_pass_cells_per_candidate_bound() {
    let standalone =
        Growth::parse("[[bound]]\ncell = \"cache-aware-held\"\nunder = 1.12\n").unwrap();
    assert!(standalone.is_enabled());
    let mixed: &[(&str, &[f64])] = &[
        (
            "cache-aware-held/64/valgrind_instructions_per_decision",
            &[33_842.0],
        ),
        (
            "cache-aware-held/512/valgrind_instructions_per_decision",
            &[37_602.0],
        ),
        ("plain/64/valgrind_instructions_per_decision", &[3_000.0]),
        ("plain/512/valgrind_instructions_per_decision", &[3_900.0]),
    ];
    let rows = Scaling::of(&results(&[], mixed)).judge(&standalone);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].cell, "cache-aware-held");
    assert_eq!(rows[0].verdict, GrowthVerdict::Within);

    let full_custom = Growth::parse(
        "per_candidate_under = 1.02\nfull_pass = [\"least-load\"]\n\
         [[bound]]\ncell = \"least-load\"\nunder = 1.05\n",
    )
    .unwrap();
    let full_head: &[(&str, &[f64])] = &[
        (
            "least-load/64/valgrind_instructions_per_decision",
            &[10_000.0],
        ),
        (
            "least-load/512/valgrind_instructions_per_decision",
            &[84_000.0],
        ),
    ];
    let full_rows = Scaling::of(&results(&[], full_head)).judge(&full_custom);
    assert_eq!(full_rows[0].kind, GrowthKind::PerCandidate);
    assert_eq!(full_rows[0].under, 1.05);
    assert_eq!(full_rows[0].verdict, GrowthVerdict::Within);
}

#[test]
fn growth_rules_parse_validate_and_reject_invalid_configs() {
    let valid = Growth::parse(
        "[[growth]]\n\
         cell = \"plain\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n\
         [[growth]]\n\
         cell = \"all-overloaded\"\n\
         metric = \"user_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n\
         kind = \"per-candidate\"\n\
         note = \"full pass per row\"\n",
    )
    .unwrap();
    assert!(valid.is_enabled());

    let bad_cases = [
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\ncolour = 1\n",
            "unknown field",
        ),
        (
            "[[growth]]\ncell = \"\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n",
            "invalid cell",
        ),
        (
            "[[growth]]\ncell = \"plain \"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n",
            "invalid cell",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nfrom = 8\nto = 512\nunder = 1.02\n",
            "missing field `metric`",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"ns_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n",
            "unknown instruction metric",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 0\nto = 512\nunder = 1.02\n",
            "`from` must be over zero",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 64\nto = 64\nunder = 1.02\n",
            "must be over `from`",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 512\nto = 64\nunder = 1.02\n",
            "must be over `from`",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 0\n",
            "over zero",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = nan\n",
            "over zero",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\nkind = \"quadratic\"\n",
            "unknown variant",
        ),
        (
            "[[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.02\n\
             [[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 8\nto = 512\nunder = 1.05\n",
            "stands twice",
        ),
        (
            "[[bound]]\ncell = \"plain\"\nunder = 1.12\n\
             [[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 64\nto = 512\nunder = 1.05\n",
            "also stands in `bound`",
        ),
        (
            "flat_under = 1.02\n[[allow]]\ncell = \"plain\"\nissue = \"#1\"\n\
             [[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\nfrom = 64\nto = 512\nunder = 1.05\n",
            "also stands in `allow`",
        ),
    ];
    for (text, word) in bad_cases {
        let error = format!("{:#}", Growth::parse(text).unwrap_err());
        assert!(error.contains(word), "{text:?} -> {error:?} lacks {word:?}");
    }
}

#[test]
fn growth_rules_judge_flat_and_per_candidate_ratios_across_repeats() {
    let config = Growth::parse(
        "[[growth]]\n\
         cell = \"plain\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n\
         [[growth]]\n\
         cell = \"admitted\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n\
         [[growth]]\n\
         cell = \"ticket\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n\
         [[growth]]\n\
         cell = \"all-overloaded\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n\
         kind = \"per-candidate\"\n\
         [[growth]]\n\
         cell = \"least-load\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 16\n\
         to = 256\n\
         under = 1.02\n\
         kind = \"per-candidate\"\n",
    )
    .unwrap();
    let head: &[(&str, &[f64])] = &[
        (
            "plain/8/valgrind_instructions_per_decision",
            &[2_300.0, 2_300.0],
        ),
        (
            "plain/512/valgrind_instructions_per_decision",
            &[2_323.0, 2_346.0],
        ),
        (
            "admitted/8/valgrind_instructions_per_decision",
            &[2_000.0, 2_000.0],
        ),
        (
            "admitted/512/valgrind_instructions_per_decision",
            &[2_100.0, 2_100.0],
        ),
        (
            "ticket/8/valgrind_instructions_per_decision",
            &[4_000.0, 4_000.0],
        ),
        (
            "ticket/512/valgrind_instructions_per_decision",
            &[4_040.0, 4_200.0],
        ),
        (
            "all-overloaded/64/valgrind_instructions_per_decision",
            &[30_000.0, 30_000.0],
        ),
        (
            "all-overloaded/512/valgrind_instructions_per_decision",
            &[244_800.0, 244_800.0],
        ),
        (
            "least-load/16/valgrind_instructions_per_decision",
            &[1_000.0, 1_000.0],
        ),
        (
            "least-load/256/valgrind_instructions_per_decision",
            &[17_000.0, 17_000.0],
        ),
    ];
    let rows = Scaling::of(&results(&[], head)).judge(&config);
    let by_cell = |name: &str| rows.iter().find(|row| row.cell == name).unwrap();
    assert_eq!(by_cell("plain").verdict, GrowthVerdict::Within);
    assert_eq!(by_cell("admitted").verdict, GrowthVerdict::Over);
    assert_eq!(by_cell("ticket").verdict, GrowthVerdict::Suspect);
    assert_eq!(by_cell("all-overloaded").verdict, GrowthVerdict::Within);
    assert_eq!(by_cell("least-load").verdict, GrowthVerdict::Over);

    let line = by_cell("admitted").failure_line();
    assert!(
        line.contains("`admitted` (flat, 512/8): 8 workers 2,000.0, 512 workers 2,100.0, ratio 1.0500 over bound 1.02 (valgrind_instructions_per_decision)"),
        "{line}"
    );
    let linear_line = by_cell("least-load").failure_line();
    assert!(
        linear_line.contains("`least-load` (per-candidate, 256/16): 16 workers 1,000.0, 256 workers 17,000.0, ratio 1.0625 over bound 1.02 (valgrind_instructions_per_decision)"),
        "{linear_line}"
    );
    let md = growth_markdown(&rows);
    assert!(md.starts_with("### Growth gate: FAIL"), "{md}");
    assert!(
        md.contains(
            "| cell | sizes | kind | instructions at from | instructions at to | ratio | spread | bound | verdict |"
        ),
        "{md}"
    );
    assert!(
        md.contains("| admitted | 512/8 | flat | 2,000.0 | 2,100.0 | 1.0500 | 0.0000 | <= 1.02 | FAIL over |"),
        "{md}"
    );
}

#[test]
fn builtin_growth_catches_512_over_8_regression_when_512_over_64_stays_flat() {
    let growth = Growth::builtin().unwrap();
    let regressed: &[(&str, &[f64])] = &[
        ("plain/8/valgrind_instructions_per_decision", &[2_300.0]),
        ("plain/64/valgrind_instructions_per_decision", &[2_390.0]),
        ("plain/512/valgrind_instructions_per_decision", &[2_400.0]),
    ];
    let rows = Scaling::of(&results(&[], regressed)).judge(&growth);
    assert_eq!(
        rows.len(),
        2,
        "expected both 512/64 and 512/8 rows: {rows:?}"
    );
    let failing: Vec<&GrowthRow> = rows.iter().filter(|r| r.fails()).collect();
    assert_eq!(failing.len(), 1, "expected 512/8 failure: {rows:?}");
    assert!(
        failing[0]
            .failure_line()
            .contains("- `plain` (flat, 512/8): 8 workers 2,300.0, 512 workers 2,400.0, ratio 1.0435 over bound 1.02 (valgrind_instructions_per_decision)"),
        "{}",
        failing[0].failure_line()
    );
    let md = growth_markdown(&rows);
    assert!(
        md.contains("2 checks across 1 cells judged, 1 over, 0 allowed, 0 suspect."),
        "{md}"
    );

    let flat_main: &[(&str, &[f64])] = &[
        ("plain/8/valgrind_instructions_per_decision", &[2_319.1]),
        ("plain/64/valgrind_instructions_per_decision", &[2_337.1]),
        ("plain/512/valgrind_instructions_per_decision", &[2_341.6]),
    ];
    let ok_rows = Scaling::of(&results(&[], flat_main)).judge(&growth);
    assert_eq!(ok_rows.len(), 2);
    assert!(ok_rows.iter().all(|r| r.verdict == GrowthVerdict::Within));
}

#[test]
fn growth_rules_scope_by_metric_supersede_default_pair_and_share_both_sides_spread() {
    let config = Growth::parse(
        "flat_under = 1.02\n\
         [[growth]]\n\
         cell = \"plain\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.05\n\
         [[growth]]\n\
         cell = \"admitted\"\n\
         metric = \"user_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n\
         [[growth]]\n\
         cell = \"ticket\"\n\
         metric = \"user_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.05\n",
    )
    .unwrap();
    let head: &[(&str, &[f64])] = &[
        ("plain/64/valgrind_instructions_per_decision", &[1_000.0]),
        ("plain/512/valgrind_instructions_per_decision", &[1_040.0]),
        ("admitted/8/valgrind_instructions_per_decision", &[1_000.0]),
        ("admitted/64/valgrind_instructions_per_decision", &[1_000.0]),
        (
            "admitted/512/valgrind_instructions_per_decision",
            &[1_500.0],
        ),
        ("admitted/8/user_instructions_per_decision", &[1_000.0]),
        ("admitted/512/user_instructions_per_decision", &[1_010.0]),
        ("ticket/64/valgrind_instructions_per_decision", &[1_000.0]),
        ("ticket/512/valgrind_instructions_per_decision", &[1_100.0]),
    ];
    let base: &[(&str, &[f64])] = &[
        ("admitted/8/user_instructions_per_decision", &[1_000.0]),
        ("admitted/512/user_instructions_per_decision", &[1_030.0]),
    ];
    let mut run = results(base, head);
    run.base.binary = "same".to_string();
    run.pr.binary = "same".to_string();
    let rows = Scaling::of(&run).judge(&config);
    let judged: Vec<&GrowthRow> = rows.iter().filter(|r| r.is_judged()).collect();
    assert_eq!(judged.len(), 4, "no duplicate 512/64 row: {rows:?}");
    let plain = judged.iter().find(|r| r.cell == "plain").unwrap();
    assert_eq!((plain.from, plain.to, plain.under), (64, 512, 1.05));
    assert_eq!(plain.verdict, GrowthVerdict::Within);
    let admitted_user = judged
        .iter()
        .find(|r| r.cell == "admitted" && r.from == 8)
        .unwrap();
    assert_eq!(admitted_user.metric, "user_instructions_per_decision");
    assert_eq!(admitted_user.verdict, GrowthVerdict::Within);
    assert!(
        (admitted_user.spread.unwrap() - 0.02).abs() < 1e-9,
        "{admitted_user:?}"
    );
    for cell in ["admitted", "ticket"] {
        let default_row = judged
            .iter()
            .find(|r| r.cell == cell && [r.from, r.to] == [64, 512])
            .unwrap_or_else(|| panic!("missing default 512/64 row for {cell}: {rows:?}"));
        assert_eq!(default_row.metric, "valgrind_instructions_per_decision");
        assert_eq!(default_row.kind, GrowthKind::Flat);
        assert_eq!(default_row.under, 1.02);
        assert_eq!(default_row.verdict, GrowthVerdict::Over);
    }
    let ticket_missing = rows
        .iter()
        .find(|r| r.cell == "ticket" && r.metric == "user_instructions_per_decision")
        .unwrap();
    assert_eq!(ticket_missing.verdict, GrowthVerdict::Missing);
    let multi_md = growth_markdown(&rows);
    assert!(
        multi_md.contains(
            "| cell | metric | sizes | kind | instructions at from | instructions at to | ratio | spread | bound | verdict |"
        ),
        "{multi_md}"
    );

    let exact_and_over = Growth::parse(
        "[[growth]]\n\
         cell = \"plain\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n\
         [[growth]]\n\
         cell = \"admitted\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 8\n\
         to = 512\n\
         under = 1.02\n",
    )
    .unwrap();
    let boundary = results(
        &[],
        &[
            ("plain/8/valgrind_instructions_per_decision", &[3_010.7]),
            ("plain/512/valgrind_instructions_per_decision", &[3_070.914]),
            ("admitted/8/valgrind_instructions_per_decision", &[3_010.7]),
            (
                "admitted/512/valgrind_instructions_per_decision",
                &[3_070.914_025],
            ),
        ],
    );
    let b_rows = Scaling::of(&boundary).judge(&exact_and_over);
    let b_verdict = |cell: &str| b_rows.iter().find(|r| r.cell == cell).unwrap().verdict;
    assert_eq!(b_verdict("plain"), GrowthVerdict::Within);
    assert_eq!(b_verdict("admitted"), GrowthVerdict::Over);
}

#[test]
fn growth_rules_infer_kind_from_full_pass_and_reject_kind_mismatches() {
    let inferred = Growth::parse(
        "per_candidate_under = 1.02\n\
         full_pass = [\"least-load\"]\n\
         [[growth]]\n\
         cell = \"least-load\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n",
    )
    .unwrap();
    assert_eq!(inferred.growth[0].kind, GrowthKind::PerCandidate);
    let head: &[(&str, &[f64])] = &[
        (
            "least-load/64/valgrind_instructions_per_decision",
            &[1_000.0],
        ),
        (
            "least-load/512/valgrind_instructions_per_decision",
            &[8_000.0],
        ),
    ];
    let rows = Scaling::of(&results(&[], head)).judge(&inferred);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].kind, GrowthKind::PerCandidate);
    assert!((rows[0].ratio - 1.0).abs() < 1e-9, "{rows:?}");
    assert_eq!(rows[0].verdict, GrowthVerdict::Within);

    let mismatches = [
        (
            "per_candidate_under = 1.02\nfull_pass = [\"least-load\"]\n\
             [[growth]]\ncell = \"least-load\"\nmetric = \"valgrind_instructions_per_decision\"\n\
             from = 64\nto = 512\nunder = 1.02\nkind = \"flat\"\n",
            "full_pass",
        ),
        (
            "per_candidate_under = 1.02\nfull_pass = [\"least-load\"]\n\
             [[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\n\
             from = 64\nto = 512\nunder = 1.02\nkind = \"per-candidate\"\n",
            "full_pass",
        ),
        (
            "per_candidate_under = 1.02\nfull_pass = [\"least-load\"]\n\
             [[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\n\
             from = 8\nto = 512\nunder = 1.02\nkind = \"per-candidate\"\n",
            "full_pass",
        ),
        (
            "flat_under = 1.02\n\
             [[growth]]\ncell = \"plain\"\nmetric = \"valgrind_instructions_per_decision\"\n\
             from = 64\nto = 512\nunder = 1.02\nkind = \"per-candidate\"\n",
            "full_pass",
        ),
    ];
    for (text, word) in mismatches {
        let error = format!("{:#}", Growth::parse(text).unwrap_err());
        assert!(error.contains(word), "{text:?} -> {error:?} lacks {word:?}");
    }
}

#[test]
fn user_instructions_only_head_lists_builtin_512_over_8_rules_as_not_judged() {
    let growth = Growth::builtin().unwrap();
    let head: &[(&str, &[f64])] = &[
        ("plain/8/user_instructions_per_decision", &[2_300.0]),
        ("plain/64/user_instructions_per_decision", &[2_310.0]),
        ("plain/512/user_instructions_per_decision", &[2_320.0]),
        ("admitted/8/user_instructions_per_decision", &[7_000.0]),
        ("admitted/64/user_instructions_per_decision", &[7_010.0]),
        ("admitted/512/user_instructions_per_decision", &[7_020.0]),
    ];
    let rows = Scaling::of(&results(&[], head)).judge(&growth);
    assert!(!rows.iter().any(GrowthRow::fails), "{rows:?}");
    assert_eq!(rows.iter().filter(|r| r.is_judged()).count(), 2);
    assert_eq!(
        rows.iter()
            .filter(|r| r.verdict == GrowthVerdict::NotJudged)
            .count(),
        2
    );
    let md = growth_markdown(&rows);
    assert!(md.starts_with("### Growth gate: PASS"), "{md}");
    assert!(md.contains("Not judged:"), "{md}");
    assert!(
        md.contains(
            "`plain` (512/8, valgrind_instructions_per_decision): no valgrind_instructions_per_decision counted at 8 workers (counted user_instructions_per_decision)."
        ),
        "{md}"
    );
    assert!(
        md.contains("`admitted` (512/8, valgrind_instructions_per_decision):"),
        "{md}"
    );
    assert!(!md.contains("`rate-limit`"), "{md}");
}

#[test]
fn direct_serde_deserialization_resolves_growth_rule_kind() {
    let parsed: Growth = toml::from_str(
        "[[growth]]\n\
         cell = \"least-load\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n\
         kind = \"per-candidate\"\n",
    )
    .unwrap();
    assert_eq!(parsed.growth[0].kind, GrowthKind::PerCandidate);
    let head: &[(&str, &[f64])] = &[
        (
            "least-load/64/valgrind_instructions_per_decision",
            &[30_000.0],
        ),
        (
            "least-load/512/valgrind_instructions_per_decision",
            &[244_800.0],
        ),
    ];
    let rows = Scaling::of(&results(&[], head)).judge(&parsed);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].kind, GrowthKind::PerCandidate);
    assert!((rows[0].ratio - 1.02).abs() < 1e-9, "{rows:?}");
    assert_eq!(rows[0].verdict, GrowthVerdict::Within);

    let inferred: Growth = toml::from_str(
        "per_candidate_under = 1.02\n\
         full_pass = [\"least-load\"]\n\
         [[growth]]\n\
         cell = \"least-load\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n",
    )
    .unwrap();
    assert_eq!(inferred.growth[0].kind, GrowthKind::PerCandidate);

    assert!(toml::from_str::<Growth>(
        "per_candidate_under = 1.02\n\
         full_pass = [\"least-load\"]\n\
         [[growth]]\n\
         cell = \"least-load\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n\
         kind = \"flat\"\n",
    )
    .is_err());

    assert!(toml::from_str::<Growth>(
        "flat_under = 1.02\n\
         [[growth]]\n\
         cell = \"plain\"\n\
         metric = \"valgrind_instructions_per_decision\"\n\
         from = 64\n\
         to = 512\n\
         under = 1.02\n\
         kind = \"per-candidate\"\n",
    )
    .is_err());
}
