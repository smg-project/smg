use super::*;
use crate::report::tests::results;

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
    // A cell each: its 64 and its 512 figure, and its ratio if the pair counts.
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
fn the_page_rounds_a_halfway_count_as_the_other_tables_do() {
    let head: &[(&str, &[f64])] = &[(SMALL, &[1000.25]), (LARGE, &[8002.0])];
    let page = Scaling::of(&results(&[], head)).page();
    assert!(page.contains("| plain | 1,000.3 | 8,002.0 |"), "{page}");
}
