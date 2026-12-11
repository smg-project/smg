use super::*;
use crate::{cells::ADDED, report::tests::results, table::Table};

fn bar(cell: &str, metric: &str, under: f64) -> Bar {
    Bar {
        cell: cell.to_string(),
        metric: metric.to_string(),
        under,
        note: String::new(),
    }
}

/// Every bar of the harness names a cell of its table that is read beside a control,
/// and one of the figures such a cell adds to its control's.
#[test]
fn the_harness_own_bars_name_cells_and_figures_of_its_table() {
    let (bars, table) = (Bars::builtin().unwrap(), Table::builtin().unwrap());
    assert!(!bars.bars.is_empty());
    for bar in &bars.bars {
        let cell = table.cell(&bar.cell);
        let cell = cell.unwrap_or_else(|| panic!("a bar on {}: no such cell", bar.cell));
        let gives = cell.control.is_some() && ADDED.iter().any(|(_, name)| *name == bar.metric);
        assert!(gives, "the cell {} gives no {}", bar.cell, bar.metric);
        assert!(
            bar.note.contains("microsecond"),
            "the bar on {} quotes no sentence of the speed bar",
            bar.cell
        );
    }
}

#[test]
fn a_bars_file_is_refused_by_what_is_wrong_in_it() {
    let one = "[[bar]]\ncell = \"a\"\nmetric = \"m\"\n";
    for (text, word) in [
        (one.to_string(), "missing field `under`"),
        (format!("{one}under = 1\ncolour = 2\n"), "unknown field"),
        (format!("{one}under = nan\n"), "a number over zero"),
        (format!("{one}under = inf\n"), "a number over zero"),
        (format!("{one}under = 0\n"), "a number over zero"),
    ] {
        let error = format!("{:#}", Bars::parse(&text).unwrap_err());
        assert!(error.contains(word), "{error:?} lacks {word:?}");
    }
    assert_eq!(Bars::parse("").unwrap(), Bars::default());
}

#[test]
fn figures_miss_a_bar_only_where_no_repeat_is_under_it() {
    let most = bar("a", "m", 1000.0);
    assert_eq!(judge(&most, &[900.0, 950.0, 999.9]), "within");
    assert_eq!(judge(&most, &[1001.0, 1200.0, 1100.0]), "over");
    // A figure at the bar is not under it.
    assert_eq!(judge(&most, &[1000.0, 1000.0, 1000.0]), "over");
    // The middle is over the bar and one repeat is under it: the noise's, not failed.
    assert_eq!(
        judge(&most, &[990.0, 1200.0, 1100.0]),
        "suspect (a repeat is under the bar)"
    );
    // The middle is under it: one repeat over is no miss.
    assert_eq!(judge(&most, &[990.0, 995.0, 1100.0]), "within");
    assert_eq!(judge(&most, &[]), "no value");
}

#[test]
fn a_bar_is_read_at_every_pool_size_its_cell_ran_at() {
    let bars = Bars {
        bars: vec![
            bar("rate-limit", "ns_added_per_decision", 1000.0),
            bar("absent", "ns_added_per_decision", 1.0),
        ],
    };
    let mut run = results(
        &[("rate-limit/8/ns_added_per_decision", &[450.0, 460.0, 470.0])],
        &[
            (
                "rate-limit/512/ns_added_per_decision",
                &[1500.0, 1600.0, 1700.0],
            ),
            ("rate-limit/8/ns_added_per_decision", &[460.0, 470.0, 480.0]),
            (
                "rate-limit/64/ns_added_per_decision",
                &[465.0, 470.0, 475.0],
            ),
            // Another cell whose name begins alike, and another figure of the cell.
            (
                "rate-limit-refused/8/ns_added_per_decision",
                &[9000.0, 9000.0, 9000.0],
            ),
            ("rate-limit/8/ns_per_decision", &[9000.0, 9000.0, 9000.0]),
            // A size the cell ran at with no figure beside its control.
            ("rate-limit/4096/ns_per_decision", &[9000.0, 9000.0, 9000.0]),
            // A size where one repeat of the cell's three gave that figure: the one
            // under the bar does not keep it.
            ("rate-limit/128/ns_per_decision", &[9000.0, 9000.0, 9000.0]),
            ("rate-limit/128/ns_added_per_decision", &[400.0]),
        ],
    );
    // A size where one repeat gave that figure and another gave the cell's memory
    // alone: two repeats ran the cell there, and no figure of it stands in both.
    let two = [
        (0, "rate-limit/256/ns_added_per_decision", 400.0),
        (1, "rate-limit/256/rss_anon_peak_mb", 5.0),
    ];
    for (repeat, id, value) in two {
        run.pr.runs[repeat].insert(id.to_string(), value);
    }
    let rows = compare(&run, &bars);
    let read: Vec<(&str, &str)> = rows
        .iter()
        .map(|row| (row.id.as_str(), row.verdict))
        .collect();
    assert_eq!(
        read,
        [
            ("rate-limit/8/ns_added_per_decision", "within"),
            ("rate-limit/64/ns_added_per_decision", "within"),
            ("rate-limit/128/ns_added_per_decision", "no value"),
            ("rate-limit/256/ns_added_per_decision", "no value"),
            ("rate-limit/512/ns_added_per_decision", "over"),
            ("rate-limit/4096/ns_added_per_decision", "no value"),
        ]
    );
    assert_eq!(rows[0].base, [450.0, 460.0, 470.0]);
    let (page, code) = report(&run, &bars);
    assert_eq!(code, 1);
    for line in [
        "### Speed bar: FAIL",
        "| rate-limit/8/ns_added_per_decision | 460.0 (450.0 - 470.0) | 470.0 (460.0 - 480.0) | under 1,000 | within |",
        "| rate-limit/128/ns_added_per_decision | - | 400.0 | under 1,000 | FAIL no value |",
        "| rate-limit/256/ns_added_per_decision | - | 400.0 | under 1,000 | FAIL no value |",
        "| rate-limit/512/ns_added_per_decision | - | 1,600.0 (1,500.0 - 1,700.0) | under 1,000 | FAIL over |",
        "| rate-limit/4096/ns_added_per_decision | - | - | under 1,000 | FAIL no value |",
        "6 bars read, 4 missed, 0 suspect",
    ] {
        assert!(page.contains(line), "no {line:?} in:\n{page}");
    }
    let (page, code) = report(&results(&[], &[]), &bars);
    assert_eq!(code, 0);
    assert!(page.contains("### Speed bar: PASS") && page.contains("0 bars read"));
}

#[test]
fn a_bound_prints_as_its_file_wrote_it() {
    assert_eq!(bound(5000.0), "5,000");
    assert_eq!(bound(1.25), "1.25");
}
