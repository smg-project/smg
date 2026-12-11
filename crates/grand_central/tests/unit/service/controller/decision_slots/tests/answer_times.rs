//! The time each answer of a decider took, as the controller's scrape
//! shows it.

use super::*;
use crate::{
    service::controller::{
        decision_slots::ANSWER_TIME_BOUNDS,
        metrics::{LoadTotals, Metrics},
        readiness::State,
    },
    store::StoreStats,
};

/// The lines of the decision-time histogram for `outcome` in one scrape
/// of `counts`.
fn scraped(counts: &DecideStats, outcome: &str) -> Vec<String> {
    let page = Metrics::new().render(
        || State::Leader,
        &LoadTotals::default(),
        counts,
        StoreStats::default,
    );
    let name = "smg_grand_central_decide_seconds";
    assert!(
        page.contains(&format!("# TYPE {name} histogram\n")),
        "{page}"
    );
    let outcome = format!("outcome=\"{outcome}\"");
    page.lines()
        .filter(|line| line.starts_with(name) && line.contains(&outcome))
        .map(str::to_owned)
        .collect()
}

/// A pick handed over 300 µs after its frame's receipt counts once under
/// `decision`, in the bucket up to 500 µs. A `Busy` answered at a first
/// read 2 ms after its receipt counts once under `busy`.
#[tokio::test]
async fn each_answer_counts_once_in_the_bucket_of_its_time() {
    let micros = Duration::from_micros;
    let mut bed = leading([micros(0), micros(300), micros(2_000)].map(Step::At));
    picked(&bed.ask(frame(1, 7)).await);
    let late = bed.ask(budgeted(frame(2, 7), micros(1_000))).await;
    assert_eq!(busy(&late), Reason::BudgetGoneOnArrival);

    let decision = scraped(&bed.counts, "decision");
    let name = "smg_grand_central_decide_seconds";
    for line in [
        format!("{name}_bucket{{outcome=\"decision\",le=\"0.00025\"}} 0"),
        format!("{name}_bucket{{outcome=\"decision\",le=\"0.0005\"}} 1"),
        format!("{name}_bucket{{outcome=\"decision\",le=\"+Inf\"}} 1"),
        format!("{name}_sum{{outcome=\"decision\"}} 0.0003"),
        format!("{name}_count{{outcome=\"decision\"}} 1"),
    ] {
        assert!(decision.contains(&line), "{line}: {decision:?}");
    }
    let busy = scraped(&bed.counts, "busy");
    for line in [
        format!("{name}_bucket{{outcome=\"busy\",le=\"0.001\"}} 0"),
        format!("{name}_bucket{{outcome=\"busy\",le=\"0.0025\"}} 1"),
        format!("{name}_sum{{outcome=\"busy\"}} 0.002"),
        format!("{name}_count{{outcome=\"busy\"}} 1"),
    ] {
        assert!(busy.contains(&line), "{line}: {busy:?}");
    }
    // Fourteen buckets, a sum and a count for each outcome.
    assert_eq!((decision.len(), busy.len()), (16, 16));
}

/// A `Busy` the engine's run ends in, here for want of a document, ends
/// its time at the read behind the engine, 700 µs after its receipt.
#[tokio::test]
async fn a_busy_after_the_engine_ran_counts_the_engines_time() {
    let micros = Duration::from_micros;
    let mut bed = bed(None, true, (2, 8), [micros(0), micros(700)].map(Step::At));
    assert_eq!(busy(&bed.ask(frame(1, 7)).await), Reason::Unspecified);
    assert_eq!(bed.counts.awaited.load(Ordering::Relaxed), 1);

    let busy = scraped(&bed.counts, "busy");
    let name = "smg_grand_central_decide_seconds";
    for line in [
        format!("{name}_bucket{{outcome=\"busy\",le=\"0.0005\"}} 0"),
        format!("{name}_bucket{{outcome=\"busy\",le=\"0.001\"}} 1"),
        format!("{name}_sum{{outcome=\"busy\"}} 0.0007"),
    ] {
        assert!(busy.contains(&line), "{line}: {busy:?}");
    }
}

/// A time at a bound counts in that bound's bucket, one past the highest
/// in the last alone, and the read sums every decider's part.
#[test]
fn a_time_at_a_bound_counts_in_its_bucket_and_the_read_sums_the_parts() {
    let counts = DecideStats::default();
    let last = ANSWER_TIME_BOUNDS.len();
    counts.part(0).answer_times[0].record(ANSWER_TIME_BOUNDS[0]);
    counts.part(1).answer_times[0].record(ANSWER_TIME_BOUNDS[0]);
    let past = ANSWER_TIME_BOUNDS[last - 1] + Duration::from_nanos(1);
    counts.part(PARTS + 1).answer_times[0].record(past);

    let read = counts.answer_times(0);
    let mut buckets = [0; ANSWER_TIME_BOUNDS.len() + 1];
    (buckets[0], buckets[last]) = (2, 1);
    assert_eq!(read.buckets, buckets);
    assert_eq!(read.sum, 2 * ANSWER_TIME_BOUNDS[0] + past);
    assert_eq!(counts.answer_times(1), Default::default());
}

/// The scrape's help and the metrics page end an answer's time where
/// `answer` stops its clock: the decider's last clock read.
#[test]
fn the_help_and_the_page_end_the_time_at_the_last_clock_read() {
    let end = "decider's last clock read before";
    let page = Metrics::new().render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    let help = page
        .lines()
        .find(|line| line.starts_with("# HELP smg_grand_central_decide_seconds "));
    assert!(help.is_some_and(|help| help.contains(end)), "{help:?}");
    let docs = include_str!("../../../../../../docs/metrics.md");
    let row = docs
        .lines()
        .find(|line| line.starts_with("| `smg_grand_central_decide_seconds` |"));
    assert!(row.is_some_and(|row| row.contains(end)), "{row:?}");
}
