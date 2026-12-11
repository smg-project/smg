//! The decision times a controller exports.

use super::*;
use crate::{
    service::controller::{
        decision_slots::ANSWER_TIME_BOUNDS,
        metrics::{LoadTotals, Metrics},
        readiness::State,
    },
    store::StoreStats,
};

const NAME: &str = "smg_grand_central_decide_seconds";

fn scrape(counts: &DecideStats) -> String {
    Metrics::new().render(
        || State::Leader,
        &LoadTotals::default(),
        counts,
        StoreStats::default,
    )
}

fn assert_times(counts: &DecideStats, decisions: &[Duration], busy: &[Duration]) {
    let page = scrape(counts);
    assert!(
        page.contains(&format!("# TYPE {NAME} histogram\n")),
        "{page}"
    );
    for (outcome, times) in [("decision", decisions), ("busy", busy)] {
        let label = format!("outcome=\"{outcome}\"");
        let actual: Vec<_> = page
            .lines()
            .filter(|line| line.starts_with(NAME) && line.contains(&label))
            .collect();
        let buckets = ANSWER_TIME_BOUNDS.map(|bound| {
            let seconds = bound.as_secs_f64();
            let under = times.iter().filter(|&&time| time <= bound).count();
            format!("{NAME}_bucket{{{label},le=\"{seconds}\"}} {under}")
        });
        let sum = times.iter().sum::<Duration>().as_secs_f64();
        let count = times.len();
        let last = [
            format!("{NAME}_bucket{{{label},le=\"+Inf\"}} {count}"),
            format!("{NAME}_sum{{{label}}} {sum}"),
            format!("{NAME}_count{{{label}}} {count}"),
        ];
        let expected: Vec<_> = buckets.into_iter().chain(last).collect();
        assert_eq!(actual, expected, "{outcome}");
    }
}

#[tokio::test]
async fn each_answer_counts_once_in_the_bucket_of_its_time() {
    let micros = Duration::from_micros;
    let mut bed = leading([micros(100), micros(300), micros(2_000)].map(Step::At));
    picked(&bed.ask(frame(1, 7)).await);
    let late = bed.ask(budgeted(frame(2, 7), micros(1_000))).await;
    assert_eq!(busy(&late), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.script.readers.lock().len(), 3);

    assert_times(&bed.counts, &[micros(300)], &[micros(2_000)]);
}

#[tokio::test]
async fn a_busy_from_the_stream_leaves_the_deciders_histogram_alone() {
    let elapsed = Duration::from_micros(300);
    let mut bed = leading([Duration::ZERO, elapsed].map(Step::At));
    bed.deciders.busy(vec![1], Reason::QueueDepth);
    assert_times(&bed.counts, &[], &[]);

    let decision = bed.ask(frame(2, 7)).await;
    picked(&decision);
    bed.deciders.busy(decision.request_id, Reason::NotLeader);
    for reason in [Reason::QueueDepth, Reason::NotLeader] {
        assert_eq!(bed.counts.busy[reason as usize].load(Ordering::Relaxed), 1);
    }
    assert_times(&bed.counts, &[elapsed], &[]);
}

#[tokio::test]
async fn a_panic_on_the_first_read_cannot_reuse_the_previous_answers_time() {
    let elapsed = Duration::from_micros(700);
    let mut bed = leading([Step::At(Duration::ZERO), Step::At(elapsed), Step::Panic]);
    picked(&bed.ask(frame(1, 7)).await);
    assert_eq!(busy(&bed.ask(frame(2, 7)).await), Reason::Unspecified);
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 1);
    assert_times(&bed.counts, &[elapsed], &[Duration::ZERO]);
}

#[tokio::test]
async fn a_busy_uses_the_last_completed_clock_read() {
    let spec = Some("random");
    let elapsed = Duration::from_micros(700);
    let reads = || [Step::At(Duration::ZERO), Step::At(elapsed)];
    let panic = [Step::At(elapsed), Step::Panic];
    let late = budgeted(frame(1, 7), Duration::from_micros(500));
    let rows = [
        (spec, call(1, 9), reads(), Reason::DecodeNoLease, (0, 0)),
        (None, frame(1, 7), reads(), Reason::Unspecified, (1, 0)),
        (spec, late, reads(), Reason::BudgetGoneOnArrival, (0, 0)),
        (spec, frame(1, 7), panic, Reason::Unspecified, (0, 1)),
    ];
    for (profile, request, steps, reason, causes) in rows {
        let mut bed = bed(profile.map(|name| preset(name, 1)), true, (1, 8), steps);
        assert_eq!(busy(&bed.ask(request).await), reason);
        let awaited = bed.counts.awaited.load(Ordering::Relaxed);
        let faults = bed.counts.faults.load(Ordering::Relaxed);
        assert_eq!((awaited, faults), causes);
        assert_eq!(bed.script.readers.lock().len(), 2, "{reason:?}");
        assert_times(&bed.counts, &[], &[elapsed]);
    }
}

#[test]
fn every_bucket_includes_its_labelled_bound_in_seconds() {
    let counts = DecideStats::default();
    let mut times = Vec::new();
    for (index, bound) in ANSWER_TIME_BOUNDS.into_iter().enumerate() {
        let past = bound + Duration::from_nanos(1);
        counts.part(index).answer_times[0].record(bound);
        counts.part(index + PARTS).answer_times[0].record(past);
        times.extend([bound, past]);
    }
    assert_times(&counts, &times, &[]);
}

#[test]
fn a_scrape_never_splits_an_answer_between_its_bucket_and_sum() {
    let short = Duration::from_nanos(1);
    let long = Duration::from_nanos(u64::MAX);
    for took in [short, long] {
        let counts = DecideStats::default();
        let times = &counts.part(0).answer_times[0];
        let first = times.add_time(took);
        assert_times(&counts, &[], &[]);
        let second = times.add_time(short);
        counts.part(PARTS).answer_times[0].record(long);
        counts.part(1).answer_times[0].record(short);
        counts.part(0).answer_times[1].record(long);
        assert_times(&counts, &[short], &[long]);
        first.fetch_add(1, Ordering::Release);
        assert_times(&counts, &[took, short], &[long]);
        second.fetch_add(1, Ordering::Release);
        assert_times(&counts, &[took, short, short, long], &[long]);
        times.record(short);
        assert_times(&counts, &[took, short, short, long, short], &[long]);
    }
}

#[test]
fn the_sum_keeps_every_nanosecond_within_and_across_parts() {
    let limit = Duration::from_nanos(u64::MAX);
    let extra = Duration::from_nanos(1);
    for (index, first, second, scrape_between) in [
        (0, limit, extra, false),
        (PARTS, limit, limit, false),
        (0, limit, 2 * limit, false),
        (1, limit, extra, false),
        (1, limit + extra, limit + extra, false),
        (0, limit, limit, true),
    ] {
        let counts = DecideStats::default();
        counts.part(0).answer_times[0].record(first);
        if scrape_between {
            assert_times(&counts, &[first], &[]);
        }
        counts.part(index).answer_times[0].record(second);
        let (buckets, nanos) = counts.answer_times(0);
        assert_eq!(nanos, (first + second).as_nanos(), "deciders 0 and {index}");
        assert_eq!(buckets.iter().sum::<u64>(), 2);
        assert_times(&counts, &[first, second], &[]);
    }
}

#[test]
fn the_sum_can_exceed_a_single_durations_range() {
    let counts = DecideStats::default();
    for index in [0, 1] {
        counts.part(index).answer_times[1].record(Duration::MAX);
    }
    let (buckets, nanos) = counts.answer_times(1);
    assert_eq!(nanos, 2 * Duration::MAX.as_nanos());
    assert_eq!(buckets.last(), Some(&2));
}

#[test]
fn the_help_and_the_page_describe_the_deciders_answer() {
    let end = "decider's last clock read before";
    let page = scrape(&DecideStats::default());
    let help = page
        .lines()
        .find(|line| line.starts_with("# HELP smg_grand_central_decide_seconds "));
    assert!(help.is_some_and(|help| help.contains(end)), "{help:?}");
    let docs = include_str!("../../../../../../docs/metrics.md");
    let row = docs
        .lines()
        .find(|line| line.starts_with("| `smg_grand_central_decide_seconds` |"))
        .expect("the decision time row");
    for phrase in [end, "stream", "`decision`", "`Busy`", "full queue"] {
        assert!(row.contains(phrase), "{phrase}: {row}");
    }
}
