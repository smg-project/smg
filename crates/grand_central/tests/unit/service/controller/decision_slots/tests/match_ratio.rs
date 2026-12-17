//! The cache-aware match ratio histogram a controller exports.

use super::*;
use crate::{
    service::controller::{
        decision_slots::MATCH_RATIO_SCALE,
        metrics::{LoadTotals, Metrics},
        readiness::State,
    },
    store::StoreStats,
    worker_host::EventIndexes,
};

const NAME: &str = "smg_cache_aware_match_ratio";

const BOUNDS: [&str; 11] = [
    "0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1",
];

fn scrape(counts: &DecideStats) -> String {
    Metrics::new().render(
        || State::Leader,
        &LoadTotals::default(),
        counts,
        StoreStats::default,
    )
}

fn lend_trees(bed: &Bed) {
    let objects = &bed.reads.objects;
    let tables = objects.kv_tables().expect("the holder keeps tables");
    let trees = objects.sent_trees().expect("the holder keeps trees");
    let indexes = EventIndexes::new(tables, objects, Arc::clone(&trees));
    bed.store.lend_cache_indexes(Arc::new(indexes));
}

fn series_lines(page: &str) -> Vec<&str> {
    page.lines().filter(|line| line.starts_with(NAME)).collect()
}

fn assert_ratios(counts: &DecideStats, expected_ratios: &[f64]) {
    let page = scrape(counts);
    if expected_ratios.is_empty() {
        assert!(
            !page.contains(NAME),
            "match ratio should be absent when unobserved:\n{page}"
        );
        return;
    }
    assert!(
        page.contains(&format!("# TYPE {NAME} histogram\n")),
        "{page}"
    );
    let actual = series_lines(&page);
    let mut expected: Vec<String> = BOUNDS
        .iter()
        .map(|bound| {
            let edge: f64 = bound.parse().expect("numeric bound");
            let under = expected_ratios
                .iter()
                .filter(|&&ratio| ratio <= edge)
                .count();
            format!("{NAME}_bucket{{selection=\"engine\",le=\"{bound}\"}} {under}")
        })
        .collect();
    let sum: f64 = expected_ratios.iter().sum();
    let count = expected_ratios.len();
    expected.push(format!(
        "{NAME}_bucket{{selection=\"engine\",le=\"+Inf\"}} {count}"
    ));
    expected.push(format!("{NAME}_sum{{selection=\"engine\"}} {sum}"));
    expected.push(format!("{NAME}_count{{selection=\"engine\"}} {count}"));
    assert_eq!(actual, expected);
}

fn pair_spec(prefill: &str, decode: &str) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("pair presets");
    document.generation = 1;
    let digest = document.digest().expect("digest");
    AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("valid pair spec")
}

fn hashed_pair(id: u8, seed: u64, later: bool) -> proto::DecideRequest {
    let mut frame = phased(hashed(id, seed), proto::Phase::Prefill);
    frame.decode_later = later;
    frame
}

#[tokio::test]
async fn a_cache_aware_single_decision_records_miss_then_hit_on_controller_metrics() {
    let mut bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    lend_trees(&bed);
    assert_ratios(&bed.counts, &[]);

    let first = picked(&bed.ask(hashed(1, 100)).await);
    assert_ratios(&bed.counts, &[0.0]);

    let second = picked(&bed.ask(hashed(2, 101)).await);
    assert_eq!(second, first, "the repeated prefix returns to its holder");
    assert_ratios(&bed.counts, &[0.0, 1.0]);
}

#[tokio::test]
async fn a_cache_aware_pair_observes_prefill_once_and_ignores_decode_calls() {
    let mut bed = bed(
        Some(pair_spec("cache_aware", "cache_aware")),
        true,
        (1, 8),
        [],
    );
    lend_trees(&bed);
    let _prefill = side_of(&bed, Role::Prefill);
    let _decode = side_of(&bed, Role::Decode);

    let first = bed.ask(hashed_pair(1, 100, true)).await;
    let (targets_first, leases_first) = pair_of(&first);
    assert_ratios(&bed.counts, &[0.0]);

    // A later decode call on the pair's lease adds no observation.
    let lease = leases_first[0].0;
    assert!(bed.store.dispatched(
        GATEWAY,
        LeaseId(lease),
        sent(Side::Prefill),
        bed.script.taken
    ));
    let decode_call_answer = bed.ask(phased(call(2, lease), proto::Phase::Decode)).await;
    assert!(matches!(outcome(&decode_call_answer), Outcome::Pick(_)));
    assert_ratios(&bed.counts, &[0.0]);

    // Repeating the same prompt hits the prefill holder and records one more observation (1.0).
    let second = bed.ask(hashed_pair(3, 101, false)).await;
    let (targets_second, _) = pair_of(&second);
    assert_eq!(targets_second[0].0, targets_first[0].0);
    assert_ratios(&bed.counts, &[0.0, 1.0]);
}

#[tokio::test]
async fn non_cache_aware_and_round_robin_prefill_decisions_leave_match_ratio_absent() {
    let mut single_bed = bed(Some(preset("round_robin", 1)), true, (1, 8), []);
    picked(&single_bed.ask(hashed(1, 100)).await);
    assert_ratios(&single_bed.counts, &[]);

    let mut pair_bed = bed(
        Some(pair_spec("round_robin", "cache_aware")),
        true,
        (1, 8),
        [],
    );
    lend_trees(&pair_bed);
    let _prefill = side_of(&pair_bed, Role::Prefill);
    let _decode = side_of(&pair_bed, Role::Decode);
    let _ = pair_of(&pair_bed.ask(hashed_pair(1, 100, false)).await);
    assert_ratios(&pair_bed.counts, &[]);
}

#[test]
fn every_decile_boundary_and_overflow_lands_in_its_exact_bucket() {
    let counts = DecideStats::default();
    let samples: [(u16, u16); 14] = [
        (0, 8),
        (1, 100),
        (1, 10),
        (2, 10),
        (3, 10),
        (4, 10),
        (5, 10),
        (6, 10),
        (7, 10),
        (8, 10),
        (9, 10),
        (10, 10),
        (3, 4),
        (11, 10),
    ];
    let mut ratios = Vec::with_capacity(samples.len());
    for (index, (blocks, of)) in samples.into_iter().enumerate() {
        counts.part(index).match_ratios.record(blocks, of);
        ratios.push(f64::from(blocks) / f64::from(of));
    }
    let page = scrape(&counts);
    assert!(
        page.contains(&format!("# TYPE {NAME} histogram\n")),
        "{page}"
    );
    let actual = series_lines(&page);
    for (bound, expected_under) in [
        ("0", 1),
        ("0.1", 3),
        ("0.2", 4),
        ("0.3", 5),
        ("0.4", 6),
        ("0.5", 7),
        ("0.6", 8),
        ("0.7", 9),
        ("0.8", 11),
        ("0.9", 12),
        ("1", 13),
        ("+Inf", 14),
    ] {
        let line = format!("{NAME}_bucket{{selection=\"engine\",le=\"{bound}\"}} {expected_under}");
        assert!(
            actual.contains(&line.as_str()),
            "missing `{line}` in:\n{page}"
        );
    }
    let (_, scaled) = counts.match_ratios();
    let expected_sum: f64 = ratios.iter().sum();
    let actual_sum = scaled as f64 / MATCH_RATIO_SCALE as f64;
    assert!(
        (actual_sum - expected_sum).abs() < 1e-11,
        "sum mismatch: {actual_sum} vs {expected_sum}"
    );
}

#[test]
fn a_scrape_never_splits_a_match_ratio_between_its_bucket_and_sum() {
    let counts = DecideStats::default();
    let ratios = &counts.part(0).match_ratios;
    let first = ratios.add_ratio(1, 2);
    assert_ratios(&counts, &[]);
    let second = ratios.add_ratio(1, 4);
    counts.part(1).match_ratios.record(1, 1);
    assert_ratios(&counts, &[1.0]);
    first.fetch_add(1, Ordering::Release);
    assert_ratios(&counts, &[1.0, 0.5]);
    second.fetch_add(1, Ordering::Release);
    assert_ratios(&counts, &[1.0, 0.5, 0.25]);
    ratios.record(0, 8);
    assert_ratios(&counts, &[1.0, 0.5, 0.25, 0.0]);
}

#[test]
fn the_help_and_the_page_describe_the_controllers_match_ratio() {
    let counts = DecideStats::default();
    counts.part(0).match_ratios.record(1, 2);
    let page = scrape(&counts);
    let help = page
        .lines()
        .find(|line| line.starts_with("# HELP smg_cache_aware_match_ratio "));
    assert!(
        help.is_some_and(|line| line.contains("selection=\"engine\"")),
        "{help:?}"
    );
    let docs = include_str!("../../../../../../docs/metrics.md");
    let row = docs
        .lines()
        .find(|line| line.starts_with("| `smg_cache_aware_match_ratio` |"))
        .expect("the match ratio row");
    for phrase in ["decile", "selection=\"engine\"", "prefill"] {
        assert!(row.contains(phrase), "{phrase}: {row}");
    }
}
