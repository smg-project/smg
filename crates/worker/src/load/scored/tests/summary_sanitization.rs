use super::*;
use crate::worker::SchedulerLoadSnapshot;

fn rank(
    dp_rank: i32,
    running: i32,
    waiting: i32,
    uncached: i32,
    token_usage: f64,
    active_token_usage: Option<f64>,
    gen_throughput: f64,
) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        dp_rank,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        num_waiting_uncached_tokens: uncached,
        token_usage,
        active_token_usage,
        gen_throughput,
        ..Default::default()
    }
}

fn report(loads: Vec<SchedulerLoadSnapshot>) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
        loads,
        ..Default::default()
    }
}

fn summarize(loads: Vec<SchedulerLoadSnapshot>) -> ScoredSummary {
    ScoredSummary::from_report(&report(loads), *LOAD_CLOCK_ANCHOR).0
}

#[test]
fn negative_rank_counts_do_not_subtract_from_active_ranks() {
    let mixed = summarize(vec![
        rank(0, 1, 3, 500, 0.2, None, 40.0),
        rank(1, -1, -2, -500, 0.2, None, 0.0),
    ]);
    assert_eq!(mixed.running, 1);
    assert_eq!(mixed.queued, 3);
    assert_eq!(mixed.waiting_uncached_tokens, 500);
    assert!(!mixed.queue_complete);

    let extremes = summarize(vec![
        rank(0, i32::MIN, i32::MIN, i32::MIN, 0.0, None, 0.0),
        rank(1, i32::MAX, i32::MAX, i32::MAX, 0.0, None, 0.0),
        rank(2, i32::MAX, i32::MAX, i32::MAX, 0.0, None, 0.0),
    ]);
    let twice_max = (i32::MAX as u32) * 2;
    assert_eq!(extremes.running, twice_max);
    assert_eq!(extremes.queued, twice_max);
    assert_eq!(extremes.waiting_uncached_tokens, twice_max);

    let all_negative = summarize(vec![
        rank(0, -1, -4, -10, 0.0, None, 0.0),
        rank(1, -5, -2, -20, 0.0, None, 0.0),
    ]);
    assert_eq!(
        (
            all_negative.running,
            all_negative.queued,
            all_negative.waiting_uncached_tokens,
        ),
        (0, 0, 0)
    );

    let healthy = summarize(vec![
        rank(0, 3, 1, 100, 0.2, None, 0.0),
        rank(1, 5, 2, 200, 0.6, None, 0.0),
    ]);
    assert_eq!(
        (
            healthy.running,
            healthy.queued,
            healthy.waiting_uncached_tokens
        ),
        (8, 3, 300)
    );
    assert!(healthy.queue_complete);
}

#[test]
fn non_finite_kv_usage_is_excluded_from_healthy_rank_average() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let two = summarize(vec![
            rank(0, 1, 0, 0, 0.6, None, 0.0),
            rank(1, 1, 0, 0, bad, None, 0.0),
        ]);
        assert_eq!(two.kv_usage_permille, 600, "bad={bad:?}");
        assert_eq!(two.active_kv_permille, 600, "bad={bad:?}");

        let three = summarize(vec![
            rank(0, 1, 0, 0, 0.2, None, 0.0),
            rank(1, 1, 0, 0, bad, None, 0.0),
            rank(2, 1, 0, 0, 0.8, None, 0.0),
        ]);
        assert_eq!(three.kv_usage_permille, 500, "bad={bad:?}");
        assert_eq!(three.active_kv_permille, 500, "bad={bad:?}");
    }

    let independent = summarize(vec![
        rank(0, 1, 0, 0, 0.8, Some(0.3), 0.0),
        rank(1, 1, 0, 0, f64::NAN, Some(0.5), 0.0),
    ]);
    assert_eq!(independent.kv_usage_permille, 800);
    assert_eq!(independent.active_kv_permille, 400);

    let healthy = summarize(vec![
        rank(0, 1, 0, 0, 0.2, Some(0.1), 0.0),
        rank(1, 1, 0, 0, 0.6, Some(0.5), 0.0),
    ]);
    assert_eq!(healthy.kv_usage_permille, 400);
    assert_eq!(healthy.active_kv_permille, 300);
}

#[test]
fn all_non_finite_kv_usage_fails_closed_while_empty_stays_zero() {
    let empty = summarize(vec![]);
    assert_eq!((empty.kv_usage_permille, empty.active_kv_permille), (0, 0));

    let mut excluded = rank(0, 1, 0, 0, f64::NAN, None, 0.0);
    excluded.verdict_excluded = true;
    let all_excluded = summarize(vec![excluded]);
    assert_eq!(
        (
            all_excluded.kv_usage_permille,
            all_excluded.active_kv_permille,
        ),
        (0, 0)
    );

    let all_bad_cases: [&[f64]; 5] = [
        &[f64::NAN],
        &[f64::NAN, f64::NAN],
        &[f64::INFINITY],
        &[f64::NEG_INFINITY],
        &[f64::INFINITY, f64::NEG_INFINITY],
    ];
    for ratios in all_bad_cases {
        let loads = ratios
            .iter()
            .enumerate()
            .map(|(i, &ratio)| rank(i as i32, 1, 0, 0, ratio, None, 0.0))
            .collect();
        let summary = summarize(loads);
        assert_eq!(summary.kv_usage_permille, 1_000, "ratios={ratios:?}");
        assert_eq!(summary.active_kv_permille, 1_000, "ratios={ratios:?}");
    }

    let active_nan_only = summarize(vec![rank(0, 1, 0, 0, 0.5, Some(f64::NAN), 0.0)]);
    assert_eq!(active_nan_only.kv_usage_permille, 500);
    assert_eq!(active_nan_only.active_kv_permille, 1_000);
}

#[test]
fn out_of_range_finite_kv_usage_clamps_per_rank_before_averaging() {
    let neg_beside_healthy = summarize(vec![
        rank(0, 1, 0, 0, 0.6, Some(0.6), 0.0),
        rank(1, 1, 0, 0, -1.0, Some(-1.0), 0.0),
    ]);
    assert_eq!(neg_beside_healthy.kv_usage_permille, 300);
    assert_eq!(neg_beside_healthy.active_kv_permille, 300);

    let over_one_beside_healthy = summarize(vec![
        rank(0, 1, 0, 0, 0.2, Some(0.2), 0.0),
        rank(1, 1, 0, 0, 1.7, Some(1.7), 0.0),
    ]);
    assert_eq!(over_one_beside_healthy.kv_usage_permille, 600);
    assert_eq!(over_one_beside_healthy.active_kv_permille, 600);

    let huge_cancel = summarize(vec![
        rank(0, 1, 0, 0, f64::MAX, None, 0.0),
        rank(1, 1, 0, 0, f64::MAX, None, 0.0),
        rank(2, 1, 0, 0, -f64::MAX, None, 0.0),
        rank(3, 1, 0, 0, -f64::MAX, None, 0.0),
    ]);
    assert_eq!(huge_cancel.kv_usage_permille, 500);
    assert_eq!(huge_cancel.active_kv_permille, 500);

    let single_neg = summarize(vec![rank(0, 1, 0, 0, -0.5, None, 0.0)]);
    assert_eq!(single_neg.kv_usage_permille, 0);
    let single_over = summarize(vec![rank(0, 1, 0, 0, 1.7, None, 0.0)]);
    assert_eq!(single_over.kv_usage_permille, 1_000);
}

#[test]
fn non_finite_and_negative_gen_throughput_do_not_poison_fleet_gen_rate() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -80.0, -0.0, 0.0] {
        let summary = summarize(vec![
            rank(0, 2, 0, 0, 0.1, None, 100.0),
            rank(1, 1, 0, 0, 0.1, None, bad),
        ]);
        assert_eq!(summary.gen_rate, 100, "bad={bad:?}");
    }

    let both_healthy = summarize(vec![
        rank(0, 2, 0, 0, 0.1, None, 100.0),
        rank(1, 3, 0, 0, 0.1, None, 50.0),
    ]);
    assert_eq!(both_healthy.gen_rate, 150);

    let idle_and_negative_running = summarize(vec![
        rank(0, 0, 0, 0, 0.0, None, 999.0),
        rank(1, -1, 0, 0, 0.0, None, 999.0),
        rank(2, 1, 0, 0, 0.1, None, 40.0),
    ]);
    assert_eq!(idle_and_negative_running.gen_rate, 40);

    let sub_unit = summarize(vec![rank(0, 1, 0, 0, 0.1, None, 0.5)]);
    assert_eq!(sub_unit.gen_rate, 1);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -10.0, 0.0] {
        let only_bad = summarize(vec![rank(0, 1, 0, 0, 0.1, None, bad)]);
        assert_eq!(only_bad.gen_rate, 0, "bad={bad:?}");
    }

    let overflow = summarize(vec![
        rank(0, 1, 0, 0, 0.1, None, f64::MAX),
        rank(1, 1, 0, 0, 0.1, None, f64::MAX),
    ]);
    assert_eq!(overflow.gen_rate, u32::MAX);

    let mut p0 = rank(0, 1, 0, 0, 0.1, None, 0.0);
    p0.prefill_throughput = Some(200.0);
    let mut p1 = rank(1, 1, 0, 0, 0.1, None, 0.0);
    p1.prefill_throughput = Some(300.0);
    assert_eq!(summarize(vec![p0.clone(), p1]).prefill_rate, 500);
    for bad in [f64::NAN, f64::INFINITY, -10.0, 0.0] {
        let mut bad_rank = rank(1, 1, 0, 0, 0.1, None, 0.0);
        bad_rank.prefill_throughput = Some(bad);
        assert_eq!(summarize(vec![p0.clone(), bad_rank]).prefill_rate, 0);
    }
}

#[test]
fn summary_matches_specification_independent_of_rank_order() {
    let fixture = [
        rank(0, 4, 2, 120, 0.25, Some(0.10), 80.0),
        rank(1, -1, -3, -50, f64::NAN, Some(0.70), 500.0),
        rank(2, 0, 5, 300, 1.5, Some(f64::NEG_INFINITY), 999.0),
        rank(3, 2, 0, 0, -0.5, None, f64::NAN),
        rank(4, 1, 1, 80, 0.75, Some(0.40), 20.0),
    ];

    let expected_running: u32 = fixture
        .iter()
        .filter(|r| r.num_running_reqs > 0)
        .map(|r| r.num_running_reqs as u32)
        .sum();
    let expected_queued: u32 = fixture
        .iter()
        .filter(|r| r.num_waiting_reqs > 0)
        .map(|r| r.num_waiting_reqs as u32)
        .sum();
    let expected_uncached: u32 = fixture
        .iter()
        .filter(|r| r.num_waiting_uncached_tokens > 0)
        .map(|r| r.num_waiting_uncached_tokens as u32)
        .sum();
    let expected_gen: u32 = fixture
        .iter()
        .filter(|r| {
            r.num_running_reqs > 0 && r.gen_throughput.is_finite() && r.gen_throughput > 0.0
        })
        .map(|r| r.gen_throughput as u32)
        .sum();
    let kv_valid: Vec<f64> = fixture
        .iter()
        .map(|r| r.token_usage)
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .collect();
    let expected_kv =
        ((kv_valid.iter().sum::<f64>() / kv_valid.len() as f64) * 1000.0).round() as u16;
    let active_valid: Vec<f64> = fixture
        .iter()
        .map(|r| r.active_token_usage.unwrap_or(r.token_usage))
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .collect();
    let expected_active =
        ((active_valid.iter().sum::<f64>() / active_valid.len() as f64) * 1000.0).round() as u16;

    assert_eq!(
        (
            expected_running,
            expected_queued,
            expected_uncached,
            expected_gen,
            expected_kv,
            expected_active,
        ),
        (7, 8, 500, 100, 500, 300)
    );

    for shift in 0..fixture.len() {
        let mut rotated = fixture.to_vec();
        rotated.rotate_left(shift);
        let forward = summarize(rotated.clone());
        rotated.reverse();
        let reversed = summarize(rotated);
        for summary in [forward, reversed] {
            assert_eq!(summary.running, expected_running);
            assert_eq!(summary.queued, expected_queued);
            assert_eq!(summary.waiting_uncached_tokens, expected_uncached);
            assert_eq!(summary.gen_rate, expected_gen);
            assert_eq!(summary.kv_usage_permille, expected_kv);
            assert_eq!(summary.active_kv_permille, expected_active);
        }
    }
}

#[test]
fn running_prefill_tokens_handles_none_zero_negative_multirank_rebasing_and_overflow() {
    use std::time::Duration;

    let base = *LOAD_CLOCK_ANCHOR;
    let est_rank = |dp_rank: i32, work: Option<f64>, rate: Option<f64>, at: Option<Instant>| {
        SchedulerLoadSnapshot {
            dp_rank,
            num_running_reqs: 1,
            estimated_running_prefill_tokens: work,
            estimated_prefill_token_rate: rate,
            sampled_at: at,
            ..Default::default()
        }
    };

    // Non-TokenSpeed runtimes omit estimated_running_prefill_tokens.
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&report(vec![est_rank(0, None, None, None)]), base),
        None
    );
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&report(vec![]), base),
        None
    );

    // Zero and positive single-rank values preserve exact token counts.
    assert_eq!(
        ScoredSummary::running_prefill_tokens(
            &report(vec![est_rank(0, Some(0.0), Some(8_000.0), None)]),
            base
        ),
        Some(0)
    );
    assert_eq!(
        ScoredSummary::running_prefill_tokens(
            &report(vec![est_rank(0, Some(32_000.0), None, None)]),
            base
        ),
        Some(32_000)
    );

    // Multi-rank DP sums across all ranks and rebases older ranks forward to the newest sample.
    let later = base + Duration::from_secs(1);
    let dp_ordered = report(vec![
        est_rank(0, Some(24_000.0), Some(8_000.0), Some(base)),
        est_rank(1, Some(10_000.0), Some(4_000.0), Some(later)),
    ]);
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&dp_ordered, base),
        Some(26_000)
    );
    let dp_unordered = report(vec![
        est_rank(1, Some(10_000.0), Some(4_000.0), Some(later)),
        est_rank(0, Some(24_000.0), Some(8_000.0), Some(base)),
    ]);
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&dp_unordered, base),
        Some(26_000)
    );

    // Negative or non-finite estimates or rates reject cleanly.
    for bad in [-1.0, -0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            ScoredSummary::running_prefill_tokens(
                &report(vec![est_rank(0, Some(bad), Some(8_000.0), None)]),
                base
            ),
            None,
            "bad work={bad:?}"
        );
        assert_eq!(
            ScoredSummary::running_prefill_tokens(
                &report(vec![est_rank(0, Some(1_000.0), Some(bad), None)]),
                base
            ),
            None,
            "bad rate={bad:?}"
        );
    }

    // Partial coverage, duplicate rank IDs, unverified rank width, placeholders, and rollups return None.
    assert_eq!(
        ScoredSummary::running_prefill_tokens(
            &report(vec![
                est_rank(0, Some(16_000.0), Some(8_000.0), None),
                est_rank(1, None, None, None),
            ]),
            base
        ),
        None
    );
    assert_eq!(
        ScoredSummary::running_prefill_tokens(
            &report(vec![
                est_rank(0, Some(16_000.0), None, None),
                est_rank(0, Some(8_000.0), None, None),
            ]),
            base
        ),
        None
    );
    let mut unverified = report(vec![est_rank(0, Some(16_000.0), None, None)]);
    unverified.dp_rank_count_unverified = true;
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&unverified, base),
        None
    );
    let mut missing_rank = report(vec![est_rank(0, Some(16_000.0), None, None)]);
    missing_rank.dp_rank_count = 2;
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&missing_rank, base),
        None
    );
    let mut placeholder = est_rank(0, Some(16_000.0), None, None);
    placeholder.is_placeholder = true;
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&report(vec![placeholder]), base),
        None
    );
    let mut excluded = est_rank(0, Some(16_000.0), None, None);
    excluded.verdict_excluded = true;
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&report(vec![excluded]), base),
        None
    );
    let mut rollup = est_rank(0, Some(16_000.0), None, None);
    rollup.worker = Some("http://peer:8000".into());
    assert_eq!(
        ScoredSummary::running_prefill_tokens(&report(vec![rollup]), base),
        None
    );

    // Huge finite values saturate to u32::MAX without overflow.
    assert_eq!(
        ScoredSummary::running_prefill_tokens(
            &report(vec![
                est_rank(0, Some(f64::MAX), None, None),
                est_rank(1, Some(f64::MAX), None, None),
            ]),
            base
        ),
        Some(u32::MAX)
    );
}
