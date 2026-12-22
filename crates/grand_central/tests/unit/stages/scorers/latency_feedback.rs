use super::*;
use crate::{
    document::{PolicySpec, SpecError},
    engine::view::Health,
};

fn candidate(position: u32) -> Candidate {
    Candidate {
        position,
        id: WorkerId(1_000 + u64::from(position)),
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    }
}

fn ok_outcome(
    worker: WorkerId,
    side: Side,
    ttft_micros: u32,
    duration_micros: u32,
    tokens_in: u32,
    tokens_out: u32,
) -> Outcome {
    let mut out = Outcome::reported(200, TransportClass::Ok).with_served(side, worker);
    out.ttft_micros = ttft_micros;
    out.duration_micros = duration_micros;
    out.tokens_in = tokens_in;
    out.tokens_out = tokens_out;
    out
}

fn lease_at(issued_micros: u64, tokens: u32) -> Lease {
    Lease {
        issued_micros,
        tokens,
        ..Lease::default()
    }
}

#[test]
fn cold_start_and_healthy_jitter_tie_at_one() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1), candidate(2), candidate(3)];
    let kept = [0, 1, 2, 3];
    let mut out = [0.0f32; 4];

    scorer.score(&RequestFacts::default(), &pool, &kept, &mut out);
    assert_eq!(out, [1.0; 4]);

    let lease = lease_at(1_000_000, 1_000);
    for (idx, ttft) in [25_000u32, 27_000, 29_000, 31_000].into_iter().enumerate() {
        let out_rec = ok_outcome(pool[idx].id, Side::Single, ttft, ttft + 80_000, 1_000, 10);
        scorer.on_completed(&lease, &out_rec);
        scorer.on_completed(&lease, &out_rec);
    }

    let facts = RequestFacts {
        now_micros: 1_200_000,
        ..RequestFacts::default()
    };
    scorer.score(&facts, &pool, &kept, &mut out);
    assert_eq!(out, [1.0; 4]);
}

#[test]
fn straggler_is_deprioritized_and_recovers_on_fast_outcomes_or_idle_decay() {
    let scorer = LatencyFeedback::new(0.25, 3_000, 30_000);
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let lease = lease_at(1_000_000, 1_000);
    let fast = ok_outcome(pool[1].id, Side::Single, 30_000, 110_000, 1_000, 10);
    let slow = ok_outcome(pool[0].id, Side::Single, 90_000, 330_000, 1_000, 10);
    for _ in 0..3 {
        scorer.on_completed(&lease, &fast);
        scorer.on_completed(&lease, &slow);
    }

    let facts = RequestFacts {
        now_micros: 1_500_000,
        ..RequestFacts::default()
    };
    scorer.score(&facts, &pool, &kept, &mut out);
    assert_eq!(out[1], 1.0);
    assert!(
        out[0] < 0.5,
        "3x straggler should score < 0.5, got {}",
        out[0]
    );

    // Idle decay past decay_ms brings the avoided straggler back to neutral so it can probe.
    let after_decay = RequestFacts {
        now_micros: 40_000_000,
        ..RequestFacts::default()
    };
    scorer.score(&after_decay, &pool, &kept, &mut out);
    assert_eq!(out, [1.0, 1.0]);

    // Feeding fast outcomes after recovery restores balanced scoring immediately without waiting.
    let heal_lease = lease_at(2_000_000, 1_000);
    let healed = ok_outcome(pool[0].id, Side::Single, 30_000, 110_000, 1_000, 10);
    for _ in 0..10 {
        scorer.on_completed(&heal_lease, &healed);
    }
    let after_heal = RequestFacts {
        now_micros: 2_200_000,
        ..RequestFacts::default()
    };
    scorer.score(&after_heal, &pool, &kept, &mut out);
    assert_eq!(out, [1.0, 1.0]);
}

#[test]
fn transport_failure_penalizes_immediately_decays_and_clears_on_success() {
    let scorer = LatencyFeedback::new(0.25, 3_000, 30_000);
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let failed =
        Outcome::reported(502, TransportClass::ConnectFailed).with_served(Side::Single, pool[0].id);
    scorer.on_completed(&lease_at(1_000_000, 100), &failed);

    // Immediately after failure: worker 0 scores 0.0, worker 1 stays 1.0.
    let at_fail = RequestFacts {
        now_micros: 1_000_000,
        ..RequestFacts::default()
    };
    scorer.score(&at_fail, &pool, &kept, &mut out);
    assert_eq!(out, [0.0, 1.0]);

    // Halfway through 3000ms window: partial recovery (~0.5).
    let halfway = RequestFacts {
        now_micros: 2_500_000,
        ..RequestFacts::default()
    };
    scorer.score(&halfway, &pool, &kept, &mut out);
    assert!((out[0] - 0.5).abs() < 0.02, "got {}", out[0]);
    assert_eq!(out[1], 1.0);

    // Past failure_penalty_ms: fully recovered.
    let expired = RequestFacts {
        now_micros: 4_100_000,
        ..RequestFacts::default()
    };
    scorer.score(&expired, &pool, &kept, &mut out);
    assert_eq!(out, [1.0, 1.0]);

    // Second failure cleared immediately by a single successful completion.
    scorer.on_completed(&lease_at(5_000_000, 100), &failed);
    let at_second = RequestFacts {
        now_micros: 5_000_000,
        ..RequestFacts::default()
    };
    scorer.score(&at_second, &pool, &kept, &mut out);
    assert_eq!(out[0], 0.0);

    let ok = ok_outcome(pool[0].id, Side::Single, 30_000, 100_000, 1_000, 10);
    scorer.on_completed(&lease_at(5_050_000, 1_000), &ok);
    scorer.score(
        &RequestFacts {
            now_micros: 5_200_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(out, [1.0, 1.0]);
}

#[test]
fn client_errors_and_cancellations_do_not_penalize_worker() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let client_err =
        Outcome::reported(400, TransportClass::ClientError).with_served(Side::Single, pool[0].id);
    let cancelled =
        Outcome::reported(499, TransportClass::Cancelled).with_served(Side::Single, pool[0].id);
    scorer.on_completed(&lease_at(1_000_000, 100), &client_err);
    scorer.on_completed(&lease_at(1_000_000, 100), &cancelled);

    assert_eq!(scorer.tracked_workers(), 0);
    scorer.score(
        &RequestFacts {
            now_micros: 1_000_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(out, [1.0, 1.0]);
}

#[test]
fn duration_only_http_outcomes_and_pd_sides_detect_stragglers() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];
    let lease = lease_at(1_000_000, 50);

    // HTTP outcomes set duration_micros without ttft_micros.
    let slow_http = ok_outcome(pool[0].id, Side::Single, 0, 250_000, 50, 4);
    let fast_http = ok_outcome(pool[1].id, Side::Single, 0, 10_000, 50, 4);
    scorer.on_completed(&lease, &slow_http);
    scorer.on_completed(&lease, &fast_http);

    scorer.score(
        &RequestFacts {
            now_micros: 1_300_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(out[1], 1.0);
    assert!(
        out[0] < 0.2,
        "25x slower HTTP worker should score < 0.2, got {}",
        out[0]
    );

    // Prefill-only side with cached tokens normalizes by uncached tokens.
    let pd = LatencyFeedback::default();
    let mut slow_p = ok_outcome(pool[0].id, Side::Prefill, 120_000, 120_000, 1_000, 0);
    slow_p.tokens_cached = 500;
    let mut fast_p = ok_outcome(pool[1].id, Side::Prefill, 30_000, 30_000, 1_000, 0);
    fast_p.tokens_cached = 500;
    pd.on_completed(&lease, &slow_p);
    pd.on_completed(&lease, &fast_p);
    pd.score(
        &RequestFacts {
            now_micros: 1_300_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(out[1], 1.0);
    assert!(
        out[0] < 0.4,
        "4x slower prefill worker should score < 0.4, got {}",
        out[0]
    );
}

#[test]
fn membership_cleanup_prevents_leaks_and_table_is_bounded() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1), candidate(2)];
    let lease = lease_at(1_000_000, 100);
    for c in &pool {
        let out = ok_outcome(c.id, Side::Single, 20_000, 80_000, 100, 4);
        scorer.on_completed(&lease, &out);
    }
    assert_eq!(scorer.tracked_workers(), 3);

    scorer.on_membership(&Membership::Removed(pool[0].id));
    assert_eq!(scorer.tracked_workers(), 2);

    scorer.on_membership(&Membership::replaced(pool[1].id, WorkerId(9_999)));
    assert_eq!(scorer.tracked_workers(), 1);

    scorer.on_membership(&Membership::Snapshot(&[]));
    assert_eq!(scorer.tracked_workers(), 0);

    // Unbounded churn without membership events stays capped at FEEDBACK_MAX_WORKERS.
    for i in 1..=(FEEDBACK_MAX_WORKERS as u64 + 256) {
        let out = ok_outcome(WorkerId(i), Side::Single, 10_000, 20_000, 10, 2);
        scorer.on_completed(&lease_at(i * 1_000, 10), &out);
    }
    assert!(
        scorer.tracked_workers() <= FEEDBACK_MAX_WORKERS,
        "tracked {} > cap {}",
        scorer.tracked_workers(),
        FEEDBACK_MAX_WORKERS
    );
}

#[test]
fn malformed_and_extreme_outcomes_never_panic_or_produce_nan() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    // WorkerId(0) is ignored.
    let zero_id = Outcome::reported(200, TransportClass::Ok);
    scorer.on_completed(&Lease::default(), &zero_id);
    assert_eq!(scorer.tracked_workers(), 0);

    // Zero tokens, tokens_cached > tokens_in, ttft > duration, u32::MAX durations, u64::MAX clocks.
    let mut extreme = ok_outcome(pool[0].id, Side::Single, u32::MAX, 0, 0, 0);
    extreme.tokens_cached = u32::MAX;
    scorer.on_completed(&lease_at(u64::MAX, u32::MAX), &extreme);

    let max_dur = ok_outcome(pool[1].id, Side::Single, 1, u32::MAX, 0, 1);
    scorer.on_completed(&lease_at(u64::MAX, 0), &max_dur);

    for now in [0u64, 1_000_000, u64::MAX] {
        scorer.score(
            &RequestFacts {
                now_micros: now,
                ..RequestFacts::default()
            },
            &pool,
            &kept,
            &mut out,
        );
        for v in out {
            assert!(v.is_finite() && (0.0..=1.0).contains(&v), "bad score {v}");
        }
    }
}

#[test]
fn spec_validation_accepts_valid_params_and_refuses_invalid() {
    let valid = |entry: &str| {
        let yaml = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    score: [{entry}]\n    pick: best\n"
        );
        let spec: PolicySpec = serde_yaml::from_str(&yaml).expect("parses");
        spec.validate()
    };

    assert!(valid("latency-feedback").is_ok());
    assert!(valid(
        "{latency-feedback: {weight: 2.0, alpha: 0.5, failure_penalty_ms: 0, decay_ms: 0}}"
    )
    .is_ok());
    assert!(valid(
        "{latency-feedback: {alpha: 1.0, failure_penalty_ms: 300000, decay_ms: 3600000}}"
    )
    .is_ok());

    for (bad, field) in [
        ("{latency-feedback: {alpha: 0.0}}", "alpha"),
        ("{latency-feedback: {alpha: -0.1}}", "alpha"),
        ("{latency-feedback: {alpha: 1.1}}", "alpha"),
        (
            "{latency-feedback: {failure_penalty_ms: 300001}}",
            "failure_penalty_ms",
        ),
        ("{latency-feedback: {decay_ms: 3600001}}", "decay_ms"),
    ] {
        let err = valid(bad).expect_err(bad);
        assert!(
            matches!(err, SpecError::BadField { ref path, .. } if path.ends_with(field)),
            "{bad}: {err}"
        );
    }

    let unknown: Result<PolicySpec, _> = serde_yaml::from_str(
        "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    score: [{latency-feedback: {bogus: 1}}]\n    pick: best\n",
    );
    assert!(unknown.is_err());
}
