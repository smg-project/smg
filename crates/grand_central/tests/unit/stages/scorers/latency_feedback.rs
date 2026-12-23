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

#[test]
fn prefix_cache_hits_and_short_prompts_keep_fast_worker_at_one() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1), candidate(2), candidate(3)];
    let kept = [0, 1, 2, 3];
    let mut out = [0.0f32; 4];

    let lease = lease_at(1_000_000, 1_000);
    for c in &pool {
        let warm = ok_outcome(c.id, Side::Single, 30_000, 120_000, 1_000, 10);
        for _ in 0..3 {
            scorer.on_completed(&lease, &warm);
        }
    }

    let facts = RequestFacts {
        now_micros: 1_200_000,
        ..RequestFacts::default()
    };
    scorer.score(&facts, &pool, &kept, &mut out);
    assert_eq!(out, [1.0; 4]);

    let mut partial_hit = ok_outcome(pool[0].id, Side::Single, 15_000, 105_000, 1_000, 10);
    partial_hit.tokens_cached = 990;
    for _ in 0..10 {
        scorer.on_completed(&lease, &partial_hit);
        scorer.score(&facts, &pool, &kept, &mut out);
        assert_eq!(out, [1.0; 4], "990/1000 cache hit penalized fast worker");
    }

    let mut full_hit = ok_outcome(pool[0].id, Side::Single, 10_000, 100_000, 1_000, 10);
    full_hit.tokens_cached = 1_000;
    for _ in 0..10 {
        scorer.on_completed(&lease, &full_hit);
        scorer.score(&facts, &pool, &kept, &mut out);
        assert_eq!(out, [1.0; 4], "1000/1000 cache hit penalized fast worker");
    }

    let short = ok_outcome(pool[0].id, Side::Single, 15_000, 105_000, 50, 10);
    scorer.on_completed(&lease, &short);
    scorer.score(&facts, &pool, &kept, &mut out);
    assert_eq!(out, [1.0; 4], "short prompt penalized fast worker");
}

#[test]
fn mixed_prompt_lengths_on_identical_workers_tie_at_one() {
    let scorer = LatencyFeedback::default();
    let pool: [Candidate; 16] = std::array::from_fn(|i| candidate(i as u32));
    let kept: [u32; 16] = std::array::from_fn(|i| i as u32);
    let mut out = [0.0f32; 16];

    let mut rng: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_unit = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let (log_min, log_max) = (50.0f64.ln(), 5_000.0f64.ln());

    for step in 0..400usize {
        let idx = step % pool.len();
        let u = next_unit();
        let tokens_in = (log_min + u * (log_max - log_min)).exp().round() as u32;
        let ttft = 15_000 + 30 * tokens_in;
        let rec = ok_outcome(
            pool[idx].id,
            Side::Single,
            ttft,
            ttft + 90_000,
            tokens_in,
            10,
        );
        scorer.on_completed(&lease_at(1_000_000, tokens_in), &rec);

        if step >= 64 {
            let facts = RequestFacts {
                now_micros: 1_500_000,
                ..RequestFacts::default()
            };
            scorer.score(&facts, &pool, &kept, &mut out);
            assert_eq!(out, [1.0; 16], "step {step} broke healthy 1.0 tie");
        }
    }
}

#[test]
fn short_output_duration_fallback_does_not_penalize_healthy_worker() {
    let pool = [candidate(0), candidate(1), candidate(2), candidate(3)];
    let kept = [0, 1, 2, 3];
    let mut out = [0.0f32; 4];
    let facts = RequestFacts {
        now_micros: 1_500_000,
        ..RequestFacts::default()
    };

    // Mixed streaming warm-up followed by short-output ttft == 0 fallbacks.
    let mixed = LatencyFeedback::default();
    for c in &pool {
        let stream = ok_outcome(c.id, Side::Single, 45_000, 135_000, 1_000, 10);
        for _ in 0..3 {
            mixed.on_completed(&lease_at(1_000_000, 1_000), &stream);
        }
    }
    for (tokens_in, tokens_out, dur) in
        [(1_000, 4, 75_000), (2_000, 4, 105_000), (1_000, 1, 45_000)]
    {
        let fallback = ok_outcome(pool[0].id, Side::Single, 0, dur, tokens_in, tokens_out);
        for _ in 0..5 {
            mixed.on_completed(&lease_at(1_000_000, tokens_in), &fallback);
            mixed.score(&facts, &pool, &kept, &mut out);
            assert_eq!(
                out, [1.0; 4],
                "fallback (in={tokens_in}, out={tokens_out}, dur={dur}) penalized healthy worker"
            );
        }
    }

    // Pure non-streaming HTTP fleet: long output warm-up + short output (tokens_out == 4).
    let http_only = LatencyFeedback::default();
    for c in &pool {
        let long_http = ok_outcome(c.id, Side::Single, 0, 675_000, 1_000, 64);
        for _ in 0..3 {
            http_only.on_completed(&lease_at(1_000_000, 1_000), &long_http);
        }
    }
    let short_http = ok_outcome(pool[0].id, Side::Single, 0, 75_000, 1_000, 4);
    for _ in 0..5 {
        http_only.on_completed(&lease_at(1_000_000, 1_000), &short_http);
        http_only.score(&facts, &pool, &kept, &mut out);
        assert_eq!(out, [1.0; 4], "short HTTP output penalized healthy worker");
    }
}

#[test]
fn default_matches_associated_constants() {
    let from_default = LatencyFeedback::default();
    let from_consts = LatencyFeedback::new(
        LatencyFeedback::DEFAULT_ALPHA,
        LatencyFeedback::DEFAULT_FAILURE_PENALTY_MS,
        LatencyFeedback::DEFAULT_DECAY_MS,
    );
    assert_eq!(from_default.alpha.to_bits(), from_consts.alpha.to_bits());
    assert_eq!(from_default.fail_us, from_consts.fail_us);
    assert_eq!(from_default.decay_us, from_consts.decay_us);
}

#[test]
fn expired_tpot_not_revived_by_single_token_prefill_sample() {
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    for alpha in [LatencyFeedback::DEFAULT_ALPHA, 1.0] {
        let scorer = LatencyFeedback::new(alpha, 3_000, 30_000);
        let init = lease_at(1_000_000, 1_000);
        let fast = ok_outcome(pool[1].id, Side::Single, 30_000, 120_000, 1_000, 10);
        let slow_decode = ok_outcome(pool[0].id, Side::Single, 30_000, 300_000, 1_000, 10);
        for _ in 0..3 {
            scorer.on_completed(&init, &fast);
            scorer.on_completed(&init, &slow_decode);
        }
        scorer.score(
            &RequestFacts {
                now_micros: 1_500_000,
                ..RequestFacts::default()
            },
            &pool,
            &kept,
            &mut out,
        );
        assert!(
            out[0] < 0.5,
            "alpha={alpha}: 3x decode straggler should start penalized, got {}",
            out[0]
        );

        scorer.on_completed(&lease_at(39_500_000, 1_000), &fast);
        scorer.score(
            &RequestFacts {
                now_micros: 40_000_000,
                ..RequestFacts::default()
            },
            &pool,
            &kept,
            &mut out,
        );
        assert_eq!(out, [1.0, 1.0], "alpha={alpha}: straggler should decay");

        let one_tok = ok_outcome(pool[0].id, Side::Single, 30_000, 40_000, 1_000, 1);
        scorer.on_completed(&lease_at(40_000_000, 1_000), &one_tok);
        scorer.score(
            &RequestFacts {
                now_micros: 40_100_000,
                ..RequestFacts::default()
            },
            &pool,
            &kept,
            &mut out,
        );
        assert_eq!(
            out,
            [1.0, 1.0],
            "alpha={alpha}: 1-token prefill sample revived expired TPOT penalty"
        );
    }

    let baseline = LatencyFeedback::new(1.0, 3_000, 30_000);
    let old_fast = ok_outcome(pool[0].id, Side::Single, 30_000, 66_000, 1_000, 10);
    baseline.on_completed(&lease_at(1_000_000, 1_000), &old_fast);
    let one_tok = ok_outcome(pool[0].id, Side::Single, 30_000, 40_000, 1_000, 1);
    let fresh_peer = ok_outcome(pool[1].id, Side::Single, 30_000, 120_000, 1_000, 10);
    baseline.on_completed(&lease_at(40_000_000, 1_000), &one_tok);
    baseline.on_completed(&lease_at(40_000_000, 1_000), &fresh_peer);
    baseline.score(
        &RequestFacts {
            now_micros: 40_200_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(
        out,
        [1.0, 1.0],
        "expired TPOT must be excluded from the baseline median"
    );
}

#[test]
fn recovered_straggler_serving_cached_hits_recovers_within_decay_ms() {
    let scorer = LatencyFeedback::new(0.25, 3_000, 30_000);
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let init = lease_at(1_000_000, 1_000);
    let fast = ok_outcome(pool[1].id, Side::Single, 30_000, 110_000, 1_000, 10);
    let slow = ok_outcome(pool[0].id, Side::Single, 90_000, 330_000, 1_000, 10);
    for _ in 0..3 {
        scorer.on_completed(&init, &fast);
        scorer.on_completed(&init, &slow);
    }
    scorer.score(
        &RequestFacts {
            now_micros: 1_500_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert!(
        out[0] < 0.5,
        "3x straggler should start penalized, got {}",
        out[0]
    );

    let mut cached_hit = ok_outcome(pool[0].id, Side::Single, 15_000, 95_000, 1_000, 10);
    cached_hit.tokens_cached = 990;
    for sec in 2..=31u64 {
        let lease = lease_at(sec * 1_000_000, 1_000);
        scorer.on_completed(&lease, &fast);
        scorer.on_completed(&lease, &cached_hit);
    }
    for now in [31_000_000u64, 31_500_000] {
        scorer.score(
            &RequestFacts {
                now_micros: now,
                ..RequestFacts::default()
            },
            &pool,
            &kept,
            &mut out,
        );
        assert_eq!(
            out,
            [1.0, 1.0],
            "recovered straggler serving 990/1000 cache hits stayed penalized at now={now}"
        );
    }
}

#[test]
fn one_token_pd_decode_with_measured_ttft_skips_tpot_fallback() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let warm_lease = lease_at(1_000_000, 1_000);
    for c in &pool {
        let decode = ok_outcome(c.id, Side::Decode, 30_000, 120_000, 1_000, 10);
        for _ in 0..3 {
            scorer.on_completed(&warm_lease, &decode);
        }
    }

    let one_tok_pd = ok_outcome(pool[0].id, Side::Decode, 120_000, 130_000, 1_000, 1);
    for _ in 0..3 {
        scorer.on_completed(&lease_at(1_200_000, 1_000), &one_tok_pd);
        scorer.score(
            &RequestFacts {
                now_micros: 1_500_000,
                ..RequestFacts::default()
            },
            &pool,
            &kept,
            &mut out,
        );
        assert_eq!(
            out,
            [1.0, 1.0],
            "1-token PD decode with measured TTFT charged prefill wait as TPOT"
        );
    }

    let missing_ttft = LatencyFeedback::default();
    let slow_no_ttft = ok_outcome(pool[0].id, Side::Decode, 0, 250_000, 1_000, 1);
    let fast_no_ttft = ok_outcome(pool[1].id, Side::Decode, 0, 10_000, 1_000, 1);
    missing_ttft.on_completed(&warm_lease, &slow_no_ttft);
    missing_ttft.on_completed(&warm_lease, &fast_no_ttft);
    missing_ttft.score(
        &RequestFacts {
            now_micros: 1_500_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(
        out,
        [1.0, 1.0],
        "ttft==0 PD decode skips unmeasured-TTFT TPOT fallback"
    );

    let streaming_pd = LatencyFeedback::default();
    let slow_stream = ok_outcome(pool[0].id, Side::Decode, 30_000, 300_000, 1_000, 10);
    let fast_stream = ok_outcome(pool[1].id, Side::Decode, 30_000, 120_000, 1_000, 10);
    for _ in 0..3 {
        streaming_pd.on_completed(&warm_lease, &slow_stream);
        streaming_pd.on_completed(&warm_lease, &fast_stream);
    }
    streaming_pd.score(
        &RequestFacts {
            now_micros: 1_500_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(out[1], 1.0);
    assert!(
        out[0] < 0.5,
        "streaming PD decode straggler with measured TTFT should be penalized, got {}",
        out[0]
    );
}

#[test]
fn two_worker_duration_fallback_ties_with_streaming_peer() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];
    let facts = RequestFacts {
        now_micros: 1_500_000,
        ..RequestFacts::default()
    };

    for c in &pool {
        let stream = ok_outcome(c.id, Side::Single, 45_000, 135_000, 1_000, 10);
        for _ in 0..3 {
            scorer.on_completed(&lease_at(1_000_000, 1_000), &stream);
        }
    }

    for (tokens_in, tokens_out, dur) in
        [(1_000, 4, 75_000), (2_000, 4, 105_000), (1_000, 1, 45_000)]
    {
        let fallback = ok_outcome(pool[0].id, Side::Single, 0, dur, tokens_in, tokens_out);
        for _ in 0..5 {
            scorer.on_completed(&lease_at(1_000_000, tokens_in), &fallback);
            scorer.score(&facts, &pool, &kept, &mut out);
            assert_eq!(
                out,
                [1.0, 1.0],
                "2-worker fallback (in={tokens_in}, out={tokens_out}, dur={dur}) broke tie"
            );
        }
    }
}

#[test]
fn parallel_pd_decode_fallback_short_and_long_outputs_tie_at_one() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let short_reply = ok_outcome(pool[0].id, Side::Decode, 0, 75_000, 1_000, 4);
    let long_reply = ok_outcome(pool[1].id, Side::Decode, 0, 675_000, 1_000, 64);
    scorer.on_completed(&lease_at(1_600_000, 1_000), &short_reply);
    scorer.on_completed(&lease_at(1_000_000, 1_000), &long_reply);

    let facts = RequestFacts {
        now_micros: 1_675_000,
        ..RequestFacts::default()
    };
    scorer.score(&facts, &pool, &kept, &mut out);
    assert_eq!(
        out,
        [1.0, 1.0],
        "non-streaming parallel PD decoders serving 4 vs 64 outputs should tie at 1.0"
    );
}

#[test]
fn parallel_pd_decode_fallback_mixed_prompts_and_long_prompt_tie_at_one() {
    let pool: [Candidate; 16] = std::array::from_fn(|i| candidate(i as u32));
    let kept: [u32; 16] = std::array::from_fn(|i| i as u32);
    let mut out = [0.0f32; 16];

    let warmed = LatencyFeedback::default();
    let warm_lease = lease_at(1_000_000, 1_000);
    for c in &pool {
        let stream = ok_outcome(c.id, Side::Decode, 30_000, 120_000, 1_000, 10);
        for _ in 0..3 {
            warmed.on_completed(&warm_lease, &stream);
        }
    }
    let long_prompt_one_out = ok_outcome(pool[0].id, Side::Decode, 0, 165_000, 5_000, 1);
    warmed.on_completed(&lease_at(1_200_000, 5_000), &long_prompt_one_out);
    warmed.score(
        &RequestFacts {
            now_micros: 1_500_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(
        out, [1.0; 16],
        "5000-token 1-output non-streaming PD decode penalized warmed 10ms TPOT worker"
    );

    let mixed = LatencyFeedback::default();
    let mut rng: u64 = 0x5EED_CAFE_8765_4321;
    let mut next_unit = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let (log_min, log_max) = (50.0f64.ln(), 5_000.0f64.ln());

    for step in 0..400usize {
        let idx = step % pool.len();
        let u = next_unit();
        let tokens_in = (log_min + u * (log_max - log_min)).exp().round() as u32;
        let tokens_out = 1 + (next_unit() * 8.0).floor().min(7.0) as u32;
        let dur = 15_000 + 30 * tokens_in + (tokens_out - 1) * 10_000;
        let rec = ok_outcome(pool[idx].id, Side::Decode, 0, dur, tokens_in, tokens_out);
        mixed.on_completed(&lease_at(1_000_000, tokens_in), &rec);

        if step >= 64 {
            let facts = RequestFacts {
                now_micros: 1_500_000,
                ..RequestFacts::default()
            };
            mixed.score(&facts, &pool, &kept, &mut out);
            assert_eq!(
                out, [1.0; 16],
                "step {step} (in={tokens_in}, out={tokens_out}, dur={dur}) broke PD decode 1.0 tie"
            );
        }
    }
}

#[test]
fn sequential_pd_decode_without_ttft_does_not_prefer_slower_decoder() {
    let scorer = LatencyFeedback::new(LatencyFeedback::DEFAULT_ALPHA, 3_000, 0);
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let mut fast_hits = ok_outcome(pool[0].id, Side::Decode, 0, 50_000, 4_096, 4);
    fast_hits.tokens_cached = 3_840;
    let slow_cold = ok_outcome(pool[1].id, Side::Decode, 0, 100_000, 4_096, 4);
    let lease = lease_at(1_000_000, 4_096);
    scorer.on_completed(&lease, &fast_hits);
    scorer.on_completed(&lease, &slow_cold);

    scorer.score(
        &RequestFacts {
            now_micros: 1_200_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(
        out,
        [1.0, 1.0],
        "non-streaming sequential PD decode must not prefer the slower 100ms decoder over 50ms with prefill hits"
    );
}

#[test]
fn http_pd_decode_with_unavailable_cached_counts_ties_at_one() {
    let scorer = LatencyFeedback::default();
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    let cold = ok_outcome(pool[0].id, Side::Decode, 0, 65_000, 1_024, 3);
    let unread_hits = ok_outcome(pool[1].id, Side::Decode, 0, 65_000, 4_096, 3);
    scorer.on_completed(&lease_at(1_000_000, 1_024), &cold);
    scorer.on_completed(&lease_at(1_000_000, 4_096), &unread_hits);

    scorer.score(
        &RequestFacts {
            now_micros: 1_200_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(
        out,
        [1.0, 1.0],
        "HTTP PD decodes with unavailable cached counts must tie at 1.0"
    );
}

#[test]
fn reordered_indexed_generate_batch_with_zero_tokens_in_ties_at_one() {
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];

    for side in [Side::Decode, Side::Single] {
        for tokens_out in [4, 0] {
            let scorer = LatencyFeedback::default();
            let first_short = ok_outcome(pool[0].id, side, 0, 100_000, 0, tokens_out);
            let first_long = ok_outcome(pool[1].id, side, 0, 100_000, 0, tokens_out);
            scorer.on_completed(&lease_at(1_000_000, 256), &first_short);
            scorer.on_completed(&lease_at(1_000_000, 4_096), &first_long);

            scorer.score(
                &RequestFacts {
                    now_micros: 1_200_000,
                    ..RequestFacts::default()
                },
                &pool,
                &kept,
                &mut out,
            );
            assert_eq!(
                out,
                [1.0, 1.0],
                "side={side:?}, tokens_out={tokens_out}: reordered indexed /generate batch with tokens_in==0 broke 1.0 tie"
            );
        }
    }
}

#[test]
fn uncounted_http_outcomes_with_different_output_lengths_tie_at_one() {
    let pool = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];
    let lease = lease_at(1_000_000, 1_000);

    for side in [Side::Single, Side::Decode] {
        let scorer = LatencyFeedback::default();
        let long_reply = ok_outcome(pool[0].id, side, 0, 45_000 + 199 * 10_000, 0, 0);
        let short_reply = ok_outcome(pool[1].id, side, 0, 45_000 + 19 * 10_000, 0, 0);
        scorer.on_completed(&lease, &long_reply);
        scorer.on_completed(&lease, &short_reply);

        scorer.score(
            &RequestFacts {
                now_micros: 3_100_000,
                ..RequestFacts::default()
            },
            &pool,
            &kept,
            &mut out,
        );
        assert_eq!(
            out,
            [1.0, 1.0],
            "side={side:?}: equally fast workers with 200 vs 20 uncounted HTTP tokens broke 1.0 tie"
        );
    }

    let prefill = LatencyFeedback::default();
    let slow_p = ok_outcome(pool[0].id, Side::Prefill, 0, 135_000, 1_000, 0);
    let fast_p = ok_outcome(pool[1].id, Side::Prefill, 0, 45_000, 1_000, 0);
    prefill.on_completed(&lease, &slow_p);
    prefill.on_completed(&lease, &fast_p);
    prefill.score(
        &RequestFacts {
            now_micros: 1_200_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept,
        &mut out,
    );
    assert_eq!(out[1], 1.0);
    assert!(
        out[0] < 0.5,
        "duration-only 3x Side::Prefill straggler should score < 0.5, got {}",
        out[0]
    );
}

#[test]
fn unmeasured_completions_clear_failures_without_inserting_or_evicting_slots() {
    let empty = LatencyFeedback::default();
    let lease = lease_at(1_000_000, 1_000);
    empty.on_completed(
        &lease,
        &ok_outcome(WorkerId(1), Side::Decode, 0, 80_000, 1_000, 4),
    );
    empty.on_completed(
        &lease,
        &ok_outcome(WorkerId(2), Side::Single, 0, 80_000, 0, 0),
    );
    let mut cached_one = ok_outcome(WorkerId(3), Side::Single, 20_000, 30_000, 1_000, 1);
    cached_one.tokens_cached = 990;
    empty.on_completed(&lease, &cached_one);
    assert_eq!(
        empty.tracked_workers(),
        0,
        "unmeasured successful completions must not allocate empty slots"
    );

    let full = LatencyFeedback::default();
    let slow = ok_outcome(WorkerId(1), Side::Single, 90_000, 330_000, 1_000, 10);
    full.on_completed(&lease_at(1_000_000, 1_000), &slow);
    for id in 2..=(FEEDBACK_MAX_WORKERS as u64) {
        let fast = ok_outcome(WorkerId(id), Side::Single, 30_000, 110_000, 1_000, 10);
        full.on_completed(&lease_at(2_000_000 + id, 1_000), &fast);
    }
    assert_eq!(full.tracked_workers(), FEEDBACK_MAX_WORKERS);

    for extra in 10_000u64..10_016 {
        let side = if extra % 2 == 0 {
            Side::Decode
        } else {
            Side::Single
        };
        let (tin, tout) = if side == Side::Decode {
            (1_000, 4)
        } else {
            (0, 0)
        };
        let rec = ok_outcome(WorkerId(extra), side, 0, 100_000, tin, tout);
        full.on_completed(&lease_at(2_100_000, 1_000), &rec);
    }
    assert_eq!(
        full.tracked_workers(),
        FEEDBACK_MAX_WORKERS,
        "unmeasured completions must not evict valid feedback at capacity"
    );
    let mut pool = [candidate(0), candidate(1)];
    pool[0].id = WorkerId(1);
    pool[1].id = WorkerId(2);
    let mut out = [0.0f32; 2];
    full.score(
        &RequestFacts {
            now_micros: 2_200_000,
            ..RequestFacts::default()
        },
        &pool,
        &[0, 1],
        &mut out,
    );
    assert!(
        out[0] < 0.5,
        "eviction must not have discarded tracked straggler feedback, got {}",
        out[0]
    );

    for (side, tin, tout) in [(Side::Decode, 1_000, 4), (Side::Single, 0, 0)] {
        let scorer = LatencyFeedback::new(0.25, 3_000, 30_000);
        let pair = [candidate(0), candidate(1)];
        let failed =
            Outcome::reported(502, TransportClass::ConnectFailed).with_served(side, pair[0].id);
        scorer.on_completed(&lease_at(1_000_000, 1_000), &failed);
        scorer.score(
            &RequestFacts {
                now_micros: 1_000_000,
                ..RequestFacts::default()
            },
            &pair,
            &[0, 1],
            &mut out,
        );
        assert_eq!(out, [0.0, 1.0]);

        let ok = ok_outcome(pair[0].id, side, 0, 80_000, tin, tout);
        scorer.on_completed(&lease_at(1_050_000, 1_000), &ok);
        scorer.score(
            &RequestFacts {
                now_micros: 1_200_000,
                ..RequestFacts::default()
            },
            &pair,
            &[0, 1],
            &mut out,
        );
        assert_eq!(
            out,
            [1.0, 1.0],
            "side={side:?}: unmeasured success must clear an existing failure streak"
        );
        assert_eq!(scorer.tracked_workers(), 1);
    }
}

#[test]
fn counted_prompt_only_singles_record_prefill_latency() {
    let scorer = LatencyFeedback::new(LatencyFeedback::DEFAULT_ALPHA, 3_000, 0);
    let pair = [candidate(0), candidate(1)];
    let kept = [0, 1];
    let mut out = [0.0f32; 2];
    let lease = lease_at(1_000_000, 1_000);

    let fast = ok_outcome(pair[0].id, Side::Single, 0, 45_000, 1_000, 0);
    let slow = ok_outcome(pair[1].id, Side::Single, 0, 135_000, 1_000, 0);
    scorer.on_completed(&lease, &fast);
    scorer.on_completed(&lease, &slow);
    scorer.score(
        &RequestFacts {
            now_micros: 1_200_000,
            ..RequestFacts::default()
        },
        &pair,
        &kept,
        &mut out,
    );
    assert_eq!(out[0], 1.0);
    assert!(
        (out[1] - 0.45).abs() < 1e-6,
        "1,000-token prompt-only Single 45 ms vs 135 ms should score [1.0, 0.45], got {out:?}"
    );

    let fleet = LatencyFeedback::default();
    let pool: Vec<Candidate> = (0..16).map(candidate).collect();
    let kept_all: Vec<u32> = (0..16).collect();
    let mut scores = vec![0.0f32; 16];
    let mut rng: u64 = 0x5eed_cafe_1234_5678;
    let mut now = 1_000_000u64;
    for step in 0..320u64 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
        let tokens = (50.0 * (100.0_f64).powf(u)).round() as u32;
        let dur = 15_000 + tokens * 30;
        let idx = (step % 16) as usize;
        let rec = ok_outcome(pool[idx].id, Side::Single, 0, dur, tokens, 0);
        fleet.on_completed(&lease_at(now, tokens), &rec);
        now += 25_000;
        fleet.score(
            &RequestFacts {
                now_micros: now,
                ..RequestFacts::default()
            },
            &pool,
            &kept_all,
            &mut scores,
        );
        assert!(
            scores.iter().all(|&s| s == 1.0),
            "step {step}: identical embedding workers must tie at 1.0, got {scores:?}"
        );
    }

    for _ in 0..16 {
        let straggler = ok_outcome(
            pool[0].id,
            Side::Single,
            0,
            3 * (15_000 + 1_000 * 30),
            1_000,
            0,
        );
        fleet.on_completed(&lease_at(now, 1_000), &straggler);
        now += 25_000;
    }
    fleet.score(
        &RequestFacts {
            now_micros: now,
            ..RequestFacts::default()
        },
        &pool,
        &kept_all,
        &mut scores,
    );
    assert!(
        scores[0] < 0.5,
        "3x prompt-only Single straggler must score < 0.5, got {}",
        scores[0]
    );
    assert!(scores[1..].iter().all(|&s| s == 1.0));
}
