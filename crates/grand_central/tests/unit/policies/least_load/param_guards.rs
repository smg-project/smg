//! Non-finite and out-of-range parameter guard tests for `LeastLoad`.

use super::*;

fn loaded(position: u32, queued_tokens: u32, active_kv_permille: u16) -> Candidate {
    let mut row = candidate(position, 0);
    row.role = Role::Single;
    row.load = Some(LoadRow {
        active_kv_permille,
        ..report(0, queued_tokens)
    });
    row
}

fn unreported(position: u32, in_flight: u32) -> Candidate {
    let mut row = candidate(position, in_flight);
    row.role = Role::Single;
    row.load = None;
    row
}

#[test]
fn non_finite_or_non_positive_default_throughput_clamps_to_one_and_preserves_queue_order() {
    let sent = || Arc::new(DispatchCredit::new(SentSettings::default()));
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0, -50.0] {
        let via_new = LeastLoad::new(0.15, 128, bad);
        assert_eq!(via_new.default_throughput, 1.0, "new({bad:?})");
        let via_profile = LeastLoad::of_profile(0.15, 128, bad, sent());
        assert_eq!(via_profile.default_throughput, 1.0, "of_profile({bad:?})");
    }

    let facts = RequestFacts::default();
    let ll = LeastLoad::new(0.15, 128, f32::INFINITY);

    // Pair path (`reported_pair`): clamped throughput keeps unequal queues strictly ordered.
    let pair_rows = [loaded(0, 100, 0), loaded(1, 5_000, 0)];
    let mut pair_out = [0.0f32; 2];
    ll.score(&facts, &pair_rows, &kept(2), &mut pair_out);
    assert_eq!(pair_out, [1.0, 0.0]);

    // Walk + `cost_pending` (`unreported_cost`): less-loaded reported and pending workers win.
    let pool = [
        loaded(0, 100, 0),
        loaded(1, 5_000, 0),
        unreported(2, 1),
        unreported(3, 8),
    ];
    let mut out = [0.0f32; 4];
    ll.score(&facts, &pool, &kept(4), &mut out);
    assert!(out.iter().all(|s| s.is_finite()), "scores={out:?}");
    assert!(out[0] > out[1], "reported queue ordering broken: {out:?}");
    assert!(
        out[2] > out[3],
        "unreported in-flight ordering broken: {out:?}"
    );
}

#[test]
fn non_finite_or_negative_kv_pressure_weight_clamps_to_positive_zero() {
    let sent = || Arc::new(DispatchCredit::new(SentSettings::default()));
    for bad in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        -f32::MIN_POSITIVE,
        -0.0,
        0.0,
    ] {
        for ll in [
            LeastLoad::new(bad, 128, 2_000.0),
            LeastLoad::of_profile(bad, 128, 2_000.0, sent()),
        ] {
            assert_eq!(ll.kv_pressure_weight, 0.0, "weight={bad:?}");
            assert!(
                ll.kv_pressure_weight.is_sign_positive(),
                "expected +0.0 for weight={bad:?}"
            );
        }
    }

    let facts = RequestFacts::default();
    for bad_weight in [f32::NAN, f32::INFINITY, -1.0] {
        let ll = LeastLoad::new(bad_weight, 128, 2_000.0);

        // Equal queue, different active KV: clamped weight 0.0 neither poisons NaN nor inverts.
        let equal_queue = [loaded(0, 500, 0), loaded(1, 500, 800)];
        let mut tie_out = [0.0f32; 2];
        ll.score(&facts, &equal_queue, &kept(2), &mut tie_out);
        assert_eq!(tie_out, [1.0, 1.0], "w={bad_weight:?}");

        // Different queue + different KV: finite monotonic queue ordering holds on pair and walk.
        let diff_queue = [loaded(0, 100, 0), loaded(1, 2_000, 800)];
        let mut pair_out = [0.0f32; 2];
        ll.score(&facts, &diff_queue, &kept(2), &mut pair_out);
        assert_eq!(pair_out, [1.0, 0.0], "w={bad_weight:?}");

        let walk_pool = [
            loaded(0, 100, 0),
            loaded(1, 2_000, 800),
            loaded(2, 4_000, 900),
        ];
        let mut walk_out = [0.0f32; 3];
        ll.score(&facts, &walk_pool, &kept(3), &mut walk_out);
        assert!(walk_out.iter().all(|s| s.is_finite()), "w={bad_weight:?}");
        assert!(walk_out[0] > walk_out[1] && walk_out[1] > walk_out[2]);
    }
}

#[test]
fn valid_finite_parameters_pass_through_unchanged_and_preserve_scoring() {
    let sent = || Arc::new(DispatchCredit::new(SentSettings::default()));
    for (weight, prefill, rate) in [
        (0.15, 128, 2_000.0),
        (f32::MIN_POSITIVE, 1, f32::MIN_POSITIVE),
        (10.0, 512, f32::MAX),
    ] {
        let ll = LeastLoad::new(weight, prefill, rate);
        assert_eq!(ll.kv_pressure_weight, weight);
        assert_eq!(ll.mean_prefill_tokens, prefill);
        assert_eq!(ll.default_throughput, rate);

        let prof = LeastLoad::of_profile(weight, prefill, rate, sent());
        assert_eq!(prof.kv_pressure_weight, weight);
        assert_eq!(prof.default_throughput, rate);
    }

    // Positive finite weight still penalizes higher KV pressure on equal queues.
    let facts = RequestFacts::default();
    let ll = LeastLoad::new(0.15, 128, 2_000.0);
    let rows = [loaded(0, 500, 100), loaded(1, 500, 800)];
    let mut out = [0.0f32; 2];
    ll.score(&facts, &rows, &kept(2), &mut out);
    assert_eq!(out, [1.0, 0.0]);
}

#[test]
fn tiny_and_subnormal_throughput_preserves_queue_ordering_without_overflow() {
    let facts = RequestFacts::default();
    let subnormal = f32::from_bits(1);
    assert!(subnormal.is_subnormal() && subnormal > 0.0);

    for rate in [subnormal, f32::MIN_POSITIVE, 1e-20_f32] {
        let ll = LeastLoad::new(0.15, 128, rate);
        assert_eq!(ll.default_throughput, rate);

        // Pair path: unequal queues must not both overflow to +Inf and tie at [1.0, 1.0].
        let pair_rows = [loaded(0, 100, 0), loaded(1, 5_000, 0)];
        let mut pair_out = [0.0f32; 2];
        ll.score(&facts, &pair_rows, &kept(2), &mut pair_out);
        assert_eq!(pair_out, [1.0, 0.0], "pair rate={rate:e}");

        // Walk + pending path: reported and unreported workers stay finite and strictly ordered.
        let pool = [
            loaded(0, 100, 0),
            loaded(1, 2_550, 0),
            loaded(2, 5_000, 0),
            unreported(3, 1),
            unreported(4, 8),
        ];
        let mut out = [0.0f32; 5];
        ll.score(&facts, &pool, &kept(5), &mut out);
        assert!(
            out.iter().all(|s| s.is_finite()),
            "rate={rate:e} out={out:?}"
        );
        assert!(
            out[0] > out[1] && out[1] > out[2],
            "reported ordering broken for rate={rate:e}: {out:?}"
        );
        assert!(
            out[3] > out[4],
            "unreported ordering broken for rate={rate:e}: {out:?}"
        );
    }

    // Single-role unreported work uses mean_prefill_tokens * 0.5 (= 64 < 100), not + or /.
    let share_ll = LeastLoad::new(0.15, 128, 1.0);
    let share_pool = [loaded(0, 0, 0), loaded(1, 100, 0), unreported(2, 1)];
    let mut share_out = [0.0f32; 3];
    share_ll.score(&facts, &share_pool, &kept(3), &mut share_out);
    assert!(
        share_out[2] > share_out[1],
        "unreported Single worker (64 tokens) must outscore 100-token reported peer: {share_out:?}"
    );
}
