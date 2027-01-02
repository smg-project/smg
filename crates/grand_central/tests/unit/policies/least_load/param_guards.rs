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
}

#[test]
fn unreported_single_worker_uses_single_running_share() {
    // An unreported Single request is priced at 128 * SINGLE_RUNNING_SHARE = 32 < 100 tokens.
    let facts = RequestFacts::default();
    let ll = LeastLoad::new(0.15, 128, 1.0);
    let pool = [loaded(0, 0, 0), loaded(1, 100, 0), unreported(2, 1)];
    let mut out = [0.0f32; 3];
    ll.score(&facts, &pool, &kept(3), &mut out);
    assert!(
        out[2] > out[1],
        "unreported Single worker (32 tokens) must outscore 100-token reported peer: {out:?}"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn scoped_deferred_decode_waits_stay_finite_and_ordered_at_min_positive_throughput() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        identity::basic::Worker,
        load::state::LoadSnapshot,
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus, WorkerType},
    };

    let make_worker = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .models(vec![ModelCard::new("m")])
                .worker_type(WorkerType::Decode)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let make_report =
        |running: i32, waiting: i32, wait_toks: i32, active: f64| WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: false,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: running,
                num_waiting_reqs: waiting,
                num_waiting_uncached_tokens: wait_toks,
                max_total_num_tokens: 1_000_000,
                token_usage: active,
                active_token_usage: Some(active),
                ..Default::default()
            }],
            ..Default::default()
        };

    // d0 (40k/4) and d3 (50k/5) set a 10k scoped mean; d1 (25k + 10k = 35k) and d2 (35k + 10k = 45k)
    // both defer through `DeferredWait::Scoped`.
    let workers = [
        make_worker("http://sd-d0:8000"),
        make_worker("http://sd-d1:8000"),
        make_worker("http://sd-d2:8000"),
        make_worker("http://sd-d3:8000"),
    ];
    for (w, n) in workers.iter().zip([4, 2, 2, 5]) {
        for _ in 0..n {
            w.increment_load();
        }
    }
    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (workers[0].url().to_owned(), make_report(4, 0, 0, 0.04)),
            (
                workers[1].url().to_owned(),
                make_report(0, 1, 25_000, 0.025),
            ),
            (
                workers[2].url().to_owned(),
                make_report(0, 1, 35_000, 0.035),
            ),
            (workers[3].url().to_owned(), make_report(5, 0, 0, 0.05)),
        ],
        |url| workers.iter().find(|w| w.url() == url).cloned(),
    );

    let decode_cand = |pos: u32, in_flight: u32, w: &Arc<dyn Worker>, load: LoadRow| {
        let mut c = candidate(pos, in_flight);
        c.role = Role::Decode;
        c.decode_slot = loads.decode_report(w.as_ref()).expect("slot").2;
        c.load = Some(load);
        c
    };
    let candidates = [
        decode_cand(
            0,
            4,
            &workers[0],
            LoadRow {
                running: 4,
                active_kv_permille: 40,
                ..LoadRow::default()
            },
        ),
        decode_cand(
            1,
            2,
            &workers[1],
            LoadRow {
                running: 0,
                queued: 1,
                waiting_uncached_tokens: 25_000,
                active_kv_permille: 25,
                ..LoadRow::default()
            },
        ),
        decode_cand(
            2,
            2,
            &workers[2],
            LoadRow {
                running: 0,
                queued: 1,
                waiting_uncached_tokens: 35_000,
                active_kv_permille: 35,
                ..LoadRow::default()
            },
        ),
        decode_cand(
            3,
            5,
            &workers[3],
            LoadRow {
                running: 5,
                active_kv_permille: 50,
                ..LoadRow::default()
            },
        ),
    ];

    let view = DecodeKv {
        pages: loads.decode_pages(),
        covered: true,
        mean_active_tokens: loads.decode_active_kv_mean("m"),
        pool_rows: 0,
        unread: None,
    };
    let facts = RequestFacts {
        now_micros: 30_000,
        decode_kv: Some(&view),
        ..RequestFacts::default()
    };
    let ll = LeastLoad::new(0.15, 1024, f32::MIN_POSITIVE);

    let pass = ll.sent.reads_unlimited();
    let sends = pass.rows();
    let mut raw_waits = [0.0f32; 4];
    let mut walked = Walked::default();
    ll.walk::<true, true, false, false>(
        &facts,
        &candidates,
        &[0, 1, 2, 3],
        &mut raw_waits,
        &sends,
        &mut walked,
    );
    assert!(
        raw_waits.iter().all(|w| w.is_finite()),
        "scoped deferred waits must stay finite at MIN_POSITIVE: {raw_waits:?}"
    );
    assert!(
        raw_waits[1] < raw_waits[0] && raw_waits[0] < raw_waits[2] && raw_waits[2] < raw_waits[3],
        "expected d1(35k) < d0(40k) < d2(45k) < d3(50k): {raw_waits:?}"
    );

    let mut scores = [0.0f32; 4];
    ll.score(&facts, &candidates, &[0, 1, 2, 3], &mut scores);
    assert!(scores.iter().all(|s| s.is_finite()), "scores={scores:?}");
    assert!(
        scores[1] > scores[0] && scores[0] > scores[2] && scores[2] > scores[3],
        "expected d1 > d0 > d2 > d3 scores at MIN_POSITIVE: {scores:?}"
    );
}
