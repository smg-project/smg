#[cfg(feature = "controller")]
mod ended;
mod estimate;
mod param_guards;

use super::*;
use crate::{
    engine::{
        decision::{Pair, Targets},
        framework::Picker,
        view::{DecodeKv, DECODE_PAGE},
    },
    stages::{
        pickers::{target_of, Best},
        scorers::{
            tests::{candidate, kept, report, unlike_the_default},
            SessionAffinity, TIE_EPSILON_SECS,
        },
    },
    tracking::rank_credit::{tests::take_lane, HeldCredit, RANK_CREDIT_KEPT},
};

impl LeastLoad {
    /// One rank's held work as a decision reads it: token-work, a send of
    /// no stated size at the mean prefill, and requests.
    fn held_word_at(&self, worker: WorkerId, dp_rank: u16) -> (u64, u64) {
        self.sent
            .credits()
            .tally
            .load()
            .get(&(worker, dp_rank))
            .map_or((0, 0), |since| {
                let (HeldCredit { tokens, requests }, unsized_held) = since.held_for_test();
                let unsized_held = u64::from(unsized_held);
                (
                    tokens + unsized_held * u64::from(self.mean_prefill_tokens),
                    requests,
                )
            })
    }

    fn settle_of(&self, worker: WorkerId, dp_rank: u16) {
        if let Some(since) = self.sent.credits().tally.load().get(&(worker, dp_rank)) {
            since.settle_for_test();
        }
    }

    fn lanes_and_folds_at(&self, worker: WorkerId, dp_rank: u16) -> (usize, [u32; 2]) {
        let tally = self.sent.credits().tally.load();
        tally.get(&(worker, dp_rank)).map_or((0, [0, 0]), |since| {
            let ([first, second], _) = since.folds_for_test();
            (since.singles_for_test(), [first.1, second.1])
        })
    }
}

fn send_to(ll: &LeastLoad, row: &Candidate, at_micros: u64, tokens: u32) {
    let lease = Lease {
        issued_micros: at_micros,
        tokens,
        ..Lease::default()
    };
    ll.on_dispatched(&lease, &target_of(row), Side::Single, 0);
}

#[cfg(feature = "in-process")]
fn kv_page(tokens: [u32; DECODE_PAGE]) -> Arc<[DecodeSlot; DECODE_PAGE]> {
    Arc::new(tokens.map(DecodeSlot::with_active_tokens))
}

#[cfg(not(feature = "in-process"))]
fn kv_page(tokens: [u32; DECODE_PAGE]) -> Arc<[u32; DECODE_PAGE]> {
    Arc::new(tokens)
}

#[test]
fn least_load_prices_work_over_drain_and_credits_a_dispatch_until_its_report() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(report(1, 0));
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(report(0, 4096));
    pool[1].load_sampled_at_micros = 1_000;
    let mut scores = [0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(
        scores,
        [1.0, 0.0],
        "one running request beats a queue of 4096 tokens"
    );

    let lease = Lease {
        issued_micros: 2_000,
        tokens: 8_192,
        ..Lease::default()
    };
    ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    assert_eq!(ll.held(pool[0].id), 1);
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(scores, [0.0, 1.0], "the credited worker now costs more");

    pool[0].load_sampled_at_micros = 3_000;
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(ll.held(pool[0].id), 0);
    assert_eq!(scores, [1.0, 0.0]);

    ll.on_dispatched(&lease, &target_of(&pool[1]), Side::Single, 0);
    ll.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(ll.held(pool[1].id), 0);
}

#[cfg(feature = "in-process")]
#[test]
fn decode_prices_active_kv_after_credit_release() {
    use std::time::{Duration, Instant};

    use smg_worker::{
        load::state::{one_rank_load, LoadSnapshot},
        test_support::worker_with_model_aliases,
        worker::WorkerType,
    };

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::records::{DecisionClock, Live, PoolRecords},
    };

    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let spec = AppliedSpec::validate(&PolicySpec::preset("least_load").unwrap()).unwrap();
    let rr = AppliedSpec::validate(&PolicySpec::preset("round_robin").unwrap()).unwrap();
    let clock = DecisionClock::new();
    let workers = ["http://a:1", "http://b:2", "http://c:3"]
        .map(|url| worker_with_model_aliases(url, "model", &[], WorkerType::Decode));
    let at = Instant::now() + Duration::from_millis(2);
    DECODE_WAITS.set(Vec::new());
    let mut storage = None;
    for third in [Some(128_000), Some(0), None] {
        let records = PoolRecords::new(&workers, &spec, &clock);
        let reports = [
            (3, 0.65, Some(128_000)),
            (8, 0.03, Some(128_000)),
            (10, 0.1, third),
        ];
        let loads = LoadSnapshot::from_loads_with_sources_for_test(
            workers
                .iter()
                .zip(reports)
                .filter_map(|(w, (running, active, capacity))| {
                    let mut load = one_rank_load(0, 0.9, 0.0);
                    load.sampled_at = Some(at);
                    load.loads[0].num_running_reqs = running;
                    load.loads[0].active_token_usage = Some(active);
                    load.loads[0].max_total_num_tokens = capacity?;
                    Some((w.url().to_owned(), load))
                })
                .collect(),
            |url| workers.iter().find(|w| w.url() == url).cloned(),
        );
        let live = Live::at(spec.engine(), &clock, at, Some(&loads), None);
        assert!(live.decode_kv(rr.engine(), &records, "model").is_none());
        let mut rows = Vec::new();
        for contended in [true, false] {
            let _claim = contended.then(|| records.hold_conversion());
            let (pool, _) = records.write(&workers, &live, &mut rows);
            let view = live.decode_kv(spec.engine(), &records, "model");
            let facts = RequestFacts {
                decode_kv: view.as_ref(),
                ..Default::default()
            };
            send_to(&ll, &pool[0], 1_000, 84_000);
            assert_eq!(ll.held(pool[0].id), 1);
            let mut scores = [0.0; 2];
            ll.score(&facts, pool, &kept(2), &mut scores);
            assert_eq!(ll.held(pool[0].id), 0);
            assert_eq!(scores, [0.0, 1.0]);

            scores.fill(f32::NAN);
            let (_, front) = ll.score_front(&facts, pool, &kept(3), &kept(2), &mut scores);
            if third == Some(0) {
                assert_eq!(front, ScoreFront::Whole);
            } else {
                assert_eq!(front, ScoreFront::Unsaid);
                assert_eq!(scores, [0.0, 1.0]);
            }
            let mut all = [0.0; 3];
            ll.score(&facts, pool, &kept(3), &mut all);
            // Switching from complete to mixed coverage must reuse the same allocation.
            let waits = DECODE_WAITS.take();
            assert!(waits.capacity() >= workers.len());
            assert_eq!(*storage.get_or_insert(waits.as_ptr()), waits.as_ptr());
            DECODE_WAITS.set(waits);
            assert_eq!(all[0] > all[1], third == Some(0));
            if third.is_none() {
                assert_eq!(
                    all,
                    [0.0, 1.0, 1.0],
                    "a missing peer takes the best baseline"
                );
            }
            if third == Some(0) {
                pool[2].load = None;
                ll.score(&facts, pool, &kept(3), &mut all);
                assert_eq!(all, [0.0, 1.0, 1.0]);
            }
            for role in [Role::Single, Role::Prefill] {
                pool[0].role = role;
                pool[1].role = role;
                ll.score(&facts, pool, &kept(2), &mut scores);
                assert_eq!(scores, [1.0, 0.0], "{role:?} keeps the count estimate");
            }
        }
    }
}

#[test]
fn decode_work_rounds_once_above_f32_integer_precision() {
    for (active, mean, running, queue, credit, expected) in [
        (17_000_002, 1024, 128, 1027, [0, 0], [1.0, 1.0]),
        (1024, 32_768, 512, 3, [3, 2], [1.0, 0.0]),
    ] {
        let ll = LeastLoad::new(0.15, mean, 2000.0);
        let view = DecodeKv {
            pages: &[kv_page([active; DECODE_PAGE])],
            covered: true,
            mean_active_tokens: 0,
            #[cfg(feature = "in-process")]
            pool_rows: 2,
            #[cfg(feature = "in-process")]
            unread: None,
        };
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..Default::default()
        };
        let mut pool = [candidate(0, 0), candidate(1, 0)];
        for (i, row) in pool.iter_mut().enumerate() {
            row.role = Role::Decode;
            row.decode_slot = std::num::NonZeroU32::new(i as u32 + 1);
            row.load = Some(report(running, queue + 2 * i as u32));
            row.load_sampled_at_micros = 1_000;
            if credit[i] > 0 {
                send_to(&ll, row, 2_000, credit[i]);
            }
        }
        let mut pair = [0.0; 2];
        ll.score(&facts, &pool, &[0, 1], &mut pair);
        let mut full = [0.0; 2];
        ll.score_front(&facts, &pool, &[0, 1], &[0, 1], &mut full);
        assert_eq!([pair, full], [expected; 2]);
    }
}

#[test]
fn decode_price_bounds_match_subtracting_kv_already_used_by_transfers() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let sent = SentCredit {
        requests: 2,
        tokens: 5_000,
        unsized_requests: 1,
    };
    for (running, queued, waiting) in [(0, 0, 0), (0, 1, 35_000), (2, 1, 0), (2, 1, 128), (4, 0, 0)]
    {
        let row = LoadRow {
            running,
            queued,
            waiting_uncached_tokens: waiting,
            ..Default::default()
        };
        let reported = f64::from(running + queued);
        let base = ll.decode_base_reported(&row);
        for active in [0, 1024, 35_000, 40_000, 60_000, 450_000, u32::MAX] {
            for in_flight in [0, 3, 4, 7, 16, 1024] {
                let missing = (f64::from(in_flight) - reported - 2.0).max(0.0);
                for pool_mean in [0, 512, 1024, 1025, 10_000, 150_000, u32::MAX] {
                    let price = f64::from(pool_mean).max(1024.0);
                    let excess = (f64::from(active) - base.max(reported * price)).max(0.0);
                    let extra = (missing * price - excess).max(missing * 1024.0);
                    let expected = (base.max(f64::from(active)) + 6024.0 + extra) as f32;
                    let owed =
                        ll.owed_row(&row, in_flight, sent, 1024.0, Some((active, pool_mean)));
                    assert_eq!(
                        owed.to_bits(),
                        expected.to_bits(),
                        "{row:?} {active} {in_flight} {pool_mean}"
                    );
                }
            }
        }
    }
}

#[test]
fn decode_transfer_counts_once_while_waiting_and_running() {
    let ll = LeastLoad::new(0.0, 1024, 2000.0);
    for (row, expected) in [
        (report(1, 32_768), 33_792.0),
        (report(2, 0), 33_792.0),
        (report(1, 40_000), 41_024.0),
    ] {
        let sent = SentCredit {
            requests: 1,
            tokens: 256,
            unsized_requests: 0,
        };
        assert_eq!(
            ll.owed_row(&row, 0, sent, 1024.0, Some((33_792, 0))),
            expected + 256.0
        );
    }
}

#[test]
fn decode_unaccounted_requests_price_at_pool_mean_and_absorb_pre_enqueue_transfers() {
    let ll = LeastLoad::new(0.0, 1024, 2000.0);
    let make_decode = |at: u32, in_flight: u32, running: u32, slot: Option<u32>| {
        let mut row = candidate(at, in_flight);
        row.role = Role::Decode;
        row.decode_slot = slot.and_then(std::num::NonZeroU32::new);
        row.load = Some(report(running, 0));
        row.load_sampled_at_micros = 1_000;
        row
    };

    let mut page = [0u32; DECODE_PAGE];
    page[0] = 450_000;
    page[1] = 600_000;
    page[2] = 0;
    let page_arc = kv_page(page);
    let view = DecodeKv {
        pages: std::slice::from_ref(&page_arc),
        covered: true,
        mean_active_tokens: 150_000,
        #[cfg(feature = "in-process")]
        pool_rows: 2,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let facts = RequestFacts {
        decode_kv: Some(&view),
        ..Default::default()
    };

    // State 3: 3 running (450k) + 2 unallocated in-prefill (300k) = 750k > 4 running (600k).
    let pair = [make_decode(0, 5, 3, Some(1)), make_decode(1, 4, 4, Some(2))];
    let mut pair_scores = [0.0f32; 2];
    ll.score(&facts, &pair, &[0, 1], &mut pair_scores);
    assert_eq!(
        pair_scores,
        [0.0, 1.0],
        "reported pair: 4 reported (600k) beats 3 reported (450k) plus 2 unaccounted (300k)"
    );

    // State 2: pre-enqueue transfer already allocated in active KV (2 running + 1 transfer = 450k).
    let prealloc_pair = [make_decode(0, 3, 2, Some(1)), make_decode(1, 4, 4, Some(2))];
    ll.score(&facts, &prealloc_pair, &[0, 1], &mut pair_scores);
    assert_eq!(
        pair_scores,
        [1.0, 0.0],
        "allocated pre-enqueue transfer (450k active, 2 running, 3 in flight) is not double-counted against 600k peer"
    );

    // Mixed State 2 + State 3 on one worker: 2 running + 1 allocated transfer (450k) + 2 in prefill = 750k.
    let combined_pair = [make_decode(0, 5, 2, Some(1)), make_decode(1, 4, 4, Some(2))];
    ll.score(&facts, &combined_pair, &[0, 1], &mut pair_scores);
    assert_eq!(
        pair_scores,
        [0.0, 1.0],
        "excess active KV absorbs only the 1 allocated transfer while pricing the 2 unallocated requests"
    );

    // Drained decode worker beside reporting peers: 2 unaccounted (300k) < 600k < 5 unaccounted (750k).
    let triple_view = DecodeKv {
        #[cfg(feature = "in-process")]
        pool_rows: 3,
        ..view
    };
    let triple_facts = RequestFacts {
        decode_kv: Some(&triple_view),
        ..Default::default()
    };
    let triple = [
        make_decode(0, 5, 3, Some(1)),
        make_decode(1, 4, 4, Some(2)),
        make_decode(2, 2, 0, Some(3)),
    ];
    let mut full_scores = [0.0f32; 3];
    ll.score(&triple_facts, &triple, &[0, 1, 2], &mut full_scores);
    assert!(
        full_scores[2] > full_scores[1] && full_scores[1] > full_scores[0],
        "drained worker with 2 unaccounted (300k) < 4 reported (600k) < 3 reported + 2 unaccounted (750k): {full_scores:?}"
    );

    let drained_heavy = [
        make_decode(0, 5, 0, Some(3)),
        make_decode(1, 4, 4, Some(2)),
        make_decode(2, 4, 4, Some(2)),
    ];
    let mut front_scores = [0.0f32; 2];
    let (_, front) = ll.score_front(
        &triple_facts,
        &drained_heavy,
        &[0, 1, 2],
        &[0, 1],
        &mut front_scores,
    );
    assert_eq!(front, ScoreFront::Unsaid);
    assert_eq!(
        front_scores,
        [0.0, 1.0],
        "score_front uses snapshot mean_active_tokens in O(asked) without scanning kept"
    );

    // Waiting-queue work must never decrease as active KV rises across queued + transfer tokens.
    let mut waiter = candidate(0, 2);
    waiter.role = Role::Decode;
    waiter.decode_slot = std::num::NonZeroU32::new(1);
    let mut load = report(0, 35_000);
    load.queued = 1;
    waiter.load = Some(load);
    waiter.load_sampled_at_micros = 1_000;
    let owed_at = |active_tokens: u32| {
        let mut active_page = [0u32; DECODE_PAGE];
        active_page[0] = active_tokens;
        let waiter_view = DecodeKv {
            pages: &[kv_page(active_page)],
            covered: true,
            mean_active_tokens: 10_000,
            #[cfg(feature = "in-process")]
            pool_rows: 1,
            #[cfg(feature = "in-process")]
            unread: None,
        };
        let waiter_facts = RequestFacts {
            decode_kv: Some(&waiter_view),
            ..Default::default()
        };
        ll.owed_row(
            waiter.load.as_ref().unwrap(),
            waiter_facts.in_flight(&waiter),
            SentCredit::default(),
            1024.0,
            waiter_facts
                .decode_kv
                .and_then(|kv| Some((kv.slot_tokens(waiter.decode_slot?)?, kv.mean_active_tokens))),
        )
    };
    assert_eq!(owed_at(0), 45_000.0);
    assert_eq!(owed_at(35_000), 45_000.0);
    assert_eq!(owed_at(40_000), 45_000.0);
    assert_eq!(owed_at(60_000), 61_024.0);
}

#[cfg(feature = "in-process")]
#[test]
fn decode_kv_uses_fleet_aggregate_for_wildcard_placement() {
    use std::time::Instant;

    use smg_worker::{
        load::state::{one_rank_load, LoadSnapshot},
        runtime::DecodeMembers,
        test_support::worker_with_model_aliases,
        worker::WorkerType,
        UNKNOWN_MODEL_ID,
    };

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            in_process::InProcess,
            records::{DecisionClock, Live, PoolRecords},
            PublishedList,
        },
    };

    let clock = DecisionClock::new();
    let now = Instant::now();
    let make_load = |running: i32, active: f64| {
        let mut load = one_rank_load(0, 0.9, 0.0);
        load.sampled_at = Some(now);
        load.loads[0].num_running_reqs = running;
        load.loads[0].active_token_usage = Some(active);
        load.loads[0].max_total_num_tokens = 1_000_000;
        load
    };

    // Wildcard global pool: idle model-a worker first must still read model-b's 150k fleet mean.
    let idle_a = worker_with_model_aliases("http://wa:1", "model-a", &[], WorkerType::Decode);
    let busy_b = worker_with_model_aliases("http://wb:2", "model-b", &[], WorkerType::Decode);
    for _ in 0..4 {
        busy_b.increment_load();
    }
    let mixed = [Arc::clone(&idle_a), Arc::clone(&busy_b)];
    let mixed_loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (idle_a.url().to_owned(), make_load(0, 0.0)),
            (busy_b.url().to_owned(), make_load(4, 0.60)),
        ],
        |url| mixed.iter().find(|w| w.url() == url).cloned(),
    );
    let spec = AppliedSpec::validate(&PolicySpec::preset("least_load").unwrap()).unwrap();
    let mut records = PoolRecords::new(&mixed, &spec, &clock);
    records.set_decode_members(DecodeMembers::from_workers(&mixed));
    let live_mixed = Live::at(spec.engine(), &clock, now, Some(&mixed_loads), None);
    let wildcard_view = live_mixed
        .decode_kv(spec.engine(), &records, UNKNOWN_MODEL_ID)
        .unwrap();
    assert_eq!(
        wildcard_view.mean_active_tokens, 150_000,
        "wildcard placement uses the fleet-wide aggregate instead of the first decoder's model"
    );
    assert_eq!(
        wildcard_view.pool_rows, 2,
        "wildcard fleet bucket matches the two-worker decode pool exactly"
    );

    // Summary-less PublishedList::new still carries the membership signature: exact pool matches
    // in O(1), while a narrowed subset mismatches and falls back to slot folding.
    let in_process =
        InProcess::new(AppliedSpec::validate(&PolicySpec::preset("least_load").unwrap()).unwrap());
    let published_all = PublishedList::new(Arc::from(mixed.clone()));
    let all_members = in_process.members_of(published_all.lent());
    let all_records = all_members.records(&spec, in_process.clock());
    let all_view = Live::at(
        spec.engine(),
        in_process.clock(),
        now,
        Some(&mixed_loads),
        None,
    )
    .decode_kv(spec.engine(), all_records, UNKNOWN_MODEL_ID)
    .unwrap();
    assert_eq!(all_view.mean_active_tokens, 150_000);
    assert_eq!(
        all_view.pool_rows, 2,
        "PublishedList::new without PoolRoutingSummary still gets O(1) exact-pool matching"
    );

    let published_narrow = PublishedList::new(Arc::from([Arc::clone(&idle_a)]));
    let narrow_members = in_process.members_of(published_narrow.lent());
    let narrow_records = narrow_members.records(&spec, in_process.clock());
    let narrow_view = Live::at(
        spec.engine(),
        in_process.clock(),
        now,
        Some(&mixed_loads),
        None,
    )
    .decode_kv(spec.engine(), narrow_records, UNKNOWN_MODEL_ID)
    .unwrap();
    assert_eq!(
        narrow_view.pool_rows, 0,
        "narrowed PublishedList::new must mismatch the fleet bucket and fall back to slot folding"
    );
}

#[test]
fn decode_unaccounted_requests_fall_back_on_cold_start_short_context_mixed_coverage_and_other_roles(
) {
    let ll = LeastLoad::new(0.0, 1024, 2000.0);
    let make_row = |at: u32, role: Role, in_flight: u32, running: u32, slot: Option<u32>| {
        let mut row = candidate(at, in_flight);
        row.role = role;
        row.decode_slot = slot.and_then(std::num::NonZeroU32::new);
        row.load = Some(report(running, 0));
        row.load_sampled_at_micros = 1_000;
        row
    };

    let mut page = [0u32; DECODE_PAGE];
    page[0] = 0;
    page[1] = 800;
    page[2] = 450_000;
    page[3] = 300_000;
    let page_arc = kv_page(page);
    let cold_view = DecodeKv {
        pages: std::slice::from_ref(&page_arc),
        covered: true,
        mean_active_tokens: 0,
        #[cfg(feature = "in-process")]
        pool_rows: 2,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let cold_facts = RequestFacts {
        decode_kv: Some(&cold_view),
        ..Default::default()
    };
    let cold = [
        make_row(0, Role::Decode, 2, 0, Some(1)),
        make_row(1, Role::Decode, 1, 0, Some(1)),
    ];
    let mut scores = [0.0f32; 2];
    ll.score(&cold_facts, &cold, &[0, 1], &mut scores);
    assert_eq!(
        scores,
        [0.0, 1.0],
        "cold start (mean_active_tokens == 0) ranks by unaccounted count at mean_prefill_tokens"
    );

    let short_view = DecodeKv {
        pages: std::slice::from_ref(&page_arc),
        covered: true,
        mean_active_tokens: 200,
        #[cfg(feature = "in-process")]
        pool_rows: 2,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let short_facts = RequestFacts {
        decode_kv: Some(&short_view),
        ..Default::default()
    };
    let short = [
        make_row(0, Role::Decode, 6, 4, Some(2)),
        make_row(1, Role::Decode, 5, 5, Some(2)),
    ];
    ll.score(&short_facts, &short, &[0, 1], &mut scores);
    assert_eq!(
        scores,
        [0.0, 1.0],
        "short context below mean_prefill_tokens keeps unaccounted floor at 1024"
    );

    let uncovered = DecodeKv {
        pages: std::slice::from_ref(&page_arc),
        covered: false,
        mean_active_tokens: 150_000,
        #[cfg(feature = "in-process")]
        pool_rows: 3,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let mixed_coverage = [
        make_row(0, Role::Decode, 6, 3, Some(3)),
        make_row(1, Role::Decode, 5, 5, Some(4)),
        make_row(2, Role::Decode, 7, 7, None),
    ];
    let check_mixed = |view: DecodeKv<'_>| {
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..Default::default()
        };
        let mut scores = [0.0f32; 3];
        ll.score(&facts, &mixed_coverage, &[0, 1, 2], &mut scores);
        assert_eq!(
            scores,
            [0.5, 1.0, 0.0],
            "an unmeasured peer restores count pricing even for a deferred booking (5 < 6 < 7)"
        );
    };
    check_mixed(uncovered);
    #[cfg(feature = "in-process")]
    check_mixed(DecodeKv {
        pool_rows: 0,
        ..uncovered
    });

    let covered = DecodeKv {
        pages: std::slice::from_ref(&page_arc),
        covered: true,
        mean_active_tokens: 150_000,
        #[cfg(feature = "in-process")]
        pool_rows: 2,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let covered_facts = RequestFacts {
        decode_kv: Some(&covered),
        ..Default::default()
    };
    for role in [Role::Single, Role::Prefill] {
        let pool = [
            make_row(0, role, 4, 3, Some(3)),
            make_row(1, role, 8, 8, Some(4)),
        ];
        ll.score(&covered_facts, &pool, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [1.0, 0.0],
            "{role:?} keeps count-based unaccounted pricing over active kv"
        );
    }

    let extreme = [
        make_row(0, Role::Decode, u32::MAX, 1, Some(4)),
        make_row(1, Role::Decode, 1, 1, Some(4)),
    ];
    ll.score(&covered_facts, &extreme, &[0, 1], &mut scores);
    assert!(
        scores.iter().all(|s| s.is_finite()),
        "extreme unaccounted counts stay finite: {scores:?}"
    );
}

#[test]
fn a_credit_dates_from_the_dispatch_and_not_from_the_decision() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0)];
    pool[0].load = Some(report(0, 0));
    let lease = Lease {
        issued_micros: 100,
        tokens: 10,
        ..Lease::default()
    };
    // Decided at 100, held in a queue, dispatched at 300.
    ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 200);
    let mut scores = [0.0f32; 1];
    pool[0].load_sampled_at_micros = 200;
    ll.score(&RequestFacts::default(), &pool, &kept(1), &mut scores);
    assert_eq!(
        ll.held(pool[0].id),
        1,
        "a sample before the dispatch keeps the credit"
    );
    pool[0].load_sampled_at_micros = 300;
    ll.score(&RequestFacts::default(), &pool, &kept(1), &mut scores);
    assert_eq!(
        ll.held(pool[0].id),
        0,
        "a sample at the dispatch releases it"
    );
}

#[test]
fn a_dispatch_that_states_no_size_is_credited_at_the_stages_own_mean() {
    let mut pool = [candidate(0, 2), candidate(1, 2)];
    pool[0].load = Some(report(0, 0));
    pool[1].load = Some(report(0, 0));
    let unstated = Lease {
        issued_micros: 2_000,
        ..Lease::default()
    };
    let stated = Lease {
        tokens: 48,
        ..unstated
    };
    let report = pool[0].load.as_ref().unwrap();
    let facts = RequestFacts::default();
    for mean in [512, 2_048] {
        let ll = LeastLoad::new(0.15, mean, 2000.0);
        let running_mean = mean as f32 * LeastLoad::running_work_share(pool[0].role);
        let in_flight = ll.owed_row(report, 2, SentCredit::default(), running_mean, None);
        assert_eq!(in_flight, 2.0 * mean as f32);
        for _ in 0..2 {
            ll.on_dispatched(&unstated, &target_of(&pool[0]), Side::Single, 0);
            ll.on_dispatched(&stated, &target_of(&pool[1]), Side::Single, 0);
        }
        assert_eq!(ll.held_word_at(pool[0].id, 0), (2 * u64::from(mean), 2));
        let unstated_read = ll.sent.read(&facts, &pool[0]);
        let unstated_sent = SentCredit {
            requests: unstated_read.requests,
            tokens: unstated_read.tokens,
            unsized_requests: unstated_read.unsized_requests,
        };
        assert_eq!(
            (unstated_sent.tokens, unstated_sent.unsized_requests),
            (0, 2)
        );
        assert_eq!(
            ll.owed_row(report, 2, unstated_sent, running_mean, None),
            in_flight
        );
        assert_eq!(ll.held_word_at(pool[1].id, 0), (96, 2));
        let stated_read = ll.sent.read(&facts, &pool[1]);
        let stated_sent = SentCredit {
            requests: stated_read.requests,
            tokens: stated_read.tokens,
            unsized_requests: stated_read.unsized_requests,
        };
        assert_eq!(
            ll.owed_row(report, 2, stated_sent, running_mean, None),
            96.0
        );
    }
}

#[test]
fn a_membership_snapshot_keeps_only_the_tallies_of_its_ids() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let pool = [candidate(0, 0), candidate(1, 0)];
    let lease = Lease::default();
    ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    ll.on_dispatched(&lease, &target_of(&pool[1]), Side::Single, 0);
    ll.on_membership(&Membership::Snapshot(&[pool[0].id]));
    assert_eq!(ll.held(pool[0].id), 1);
    assert_eq!(
        ll.held(pool[1].id),
        0,
        "a worker the snapshot lacks is gone"
    );
}

#[test]
fn a_dark_fleet_scores_by_in_flight_and_a_missing_report_by_the_peer_baseline() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let pool = [candidate(0, 3), candidate(1, 1)];
    let mut scores = [0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(scores, [0.0, 1.0]);
    let mut mixed = pool;
    mixed[0].load = Some(report(0, 0));
    mixed[0].in_flight = 0;
    ll.score(&RequestFacts::default(), &mixed, &kept(2), &mut scores);
    assert_eq!(scores[0], 1.0, "the idle reporting worker wins");
    assert!(
        scores[1] < 1.0,
        "the dark worker starts from the baseline plus its in-flight"
    );
}

#[test]
fn a_row_without_a_report_drains_at_its_peers_mean_rate() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 4), candidate(2, 0)];
    for row in &mut pool {
        row.role = Role::Prefill;
    }
    pool[0].load = Some(LoadRow {
        live_rate: 8_000,
        ..report(0, 0)
    });
    pool[2].load = Some(LoadRow {
        live_rate: 1_000,
        ..report(1, 0)
    });
    let mut scores = [0.0f32; 3];
    ll.score(&RequestFacts::default(), &pool, &kept(3), &mut scores);
    assert!(scores[0] > scores[1] && scores[1] > scores[2], "{scores:?}");
}

#[test]
fn a_first_row_without_a_rate_drains_at_the_mean_of_the_rows_behind_it() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    for row in &mut pool {
        row.role = Role::Prefill;
    }
    pool[0].load = Some(LoadRow {
        live_rate: 0,
        ..report(4, 0)
    });
    pool[1].load = Some(LoadRow {
        live_rate: 8_000,
        ..report(0, 0)
    });
    pool[2].load = Some(LoadRow {
        live_rate: 1_000,
        ..report(1, 0)
    });
    let mut scores = [0.0f32; 3];
    ll.score(&RequestFacts::default(), &pool, &kept(3), &mut scores);
    assert!(scores[1] > scores[0] && scores[0] > scores[2], "{scores:?}");
    assert_eq!(ll.mean_rate(&pool, &kept(3)), 4_500.0);
}

#[test]
fn a_row_without_a_report_drains_at_the_mean_a_row_without_a_rate_waits_for() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [
        candidate(0, 0),
        candidate(1, 4),
        candidate(2, 0),
        candidate(3, 0),
    ];
    for row in &mut pool {
        row.role = Role::Prefill;
    }
    pool[0].load = Some(LoadRow {
        live_rate: 0,
        ..report(0, 0)
    });
    pool[2].load = Some(LoadRow {
        live_rate: 8_000,
        ..report(0, 0)
    });
    pool[3].load = Some(LoadRow {
        live_rate: 1_000,
        ..report(1, 0)
    });
    let mut scores = [0.0f32; 4];
    ll.score(&RequestFacts::default(), &pool, &kept(4), &mut scores);
    assert_eq!(
        (scores[0], scores[2]),
        (1.0, 1.0),
        "the idle rows cost nothing"
    );
    assert!(scores[1] < 1.0 && scores[1] > scores[3], "{scores:?}");
}

#[test]
fn a_fleet_whose_reports_state_no_rate_ranks_by_its_work() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(LoadRow {
        live_rate: 0,
        ..report(2, 0)
    });
    pool[1].load = Some(LoadRow {
        live_rate: 0,
        ..report(1, 0)
    });
    let mut scores = [0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(scores, [0.0, 1.0]);
    assert_eq!(ll.mean_rate(&pool, &kept(2)), ll.default_throughput);
}

#[test]
fn kv_pressure_raises_the_cost_of_an_otherwise_equal_worker() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(report(1, 0));
    pool[1].load = Some(LoadRow {
        kv_usage_permille: 900,
        active_kv_permille: 900,
        ..report(1, 0)
    });
    let mut scores = [0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(scores, [1.0, 0.0]);
}

#[test]
fn reclaimable_prefix_cache_does_not_make_an_idle_worker_busy() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(LoadRow {
        kv_usage_permille: 1000,
        active_kv_permille: 0,
        ..report(0, 0)
    });
    pool[1].load = Some(LoadRow {
        kv_usage_permille: 500,
        active_kv_permille: 500,
        ..report(1, 0)
    });
    let mut scores = [0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(scores[0], 1.0, "the idle worker wins");
    assert!(
        scores[1] < 1.0,
        "the busy worker's held share is the pressure"
    );
}

#[test]
fn the_kv_barrier_reads_the_active_share_at_its_clamp() {
    let scorer = LeastLoad::new(0.15, 1024, 2000.0);
    let row = |active: u16, total: u16, queued: u32| LoadRow {
        active_kv_permille: active,
        kv_usage_permille: total,
        queued,
        live_rate: 2000,
        ..LoadRow::default()
    };
    let facts = RequestFacts::default();
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(row(1000, 1000, 0));
    pool[1].load = Some(row(0, 0, 10));
    let mut scores = [0.0f32; 2];
    scorer.score(&facts, &pool, &kept(2), &mut scores);
    assert!(scores[0] > scores[1], "{scores:?}");
    pool[1].load = Some(row(0, 0, 9));
    scorer.score(&facts, &pool, &kept(2), &mut scores);
    assert!(scores[1] > scores[0], "{scores:?}");
    pool[0].load = Some(row(100, 1000, 0));
    pool[1].load = Some(row(500, 500, 0));
    scorer.score(&facts, &pool, &kept(2), &mut scores);
    assert!(scores[0] > scores[1], "{scores:?}");
}

#[test]
fn least_load_answers_for_the_rows_asked_unless_one_holds_no_report() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let facts = RequestFacts::default();
    let reports = [(1, 2_000), (3, 0), (2, 18_000), (1, 100), (1, 100)];
    let mut pool: Vec<Candidate> = (0..5).map(|at| candidate(at, 0)).collect();
    for (row, (running, live_rate)) in pool.iter_mut().zip(reports) {
        row.role = Role::Prefill;
        row.load = Some(LoadRow {
            live_rate,
            ..report(running, 0)
        });
    }
    let (mut said, mut plain) = ([0.0f32; 3], [0.0f32; 3]);
    let band = ll.score(&facts, &pool, &kept(3), &mut plain);
    assert_eq!(
        ll.score_front(&facts, &pool, &kept(3), &kept(3), &mut said),
        (band, ScoreFront::Unsaid)
    );
    assert_eq!(said, plain);
    assert!(plain[1] > plain[0], "{plain:?}");
    let word = ll
        .score_front(&facts, &pool, &kept(3), &[0, 1], &mut said[..2])
        .1;
    assert_eq!((word, &said[..2]), (ScoreFront::Unsaid, &[0.0, 1.0][..]));
    pool[1].load = None;
    let mut untouched = [-1.0f32; 2];
    let word = ll
        .score_front(&facts, &pool, &kept(3), &[0, 1], &mut untouched)
        .1;
    assert_eq!(word, ScoreFront::Whole);
    assert_eq!(untouched, [-1.0; 2], "nothing is costed");
    let word = ll
        .score_front(&facts, &pool, &kept(3), &[0, 2], &mut said[..2])
        .1;
    assert_eq!(word, ScoreFront::Unsaid);
}

#[test]
fn least_load_ties_within_a_microsecond_of_wait_on_a_spread_pool() {
    // The band is exact down to the normalized scale's resolution: a spread past about 16 s widens
    // a tie beyond the microsecond.
    let ll = LeastLoad::new(0.0, 1024, 1_000_000.0);
    let near = |tokens: u32| LoadRow {
        waiting_uncached_tokens: tokens,
        live_rate: 4_000_000,
        ..LoadRow::default()
    };
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    pool[0].load = Some(near(4_000_000)); // 1.0 s
    pool[1].load = Some(near(4_000_001)); // 1.0 s + 0.25 us
    pool[2].load = Some(near(20_000_000)); // 5 s
    let mut scores = [0.0f32; 3];
    let band = ll.score(&RequestFacts::default(), &pool, &kept(3), &mut scores);
    assert!(
        band.0 < TieBand::NORMALIZED.0,
        "a spread pool narrows the band: {band:?}"
    );
    let mut picks = [0usize; 3];
    for seed in 0..200u64 {
        let facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        let mut out = Targets::new();
        Best.pick(&facts, &pool, &kept(3), &scores, band, &mut out);
        picks[out.first().map(|t| t.position).unwrap_or(0) as usize] += 1;
    }
    assert!(picks[0] > 40 && picks[1] > 40 && picks[2] == 0, "{picks:?}");

    pool[1].load = Some(near(4_000_008)); // 1.0 s + 2 us
    let band = ll.score(&RequestFacts::default(), &pool, &kept(3), &mut scores);
    let mut out = Targets::new();
    for seed in 0..50u64 {
        out.clear();
        let facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        Best.pick(&facts, &pool, &kept(3), &scores, band, &mut out);
        assert_eq!(
            out.first().map(|t| t.position),
            Some(0),
            "two microseconds apart is no tie"
        );
    }
}

#[test]
fn a_cold_fleet_spreads_its_picks_across_every_worker() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let pool: Vec<Candidate> = (0..128)
        .map(|i| {
            let mut c = candidate(i, 0);
            c.load = Some(report(0, 0));
            c
        })
        .collect();
    let kept = kept(128);
    let mut scores = vec![0.0f32; 128];
    let band = ll.score(&RequestFacts::default(), &pool, &kept, &mut scores);
    let mut hits = vec![0usize; 128];
    for seed in 0..1_000u64 {
        let facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        let mut out = Targets::new();
        Best.pick(&facts, &pool, &kept, &scores, band, &mut out);
        hits[out.first().map(|t| t.position).unwrap_or(0) as usize] += 1;
    }
    let idle = hits.iter().filter(|&&n| n == 0).count();
    assert!(
        idle <= 2,
        "{idle} of 128 cold workers never picked in a thousand draws"
    );
    assert!(
        hits.iter().all(|&n| n < 40),
        "a cold worker took {} of a thousand",
        hits.iter().max().unwrap_or(&0)
    );
}

#[test]
fn a_dispatch_credits_the_worker_of_its_side() {
    let scorer = LeastLoad::new(0.15, 1024, 2000.0);
    let lease = Lease {
        issued_micros: 10,
        tokens: 100,
        ..Lease::default()
    };
    let target = Target {
        position: 0,
        id: WorkerId(1),
        dp_rank: 0,
        pair: Some(Pair {
            decode_position: 0,
            decode_id: WorkerId(2),
            ..Pair::default()
        }),
    };
    scorer.on_dispatched(&lease, &target, Side::Prefill, 0);
    scorer.on_dispatched(&lease, &target, Side::Decode, 0);
    assert_eq!(
        scorer.held(WorkerId(1)),
        1,
        "the prefill side credits the prefill"
    );
    assert_eq!(
        scorer.held(WorkerId(2)),
        1,
        "the decode side credits the pair's decode"
    );
    let single = Target {
        pair: None,
        ..target
    };
    scorer.on_dispatched(&lease, &single, Side::Single, 0);
    assert_eq!(scorer.held(WorkerId(1)), 2);
}

#[test]
fn two_ranks_of_one_worker_are_credited_and_released_apart() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    for (rank, c) in pool.iter_mut().enumerate() {
        c.id = WorkerId(7);
        c.dp_rank = rank as u16;
        c.dp_size = 2;
        c.load = Some(report(0, 0));
        c.load_sampled_at_micros = 1_000;
    }
    let lease = Lease {
        issued_micros: 2_000,
        tokens: 8_192,
        ..Lease::default()
    };
    ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    assert_eq!(
        (ll.held_at(WorkerId(7), 0), ll.held_at(WorkerId(7), 1)),
        (1, 0)
    );
    assert_eq!(ll.held(WorkerId(7)), 1);
    let mut scores = [0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(
        scores,
        [0.0, 1.0],
        "the credited rank costs more than its idle sibling"
    );
    pool[1].load_sampled_at_micros = 3_000;
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(
        ll.held_at(WorkerId(7), 0),
        1,
        "a sibling rank's report is not this rank's"
    );
    assert_eq!(scores, [0.0, 1.0]);
    pool[0].load_sampled_at_micros = 3_000;
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(ll.held(WorkerId(7)), 0);
    assert_eq!(scores, [1.0, 1.0]);
    let pair = Target {
        position: 0,
        id: WorkerId(1),
        dp_rank: 0,
        pair: Some(Pair {
            decode_position: 1,
            decode_id: WorkerId(7),
            decode_dp_rank: 1,
            ..Pair::default()
        }),
    };
    ll.on_dispatched(&lease, &pair, Side::Decode, 0);
    assert_eq!(
        (ll.held_at(WorkerId(7), 0), ll.held_at(WorkerId(7), 1)),
        (0, 1)
    );
    ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    ll.on_membership(&Membership::Resized(WorkerId(7)));
    assert_eq!(ll.held(WorkerId(7)), 0);
    ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    ll.on_dispatched(&lease, &pair, Side::Decode, 0);
    ll.on_membership(&Membership::Removed(WorkerId(7)));
    assert_eq!(ll.held(WorkerId(7)), 0);
}

#[test]
fn a_lane_filling_after_another_keeps_its_recent_credits_past_a_partial_release() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool: Vec<Candidate> = vec![candidate(0, 0)];
    pool[0].load = Some(report(0, 0));
    pool[0].load_sampled_at_micros = 1_000;
    let kept: Vec<u32> = vec![0];
    let book = |lane: usize, from: u64, count: u64, tokens: u32| {
        std::thread::scope(|s| {
            s.spawn(|| {
                take_lane(lane);
                for n in 0..count {
                    send_to(&ll, &pool[0], from + n, tokens);
                }
            });
        });
    };
    book(0, 2_000, RANK_CREDIT_KEPT, 7);
    book(1, 20_000, 1_000, 70);
    let every = RANK_CREDIT_KEPT + 1_000;
    assert_eq!(ll.held(pool[0].id) as u64, every, "every one counts");
    let mut scores = vec![0.0f32; 1];
    let mut sampled = pool.clone();
    sampled[0].load_sampled_at_micros = 15_000;
    ll.score(&RequestFacts::default(), &sampled, &kept, &mut scores);
    assert_eq!(ll.held(pool[0].id), 1_000, "the recent credits");
    assert_eq!(
        ll.held_word_at(pool[0].id, 0),
        (1_000 * 70, 1_000),
        "their token-work"
    );
}

#[test]
fn a_dispatch_past_the_bound_is_counted_and_its_row_reads_heavier_than_a_peer() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool: Vec<Candidate> = vec![candidate(0, 0), candidate(1, 0)];
    for row in &mut pool {
        row.load = Some(report(0, 0));
        row.load_sampled_at_micros = 1_000;
    }
    // On a thread of its own: a thread keeps the lane it took.
    let book = |row: usize, lane: usize, from: u64, count: u64| {
        take_lane(lane);
        for n in 0..count {
            send_to(&ll, &pool[row], from + n, 7);
        }
    };
    std::thread::scope(|s| {
        for row in 0..2 {
            s.spawn(move || book(row, 0, 2_000, 10));
            s.spawn(move || book(row, 1, 3_000, RANK_CREDIT_KEPT - 10));
        }
    });
    std::thread::scope(|s| {
        s.spawn(|| book(0, 2, 30_000, 1));
    });
    let past = RANK_CREDIT_KEPT + 1;
    assert_eq!(ll.held(pool[0].id) as u64, past, "the one past it counts");
    assert_eq!(ll.held_word_at(pool[0].id, 0), (past * 7, past));
    assert_eq!(ll.held(pool[1].id) as u64, RANK_CREDIT_KEPT);
    let mut scores = vec![0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &[0, 1], &mut scores);
    assert!(scores[1] > scores[0], "the peer at the bound reads lighter");
    std::thread::scope(|s| {
        for lane in 0..8 {
            s.spawn(move || book(0, lane, 40_000, 500));
        }
    });
    let past = past + 4_000;
    assert_eq!(ll.held(pool[0].id) as u64, past, "each one counts");
    assert_eq!(ll.held_word_at(pool[0].id, 0), (past * 7, past));
    std::thread::scope(|s| {
        for lane in 0..8 {
            s.spawn(move || book(0, lane, 50_000, 500));
        }
        s.spawn(|| {
            let mut sampled = pool.clone();
            for at in (2_000..50_000).step_by(16) {
                sampled[0].load_sampled_at_micros = at;
                ll.score(&RequestFacts::default(), &sampled, &[0, 1], &mut [0.0; 2]);
            }
        });
    });
    let mut sampled = pool.clone();
    sampled[0].load_sampled_at_micros = 49_999;
    ll.score(&RequestFacts::default(), &sampled, &[0, 1], &mut scores);
    assert_eq!(ll.held(pool[0].id), 4_000, "none of the newer went");
    assert_eq!(ll.held_word_at(pool[0].id, 0), (4_000 * 7, 4_000));
}

#[test]
fn two_rows_past_the_bound_share_small_sends_evenly() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    for row in &mut pool {
        row.load = Some(report(0, 0));
        row.load_sampled_at_micros = 1_000;
    }
    for n in 0..=RANK_CREDIT_KEPT {
        send_to(&ll, &pool[0], 2_000 + n, 1_024);
        send_to(&ll, &pool[1], 2_000 + n, 1_024);
    }
    let mut took = [0u32; 2];
    let mut scores = [0.0f32; 2];
    for n in 0..64 {
        ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
        let row = usize::from(scores[1] > scores[0]);
        took[row] += 1;
        send_to(&ll, &pool[row], 20_000 + n, 1);
    }
    assert_eq!(took, [32, 32]);
}

#[test]
fn a_row_past_the_bound_still_weighs_its_oldest_send() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    for row in &mut pool {
        row.load = Some(report(0, 0));
        row.load_sampled_at_micros = 1_000;
    }
    send_to(&ll, &pool[0], 2_000, 1_024);
    send_to(&ll, &pool[1], 2_000, 32);
    for n in 1..=RANK_CREDIT_KEPT {
        send_to(&ll, &pool[0], 2_000 + n, 16);
        if n < RANK_CREDIT_KEPT {
            send_to(&ll, &pool[1], 2_000 + n, 16);
        }
    }
    assert_eq!(ll.held_word_at(pool[0].id, 0), (132_096, 8_193));
    assert_eq!(ll.held_word_at(pool[1].id, 0), (131_088, 8_192));
    let mut scores = [0.0f32; 2];
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert!(scores[1] > scores[0], "the second reads lighter");
}

#[test]
fn a_fold_takes_the_rows_oldest_by_instant_across_interleaved_lanes() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool: Vec<Candidate> = vec![candidate(0, 0)];
    pool[0].load = Some(report(0, 0));
    pool[0].load_sampled_at_micros = 1_000;
    let kept: Vec<u32> = vec![0];
    let book = |lane: usize, from: u64, count: u64| {
        std::thread::scope(|s| {
            s.spawn(|| {
                take_lane(lane);
                for n in 0..count {
                    send_to(&ll, &pool[0], from + n, 7);
                }
            });
        });
    };
    book(1, 2_000, 1);
    book(0, 3_000, RANK_CREDIT_KEPT - 101);
    book(1, 20_000, 100);
    book(2, 30_000, 1);
    let mut scores = vec![0.0f32; 1];
    let mut sampled = pool.clone();
    sampled[0].load_sampled_at_micros = 2_000;
    ll.score(&RequestFacts::default(), &sampled, &kept, &mut scores);
    let every = RANK_CREDIT_KEPT + 1;
    assert_eq!(
        ll.held_word_at(pool[0].id, 0),
        (every * 7, every),
        "the old dispatch stands in the fold, past the sample"
    );
    let in_lanes = RANK_CREDIT_KEPT as usize - 1;
    assert_eq!(ll.lanes_and_folds_at(pool[0].id, 0), (in_lanes, [2, 0]));
    sampled[0].load_sampled_at_micros = 3_000;
    ll.score(&RequestFacts::default(), &sampled, &kept, &mut scores);
    let left = RANK_CREDIT_KEPT - 1;
    assert_eq!(
        ll.held_word_at(pool[0].id, 0),
        (left * 7, left),
        "the fold went whole at its own instant"
    );
    assert_eq!(ll.lanes_and_folds_at(pool[0].id, 0), (in_lanes, [0, 0]));
}

#[test]
fn a_settle_of_a_row_under_its_bound_moves_none() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool: Vec<Candidate> = vec![candidate(0, 0)];
    pool[0].load = Some(report(0, 0));
    pool[0].load_sampled_at_micros = 1_000;
    let kept: Vec<u32> = vec![0];
    let book = |lane: usize, from: u64, count: u64| {
        std::thread::scope(|s| {
            s.spawn(|| {
                take_lane(lane);
                for n in 0..count {
                    send_to(&ll, &pool[0], from + n, 7);
                }
            });
        });
    };
    book(0, 2_000, RANK_CREDIT_KEPT - 1);
    book(1, 20_000, 100);
    let mut scores = vec![0.0f32; 1];
    let mut sampled = pool.clone();
    sampled[0].load_sampled_at_micros = 15_000;
    ll.score(&RequestFacts::default(), &sampled, &kept, &mut scores);
    assert_eq!(ll.held(pool[0].id), 100, "the release past the older lane");
    assert_eq!(ll.lanes_and_folds_at(pool[0].id, 0), (100, [0, 0]));
    ll.settle_of(pool[0].id, 0);
    assert_eq!(
        ll.lanes_and_folds_at(pool[0].id, 0),
        (100, [0, 0]),
        "it folds no dispatch of a row under its bound"
    );
    assert_eq!(ll.held_word_at(pool[0].id, 0), (100 * 7, 100));
}

#[test]
fn a_dispatch_landing_behind_a_later_instant_keeps_its_lane_oldest_first() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool: Vec<Candidate> = vec![candidate(0, 0)];
    pool[0].load = Some(report(0, 0));
    pool[0].load_sampled_at_micros = 1_000;
    let kept: Vec<u32> = vec![0];
    for issued_micros in [20_000, 2_000] {
        let lease = Lease {
            issued_micros,
            tokens: 7,
            ..Lease::default()
        };
        ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    }
    let mut scores = vec![0.0f32; 1];
    let mut sampled = pool.clone();
    sampled[0].load_sampled_at_micros = 15_000;
    ll.score(&RequestFacts::default(), &sampled, &kept, &mut scores);
    assert_eq!(
        ll.held(pool[0].id),
        1,
        "the release through the older dispatch takes it from behind the later one"
    );
    assert_eq!(ll.held_word_at(pool[0].id, 0), (7, 1));
}

#[test]
fn concurrent_dispatches_and_releases_keep_the_tally_exact() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pool: Vec<Candidate> = (0..9).map(|i| candidate(i, 0)).collect();
    for c in &mut pool {
        c.load = Some(report(0, 0));
        c.load_sampled_at_micros = 1_000;
    }
    let kept: Vec<u32> = (0..9).collect();
    let sampled_at = |pool: &[Candidate], at: u64| -> Vec<Candidate> {
        let mut sampled = pool.to_vec();
        for c in &mut sampled {
            c.load_sampled_at_micros = at;
        }
        sampled
    };
    std::thread::scope(|s| {
        for t in 0..8u32 {
            let (ll, pool, kept, sampled_at) = (&ll, &pool, &kept, &sampled_at);
            s.spawn(move || {
                take_lane(t as usize);
                let mut scores = vec![0.0f32; 9];
                for n in 0..500u64 {
                    let lease = Lease {
                        issued_micros: 2_000 + n,
                        tokens: 7,
                        ..Lease::default()
                    };
                    ll.on_dispatched(&lease, &target_of(&pool[t as usize]), Side::Single, 0);
                    ll.on_dispatched(&lease, &target_of(&pool[8]), Side::Single, 0);
                    if n % 50 == 0 {
                        let midpoint = sampled_at(pool, 2_000 + n / 2);
                        ll.score(&RequestFacts::default(), &midpoint, kept, &mut scores);
                    }
                }
            });
        }
    });
    let mut scores = vec![0.0f32; 9];
    let midpoint = sampled_at(&pool, 2_250);
    ll.score(&RequestFacts::default(), &midpoint, &kept, &mut scores);
    for c in &pool[..8] {
        assert_eq!(ll.held(c.id), 249, "{:?}", c.id);
        assert_eq!(ll.held_word_at(c.id, 0), (249 * 7, 249), "{:?}", c.id);
    }
    assert_eq!(ll.held(pool[8].id), 8 * 249, "the shared rank");
    assert_eq!(
        ll.held_word_at(pool[8].id, 0),
        (8 * 249 * 7, 8 * 249),
        "the shared rank's word"
    );
    let past = sampled_at(&pool, 3_000);
    ll.score(&RequestFacts::default(), &past, &kept, &mut scores);
    assert!(past.iter().all(|c| ll.held(c.id) == 0));
    assert!(past.iter().all(|c| ll.held_word_at(c.id, 0) == (0, 0)));
}

#[test]
fn the_affinity_scorers_read_the_rows_facts() {
    let hashes = [1u64, 2, 3, 4];
    let facts = RequestFacts {
        block_hashes: &hashes,
        ..RequestFacts::default()
    };
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[1].session_hit = true;
    let mut scores = [0.0f32; 2];
    SessionAffinity.score(&facts, &pool, &kept(2), &mut scores);
    assert_eq!(scores, [0.0, 1.0]);
    assert!(SessionAffinity.needs().headers);
    assert!(LeastLoad::new(0.15, 1024, 2000.0).needs().loads);
}

#[test]
fn least_load_scores_by_no_fact_of_the_request_but_the_instant() {
    const NOW: u64 = 5_000;
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    assert!(!ll.reads_request());
    let mut pool = [candidate(0, 2), candidate(1, 0), candidate(2, 1)];
    pool[0].load = Some(report(1, 0));
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(report(0, 4096));
    pool[1].load_sampled_at_micros = 1_000;
    send_to(&ll, &pool[0], 2_000, 8_192);
    assert_eq!(ll.held(pool[0].id), 1);

    let plain = RequestFacts {
        seed: 7,
        now_micros: NOW,
        ..RequestFacts::default()
    };
    let unlike = unlike_the_default(7, NOW);
    let scored = |facts: &RequestFacts<'_>| {
        let mut scores = [0.0f32; 3];
        let band = ll.score(facts, &pool, &kept(3), &mut scores);
        let mut front = [0.0f32; 1];
        let asked = ll.score_front(facts, &pool, &kept(3), &[1], &mut front);
        (band, scores, asked, front)
    };
    let (band, scores, asked, front) = scored(&plain);
    assert_eq!((band, scores, asked, front), scored(&unlike));
    assert!(scores.iter().any(|&score| score != scores[0]), "{scores:?}");
}

#[test]
fn a_row_that_waits_ties_a_rated_row_at_the_mean_summed_in_the_rows_order() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    // (the rate stated, the tokens owed): one second for the first two
    // rows, two seconds for the rest.
    let reports = [
        (33_554_432, 33_554_432),
        (0, 6_291_456),
        (4_194_304, 8_388_608),
        (1, 2),
        (1, 2),
        (1, 2),
        (1, 2),
    ];
    let mut pool: Vec<Candidate> = (0..7).map(|at| candidate(at, 0)).collect();
    for (row, (live_rate, owed)) in pool.iter_mut().zip(reports) {
        row.role = Role::Prefill;
        row.load = Some(LoadRow {
            live_rate,
            ..report(0, owed)
        });
    }
    let facts = RequestFacts::default();
    assert_eq!(ll.mean_rate(&pool, &kept(7)), 6_291_456.0);
    let mut scores = [0.5f32; 7];
    let band = ll.score(&facts, &pool, &kept(7), &mut scores);
    assert_eq!(scores, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(band, TieBand(TIE_EPSILON_SECS));
    let mut front = [0.5f32; 2];
    let word = ll.score_front(&facts, &pool, &kept(7), &[0, 1], &mut front);
    assert_eq!(word, (TieBand::NORMALIZED, ScoreFront::Unsaid));
    assert_eq!(front, [1.0, 1.0]);

    let mut picks = [0usize; 7];
    for seed in 0..64u64 {
        let facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        let mut out = Targets::new();
        Best.pick(&facts, &pool, &kept(7), &scores, band, &mut out);
        picks[out.first().map(|t| t.position).unwrap_or(6) as usize] += 1;
    }
    assert!(picks[0] > 0 && picks[1] > 0, "{picks:?}");
    assert_eq!(picks[0] + picks[1], 64, "{picks:?}");
}

#[test]
fn every_row_that_waits_is_costed_once_where_more_wait_than_the_stage_lists() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let pool: Vec<Candidate> = (0..100u32)
        .map(|n| {
            let mut row = candidate(n, 0);
            row.load = Some(LoadRow {
                live_rate: if n % 5 == 0 { 1_000 } else { 0 },
                ..report(0, n * 1_000)
            });
            row
        })
        .collect();
    let waits = |row: &&Candidate| row.load.is_some_and(|load| load.live_rate == 0);
    assert!(pool.iter().filter(waits).count() > LISTED);
    let mut scores = vec![0.5f32; 100];
    ll.score(&RequestFacts::default(), &pool, &kept(100), &mut scores);
    let line: Vec<f32> = (0..100u32).map(|n| 1.0 - n as f32 / 99.0).collect();
    assert_eq!(scores, line);
}

#[test]
fn the_stages_costs_are_the_formulas_over_drawn_fleets() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = move |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let facts = RequestFacts::default();
    let mut most_waiting = 0;
    let roles = [Role::Single, Role::Decode, Role::Prefill, Role::Encode];
    for fleet in 0..100 {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let rows = 1 + draw(90) as u32;
        let mut pool: Vec<Candidate> = (0..rows)
            .map(|at| {
                let mut row = candidate(at, draw(6) as u32);
                row.role = if fleet % 2 == 0 {
                    Role::Prefill
                } else {
                    roles[draw(roles.len() as u64) as usize]
                };
                row
            })
            .collect();
        for row in &mut pool {
            let kind = draw(8);
            if kind == 0 {
                continue;
            }
            row.load = Some(LoadRow {
                running: draw(12) as u32,
                queued: draw(4) as u32,
                waiting_uncached_tokens: if draw(3) == 0 { 0 } else { draw(8_192) as u32 },
                active_kv_permille: draw(1_001) as u16,
                live_rate: if kind < 4 {
                    0
                } else {
                    500 + draw(3_500) as u32
                },
                ..LoadRow::default()
            });
            row.load_sampled_at_micros = 1_000;
            if draw(3) == 0 {
                send_to(&ll, row, 2_000, draw(4_096) as u32);
            }
        }
        let kept = kept(rows);
        let mut scores = vec![0.5f32; pool.len()];
        let band = ll.score(&facts, &pool, &kept, &mut scores);

        let mean = ll.mean_rate(&pool, &kept);
        let cost = |row: &Candidate| {
            row.load.as_ref().map(|report| {
                let sent = ll.sent.read(&facts, row);
                let running_mean =
                    ll.mean_prefill_tokens as f32 * LeastLoad::running_work_share(row.role);
                let sent_credit = SentCredit {
                    requests: sent.requests,
                    tokens: sent.tokens,
                    unsized_requests: sent.unsized_requests,
                };
                let owed = ll.owed_row(report, row.in_flight, sent_credit, running_mean, None);
                let drain = if LeastLoad::uses_default_rate(row.role) {
                    ll.default_throughput
                } else if report.live_rate > 0 {
                    report.live_rate as f32
                } else {
                    mean
                };
                ll.wait_of(report, owed, drain)
            })
        };
        let reported: Vec<Option<f32>> = pool.iter().map(cost).collect();
        let fleet_has_loads = reported.iter().any(Option::is_some);
        let least = reported
            .iter()
            .flatten()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let baseline = if least.is_finite() { least } else { 0.0 };
        let rate = if fleet_has_loads {
            mean
        } else {
            ll.default_throughput
        };
        let mut formula: Vec<f32> = pool
            .iter()
            .zip(&reported)
            .map(|(row, cost)| {
                cost.unwrap_or_else(|| {
                    let row_rate = if LeastLoad::uses_default_rate(row.role) {
                        ll.default_throughput
                    } else {
                        rate
                    };
                    ll.unreported_cost(row.role, row.in_flight, row_rate, fleet_has_loads, baseline)
                })
            })
            .collect();
        let span = normalize_costs(&mut formula);
        let formula_band = if span > 0.0 {
            TieBand((TIE_EPSILON_SECS / span).min(1.0))
        } else {
            TieBand::NORMALIZED
        };
        assert_eq!((scores, band), (formula, formula_band), "fleet {fleet}");
        let waits = |row: &&Candidate| {
            !LeastLoad::uses_default_rate(row.role)
                && row.load.is_some_and(|load| load.live_rate == 0)
        };
        most_waiting = most_waiting.max(pool.iter().filter(waits).count());
    }
    assert!(most_waiting > LISTED, "{most_waiting}");
}

#[test]
fn decode_rows_drain_at_default_throughput_and_ignore_live_rate() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut busy = candidate(0, 61);
    busy.role = Role::Decode;
    busy.load = Some(LoadRow {
        running: 54,
        queued: 7,
        kv_usage_permille: 600,
        active_kv_permille: 600,
        live_rate: 1_620,
        ..LoadRow::default()
    });
    busy.load_sampled_at_micros = 1_000;

    let mut light = candidate(1, 14);
    light.role = Role::Decode;
    light.load = Some(LoadRow {
        running: 14,
        queued: 0,
        kv_usage_permille: 110,
        active_kv_permille: 110,
        live_rate: 420,
        ..LoadRow::default()
    });
    light.load_sampled_at_micros = 1_000;

    let mut dark = candidate(2, 1);
    dark.role = Role::Decode;

    let pool = [busy, light, dark];
    assert_eq!(
        ll.mean_rate(&pool, &kept(3)),
        ll.default_throughput,
        "decode live_rate must not enter mean_rate"
    );

    let facts = RequestFacts::default();
    let mut scores = [0.0f32; 3];
    ll.score(&facts, &pool, &kept(3), &mut scores);
    assert!(
        scores[1] > scores[0],
        "light decode worker must beat busy decode worker: {scores:?}"
    );
    assert!(
        scores[1] > scores[2] && scores[2] > scores[0],
        "unreported decode worker must drain at default_throughput: {scores:?}"
    );

    send_to(&ll, &pool[1], 2_000, 128_000);
    let mut pair_scores = [0.0f32; 2];
    ll.score(&facts, &pool[..2], &kept(2), &mut pair_scores);
    assert!(
        pair_scores[0] > pair_scores[1],
        "busy wins the single turn after light takes a 128k prompt: {pair_scores:?}"
    );
    send_to(&ll, &pool[0], 2_001, 128_000);
    ll.score(&facts, &pool[..2], &kept(2), &mut pair_scores);
    assert!(
        pair_scores[1] > pair_scores[0],
        "light retakes the lead once both hold a 128k prompt: {pair_scores:?}"
    );
    let mut front = [0.0f32; 2];
    let (_, word) = ll.score_front(&facts, &pool[..2], &kept(2), &[0, 1], &mut front);
    assert_eq!(word, ScoreFront::Unsaid);
    assert_eq!(front, pair_scores);

    let overflow_ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut overflow: Vec<Candidate> = (0..(LISTED + 3))
        .map(|at| {
            let mut row = candidate(at as u32, 0);
            row.role = Role::Prefill;
            row.load = Some(LoadRow {
                running: 1,
                live_rate: 0,
                ..LoadRow::default()
            });
            row
        })
        .collect();
    overflow[0].load = Some(LoadRow {
        running: 1,
        live_rate: 20_000,
        ..LoadRow::default()
    });
    let decode_idx = LISTED + 2;
    overflow[decode_idx].role = Role::Decode;
    overflow[decode_idx].load = Some(LoadRow {
        running: 1,
        live_rate: 0,
        ..LoadRow::default()
    });
    let all_kept = kept(overflow.len() as u32);
    let mut mixed_scores = vec![0.0f32; overflow.len()];
    overflow_ll.score(&facts, &overflow, &all_kept, &mut mixed_scores);
    assert_eq!(
        mixed_scores[decode_idx], 0.0,
        "decode row behind LISTED waiting rows drains once at default_throughput"
    );
    assert_eq!(mixed_scores[0], 1.0);
    assert_eq!(mixed_scores[1], 1.0);
}

#[test]
fn single_rows_drain_at_default_throughput_and_ignore_live_rate() {
    let ll = LeastLoad::new(0.0, 1024, 2000.0);
    let mut busy = candidate(0, 10);
    busy.role = Role::Single;
    busy.load = Some(LoadRow {
        running: 10,
        queued: 2,
        live_rate: 2_000,
        ..LoadRow::default()
    });
    busy.load_sampled_at_micros = 1_000;

    let mut light = candidate(1, 1);
    light.role = Role::Single;
    light.load = Some(LoadRow {
        running: 1,
        queued: 0,
        live_rate: 100,
        ..LoadRow::default()
    });
    light.load_sampled_at_micros = 1_000;

    let pool = [busy, light];
    assert_eq!(
        ll.mean_rate(&pool, &kept(2)),
        ll.default_throughput,
        "single live_rate must not enter mean_rate"
    );

    let facts = RequestFacts::default();
    let mut scores = [0.0f32; 2];
    ll.score(&facts, &pool, &kept(2), &mut scores);
    assert!(
        scores[1] > scores[0],
        "light single worker must beat busy single worker despite lower gen_throughput: {scores:?}"
    );
}

#[test]
fn pair_fast_path_matches_general_scoring_across_roles_and_reports() {
    let make_ll = |limited: bool| {
        let settings = if limited {
            SentSettings {
                ttl_ms: Some(50),
                report_delay_ms: Some(5),
                ..SentSettings::default()
            }
        } else {
            SentSettings::default()
        };
        LeastLoad {
            feeds: true,
            ..LeastLoad::of_profile(0.15, 1024, 2000.0, Arc::new(DispatchCredit::new(settings)))
        }
    };
    fn general_unreported_or_mixed(
        ll: &LeastLoad,
        facts: &RequestFacts<'_>,
        pool: &[Candidate; 2],
    ) -> ([f32; 2], TieBand) {
        let mut out = [0.0f32; 2];
        let band = ll.costs::<true>(facts, pool, &[0, 1], &[0, 1], &mut out);
        (out, band)
    }

    let ll = make_ll(false);
    let facts = RequestFacts::default();
    let sample_report = LoadRow {
        running: 2,
        queued: 1,
        active_kv_permille: 600,
        live_rate: 1500,
        ..LoadRow::default()
    };
    let unreported_and_mixed = [
        (Role::Single, None, 2, Role::Single, None, 5),
        (Role::Single, None, 3, Role::Single, None, 3),
        (Role::Prefill, None, 0, Role::Decode, None, u32::MAX),
        (
            Role::Prefill,
            Some(sample_report),
            4,
            Role::Prefill,
            None,
            1,
        ),
        (Role::Single, None, 2, Role::Single, Some(sample_report), 3),
    ];
    for (r0, l0, f0, r1, l1, f1) in unreported_and_mixed {
        let mut c0 = candidate(0, f0);
        c0.role = r0;
        c0.load = l0;
        let mut c1 = candidate(1, f1);
        c1.role = r1;
        c1.load = l1;
        let pool = [c0, c1];
        let mut pair_scores = [0.0f32; 2];
        let pair_band = ll.score(&facts, &pool, &[0, 1], &mut pair_scores);
        let (general_scores, general_band) = general_unreported_or_mixed(&ll, &facts, &pool);
        assert_eq!((pair_scores, pair_band), (general_scores, general_band));
    }

    let roles = [Role::Single, Role::Decode, Role::Prefill, Role::Encode];
    let explicit_reported = [
        (
            Role::Prefill,
            LoadRow {
                running: 2,
                queued: 1,
                active_kv_permille: 750,
                live_rate: 0,
                ..LoadRow::default()
            },
            5,
            Role::Single,
            LoadRow {
                running: 1,
                queued: 0,
                active_kv_permille: 200,
                live_rate: 4000,
                ..LoadRow::default()
            },
            1,
        ),
        (
            Role::Prefill,
            LoadRow {
                running: 2,
                queued: 1,
                waiting_uncached_tokens: 2048,
                active_kv_permille: 999,
                live_rate: 0,
                ..LoadRow::default()
            },
            6,
            Role::Decode,
            LoadRow {
                running: 3,
                queued: 1,
                active_kv_permille: 1000,
                live_rate: 3000,
                ..LoadRow::default()
            },
            4,
        ),
        (
            Role::Encode,
            LoadRow {
                running: 1,
                queued: 0,
                live_rate: 0,
                ..LoadRow::default()
            },
            3,
            Role::Prefill,
            LoadRow {
                running: 2,
                queued: 0,
                live_rate: 4000,
                ..LoadRow::default()
            },
            2,
        ),
    ];
    for limited in [false, true] {
        let req_facts = RequestFacts {
            now_micros: 30_000,
            ..RequestFacts::default()
        };
        for &(r0, l0, f0, r1, l1, f1) in &explicit_reported {
            let ll_pair = make_ll(limited);
            let ll_general = make_ll(limited);
            let mut c0 = candidate(0, f0);
            c0.role = r0;
            c0.load = Some(l0);
            c0.load_sampled_at_micros = 10_000;
            let mut c1 = candidate(1, f1);
            c1.role = r1;
            c1.load = Some(l1);
            c1.load_sampled_at_micros = 10_000;
            let pool = [c0, c1];
            for (row, ts, tok) in [(0, 12_000, 1500), (0, 13_000, 0), (1, 8_000, 900)] {
                send_to(&ll_pair, &pool[row], ts, tok);
                send_to(&ll_general, &pool[row], ts, tok);
            }
            let mut pair_scores = [0.0f32; 2];
            let pair_band = ll_pair.score(&req_facts, &pool, &[0, 1], &mut pair_scores);
            let mut general_scores = [0.0f32; 2];
            let (general_band, front) =
                ll_general.score_front(&req_facts, &pool, &[0, 1], &[0, 1], &mut general_scores);
            assert_eq!(front, ScoreFront::Unsaid);
            assert_eq!((pair_scores, pair_band), (general_scores, general_band));
        }

        let mut page = [0; 256];
        page[1] = 80_000;
        let view = DecodeKv {
            pages: &[kv_page(page)],
            covered: false,
            mean_active_tokens: 40_000,
            #[cfg(feature = "in-process")]
            pool_rows: 2,
            #[cfg(feature = "in-process")]
            unread: None,
        };
        let req_facts = RequestFacts {
            decode_kv: Some(&view),
            ..req_facts
        };
        let mut state = 0x517c_c1b7_2722_0a95_u64 ^ u64::from(limited);
        let mut draw = move |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        };
        for case in 0..200 {
            let ll_pair = make_ll(limited);
            let ll_general = make_ll(limited);
            let mut make_row = |at: u32| {
                let running = draw(8) as u32;
                let queued = draw(5) as u32;
                let mut row = candidate(at, running + queued + draw(4) as u32);
                row.role = roles[draw(roles.len() as u64) as usize];
                row.load = Some(LoadRow {
                    running,
                    queued,
                    waiting_uncached_tokens: if draw(2) == 0 { 0 } else { draw(8_192) as u32 },
                    active_kv_permille: draw(1_001) as u16,
                    live_rate: if draw(2) == 0 {
                        0
                    } else {
                        500 + draw(3_500) as u32
                    },
                    ..LoadRow::default()
                });
                row.load_sampled_at_micros = 10_000;
                row
            };
            let mut pool = [make_row(0), make_row(1)];
            for row in &mut pool {
                if row.role == Role::Decode {
                    row.decode_slot = std::num::NonZeroU32::new(draw(3) as u32);
                }
            }
            for row in &pool {
                for _ in 0..draw(4) {
                    let ts = 6_000 + draw(20_000);
                    let tok = if draw(2) == 0 {
                        0
                    } else {
                        1 + draw(4_096) as u32
                    };
                    send_to(&ll_pair, row, ts, tok);
                    send_to(&ll_general, row, ts, tok);
                }
            }
            let mut pair_scores = [0.0f32; 2];
            let pair_band = ll_pair.score(&req_facts, &pool, &[0, 1], &mut pair_scores);
            let mut general_scores = [0.0f32; 2];
            let (general_band, front) =
                ll_general.score_front(&req_facts, &pool, &[0, 1], &[0, 1], &mut general_scores);
            assert_eq!(front, ScoreFront::Unsaid);
            assert_eq!(
                (pair_scores, pair_band),
                (general_scores, general_band),
                "limited={limited} case={case}"
            );
        }
    }

    let edges = [
        0.0f32,
        -0.0,
        1e-45,
        f32::MIN_POSITIVE,
        1.0,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for &a in &edges {
        for &b in &edges {
            let (mut o0, mut o1) = (0.0f32, 0.0f32);
            let pair_band = LeastLoad::normalize_pair(a, b, &mut o0, &mut o1);
            let pair_scores = [o0, o1];
            let mut general_scores = [a, b];
            let general_band = band_of(normalize_costs(&mut general_scores));
            assert_eq!(
                (pair_scores, pair_band),
                (general_scores, general_band),
                "a={a:?} b={b:?}"
            );
        }
    }
}

#[test]
fn near_full_kv_pressure_does_not_outweigh_a_deeper_queue() {
    use crate::{
        document::PolicySpec,
        engine::{
            decision::LiftedVeto,
            view::{Constraints, PoolFacts},
            Scratch,
        },
    };

    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let make_row = |at: u32, queued: u32, active_kv_permille: u16| {
        let mut row = candidate(at, 48 + queued);
        row.role = Role::Single;
        row.health.overloaded = true;
        row.load = Some(LoadRow {
            running: 48,
            queued,
            kv_usage_permille: active_kv_permille,
            active_kv_permille,
            ..LoadRow::default()
        });
        row
    };

    let facts = RequestFacts::default();
    for (deep_q, shallow_q, high_kv) in [(650, 580, 997), (680, 580, 1000)] {
        let pool = [make_row(0, deep_q, 935), make_row(1, shallow_q, high_kv)];
        let mut scores = [0.0f32; 2];
        ll.score(&facts, &pool, &kept(2), &mut scores);
        assert!(
            scores[1] > scores[0],
            "shallow queue ({shallow_q} at {high_kv} permille) must beat deeper queue ({deep_q} at 935 permille): {scores:?}"
        );
    }

    let engine = PolicySpec::preset("power_of_two")
        .expect("preset exists")
        .validate()
        .expect("preset validates");
    let pool = [make_row(0, 650, 935), make_row(1, 580, 997)];
    let pool_facts = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    for seed in 1..=8 {
        let req = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let decision = engine.decide(
            &req,
            &pool_facts,
            &pool,
            &Constraints::default(),
            &mut scratch,
        );
        let pick = decision.pick().expect("steered pick");
        assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
        assert_eq!(
            pick.targets.first().map(|t| t.position),
            Some(1),
            "seed {seed}: power_of_two under AllVetoed::Steer must pick shallower queue"
        );
    }
}

#[test]
fn short_prompt_credit_outweighs_running_decode_and_kv_delta() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let facts = RequestFacts::default();
    let mut scores = [0.0f32; 2];

    let mut pool = [candidate(0, 1), candidate(1, 1)];
    pool[0].load = Some(LoadRow {
        running: 0,
        active_kv_permille: 0,
        ..report(0, 0)
    });
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(LoadRow {
        running: 1,
        active_kv_permille: 2,
        ..report(1, 0)
    });
    pool[1].load_sampled_at_micros = 1_000;
    send_to(&ll, &pool[0], 2_000, 973);
    ll.score(&facts, &pool, &kept(2), &mut scores);
    assert!(
        scores[1] > scores[0],
        "running peer must beat worker actively prefilling 973 tokens: {scores:?}"
    );

    let ll_multi = LeastLoad::new(0.15, 1024, 2000.0);
    let mut multi = [candidate(0, 4), candidate(1, 4)];
    multi[0].load = Some(LoadRow {
        running: 3,
        active_kv_permille: 150,
        ..report(3, 0)
    });
    multi[0].load_sampled_at_micros = 1_000;
    multi[1].load = Some(LoadRow {
        running: 4,
        active_kv_permille: 180,
        ..report(4, 0)
    });
    multi[1].load_sampled_at_micros = 1_000;
    send_to(&ll_multi, &multi[0], 2_000, 1_024);
    ll_multi.score(&facts, &multi, &kept(2), &mut scores);
    assert!(
        scores[1] > scores[0],
        "peer at running=4 must beat worker at running=3 + 1024-token prefill: {scores:?}"
    );
}

#[test]
fn medium_and_long_prompt_credits_scale_with_prompt_tokens() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let facts = RequestFacts::default();
    let mut pool = [candidate(0, 2), candidate(1, 2), candidate(2, 1)];
    for row in &mut pool {
        row.load = Some(report(1, 0));
        row.load_sampled_at_micros = 1_000;
    }
    pool[2].load = Some(report(1, 16_384));
    send_to(&ll, &pool[0], 2_000, 8_192);
    send_to(&ll, &pool[1], 2_000, 32_768);
    let mut scores = [0.0f32; 3];
    ll.score(&facts, &pool, &kept(3), &mut scores);
    assert!(
        scores[0] > scores[2] && scores[2] > scores[1],
        "8k credit < 16k waiting queue < 32k credit: {scores:?}"
    );

    let ll_tie = LeastLoad::new(0.15, 1024, 2000.0);
    let mut pair = [candidate(0, 5), candidate(1, 2)];
    for row in &mut pair {
        row.load = Some(report(1, 0));
        row.load_sampled_at_micros = 1_000;
    }
    for n in 0..4u64 {
        send_to(&ll_tie, &pair[0], 2_000 + n, 8_192);
    }
    send_to(&ll_tie, &pair[1], 2_000, 32_768);
    let mut pair_scores = [0.0f32; 2];
    ll_tie.score(&facts, &pair, &kept(2), &mut pair_scores);
    assert_eq!(pair_scores, [1.0, 1.0]);
}

#[test]
fn decode_running_and_unsized_credits_stay_symmetric() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let facts = RequestFacts::default();
    let mut held = candidate(0, 67);
    held.role = Role::Decode;
    held.load = Some(report(67, 0));
    held.load_sampled_at_micros = 1_000;

    let mut idle = candidate(1, 0);
    idle.role = Role::Decode;
    idle.load = Some(report(0, 0));
    idle.load_sampled_at_micros = 1_000;

    for n in 0..67u64 {
        let pool = [held, idle];
        let mut scores = [0.0f32; 2];
        ll.score(&facts, &pool, &kept(2), &mut scores);
        assert!(
            scores[1] > scores[0],
            "ask {n}: idle decode with {n} unsized bookings must beat 67 running decodes: {scores:?}"
        );
        send_to(&ll, &idle, 2_000 + n, 0);
    }
    let mut scores = [0.0f32; 2];
    ll.score(&facts, &[held, idle], &kept(2), &mut scores);
    assert_eq!(
        scores,
        [1.0, 1.0],
        "67 unsized decode bookings must tie 67 running decodes"
    );

    let ll_unit = LeastLoad::new(0.15, 1024, 2000.0);
    let mut dec_a = candidate(0, 1);
    dec_a.role = Role::Decode;
    dec_a.load = Some(report(1, 0));
    dec_a.load_sampled_at_micros = 1_000;
    let mut dec_b = candidate(1, 0);
    dec_b.role = Role::Decode;
    dec_b.load = Some(report(0, 0));
    dec_b.load_sampled_at_micros = 1_000;
    send_to(&ll_unit, &dec_b, 2_000, 0);
    let mut unit_scores = [0.0f32; 2];
    ll_unit.score(&facts, &[dec_a, dec_b], &kept(2), &mut unit_scores);
    assert_eq!(
        unit_scores,
        [1.0, 1.0],
        "Role::Decode running=1 must tie one unsized decode credit"
    );

    let ll_single = LeastLoad::new(0.15, 1024, 2000.0);
    let mut sin_a = candidate(0, 1);
    sin_a.role = Role::Single;
    sin_a.load = Some(report(1, 0));
    sin_a.load_sampled_at_micros = 1_000;
    let mut sin_b = candidate(1, 0);
    sin_b.role = Role::Single;
    sin_b.load = Some(report(0, 0));
    sin_b.load_sampled_at_micros = 1_000;
    send_to(&ll_single, &sin_b, 2_000, 0);
    ll_single.score(&facts, &[sin_a, sin_b], &kept(2), &mut unit_scores);
    assert_eq!(
        unit_scores,
        [1.0, 0.0],
        "Role::Single running=1 (0.25x) must beat one unsized credit (1.0x)"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn scoped_walk_reprices_unaccounted_decoders_including_past_listed_limit() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        identity::basic::Worker,
        load::state::LoadSnapshot,
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus, WorkerType},
    };

    let make_worker = |url: String| -> Arc<dyn Worker> {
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
    let make_report = |running: i32, active: f64| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            max_total_num_tokens: 1_000_000,
            token_usage: active,
            active_token_usage: Some(active),
            ..Default::default()
        }],
        ..Default::default()
    };

    // d0: clean 600k/4; d1..=d35: 35 unaccounted decoders (past LISTED = 32);
    // d36: accounted 500k/3; d37: off-list clean 100k/100 (excluded from kept).
    let n_unaccounted = LISTED + 3;
    let total = 1 + n_unaccounted + 2;
    let workers: Vec<Arc<dyn Worker>> = (0..total)
        .map(|i| make_worker(format!("http://walk-d{i}:8000")))
        .collect();
    for _ in 0..4 {
        workers[0].increment_load();
    }
    for w in &workers[1..=n_unaccounted] {
        for _ in 0..5 {
            w.increment_load();
        }
    }
    for _ in 0..3 {
        workers[1 + n_unaccounted].increment_load();
    }
    for _ in 0..100 {
        workers[2 + n_unaccounted].increment_load();
    }
    let entries: Vec<_> = workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let rep = if i == 0 {
                make_report(4, 0.60)
            } else if i <= n_unaccounted {
                make_report(0, 0.0)
            } else if i == 1 + n_unaccounted {
                make_report(3, 0.50)
            } else {
                make_report(100, 0.10)
            };
            (w.url().to_owned(), rep)
        })
        .collect();
    let loads = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        workers.iter().find(|w| w.url() == url).cloned()
    });
    assert!(
        loads.decode_active_kv_mean("m") < 20_000,
        "off-list d37 lowers fleet/model mean well below 150k"
    );

    let candidates: Vec<Candidate> = workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let (running, permille, in_flight) = if i == 0 {
                (4, 600, 4)
            } else if i <= n_unaccounted {
                (0, 0, 5)
            } else if i == 1 + n_unaccounted {
                (3, 500, 3)
            } else {
                (100, 100, 100)
            };
            let (_, _, slot) = loads.decode_report(w.as_ref()).expect("decode report");
            let mut c = candidate(i as u32, in_flight);
            c.role = Role::Decode;
            c.decode_slot = slot;
            c.load = Some(LoadRow {
                running,
                active_kv_permille: permille,
                ..LoadRow::default()
            });
            c.load_sampled_at_micros = 10_000;
            c
        })
        .collect();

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
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let kept_rows: Vec<u32> = (0..(2 + n_unaccounted) as u32).collect();
    let mut scores = vec![0.0f32; kept_rows.len()];
    ll.score(&facts, &candidates, &kept_rows, &mut scores);

    let accounted_idx = 1 + n_unaccounted;
    assert_eq!(
        scores[accounted_idx], 1.0,
        "accounted 500k/3 decoder must win over 600k/4 and unaccounted peers: {scores:?}"
    );
    assert!(
        scores[0] > scores[1],
        "600k/4 must beat 5 unaccounted decoders priced at scoped mean (157k): {scores:?}"
    );
    for idx in 1..=n_unaccounted {
        assert_eq!(
            scores[idx], scores[1],
            "unaccounted row {idx} (including past LISTED={LISTED}) must match row 1"
        );
        assert!(
            scores[0] > scores[idx],
            "600k/4 must beat unaccounted row {idx} past LISTED"
        );
    }
}

#[cfg(feature = "in-process")]
#[test]
fn score_front_matches_score_with_scoped_decode_denominators() {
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
    let make_report = |running: i32, active: f64| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            max_total_num_tokens: 1_000_000,
            token_usage: active,
            active_token_usage: Some(active),
            ..Default::default()
        }],
        ..Default::default()
    };

    let workers = [
        make_worker("http://sf-d0:8000"),
        make_worker("http://sf-d1:8000"),
        make_worker("http://sf-d2:8000"),
    ];
    for _ in 0..4 {
        workers[0].increment_load();
    }
    for _ in 0..5 {
        workers[1].increment_load();
    }
    for _ in 0..100 {
        workers[2].increment_load();
    }
    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (workers[0].url().to_owned(), make_report(4, 0.60)),
            (workers[1].url().to_owned(), make_report(0, 0.0)),
            (workers[2].url().to_owned(), make_report(100, 0.10)),
        ],
        |url| workers.iter().find(|w| w.url() == url).cloned(),
    );

    let mut pool = [
        {
            let mut c = candidate(0, 4);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(workers[0].as_ref()).expect("d0").2;
            c.load = Some(LoadRow {
                running: 4,
                active_kv_permille: 600,
                ..LoadRow::default()
            });
            c
        },
        {
            let mut c = candidate(1, 5);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(workers[1].as_ref()).expect("d1").2;
            c.load = Some(LoadRow {
                running: 0,
                ..LoadRow::default()
            });
            c
        },
        {
            let mut c = candidate(2, 100);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(workers[2].as_ref()).expect("d2").2;
            c.load = Some(LoadRow {
                running: 100,
                active_kv_permille: 100,
                ..LoadRow::default()
            });
            c
        },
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
    let ll = LeastLoad::new(0.15, 1024, 2000.0);

    // 1. asked == kept == [0, 1]: score and score_front match to the bit and exclude d2.
    let mut s_score = [0.0f32; 2];
    let b_score = ll.score(&facts, &pool, &[0, 1], &mut s_score);
    let mut s_front = [0.0f32; 2];
    let (b_front, front) = ll.score_front(&facts, &pool, &[0, 1], &[0, 1], &mut s_front);
    assert_eq!(front, ScoreFront::Unsaid);
    assert_eq!((s_score, b_score), (s_front, b_front));
    assert!(
        s_score[0] > s_score[1],
        "d0 (600k/4) must beat d1 (5 * 150k = 750k): {s_score:?}"
    );

    // 2. Strict front [0, 1] of kept [0, 1, 2] with an unaccounted decoder falls back to Whole
    // when pool_rows != kept.len(), and stays on the fast path when pool_rows == kept.len().
    let (_, front_strict) = ll.score_front(&facts, &pool, &[0, 1, 2], &[0, 1], &mut s_front);
    assert_eq!(front_strict, ScoreFront::Whole);

    let exact_view = DecodeKv {
        pool_rows: 3,
        ..view
    };
    let exact_facts = RequestFacts {
        decode_kv: Some(&exact_view),
        ..facts
    };
    let (_, front_exact) = ll.score_front(&exact_facts, &pool, &[0, 1, 2], &[0, 1], &mut s_front);
    assert_eq!(front_exact, ScoreFront::Unsaid);

    // 3. Mixed 2-row pair (covered=false, one decoder missing decode_slot): exact parity.
    pool[1].decode_slot = None;
    let mixed_view = DecodeKv {
        covered: false,
        ..view
    };
    let mixed_facts = RequestFacts {
        decode_kv: Some(&mixed_view),
        ..facts
    };
    let b_mixed_score = ll.score(&mixed_facts, &pool, &[0, 1], &mut s_score);
    let (b_mixed_front, front_mixed) =
        ll.score_front(&mixed_facts, &pool, &[0, 1], &[0, 1], &mut s_front);
    assert_eq!(front_mixed, ScoreFront::Unsaid);
    assert_eq!((s_score, b_mixed_score), (s_front, b_mixed_front));
}

#[cfg(feature = "in-process")]
#[test]
fn scoped_walk_repricing_matches_owed_row_and_absorbs_transfer_excess() {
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

    // d0: clean 40k/4, d1: 35k-token waiter with 2 in_flight and 35k active KV,
    // d2: clean 50k/5, d3: off-list clean 100k/100 (excluded from kept).
    let workers = [
        make_worker("http://tr-d0:8000"),
        make_worker("http://tr-d1:8000"),
        make_worker("http://tr-d2:8000"),
        make_worker("http://tr-d3:8000"),
    ];
    for _ in 0..4 {
        workers[0].increment_load();
    }
    for _ in 0..2 {
        workers[1].increment_load();
    }
    for _ in 0..5 {
        workers[2].increment_load();
    }
    for _ in 0..100 {
        workers[3].increment_load();
    }
    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (workers[0].url().to_owned(), make_report(4, 0, 0, 0.04)),
            (
                workers[1].url().to_owned(),
                make_report(0, 1, 35_000, 0.035),
            ),
            (workers[2].url().to_owned(), make_report(5, 0, 0, 0.05)),
            (workers[3].url().to_owned(), make_report(100, 0, 0, 0.10)),
        ],
        |url| workers.iter().find(|w| w.url() == url).cloned(),
    );

    let candidates = [
        {
            let mut c = candidate(0, 4);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(workers[0].as_ref()).expect("d0").2;
            c.load = Some(LoadRow {
                running: 4,
                active_kv_permille: 40,
                ..LoadRow::default()
            });
            c
        },
        {
            let mut c = candidate(1, 2);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(workers[1].as_ref()).expect("d1").2;
            c.load = Some(LoadRow {
                running: 0,
                queued: 1,
                waiting_uncached_tokens: 35_000,
                active_kv_permille: 35,
                ..LoadRow::default()
            });
            c
        },
        {
            let mut c = candidate(2, 5);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(workers[2].as_ref()).expect("d2").2;
            c.load = Some(LoadRow {
                running: 5,
                active_kv_permille: 50,
                ..LoadRow::default()
            });
            c
        },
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
    let ll = LeastLoad::new(0.15, 1024, 2000.0);

    // Scoped mean over d0 (40k/4) and d2 (50k/5) is 10,000; d1's 35k active KV is explained by its
    // 35k waiting queue (excess_kv = 0), so its 1 unaccounted request adds 10k -> 45k total.
    let mut scores = [0.0f32; 3];
    ll.score(&facts, &candidates, &[0, 1, 2], &mut scores);
    assert!(
        scores[0] > scores[1] && scores[1] > scores[2],
        "waiter (45k) must rank strictly between 40k/4 and 50k/5 peers: {scores:?}"
    );

    // Direct walk check: repriced wait must match wait_of(r, owed_row(..., Some((35k, 10k))), ...)
    // to the bit.
    let pass = ll.sent.reads_unlimited();
    let sends = pass.rows();
    let mut raw_waits = [0.0f32; 3];
    let mut walked = Walked::default();
    ll.walk::<true, true, false, false>(
        &facts,
        &candidates,
        &[0, 1, 2],
        &mut raw_waits,
        &sends,
        &mut walked,
    );
    let r1 = candidates[1].load.as_ref().expect("d1 load");
    let expected_wait = ll.wait_of(
        r1,
        ll.owed_row(r1, 2, SentCredit::default(), 1024.0, Some((35_000, 10_000))),
        ll.default_throughput,
    );
    assert_eq!(
        raw_waits[1].to_bits(),
        expected_wait.to_bits(),
        "walk repricing must match wait_of(owed_row) to the bit"
    );

    // A send landing on d1 while d2 is read must not change the price of d1.
    use crate::tracking::rank_credit::SendSize;
    struct RacingSends {
        calls: [Cell<u32>; 3],
        credit: RankCredit,
    }
    impl ReportedSends for RacingSends {
        fn reported(&self, row: &Candidate) -> SentCredit {
            self.entry(row)
                .map_or_else(SentCredit::default, |(since, at)| since.sent_through(at))
        }

        fn entry(&self, row: &Candidate) -> Option<(&RankCredit, u64)> {
            let slot = &self.calls[row.position as usize];
            slot.set(slot.get() + 1);
            if row.position == 2 {
                self.credit.record(3, SendSize::stated(1_024));
            }
            (row.position == 1).then_some((&self.credit, 0))
        }
    }
    let racing = RacingSends {
        calls: [Cell::new(0), Cell::new(0), Cell::new(0)],
        credit: RankCredit::default(),
    };
    racing.credit.record(1, SendSize::stated(5_000));
    racing.credit.record(2, SendSize::stated(0));
    let mut credited = candidates;
    credited[1].in_flight = 4;
    let mut raced_waits = [0.0f32; 3];
    let mut raced_walked = Walked::default();
    ll.walk::<true, true, false, false>(
        &facts,
        &credited,
        &[0, 1, 2],
        &mut raced_waits,
        &racing,
        &mut raced_walked,
    );
    assert_eq!(
        racing.calls.each_ref().map(Cell::get),
        [1, 1, 1],
        "each candidate's dispatch credits must be observed once per walk"
    );
    let credit = SentCredit {
        requests: 2,
        tokens: 5_000,
        unsized_requests: 1,
    };
    let owed = ll.owed_row(r1, 4, credit, 1024.0, Some((35_000, 10_000)));
    assert_eq!(owed, 51_024.0);
    let late = racing.credit.sent_now();
    assert_eq!(
        ll.owed_row(r1, 4, late, 1024.0, Some((35_000, 10_000))),
        42_048.0
    );
    assert_eq!(
        raced_waits[1].to_bits(),
        ll.wait_of(r1, owed, ll.default_throughput).to_bits(),
        "scoped pricing must include both sized and unsized sends exactly once"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn tokenspeed_decode_least_load_prices_resident_kv_tokens() {
    use smg_worker::{
        identity::basic::Worker,
        load::state::LoadSnapshot,
        model_card::ModelCard,
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{
            RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus, WorkerType,
        },
    };

    use crate::engine::view::DecodeKv;

    let make_worker = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .models(vec![ModelCard::new("m")])
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::TokenSpeed)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let make_report = |running: i32, resident: i64| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            num_resident_tokens: Some(resident),
            ..Default::default()
        }],
        ..Default::default()
    };

    let heavy = make_worker("grpc://ts-heavy:50051");
    let light = make_worker("grpc://ts-light:50051");
    heavy.increment_load();
    light.increment_load();
    light.increment_load();

    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (heavy.url().to_owned(), make_report(1, 32_000)),
            (light.url().to_owned(), make_report(2, 2_000)),
        ],
        |url| {
            [Arc::clone(&heavy), Arc::clone(&light)]
                .into_iter()
                .find(|w| w.url() == url)
        },
    );
    assert!(loads.all_decodes_measured());

    let pool = [
        {
            let mut c = candidate(0, 1);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(heavy.as_ref()).expect("heavy").2;
            c.load = Some(LoadRow {
                running: 1,
                ..LoadRow::default()
            });
            c
        },
        {
            let mut c = candidate(1, 2);
            c.role = Role::Decode;
            c.decode_slot = loads.decode_report(light.as_ref()).expect("light").2;
            c.load = Some(LoadRow {
                running: 2,
                ..LoadRow::default()
            });
            c
        },
    ];
    let view = DecodeKv {
        pages: loads.decode_pages(),
        covered: loads.all_decodes_measured(),
        mean_active_tokens: loads.decode_active_kv_mean("m"),
        pool_rows: 2,
        unread: None,
    };
    let facts = RequestFacts {
        now_micros: 30_000,
        decode_kv: Some(&view),
        ..RequestFacts::default()
    };
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut scores = [0.0f32; 2];
    ll.score(&facts, &pool, &[0, 1], &mut scores);
    assert!(
        scores[1] > scores[0],
        "light (2 reqs, 2k resident) must outrank heavy (1 req, 32k resident): {scores:?}"
    );
}

#[cfg(feature = "in-process")]
mod unread_prompt_tests {
    use std::{
        cell::Cell,
        sync::Arc,
        time::{Duration, Instant},
    };

    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        load::state::{LoadKey, LoadSnapshot, URL_LOOKUPS},
        model_card::ModelCard,
        runtime::{PoolRoutingSummary, WorkerRuntime},
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry},
        worker::{
            ConnectionMode, LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse,
            WorkerStatus, WorkerType,
        },
    };

    use super::*;
    use crate::engine::view::DecodeKv;

    struct UnreadFixture {
        registry: Arc<WorkerRegistry>,
        monitor: Arc<WorkerMonitor>,
        workers: Vec<Arc<dyn Worker>>,
        states: Vec<Arc<WorkerRuntime>>,
        tick: u64,
    }

    impl UnreadFixture {
        fn new_for_model(model: &str, stated: &[Option<u32>], running: &[u32]) -> Self {
            let registry = Arc::new(WorkerRegistry::new());
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                60,
                false,
                true,
            ));
            let mut workers = Vec::with_capacity(stated.len());
            let mut states = Vec::with_capacity(stated.len());
            for i in 0..stated.len() {
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://u{i}:50051"))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .model(ModelCard::new(model))
                        .build(),
                );
                worker.set_status(WorkerStatus::Ready);
                registry.register(Arc::clone(&worker)).expect("register");
                states.push(worker.runtime_state().expect("runtime"));
                workers.push(worker);
            }
            let mut f = Self {
                registry,
                monitor,
                workers,
                states,
                tick: 1,
            };
            f.push_all(stated, running);
            f
        }

        fn new(stated: &[Option<u32>]) -> Self {
            Self::new_for_model("m", stated, &vec![0; stated.len()])
        }

        fn push_all(&mut self, stated: &[Option<u32>], running: &[u32]) {
            let at = Instant::now() + Duration::from_secs(self.tick);
            self.tick += 1;
            for ((worker, &tokens), &run) in self.workers.iter().zip(stated).zip(running) {
                let record = EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: run,
                    prefill_pending_tokens: tokens,
                    ..Default::default()
                };
                self.monitor.apply_pushed_load(worker, 0, &record, at);
            }
            self.monitor.flush_pushed_for_test();
        }

        fn snap(&self) -> Arc<LoadSnapshot> {
            self.monitor.load_snapshot()
        }

        fn joined<'a>(
            &self,
            snap: &'a LoadSnapshot,
            reported: &[bool],
        ) -> (&'a LoadSnapshot, bool) {
            let table = snap.unread_table();
            let mut covered = !self.workers.is_empty();
            for ((state, worker), &has_report) in
                self.states.iter().zip(&self.workers).zip(reported)
            {
                if has_report {
                    covered &= table.get(state.load_key(), worker.as_ref()).is_some();
                }
            }
            (snap, covered)
        }

        fn view(snap: &LoadSnapshot, covered: bool) -> DecodeKv<'_> {
            DecodeKv {
                pages: &[],
                covered: false,
                mean_active_tokens: 0,
                pool_rows: 0,
                unread: Some((snap.unread_table(), covered)),
            }
        }
    }

    fn single_pool(running: &[u32]) -> Vec<Candidate> {
        running
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let mut c = candidate(i as u32, 0);
                c.load = Some(report(r, 0));
                c.load_sampled_at_micros = 1_000;
                c.decode_slot = LoadKey::for_url(&format!("grpc://u{i}:50051")).slot();
                c
            })
            .collect()
    }

    fn best_of(ll: &LeastLoad, facts: &RequestFacts<'_>, pool: &[Candidate]) -> usize {
        let mut scores = vec![0.0f32; pool.len()];
        let kept = kept(pool.len() as u32);
        ll.score(facts, pool, &kept, &mut scores);
        let best = scores.iter().copied().fold(f32::MIN, f32::max);
        scores.iter().position(|s| *s == best).expect("a best")
    }

    #[tokio::test]
    async fn reading_worker_is_passed_and_own_sends_count_once() {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let mut fx = UnreadFixture::new(&[Some(20_000), Some(0)]);
        let pool = single_pool(&[3, 3]);
        {
            let snap = fx.snap();
            let (rows, covered) = fx.joined(&snap, &[true, true]);
            let view = UnreadFixture::view(rows, covered);
            let facts = RequestFacts {
                decode_kv: Some(&view),
                ..RequestFacts::default()
            };
            assert_eq!(best_of(&ll, &facts, &pool), 1);
            send_to(&ll, &pool[1], 2_000, 4_000);
        }
        fx.push_all(&[Some(5_000), Some(4_000)], &[3, 3]);
        let snap = fx.snap();
        let (rows, covered) = fx.joined(&snap, &[true, true]);
        let view = UnreadFixture::view(rows, covered);
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        assert_eq!(best_of(&ll, &facts, &pool), 1);
    }

    #[tokio::test]
    async fn mixed_pool_prices_every_row_as_main_in_one_pass() {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let fx = UnreadFixture::new(&[Some(20_000), Some(0), None]);
        let snap = fx.snap();
        let (rows, covered) = fx.joined(&snap, &[true, true, true]);
        assert!(!covered);
        let view = UnreadFixture::view(rows, covered);
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        let pool = single_pool(&[1, 3, 2]);
        let kept_all = kept(3);
        let (mut mixed, mut plain) = ([0.0f32; 3], [0.0f32; 3]);
        ll.score(&facts, &pool, &kept_all, &mut mixed);
        ll.score(&RequestFacts::default(), &pool, &kept_all, &mut plain);
        assert_eq!(mixed, plain);

        let mut mixed_pair = [0.0f32; 2];
        let mut plain_pair = [0.0f32; 2];
        let pair = [pool[0], pool[2]];
        ll.score(&facts, &pair, &kept(2), &mut mixed_pair);
        ll.score(&RequestFacts::default(), &pair, &kept(2), &mut plain_pair);
        assert_eq!(mixed_pair, plain_pair);

        // A pass that keeps two stating rows out of a mixed pool compares them by unread.
        let mut stating_pair = [0.0f32; 2];
        ll.score(&facts, &pool, &[0, 1], &mut stating_pair);
        assert!(stating_pair[1] > stating_pair[0]);

        let (mut front, mut plain_front) = ([0.0f32; 2], [0.0f32; 2]);
        let (_, said) = ll.score_front(&facts, &pool, &kept_all, &[0, 1], &mut front);
        let (_, plain_said) = ll.score_front(
            &RequestFacts::default(),
            &pool,
            &kept_all,
            &[0, 1],
            &mut plain_front,
        );
        // Mixed snapshot cannot certify kept \ asked without scoring the whole pool.
        assert_eq!(said, ScoreFront::Whole);
        assert_eq!(plain_said, ScoreFront::Unsaid);

        let homogeneous = UnreadFixture::new(&[Some(20_000), Some(0), Some(5_000)]);
        let hsnap = homogeneous.snap();
        let (hrows, hcovered) = homogeneous.joined(&hsnap, &[true, true, true]);
        assert!(hcovered);
        let hview = UnreadFixture::view(hrows, hcovered);
        let hfacts = RequestFacts {
            decode_kv: Some(&hview),
            ..RequestFacts::default()
        };
        let mut hfront = [0.0f32; 2];
        let (_, hsaid) = ll.score_front(&hfacts, &pool, &kept_all, &[0, 1], &mut hfront);
        assert_eq!(hsaid, ScoreFront::Unsaid);
        assert!(hfront[1] > hfront[0]);
    }

    #[tokio::test]
    async fn queue_dominates_zero_unread() {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let fx = UnreadFixture::new(&[Some(0), Some(70_000)]);
        let snap = fx.snap();
        let (rows, covered) = fx.joined(&snap, &[true, true]);
        let view = UnreadFixture::view(rows, covered);
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        let mut pool = single_pool(&[1, 1]);
        pool[0].load.as_mut().unwrap().waiting_uncached_tokens = 80_000;
        assert_eq!(best_of(&ll, &facts, &pool), 1);
    }

    #[tokio::test]
    async fn multi_rank_push_is_ignored_at_read_time() {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let fx = UnreadFixture::new(&[Some(0), Some(0)]);
        let multi_snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (
                    fx.workers[0].url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 2,
                        source: LoadReportSource::Events,
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            prefill_pending_tokens: Some(20_000),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                ),
                (
                    fx.workers[1].url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        source: LoadReportSource::Events,
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            prefill_pending_tokens: Some(0),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                ),
            ],
            |url| fx.workers.iter().find(|w| w.url() == url).cloned(),
        );
        let (rows, covered) = fx.joined(&multi_snap, &[true, true]);
        assert!(!covered);
        let view = UnreadFixture::view(rows, covered);
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        let pool = single_pool(&[1, 3]);
        let (mut got, mut plain) = ([0.0f32; 2], [0.0f32; 2]);
        ll.score(&facts, &pool, &kept(2), &mut got);
        ll.score(&RequestFacts::default(), &pool, &kept(2), &mut plain);
        assert_eq!(got, plain);
    }

    #[tokio::test]
    async fn polled_only_report_and_non_single_role_fall_back_to_main() {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let fx = UnreadFixture::new(&[Some(20_000), Some(0)]);
        let snap = fx.snap();
        let (rows, covered) = fx.joined(&snap, &[true, true]);
        let view = UnreadFixture::view(rows, covered);
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        let mut decode_pool = single_pool(&[1, 3]);
        for c in &mut decode_pool {
            c.role = Role::Decode;
        }
        let (mut got, mut plain) = ([0.0f32; 2], [0.0f32; 2]);
        ll.score(&facts, &decode_pool, &kept(2), &mut got);
        ll.score(&RequestFacts::default(), &decode_pool, &kept(2), &mut plain);
        assert_eq!(got, plain);

        let polled_snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (
                    fx.workers[0].url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        source: LoadReportSource::Poll,
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            prefill_pending_tokens: Some(20_000),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                ),
                (
                    fx.workers[1].url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        source: LoadReportSource::Poll,
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            prefill_pending_tokens: Some(0),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                ),
            ],
            |url| fx.workers.iter().find(|w| w.url() == url).cloned(),
        );
        let (prows, pcovered) = fx.joined(&polled_snap, &[true, true]);
        assert!(!pcovered);
        let polled_view = UnreadFixture::view(prows, pcovered);
        let polled_facts = RequestFacts {
            decode_kv: Some(&polled_view),
            ..RequestFacts::default()
        };
        let pool = single_pool(&[1, 3]);
        ll.score(&polled_facts, &pool, &kept(2), &mut got);
        ll.score(&RequestFacts::default(), &pool, &kept(2), &mut plain);
        assert_eq!(got, plain);
    }

    #[tokio::test]
    async fn pending_worker_before_first_report_and_u32_max_count() {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let fx = UnreadFixture::new(&[Some(u32::MAX), Some(0), None]);
        let snap = fx.snap();
        let (rows, covered) = fx.joined(&snap, &[true, true, false]);
        assert!(covered);
        let view = UnreadFixture::view(rows, covered);
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        let mut pool = single_pool(&[1, 3, 0]);
        pool[2].load = None;
        pool[2].in_flight = 5;
        let mut scores = [0.0f32; 3];
        ll.score(&facts, &pool, &kept(3), &mut scores);
        assert!(scores.iter().all(|s| s.is_finite()));
        assert!(
            scores[1] > scores[0],
            "u32::MAX stating worker must score worse than idle stating peer: {scores:?}"
        );
    }

    #[tokio::test]
    async fn url_lookups_zero_on_stating_pass_and_silent_model_stays_isolated() {
        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                records::{self, DecisionClock, Live, PoolRecords},
                view::{Constraints, Phase},
            },
        };

        let fx = UnreadFixture::new_for_model("m-grpc", &[Some(20_000), Some(0)], &[1, 3]);
        let http0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://h0:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("m-http"))
                .build(),
        );
        let http1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://h1:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("m-http"))
                .build(),
        );
        for w in [&http0, &http1] {
            w.set_status(WorkerStatus::Ready);
            fx.registry.register(Arc::clone(w)).expect("register http");
        }
        let silent_workers = vec![http0, http1];
        let snap = fx.snap();
        let clock = DecisionClock::new();
        let mut doc = PolicySpec::preset("least_load").expect("preset");
        doc.generation = 1;
        let spec = AppliedSpec::validate(&doc).expect("valid");
        let grpc_pool = PoolRecords::new(&fx.workers, &spec, &clock);
        let silent_pool = PoolRecords::new(&silent_workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&snap), None);
        let cx = Constraints::default();

        let before = URL_LOOKUPS.with(Cell::get);
        let mut facts = RequestFacts {
            model: "m-grpc",
            phase: Phase::Single,
            seed: 7,
            ..RequestFacts::default()
        };
        let decision = records::decide(
            spec.engine(),
            &grpc_pool,
            &fx.workers,
            &live,
            &mut facts,
            &cx,
        );
        assert_eq!(
            decision.pick().expect("pick").targets.as_slice()[0].position,
            1
        );
        let second = records::decide(
            spec.engine(),
            &grpc_pool,
            &fx.workers,
            &live,
            &mut facts,
            &cx,
        );
        assert_eq!(
            second.pick().expect("pick").targets.as_slice()[0].position,
            1
        );
        assert_eq!(grpc_pool.conversions(), 1);
        let mut silent_facts = RequestFacts {
            model: "m-http",
            phase: Phase::Single,
            ..RequestFacts::default()
        };
        assert!(crate::engine::records::with_unread!(
            live,
            (spec.engine(), &silent_pool, &silent_workers),
            &mut silent_facts,
            false,
            |f| f.decode_kv.is_none()
        ));
        let mut fleet_facts = RequestFacts {
            model: "",
            phase: Phase::Single,
            ..RequestFacts::default()
        };
        assert!(crate::engine::records::with_unread!(
            live,
            (spec.engine(), &grpc_pool, &fx.workers),
            &mut fleet_facts,
            false,
            |f| f
                .decode_kv
                .is_some_and(|v| v.pages.is_empty() && v.unread.is_some_and(|(_, c)| c))
        ));
        let empty_drawn = DecodeKv {
            pages: &[],
            covered: false,
            mean_active_tokens: 0,
            pool_rows: 0,
            unread: Some((snap.unread_table(), false)),
        };
        let empty_facts = RequestFacts {
            decode_kv: Some(&empty_drawn),
            ..RequestFacts::default()
        };
        let mut unslotted = single_pool(&[1])[0];
        unslotted.decode_slot = None;
        assert_eq!(empty_facts.unread_at(&unslotted), None);
        assert_eq!(
            URL_LOOKUPS.with(Cell::get) - before,
            0,
            "stating decision, silent-model check, and empty-states draw must not touch the URL map"
        );
    }

    #[tokio::test]
    async fn in_process_place_wires_power_of_two_drawn_and_drawn_ruled_and_cache_aware() {
        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                records::{self, DecisionClock, Live, PoolRecords},
                view::{Constraints, Phase},
                InProcess, PlaceRequest, PublishedList, WorkerLists,
            },
        };

        let fx2 = UnreadFixture::new_for_model("m", &[Some(20_000), Some(0)], &[1, 3]);
        let mut p2_doc = PolicySpec::preset("power_of_two").expect("power_of_two");
        p2_doc.generation = 1;
        let p2_spec = AppliedSpec::validate(&p2_doc).expect("valid power_of_two");
        let engine2: &'static InProcess = Box::leak(Box::new(InProcess::new(p2_spec)));
        engine2.set_registry(Arc::clone(&fx2.registry) as _);
        engine2.set_loads(fx2.monitor.subscribe());
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns engine upkeep and aborts it on return"
        )]
        let task2 = tokio::spawn(engine2.run());
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        let workers2: Arc<[Arc<dyn Worker>]> = Arc::from(fx2.workers.clone());
        let summary2 = PoolRoutingSummary::from_workers(&workers2);
        let list2 = PublishedList::with_summary(workers2, summary2);
        let req2 = PlaceRequest::of("m", WorkerLists::Single(list2.lent()));
        let mut picked_reading = 0usize;
        for _ in 0..40 {
            let placed = engine2.place(&req2).expect("placed");
            if placed.worker.url() == fx2.workers[0].url() {
                picked_reading += 1;
            }
        }
        task2.abort();
        assert_eq!(
            picked_reading, 0,
            "InProcess::place on 2-worker power_of_two must route through place_drawn with unread"
        );

        let mut stated16 = vec![Some(20_000); 8];
        stated16.extend(std::iter::repeat_n(Some(0), 8));
        let mut running16 = vec![1u32; 8];
        running16.extend(std::iter::repeat_n(3u32, 8));
        let fx16 = UnreadFixture::new_for_model("m", &stated16, &running16);
        let mut p16_doc = PolicySpec::preset("power_of_two").expect("power_of_two");
        p16_doc.generation = 1;
        let p16_spec = AppliedSpec::validate(&p16_doc).expect("valid power_of_two");
        let engine16: &'static InProcess = Box::leak(Box::new(InProcess::new(p16_spec)));
        engine16.set_registry(Arc::clone(&fx16.registry) as _);
        engine16.set_loads(fx16.monitor.subscribe());
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns engine upkeep and aborts it on return"
        )]
        let task16 = tokio::spawn(engine16.run());
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        let workers16: Arc<[Arc<dyn Worker>]> = Arc::from(fx16.workers.clone());
        let summary16 = PoolRoutingSummary::from_workers(&workers16);
        let list16 = PublishedList::with_summary(workers16, summary16);
        let admits = |_: &dyn Worker| true;
        let req16 = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of("m", WorkerLists::Single(list16.lent()))
        };
        let mut picked_free = 0usize;
        for _ in 0..200 {
            let placed = engine16.place(&req16).expect("placed ruled");
            let idx = fx16
                .workers
                .iter()
                .position(|w| w.url() == placed.worker.url())
                .expect("member");
            if idx >= 8 {
                picked_free += 1;
            }
        }
        task16.abort();
        assert!(
            picked_free > 120,
            "InProcess::place on 16-worker ruled power_of_two must prefer free peers (got {picked_free}/200)"
        );

        let snap = fx2.snap();
        let clock = DecisionClock::new();
        let cx = Constraints::default();
        for preset in ["least_load", "power_of_two", "cache_aware"] {
            let mut doc = PolicySpec::preset(preset).expect("built-in preset");
            doc.generation = 1;
            let spec = AppliedSpec::validate(&doc).expect("valid preset");
            let pool = PoolRecords::new(&fx2.workers, &spec, &clock);
            let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&snap), None);
            let mut facts = RequestFacts {
                phase: Phase::Single,
                seed: 7,
                ..RequestFacts::default()
            };
            let decision =
                records::decide(spec.engine(), &pool, &fx2.workers, &live, &mut facts, &cx);
            let picked = decision.pick().expect("a pick").targets.as_slice()[0].position;
            assert_eq!(picked, 1, "preset {preset} must pick free worker 1");
        }
    }

    #[tokio::test]
    async fn burst_sends_after_observe_window_add_on_top_while_prior_sends_count_once() {
        let ll = LeastLoad::new(0.15, 1_024, 2_000.0);
        let mut fx = UnreadFixture::new(&[Some(20_000), Some(20_000)]);
        let mut pool = single_pool(&[3, 3]);
        for c in &mut pool {
            c.load_sampled_at_micros = 100_000;
        }

        send_to(&ll, &pool[0], 120_001, 6_000);
        {
            let snap = fx.snap();
            let (rows, covered) = fx.joined(&snap, &[true, true]);
            let view = UnreadFixture::view(rows, covered);
            let facts = RequestFacts {
                decode_kv: Some(&view),
                ..RequestFacts::default()
            };
            assert_eq!(best_of(&ll, &facts, &pool), 1);
        }

        send_to(&ll, &pool[1], 120_000, 15_000);
        {
            let snap = fx.snap();
            let (rows, covered) = fx.joined(&snap, &[true, true]);
            let view = UnreadFixture::view(rows, covered);
            let facts = RequestFacts {
                decode_kv: Some(&view),
                ..RequestFacts::default()
            };
            assert_eq!(best_of(&ll, &facts, &pool), 1);
        }

        send_to(&ll, &pool[1], 125_000, 8_000);
        {
            let snap = fx.snap();
            let (rows, covered) = fx.joined(&snap, &[true, true]);
            let view = UnreadFixture::view(rows, covered);
            let facts = RequestFacts {
                decode_kv: Some(&view),
                ..RequestFacts::default()
            };
            assert_eq!(best_of(&ll, &facts, &pool), 0);
        }

        fx.push_all(&[Some(26_000), Some(28_000)], &[3, 3]);
        for c in &mut pool {
            c.load_sampled_at_micros = 130_000;
        }
        let snap = fx.snap();
        let (rows, covered) = fx.joined(&snap, &[true, true]);
        let view = UnreadFixture::view(rows, covered);
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        assert_eq!(best_of(&ll, &facts, &pool), 0);
    }

    #[tokio::test]
    async fn zmq_zero_lead_early_send_report_delay_profile_mean_and_multigateway_burst() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let zmq_w = |i| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(format!("tcp://uz{i}:5555"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let workers = vec![zmq_w(0), zmq_w(1)];
        let mut states = Vec::new();
        let at = Instant::now() + Duration::from_secs(1);
        for w in &workers {
            registry.register(Arc::clone(w)).expect("register zmq");
            states.push(w.runtime_state().expect("runtime"));
            let record = EngineLoad {
                dp_rank_count: Some(1),
                dp_rank_mask: Some(1),
                running_requests: 3,
                prefill_pending_tokens: Some(20_000),
                ..Default::default()
            };
            monitor.apply_pushed_load(w, 0, &record, at);
        }
        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        let view = DecodeKv {
            unread: Some((snap.unread_table(), true)),
            ..Default::default()
        };
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        let mut pool = single_pool(&[3, 3]);
        for (c, s) in pool.iter_mut().zip(&states) {
            c.load_sampled_at_micros = 100_000;
            c.decode_slot = s.load_key().slot();
        }
        let ll_zmq = LeastLoad::new(0.15, 1_024, 2_000.0);
        send_to(&ll_zmq, &pool[0], 100_001, 4_000);
        assert_eq!(best_of(&ll_zmq, &facts, &pool), 1);

        let fx = UnreadFixture::new(&[Some(20_000), Some(20_000)]);
        let gsnap = fx.snap();
        let (grows, gcov) = fx.joined(&gsnap, &[true, true]);
        let gview = UnreadFixture::view(grows, gcov);
        let gfacts = RequestFacts {
            decode_kv: Some(&gview),
            ..RequestFacts::default()
        };
        for (c, s) in pool.iter_mut().zip(&fx.states) {
            c.decode_slot = s.load_key().slot();
        }
        let ll_early = LeastLoad::new(0.15, 1_024, 2_000.0);
        let target0 = target_of(&pool[0]);
        let early_lease = Lease {
            issued_micros: 110_000,
            tokens: 4_000,
            ..Lease::default()
        };
        ll_early
            .sent
            .dispatched(&early_lease, &target0, Side::Single, None, || true);
        assert_eq!(best_of(&ll_early, &gfacts, &pool), 1);

        let ll_delay = LeastLoad {
            feeds: true,
            ..LeastLoad::of_profile(
                0.15,
                1_024,
                2_000.0,
                Arc::new(DispatchCredit::new(SentSettings {
                    ttl_ms: None,
                    report_delay_ms: Some(50),
                    ..SentSettings::default()
                })),
            )
        };
        send_to(&ll_delay, &pool[0], 70_001, 4_000);
        send_to(&ll_delay, &pool[1], 70_000, 10_000);
        assert_eq!(best_of(&ll_delay, &gfacts, &pool), 1);

        let ll_big_mean = LeastLoad::new(0.15, 8_000, 2_000.0);
        send_to(&ll_big_mean, &pool[0], 125_000, 0);
        send_to(&ll_big_mean, &pool[1], 125_000, 4_000);
        assert_eq!(best_of(&ll_big_mean, &gfacts, &pool), 1);

        let mut fx_burst = UnreadFixture::new(&[Some(20_000), Some(0)]);
        let bsnap = fx_burst.snap();
        let (brows, bcov) = fx_burst.joined(&bsnap, &[true, true]);
        let bview = UnreadFixture::view(brows, bcov);
        let bfacts = RequestFacts {
            decode_kv: Some(&bview),
            ..RequestFacts::default()
        };
        let ll_burst = LeastLoad::new(0.15, 1_024, 2_000.0);
        let mut picks = Vec::new();
        for step in 0..6u64 {
            let pick = best_of(&ll_burst, &bfacts, &pool);
            picks.push(pick);
            send_to(&ll_burst, &pool[pick], 121_000 + step * 1_000, 4_000);
        }
        assert_eq!(picks, vec![1, 1, 1, 1, 1, 0]);

        let fx_q = UnreadFixture::new(&[Some(0), Some(0)]);
        let qsnap = fx_q.snap();
        let (qrows, qcov) = fx_q.joined(&qsnap, &[true, true]);
        let qview = UnreadFixture::view(qrows, qcov);
        let qfacts = RequestFacts {
            decode_kv: Some(&qview),
            ..RequestFacts::default()
        };
        let mut qpool = single_pool(&[1, 1]);
        qpool[0].load_sampled_at_micros = 100_000;
        qpool[1].load_sampled_at_micros = 100_000;
        qpool[0].load.as_mut().unwrap().waiting_uncached_tokens = 20_000;
        qpool[1].load.as_mut().unwrap().waiting_uncached_tokens = 20_100;
        let ll_q = LeastLoad::new(0.15, 1_024, 2_000.0);
        let mut qcounts = [0usize; 2];
        for step in 0..10u64 {
            let pick = best_of(&ll_q, &qfacts, &qpool);
            qcounts[pick] += 1;
            send_to(&ll_q, &qpool[pick], 121_000 + step * 1_000, 1_000);
        }
        assert_eq!(qcounts, [5, 5]);

        fx_burst.push_all(&[Some(u32::MAX), Some(0)], &[3, 3]);
        let max_snap = fx_burst.snap();
        let (mrows, mcov) = fx_burst.joined(&max_snap, &[true, true]);
        let max_view = UnreadFixture::view(mrows, mcov);
        let max_facts = RequestFacts {
            decode_kv: Some(&max_view),
            ..RequestFacts::default()
        };
        send_to(&ll_burst, &pool[0], 200_000, 1_000_000);
        let mut scores = [0.0f32; 2];
        ll_burst.score(&max_facts, &pool, &kept(2), &mut scores);
        assert!(scores.iter().all(|s| s.is_finite()));
        assert!(scores[1] > scores[0]);
    }

    #[tokio::test]
    async fn every_single_worker_entry_point_wires_unread_pricing_and_preserves_binding_loan() {
        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                records::{self, with_shadow, DecisionClock, Live, PoolRecords},
                view::{AffinityRows, Cap, Constraints, Phase},
            },
        };

        let fx = UnreadFixture::new_for_model("m", &[Some(20_000), Some(0)], &[1, 3]);
        let snap = fx.snap();
        let clock = DecisionClock::new();
        let cx = Constraints::default();

        let mut base_doc = PolicySpec::preset("least_load").expect("preset");
        base_doc.generation = 1;
        let base_spec = AppliedSpec::validate(&base_doc).expect("valid least_load");
        let base_pool = PoolRecords::new(&fx.workers, &base_spec, &clock);
        let live = Live::at(
            base_spec.engine(),
            &clock,
            Instant::now(),
            Some(&snap),
            None,
        );

        let mut by_req_facts = RequestFacts {
            model: "m",
            phase: Phase::Single,
            seed: 7,
            ..RequestFacts::default()
        };
        let d_req = records::decide_by_request(
            base_spec.engine(),
            &base_pool,
            &fx.workers,
            &live,
            &mut by_req_facts,
            &cx,
        );
        assert_eq!(
            d_req.pick().expect("by_request").targets.as_slice()[0].position,
            1
        );

        let mut retry_facts = RequestFacts {
            model: "m",
            phase: Phase::Single,
            seed: 7,
            tried: &[WorkerId(999)],
            ..RequestFacts::default()
        };
        let d_retry = records::decide_retried(
            base_spec.engine(),
            &base_pool,
            &fx.workers,
            &live,
            &mut retry_facts,
            &cx,
        );
        assert_eq!(
            d_retry.pick().expect("retried").targets.as_slice()[0].position,
            1
        );

        let mut again_facts = RequestFacts {
            model: "m",
            phase: Phase::Single,
            seed: 7,
            named: Some(AffinityRows {
                cap: Cap::ReadPast,
                ..AffinityRows::default()
            }),
            ..RequestFacts::default()
        };
        let d_again = records::decide_or_again(
            base_spec.engine(),
            &base_pool,
            &fx.workers,
            &live,
            &mut again_facts,
            &cx,
        );
        assert_eq!(
            d_again.pick().expect("or_again").targets.as_slice()[0].position,
            1
        );

        let _loan = base_spec.engine().lend_binding(&by_req_facts, 0);
        let orig_ptr = std::ptr::from_ref(&by_req_facts).addr();
        let preserved = crate::engine::records::with_unread!(
            live,
            (base_spec.engine(), &base_pool, &fx.workers),
            &mut by_req_facts,
            false,
            |copy| {
                std::ptr::from_ref(copy).addr() != orig_ptr
                    && base_spec.engine().lend_on(copy, &retry_facts).is_some()
            }
        );
        assert!(preserved);
        drop(_loan);

        use crate::document::spec::ShadowSpec;

        let mut canary_doc = PolicySpec::preset("least_load").expect("preset");
        canary_doc.generation = 1;
        let own = canary_doc
            .profiles
            .get("least_load")
            .expect("least_load")
            .clone();
        canary_doc.profiles.insert("next".into(), own.clone());
        canary_doc.bindings[0].canary =
            Some(serde_json::from_str(r#"{"profile":"next","percent":100}"#).expect("canary"));
        let canary_spec = AppliedSpec::validate(&canary_doc).expect("valid canary");
        let canary_pool = PoolRecords::new(&fx.workers, &canary_spec, &clock);
        let canary_live = Live::at(
            canary_spec.engine(),
            &clock,
            Instant::now(),
            Some(&snap),
            None,
        );
        let mut canary_facts = RequestFacts {
            model: "m",
            phase: Phase::Single,
            seed: 7,
            ..RequestFacts::default()
        };
        let d_canary = records::decide_by_canary(
            canary_spec.engine(),
            &canary_pool,
            &fx.workers,
            &canary_live,
            &mut canary_facts,
            &cx,
        );
        assert_eq!(
            d_canary.pick().expect("canary").targets.as_slice()[0].position,
            1
        );

        let mut shadow_doc = PolicySpec::preset("least_load").expect("preset");
        shadow_doc.generation = 1;
        shadow_doc.profiles.insert("next".into(), own);
        shadow_doc.bindings[0].compare = Some(ShadowSpec::Profile("next".into()));
        let shadow_spec = AppliedSpec::validate(&shadow_doc).expect("valid shadow");
        let shadow_pool = PoolRecords::new(&fx.workers, &shadow_spec, &clock);
        let shadow_live = Live::at(
            shadow_spec.engine(),
            &clock,
            Instant::now(),
            Some(&snap),
            None,
        );
        let (binding, rows) = shadow_spec
            .engine()
            .shadow_for("m", Phase::Single)
            .expect("shadow binding");
        let lends: with_shadow::Lends<'_> = &|_| None;
        let mut sh_facts = RequestFacts {
            model: "m",
            phase: Phase::Single,
            seed: 7,
            ..RequestFacts::default()
        };
        let (d_sh, _) = with_shadow::decide(
            shadow_spec.engine(),
            &shadow_pool,
            &fx.workers,
            &shadow_live,
            &mut sh_facts,
            &cx,
            (binding, rows, lends),
        );
        assert_eq!(
            d_sh.pick().expect("shadow").targets.as_slice()[0].position,
            1
        );

        let mut sh_req_facts = RequestFacts {
            model: "m",
            phase: Phase::Single,
            seed: 7,
            ..RequestFacts::default()
        };
        let (d_sh_req, _) = with_shadow::decide_by_request(
            shadow_spec.engine(),
            &shadow_pool,
            &fx.workers,
            &shadow_live,
            &mut sh_req_facts,
            &cx,
            lends,
        );
        assert_eq!(
            d_sh_req
                .pick()
                .expect("shadow by_request")
                .targets
                .as_slice()[0]
                .position,
            1
        );
    }

    #[tokio::test]
    async fn pd_prefill_least_load_prices_estimated_running_and_pending_while_decode_stays_unaffected(
    ) {
        use smg_worker::identity::basic::RuntimeType;

        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                framework::pair_classes::PartnerClasses, InProcess, PairAdmission, PairLists,
                PlaceRequest, PublishedList, WorkerLists,
            },
        };

        #[derive(Debug)]
        struct OpenPair;
        impl PairAdmission for OpenPair {
            fn has_capacity(&self, _: usize) -> bool {
                true
            }
            fn has_room(&self, _: usize) -> bool {
                true
            }
            fn open_sides(&self) -> (bool, bool) {
                (true, true)
            }
        }

        let make = |url: &str, wt: WorkerType, model: &str| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };

        for (use_estimated, preset) in [
            (true, "least_load"),
            (true, "power_of_two"),
            (false, "least_load"),
            (false, "power_of_two"),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                60,
                false,
                true,
            ));
            let p0 = make("grpc://pd-p0:50051", WorkerType::Prefill, "m-pd");
            let p1 = make("grpc://pd-p1:50051", WorkerType::Prefill, "m-pd");
            let d0 = make("grpc://pd-d0:50051", WorkerType::Decode, "m-pd");
            let d1 = make("grpc://pd-d1:50051", WorkerType::Decode, "m-pd");
            for w in [&p0, &p1, &d0, &d1] {
                registry.register(Arc::clone(w)).expect("register");
            }
            let at = Instant::now();
            let push_p = |heavy: bool| {
                let mut rec = EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: 1,
                    ..Default::default()
                };
                if use_estimated {
                    rec.estimated_running_prefill_tokens =
                        Some(if heavy { 32_000.0 } else { 512.0 });
                    rec.estimated_prefill_token_rate = Some(8_000.0);
                } else {
                    rec.prefill_pending_tokens = Some(if heavy { 32_000 } else { 512 });
                }
                rec
            };
            monitor.apply_pushed_load(&p0, 0, &push_p(true), at);
            monitor.apply_pushed_load(&p1, 0, &push_p(false), at);
            // d0 has fewer running decode requests (1 vs 50) even though its payload carries
            // 100k prefill unread fields (> 50 * 1024); Role::Decode must ignore prefill unread.
            monitor.apply_pushed_load(
                &d0,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: 1,
                    estimated_running_prefill_tokens: Some(100_000.0),
                    estimated_prefill_token_rate: Some(8_000.0),
                    prefill_pending_tokens: Some(100_000),
                    ..Default::default()
                },
                at,
            );
            monitor.apply_pushed_load(
                &d1,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: 50,
                    estimated_running_prefill_tokens: Some(0.0),
                    estimated_prefill_token_rate: Some(8_000.0),
                    prefill_pending_tokens: Some(0),
                    ..Default::default()
                },
                at,
            );
            monitor.flush_pushed_for_test();

            let mut doc = PolicySpec::pair_presets(preset, preset).expect("pair presets");
            doc.generation = 1;
            let spec = AppliedSpec::validate(&doc).expect("valid pd spec");
            let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
            engine.set_registry(Arc::clone(&registry) as _);
            engine.set_loads(monitor.subscribe());
            #[expect(
                clippy::disallowed_methods,
                reason = "test spawns engine upkeep and aborts it on return"
            )]
            let task = tokio::spawn(engine.run());
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
            let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);
            let p_list = PublishedList::with_summary(
                Arc::clone(&p_workers),
                PoolRoutingSummary::from_workers(&p_workers),
            );
            let d_list = PublishedList::with_summary(
                Arc::clone(&d_workers),
                PoolRoutingSummary::from_workers(&d_workers),
            );
            let both = [0, 1];
            let classes = PartnerClasses::number(2, [both.as_slice(), both.as_slice()]);
            let req = PlaceRequest::of(
                "m-pd",
                WorkerLists::Pair(PairLists {
                    prefill: p_list.lent(),
                    decode: d_list.lent(),
                    classes: &classes,
                    admission: &OpenPair,
                    prefill_places: None,
                    decode_places: None,
                    prefill_stalled: &[],
                    prefill_held: &[],
                    decode_stalled: &[],
                    decode_held: &[],
                }),
            );
            let before = URL_LOOKUPS.with(Cell::get);
            let mut picked_heavy_prefill = 0usize;
            let mut picked_heavy_decode = 0usize;
            for _ in 0..40 {
                let placed = engine.place(&req).expect("placed pair");
                if placed.worker.url() == p0.url() {
                    picked_heavy_prefill += 1;
                }
                if placed.decode.as_ref().expect("decode").url() == d1.url() {
                    picked_heavy_decode += 1;
                }
            }
            assert_eq!(URL_LOOKUPS.with(Cell::get) - before, 0);
            task.abort();
            assert_eq!(
                picked_heavy_prefill, 0,
                "use_estimated={use_estimated} preset={preset}: 32k running prefill must not tie 512-token peer"
            );
            assert_eq!(
                picked_heavy_decode, 0,
                "use_estimated={use_estimated} preset={preset}: decode must stay unaffected by prefill unread"
            );
        }

        // PD pair with 3 Prefill workers (forcing LeastLoad::walk) and Decode active KV pages:
        // Prefill routes by unread work while Decode routes by active KV tokens.
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let p0 = make("grpc://pd-kv-p0:50051", WorkerType::Prefill, "m-pd-kv");
        let p1 = make("grpc://pd-kv-p1:50051", WorkerType::Prefill, "m-pd-kv");
        let p2 = make("grpc://pd-kv-p2:50051", WorkerType::Prefill, "m-pd-kv");
        let d0: Arc<dyn Worker> = {
            let w = BasicWorkerBuilder::new("grpc://pd-kv-d0:50051")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m-pd-kv"))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let d1: Arc<dyn Worker> = {
            let w = BasicWorkerBuilder::new("grpc://pd-kv-d1:50051")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m-pd-kv"))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        for w in [&p0, &p1, &p2, &d0, &d1] {
            registry.register(Arc::clone(w)).expect("register kv pair");
        }
        let at = Instant::now();
        for (w, running, est) in [(&p0, 1, 32_000.0), (&p1, 1, 16_000.0), (&p2, 2, 128.0)] {
            monitor.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: running,
                    estimated_running_prefill_tokens: Some(est),
                    estimated_prefill_token_rate: Some(8_000.0),
                    ..Default::default()
                },
                at,
            );
        }
        // d0 holds 50k active KV tokens (1 running) vs d1's 1k active KV tokens (2 running):
        // count-based scoring favors d0, so only Decode active KV selects d1 while Prefill picks p2.
        monitor.apply_pushed_load(
            &d0,
            0,
            &EngineLoad {
                dp_rank_count: Some(1),
                dp_rank_mask: Some(1),
                running_requests: 1,
                active_token_usage: Some(0.5),
                max_total_num_tokens: Some(100_000),
                ..Default::default()
            },
            at,
        );
        monitor.apply_pushed_load(
            &d1,
            0,
            &EngineLoad {
                dp_rank_count: Some(1),
                dp_rank_mask: Some(1),
                running_requests: 2,
                active_token_usage: Some(0.01),
                max_total_num_tokens: Some(100_000),
                ..Default::default()
            },
            at,
        );
        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        assert!(!snap.decode_pages().is_empty());
        assert!(snap.has_unread_for_model("m-pd-kv"));

        let mut doc = PolicySpec::pair_presets("least_load", "least_load").expect("pair");
        doc.generation = 1;
        let spec = AppliedSpec::validate(&doc).expect("valid");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        engine.set_registry(Arc::clone(&registry) as _);
        engine.set_loads(monitor.subscribe());
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns engine upkeep and aborts it on return"
        )]
        let task = tokio::spawn(engine.run());
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        let p_workers: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&p0), Arc::clone(&p1), Arc::clone(&p2)]);
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);
        let p_list = PublishedList::with_summary(
            Arc::clone(&p_workers),
            PoolRoutingSummary::from_workers(&p_workers),
        );
        let d_list = PublishedList::with_summary(
            Arc::clone(&d_workers),
            PoolRoutingSummary::from_workers(&d_workers),
        );
        let both = [0, 1];
        let classes =
            PartnerClasses::number(2, [both.as_slice(), both.as_slice(), both.as_slice()]);
        let req = PlaceRequest::of(
            "m-pd-kv",
            WorkerLists::Pair(PairLists {
                prefill: p_list.lent(),
                decode: d_list.lent(),
                classes: &classes,
                admission: &OpenPair,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            }),
        );
        let before = URL_LOOKUPS.with(Cell::get);
        for _ in 0..20 {
            let placed = engine.place(&req).expect("placed kv+unread pair");
            assert_eq!(placed.worker.url(), p2.url());
            assert_eq!(placed.decode.as_ref().expect("decode").url(), d1.url());
        }
        // One model-bucket lookup per call for decode active-KV mean; zero per-worker URL lookups.
        assert_eq!(URL_LOOKUPS.with(Cell::get) - before, 20);
        task.abort();
    }

    #[tokio::test]
    async fn pd_unread_covers_drawn_pairs_epd_shadows_and_decode_phase_guard() {
        use std::collections::BTreeMap;

        use crate::{
            document::{spec::ShadowSpec, AppliedSpec, PolicySpec},
            engine::{
                decision::ShadowKind,
                explain::shadow::ShadowSide,
                framework::{pair_classes::PartnerClasses, EncodeItems, EncoderFacts},
                view::{Identity, Phase},
                EncodeLists, FixedFacts, InProcess, PairAdmission, PairLists, PlaceRequest,
                PublishedList, WorkerLists,
            },
            store::EncodeHandoff,
        };

        #[derive(Debug)]
        struct OpenPair;
        impl PairAdmission for OpenPair {
            fn has_capacity(&self, _: usize) -> bool {
                true
            }
            fn has_room(&self, _: usize) -> bool {
                true
            }
            fn open_sides(&self) -> (bool, bool) {
                (true, true)
            }
        }

        // Decode phase must never index a prefill unread view, even for a Role::Single candidate.
        let fx_guard = UnreadFixture::new(&[Some(32_000)]);
        let guard_snap = fx_guard.snap();
        let kv = DecodeKv {
            unread: Some((guard_snap.unread_table(), true)),
            ..Default::default()
        };
        let single_cand = Candidate {
            role: Role::Single,
            position: 0,
            load: Some(report(1, 0)),
            decode_slot: fx_guard.states[0].load_key().slot(),
            ..Default::default()
        };
        let single_facts = RequestFacts {
            phase: Phase::Single,
            decode_kv: Some(&kv),
            ..Default::default()
        };
        let decode_facts = RequestFacts {
            phase: Phase::Decode,
            decode_kv: Some(&kv),
            ..Default::default()
        };
        assert_eq!(
            single_facts.unread_at(&single_cand).map(|(t, _)| t),
            Some(32_000)
        );
        assert_eq!(decode_facts.unread_at(&single_cand), None);

        let make = |url: String, wt: WorkerType, model: &str| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let push_est = |monitor: &Arc<WorkerMonitor>, w: &Arc<dyn Worker>, running, est, at| {
            monitor.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: running,
                    estimated_running_prefill_tokens: Some(est),
                    estimated_prefill_token_rate: Some(8_000.0),
                    ..Default::default()
                },
                at,
            );
        };
        let prefill_shadow_counts = |engine: &InProcess| -> (u64, u64) {
            let (mut agreed, mut other) = (0, 0);
            let _ = engine.shadow_counts(|c| {
                if c.side == ShadowSide::Prefill {
                    match c.kind {
                        ShadowKind::Agreed => agreed += c.count,
                        ShadowKind::OtherTarget | ShadowKind::OtherOutcome => other += c.count,
                        _ => {}
                    }
                }
            });
            (agreed, other)
        };

        // 1) 8x8 power_of_two PD pair exercises PoolRecords::decide_pair_drawn (WRITTEN_PAIR_FROM=8).
        {
            let registry = Arc::new(WorkerRegistry::new());
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                60,
                false,
                true,
            ));
            let at = Instant::now();
            let prefills: Vec<Arc<dyn Worker>> = (0..8)
                .map(|i| {
                    make(
                        format!("grpc://drawn-p{i}:50051"),
                        WorkerType::Prefill,
                        "m-drawn",
                    )
                })
                .collect();
            let decodes: Vec<Arc<dyn Worker>> = (0..8)
                .map(|i| {
                    make(
                        format!("grpc://drawn-d{i}:50051"),
                        WorkerType::Decode,
                        "m-drawn",
                    )
                })
                .collect();
            for w in prefills.iter().chain(&decodes) {
                registry.register(Arc::clone(w)).expect("register drawn");
            }
            // p0 has 1 running req (32k unread); p1..p7 have 2 running reqs (128 unread).
            // Without unread on decide_pair_drawn, p0 strictly beats every peer; with it, p0 loses every draw.
            push_est(&monitor, &prefills[0], 1, 32_000.0, at);
            for w in &prefills[1..] {
                push_est(&monitor, w, 2, 128.0, at);
            }
            for w in &decodes {
                monitor.apply_pushed_load(
                    w,
                    0,
                    &EngineLoad {
                        dp_rank_count: Some(1),
                        dp_rank_mask: Some(1),
                        running_requests: 1,
                        ..Default::default()
                    },
                    at,
                );
            }
            monitor.flush_pushed_for_test();

            let mut doc =
                PolicySpec::pair_presets("power_of_two", "power_of_two").expect("pair presets");
            doc.generation = 1;
            let spec = AppliedSpec::validate(&doc).expect("valid");
            let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
            engine.set_registry(Arc::clone(&registry) as _);
            engine.set_loads(monitor.subscribe());
            #[expect(
                clippy::disallowed_methods,
                reason = "test spawns engine upkeep and aborts it on return"
            )]
            let task = tokio::spawn(engine.run());
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from(prefills.clone());
            let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from(decodes);
            let p_list = PublishedList::with_summary(
                Arc::clone(&p_workers),
                PoolRoutingSummary::from_workers(&p_workers),
            );
            let d_list = PublishedList::with_summary(
                Arc::clone(&d_workers),
                PoolRoutingSummary::from_workers(&d_workers),
            );
            let all_d: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
            let classes = PartnerClasses::number(8, (0..8).map(|_| all_d.as_slice()));
            let req = PlaceRequest::of(
                "m-drawn",
                WorkerLists::Pair(PairLists {
                    prefill: p_list.lent(),
                    decode: d_list.lent(),
                    classes: &classes,
                    admission: &OpenPair,
                    prefill_places: None,
                    decode_places: None,
                    prefill_stalled: &[],
                    prefill_held: &[],
                    decode_stalled: &[],
                    decode_held: &[],
                }),
            );
            let before = URL_LOOKUPS.with(Cell::get);
            let mut picked_p0 = 0usize;
            for _ in 0..64 {
                let placed = engine.place(&req).expect("placed drawn pair");
                if placed.worker.url() == prefills[0].url() {
                    picked_p0 += 1;
                }
            }
            assert_eq!(URL_LOOKUPS.with(Cell::get) - before, 0);
            task.abort();
            assert_eq!(
                picked_p0, 0,
                "8x8 drawn power_of_two must price unread and never pick 32k p0 over 128-token peers"
            );
        }

        // 2) PD shadow (ask_sides) and EPD (live + shadow) price prefill unread work.
        for is_epd in [false, true] {
            let model = if is_epd { "m-epd-sh" } else { "m-pd-sh" };
            let registry = Arc::new(WorkerRegistry::new());
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                60,
                false,
                true,
            ));
            let at = Instant::now();
            let p0 = make(
                format!("grpc://{model}-p0:50051"),
                WorkerType::Prefill,
                model,
            );
            let p1 = make(
                format!("grpc://{model}-p1:50051"),
                WorkerType::Prefill,
                model,
            );
            let d0 = make(
                format!("grpc://{model}-d0:50051"),
                WorkerType::Decode,
                model,
            );
            let d1 = make(
                format!("grpc://{model}-d1:50051"),
                WorkerType::Decode,
                model,
            );
            let e0 = make(
                format!("grpc://{model}-e0:50051"),
                WorkerType::Regular,
                model,
            );
            for w in [&p0, &p1, &d0, &d1, &e0] {
                registry.register(Arc::clone(w)).expect("register");
            }
            push_est(&monitor, &p0, 1, 32_000.0, at);
            push_est(&monitor, &p1, 2, 128.0, at);
            for w in [&d0, &d1] {
                monitor.apply_pushed_load(
                    w,
                    0,
                    &EngineLoad {
                        dp_rank_count: Some(1),
                        dp_rank_mask: Some(1),
                        running_requests: 1,
                        ..Default::default()
                    },
                    at,
                );
            }
            monitor.flush_pushed_for_test();

            let mut doc = if is_epd {
                PolicySpec::epd_presets("least_load", "least_load", "least_load")
                    .expect("epd presets")
            } else {
                PolicySpec::pair_presets("least_load", "least_load").expect("pair presets")
            };
            let twin = doc.profiles.get("prefill").expect("prefill").clone();
            doc.profiles.insert("prefill-next".into(), twin);
            doc.bindings[0].compare = Some(ShadowSpec::Sides(BTreeMap::from([(
                "prefill".to_owned(),
                "prefill-next".to_owned(),
            )])));
            doc.generation = 1;
            let spec = AppliedSpec::validate(&doc).expect("valid");
            let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
            engine.set_registry(Arc::clone(&registry) as _);
            engine.set_loads(monitor.subscribe());
            #[expect(
                clippy::disallowed_methods,
                reason = "test spawns engine upkeep and aborts it on return"
            )]
            let task = tokio::spawn(engine.run());
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
            let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);
            let e_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&e0)]);
            let p_list = PublishedList::with_summary(
                Arc::clone(&p_workers),
                PoolRoutingSummary::from_workers(&p_workers),
            );
            let d_list = PublishedList::with_summary(
                Arc::clone(&d_workers),
                PoolRoutingSummary::from_workers(&d_workers),
            );
            let e_list = PublishedList::with_facts(Arc::clone(&e_workers), |_| FixedFacts {
                vision: true,
                ..FixedFacts::default()
            });
            let both = [0, 1];
            let classes = PartnerClasses::number(2, [both.as_slice(), both.as_slice()]);
            let pair = PairLists {
                prefill: p_list.lent(),
                decode: d_list.lent(),
                classes: &classes,
                admission: &OpenPair,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            };
            let enc_facts = [EncoderFacts {
                class: 1,
                handoff: EncodeHandoff::Rendezvous,
                references: false,
            }];
            let keys = [Identity::plain("img-0")];
            let items = EncodeItems {
                keys: &keys,
                ..EncodeItems::default()
            };
            let mut req = if is_epd {
                PlaceRequest::of(
                    model,
                    WorkerLists::Encode(EncodeLists::of(pair, e_list.lent(), &enc_facts, &[1, 1])),
                )
            } else {
                PlaceRequest::of(model, WorkerLists::Pair(pair))
            };
            if is_epd {
                req.encode = Some(items);
            }
            for _ in 0..20 {
                let placed = engine.place(&req).expect("placed shadow pair");
                assert_eq!(placed.worker.url(), p1.url(), "is_epd={is_epd} live pick");
            }
            let (agreed, different) = prefill_shadow_counts(engine);
            task.abort();
            assert_eq!(
                (agreed, different),
                (20, 0),
                "is_epd={is_epd}: prefill shadow must also price unread and agree with live"
            );
        }
    }

    #[tokio::test]
    async fn pd_unread_holds_under_conversion_contention() {
        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                framework::{pair_classes::PartnerClasses, EncodeItems, EncoderFacts},
                view::{Identity, MediaCounts},
                EncodeLists, FixedFacts, InProcess, PairAdmission, PairLists, PlaceRequest,
                PublishedList, WorkerLists,
            },
            store::EncodeHandoff,
        };

        #[derive(Debug)]
        struct OpenPair;
        impl PairAdmission for OpenPair {
            fn has_capacity(&self, _: usize) -> bool {
                true
            }
            fn has_room(&self, _: usize) -> bool {
                true
            }
            fn open_sides(&self) -> (bool, bool) {
                (true, true)
            }
        }

        let make = |url: &str, wt: WorkerType, model: &str| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let push_est = |m: &Arc<WorkerMonitor>, w: &Arc<dyn Worker>, running: u32, est: f64, at| {
            m.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: running,
                    estimated_running_prefill_tokens: Some(est),
                    estimated_prefill_token_rate: Some(8_000.0),
                    ..Default::default()
                },
                at,
            );
        };

        let at = Instant::now();
        for (label, three_prefills, is_epd) in [
            ("pd-2", false, false),
            ("pd-3", true, false),
            ("epd-2", false, true),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                60,
                false,
                true,
            ));
            let model = label;
            let p0 = make(
                &format!("grpc://{label}-p0:50051"),
                WorkerType::Prefill,
                model,
            );
            let p1 = make(
                &format!("grpc://{label}-p1:50051"),
                WorkerType::Prefill,
                model,
            );
            let p2 = make(
                &format!("grpc://{label}-p2:50051"),
                WorkerType::Prefill,
                model,
            );
            let d0 = make(
                &format!("grpc://{label}-d0:50051"),
                WorkerType::Decode,
                model,
            );
            let e0 = make(
                &format!("grpc://{label}-e0:50051"),
                WorkerType::Regular,
                model,
            );
            let mut prefills = vec![Arc::clone(&p0), Arc::clone(&p1)];
            if three_prefills {
                prefills.push(Arc::clone(&p2));
            }
            for w in prefills.iter().chain([&d0, &e0]) {
                registry.register(Arc::clone(w)).expect("register");
            }
            push_est(&monitor, &p0, 1, 32_000.0, at);
            push_est(&monitor, &p1, 2, 128.0, at);
            if three_prefills {
                push_est(&monitor, &p2, 1, 16_000.0, at);
            }
            monitor.apply_pushed_load(
                &d0,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: 1,
                    ..Default::default()
                },
                at,
            );
            monitor.flush_pushed_for_test();

            let mut doc = if is_epd {
                PolicySpec::epd_presets("least_load", "least_load", "least_load").expect("epd")
            } else {
                PolicySpec::pair_presets("least_load", "least_load").expect("pair")
            };
            doc.generation = 1;
            let spec = AppliedSpec::validate(&doc).expect("valid");
            let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
            engine.set_registry(Arc::clone(&registry) as _);
            engine.set_loads(monitor.subscribe());
            #[expect(
                clippy::disallowed_methods,
                reason = "test spawns engine upkeep and aborts it on return"
            )]
            let task = tokio::spawn(engine.run());
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from(prefills);
            let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
            let e_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&e0)]);
            let p_list = PublishedList::with_summary(
                Arc::clone(&p_workers),
                PoolRoutingSummary::from_workers(&p_workers),
            );
            let snap_now = monitor.load_snapshot();
            assert!(
                snap_now.has_unread_for_model(model),
                "{label}: worker-owned unread pages must be populated without conversion"
            );
            let d_list = PublishedList::with_summary(
                Arc::clone(&d_workers),
                PoolRoutingSummary::from_workers(&d_workers),
            );
            let e_list = PublishedList::with_facts(Arc::clone(&e_workers), |_| FixedFacts {
                vision: true,
                ..FixedFacts::default()
            });
            let dec_set = [0u32];
            let class_rows: Vec<&[u32]> = vec![dec_set.as_slice(); p_workers.len()];
            let classes = PartnerClasses::number(1, class_rows);
            let spec_handle = engine.spec();
            let prefill_records = engine
                .members_of(p_list.lent())
                .records(&spec_handle, engine.clock());
            let _hold = prefill_records.hold_conversion();

            let pair = PairLists {
                prefill: p_list.lent(),
                decode: d_list.lent(),
                classes: &classes,
                admission: &OpenPair,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            };
            let enc_facts = [EncoderFacts {
                class: 1,
                handoff: EncodeHandoff::Rendezvous,
                references: false,
            }];
            let p_classes = vec![1u32; p_workers.len()];
            let keys = [Identity::plain("img-0")];
            let mut req = if is_epd {
                PlaceRequest::of(
                    model,
                    WorkerLists::Encode(EncodeLists::of(
                        pair,
                        e_list.lent(),
                        &enc_facts,
                        &p_classes,
                    )),
                )
            } else {
                PlaceRequest::of(model, WorkerLists::Pair(pair))
            };
            if is_epd {
                req.media = MediaCounts {
                    images: 1,
                    ..MediaCounts::default()
                };
                req.encode = Some(EncodeItems {
                    keys: &keys,
                    ..EncodeItems::default()
                });
            }
            for _ in 0..8 {
                let placed = engine.place(&req).expect("placed under conversion hold");
                assert_eq!(
                    placed.worker.url(),
                    p1.url(),
                    "{label}: conversion contention must not disable prefill unread pricing"
                );
            }
            task.abort();
        }
    }

    #[tokio::test]
    async fn epd_encoder_scoring_never_reads_prefill_unread_counts() {
        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                framework::{pair_classes::PartnerClasses, EncodeItems, EncoderFacts},
                view::{Identity, MediaCounts, Phase},
                EncodeLists, FixedFacts, InProcess, PairAdmission, PairLists, PlaceRequest,
                PublishedList, WorkerLists,
            },
            store::EncodeHandoff,
        };

        #[derive(Debug)]
        struct OpenPair;
        impl PairAdmission for OpenPair {
            fn has_capacity(&self, _: usize) -> bool {
                true
            }
            fn has_room(&self, _: usize) -> bool {
                true
            }
            fn open_sides(&self) -> (bool, bool) {
                (true, true)
            }
        }

        let fx_enc = UnreadFixture::new(&[Some(32_000)]);
        let enc_snap = fx_enc.snap();
        let kv = DecodeKv {
            unread: Some((enc_snap.unread_table(), true)),
            ..Default::default()
        };
        let encode_facts = RequestFacts {
            phase: Phase::Encode,
            decode_kv: Some(&kv),
            ..Default::default()
        };
        let regular_enc = Candidate {
            role: Role::Single,
            position: 0,
            load: Some(report(1, 0)),
            decode_slot: fx_enc.states[0].load_key().slot(),
            ..Default::default()
        };
        assert_eq!(encode_facts.unread_at(&regular_enc), None);

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let make = |url: &str, wt: WorkerType| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m-epd-enc"))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let p0 = make("grpc://epd-enc-p0:50051", WorkerType::Prefill);
        let p1 = make("grpc://epd-enc-p1:50051", WorkerType::Prefill);
        let p2 = make("grpc://epd-enc-p2:50051", WorkerType::Prefill);
        let d0 = make("grpc://epd-enc-d0:50051", WorkerType::Decode);
        let e0 = make("grpc://epd-enc-e0:50051", WorkerType::Regular);
        let e1 = make("grpc://epd-enc-e1:50051", WorkerType::Regular);
        for w in [&p0, &p1, &p2, &d0, &e0, &e1] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let at = Instant::now();
        for (w, running, est) in [(&p0, 1, 32_000.0), (&p1, 2, 128.0), (&p2, 1, 16_000.0)] {
            monitor.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: running,
                    estimated_running_prefill_tokens: Some(est),
                    estimated_prefill_token_rate: Some(8_000.0),
                    ..Default::default()
                },
                at,
            );
        }
        for (w, running) in [(&d0, 1), (&e0, 1), (&e1, 3)] {
            monitor.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: running,
                    ..Default::default()
                },
                at,
            );
        }
        monitor.flush_pushed_for_test();

        let mut doc =
            PolicySpec::epd_presets("least_load", "least_load", "least_load").expect("epd");
        doc.generation = 1;
        let spec = AppliedSpec::validate(&doc).expect("valid");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        engine.set_registry(Arc::clone(&registry) as _);
        engine.set_loads(monitor.subscribe());
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns engine upkeep and aborts it on return"
        )]
        let task = tokio::spawn(engine.run());
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        let p_workers: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&p0), Arc::clone(&p1), Arc::clone(&p2)]);
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
        let e_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&e0), Arc::clone(&e1)]);
        let p_list = PublishedList::with_summary(
            Arc::clone(&p_workers),
            PoolRoutingSummary::from_workers(&p_workers),
        );
        let d_list = PublishedList::with_summary(
            Arc::clone(&d_workers),
            PoolRoutingSummary::from_workers(&d_workers),
        );
        let e_list = PublishedList::with_facts(Arc::clone(&e_workers), |_| FixedFacts {
            vision: true,
            ..FixedFacts::default()
        });
        let dec = [0u32];
        let classes = PartnerClasses::number(1, [dec.as_slice(), dec.as_slice(), dec.as_slice()]);
        let pair = PairLists {
            prefill: p_list.lent(),
            decode: d_list.lent(),
            classes: &classes,
            admission: &OpenPair,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let enc_facts = [
            EncoderFacts {
                class: 1,
                handoff: EncodeHandoff::Rendezvous,
                references: false,
            },
            EncoderFacts {
                class: 1,
                handoff: EncodeHandoff::Rendezvous,
                references: false,
            },
        ];
        let keys = [Identity::plain("img-0")];
        let mut req = PlaceRequest::of(
            "m-epd-enc",
            WorkerLists::Encode(EncodeLists::of(pair, e_list.lent(), &enc_facts, &[1, 1, 1])),
        );
        req.media = MediaCounts {
            images: 1,
            ..MediaCounts::default()
        };
        req.encode = Some(EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        });
        let before = URL_LOOKUPS.with(Cell::get);
        for _ in 0..10 {
            let placed = engine.place(&req).expect("placed epd");
            assert_eq!(
                placed.worker.url(),
                p1.url(),
                "3-prefill EPD walk still picks least unread even beside non-unread Regular encoders"
            );
            assert_eq!(
                placed.encoders.workers()[0].url(),
                e0.url(),
                "encoder e0 (1 running) must beat e1 (3 running) without reading p0's 32k unread"
            );
        }
        assert_eq!(URL_LOOKUPS.with(Cell::get) - before, 0);
        task.abort();
    }

    #[tokio::test]
    async fn prefill_unread_does_not_double_count_running_requests() {
        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                framework::pair_classes::PartnerClasses, InProcess, PairAdmission, PairLists,
                PlaceRequest, PublishedList, WorkerLists,
            },
        };

        #[derive(Debug)]
        struct OpenPair;
        impl PairAdmission for OpenPair {
            fn has_capacity(&self, _: usize) -> bool {
                true
            }
            fn has_room(&self, _: usize) -> bool {
                true
            }
            fn open_sides(&self) -> (bool, bool) {
                (true, true)
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let make = |url: &str, wt: WorkerType| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m-pd-run"))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let p0 = make("grpc://pd-run-p0:50051", WorkerType::Prefill);
        let p1 = make("grpc://pd-run-p1:50051", WorkerType::Prefill);
        let d0 = make("grpc://pd-run-d0:50051", WorkerType::Decode);
        for w in [&p0, &p1, &d0] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let at = Instant::now();
        // p0: 8 running requests finishing 100 unread tokens vs p1: 1 running with 7,000 unread.
        for (w, running, est) in [(&p0, 8, 100.0), (&p1, 1, 7_000.0)] {
            monitor.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: running,
                    estimated_running_prefill_tokens: Some(est),
                    estimated_prefill_token_rate: Some(8_000.0),
                    ..Default::default()
                },
                at,
            );
        }
        monitor.apply_pushed_load(
            &d0,
            0,
            &EngineLoad {
                dp_rank_count: Some(1),
                dp_rank_mask: Some(1),
                running_requests: 1,
                ..Default::default()
            },
            at,
        );
        monitor.flush_pushed_for_test();

        let mut doc = PolicySpec::pair_presets("least_load", "least_load").expect("pair");
        doc.generation = 1;
        let spec = AppliedSpec::validate(&doc).expect("valid");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        engine.set_registry(Arc::clone(&registry) as _);
        engine.set_loads(monitor.subscribe());
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns engine upkeep and aborts it on return"
        )]
        let task = tokio::spawn(engine.run());
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
        let p_list = PublishedList::with_summary(
            Arc::clone(&p_workers),
            PoolRoutingSummary::from_workers(&p_workers),
        );
        let d_list = PublishedList::with_summary(
            Arc::clone(&d_workers),
            PoolRoutingSummary::from_workers(&d_workers),
        );
        let dec = [0u32];
        let classes = PartnerClasses::number(1, [dec.as_slice(), dec.as_slice()]);
        let req = PlaceRequest::of(
            "m-pd-run",
            WorkerLists::Pair(PairLists {
                prefill: p_list.lent(),
                decode: d_list.lent(),
                classes: &classes,
                admission: &OpenPair,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            }),
        );
        for _ in 0..10 {
            let placed = engine.place(&req).expect("placed");
            assert_eq!(
                placed.worker.url(),
                p0.url(),
                "8 running / 100 unread prefill tokens must beat 1 running / 7000 unread"
            );
        }
        task.abort();
    }

    #[tokio::test]
    async fn running_estimate_observation_cutoff_does_not_double_count_intervening_sends() {
        use std::time::Duration;

        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                records::{DecisionClock, Live, PoolRecords},
                view::Phase,
            },
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let make = |url: &str| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m-skew"))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let p0 = make("grpc://skew-p0:50051");
        let p1 = make("grpc://skew-p1:50051");
        registry.register(Arc::clone(&p0)).expect("register p0");
        registry.register(Arc::clone(&p1)).expect("register p1");

        let clock = DecisionClock::new();
        let t0 = Instant::now() + Duration::from_millis(50);
        let t1 = t0 + Duration::from_millis(400);
        // Rank 0 sampled at t0 (0 work), rank 1 sampled 400ms later at t1 with 4k prompt already reflected.
        monitor.apply_pushed_load(
            &p0,
            0,
            &EngineLoad {
                dp_rank_count: Some(2),
                dp_rank_mask: Some(0b11),
                running_requests: 0,
                estimated_running_prefill_tokens: Some(0.0),
                estimated_prefill_token_rate: Some(8_000.0),
                ..Default::default()
            },
            t0,
        );
        monitor.apply_pushed_load(
            &p0,
            1,
            &EngineLoad {
                dp_rank_count: Some(2),
                dp_rank_mask: Some(0b11),
                running_requests: 1,
                estimated_running_prefill_tokens: Some(4_000.0),
                estimated_prefill_token_rate: Some(8_000.0),
                ..Default::default()
            },
            t1,
        );
        monitor.apply_pushed_load(
            &p1,
            0,
            &EngineLoad {
                dp_rank_count: Some(1),
                dp_rank_mask: Some(1),
                running_requests: 1,
                estimated_running_prefill_tokens: Some(6_000.0),
                estimated_prefill_token_rate: Some(8_000.0),
                ..Default::default()
            },
            t1,
        );
        monitor.flush_pushed_for_test();

        let snap = monitor.load_snapshot();
        let mut doc = PolicySpec::pair_presets("least_load", "least_load").expect("pair");
        doc.generation = 1;
        let spec = AppliedSpec::validate(&doc).expect("valid");
        let workers = vec![Arc::clone(&p0), Arc::clone(&p1)];
        let records = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(
            spec.engine(),
            &clock,
            t1 + Duration::from_millis(30),
            Some(&snap),
            None,
        );
        let mut rows = Vec::new();
        let (pool, _) = records.write(&workers, &live, &mut rows);
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        // Dispatch of 4,000 tokens at t0 + 200ms sits between oldest (t0-20ms) and newest (t1-20ms).
        send_to(
            &ll,
            &pool[0],
            clock.micros(t0 + Duration::from_millis(200)),
            4_000,
        );
        let mut facts = RequestFacts {
            model: "m-skew",
            phase: Phase::Prefill,
            ..RequestFacts::default()
        };
        let picked = crate::engine::records::with_unread!(
            live,
            (spec.engine(), &records, &workers),
            &mut facts,
            false,
            |f| best_of(&ll, f, pool)
        );
        assert_eq!(
            picked, 0,
            "intervening 4k send between oldest and newest rank must not double-count over 6k peer"
        );

        // Single-rank pushed gRPC estimate: a 4k send inside the 20ms one-way margin must not double-count.
        monitor.apply_pushed_load(
            &p0,
            0,
            &EngineLoad {
                dp_rank_count: Some(1),
                dp_rank_mask: Some(1),
                running_requests: 1,
                estimated_running_prefill_tokens: Some(4_000.0),
                estimated_prefill_token_rate: Some(8_000.0),
                ..Default::default()
            },
            t1,
        );
        monitor.flush_pushed_for_test();
        let snap2 = monitor.load_snapshot();
        let live2 = Live::at(
            spec.engine(),
            &clock,
            t1 + Duration::from_millis(30),
            Some(&snap2),
            None,
        );
        let (pool2, _) = records.write(&workers, &live2, &mut rows);
        let ll2 = LeastLoad::new(0.15, 1024, 2000.0);
        // t1 - 10ms sits inside (t1 - 20ms, t1] (the pushed gRPC one-way observation margin).
        send_to(
            &ll2,
            &pool2[0],
            clock.micros(t1 - Duration::from_millis(10)),
            4_000,
        );
        let picked_margin = crate::engine::records::with_unread!(
            live2,
            (spec.engine(), &records, &workers),
            &mut facts,
            false,
            |f| best_of(&ll2, f, pool2)
        );
        assert_eq!(
            picked_margin, 0,
            "pushed gRPC send inside one-way margin must not double-count on estimate path"
        );

        // A fresh LeastLoad holding only the post-cutoff send at t1 + 10ms adds on top: 4k + 4k = 8k > 6k.
        let ll3 = LeastLoad::new(0.15, 1024, 2000.0);
        send_to(
            &ll3,
            &pool2[0],
            clock.micros(t1 + Duration::from_millis(10)),
            4_000,
        );
        let picked_after = crate::engine::records::with_unread!(
            live2,
            (spec.engine(), &records, &workers),
            &mut facts,
            false,
            |f| best_of(&ll3, f, pool2)
        );
        assert_eq!(
            picked_after, 1,
            "post-cutoff send after newest + margin must still add on top"
        );
    }

    #[tokio::test]
    async fn snapshot_n_and_summaryless_pool_keep_pool_specific_unread_beside_unrelated_workers() {
        use std::time::Duration;

        use smg_worker::runtime::PoolRoutingSummary;

        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                records::{DecisionClock, Live, PoolRecords},
                view::Phase,
            },
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let make = |url: &str, wt: WorkerType, model: &str| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let p0 = make("grpc://proj-p0:50051", WorkerType::Prefill, "m-proj");
        let p1 = make("grpc://proj-p1:50051", WorkerType::Prefill, "m-proj");
        let p2 = make("grpc://proj-p2:50051", WorkerType::Prefill, "m-proj");
        let reg_enc = make("grpc://proj-enc:50051", WorkerType::Regular, "m-proj");
        let other_p = make("grpc://proj-other:50051", WorkerType::Prefill, "m-other");
        for w in [&p0, &p1, &p2, &reg_enc, &other_p] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let workers = vec![Arc::clone(&p0), Arc::clone(&p1), Arc::clone(&p2)];
        let clock = DecisionClock::new();
        let t0 = Instant::now() + Duration::from_millis(50);

        let push = |w: &Arc<dyn Worker>, running: u32, est: Option<f64>, at: Instant| {
            monitor.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    dp_rank_count: Some(1),
                    dp_rank_mask: Some(1),
                    running_requests: running,
                    estimated_running_prefill_tokens: est,
                    estimated_prefill_token_rate: est.map(|_| 8_000.0),
                    ..Default::default()
                },
                at,
            );
        };
        push(&p0, 1, Some(32_000.0), t0);
        push(&p1, 2, Some(512.0), t0);
        push(&p2, 2, Some(1_024.0), t0);
        push(&reg_enc, 1, None, t0);
        monitor.flush_pushed_for_test();
        let snap_n = monitor.load_snapshot();

        let mut doc = PolicySpec::preset("least_load").expect("least_load");
        doc.generation = 1;
        let spec = AppliedSpec::validate(&doc).expect("valid");
        let summary = PoolRoutingSummary::from_workers(&workers).expect("summary");
        let mut with_summary = PoolRecords::new(&workers, &spec, &clock);
        with_summary.set_summary(&summary);
        let summaryless = PoolRecords::new(&workers, &spec, &clock);

        // Advance publisher to N+1 so any summary projection moves past snap_n.
        push(&p0, 1, Some(100.0), t0 + Duration::from_millis(10));
        push(&p1, 2, Some(32_000.0), t0 + Duration::from_millis(10));
        monitor.flush_pushed_for_test();

        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let live_n = Live::at(
            spec.engine(),
            &clock,
            t0 + Duration::from_millis(20),
            Some(&snap_n),
            None,
        );
        let mut facts = RequestFacts {
            model: "m-proj",
            phase: Phase::Prefill,
            ..RequestFacts::default()
        };
        for (label, records) in [
            ("stale-snap-n", &with_summary),
            ("summaryless", &summaryless),
        ] {
            let mut rows = Vec::new();
            let (pool, _) = records.write(&workers, &live_n, &mut rows);
            let picked = crate::engine::records::with_unread!(
                live_n,
                (spec.engine(), records, &workers),
                &mut facts,
                false,
                |f| best_of(&ll, f, pool)
            );
            assert_eq!(
                picked, 1,
                "{label}: p1 (512 unread, 2 req) must still beat p0 (32k unread, 1 req) on snap_n despite estimate-less Regular worker"
            );
        }

        // Unrelated estimate-less Prefill worker in another pool must not disable [p0, p1, p2].
        push(&p0, 1, Some(32_000.0), t0 + Duration::from_millis(20));
        push(&p1, 2, Some(512.0), t0 + Duration::from_millis(20));
        push(&p2, 2, Some(1_024.0), t0 + Duration::from_millis(20));
        push(&other_p, 1, None, t0 + Duration::from_millis(20));
        monitor.flush_pushed_for_test();
        let snap_mixed_fleet = monitor.load_snapshot();
        let live_mf = Live::at(
            spec.engine(),
            &clock,
            t0 + Duration::from_millis(30),
            Some(&snap_mixed_fleet),
            None,
        );
        let mut rows = Vec::new();
        let (pool, _) = summaryless.write(&workers, &live_mf, &mut rows);
        let picked_mf = crate::engine::records::with_unread!(
            live_mf,
            (spec.engine(), &summaryless, &workers),
            &mut facts,
            false,
            |f| best_of(&ll, f, pool)
        );
        assert_eq!(
            picked_mf, 1,
            "unrelated estimate-less Prefill worker in another pool must not disable unread on fully covered [p0, p1, p2]"
        );

        // Truly mixed pool [p0 (32k/1req), p1 (512/2req), other_p (None/2req)] falls back to ordinary pricing (picks p0).
        let mixed_workers = vec![Arc::clone(&p0), Arc::clone(&p1), Arc::clone(&other_p)];
        let mixed_records = PoolRecords::new(&mixed_workers, &spec, &clock);
        let mut mixed_rows = Vec::new();
        let (mixed_pool, _) = mixed_records.write(&mixed_workers, &live_mf, &mut mixed_rows);
        let picked_mixed = crate::engine::records::with_unread!(
            live_mf,
            (spec.engine(), &mixed_records, &mixed_workers),
            &mut facts,
            false,
            |f| best_of(&ll, f, mixed_pool)
        );
        assert_eq!(
            picked_mixed, 0,
            "truly mixed pool with an estimate-less Prefill member must fall back to ordinary pricing"
        );
    }

    #[tokio::test]
    async fn test_feed_plain_publish_after_publish_with_workers_updates_unread() {
        use std::{collections::HashMap, time::Duration};

        use smg_worker::{
            load::state::TestFeed,
            runtime::PoolRoutingSummary,
            worker::{LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse},
        };

        use crate::{
            document::{AppliedSpec, PolicySpec},
            engine::{
                records::{DecisionClock, Live, PoolRecords},
                view::Phase,
            },
        };

        let make = |url: &str| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m-feed"))
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let workers = vec![
            make("grpc://feed-p0:50051"),
            make("grpc://feed-p1:50051"),
            make("grpc://feed-p2:50051"),
        ];
        let mut rx = None;
        let feed = TestFeed::attached_to(|r| rx = r);
        let rx = rx.expect("receiver");

        let clock = DecisionClock::new();
        let mut doc = PolicySpec::preset("least_load").expect("least_load");
        doc.generation = 1;
        let spec = AppliedSpec::validate(&doc).expect("valid");
        let summary = PoolRoutingSummary::from_workers(&workers).expect("summary");
        let mut records = PoolRecords::new(&workers, &spec, &clock);
        records.set_summary(&summary);

        let report = |est: f64, at: Instant| WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Events,
            sampled_at: Some(at),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                estimated_running_prefill_tokens: Some(est),
                estimated_prefill_token_rate: Some(8_000.0),
                sampled_at: Some(at),
                ..Default::default()
            }],
            ..Default::default()
        };
        let t0 = Instant::now() + Duration::from_millis(50);
        let a = HashMap::from([
            (workers[0].url().to_string(), report(32_000.0, t0)),
            (workers[1].url().to_string(), report(512.0, t0)),
            (workers[2].url().to_string(), report(1_024.0, t0)),
        ]);
        feed.publish_with_workers(&workers, &a);
        let snap1 = Arc::clone(&*rx.borrow());
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let mut facts = RequestFacts {
            model: "m-feed",
            phase: Phase::Prefill,
            ..RequestFacts::default()
        };
        let mut rows = Vec::new();
        let live1 = Live::at(
            spec.engine(),
            &clock,
            t0 + Duration::from_millis(5),
            Some(&snap1),
            None,
        );
        let (pool1, _) = records.write(&workers, &live1, &mut rows);
        let picked1 = crate::engine::records::with_unread!(
            live1,
            (spec.engine(), &records, &workers),
            &mut facts,
            false,
            |f| best_of(&ll, f, pool1)
        );
        assert_eq!(picked1, 1);

        // Plain publish swaps p0 and p1 unread values; full pass must read the new snapshot, not stale seq-1 rows.
        let t1 = t0 + Duration::from_millis(10);
        let b = HashMap::from([
            (workers[0].url().to_string(), report(512.0, t1)),
            (workers[1].url().to_string(), report(32_000.0, t1)),
            (workers[2].url().to_string(), report(1_024.0, t1)),
        ]);
        feed.publish(&b);
        let snap2 = Arc::clone(&*rx.borrow());
        let live2 = Live::at(
            spec.engine(),
            &clock,
            t1 + Duration::from_millis(5),
            Some(&snap2),
            None,
        );
        let (pool2, _) = records.write(&workers, &live2, &mut rows);
        let picked2 = crate::engine::records::with_unread!(
            live2,
            (spec.engine(), &records, &workers),
            &mut facts,
            false,
            |f| best_of(&ll, f, pool2)
        );
        assert_eq!(
            picked2, 0,
            "plain TestFeed::publish after publish_with_workers must not read stale unread rows"
        );
    }
}
