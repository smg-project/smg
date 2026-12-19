use super::*;
use crate::{
    engine::{
        decision::{Pair, Targets},
        framework::Picker,
        view::DecodeKv,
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
    /// The requests the stage's count takes as ended on `worker`'s first two ranks, in a read
    /// under a report that releases through `through_micros`.
    #[cfg(feature = "in-process")]
    pub(crate) fn ended_on(&self, worker: WorkerId, through_micros: u64) -> [u32; 2] {
        let tally = self.sent.credits().tally.load();
        [0, 1].map(|dp_rank| {
            let mut ended = 0;
            if let Some(row) = tally.get(&(worker, dp_rank)) {
                row.sent_through(through_micros, |count, _| ended = count);
            }
            ended
        })
    }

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

    /// A settle for the rank row, as one dispatch in a batch past the
    /// bound runs it.
    fn settle_of(&self, worker: WorkerId, dp_rank: u16) {
        if let Some(since) = self.sent.credits().tally.load().get(&(worker, dp_rank)) {
            since.settle_for_test();
        }
    }

    /// The dispatches the rank row's lanes hold, and the ones each of its
    /// two folds holds.
    fn lanes_and_folds_at(&self, worker: WorkerId, dp_rank: u16) -> (usize, [u32; 2]) {
        let tally = self.sent.credits().tally.load();
        tally.get(&(worker, dp_rank)).map_or((0, [0, 0]), |since| {
            let ([first, second], _) = since.folds_for_test();
            (since.singles_for_test(), [first.1, second.1])
        })
    }
}

/// Tells `ll` of one send of `tokens` to `row`, dated at `at_micros`.
fn send_to(ll: &LeastLoad, row: &Candidate, at_micros: u64, tokens: u32) {
    let lease = Lease {
        issued_micros: at_micros,
        tokens,
        ..Lease::default()
    };
    ll.on_dispatched(&lease, &target_of(row), Side::Single, 0);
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

    // A dispatch after the report's sample stays as credit...
    let lease = Lease {
        issued_micros: 2_000,
        tokens: 8_192,
        ..Lease::default()
    };
    ll.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    assert_eq!(ll.held(pool[0].id), 1);
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(scores, [0.0, 1.0], "the credited worker now costs more");

    // ...and a report sampled after the dispatch releases it.
    pool[0].load_sampled_at_micros = 3_000;
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(ll.held(pool[0].id), 0);
    assert_eq!(scores, [1.0, 0.0]);

    // A removed worker leaves no tally behind.
    ll.on_dispatched(&lease, &target_of(&pool[1]), Side::Single, 0);
    ll.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(ll.held(pool[1].id), 0);
}

/// Score the rows a host actually builds from the engine reports.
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
        engine::{
            records::{DecisionClock, Live, PoolRecords},
            view::LoadReportCutoff,
        },
    };

    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let spec = AppliedSpec::validate(&PolicySpec::preset("least_load").unwrap()).unwrap();
    let rr = AppliedSpec::validate(&PolicySpec::preset("round_robin").unwrap()).unwrap();
    let clock = DecisionClock::new();
    let workers = ["http://a:1", "http://b:2", "http://c:3"]
        .map(|url| worker_with_model_aliases(url, "model", &[], WorkerType::Decode));
    let at = Instant::now() + Duration::from_millis(2);
    COUNT_WAITS.set(Vec::new());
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
        assert!(live.decode_kv(rr.engine(), workers.len()).is_none());
        let mut rows = Vec::new();
        for contended in [true, false] {
            let _claim = contended.then(|| records.hold_conversion());
            let (pool, _) = records.write(&workers, &live, &mut rows);
            let view = live.decode_kv(spec.engine(), workers.len());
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

            // A ratio-only peer disables the floor even outside the front.
            scores.fill(f32::NAN);
            let (_, front) = ll.score_front(&facts, pool, &kept(3), &kept(2), &mut scores);
            if third == Some(0) {
                assert_eq!(front, ScoreFront::Whole);
            } else {
                assert_eq!(front, ScoreFront::Unsaid);
                assert_eq!(scores, [0.0, 1.0]);
            }
            let mut all = [0.0; 3];
            let reads = Cell::new(0);
            ll.score_with(&facts, pool, &kept(3), &mut all, |row| {
                reads.set(reads.get() + 1);
                row.load.as_ref()
            });
            assert_eq!(reads.get(), 3);
            // Switching from complete to mixed coverage must reuse the same allocation.
            let waits = COUNT_WAITS.take();
            assert!(waits.capacity() >= workers.len());
            assert_eq!(*storage.get_or_insert(waits.as_ptr()), waits.as_ptr());
            COUNT_WAITS.set(waits);
            assert_eq!(all[0] > all[1], third == Some(0));
            if third.is_none() {
                assert_eq!(
                    all,
                    [0.0, 1.0, 1.0],
                    "a missing peer takes the best baseline"
                );
            }
            if third == Some(0) {
                // An expired ratio-only report acts like a missing peer.
                let cutoff = LoadReportCutoff::new(2_000, 1);
                pool[2].load_sampled_at_micros = 999;
                ll.score_with(&facts, pool, &kept(3), &mut all, |row| cutoff.load(row));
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
        // A binding floor ties both queues.
        (17_000_002, 1024, 128, 1027, [0, 0], [1.0, 1.0]),
        // Below the estimate, 3 + 3 tokens still cost less than 5 + 2.
        (1024, 32_768, 512, 3, [3, 2], [1.0, 0.0]),
    ] {
        let ll = LeastLoad::new(0.15, mean, 2000.0);
        let view = DecodeKv {
            pages: &[Arc::new([active; DECODE_PAGE])],
            covered: true,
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
            ll.owed_row(&row, 0, sent, 1024.0, Some(33_792)),
            expected + 256.0
        );
    }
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

/// A dispatch whose lease states no size is credited at the mean of
/// the stage that credits it, whether it enters its rank or finds it,
/// and so costs what its request cost in flight. A stated size is
/// credited as stated.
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
        // Two requests in flight that no report and no credit account
        // for cost the stage's mean each.
        let in_flight = ll.owed_row(report, 2, SentCredit::default(), running_mean, None);
        assert_eq!(in_flight, 2.0 * mean as f32);
        // The first dispatch to a rank enters it and the second finds
        // it: each is credited at that mean, so the two cost dispatched
        // what they cost in flight.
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
        // A stated size is credited as stated.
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

/// A row without a report drains at the mean rate of the peers that
/// report one, not at the default. Its peers report 8,000 and 1,000
/// tokens a second, so its four requests wait 4 x 1,024 / 4,500 =
/// 0.91 s, ahead of the peer whose one request waits 1.02 s. At the
/// default of 2,000 they would wait 2.05 s, behind it.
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

/// A row whose report states no rate drains at the mean rate of the
/// rows that state one, wherever it stands among them: here it is the
/// first kept row. Its peers state 8,000 and 1,000 tokens a second, so
/// its four running requests wait 4 x 1,024 / 4,500 = 0.91 s, ahead of
/// the peer whose one request waits 1.02 s. At the default of 2,000
/// they would wait 2.05 s, behind it.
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
    assert_eq!(ll.mean_rate(&pool, &kept(3), |c| c.load.as_ref()), 4_500.0);
}

/// Where one row states no rate and another holds no report, both drain
/// at the one mean of the rates stated. The first row states no rate and
/// idles. The second holds no report: its four requests wait
/// 4 x 1,024 / 4,500 = 0.91 s over the idle peers' baseline, ahead of the
/// peer whose one request waits 1.02 s. At the default of 2,000 they
/// would wait 2.05 s, behind it.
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

/// Reports that state no rate at all drain at the default rate, a
/// number: the rows rank by their work.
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
    assert_eq!(
        ll.mean_rate(&pool, &kept(2), |c| c.load.as_ref()),
        ll.default_throughput
    );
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

/// A full but reclaimable prefix cache is no pressure: the idle worker
/// whose running requests hold none of its cache beats the busy one
/// holding half, whatever the raw usage says (the legacy policy's case).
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
    // Clamped at 0.97 (4.85 s at weight 0.15): a 10-request queue (5.12 s)
    // loses to a saturated row, while a 9-request queue (4.61 s) beats it.
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(row(1000, 1000, 0));
    pool[1].load = Some(row(0, 0, 10));
    let mut scores = [0.0f32; 2];
    scorer.score(&facts, &pool, &kept(2), &mut scores);
    assert!(scores[0] > scores[1], "{scores:?}");
    pool[1].load = Some(row(0, 0, 9));
    scorer.score(&facts, &pool, &kept(2), &mut scores);
    assert!(scores[1] > scores[0], "{scores:?}");
    // The barrier reads the active share: a cache full of evictable
    // blocks (total 1.0, active 0.1) is lighter than one half held by
    // running requests.
    pool[0].load = Some(row(100, 1000, 0));
    pool[1].load = Some(row(500, 500, 0));
    scorer.score(&facts, &pool, &kept(2), &mut scores);
    assert!(scores[0] > scores[1], "{scores:?}");
}

/// What the load stage says of the rows it is asked of
/// ([`Scorer::score_front`]). Where each holds a report it scores them
/// and says no word: a report without a rate drains at the mean rate
/// of the kept rows, not of the rows asked and not of the pool. Where
/// one holds no report it says that it must be asked whole, before it
/// costs any.
#[test]
fn least_load_answers_for_the_rows_asked_unless_one_holds_no_report() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let facts = RequestFacts::default();
    // Five rows, the last two dropped by a filter. The second reports
    // no rate: it drains at 10,000 tokens a second, the mean of the
    // first's 2,000 and the third's 18,000, and waits 0.31 s where the
    // first waits 0.51 s. At the first's rate alone, or at the pool's
    // mean of 5,050, it would wait longer than the first.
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
    // Asked of every kept row, it answers as the plain entry.
    assert_eq!(
        ll.score_front(&facts, &pool, &kept(3), &kept(3), &mut said),
        (band, ScoreFront::Unsaid)
    );
    assert_eq!(said, plain);
    // Asked of the first two, it orders them as among the three.
    assert!(plain[1] > plain[0], "{plain:?}");
    let word = ll
        .score_front(&facts, &pool, &kept(3), &[0, 1], &mut said[..2])
        .1;
    assert_eq!((word, &said[..2]), (ScoreFront::Unsaid, &[0.0, 1.0][..]));
    // A row without a report is costed from its reporting peers.
    pool[1].load = None;
    let mut untouched = [-1.0f32; 2];
    let word = ll
        .score_front(&facts, &pool, &kept(3), &[0, 1], &mut untouched)
        .1;
    assert_eq!(word, ScoreFront::Whole);
    assert_eq!(untouched, [-1.0; 2], "nothing is costed");
    // Asked of the rows that hold a report alone, it answers for them.
    let word = ll
        .score_front(&facts, &pool, &kept(3), &[0, 2], &mut said[..2])
        .1;
    assert_eq!(word, ScoreFront::Unsaid);
}

#[test]
fn least_load_ties_within_a_microsecond_of_wait_on_a_spread_pool() {
    // Two workers a quarter of a microsecond apart in expected wait, and a
    // third four seconds behind that stretches the normalized scale: the
    // two still tie, and a pair two microseconds apart still does not.
    // (The band is exact down to the normalized scale's resolution: a
    // difference under about 6e-8 of the spread is one f32 value, so a
    // spread past about 16 s widens a tie beyond the microsecond.)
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
    // A dispatch to rank 0 is rank 0's credit alone.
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
    // Rank 1's later report releases nothing of rank 0's.
    pool[1].load_sampled_at_micros = 3_000;
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(
        ll.held_at(WorkerId(7), 0),
        1,
        "a sibling rank's report is not this rank's"
    );
    assert_eq!(scores, [0.0, 1.0]);
    // Rank 0's own report sampled after the dispatch does.
    pool[0].load_sampled_at_micros = 3_000;
    ll.score(&RequestFacts::default(), &pool, &kept(2), &mut scores);
    assert_eq!(ll.held(WorkerId(7)), 0);
    assert_eq!(scores, [1.0, 1.0]);
    // The decode side of a pair credits the decode's own rank.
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
    // A resize starts every rank of the worker over; a removal takes them.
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
    // One lane books a bound's worth of dispatches, then a second lane
    // books a thousand newer ones: the row counts every one, and folds
    // its oldest dispatches, in the first lane, never the second lane's
    // own previous ones. A sample past the first lane's then leaves the
    // thousand recent credits, as one deque per row did.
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
    // Two rows hold the bound. A dispatch that lands on the first is
    // counted as every other, so the row reads one dispatch heavier than
    // its peer and the next send goes to the peer. Dispatches that land
    // on it together from every lane are each counted.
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
    // Reports release the row's older dispatches while every lane books
    // past the bound: each one a report takes is older than these, folded
    // or not, so the row holds them all once a sample has reached the
    // rest.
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
    // The example of the gateway's own least-load policy past its
    // bound: two workers with equal reports, each past the bound with
    // sends of 1,024 tokens, then 64 requests of one token. Every send
    // counts, so the row a request went to reads one token heavier and
    // the next request goes to its peer: each takes 32. A row that let
    // its oldest send go for the new one read 1,023 tokens lighter
    // behind it, and took all 64.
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
        // The row that scores higher, and the first of two that score alike.
        let row = usize::from(scores[1] > scores[0]);
        took[row] += 1;
        send_to(&ll, &pool[row], 20_000 + n, 1);
    }
    assert_eq!(took, [32, 32]);
}

#[test]
fn a_row_past_the_bound_still_weighs_its_oldest_send() {
    // Two rows with equal reports. The first took one send of 1,024
    // tokens and then 8,192 of 16, the second one of 32 and then 8,191
    // of 16: 132,096 tokens against 131,088. The first reads heavier,
    // by its oldest send, and the next request goes to the second. A row
    // that let that send go at its bound read 131,072 and took the
    // request.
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
    // One lane holds one old dispatch and a hundred recent ones, a
    // second the rest of the bound between them; a third lane's
    // dispatch takes the row past its bound. The row's two oldest by
    // instant are folded, the old one and the second lane's first, and
    // the fold is dated at the later of them: a sample that reaches the
    // old one alone releases nothing, and one that reaches the fold
    // takes both. The front of another lane folded in the old one's
    // place would have left the old one to the first sample.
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
    // A settle is right at any call. The row took its bound less one and
    // a hundred newer dispatches: 99 past the bound, short of a batch, so
    // no dispatch settled. A load report's release takes the older ones.
    // A settle behind it finds the row under its bound: it moves none, no
    // fold is born and the newer credits stay.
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
    // Two dispatches land on one lane in reverse instant order (a thread
    // that waited past another's landing, or a clock that stepped): the
    // lane holds the older one at its front, so a report's release past
    // it takes that one and leaves the newer.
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
    // Eight threads, one per lane, each book 500 dispatches at rising
    // instants on their own rank and on one shared rank, and every
    // fifty score over a pool sampled at a midpoint that moves forward,
    // so releases run while other lanes add. A sample at the midpoint
    // then leaves the later half of every lane, exact in the lanes and
    // in the held word a decision reads, and a sample past every
    // dispatch releases them all.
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

/// The scorer costs the rows it is handed: their reports, their counts in
/// flight and the work it holds on each since its report. Of the request
/// it scores for it reads the decision's instant and no other fact, and it
/// says so ([`Scorer::reads_request`]). So two requests of one instant
/// that differ in every other fact are scored alike through both of its
/// entries, over rows that report, a row that holds a credit and a row
/// that reports nothing.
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
    // The rows are told apart: the costs are no one level.
    assert!(scores.iter().any(|&score| score != scores[0]), "{scores:?}");
}

/// The mean rate a waiting row drains at is the sum of the stated rates,
/// taken in the rows' order, over their count, and here the order decides
/// the sum. Two rows state 33,554,432 and 4,194,304 tokens a second, and
/// four rows behind them state one: each one is lost in the sum's last bit,
/// so the mean is 37,748,736 / 6 = 6,291,456. Summed from the other end the
/// four ones count and the mean is another number. The second row states no
/// rate and owes 6,291,456 tokens, so it waits one second at that mean:
/// what the first row waits, to the bit. The two tie, both entries of the
/// stage say so, and a request goes to either and to no third row.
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
    assert_eq!(
        ll.mean_rate(&pool, &kept(7), |c| c.load.as_ref()),
        6_291_456.0
    );
    let mut scores = [0.5f32; 7];
    let band = ll.score(&facts, &pool, &kept(7), &mut scores);
    assert_eq!(scores, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(band, TieBand(TIE_EPSILON_SECS));
    // The front entry folds the mean over the kept rows: the same number.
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

/// The stage lists the first rows that wait by their places and costs
/// those by the list, and it scans on behind the last one listed where
/// more rows wait. Here 80 rows of a hundred wait, more than it lists,
/// among rows that state 1,000 tokens a second. Row `n` owes `n` thousand
/// tokens, so it waits `n` seconds whichever way it is costed, and each
/// row's score is its place on the line from the first row to the last. A
/// row costed twice or not at all would stand off that line.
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

/// The stage's costs are the formula's, whatever the fleet. A hundred
/// fleets drawn from one seed hold one to ninety rows: rows with no report,
/// rows that state no rate (more than the stage lists, in the larger
/// fleets) and rows that hold sends, some of no stated size. Each row is
/// costed here by itself from the stage's own terms: a waiting row at the
/// mean of the stated rates, a row with no report from the least cost among
/// its peers. Every score and every band is the same number, to the bit.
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

        // The formula, a row at a time.
        let mean = ll.mean_rate(&pool, &kept, |c| c.load.as_ref());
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

/// Decode candidates always drain at `default_throughput` even when their
/// `LoadRow` carries a live generation rate, and they do not contribute that
/// rate to the pool's `mean_rate`.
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
        ll.mean_rate(&pool, &kept(3), |c| c.load.as_ref()),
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
    // Unreported decode worker starts from light's baseline (7.19s) plus one
    // in-flight request at default_throughput (0.512s), still beating busy (31.46s).
    assert!(
        scores[1] > scores[2] && scores[2] > scores[0],
        "unreported decode worker must drain at default_throughput: {scores:?}"
    );

    // After a 128k-token dispatch to the light worker, both workers receive
    // the same +64s increment at default_throughput, so a second 128k dispatch
    // lands on busy and the third returns to light rather than herding onto busy.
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

    // Mixed-role overflow check: > LISTED prefill waiting rows ahead of a
    // decode row with live_rate == 0 must not cost the decode row twice.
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
    // Prefill rows drain at 20,000 tok/s (0.0512s), while the decode row
    // drains once at default_throughput 2,000 tok/s (0.512s, highest cost -> 0.0).
    assert_eq!(
        mixed_scores[decode_idx], 0.0,
        "decode row behind LISTED waiting rows drains once at default_throughput"
    );
    assert_eq!(mixed_scores[0], 1.0);
    assert_eq!(mixed_scores[1], 1.0);
}

/// Aggregated (`Role::Single`) candidates also drain at `default_throughput`
/// rather than batch-scaling `live_rate`, so a busier worker with higher
/// aggregate `gen_throughput` does not attract traffic away from a lighter
/// peer (including during long-context bursts or prefill stalls).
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
        ll.mean_rate(&pool, &kept(2), |c| c.load.as_ref()),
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> ([f32; 2], TieBand) {
        // The general whole-set body: what a pool of three or more rows runs.
        let mut out = [0.0f32; 2];
        let band = ll.costs::<true>(facts, pool, &[0, 1], &[0, 1], &mut out, load);
        (out, band)
    }

    // Unreported (None, None), mixed (Some, None)/(None, Some), and cutoff-filtered stale reports.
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
        let (general_scores, general_band) =
            general_unreported_or_mixed(&ll, &facts, &pool, |c| c.load.as_ref());
        assert_eq!((pair_scores, pair_band), (general_scores, general_band));
    }
    // Stale reports filtered to None by the load closure (as WithLoadReportAgeLimit does).
    let mut stale0 = candidate(0, 2);
    stale0.load = Some(sample_report);
    stale0.load_sampled_at_micros = 100;
    let mut stale1 = candidate(1, 5);
    stale1.load = Some(sample_report);
    stale1.load_sampled_at_micros = 500;
    for cutoff in [600u64, 300] {
        let pool = [stale0, stale1];
        let mut pair_scores = [0.0f32; 2];
        let pair_band = ll.score_with(&facts, &pool, &[0, 1], &mut pair_scores, |c| {
            (c.load_sampled_at_micros >= cutoff)
                .then_some(c.load.as_ref())
                .flatten()
        });
        let (general_scores, general_band) = general_unreported_or_mixed(&ll, &facts, &pool, |c| {
            (c.load_sampled_at_micros >= cutoff)
                .then_some(c.load.as_ref())
                .flatten()
        });
        assert_eq!((pair_scores, pair_band), (general_scores, general_band));
    }

    // Reported pairs: compare `score` (pair fast path) against `score_front` (`WHOLE = false`,
    // general path) on identically-fed stages across mixed roles, sends, KV pressure, excess
    // in-flight counts, and both unlimited and limited send credits.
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

        // Drawn reported pairs over all roles, KV barriers, excess in-flight, and sized/unsized sends.
        let mut page = [0; 256];
        page[1] = 80_000;
        let view = DecodeKv {
            pages: &[Arc::new(page)],
            covered: false,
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

    // Special float values: normalize_pair matches normalize_costs + band_of to the bit.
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

/// Bounded KV pressure keeps a much deeper queue at 0.935 KV from beating a shallower queue at 0.997-1.0 KV.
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

/// The requests that ended since a worker's report, as a controller tells a profile's count of
/// them and the stage prices them.
#[cfg(feature = "controller")]
mod completions {
    use super::*;

    /// The instant every row's report is sampled at.
    const SAMPLED: u64 = 1_000;

    fn row(position: u32, dp_rank: u16, load: LoadRow) -> Candidate {
        let mut row = candidate(position, 0);
        row.dp_rank = dp_rank;
        row.load = Some(load);
        row.load_sampled_at_micros = SAMPLED;
        row
    }

    /// Two rows that each report `running` requests under `kv` of active KV.
    fn pair_of(running: u32, kv: u16) -> [Candidate; 2] {
        let load = LoadRow {
            running,
            active_kv_permille: kv,
            ..LoadRow::default()
        };
        [row(0, 0, load), row(1, 0, load)]
    }

    /// A stage over a profile's count, as a document builds it, beside that count. The count is
    /// told one send to each of `sent_to`, dated `sent_micros`, then that row's report, as the
    /// stage's host tells both.
    fn told(sent_to: &[Candidate], sent_micros: u64) -> (LeastLoad, Arc<DispatchCredit>) {
        let sent = Arc::new(DispatchCredit::new(SentSettings::default()));
        let stage = LeastLoad::of_profile(0.15, 1_024, 1_000.0, Arc::clone(&sent));
        for row in sent_to {
            let lease = Lease {
                issued_micros: sent_micros,
                tokens: 1_024,
                ..Lease::default()
            };
            sent.dispatched(&lease, &target_of(row), Side::Single, 0, || true);
            sent.reported((row.id, row.dp_rank), row.load_sampled_at_micros);
        }
        (stage, sent)
    }

    fn scores(stage: &LeastLoad, pool: &[Candidate]) -> Vec<f32> {
        let mut scores = vec![0.0; pool.len()];
        let rows = kept(pool.len() as u32);
        stage.score(&RequestFacts::default(), pool, &rows, &mut scores);
        scores
    }

    /// #13000: a request its worker's report reflects ended. The running request and its share
    /// of the active KV leave the worker's cost at once.
    #[test]
    fn a_request_that_ended_since_its_report_leaves_the_running_count_and_the_kv_share() {
        let pool = pair_of(1, 850);
        let (stage, sent) = told(&pool[..1], 500);
        assert_eq!(
            scores(&stage, &pool),
            [1.0, 1.0],
            "the report reflects the send"
        );
        sent.completed((pool[0].id, 0), 500);
        assert_eq!(scores(&stage, &pool), [1.0, 0.0], "the worker is free");
    }

    /// A host tells the report at hand again, as a whole read of its registry does behind a
    /// push: the requests counted as ended behind that report stay counted.
    #[test]
    fn the_same_report_told_again_keeps_the_count_of_ended_requests() {
        let pool = pair_of(1, 850);
        let (stage, sent) = told(&pool[..1], 500);
        sent.completed((pool[0].id, 0), 500);
        sent.reported((pool[0].id, 0), SAMPLED);
        assert_eq!(scores(&stage, &pool), [1.0, 0.0]);
    }

    /// A decision reads the worker's next report ahead of its telling. That report states the
    /// ended request no more: the count behind the earlier report is not taken out of it, before
    /// its telling or after.
    #[test]
    fn a_read_under_the_next_report_takes_no_count_from_the_earlier_one() {
        let mut pool = pair_of(1, 850);
        let (stage, sent) = told(&pool[..1], 500);
        sent.completed((pool[0].id, 0), 500);
        pool[0].load_sampled_at_micros = 1_200;
        assert_eq!(scores(&stage, &pool), [1.0, 1.0], "ahead of its telling");
        sent.reported((pool[0].id, 0), 1_200);
        assert_eq!(scores(&stage, &pool), [1.0, 1.0]);
    }

    /// A request sent behind the report's sample ends. The report states nothing of it: the
    /// reported request and its KV share stand, and the send stays credited to its next report.
    #[test]
    fn a_request_sent_behind_the_report_ends_and_the_reported_work_stands() {
        let pool = pair_of(1, 950);
        let (stage, sent) = told(&pool[..1], SAMPLED + 100);
        let credited = scores(&stage, &pool);
        assert_eq!(
            credited,
            [0.0, 1.0],
            "the send is credited behind the report"
        );
        sent.completed((pool[0].id, 0), SAMPLED + 100);
        assert_eq!(scores(&stage, &pool), credited);
    }

    /// A queued request may have taken the place of the one that ended: the running count stands
    /// while the report states as many queued requests as have ended.
    #[test]
    fn a_request_that_ended_leaves_the_running_count_behind_the_queued_ones() {
        let mut pool = pair_of(1, 850);
        for row in &mut pool {
            row.load.as_mut().expect("a report").queued = 1;
        }
        let (stage, sent) = told(&pool[..1], 500);
        sent.completed((pool[0].id, 0), 500);
        assert_eq!(scores(&stage, &pool), [1.0, 1.0]);
        sent.completed((pool[0].id, 0), 500);
        assert_eq!(
            scores(&stage, &pool),
            [1.0, 0.0],
            "a second end leaves the running count"
        );
    }

    /// One of two running requests ended: half the active KV share leaves with it.
    #[test]
    fn one_of_two_running_requests_ended_takes_half_the_kv_share() {
        let mut pool = pair_of(1, 400);
        pool[0].load = Some(LoadRow {
            running: 2,
            active_kv_permille: 800,
            ..LoadRow::default()
        });
        let (stage, sent) = told(&pool[..1], 500);
        assert_eq!(scores(&stage, &pool), [0.0, 1.0]);
        sent.completed((pool[0].id, 0), 500);
        assert_eq!(scores(&stage, &pool), [1.0, 1.0]);
    }

    /// A prefill row that states no rate waits for the mean rate: the request that ended leaves
    /// its work, and the row keeps the KV share it reports, among two rows and among three.
    #[test]
    fn a_row_that_waits_for_the_mean_rate_keeps_the_kv_share_it_reports() {
        let waiting = |running| LoadRow {
            running,
            active_kv_permille: 900,
            ..LoadRow::default()
        };
        let rated = LoadRow {
            running: 1,
            live_rate: 2_000,
            ..LoadRow::default()
        };
        let mut pool = [
            row(0, 0, waiting(1)),
            row(1, 0, waiting(0)),
            row(2, 0, rated),
        ];
        for row in &mut pool {
            row.role = Role::Prefill;
        }
        let (stage, sent) = told(&pool[..1], 500);
        sent.completed((pool[0].id, 0), 500);
        let three = scores(&stage, &pool);
        assert_eq!(three[0], three[1], "as the idle row under the same share");
        assert_eq!(scores(&stage, &pool[..2]), [1.0, 1.0]);
    }

    /// More than two rows are costed by the stage's walk, which prices again each row that counts
    /// ended requests: at the default rate, and at the rate a prefill row states.
    #[test]
    fn the_walk_prices_again_each_row_that_counts_ended_requests() {
        let load = LoadRow {
            running: 1,
            active_kv_permille: 850,
            ..LoadRow::default()
        };
        let pool = [row(0, 0, load), row(1, 0, load), row(2, 0, load)];
        let (stage, sent) = told(&pool, 500);
        assert_eq!(scores(&stage, &pool), [1.0, 1.0, 1.0]);
        sent.completed((pool[1].id, 0), 500);
        assert_eq!(scores(&stage, &pool), [0.0, 1.0, 0.0]);

        let rated = LoadRow {
            live_rate: 2_000,
            ..load
        };
        let mut pool = [row(0, 0, rated), row(1, 0, rated), row(2, 0, rated)];
        for row in &mut pool {
            row.role = Role::Prefill;
        }
        let (stage, sent) = told(&pool, 500);
        sent.completed((pool[2].id, 0), 500);
        assert_eq!(scores(&stage, &pool), [0.0, 0.0, 1.0]);
    }

    /// A worker leaves, and its row with it: an end told of it then counts nothing, on no row.
    #[test]
    fn an_end_told_behind_its_workers_removal_counts_nothing() {
        use crate::tracking::lease::Membership;
        let pool = pair_of(1, 850);
        let (stage, sent) = told(&pool, 500);
        sent.membership(&Membership::Removed(pool[0].id));
        sent.completed((pool[0].id, 0), 500);
        assert_eq!(scores(&stage, &pool), [1.0, 1.0]);
    }

    /// Two ranks of one worker count their completions apart, each behind its own report.
    #[test]
    fn two_ranks_of_a_worker_count_their_completions_apart() {
        let load = LoadRow {
            running: 1,
            active_kv_permille: 850,
            ..LoadRow::default()
        };
        let mut pool = [row(0, 0, load), row(0, 1, load)];
        let (stage, sent) = told(&pool, 500);
        sent.completed((pool[0].id, 0), 500);
        assert_eq!(scores(&stage, &pool), [1.0, 0.0]);
        // The second rank's next report leaves the first rank's count as it stands.
        pool[1].load_sampled_at_micros = 1_200;
        sent.reported((pool[1].id, 1), 1_200);
        assert_eq!(scores(&stage, &pool), [1.0, 0.0]);
    }
}

/// On `Role::Single`, a newly credited short prompt outscores a peer running one more decode request despite KV delta.
#[test]
fn short_prompt_credit_outweighs_running_decode_and_kv_delta() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let facts = RequestFacts::default();
    let mut scores = [0.0f32; 2];

    // Single-stream case: worker 0 just took a 973-token prompt while worker 1 runs one request.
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

    // Multi-stream case with elevated KV delta: worker 0 at running=3 + 1024 credit vs worker 1 at running=4.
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

/// Medium and long prompt dispatch credits scale proportionally in exact prompt tokens while held.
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

    // Four 8,192-token sends equal one 32,768-token send against equal running counts.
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

/// Disaggregated `Role::Decode` keeps reported running decodes and unsized decode bookings symmetric at 1.0x.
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

    // Keep `idle` at zero in flight so every assertion relies on recorded unsized credits.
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

    // One reported running decode ties one unsized decode credit, while Role::Single prices running at 0.25x.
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
