use super::*;
use crate::{
    engine::{
        decision::{Pair, Targets},
        framework::Picker,
    },
    stages::{
        pickers::{target_of, Best},
        scorers::{
            tests::{candidate, kept, report, unlike_the_default},
            SessionAffinity,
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
    for mean in [512, 2_048] {
        let ll = LeastLoad::new(0.15, mean, 2000.0);
        // Two requests in flight that no report and no credit account
        // for cost the stage's mean each.
        let in_flight = ll.credit_work(report, 2, 0, 0, 0.0);
        assert_eq!(in_flight, 2.0 * mean as f32);
        // The first dispatch to a rank enters it and the second finds
        // it: each is credited at that mean, so the two cost dispatched
        // what they cost in flight.
        for _ in 0..2 {
            ll.on_dispatched(&unstated, &target_of(&pool[0]), Side::Single, 0);
            ll.on_dispatched(&stated, &target_of(&pool[1]), Side::Single, 0);
        }
        let (tokens, requests) = ll.held_word_at(pool[0].id, 0);
        assert_eq!((tokens, requests), (2 * u64::from(mean), 2));
        assert_eq!(ll.credit_work(report, 2, tokens, requests, 0.0), in_flight);
        // A stated size is credited as stated.
        assert_eq!(ll.held_word_at(pool[1].id, 0), (96, 2));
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
fn the_kv_barrier_reads_the_active_share_at_the_legacy_clamp() {
    let scorer = LeastLoad::new(0.15, 1024, 2000.0);
    let row = |active: u16, total: u16, queued: u32| LoadRow {
        active_kv_permille: active,
        kv_usage_permille: total,
        queued,
        live_rate: 2000,
        ..LoadRow::default()
    };
    let facts = RequestFacts::default();
    // A saturated row prices its barrier at 999 times the weight (150 s
    // at 0.15), so a queue of 400 requests at the mean prefill (205 s)
    // loses to it; at a clamp of 0.999999 the barrier would be 150,000 s
    // and the queue would win.
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(row(1000, 1000, 0));
    pool[1].load = Some(row(0, 0, 400));
    let mut scores = [0.0f32; 2];
    scorer.score(&facts, &pool, &kept(2), &mut scores);
    assert!(scores[0] > scores[1], "{scores:?}");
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
    for fleet in 0..100 {
        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        let rows = 1 + draw(90) as u32;
        let mut pool: Vec<Candidate> = (0..rows)
            .map(|at| {
                let mut row = candidate(at, draw(6) as u32);
                row.role = Role::Prefill;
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
                let tokens = sent.tokens
                    + u64::from(sent.unsized_requests) * u64::from(ll.mean_prefill_tokens);
                let prefill_work = if facts.now_micros > 0 && !matches!(row.role, Role::Decode) {
                    let done = ll
                        .sent
                        .credits()
                        .tally
                        .load()
                        .get(&(row.id, row.dp_rank))
                        .map_or(0, |r| r.prefill_done_micros());
                    let rem = done.saturating_sub(facts.now_micros);
                    rem as f32 * (PREFILL_WAIT_REQS_PER_SEC * 1e-6) * ll.mean_prefill_tokens as f32
                } else {
                    0.0
                };
                let work = ll.credit_work(
                    report,
                    row.in_flight,
                    tokens,
                    u64::from(sent.requests),
                    prefill_work,
                );
                let drain = if report.live_rate > 0 {
                    report.live_rate as f32
                } else {
                    mean
                };
                ll.wait_of(report, ll.owed_work(report, work), drain)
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
                    ll.unreported_cost(row.in_flight, rate, fleet_has_loads, baseline)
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
        let waits = |row: &&Candidate| row.load.is_some_and(|load| load.live_rate == 0);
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
fn active_prefill_prevents_stacking_after_load_report_expires_dispatch_credit() {
    let ll = LeastLoad::new(0.0, 1024, 2000.0);
    let mut pool = [candidate(0, 3), candidate(1, 4)];
    for row in &mut pool {
        row.role = Role::Single;
    }
    // Engine 0 just received a 1k prompt at t = 1_000_000 us (1.0 s).
    // Even after a load report at t = 1_010_000 us expires DispatchCredit
    // (showing running=3 on engine 0 vs running=4 on engine 1),
    // engine 0's active prefill window (~105 ms for 1k tokens) must keep engine 1 ahead.
    pool[0].load = Some(report(3, 0));
    pool[0].load_sampled_at_micros = 1_010_000;
    pool[1].load = Some(report(4, 0));
    pool[1].load_sampled_at_micros = 1_010_000;
    send_to(&ll, &pool[0], 1_000_000, 1_024);

    let facts = RequestFacts {
        now_micros: 1_015_000,
        ..RequestFacts::default()
    };
    let mut scores = [0.0f32; 2];
    ll.score(&facts, &pool, &kept(2), &mut scores);
    assert_eq!(
        ll.held(pool[0].id),
        0,
        "load report expired dispatch credit"
    );
    assert!(
        scores[1] > scores[0],
        "decoding peer (running=4) must beat actively prefilling worker (running=3): {scores:?}"
    );

    // Once active prefill finishes (t = 1_200_000 us > 1_105_000 us), running=3 wins again.
    let later = RequestFacts {
        now_micros: 1_200_000,
        ..RequestFacts::default()
    };
    ll.score(&later, &pool, &kept(2), &mut scores);
    assert!(
        scores[0] > scores[1],
        "after active prefill finishes, lighter running count wins again: {scores:?}"
    );
}

#[test]
fn decode_role_ignores_prefill_wait() {
    let ll = LeastLoad::new(0.0, 1024, 2000.0);
    let mut pool = [candidate(0, 3), candidate(1, 4)];
    for row in &mut pool {
        row.role = Role::Decode;
        row.load_sampled_at_micros = 1_010_000;
    }
    pool[0].load = Some(report(3, 0));
    pool[1].load = Some(report(4, 0));
    // Even if a prefill horizon existed on row 0, a Decode candidate does not price prefill wait.
    ll.sent
        .book_prefill((pool[0].id, 0), 1_000_000, 8_192, 0, || true);
    let facts = RequestFacts {
        now_micros: 1_015_000,
        ..RequestFacts::default()
    };
    let mut scores = [0.0f32; 2];
    ll.score(&facts, &pool, &kept(2), &mut scores);
    assert!(
        scores[0] > scores[1],
        "Decode role must ignore prefill wait: {scores:?}"
    );
}

#[test]
fn prefill_wait_stays_bounded_under_high_rate_and_breaks_burst_ties() {
    let ll = LeastLoad::new(0.0, 1024, 2000.0);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load = Some(report(0, 0));
        row.load_sampled_at_micros = 900_000;
    }

    // 1. Burst ties: sending 2 prompts to worker 0 and 1 prompt to worker 1 at the same instant
    // must keep worker 1 strictly preferred (prefill_work must not mask credit_tokens).
    send_to(&ll, &pool[0], 1_000_000, 1_024);
    send_to(&ll, &pool[0], 1_000_000, 1_024);
    send_to(&ll, &pool[1], 1_000_000, 1_024);
    let mut scores = [0.0f32; 2];
    ll.score(
        &RequestFacts {
            now_micros: 1_001_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "1-request burst peer must beat 2-request burst peer: {scores:?}"
    );

    // 2. Non-accumulating window: 200 dispatches spaced 10 ms apart (100 req/s) must never let
    // prefill_done_micros run away past a single request's window.
    let mut t = 2_000_000u64;
    for _ in 0..200 {
        ll.sent.book_prefill((pool[0].id, 0), t, 1_024, 0, || true);
        t += 10_000;
    }
    let done = ll
        .sent
        .credits()
        .tally
        .load()
        .get(&(pool[0].id, 0))
        .expect("row")
        .prefill_done_micros();
    let last_t = t - 10_000;
    let remaining = done.saturating_sub(last_t);
    assert!(
        remaining <= 150_000,
        "non-accumulating prefill window must stay bounded at ~105 ms, got {remaining} us"
    );
}

#[test]
fn engine_on_dispatched_and_small_prompt_threshold_and_wire_delay_clamp() {
    use crate::{
        document::PolicySpec,
        engine::{Constraints, PoolFacts, Scratch},
    };

    let engine = PolicySpec::preset("least_load")
        .expect("preset")
        .validate()
        .expect("valid");
    let mut pool = [candidate(0, 3), candidate(1, 4)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load_sampled_at_micros = 1_010_000;
    }
    pool[0].load = Some(report(3, 0));
    pool[1].load = Some(report(4, 0));
    let pool_facts = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();

    // 1. Sub-threshold prompt (< 256 tokens) does not open an active prefill window.
    let small_lease = Lease {
        issued_micros: 1_000_000,
        tokens: 64,
        ..Lease::default()
    };
    engine.on_dispatched(&small_lease, &target_of(&pool[0]), Side::Single, 0);
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 1_024,
        now_micros: 1_015_000,
        ..RequestFacts::default()
    };
    let chosen = engine
        .decide(
            &facts,
            &pool_facts,
            &pool,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("picked")
        .targets
        .first()
        .expect("target")
        .id;
    assert_eq!(
        chosen, pool[0].id,
        "64-token prompt must not push lighter worker 0 behind worker 1"
    );

    // 2. Real prompt (>= 256 tokens) through Engine::on_dispatched activates prefill wait.
    let real_lease = Lease {
        issued_micros: 1_000_000,
        tokens: 1_024,
        ..Lease::default()
    };
    engine.on_dispatched(&real_lease, &target_of(&pool[0]), Side::Single, 0);
    let chosen = engine
        .decide(
            &facts,
            &pool_facts,
            &pool,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("picked")
        .targets
        .first()
        .expect("target")
        .id;
    assert_eq!(
        chosen, pool[1].id,
        "1k-token dispatch through Engine::on_dispatched must steer next arrival away from actively prefilling worker 0"
    );

    // 3. Local dispatches past 30 s (e.g. long encoder waits) are honored without
    // backdating: a 31 s dispatch still protects worker 0 right after dispatch.
    let slow_lease = Lease {
        issued_micros: 2_000_000,
        tokens: 1_024,
        ..Lease::default()
    };
    engine.on_dispatched(&slow_lease, &target_of(&pool[0]), Side::Single, 31_000_000);
    let right_after_slow = RequestFacts {
        model: "m",
        prompt_tokens: 1_024,
        now_micros: 2_000_000 + 31_010_000,
        ..RequestFacts::default()
    };
    pool[0].load_sampled_at_micros = right_after_slow.now_micros;
    pool[1].load_sampled_at_micros = right_after_slow.now_micros;
    let chosen = engine
        .decide(
            &right_after_slow,
            &pool_facts,
            &pool,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("picked")
        .targets
        .first()
        .expect("target")
        .id;
    assert_eq!(
        chosen, pool[1].id,
        "local dispatch after 31 s delay must still open active prefill window at t=31.01 s"
    );

    // 4. Full cache hit (held == prompt_tokens) opens zero prefill window (never hits the 1k fallback).
    let full_hit_lease = Lease {
        issued_micros: 40_000_000,
        tokens: 4_096,
        ..Lease::default()
    };
    engine.dispatched_held(
        &full_hit_lease,
        &target_of(&pool[0]),
        Side::Single,
        0,
        || true,
        || 4_096,
    );
    let after_hit = RequestFacts {
        model: "m",
        prompt_tokens: 4_096,
        now_micros: 40_010_000,
        ..RequestFacts::default()
    };
    pool[0].load_sampled_at_micros = after_hit.now_micros;
    pool[1].load_sampled_at_micros = after_hit.now_micros;
    let chosen = engine
        .decide(
            &after_hit,
            &pool_facts,
            &pool,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("picked")
        .targets
        .first()
        .expect("target")
        .id;
    assert_eq!(
        chosen, pool[0].id,
        "full cache hit (uncached = 0) must not open fallback prefill window"
    );
}

#[test]
fn sent_ttl_ms_caps_prefill_window_and_copy_fullest_preserves_committed_prefill() {
    let settings = SentSettings {
        ttl_ms: Some(30),
        ..SentSettings::default()
    };
    let sent = Arc::new(DispatchCredit::new(settings));
    let ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&sent));
    let mut pool = [candidate(0, 3), candidate(1, 4)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load_sampled_at_micros = 1_010_000;
    }
    pool[0].load = Some(report(3, 0));
    pool[1].load = Some(report(4, 0));

    let lease = Lease {
        issued_micros: 1_000_000,
        tokens: 8_192,
        ..Lease::default()
    };
    sent.dispatched(&lease, &target_of(&pool[0]), Side::Single, 0, || true);

    // At +40 ms (past sent_ttl_ms = 30 ms, well inside un-capped ~140 ms window),
    // the prefill window must have expired.
    let mut scores = [0.0f32; 2];
    ll.score(
        &RequestFacts {
            now_micros: 1_040_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[0] > scores[1],
        "sent_ttl_ms=30 must cap active prefill window at 30 ms: {scores:?}"
    );

    // copy_fullest across spec reload must preserve committed prefill_done and
    // re-apply a shorter destination sent_ttl_ms from the original send start time.
    let src = Arc::new(DispatchCredit::new(SentSettings::default()));
    let _src_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&src));
    src.dispatched(&lease, &target_of(&pool[0]), Side::Single, 0, || true);
    let dst = Arc::new(DispatchCredit::new(SentSettings::default()));
    let reloaded = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&dst));
    dst.copy_fullest(&[Arc::clone(&src)]);
    reloaded.score(
        &RequestFacts {
            now_micros: 1_015_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "reloaded tally via copy_fullest must preserve active prefill window: {scores:?}"
    );

    // Reloading to a shorter sent_ttl_ms=17 must expire the copied window at +40 ms.
    // Give both workers equal reported load so a stale un-recomputed deadline
    // would still penalize worker 0 below worker 1.
    let mut equal_pool = [candidate(0, 3), candidate(1, 3)];
    for row in &mut equal_pool {
        row.role = Role::Single;
        row.load_sampled_at_micros = 1_010_000;
        row.load = Some(report(3, 0));
    }
    let shorter = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(17),
        ..SentSettings::default()
    }));
    let shorter_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&shorter));
    shorter.copy_fullest(&[src]);
    // At +10 ms (inside the 17 ms destination TTL), worker 0 is still penalized.
    shorter_ll.score(
        &RequestFacts {
            now_micros: 1_010_000,
            ..RequestFacts::default()
        },
        &equal_pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "reloaded sent_ttl_ms=17 must still penalize worker 0 at +10 ms: {scores:?}"
    );
    // At +40 ms (past the destination's 17 ms TTL, well inside the 140 ms source window),
    // the copied prefill window must have expired so equal workers tie.
    shorter_ll.score(
        &RequestFacts {
            now_micros: 1_040_000,
            ..RequestFacts::default()
        },
        &equal_pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        (scores[0] - scores[1]).abs() < 1e-6,
        "reloading to a shorter sent_ttl_ms=17 must expire the copied window at +40 ms (expected tie): {scores:?}"
    );

    // Preserving per-send (start, raw_dur) pairs across reload: with a 200 ms TTL,
    // a 65,536-token send at t=0 followed 100 ms later by a 1,024-token send
    // expires at +205 ms (max(0+200, 100+105)), NOT +300 ms (100+200).
    let paired_src = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(200),
        report_delay_ms: Some(50),
        ..SentSettings::default()
    }));
    let _paired_src_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&paired_src));
    let huge_lease = Lease {
        issued_micros: 1_000_000,
        tokens: 65_536,
        ..Lease::default()
    };
    let small_lease = Lease {
        issued_micros: 1_100_000,
        tokens: 1_024,
        ..Lease::default()
    };
    paired_src.dispatched(
        &huge_lease,
        &target_of(&equal_pool[0]),
        Side::Single,
        0,
        || true,
    );
    paired_src.dispatched(
        &small_lease,
        &target_of(&equal_pool[0]),
        Side::Single,
        0,
        || true,
    );
    let paired_dst = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(200),
        report_delay_ms: Some(60),
        ..SentSettings::default()
    }));
    let paired_dst_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&paired_dst));
    paired_dst.copy_fullest(&[paired_src]);
    // Sample reports past both dispatches so only prefill_done could separate the equal workers.
    for row in &mut equal_pool {
        row.load_sampled_at_micros = 1_200_000;
    }
    paired_dst_ll.score(
        &RequestFacts {
            now_micros: 1_220_000,
            ..RequestFacts::default()
        },
        &equal_pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        (scores[0] - scores[1]).abs() < 1e-6,
        "reload must not mix earlier send raw completion with later send start (+220 ms must be expired): {scores:?}"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn following_a_non_prefill_tally_propagates_prefill_tracking_to_leader() {
    let leader = Arc::new(DispatchCredit::new(SentSettings::default()));
    assert!(!leader.tracks_prefill());
    let follower = Arc::new(DispatchCredit::new(SentSettings::default()));
    let ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&follower));
    assert!(follower.tracks_prefill());
    follower.follow(&leader);
    assert!(
        leader.tracks_prefill(),
        "following a non-prefill tally from least-load must enable prefill tracking on the leader"
    );

    let mut pool = [candidate(0, 3), candidate(1, 3)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load_sampled_at_micros = 1_010_000;
        row.load = Some(report(3, 0));
    }
    let lease = Lease {
        issued_micros: 1_000_000,
        tokens: 4_096,
        ..Lease::default()
    };
    // Dispatches recorded on the installed leader must now book prefill windows visible to `ll`.
    leader.dispatched(&lease, &target_of(&pool[0]), Side::Single, 0, || true);
    let mut scores = [0.0f32; 2];
    ll.score(
        &RequestFacts {
            now_micros: 1_015_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "prefill booked on followed leader must steer least-load away from worker 0: {scores:?}"
    );
}

#[test]
fn provisional_prefill_steers_before_dispatch_and_retires_per_lease() {
    let sent = Arc::new(DispatchCredit::new(SentSettings::default()));
    let ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&sent));
    let mut pool = [candidate(0, 3), candidate(1, 4)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load_sampled_at_micros = 1_010_000;
    }
    pool[0].load = Some(report(3, 0));
    pool[1].load = Some(report(4, 0));

    let rank = (pool[0].id, 0);
    // Two concurrent issued leases reserve provisional prefill on rank 0.
    sent.reserve_prefill(rank, 101, 1_000_000, 1_024, 0, || true);
    sent.reserve_prefill(rank, 102, 1_005_000, 1_024, 0, || true);
    let mut scores = [0.0f32; 2];
    let now = RequestFacts {
        now_micros: 1_015_000,
        ..RequestFacts::default()
    };
    ll.score(&now, &pool, &kept(2), &mut scores);
    assert!(
        scores[1] > scores[0],
        "provisional reservation must steer away before dispatch arrives: {scores:?}"
    );

    // Reloading to a shorter sent_ttl_ms=17 must cap copied provisional windows
    // (latest start 1_005_000 + 17_000 = 1_022_000). Use equal-load workers so
    // an un-recomputed 140 ms window would still penalize worker 0 at +25 ms.
    let mut equal_pool = [candidate(0, 3), candidate(1, 3)];
    for row in &mut equal_pool {
        row.role = Role::Single;
        row.load_sampled_at_micros = 1_010_000;
        row.load = Some(report(3, 0));
    }
    let short_dst = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(17),
        ..SentSettings::default()
    }));
    let short_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&short_dst));
    short_dst.copy_fullest(&[Arc::clone(&sent)]);
    short_ll.score(
        &RequestFacts {
            now_micros: 1_015_000,
            ..RequestFacts::default()
        },
        &equal_pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "copied provisional reservation under sent_ttl_ms=17 must still be active at 1_015_000: {scores:?}"
    );
    short_ll.score(
        &RequestFacts {
            now_micros: 1_030_000,
            ..RequestFacts::default()
        },
        &equal_pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        (scores[0] - scores[1]).abs() < 1e-6,
        "shorter sent_ttl_ms reload must expire copied provisional reservations at 1_030_000 (expected tie): {scores:?}"
    );

    // Retiring lease 101 (e.g., abandoned or redirected) leaves lease 102 active.
    sent.retire_prefill(rank, 101);
    ll.score(&now, &pool, &kept(2), &mut scores);
    assert!(
        scores[1] > scores[0],
        "retiring lease 101 must keep concurrent lease 102's provisional prefill active: {scores:?}"
    );

    // Retiring lease 102 drops provisional prefill back to zero, restoring lighter worker 0.
    sent.retire_prefill(rank, 102);
    ll.score(&now, &pool, &kept(2), &mut scores);
    assert!(
        scores[0] > scores[1],
        "retiring final provisional lease must clear phantom prefill penalty: {scores:?}"
    );
}

#[test]
fn frontier_preserves_nine_descending_prompts_across_report_release_and_reload() {
    let settings = SentSettings {
        ttl_ms: Some(200),
        ..SentSettings::default()
    };
    let src = Arc::new(DispatchCredit::new(settings));
    let src_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&src));
    let mut pool = [candidate(0, 3), candidate(1, 3)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load = Some(report(3, 0));
    }
    // Dispatch 9 prompts on worker 0 every 10 ms, decreasing from 49,152 to
    // 16,384 tokens in 4,096-token steps (all 9 pairs are Pareto non-dominated).
    // Under 200 ms TTL, send #8 (index 7: start=+70ms, 20,480 tokens -> raw_dur=200ms)
    // caps to +70+200 = +270ms, while send #9 (index 8: start=+80ms, 16,384 tokens ->
    // raw_dur=180ms) ends at +80+180 = +260ms.
    for i in 0..9u64 {
        let tokens = (49_152 - i * 4_096) as u32;
        let lease = Lease {
            issued_micros: 1_000_000 + i * 10_000,
            tokens,
            ..Lease::default()
        };
        src.dispatched(&lease, &target_of(&pool[0]), Side::Single, 0, || true);
    }
    // Load report at +90 ms releases all 9 dispatches from the lanes into the
    // retained prefill frontier.
    for row in &mut pool {
        row.load_sampled_at_micros = 1_090_000;
    }
    let mut scores = [0.0f32; 2];
    src_ll.score(
        &RequestFacts {
            now_micros: 1_095_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    // Reload with the same 200 ms TTL: send #8 must NOT have been evicted, so
    // worker 0 must still carry an active prefill window at +265 ms (past +260 ms
    // from send #9 and before +270 ms from send #8).
    let dst = Arc::new(DispatchCredit::new(settings));
    let dst_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&dst));
    dst.copy_fullest(&[src]);
    dst_ll.score(
        &RequestFacts {
            now_micros: 1_265_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "reload after report release must preserve send #8 (+270ms deadline), not evict it to +260ms: {scores:?}"
    );
}

#[test]
fn repeated_copy_fullest_does_not_revive_retired_provisional_reservation() {
    let src = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(500),
        ..SentSettings::default()
    }));
    let _src_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&src));
    let mut pool = [candidate(0, 3), candidate(1, 3), candidate(2, 3)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load_sampled_at_micros = 1_010_000;
        row.load = Some(report(3, 0));
    }
    let rank_a = (pool[0].id, 0);
    let rank_b = (pool[1].id, 0);
    src.reserve_prefill(rank_a, 1, 1_000_000, 8_192, 0, || true);
    src.reserve_prefill(rank_b, 2, 1_000_000, 8_192, 0, || true);

    let dst = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(250),
        ..SentSettings::default()
    }));
    let dst_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&dst));
    // First copy brings both A and B into dst.
    dst.copy_fullest(&[Arc::clone(&src)]);
    // A's reservation retires while B remains active.
    src.retire_prefill(rank_a, 1);
    // Second copy (`succeed_again` under load limits) must NOT revive A's
    // abandoned reservation from the first copy's destination map.
    dst.copy_fullest(&[src]);
    let mut scores = [0.0f32; 3];
    dst_ll.score(
        &RequestFacts {
            now_micros: 1_015_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(3),
        &mut scores,
    );
    assert!(
        (scores[0] - scores[2]).abs() < 1e-6,
        "repeated copy_fullest must not revive rank A's retired provisional reservation: {scores:?}"
    );
    assert!(
        scores[0] > scores[1],
        "rank B's still-active reservation must remain penalized: {scores:?}"
    );
}

#[test]
fn reload_preserves_mildly_skewed_controller_prefill_deadline_anchor() {
    // 17 ms TTL, 1,024-token dispatch received at +5 ms (prefill anchor) but
    // stamped at +15 ms (dispatched_at): TTL caps the window to +5 + 17 = +22 ms.
    // Reloading (e.g. changing only `report_delay_ms`) must keep the +22 ms
    // deadline rather than shifting the anchor to +15 ms (+32 ms).
    let src_settings = SentSettings {
        ttl_ms: Some(17),
        report_delay_ms: Some(0),
        ..SentSettings::default()
    };
    let dst_settings = SentSettings {
        ttl_ms: Some(17),
        report_delay_ms: Some(4),
        ..SentSettings::default()
    };
    let src = Arc::new(DispatchCredit::new(src_settings));
    let _src_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&src));
    let mut pool = [candidate(0, 3), candidate(1, 3)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load = Some(report(3, 0));
        // Sampled at +19.5 ms: after subtracting dst's 4 ms `report_delay_ms`
        // (+15.5 ms > +15 ms), the dispatch's regular token credit is released
        // and only its active prefill window separates worker 0 from worker 1.
        row.load_sampled_at_micros = 1_019_500;
    }
    let lease = Lease {
        issued_micros: 1_000_000,
        tokens: 1_024,
        ..Lease::default()
    };
    // `since_decision_micros = 15_000` stamps `at_micros = +15 ms`, while
    // `prefill_ceiling = 1_005_000` clamps `prefill_at` to receipt at `+5 ms`.
    src.dispatched_whole(
        &lease,
        &target_of(&pool[0]),
        Side::Single,
        15_000,
        || true,
        1,
        1_005_000,
    );

    let dst = Arc::new(DispatchCredit::new(dst_settings));
    let dst_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&dst));
    dst.copy_fullest(&[src]);
    let mut scores = [0.0f32; 2];

    // At +20 ms (before +22 ms), worker 0 is still inside its prefill window.
    dst_ll.score(
        &RequestFacts {
            now_micros: 1_020_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "worker 0 must still be penalized at +20ms before +22ms deadline: {scores:?}"
    );

    // At +25 ms (past +22 ms, before erroneous +32 ms), worker 0's prefill
    // window must have expired cleanly.
    dst_ll.score(
        &RequestFacts {
            now_micros: 1_025_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        (scores[0] - scores[1]).abs() < 1e-6,
        "reload must not extend mildly skewed deadline past +22ms to +32ms: {scores:?}"
    );
}

#[test]
fn release_of_8192_descending_prompts_runs_linearly_and_preserves_frontier() {
    let settings = SentSettings {
        ttl_ms: Some(2_000),
        ..SentSettings::default()
    };
    let src = Arc::new(DispatchCredit::new(settings));
    let src_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&src));
    let mut pool = [candidate(0, 3), candidate(1, 3)];
    for row in &mut pool {
        row.role = Role::Single;
        row.load = Some(report(3, 0));
    }
    // 8,192 uncached sends spaced 100 µs apart, starting at 262,144 tokens and
    // decreasing by 24 tokens per send so every window survives a +820 ms report.
    for i in 0..8_192u64 {
        let tokens = (262_144 - i * 24) as u32;
        let lease = Lease {
            issued_micros: 1_000_000 + i * 100,
            tokens,
            ..Lease::default()
        };
        src.dispatched(&lease, &target_of(&pool[0]), Side::Single, 0, || true);
    }
    for row in &mut pool {
        row.load_sampled_at_micros = 1_820_000;
    }
    use std::time::{Duration, Instant};

    let started = Instant::now();
    let mut scores = [0.0f32; 2];
    src_ll.score(
        &RequestFacts {
            now_micros: 1_825_000,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "releasing 8,192 surviving descending windows must stay linear (took {elapsed:?})"
    );
    assert!(
        scores[1] > scores[0],
        "surviving frontier must keep worker 0 penalized after report release: {scores:?}"
    );
    // Ordinary send credit was fully released by the +820 ms report.
    let credited = src.read(
        &RequestFacts {
            now_micros: 1_825_000,
            ..RequestFacts::default()
        },
        &pool[0],
    );
    assert_eq!(
        credited.requests, 0,
        "ordinary send credit must be released through +820 ms: {credited:?}"
    );
    assert_eq!(
        credited.tokens, 0,
        "ordinary token credit must be released through +820 ms: {credited:?}"
    );

    // Reloading into a 900 ms TTL tally must recompute the deadline from the
    // retained frontier alone: send index 4,096 (start 1,409,600 µs, 163,840
    // tokens, raw_dur 900,000 µs) sets the exact unique maximum at 2,309,600 µs.
    let dst = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(900),
        ..SentSettings::default()
    }));
    let dst_ll = LeastLoad::of_profile(0.0, 1024, 2000.0, Arc::clone(&dst));
    dst.copy_fullest(&[src]);
    dst_ll.score(
        &RequestFacts {
            now_micros: 2_309_599,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        scores[1] > scores[0],
        "reloaded 900 ms TTL frontier must still penalize worker 0 at 2,309,599 µs: {scores:?}"
    );
    dst_ll.score(
        &RequestFacts {
            now_micros: 2_309_600,
            ..RequestFacts::default()
        },
        &pool,
        &kept(2),
        &mut scores,
    );
    assert!(
        (scores[0] - scores[1]).abs() < 1e-6,
        "reloaded 900 ms TTL frontier must clear worker 0 exactly at 2,309,600 µs: {scores:?}"
    );
}
