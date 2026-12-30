use super::*;

#[test]
fn a_draw_of_two_reads_no_report_but_the_two_it_draws() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(64);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    for seed in 1..=32 {
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let mut facts = RequestFacts { seed, ..single() };
        let cx = Constraints::default();
        let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
        assert_eq!(pool.conversions(), 0, "draw {seed} read all 64 reports");
    }
}

#[test]
fn draw_of_two_never_converts_across_fresh_publications_and_sees_new_loads() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let workers = fleet(32);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    for round in 0..3_usize {
        let heavy = round * 10;
        let queued: Vec<i32> = (0..32)
            .map(|at| if at == heavy { 90_000 } else { 0 })
            .collect();
        let (loads, _) = reports(&queued, Duration::from_millis(5));
        for seed in 1..=96_u64 {
            let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
            let mut facts = RequestFacts {
                seed: (round as u64) * 1_000 + seed,
                ..single()
            };
            let cx = Constraints::default();
            let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
            let pick = decision.pick().expect("a pick");
            assert_eq!(pick.targets.len(), 2);
            assert_ne!(
                picked(&decision).0 as usize,
                heavy,
                "round {round} seed {seed} picked heavy worker {heavy}"
            );
            assert_eq!(pool.conversions(), 0, "round {round} seed {seed}");
        }
        assert!(held(&pool).is_none());
    }
}

#[test]
fn full_pool_scorers_still_convert_once_per_snapshot_and_pick_accurately() {
    let least_cost: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "default": {
                    "filter": ["healthy", "not-overloaded"],
                    "score": [{"least-cost": {"terms": {"load.waiting_uncached_tokens": 1}, "unreported": "missing-as-zero"}}],
                    "pick": "best"
                }
            }
        }"#,
    )
    .expect("valid least-cost spec");
    for (name, spec) in [
        ("least_load", applied("least_load")),
        ("least_cost", applied_of(least_cost)),
    ] {
        let clock = DecisionClock::new();
        let workers = fleet(16);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let mut at = Instant::now();
        for (snapshot, best) in [(1_u64, 3_usize), (2, 11)] {
            at += Duration::from_millis(1);
            let queued: Vec<i32> = (0..16).map(|i| if i == best { 0 } else { 500 }).collect();
            let (loads, _) = reports(&queued, Duration::from_millis(5));
            for seed in 1..=8_u64 {
                let live = Live::at(spec.engine(), &clock, at, Some(&loads), None);
                let mut facts = RequestFacts { seed, ..single() };
                let cx = Constraints::default();
                let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
                assert_eq!(picked(&decision).0 as usize, best, "{name} snap {snapshot}");
                assert_eq!(pool.conversions(), snapshot, "{name} snap {snapshot}");
            }
        }
    }
}

#[test]
fn ordinary_draws_read_only_drawn_workers_from_snapshot_without_caching_or_converting() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::counting_url_reads;

    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let url_reads = Arc::new(AtomicUsize::new(0));
    let workers: Vec<Arc<dyn Worker>> = fleet(64)
        .into_iter()
        .map(|w| counting_url_reads(w, Arc::clone(&url_reads)))
        .collect();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..64).map(|at| at * 10).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(25));
    let cx = Constraints::default();
    for seed in 1..=64_u64 {
        url_reads.store(0, Ordering::Relaxed);
        let live = Live::of_front(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let mut facts = RequestFacts { seed, ..single() };
        let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(decision.pick().expect("a pick").targets.len(), 2);
        assert!(decision.trace().drew_first(), "seed {seed}");
        assert_eq!(pool.conversions(), 0, "seed {seed}: draws never convert");
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            2,
            "seed {seed}: each draw must read its two drawn workers directly from LoadSnapshot"
        );
    }
    let now = Instant::now();
    let stamped = Live::at(spec.engine(), &clock, now, Some(&loads), None);
    let singly = Singly::new(&pool, &workers, &stamped);
    let mut row = Candidate::default();
    singly.write(&pool.fixed()[0], &mut row);
    let age = row.load.map(|load| load.report_age_ms);
    assert!(
        age.is_some_and(|age| age >= 20),
        "unconverted drawn row keeps report_age_ms stamp when stamping is enabled: {age:?}"
    );
    let front = Live::of_front(spec.engine(), &clock, now, Some(&loads), None);
    let singly = Singly::new(&pool, &workers, &front);
    let mut front_row = Candidate::default();
    singly.write(&pool.fixed()[0], &mut front_row);
    assert_eq!(front_row.load.map(|load| load.report_age_ms), Some(0));
    assert_eq!(
        front_row.load_sampled_at_micros, row.load_sampled_at_micros,
        "stock-stage drawn row still carries the sample instant"
    );
}

#[test]
fn repeated_exhausted_draw_fallbacks_convert_once_and_reuse_reported_rows() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::test_support::counting_url_reads;

    const POOL_SIZE: usize = 1_024;
    const READY_AT: usize = 777;

    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let url_reads = Arc::new(AtomicUsize::new(0));
    let workers: Vec<Arc<dyn Worker>> = fleet(POOL_SIZE)
        .into_iter()
        .enumerate()
        .map(|(at, w)| {
            if at != READY_AT {
                w.set_status(WorkerStatus::NotReady);
            }
            counting_url_reads(w, Arc::clone(&url_reads))
        })
        .collect();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let queued: Vec<i32> = (0..POOL_SIZE).map(|at| (at % 64) as i32 * 10).collect();
    let (loads, _) = reports(&queued, Duration::from_millis(5));
    let cx = Constraints::default();

    url_reads.store(0, Ordering::Relaxed);
    let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let mut facts = RequestFacts {
        seed: 1,
        ..single()
    };
    let first = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
    assert_eq!(picked(&first).0 as usize, READY_AT);
    assert!(!first.trace().drew_first(), "fallback 1 must widen");
    let first_reads = url_reads.load(Ordering::Relaxed);

    for seed in 2..=10_u64 {
        url_reads.store(0, Ordering::Relaxed);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let mut facts = RequestFacts { seed, ..single() };
        let got = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(picked(&got).0 as usize, READY_AT, "seed {seed}");
        assert!(!got.trace().drew_first(), "seed {seed}");
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            0,
            "seed {seed}: repeated fallback under unchanged snapshot must not repeat keyed lookups"
        );
        assert_eq!(pool.conversions(), 1, "seed {seed}: converted once");
    }
    assert!(
        (POOL_SIZE..=POOL_SIZE + 32).contains(&first_reads),
        "fallback 1 should read drawn candidates plus one conversion, got {first_reads}"
    );

    const NEXT_READY_AT: usize = 222;
    for (ready_at, seeds) in [(READY_AT, 27..=30_u64), (NEXT_READY_AT, 31..=35_u64)] {
        if ready_at != READY_AT {
            workers[READY_AT].set_status(WorkerStatus::NotReady);
            workers[ready_at].set_status(WorkerStatus::Ready);
        }
        for seed in seeds {
            url_reads.store(0, Ordering::Relaxed);
            let live = Live::of_front(spec.engine(), &clock, Instant::now(), Some(&loads), None);
            let mut facts = RequestFacts { seed, ..single() };
            let got = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
            assert_eq!(picked(&got).0 as usize, ready_at, "front seed {seed}");
            assert!(!got.trace().drew_first(), "front seed {seed}");
            assert_eq!(
                url_reads.load(Ordering::Relaxed),
                0,
                "front seed {seed}: unstamped fallback under unchanged snapshot must reuse held rows"
            );
            assert_eq!(pool.conversions(), 1, "front seed {seed}: converted once");
        }
    }

    for worker in &workers {
        worker.set_status(WorkerStatus::Ready);
    }
    let (loads2, _) = reports(&queued, Duration::from_millis(5));
    for seed in 11..=26_u64 {
        url_reads.store(0, Ordering::Relaxed);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads2), None);
        let mut facts = RequestFacts { seed, ..single() };
        let got = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        assert_eq!(got.pick().expect("a pick").targets.len(), 2);
        assert!(got.trace().drew_first(), "recovered seed {seed}");
        assert_eq!(
            pool.conversions(),
            1,
            "recovered seed {seed}: ordinary draws under new snapshot must not convert"
        );
        assert_eq!(
            url_reads.load(Ordering::Relaxed),
            2,
            "recovered seed {seed}: ordinary draw reads only its two drawn workers"
        );
    }
}

#[tokio::test]
async fn every_writer_of_a_row_hands_on_the_lead_of_a_lone_ranks_estimate() {
    use smg_worker::{
        common_proto::EngineLoad,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
    };

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let workers = fleet(2);
    let received = Instant::now();
    for (worker, ranks) in workers.iter().zip([0b1, 0b11]) {
        registry.register(Arc::clone(worker)).expect("register");
        let record = EngineLoad {
            waiting_uncached_tokens: Some(4_000),
            dp_rank_count: Some(0),
            dp_rank_mask: Some(ranks),
            ..EngineLoad::default()
        };
        monitor.apply_pushed_load(worker, 0, &record, received);
    }
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();

    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let pool = pool_records(&workers, &spec, &clock);
    let live = Live::of_front(spec.engine(), &clock, Instant::now(), Some(&loads), None);
    let singly = Singly::standing(&pool, &workers, &live);
    let (table, origin) = (loads.scored_rows(), clock.origin_packed);
    let (pairs, _) = singly.fast_pair_parts::<false>().expect("a list to pair");
    let lead_by = |write: &dyn Fn(&mut Candidate)| {
        let mut row = Candidate::default();
        write(&mut row);
        row.load.expect("a report").lone_estimate_lead_ms
    };
    // The second worker's servicer has another rank.
    for (fixed, lead) in pool.fixed().iter().zip([20, 0]) {
        let read = || pool.read(&workers, &live, fixed.position).expect("a row");
        let leads = [
            lead_by(&|row| singly.write(fixed, row)),
            lead_by(&|row| *row = read()),
            lead_by(&|row| {
                singly.write_fast_regular::<false, false, false>(table, origin, fixed, row);
            }),
            lead_by(&|row| singly.write_fast_pair::<false>(pairs, origin, fixed, row)),
            lead_by(&|row| singly.write_fast_pair::<true>(pairs, origin, fixed, row)),
        ];
        assert_eq!(leads, [lead; 5]);
    }
    let mut rows = Vec::new();
    let (rows, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(pool.conversions(), 1);
    let converted = [0, 1].map(|at: usize| rows[at].load.map(|load| load.lone_estimate_lead_ms));
    assert_eq!(converted, [Some(20), Some(0)]);
}

/// One report a worker, sampled `now`, with the tokens it queues and, if it states them, its unread
/// prompts.
fn stating(
    workers: &[Arc<dyn Worker>],
    stated: &[Option<(i32, Option<u32>)>],
    now: Instant,
) -> Arc<LoadSnapshot> {
    let report = |(at, stated): (usize, &Option<(i32, Option<u32>)>)| {
        let (queued, unread) = (*stated)?;
        let state = workers[at].runtime_state().expect("a runtime");
        state.state_unread(7, unread.map(u64::from));
        let mut report = one_rank_load(queued, 0.1, 1_000.0);
        report.sampled_at = Some(now);
        Some((url(at), report))
    };
    let loads = stated.iter().enumerate().filter_map(report).collect();
    LoadSnapshot::from_loads_for_test(loads)
}

const READS: Option<(i32, Option<u32>)> = Some((0, Some(20_000)));
const FREE: Option<(i32, Option<u32>)> = Some((100, Some(0)));
const SILENT: Option<(i32, Option<u32>)> = Some((300, None));

#[test]
fn unrelated_silent_pool_keeps_zero_unread_summary_while_another_pool_states_counts() {
    let (spec, clock) = (applied("least_load"), DecisionClock::new());
    let (stating_workers, silent_workers) = (fleet(2), fleet(2));
    let now = Instant::now();
    let _loads = stating(&stating_workers, &[READS, FREE], now);
    let stating_pool = pool_records(&stating_workers, &spec, &clock);
    let silent_pool = pool_records(&silent_workers, &spec, &clock);
    assert!(stating_pool.has_unread());
    assert!(!silent_pool.has_unread());
    assert_eq!(
        stating_pool.summary.as_ref().unwrap().unread_count(),
        Some(2)
    );
    assert_eq!(
        silent_pool.summary.as_ref().unwrap().unread_count(),
        Some(0)
    );
    // Clearing one stream makes the pool mixed; clearing both returns it to silent (0).
    stating_workers[0]
        .runtime_state()
        .unwrap()
        .forget_unread_of(7);
    assert!(stating_pool.has_unread());
    assert_eq!(
        stating_pool.summary.as_ref().unwrap().unread_count(),
        Some(1)
    );
    stating_workers[1]
        .runtime_state()
        .unwrap()
        .forget_unread_of(7);
    assert!(!stating_pool.has_unread());
    assert_eq!(
        stating_pool.summary.as_ref().unwrap().unread_count(),
        Some(0)
    );
}

#[test]
fn aged_sample_preserves_fresh_unread_prompt_count() {
    let (spec, clock) = (applied("least_load"), DecisionClock::new());
    let (workers, now) = (fleet(1), Instant::now());
    let sampled = now.checked_sub(Duration::from_secs(2)).unwrap_or(now);
    let loads = stating(&workers, &[READS], sampled);
    let pool = pool_records(&workers, &spec, &clock);
    let live = Live::of_front(spec.engine(), &clock, now, Some(&loads), None);
    let mut rows = Vec::new();
    let (rows, _) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        rows[0].load.expect("a report").unread_prompt_tokens(),
        Some(20_000)
    );
}

#[test]
fn an_ended_stream_leaves_no_stale_unread_count_on_replayed_standing_or_constrained_held_writes() {
    let (spec, clock) = (applied("power_of_two"), DecisionClock::new());
    let (workers, now) = (fleet(3), Instant::now());
    let loads = stating(&workers, &[READS, FREE, SILENT], now);
    let pool = pool_records(&workers, &spec, &clock);
    let live = Live::of_front(spec.engine(), &clock, now, Some(&loads), None);

    // Whole write caches rows with unread: None in conversion and stamps live unread onto buffers.
    let mut rows = Vec::new();
    let mut stands = Standing::default();
    let (written, _) = pool.write_over::<true, false>(&workers, &live, &mut rows, &mut stands);
    assert_eq!(pool.conversions(), 1);
    assert_eq!(
        written[0].load.unwrap().unread_prompt_tokens(),
        Some(20_000)
    );
    assert_eq!(written[1].load.unwrap().unread_prompt_tokens(), Some(0));
    assert_eq!(written[2].load.unwrap().unread_prompt_tokens(), None);

    // Make worker 2 unavailable so `counted()` returns None, forcing write_held's fallback branch.
    workers[2].set_status(WorkerStatus::NotReady);
    assert!(pool.counted().is_none());
    workers[0].runtime_state().unwrap().forget_unread_of(7);
    let (held, _) = pool.write_held(&workers, &live, &mut rows, &mut stands, &[0, 1]);
    assert_eq!(held[0].load.unwrap().unread_prompt_tokens(), None);
    assert_eq!(held[1].load.unwrap().unread_prompt_tokens(), Some(0));
    assert_eq!(pool.conversions(), 1);

    // Clear the last stating worker on the same snapshot: Standing::unread flips and clears buffer.
    workers[1].runtime_state().unwrap().forget_unread_of(7);
    assert!(!pool.has_unread());
    let (held, _) = pool.write_held(&workers, &live, &mut rows, &mut stands, &[0, 1]);
    assert!(held
        .iter()
        .all(|r| r.load.unwrap().unread_prompt_tokens().is_none()));
    assert_eq!(pool.conversions(), 1);
}

#[test]
fn singly_and_fallback_write_stamp_unread_without_conversion() {
    let (spec, clock) = (applied("least_load"), DecisionClock::new());
    let (workers, now) = (fleet(2), Instant::now());
    let loads = stating(&workers, &[READS, FREE], now);
    let pool = pool_records(&workers, &spec, &clock);
    let live = Live::of_front(spec.engine(), &clock, now, Some(&loads), None);

    // Hold conversion lock to exercise write_over's fallback branch (`None`).
    let _claim = pool.converting.try_lock().expect("claim is free");
    let mut rows = Vec::new();
    let mut stands = Standing::default();
    let (written, _) = pool.write_over::<true, false>(&workers, &live, &mut rows, &mut stands);
    assert_eq!(pool.conversions(), 0);
    assert_eq!(
        written[0].load.unwrap().unread_prompt_tokens(),
        Some(20_000)
    );
    assert_eq!(written[1].load.unwrap().unread_prompt_tokens(), Some(0));

    // Singly draw path also reads live unread.
    let singly = Singly::new(&pool, &workers, &live);
    let mut row = pool.fixed[0];
    singly.write_as::<false>(&pool.fixed[0], &mut row);
    assert_eq!(row.load.unwrap().unread_prompt_tokens(), Some(20_000));
}
