//! `Update::Refresh` restates only due workers and latches only touched rooms.

use std::{
    cell::Cell,
    collections::BTreeSet,
    io::Write as _,
    sync::{
        atomic::{
            AtomicU8,
            Ordering::{Relaxed, SeqCst},
        },
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::{
        panicking_reads, ready_worker, WorkerMonitor, WorkerRegistry, PANIC_ROUTING_STATE,
    },
    worker::WorkerStatus,
};

use super::{
    expiring_queued_rule, load_limit, worker_id, Admitted, DecisionClock, Hold, IncrementalSink,
    LoadLimitRule, LoadLimits, QueuedSample, Role, SignalSample, WorkerId, WorkerVerdict,
    COUNT_ONLY, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    load::signals::SignalColumn,
    stages::cost_terms::CostTerm,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

thread_local! {
    static STEP_UPDATES: Cell<usize> = const { Cell::new(0) };
}

pub(in crate::engine::framework::admission) fn count_step_update() {
    STEP_UPDATES.with(|count| count.set(count.get() + 1));
}

fn step_updates(f: impl FnOnce()) -> usize {
    STEP_UPDATES.with(|count| count.set(0));
    f();
    STEP_UPDATES.with(Cell::get)
}

fn restate_count(admitted: &Admitted, limits: &Arc<LoadLimits>, id: WorkerId) -> u32 {
    admitted
        .member_of(limits, 0, (id, 0))
        .expect("worker listed")
        .load
        .restating
        .load(Relaxed)
}

fn assert_live_deadlines_exact(admitted: &Admitted, phase: &str) {
    let kept = admitted.kept.lock();
    let expected: BTreeSet<(u64, (WorkerId, u16))> = kept
        .workers
        .iter()
        .filter(|(_, h)| h.valid_through != u64::MAX)
        .map(|(&k, h)| (h.valid_through, k))
        .collect();
    assert_eq!(
        kept.live_deadlines, expected,
        "live_deadlines drifted from workers at {phase}"
    );
    let expected_min = expected.first().map_or(u64::MAX, |&(at, _)| at);
    assert_eq!(
        admitted.valid_through.load(Relaxed),
        expected_min,
        "published valid_through drifted from min(live_deadlines) at {phase}"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn refresh_restates_only_due_workers_and_latches_only_touched_rooms() {
    const FRESH_A: usize = 64;
    const FRESH_C: usize = 16;
    let registry = Arc::new(WorkerRegistry::new());
    let make = |prefix: &str, model: &str, n: usize| -> Vec<Arc<dyn Worker>> {
        (0..n)
            .map(|at| {
                let w = ready_worker(&format!("http://{prefix}-{at}:8000"), model);
                assert!(registry.register(Arc::clone(&w)).is_some());
                w
            })
            .collect()
    };
    let workers_a = make("ref-a", MODEL, FRESH_A);
    let worker_b = ready_worker("http://ref-b-0:8000", "model-b");
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let workers_c = make("ref-c", "model-c", FRESH_C);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(3);
    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    admitted.name_signals(std::slice::from_ref(&held));
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        let rule = LoadLimitRule {
            signals: [(held.clone(), 1.0)].into_iter().collect(),
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        admitted.admit(name, (i32::MIN, -1), vec![rule], enforce, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let t_fresh = t0 + Duration::from_secs(5);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t0);
    for w in workers_a.iter().chain(&workers_c) {
        monitor.apply_pushed_load(w, 0, &QueuedSample(1), t_fresh);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let list_a: Arc<[Arc<dyn Worker>]> = workers_a.into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    let id_b = worker_id(&*worker_b);
    let list_c: Arc<[Arc<dyn Worker>]> = workers_c.into();
    let ids_c: Vec<_> = list_c.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(
        &lim_a,
        0,
        (&list_a, &*ids_a, None),
        Some(&s0),
        &clock,
        t_fresh,
    );
    admitted.staffed(
        &lim_b,
        0,
        (&list_b, &[id_b], None),
        Some(&s0),
        &clock,
        t_fresh,
    );
    admitted.staffed(
        &lim_c,
        0,
        (&list_c, &*ids_c, None),
        Some(&s0),
        &clock,
        t_fresh,
    );
    assert!(lim_a.open() && lim_b.open() && lim_c.open());

    let before_a: Vec<u32> = ids_a
        .iter()
        .map(|&id| restate_count(&admitted, &lim_a, id))
        .collect();
    let before_c: Vec<u32> = ids_c
        .iter()
        .map(|&id| restate_count(&admitted, &lim_c, id))
        .collect();
    let latch_a_before = lim_a.latch.load(Relaxed);
    let latch_b_before = lim_b.latch.load(Relaxed);
    let latch_c_before = lim_c.latch.load(Relaxed);

    let t_due = t0 + MAX_AGE + Duration::from_millis(10);
    let visited = step_updates(|| {
        let (reopened, faults) = admitted.refresh(&clock, t_due);
        assert_eq!((reopened, faults), (false, 0));
    });

    assert_eq!(
        visited, 1,
        "refresh must visit only the 1 due worker, not the fresh fleet"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(true),
        "due worker must expire on refresh"
    );
    assert!(!lim_b.open(), "touched room latch must close on expiry");
    assert_ne!(
        lim_b.latch.load(Relaxed),
        latch_b_before,
        "touched room latch revision must advance"
    );
    assert_eq!(
        lim_a.latch.load(Relaxed),
        latch_a_before,
        "untouched room adm-a must not be latched on refresh"
    );
    assert_eq!(
        lim_c.latch.load(Relaxed),
        latch_c_before,
        "untouched room adm-c must not be latched on refresh"
    );
    let restated_a = ids_a
        .iter()
        .zip(&before_a)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_a, id) != prev)
        .count();
    let restated_c = ids_c
        .iter()
        .zip(&before_c)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_c, id) != prev)
        .count();
    assert_eq!(restated_a + restated_c, 0);
    assert!(admitted.valid_through.load(Relaxed) > clock.micros(t_due));
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t_fresh + MAX_AGE));
    drop((list_a, list_b, list_c));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn refresh_after_earliest_deadline_is_retired_or_extended_does_no_needless_work() {
    let registry = Arc::new(WorkerRegistry::new());
    let wa = ready_worker("http://ext-a:8000", MODEL);
    let wb = ready_worker("http://ext-b:8000", "model-b");
    let wc = ready_worker("http://ext-c:8000", "model-c");
    for w in [&wa, &wb, &wc] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        let rule = expiring_queued_rule(&mut admitted, 5.0);
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let tb = t0 + Duration::from_secs(2);
    let tc = t0 + Duration::from_secs(4);
    monitor.apply_pushed_load(&wa, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), tb);
    monitor.apply_pushed_load(&wc, 0, &QueuedSample(1), tc);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let (id_a, id_b, id_c) = (worker_id(&*wa), worker_id(&*wb), worker_id(&*wc));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wc)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, tc);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, tc);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_c], None), Some(&s0), &clock, tc);
    admitted.reported(&s0, &clock, tc);

    // Extend A's earliest deadline via incremental publication; refresh at A's old deadline is a no-op.
    let ta2 = t0 + Duration::from_secs(6);
    monitor.apply_pushed_load(&wa, 0, &QueuedSample(1), ta2);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, ta2);
    let visits_ext = step_updates(|| {
        admitted.refresh(&clock, t0 + MAX_AGE + Duration::from_millis(10));
    });
    assert_eq!(visits_ext, 0, "extending A must advance valid_through to B");

    // Retire B via join; refresh at B's old deadline is a no-op.
    drop(list_b);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_b, 0, (&empty, &[], None), None, &clock, ta2);
    let visits_ret = step_updates(|| {
        admitted.refresh(&clock, tb + MAX_AGE + Duration::from_millis(10));
    });
    assert_eq!(visits_ret, 0, "retiring B must advance valid_through to C");

    // Expire C: visits only C, latches only C's room, advances valid_through to A's ta2 + MAX_AGE.
    let latch_a_before = lim_a.latch.load(Relaxed);
    let latch_c_before = lim_c.latch.load(Relaxed);
    let t_due_c = tc + MAX_AGE + Duration::from_millis(10);
    let visits_c = step_updates(|| {
        admitted.refresh(&clock, t_due_c);
    });
    assert_eq!(visits_c, 1, "refresh at C's deadline must visit only C");
    assert_eq!(
        lim_a.latch.load(Relaxed),
        latch_a_before,
        "refresh expiring C must not latch A's room"
    );
    assert_ne!(lim_c.latch.load(Relaxed), latch_c_before);
    assert!(admitted.valid_through.load(Relaxed) > clock.micros(t_due_c));
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(ta2 + MAX_AGE));
    drop((list_a, list_c));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn refresh_latches_all_rooms_of_a_shared_due_worker_and_skips_unrelated_rooms() {
    let registry = Arc::new(WorkerRegistry::new());
    let shared = ready_worker("http://ref-shared:8000", MODEL);
    let other = ready_worker("http://ref-other:8000", "model-c");
    assert!(registry.register(Arc::clone(&shared)).is_some());
    assert!(registry.register(Arc::clone(&other)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(3);
    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    admitted.name_signals(std::slice::from_ref(&held));
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        let rule = LoadLimitRule {
            signals: [(held.clone(), 1.0)].into_iter().collect(),
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        admitted.admit(name, (i32::MIN, -1), vec![rule], enforce, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let t_fresh = t0 + Duration::from_secs(5);
    monitor.apply_pushed_load(&shared, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t_fresh);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let (id_s, id_o) = (worker_id(&*shared), worker_id(&*other));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(
        &lim_a,
        0,
        (&list_a, &[id_s], None),
        Some(&s0),
        &clock,
        t_fresh,
    );
    admitted.staffed(
        &lim_b,
        0,
        (&list_b, &[id_s], None),
        Some(&s0),
        &clock,
        t_fresh,
    );
    admitted.staffed(
        &lim_c,
        0,
        (&list_c, &[id_o], None),
        Some(&s0),
        &clock,
        t_fresh,
    );
    assert!(lim_a.open() && lim_b.open() && lim_c.open());

    let latch_c_before = lim_c.latch.load(Relaxed);
    let t_due = t0 + MAX_AGE + Duration::from_millis(10);
    let visited = step_updates(|| {
        admitted.refresh(&clock, t_due);
    });

    assert_eq!(visited, 1, "refresh must visit only the shared due worker");
    assert!(!lim_a.open(), "shared worker's first room latch must close");
    assert!(
        !lim_b.open(),
        "shared worker's second room latch must close"
    );
    assert!(lim_c.open(), "unrelated room must stay open");
    assert_eq!(
        lim_c.latch.load(Relaxed),
        latch_c_before,
        "unrelated room must not be latched on refresh"
    );
    drop((list_a, list_b, list_c));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn live_deadlines_stays_exact_across_every_writer() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask_a = Arc::new(AtomicU8::new(0));
    let mask_b = Arc::new(AtomicU8::new(0));
    let wa1 = panicking_reads(ready_worker("http://wr-a:8000", MODEL), Arc::clone(&mask_a));
    let wa2 = ready_worker("http://wr-a:8000", MODEL);
    let wb = panicking_reads(
        ready_worker("http://wr-b:8000", "model-b"),
        Arc::clone(&mask_b),
    );
    let wc = ready_worker("http://wr-c:8000", "model-c");
    for w in [&wa1, &wb, &wc] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let brief_col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
    let held_col = SignalColumn::new("held", "tokens", 1, u32::try_from(MAX_AGE.as_millis()).ok());
    let mut admitted = Admitted::new(3);
    admitted.name_signals(&[brief_col.clone(), held_col.clone()]);
    let rule_mixed = || LoadLimitRule {
        signals: [(brief_col.clone(), 1.0), (held_col.clone(), 1.0)]
            .into_iter()
            .collect(),
        ..load_limit(&[(QUEUED, 1.0)], 5.0, None)
    };
    let rule_held = || LoadLimitRule {
        signals: [(held_col.clone(), 1.0)].into_iter().collect(),
        ..load_limit(&[(QUEUED, 1.0)], 5.0, None)
    };
    admitted.admit("adm-a", (i32::MIN, -1), vec![rule_mixed()], COUNT_ONLY, [0]);
    admitted.admit("adm-b", (i32::MIN, -1), vec![rule_held()], COUNT_ONLY, [1]);
    admitted.admit("adm-c", (i32::MIN, -1), vec![rule_held()], COUNT_ONLY, [2]);
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let (id_a, id_b, id_c) = (worker_id(&*wa1), worker_id(&*wb), worker_id(&*wc));

    // 1. Update::Join (else branch) + Entry::Vacant.
    monitor.apply_pushed_load(&wa1, 0, &SignalSample(1, 2.0), t0);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t0 + Duration::from_secs(1));
    monitor.apply_pushed_load(&wc, 0, &QueuedSample(1), t0 + Duration::from_secs(5));
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa1)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wc)]);
    admitted.staffed(&lim_a, 0, (&list_a1, &[id_a], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_c], None), Some(&s0), &clock, t0);
    assert_live_deadlines_exact(&admitted, "initial joins");

    // 2. Update::Refresh advancing mixed-age A from brief (2s) to held (15s), keeping expiries.
    let a_dl = admitted.kept.lock().workers[&(id_a, 0)].valid_through;
    let at_exact = t0 + Duration::from_micros(a_dl - clock.micros(t0));
    assert_eq!(clock.micros(at_exact), a_dl);
    assert_eq!(
        step_updates(|| {
            admitted.refresh(&clock, at_exact);
        }),
        0,
        "exact boundary now == valid_through must not be due"
    );
    let t_brief = t0 + Duration::from_secs(2) + Duration::from_millis(10);
    assert_eq!(
        step_updates(|| {
            admitted.refresh(&clock, t_brief);
        }),
        1
    );
    assert_live_deadlines_exact(&admitted, "refresh mixed-age");

    // 3. rebind_held via join_pool + rebind_held via Update::Sweep.
    let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa2)]);
    admitted.staffed(
        &lim_a,
        0,
        (&list_a2, &[id_a], None),
        None,
        &clock,
        t_brief + Duration::from_millis(10),
    );
    assert_live_deadlines_exact(&admitted, "rebind_held via join_pool");
    drop(list_a2);
    admitted.swept(&clock, t_brief + Duration::from_millis(20));
    assert_live_deadlines_exact(&admitted, "rebind_held via Update::Sweep");

    // 4. Incremental Update::Publication (visit) + restate_expired (normal + caught panic).
    let t_inc = t_brief + Duration::from_millis(30);
    monitor.apply_pushed_load(&wa1, 0, &QueuedSample(1), t_inc);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t_inc);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_inc);
    assert_live_deadlines_exact(&admitted, "incremental publication");

    // Expire B via restate_expired with caught PANIC_ROUTING_STATE and A normally via publication.
    let t_exp_pub = t_inc + MAX_AGE + Duration::from_millis(10);
    mask_b.store(PANIC_ROUTING_STATE, SeqCst);
    monitor.apply_pushed_load(&wc, 0, &QueuedSample(1), t_exp_pub);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_exp_pub),
        1
    );
    mask_b.store(0, SeqCst);
    assert_live_deadlines_exact(&admitted, "restate_expired normal + caught panic");

    // 5. Non-incremental Update::Publication (different stream -> else branch).
    let t_non_inc = t_exp_pub + Duration::from_millis(10);
    let mut rep_c = one_rank_load_reqs_only(1, 0.0, 0.0);
    rep_c.sampled_at = Some(t_non_inc);
    let other_stream = Arc::new(LoadSnapshot::from_loads_for_test(vec![(
        wc.url().to_owned(),
        rep_c,
    )]));
    admitted.reported(&other_stream, &clock, t_non_inc);
    assert_live_deadlines_exact(&admitted, "non-incremental publication");

    // 6. Update::Refresh caught panic (!ok) parks both live_deadlines and expiries.
    let t_arm = t_non_inc + Duration::from_millis(10);
    monitor.apply_pushed_load(&wa1, 0, &QueuedSample(1), t_arm);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_arm);
    let expiries_before = admitted.kept.lock().expiries.len();
    mask_a.store(PANIC_ROUTING_STATE, SeqCst);
    let (_, faults) = admitted.refresh(&clock, t_arm + MAX_AGE + Duration::from_millis(10));
    mask_a.store(0, SeqCst);
    assert_eq!(faults, 1);
    assert_eq!(
        admitted.kept.lock().expiries.len(),
        expiries_before - 1,
        "caught panic in refresh must remove parked expiry from expiries"
    );
    assert_live_deadlines_exact(&admitted, "refresh caught panic");

    // 7. Whole-settle extract_if retirement via join and via sweep.
    let t_ret = t_arm + MAX_AGE + Duration::from_secs(1);
    monitor.apply_pushed_load(&wa1, 0, &QueuedSample(1), t_ret);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t_ret);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t_ret);
    assert_live_deadlines_exact(&admitted, "re-armed before retirement");
    drop(list_b);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_c, 0, (&empty, &[], None), None, &clock, t_ret);
    assert_live_deadlines_exact(&admitted, "extract_if retirement via join");
    drop(list_c);
    admitted.swept(&clock, t_ret + Duration::from_secs(1));
    assert_live_deadlines_exact(&admitted, "extract_if retirement via sweep");

    // 8. hear_no_report + refresh clearing (0, key) deadlines.
    admitted.hear_no_report();
    assert_live_deadlines_exact(&admitted, "hear_no_report");
    admitted.refresh(&clock, t_ret + Duration::from_secs(2));
    assert_live_deadlines_exact(&admitted, "refresh after hear_no_report");
    assert!(admitted.kept.lock().live_deadlines.is_empty());
    drop(list_a1);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn refresh_reopens_waiting_room_when_due_worker_becomes_ready() {
    let registry = Arc::new(WorkerRegistry::new());
    let w = ready_worker("http://ref-reopen:8000", MODEL);
    assert!(registry.register(Arc::clone(&w)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let brief_col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
    let held_col = SignalColumn::new("held", "tokens", 1, u32::try_from(MAX_AGE.as_millis()).ok());
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.name_signals(&[brief_col.clone(), held_col.clone()]);
    let queue_rule = LoadLimitRule {
        signals: [(held_col, 1.0)].into_iter().collect(),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
    };
    let brief_rule = LoadLimitRule {
        signals: [(brief_col, 1.0)].into_iter().collect(),
        ..load_limit(&[], 10.0, None)
    };
    admitted.admit(
        "adm-a",
        (i32::MIN, -1),
        vec![queue_rule, brief_rule],
        enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("adm-a");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&w, 0, &SignalSample(1, 2.0), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    w.set_status(WorkerStatus::NotReady);
    let id = worker_id(&*w);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.kept.lock().live_deadlines.len(), 1);
    assert!(!lim.open(), "NotReady worker starts closed");
    lim.waits(true);

    w.set_status(WorkerStatus::Ready);
    let t_brief = t0 + Duration::from_secs(2) + Duration::from_millis(10);
    assert_live_deadlines_exact(&admitted, "before reopen refresh");
    let mut reopened = false;
    let visits = step_updates(|| {
        let (woke, faults) = admitted.refresh(&clock, t_brief);
        assert_eq!(faults, 0);
        reopened = woke;
    });
    assert_eq!(visits, 1);
    assert!(
        reopened,
        "refresh restating a newly Ready worker with WAITS must wake waiters"
    );
    lim.waits(false);
    assert!(lim.open(), "room latch must reopen after refresh");
    assert_live_deadlines_exact(&admitted, "after reopen refresh");
    drop(list);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
#[ignore = "a measurement for the Before and after table, run by name"]
async fn cost_of_refreshing_one_due_worker_across_fleet_sizes() {
    let mut out = std::io::stdout();
    let sizes: Vec<usize> = std::env::var("SMG_REFRESH_FLEET_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or_else(|| vec![8, 64, 512, 2048], |n| vec![n]);
    let repeats: usize = std::env::var("SMG_REFRESH_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    for existing in sizes {
        let models = existing.div_ceil(8).max(1);
        let registry = Arc::new(WorkerRegistry::new());
        let brief_col = SignalColumn::new("brief", "tokens", 0, Some(1_000));
        let held_col = SignalColumn::new("held", "tokens", 1, Some(3_000_000));
        let mut admitted = Admitted::new(2);
        admitted.name_signals(&[brief_col.clone(), held_col.clone()]);
        let fresh_rule = LoadLimitRule {
            signals: [(held_col, 1.0)].into_iter().collect(),
            ..load_limit(&[(QUEUED, 1.0)], 5.0, None)
        };
        let due_rule = LoadLimitRule {
            signals: [(brief_col, 1.0)].into_iter().collect(),
            ..load_limit(&[(QUEUED, 1.0)], 5.0, None)
        };
        admitted.admit("fresh", (i32::MIN, -1), vec![fresh_rule], COUNT_ONLY, [0]);
        admitted.admit("due", (i32::MIN, -1), vec![due_rule], COUNT_ONLY, [1]);

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let mut kept_lists = Vec::with_capacity(models);
        let mut seeded_workers = Vec::with_capacity(existing);
        let mut seeded = 0usize;
        for m in 0..models {
            let take = (existing - seeded).min(8);
            let model = format!("seed-{m}");
            let list: Arc<[Arc<dyn Worker>]> = (0..take)
                .map(|i| {
                    let w = ready_worker(&format!("http://ref-seed-{m}-{i}:8000"), &model);
                    assert!(registry.register(Arc::clone(&w)).is_some());
                    seeded_workers.push(Arc::clone(&w));
                    w
                })
                .collect();
            kept_lists.push((model, list));
            seeded += take;
        }
        let due_worker = ready_worker("http://ref-due:8000", "due-model");
        assert!(registry.register(Arc::clone(&due_worker)).is_some());
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        for w in &seeded_workers {
            monitor.apply_pushed_load(w, 0, &QueuedSample(1), t0);
        }
        monitor.apply_pushed_load(&due_worker, 0, &SignalSample(1, 2.0), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        for (model, list) in &kept_lists {
            let lim = admitted.load_limits(0, model).expect("seed model");
            let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
            admitted.staffed(&lim, 0, (list, &*ids, None), Some(&s0), &clock, t0);
        }
        let lim_due = admitted.load_limits(1, "due-model").expect("due model");
        let id_due = worker_id(&*due_worker);
        let list_due: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&due_worker)]);
        admitted.staffed(
            &lim_due,
            0,
            (&list_due, &[id_due], None),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.reported(&s0, &clock, t0);

        let mut total = Duration::ZERO;
        let mut cursor = t0 + Duration::from_secs(2);
        for _ in 0..repeats {
            monitor.apply_pushed_load(&due_worker, 0, &SignalSample(1, 2.0), cursor);
            monitor.flush_pushed_for_test();
            let snap = monitor.load_snapshot();
            admitted.reported(&snap, &clock, cursor);
            let t_due = cursor + Duration::from_millis(1_010);
            let start = Instant::now();
            let res = admitted.refresh(&clock, t_due);
            total += start.elapsed();
            std::hint::black_box(res);
            assert_eq!(
                admitted
                    .verdicts(&lim_due, Some(-100))
                    .overloaded(Role::Single, (id_due, 0)),
                Some(true),
                "timed refresh must expire due_worker"
            );
            cursor = t_due + Duration::from_millis(10);
        }
        let per_refresh = total / u32::try_from(repeats.max(1)).expect("repeats");
        writeln!(
            out,
            "REFRESH-COST | existing={existing} models={models} | refreshes={repeats} | total={total:?} | per_refresh={per_refresh:?}"
        )
        .expect("stdout");
        drop((list_due, kept_lists, seeded_workers));
    }
}
