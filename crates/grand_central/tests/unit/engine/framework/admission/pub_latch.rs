//! Incremental `Update::Publication` latches only touched rooms; sweep indexes survivors.

use std::{
    io::Write as _,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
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
    test_support::{panicking_reads, ready_worker, WorkerMonitor, WorkerRegistry, PANIC_METADATA},
    worker::WorkerStatus,
};

use super::{
    super::{update_expiry, Kept},
    index, interleaved, load_limit, look, room_holding, worker_id, Admitted, DecisionClock, Hold,
    IncrementalSink, Key, LoadLimitRule, OwnLimit, Part, QueuedSample, SignalSample, Target,
    COUNT_ONLY, FIRST, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    load::signals::SignalColumn,
    stages::cost_terms::CostTerm,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn incremental_publication_latches_only_touched_rooms() {
    const WORKERS_A: usize = 64;
    const WORKERS_C: usize = 16;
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
    let workers_a = make("pub-a", MODEL, WORKERS_A);
    let worker_b = ready_worker("http://pub-b-0:8000", "model-b");
    let workers_c = make("pub-c", "model-c", WORKERS_C);
    let untracked = ready_worker("http://pub-untracked:8000", "model-u");
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    assert!(registry.register(Arc::clone(&untracked)).is_some());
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
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&terms, 5.0, Some(&tally))],
            enforce,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for w in workers_a.iter().chain(&workers_c) {
        monitor.apply_pushed_load(w, 0, &QueuedSample(1), t0);
    }
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let list_a: Arc<[Arc<dyn Worker>]> = workers_a.into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    let id_b = worker_id(&*worker_b);
    let list_c: Arc<[Arc<dyn Worker>]> = workers_c.into();
    let ids_c: Vec<_> = list_c.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_c, 0, (&list_c, &*ids_c, None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert!(lim_a.open() && lim_b.open() && lim_c.open());

    let latch_a_before = lim_a.latch.load(Relaxed);
    let latch_b_before = lim_b.latch.load(Relaxed);
    let latch_c_before = lim_c.latch.load(Relaxed);

    let t1 = t0 + Duration::from_millis(20);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);

    assert!(!lim_b.open(), "touched room latch must close on overload");
    assert_ne!(lim_b.latch.load(Relaxed), latch_b_before);
    assert_eq!(
        lim_a.latch.load(Relaxed),
        latch_a_before,
        "untouched room adm-a must not be latched on incremental publication"
    );
    assert_eq!(
        lim_c.latch.load(Relaxed),
        latch_c_before,
        "untouched room adm-c must not be latched on incremental publication"
    );

    // Untracked URL change touches zero admitted rooms.
    let latch_b_after = lim_b.latch.load(Relaxed);
    let t2 = t1 + Duration::from_millis(20);
    monitor.apply_pushed_load(&untracked, 0, &QueuedSample(1), t2);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t2), 0);
    assert_eq!(lim_a.latch.load(Relaxed), latch_a_before);
    assert_eq!(lim_b.latch.load(Relaxed), latch_b_after);
    assert_eq!(lim_c.latch.load(Relaxed), latch_c_before);

    let t3 = t2 + Duration::from_millis(20);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t3);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t3), 0);
    assert!(
        lim_b.open(),
        "touched room latch must open when its load falls"
    );
    assert_eq!(lim_a.latch.load(Relaxed), latch_a_before);
    assert_eq!(lim_c.latch.load(Relaxed), latch_c_before);

    // Two changed workers in the same room deduplicate to one latch call.
    let t4 = t3 + Duration::from_millis(20);
    monitor.apply_pushed_load(&list_a[0], 0, &QueuedSample(2), t4);
    monitor.apply_pushed_load(&list_a[1], 0, &QueuedSample(2), t4);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t4), 0);
    assert_eq!(
        lim_a.latch.load(Relaxed),
        latch_a_before.wrapping_add(super::super::REVISION),
        "two workers in adm-a must deduplicate to one latch publication"
    );
    drop((list_a, list_b, list_c));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn incremental_publication_latches_all_rooms_of_shared_worker_and_skips_unrelated() {
    let registry = Arc::new(WorkerRegistry::new());
    let shared = ready_worker("http://pub-shared:8000", MODEL);
    let other = ready_worker("http://pub-other:8000", "model-c");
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
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&terms, 5.0, Some(&tally))],
            enforce,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&shared, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let (id_s, id_o) = (worker_id(&*shared), worker_id(&*other));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_s], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_s], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_o], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert!(lim_a.open() && lim_b.open() && lim_c.open());

    let latch_c_before = lim_c.latch.load(Relaxed);
    let t1 = t0 + Duration::from_millis(20);
    monitor.apply_pushed_load(&shared, 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);

    assert!(!lim_a.open(), "shared worker's first room must close");
    assert!(!lim_b.open(), "shared worker's second room must close");
    assert!(lim_c.open(), "unrelated room must stay open");
    assert_eq!(
        lim_c.latch.load(Relaxed),
        latch_c_before,
        "unrelated room must not be latched on shared worker publication"
    );

    // A lost room closes its latch by itself; only the publication's latch opens one again.
    let t2 = t1 + Duration::from_millis(20);
    monitor.apply_pushed_load(&shared, 0, &QueuedSample(1), t2);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t2), 0);
    assert!(lim_a.open(), "shared worker's first room must open again");
    assert!(lim_b.open(), "shared worker's second room must open again");
    assert_eq!(
        lim_c.latch.load(Relaxed),
        latch_c_before,
        "unrelated room must not be latched as the shared rooms open"
    );
    drop((list_a, list_b, list_c));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn incremental_publication_expiry_and_no_report_latch_only_due_rooms() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask_b = Arc::new(AtomicU8::new(0));
    let wa = ready_worker("http://pub-exp-a:8000", MODEL);
    let wb = panicking_reads(
        ready_worker("http://pub-exp-b:8000", "model-b"),
        Arc::clone(&mask_b),
    );
    let wc = ready_worker("http://pub-exp-c:8000", "model-c");
    let wd = ready_worker("http://pub-exp-d:8000", "model-d");
    let untracked = ready_worker("http://pub-exp-u:8000", "model-u");
    for w in [&wa, &wb, &wc, &wd, &untracked] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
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
    let brief_col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
    let held_col = SignalColumn::new("held", "tokens", 1, u32::try_from(MAX_AGE.as_millis()).ok());
    let mut admitted = Admitted::new(4);
    admitted.name_signals(&[brief_col, held_col.clone()]);
    let rule_win = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        signals: [(held_col.clone(), 1.0)].into_iter().collect(),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
    };
    let rule_held = || LoadLimitRule {
        signals: [(held_col.clone(), 1.0)].into_iter().collect(),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
    };
    admitted.admit("adm-a", (i32::MIN, -1), vec![rule_held()], enforce, [0]);
    admitted.admit("adm-b", (i32::MIN, -1), vec![rule_win], enforce, [1]);
    admitted.admit("adm-c", (i32::MIN, -1), vec![rule_held()], enforce, [2]);
    let queued = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let rule_queued = load_limit(&queued, 5.0, Some(&tally));
    admitted.admit("adm-d", (i32::MIN, -1), vec![rule_queued], enforce, [3]);
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");
    let lim_d = admitted.load_limits(3, "model-d").expect("adm-d");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let t_fresh = t0 + Duration::from_secs(5);
    monitor.apply_pushed_load(&wa, 0, &SignalSample(1, 2.0), t0);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t0 + Duration::from_secs(1));
    monitor.apply_pushed_load(&wc, 0, &QueuedSample(1), t_fresh);
    monitor.apply_pushed_load(&wd, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    wd.set_status(WorkerStatus::NotReady);
    let (id_a, id_b, id_c) = (worker_id(&*wa), worker_id(&*wb), worker_id(&*wc));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wc)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t0);
    let list_d: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wd)]);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_c], None), Some(&s0), &clock, t0);
    let ids_d = [worker_id(&*wd)];
    admitted.staffed(&lim_d, 0, (&list_d, &ids_d, None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

    // 1. A publication that moves an entry left early by a refresh's walk must not latch adm-a.
    let t_brief = t0 + Duration::from_secs(2) + Duration::from_millis(10);
    admitted.refresh(&clock, t_brief);
    assert!(lim_a.open(), "brief expiry alone must leave adm-a open");
    {
        let Kept {
            workers, expiries, ..
        } = &mut *admitted.kept.lock();
        let held = workers.get_mut(&(id_a, 0)).expect("a held");
        let until = std::mem::replace(&mut held.valid_through, 1);
        update_expiry(expiries, (id_a, 0), held);
        held.valid_through = until;
    }
    let latch_a_before = lim_a.latch.load(Relaxed);
    let latch_c_before = lim_c.latch.load(Relaxed);
    let t_promo = t_brief + Duration::from_millis(50);
    monitor.apply_pushed_load(&untracked, 0, &QueuedSample(1), t_promo);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_promo),
        0
    );
    assert_eq!(
        lim_a.latch.load(Relaxed),
        latch_a_before,
        "an entry ahead of its worker's bound must not latch adm-a"
    );
    assert!(!admitted.kept.lock().expiries.contains(&(1, (id_a, 0))));
    assert_eq!(lim_c.latch.load(Relaxed), latch_c_before);

    // 2. At one deadline adm-a loses its worker and adm-d, ready again, gets its worker back.
    assert!(
        lim_a.open(),
        "adm-a must stay open immediately before held expires"
    );
    wd.set_status(WorkerStatus::Ready);
    assert!(!lim_d.open(), "adm-d must stay closed until its deadline");
    let t_exp_a = t0 + MAX_AGE + Duration::from_millis(10);
    monitor.apply_pushed_load(&untracked, 0, &QueuedSample(1), t_exp_a);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_exp_a),
        0
    );
    assert!(!lim_a.open(), "expired worker must close adm-a");
    assert!(
        lim_d.open(),
        "restate_expired must open a room whose worker came back"
    );
    assert_eq!(
        lim_c.latch.load(Relaxed),
        latch_c_before,
        "restate_expired on adm-a must not latch adm-c"
    );

    // 3. restate_expired caught fault with !ready calls mark_not_ready and still latches adm-b closed.
    assert!(lim_b.open());
    wb.set_status(WorkerStatus::NotReady);
    mask_b.store(PANIC_METADATA, SeqCst);
    let t_exp_b = t0 + Duration::from_secs(1) + MAX_AGE + Duration::from_millis(10);
    monitor.apply_pushed_load(&untracked, 0, &QueuedSample(1), t_exp_b);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_exp_b),
        1
    );
    mask_b.store(0, SeqCst);
    assert!(
        !lim_b.open(),
        "restate_expired mark_not_ready fault must still latch adm-b closed"
    );
    assert_eq!(
        lim_c.latch.load(Relaxed),
        latch_c_before,
        "restate_expired fault on adm-b must not latch adm-c"
    );

    // 4. Empty published.is_none() branch after hear_no_report latches zero rooms once clear.
    admitted.hear_no_report();
    let t_nr = t_exp_b + Duration::from_millis(10);
    let snap = monitor.load_snapshot();
    admitted.reported(&snap, &clock, t_nr);
    let latches = || [&lim_a, &lim_b, &lim_c, &lim_d].map(|lim| lim.latch.load(Relaxed));
    let latches_before = latches();
    admitted.reported(&snap, &clock, t_nr + Duration::from_millis(10));
    assert_eq!(
        latches(),
        latches_before,
        "no-report publication with no due expiries must latch zero rooms"
    );
    drop((list_a, list_b, list_c, list_d));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn publication_after_restated_of_latches_only_touched_rooms() {
    let registry = Arc::new(WorkerRegistry::new());
    let wa = ready_worker("http://pub-ro-a:8000", MODEL);
    let wb = ready_worker("http://pub-ro-b:8000", "model-b");
    assert!(registry.register(Arc::clone(&wa)).is_some());
    assert!(registry.register(Arc::clone(&wb)).is_some());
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
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(2);
    admitted.admit(
        "adm-a",
        (i32::MIN, -1),
        vec![load_limit(&terms, 5.0, Some(&tally))],
        enforce,
        [0],
    );
    admitted.admit(
        "adm-b",
        (i32::MIN, -1),
        vec![load_limit(&terms, 5.0, Some(&tally))],
        enforce,
        [1],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&wa, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let (id_a, id_b) = (worker_id(&*wa), worker_id(&*wb));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

    let target = Target {
        id: id_a,
        ..Target::default()
    };
    let (_, faults) = admitted.restated_of(&target, &clock, t0);
    assert_eq!(faults, 0);

    let latch_a_before = lim_a.latch.load(Relaxed);
    let t1 = t0 + Duration::from_millis(20);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);

    assert!(!lim_b.open());
    assert_eq!(
        lim_a.latch.load(Relaxed),
        latch_a_before,
        "publication after completed restated_of must not latch unrelated adm-a"
    );
    drop((list_a, list_b));
}

#[test]
fn sweep_rebind_selects_first_surviving_registration_across_multiple_unnamed_keys() {
    let mut admitted = Admitted::new(1);
    let rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
    admitted.admit("adm", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let lim = admitted.load_limits(0, MODEL).expect("adm");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let first: Vec<Arc<dyn Worker>> = (0..3)
        .map(|i| ready_worker(&format!("http://surv-first-{i}:8000"), MODEL))
        .collect();
    let second: Vec<Arc<dyn Worker>> = (0..3)
        .map(|i| ready_worker(&format!("http://surv-second-{i}:8000"), MODEL))
        .collect();
    let third: Vec<Arc<dyn Worker>> = (0..3)
        .map(|i| ready_worker(&format!("http://surv-third-{i}:8000"), MODEL))
        .collect();
    let leaving = ready_worker("http://surv-leaving:8000", MODEL);
    let ids: Vec<_> = first.iter().map(|w| worker_id(&**w)).collect();
    let leaving_id = worker_id(&*leaving);

    let list_first: Arc<[Arc<dyn Worker>]> = first.clone().into();
    let list_second: Arc<[Arc<dyn Worker>]> = second.into();
    let list_third: Arc<[Arc<dyn Worker>]> = third.into();
    let list_leaving: Arc<[Arc<dyn Worker>]> = Arc::from([leaving]);
    admitted.staffed(&lim, 0, (&list_first, &*ids, None), None, &clock, t0);
    admitted.staffed(&lim, 0, (&list_second, &*ids, None), None, &clock, t0);
    admitted.staffed(&lim, 0, (&list_third, &*ids, None), None, &clock, t0);
    admitted.staffed(
        &lim,
        0,
        (&list_leaving, &[leaving_id], None),
        None,
        &clock,
        t0,
    );

    drop((list_third, list_leaving));
    let _ = admitted.swept(&clock, t0 + Duration::from_secs(1));

    let kept = admitted.kept.lock();
    for (i, &id) in ids.iter().enumerate() {
        assert!(
            kept.workers[&(id, 0)].holds(&first[i]),
            "key {i} must restore its first surviving registration in alive order"
        );
    }
    assert!(
        !kept.workers.contains_key(&(leaving_id, 0)),
        "worker whose last membership dropped must be removed"
    );
    drop((kept, list_first, list_second));
}

#[test]
fn join_rebind_restores_first_survivor_and_drops_emptied_binding() {
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        let rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let first = ready_worker("http://join-surv-0:8000", MODEL);
    let second = ready_worker("http://join-surv-0:8000", MODEL);
    let third = ready_worker("http://join-surv-0:8000", MODEL);
    let leaving = ready_worker("http://join-leaving:8000", MODEL);
    let joiner = ready_worker("http://join-other:8000", "model-b");
    let (id_s, id_l, id_j) = (
        worker_id(&*first),
        worker_id(&*leaving),
        worker_id(&*joiner),
    );

    let l1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&first)]);
    let l2: Arc<[Arc<dyn Worker>]> = Arc::from([second]);
    let l3: Arc<[Arc<dyn Worker>]> = Arc::from([third]);
    let l_leave: Arc<[Arc<dyn Worker>]> = Arc::from([leaving]);
    let l_join: Arc<[Arc<dyn Worker>]> = Arc::from([joiner]);
    admitted.staffed(&lim_a, 0, (&l1, &[id_s], None), None, &clock, t0);
    admitted.staffed(&lim_a, 0, (&l2, &[id_s], None), None, &clock, t0);
    admitted.staffed(&lim_a, 0, (&l3, &[id_s], None), None, &clock, t0);
    admitted.staffed(&lim_a, 0, (&l_leave, &[id_l], None), None, &clock, t0);

    drop((l3, l_leave));
    admitted.staffed(&lim_b, 0, (&l_join, &[id_j], None), None, &clock, t0);

    let kept = admitted.kept.lock();
    assert!(
        kept.workers[&(id_s, 0)].holds(&first),
        "join settle must restore the first surviving registration"
    );
    assert!(
        !kept.workers.contains_key(&(id_l, 0)),
        "join settle must discard bindings with no remaining memberships"
    );
    drop((kept, l1, l2, l_join));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn publication_after_interrupted_sweep_and_join_latches_every_room() {
    let registry = Arc::new(WorkerRegistry::new());
    let k_old = ready_worker("http://pub-int-k:8000", MODEL);
    let k_new = ready_worker("http://pub-int-k:8000", "model-b");
    let m = ready_worker("http://pub-int-m:8000", MODEL);
    let c = ready_worker("http://pub-int-c:8000", "model-c");
    for w in [&k_old, &m, &c] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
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
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&terms, 5.0, Some(&tally))],
            enforce,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&k_old, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&m, 0, &QueuedSample(10), t0);
    monitor.apply_pushed_load(&c, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let (id_k, id_m, id_c) = (worker_id(&*k_old), worker_id(&*m), worker_id(&*c));
    let l_b_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_new)]);
    let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_old), Arc::clone(&m)]);
    let l_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&m)]);
    let l_b_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_old)]);
    let l_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&c)]);
    admitted.staffed(&lim_b, 0, (&l_b_new, &[id_k], None), Some(&s0), &clock, t0);
    admitted.staffed(
        &lim_a,
        0,
        (&l_a1, &[id_k, id_m], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.staffed(&lim_a, 0, (&l_a2, &[id_m], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&l_b_old, &[id_k], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_c, 0, (&l_c, &[id_c], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert!(lim_a.open());

    // 1. Interrupted sweep leaves latch_all armed; the departure itself closes adm-a.
    drop((l_a1, l_b_old));
    index::on_rebind(|_| panic_any("simulated sweep rebind panic"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.swept(&clock, t0 + Duration::from_secs(1));
    }));
    assert!(unwound.is_err());
    assert!(!lim_a.open(), "a departed worker must close adm-a at once");
    assert!(admitted.kept.lock().latch_all);

    // Incremental publication touching only adm-c latches adm-a too and clears latch_all.
    let latch_a_before_s = lim_a.latch.load(Relaxed);
    let t1 = t0 + Duration::from_secs(1) + Duration::from_millis(20);
    monitor.apply_pushed_load(&c, 0, &QueuedSample(2), t1);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);
    assert_ne!(
        lim_a.latch.load(Relaxed),
        latch_a_before_s,
        "publication after interrupted sweep must latch every room"
    );
    assert!(!admitted.kept.lock().latch_all);

    // Next incremental publication resumes latching only touched rooms.
    let latch_a_after = lim_a.latch.load(Relaxed);
    let t2 = t1 + Duration::from_millis(20);
    monitor.apply_pushed_load(&c, 0, &QueuedSample(1), t2);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t2), 0);
    assert_eq!(lim_a.latch.load(Relaxed), latch_a_after);

    // 2. Interrupted join_pool (joined == 0) also arms latch_all for next publication.
    let l_b_fail: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_new)]);
    let join_unwound = catch_unwind(AssertUnwindSafe(|| {
        index::on_rebind(|_| panic_any("simulated join_pool rebind panic"));
        admitted.staffed(&lim_b, 0, (&l_b_fail, &[id_k], None), None, &clock, t2);
    }));
    assert!(join_unwound.is_err());
    assert!(admitted.kept.lock().latch_all);

    let latch_a_before_j = lim_a.latch.load(Relaxed);
    let t3 = t2 + Duration::from_millis(20);
    monitor.apply_pushed_load(&c, 0, &QueuedSample(2), t3);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t3), 0);
    assert_ne!(
        lim_a.latch.load(Relaxed),
        latch_a_before_j,
        "publication after interrupted join_pool must latch every room"
    );
    assert!(!admitted.kept.lock().latch_all);

    // 3. Interrupted restated_of_with and non-incremental else branch also arm latch_all.
    let target_c = Target {
        id: id_c,
        ..Target::default()
    };
    let ro_unwound = catch_unwind(AssertUnwindSafe(|| {
        look::at_the_look(|| panic_any("simulated restated_of unwind"));
        let _ = admitted.restated_of(&target_c, &clock, t3);
    }));
    look::at_the_look(|| {});
    assert!(ro_unwound.is_err());
    assert!(admitted.kept.lock().latch_all);
    let latch_a_before_ro = lim_a.latch.load(Relaxed);
    let t4 = t3 + Duration::from_millis(20);
    monitor.apply_pushed_load(&c, 0, &QueuedSample(1), t4);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t4), 0);
    assert_ne!(
        lim_a.latch.load(Relaxed),
        latch_a_before_ro,
        "publication after interrupted restated_of must latch every room"
    );
    assert!(!admitted.kept.lock().latch_all);

    // Interrupted refresh (forced via zero worker bound).
    {
        let Kept {
            workers, expiries, ..
        } = &mut *admitted.kept.lock();
        let held = workers.get_mut(&(id_c, 0)).expect("c held");
        held.valid_through = 0;
        update_expiry(expiries, (id_c, 0), held);
    }
    admitted.valid_through.store(0, Relaxed);
    let ref_unwound = catch_unwind(AssertUnwindSafe(|| {
        look::at_the_look(|| panic_any("simulated refresh unwind"));
        admitted.refresh(&clock, t4);
    }));
    look::at_the_look(|| {});
    assert!(ref_unwound.is_err());
    assert!(admitted.kept.lock().latch_all);
    let latch_a_before_ref = lim_a.latch.load(Relaxed);
    let t5 = t4 + Duration::from_millis(20);
    monitor.apply_pushed_load(&c, 0, &QueuedSample(2), t5);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t5), 0);
    assert_ne!(
        lim_a.latch.load(Relaxed),
        latch_a_before_ref,
        "publication after interrupted refresh must latch every room"
    );
    assert!(!admitted.kept.lock().latch_all);
    drop((l_a2, l_b_new, l_c, l_b_fail));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn repeated_restate_unwind_during_publication_does_not_grow_pending_latches() {
    let registry = Arc::new(WorkerRegistry::new());
    let wa = ready_worker("http://pub-unwind-a:8000", MODEL);
    let wb = ready_worker("http://pub-unwind-b:8000", "model-b");
    assert!(registry.register(Arc::clone(&wa)).is_some());
    assert!(registry.register(Arc::clone(&wb)).is_some());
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
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&terms, 5.0, Some(&tally))],
            enforce,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&wa, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    let (id_a, id_b) = (worker_id(&*wa), worker_id(&*wb));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wb)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert!(lim_a.open() && lim_b.open());

    for step in 1..=3 {
        let t = t0 + Duration::from_millis(20 * step);
        monitor.apply_pushed_load(&wa, 0, &QueuedSample(10), t);
        monitor.apply_pushed_load(&wb, 0, &QueuedSample(10), t);
        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        let failed = catch_unwind(AssertUnwindSafe(|| {
            look::at_the_look(|| {
                look::at_the_look(|| panic_any("simulated second-worker publication unwind"));
            });
            admitted.reported(&snap, &clock, t);
        }));
        look::at_the_look(|| {});
        assert!(failed.is_err());
        let kept = admitted.kept.lock();
        assert!(kept.latch_all, "unwound publication must arm latch_all");
        assert_eq!(
            kept.pending_latches.len(),
            usize::from(step == 1),
            "repeated second-worker unwinds must not accumulate duplicate pending_latches"
        );
    }

    let t_ok = t0 + Duration::from_millis(100);
    monitor.apply_pushed_load(&wa, 0, &QueuedSample(10), t_ok);
    monitor.apply_pushed_load(&wb, 0, &QueuedSample(10), t_ok);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t_ok), 0);
    assert!(!lim_a.open() && !lim_b.open());
    let kept = admitted.kept.lock();
    assert!(!kept.latch_all);
    assert!(kept.pending_latches.is_empty());
    drop((kept, list_a, list_b));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn publication_after_interrupted_expiry_restate_repairs_stale_latch() {
    let registry = Arc::new(WorkerRegistry::new());
    let shared = ready_worker("http://pub-exp-unwind:8000", MODEL);
    let other = ready_worker("http://pub-exp-other:8000", "model-c");
    let untracked = ready_worker("http://pub-exp-u2:8000", "model-u");
    for w in [&shared, &other, &untracked] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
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
    let held_col = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let mut admitted = Admitted::new(3);
    admitted.name_signals(std::slice::from_ref(&held_col));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let rule = || load_limit(&terms, 5.0, Some(&tally));
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        admitted.admit(name, (i32::MIN, -1), vec![rule()], enforce, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&shared, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0 + Duration::from_secs(5));
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    shared.set_status(WorkerStatus::NotReady);
    let (id_s, id_o) = (worker_id(&*shared), worker_id(&*other));
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_s], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_s], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_o], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    assert!(!lim_a.open() && !lim_b.open() && lim_c.open());

    // Expiry gives adm-a its room back, then unwinds on adm-b after last_cursor advanced.
    shared.set_status(WorkerStatus::Ready);
    let t_exp = t0 + MAX_AGE + Duration::from_millis(10);
    monitor.apply_pushed_load(&untracked, 0, &QueuedSample(1), t_exp);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        look::at_the_look(|| {
            look::at_the_look(|| panic_any("simulated expiry member unwind"));
        });
        admitted.reported(&snap, &clock, t_exp);
    }));
    look::at_the_look(|| {});
    assert!(unwound.is_err());
    assert!(lim_a.turn_stands(FIRST, 0), "adm-a's room came back");
    assert!(!lim_a.open(), "the unwind skipped the latch of adm-a");
    assert!(
        admitted.kept.lock().latch_all,
        "unwound expiry pass must leave latch_all armed"
    );

    // Next unrelated incremental publication forces a full latch and opens adm-a.
    let t_recover = t_exp + Duration::from_millis(20);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(2), t_recover);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_recover),
        0
    );
    assert!(
        lim_a.open(),
        "next unrelated publication must repair adm-a's stale latch"
    );
    assert!(!admitted.kept.lock().latch_all);
    assert!(admitted.kept.lock().pending_latches.is_empty());

    // Following unrelated publication resumes scoped latching.
    let latch_a_after = lim_a.latch.load(Relaxed);
    let t_after = t_recover + Duration::from_millis(20);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t_after);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_after),
        0
    );
    assert_eq!(
        lim_a.latch.load(Relaxed),
        latch_a_after,
        "scoped latching must resume after recovery"
    );
    drop((list_a, list_b, list_c));
}

#[test]
fn a_turn_that_ends_while_a_close_is_published_leaves_the_room_open() {
    for behind in [Some(1), Some(2), None] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let room = room_holding(enforce, |_| vec![rule], 2);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
        let lim = &room.load_limits;
        assert!(lim.book(Part::default(), FIRST));
        assert!(lim.open(), "two workers free, one turn out");

        // A pick without a turn fills worker 0; the turn ends behind that read of the close.
        let turn = Arc::clone(lim);
        let end = move || assert!(turn.unbook_quiet(FIRST));
        match behind {
            Some(1) => interleaved::at_the_latch(end),
            Some(_) => interleaved::at_the_latch(move || interleaved::at_the_latch(end)),
            None => {}
        }
        assert!(room.pick(1, 0, Part::default()));
        if behind.is_none() {
            assert!(!lim.open(), "one worker free, one turn out");
            assert!(lim.unbook_quiet(FIRST));
        }
        assert!(
            lim.candidate(Part::default()),
            "the turn ended ({behind:?})"
        );
        assert!(
            lim.open(),
            "a turn that ends behind read {behind:?} of a close must leave the room open"
        );
        room.admitted.unbook(Key::Seed(1), FIRST);
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
#[ignore = "a measurement for the Before and after table, run by name"]
async fn cost_of_incremental_publication_and_sweep_survivor_lookup() {
    let mut out = std::io::stdout();
    let sizes: Vec<usize> = std::env::var("SMG_PUB_FLEET_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or_else(|| vec![8, 64, 512, 2048], |n| vec![n]);
    let repeats: usize = std::env::var("SMG_PUB_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    for existing in sizes {
        let models = existing.div_ceil(8).max(1);
        let registry = Arc::new(WorkerRegistry::new());
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "pool",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [0],
        );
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
                    let w = ready_worker(&format!("http://pub-seed-{m}-{i}:8000"), &model);
                    assert!(registry.register(Arc::clone(&w)).is_some());
                    seeded_workers.push(Arc::clone(&w));
                    w
                })
                .collect();
            kept_lists.push((model, list));
            seeded += take;
        }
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
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();
        for (model, list) in &kept_lists {
            let lim = admitted.load_limits(0, model).expect("seed model");
            let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
            admitted.staffed(&lim, 0, (list, &*ids, None), Some(&s0), &clock, t0);
        }
        admitted.reported(&s0, &clock, t0);

        let target_w = Arc::clone(&seeded_workers[0]);
        let mut cursor = t0 + Duration::from_secs(1);
        let measure_single = |cursor: &mut Instant| -> Duration {
            let mut total = Duration::ZERO;
            for r in 0..repeats {
                let q = if r % 2 == 0 { 6 } else { 1 };
                monitor.apply_pushed_load(&target_w, 0, &QueuedSample(q), *cursor);
                monitor.flush_pushed_for_test();
                let snap = monitor.load_snapshot();
                let start = Instant::now();
                let faults = admitted.reported(&snap, &clock, *cursor);
                total += start.elapsed();
                assert_eq!(faults, 0);
                *cursor += Duration::from_millis(20);
            }
            total / u32::try_from(repeats.max(1)).expect("repeats")
        };

        let per_pub = measure_single(&mut cursor);
        writeln!(
            out,
            "PUB-LATCH-COST | existing={existing} models={models} | pubs={repeats} | per_pub={per_pub:?}"
        )
        .expect("stdout");

        if existing == 2048 {
            for w in &seeded_workers {
                monitor.apply_pushed_load(w, 0, &QueuedSample(6), cursor);
            }
            monitor.flush_pushed_for_test();
            assert_eq!(
                admitted.reported(&monitor.load_snapshot(), &clock, cursor),
                0
            );
            cursor += Duration::from_millis(20);
            let after_burst = measure_single(&mut cursor);
            writeln!(
                out,
                "PUB-BURST-THEN-SINGLE | existing={existing} models={models} | before_burst={per_pub:?} | after_burst={after_burst:?}"
            )
            .expect("stdout");
        }
        drop((kept_lists, seeded_workers));
    }

    for unnamed in [64usize, 256, 512] {
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "pool",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [0],
        );
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let mut kept_old = Vec::with_capacity(unnamed);
        let mut dropped_new = Vec::with_capacity(unnamed);
        for i in 0..unnamed {
            let model = format!("sw-{i}");
            let lim = admitted.load_limits(0, &model).expect("room");
            let w_old = ready_worker(&format!("http://sw-old-{i}:8000"), &model);
            let w_new = ready_worker(&format!("http://sw-new-{i}:8000"), &model);
            let id = worker_id(&*w_old);
            let l_old: Arc<[Arc<dyn Worker>]> = Arc::from([w_old]);
            let l_new: Arc<[Arc<dyn Worker>]> = Arc::from([w_new]);
            admitted.staffed(&lim, 0, (&l_old, &[id], None), None, &clock, t0);
            admitted.staffed(&lim, 0, (&l_new, &[id], None), None, &clock, t0);
            kept_old.push(l_old);
            dropped_new.push(l_new);
        }
        drop(dropped_new);
        let start = Instant::now();
        let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(1));
        let elapsed = start.elapsed();
        assert_eq!(faults, 0);
        writeln!(
            out,
            "SWEEP-SURVIVOR-COST | unnamed={unnamed} lists={unnamed} | sweep={elapsed:?}"
        )
        .expect("stdout");
        drop((deferred, kept_old));
    }
}
