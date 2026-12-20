//! List joins stay scoped to the joining list's model and workers.

use std::{
    io::Write as _,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::state::LoadSnapshot,
    test_support::{counting_url_reads, ready_worker, WorkerMonitor, WorkerRegistry},
};

use super::{
    super::{index_url, rebind_held, Held},
    expiring_queued_rule,
    index::index_matches_bindings,
    load_limit, ranked, worker_id, Admitted, DecisionClock, Hold, IncrementalSink, Lease,
    LoadLimits, Part, QueuedSample, Role, Side, Target, WorkerId, WorkerVerdict, COUNT_ONLY,
    MAX_AGE, MODEL, QUEUED,
};
use crate::{
    stages::cost_terms::CostTerm,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

fn restate_count(admitted: &Admitted, limits: &Arc<LoadLimits>, id: WorkerId) -> u32 {
    admitted
        .member_of(limits, 0, (id, 0))
        .expect("worker stands in admission")
        .load
        .restating
        .load(Relaxed)
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn joining_a_new_model_list_does_not_restate_other_models_workers() {
    const EXISTING: usize = 64;
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers_a = Vec::with_capacity(EXISTING);
    let mut reads_a = Vec::with_capacity(EXISTING);
    for at in 0..EXISTING {
        let count = Arc::new(AtomicUsize::new(0));
        let worker = counting_url_reads(
            ready_worker(&format!("http://scope-a-{at}:8000"), MODEL),
            Arc::clone(&count),
        );
        assert!(registry.register(Arc::clone(&worker)).is_some());
        workers_a.push(worker);
        reads_a.push(count);
    }
    let worker_b = ready_worker("http://scope-b-0:8000", "model-b");
    let worker_c = ready_worker("http://scope-c-0:8000", "model-c");
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    assert!(registry.register(Arc::clone(&worker_c)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in &workers_a {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t0);
    }
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(6), t0);
    monitor.apply_pushed_load(&worker_c, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");

    let list_a: Arc<[Arc<dyn Worker>]> = workers_a.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_c)]);
    let id_c = worker_id(&*worker_c);
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_c], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

    drop(list_c);
    let before_a: Vec<u32> = ids_a
        .iter()
        .map(|&id| restate_count(&admitted, &lim_a, id))
        .collect();
    for count in &reads_a {
        count.store(0, Relaxed);
    }

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    let id_b = worker_id(&*worker_b);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t0);

    let restated_a = ids_a
        .iter()
        .zip(&before_a)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_a, id) != prev)
        .count();
    assert_eq!(
        restated_a, 0,
        "joining model-b must not restate model-a's workers"
    );
    let url_reads_a: usize = reads_a.iter().map(|c| c.load(Relaxed)).sum();
    assert_eq!(
        url_reads_a, 0,
        "joining model-b must not read model-a's worker URLs"
    );
    assert!(
        admitted.kept.lock().workers.contains_key(&(id_c, 0)),
        "joining model-b must leave model-c's dead-list pruning to sweep"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(true),
        "joining worker must be restated immediately with its report"
    );
    assert!(index_matches_bindings(&admitted));

    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t1);
    monitor.apply_pushed_load(&workers_a[0], 0, &QueuedSample(6), t1);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t1);
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(false)
    );
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true)
    );

    admitted.swept(&clock, t1 + Duration::from_secs(1));
    assert!(
        !admitted.kept.lock().workers.contains_key(&(id_c, 0)),
        "upkeep sweep must prune model-c's dropped list"
    );
    assert!(index_matches_bindings(&admitted));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn joining_a_new_list_on_same_model_while_old_list_lives_restates_only_joining_workers() {
    const FIRST_COUNT: usize = 32;
    const OTHER_COUNT: usize = 16;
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
    let w_a1 = make("same-a1", MODEL, FIRST_COUNT);
    let w_a2 = make("same-a2", MODEL, 2);
    let w_a3 = make("same-a3", MODEL, 1);
    let w_b = make("same-b", "model-b", OTHER_COUNT);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in w_a1.iter().chain(&w_a2).chain(&w_a3).chain(&w_b) {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");

    let list_a1: Arc<[Arc<dyn Worker>]> = w_a1.into();
    let ids_a1: Vec<_> = list_a1.iter().map(|w| worker_id(&**w)).collect();
    let list_b: Arc<[Arc<dyn Worker>]> = w_b.into();
    let ids_b: Vec<_> = list_b.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a1, &*ids_a1, None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&list_b, &*ids_b, None), Some(&s0), &clock, t0);

    let before_a1: Vec<u32> = ids_a1
        .iter()
        .map(|&id| restate_count(&admitted, &lim_a, id))
        .collect();
    let before_b: Vec<u32> = ids_b
        .iter()
        .map(|&id| restate_count(&admitted, &lim_b, id))
        .collect();

    let list_a2: Arc<[Arc<dyn Worker>]> = w_a2.into();
    let ids_a2: Vec<_> = list_a2.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a2, &*ids_a2, None), Some(&s0), &clock, t0);

    let restated_a1 = ids_a1
        .iter()
        .zip(&before_a1)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_a, id) != prev)
        .count();
    let restated_b = ids_b
        .iter()
        .zip(&before_b)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_b, id) != prev)
        .count();
    assert_eq!(restated_a1 + restated_b, 0);
    for &id in &ids_a2 {
        assert_eq!(
            admitted
                .verdicts(&lim_a, Some(-100))
                .overloaded(Role::Single, (id, 0)),
            Some(false)
        );
    }

    let before_a2: Vec<u32> = ids_a2
        .iter()
        .map(|&id| restate_count(&admitted, &lim_a, id))
        .collect();
    drop(list_a1);
    let list_a3: Arc<[Arc<dyn Worker>]> = w_a3.into();
    let ids_a3: Vec<_> = list_a3.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a3, &*ids_a3, None), Some(&s0), &clock, t0);

    {
        let kept = admitted.kept.lock();
        for &id in &ids_a1 {
            assert!(
                !kept.workers.contains_key(&(id, 0)),
                "dropped list on same model must retire departed workers on join"
            );
        }
    }
    let restated_a2 = ids_a2
        .iter()
        .zip(&before_a2)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_a, id) != prev)
        .count();
    let restated_b_after = ids_b
        .iter()
        .zip(&before_b)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_b, id) != prev)
        .count();
    assert_eq!(restated_a2 + restated_b_after, 0);
    assert!(index_matches_bindings(&admitted));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn joining_a_list_preserves_share_changed_for_untouched_workers_until_sweep() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = ready_worker("http://share-a:8000", MODEL);
    let worker_b = ready_worker("http://share-b:8000", "model-b");
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker_a, 0, &QueuedSample(0), t0);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let following = Hold {
        enforce: true,
        share: Hold::FOLLOWS,
        ..COUNT_ONLY
    };
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(2);
    admitted.admit(
        "adm-a",
        (i32::MIN, -1),
        vec![load_limit(&terms, 12.0, Some(&tally))],
        following,
        [0],
    );
    admitted.admit(
        "adm-b",
        (i32::MIN, -1),
        vec![load_limit(&terms, 12.0, Some(&tally))],
        following,
        [1],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");

    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
    let id_a = worker_id(&*worker_a);
    let id_b = worker_id(&*worker_b);
    let send_to = |id: WorkerId, at: Instant| {
        let lease = Lease {
            issued_micros: clock.micros(at),
            ..Lease::default()
        };
        let target = Target {
            id,
            ..Target::default()
        };
        for _ in 0..7 {
            tally.dispatched(&lease, &target, Side::Single, 0, || true);
        }
    };
    admitted.turn(|| 1, &clock, t0);
    send_to(id_a, t0 + Duration::from_millis(1));
    send_to(id_b, t0 + Duration::from_millis(1));
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t0);
    admitted.swept(&clock, t0);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false),
        "7 sends are under ceiling 12 at 1 host"
    );

    let t1 = t0 + Duration::from_millis(10);
    admitted.turn(|| 2, &clock, t1);
    let restates_a_before = restate_count(&admitted, &lim_a, id_a);

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t1);

    assert_eq!(
        restate_count(&admitted, &lim_a, id_a),
        restates_a_before,
        "joining model-b must not restate model-a"
    );
    assert!(
        admitted.kept.lock().share_changed,
        "join must leave share_changed set for untouched workers until sweep"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(true),
        "joining worker immediately uses the 2-host share (ceiling 6)"
    );

    admitted.swept(&clock, t1 + Duration::from_secs(1));
    assert!(!admitted.kept.lock().share_changed);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true),
        "sweep restates untouched model-a under the 2-host share"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn joining_a_shared_worker_updates_senders_and_latches_both_admissions() {
    const WORKERS: usize = 16;
    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..WORKERS)
        .map(|at| {
            let w = ready_worker(&format!("http://shared-{at}:8000"), MODEL);
            assert!(registry.register(Arc::clone(&w)).is_some());
            w
        })
        .collect();
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&terms, 5.0, Some(&tally))],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");

    let list_a: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    assert!(lim_a.open());

    let before_rest: Vec<u32> = ids_a[1..]
        .iter()
        .map(|&id| restate_count(&admitted, &lim_a, id))
        .collect();

    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&workers[0], 0, &QueuedSample(6), t1);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    admitted.staffed(
        &lim_b,
        0,
        (&list_b, &ids_a[..1], None),
        Some(&s1),
        &clock,
        t1,
    );

    let restated_others = ids_a[1..]
        .iter()
        .zip(&before_rest)
        .filter(|(&id, &prev)| restate_count(&admitted, &lim_a, id) != prev)
        .count();
    assert_eq!(restated_others, 0);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true)
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (ids_a[0], 0)),
        Some(true)
    );
    assert!(!lim_b.open(), "adm-b's sole worker is overloaded");
    assert!(lim_a.open(), "adm-a's remaining workers have room");
    let m_a = admitted
        .member_of(&lim_a, 0, (ids_a[0], 0))
        .expect("member in adm-a");
    let m_b = admitted
        .member_of(&lim_b, 0, (ids_a[0], 0))
        .expect("member in adm-b");
    assert_eq!(m_a.memberships.load(Relaxed), 2);
    assert_eq!(m_b.memberships.load(Relaxed), 2);
}

#[test]
fn joining_rebind_with_fewer_ranks_removes_stale_rank_senders() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "ranked",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("ranked");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let wide = ranked("http://ranks:8000", None, Some(4));
    let id = worker_id(&*wide);
    let list_wide: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    admitted.staffed(&limits, 0, (&list_wide, &[id], None), None, &clock, now);
    for rank in 0..4 {
        assert!(admitted.member_of(&limits, 0, (id, rank)).is_some());
    }

    let narrow = ranked("http://ranks:8000", None, Some(2));
    let list_narrow: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&narrow)]);
    admitted.staffed(&limits, 0, (&list_narrow, &[id], None), None, &clock, now);
    for rank in 0..2 {
        assert!(admitted.member_of(&limits, 0, (id, rank)).is_some());
    }
    for rank in 2..4 {
        assert!(
            admitted.member_of(&limits, 0, (id, rank)).is_none(),
            "stale rank {rank} must be removed from senders on rebind"
        );
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn joining_with_expired_worker_on_other_model_keeps_valid_through_due() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = ready_worker("http://exp-a:8000", MODEL);
    let worker_b = ready_worker("http://exp-b:8000", "model-b");
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker_a, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        let rule = expiring_queued_rule(&mut admitted, 5.0);
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");

    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
    let id_a = worker_id(&*worker_a);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t0);
    let restates_a = restate_count(&admitted, &lim_a, id_a);

    let t_past = t0 + MAX_AGE + Duration::from_millis(10);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t_past);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    let id_b = worker_id(&*worker_b);
    admitted.staffed(
        &lim_b,
        0,
        (&list_b, &[id_b], None),
        Some(&s1),
        &clock,
        t_past,
    );

    assert_eq!(
        restate_count(&admitted, &lim_a, id_a),
        restates_a,
        "joining model-b must not restate model-a even when model-a is due"
    );
    assert!(
        admitted.valid_through.load(Relaxed) <= clock.micros(t0 + MAX_AGE),
        "valid_through must stay due for model-a's expired worker"
    );

    admitted.refresh(&clock, t_past);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true),
        "refresh still expires model-a's aged signal"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(false),
        "model-b's fresh signal remains valid"
    );
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn cost_of_joining_one_list_across_fleet_sizes() {
    const MAX_REPEATS: usize = 128;
    let mut out = std::io::stdout();
    let sizes: Vec<usize> = std::env::var("SMG_JOIN_FLEET_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or_else(|| vec![8, 64, 512, 2048], |n| vec![n]);
    let repeats: usize = std::env::var("SMG_JOIN_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    assert!(repeats <= MAX_REPEATS, "SMG_JOIN_REPEATS <= {MAX_REPEATS}");
    for existing in sizes {
        let models = (existing / 8).max(1);
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "pool",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [0],
        );
        let clock = DecisionClock::new();
        let now = Instant::now();
        let empty_loads = LoadSnapshot::from_loads_for_test(Default::default());
        let mut kept_lists = Vec::with_capacity(models);
        let mut seeded = 0usize;
        for m in 0..models {
            let lim = admitted
                .load_limits(0, &format!("seed-{m}"))
                .expect("seed model");
            let take = (existing - seeded).min(8);
            let list: Arc<[Arc<dyn Worker>]> = (0..take)
                .map(|i| ready_worker(&format!("http://seed-{m}-{i}:8000"), &format!("seed-{m}")))
                .collect();
            let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
            admitted.staffed(
                &lim,
                0,
                (&list, &*ids, None),
                Some(&empty_loads),
                &clock,
                now,
            );
            kept_lists.push(list);
            seeded += take;
        }
        let joining: Vec<_> = (0..MAX_REPEATS)
            .map(|r| {
                let model = format!("join-{r}");
                let w = ready_worker(&format!("http://join-{r}:8000"), &model);
                let id = worker_id(&*w);
                let list: Arc<[Arc<dyn Worker>]> = Arc::from([w]);
                (model, list, [id])
            })
            .collect();

        let start = Instant::now();
        for (model, list, ids) in &joining[..repeats] {
            let lim = admitted.load_limits(0, model).expect("join model");
            let woke =
                admitted.staffed(&lim, 0, (list, ids, None), Some(&empty_loads), &clock, now);
            std::hint::black_box((lim, woke));
        }
        let elapsed = start.elapsed();
        let per_join = elapsed / u32::try_from(repeats.max(1)).expect("repeats");
        writeln!(
            out,
            "JOIN-COST | existing={existing} models={models} | joins={repeats} | total={elapsed:?} | per_join={per_join:?}"
        )
        .expect("stdout");
        drop((joining, kept_lists));
    }
}

#[test]
fn no_dead_list_join_and_sweep_store_the_same_members_state() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pool",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("pool");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&limits, 0, (&empty, &[], None), None, &clock, now);
    assert_eq!(limits.members[0].load(Relaxed), 1);

    let list_a: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|i| ready_worker(&format!("http://mem-a-{i}:8000"), MODEL))
        .collect();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    let list_b: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|i| ready_worker(&format!("http://mem-b-{i}:8000"), MODEL))
        .collect();
    let ids_b: Vec<_> = list_b.iter().map(|w| worker_id(&**w)).collect();

    admitted.staffed(&limits, 0, (&list_a, &*ids_a, None), None, &clock, now);
    admitted.staffed(&limits, 0, (&list_b, &*ids_b, None), None, &clock, now);
    let after_join = limits.members[0].load(Relaxed);

    admitted.swept(&clock, now + Duration::from_secs(1));
    let after_sweep = limits.members[0].load(Relaxed);
    assert_eq!(
        after_join, after_sweep,
        "join without dead lists and sweep must store the same members state"
    );
    assert_eq!(after_join, 2);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn pruning_a_delayed_list_restores_the_surviving_worker_and_reads_its_report() {
    let registry = Arc::new(WorkerRegistry::new());
    let current = ready_worker("http://delayed-0:8000", MODEL);
    let other = ready_worker("http://delayed-1:8000", MODEL);
    let delayed = ready_worker("http://delayed-0:8000", MODEL);
    assert!(registry.register(Arc::clone(&current)).is_some());
    assert!(registry.register(Arc::clone(&other)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&current, 0, &QueuedSample(6), t0);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pool",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("pool");
    let id_0 = worker_id(&*current);
    let id_1 = worker_id(&*other);

    let list_current: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&current)]);
    admitted.staffed(
        &limits,
        0,
        (&list_current, &[id_0], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (id_0, 0)),
        Some(true)
    );

    let list_delayed: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&delayed)]);
    admitted.staffed(&limits, 0, (&list_delayed, &[id_0], None), None, &clock, t0);
    assert!(admitted
        .kept
        .lock()
        .workers
        .get(&(id_0, 0))
        .expect("bound")
        .holds(&delayed));
    drop(list_delayed);

    let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(
        &limits,
        0,
        (&list_other, &[id_1], None),
        Some(&s0),
        &clock,
        t0,
    );

    assert!(
        admitted
            .kept
            .lock()
            .workers
            .get(&(id_0, 0))
            .expect("bound")
            .holds(&current),
        "pruning a dead list must rebind to the pool's surviving registration"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (id_0, 0)),
        Some(true),
        "restored worker must read its report without waiting for sweep"
    );
    assert!(index_matches_bindings(&admitted));
}

#[test]
fn retiring_a_wide_binding_preserves_a_pinned_rank_senders_entry() {
    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let wide = ranked("http://overlap:8000", None, Some(4));
    let pinned2 = ranked("http://overlap:8000", Some(2), None);
    let pinned3 = ranked("http://overlap:8000", Some(3), None);
    let other_a = ready_worker("http://overlap-other-a:8000", MODEL);
    let other_b = ready_worker("http://overlap-other-b:8000", "model-b");
    let id = worker_id(&*wide);

    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id], None), None, &clock, now);
    drop(list_a);

    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pinned2)]);
    admitted.staffed(&lim_b, 0, (&list_b, &[id], None), None, &clock, now);
    assert!(admitted.member_of(&lim_b, 0, (id, 2)).is_some());

    let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other_a)]);
    let id_oa = worker_id(&*other_a);
    admitted.staffed(&lim_a, 0, (&list_a2, &[id_oa], None), None, &clock, now);

    let member_b = admitted
        .member_of(&lim_b, 0, (id, 2))
        .expect("retiring wide binding must preserve pinned rank 2 sender");
    for rank in [0, 1, 3] {
        assert!(admitted.member_of(&lim_a, 0, (id, rank)).is_none());
    }
    admitted.sent(
        id,
        2,
        Part {
            tokens: 1,
            uncached: 0,
        },
    );
    assert_eq!(member_b.load.sent.requests.load(Relaxed), 1);

    let list_a3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pinned3)]);
    admitted.staffed(&lim_a, 0, (&list_a3, &[id], None), None, &clock, now);
    admitted.staffed(&lim_c, 0, (&list_c, &[id], None), None, &clock, now);
    drop(list_b);
    let list_b2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other_b)]);
    let id_ob = worker_id(&*other_b);
    admitted.staffed(&lim_b, 0, (&list_b2, &[id_ob], None), None, &clock, now);

    assert!(
        admitted.member_of(&lim_a, 0, (id, 2)).is_some(),
        "retiring pinned rank 2 must restore surviving wide owner at rank 2"
    );
    assert!(
        admitted.member_of(&lim_c, 0, (id, 3)).is_some(),
        "restoring wide owner at rank 2 must not clobber pinned rank 3"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retrying_an_interrupted_join_publishes_senders_for_earlier_workers() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = ready_worker("http://retry-a:8000", MODEL);
    let worker_b = ready_worker("http://retry-b:8000", MODEL);
    assert!(registry.register(Arc::clone(&worker_a)).is_some());
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker_a, 0, &QueuedSample(6), t0);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let id_a = worker_id(&*worker_a);
    let id_b = worker_id(&*worker_b);

    {
        let mut kept = admitted.kept.lock();
        let mut incoming = Held::of(&worker_a);
        index_url(&mut kept.by_url, &incoming.filed, (id_a, 0));
        incoming.join(&lim_a, 0, (id_a, 0), None);
        kept.workers.insert((id_a, 0), incoming);
    }

    let list_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]);
    admitted.staffed(
        &lim_a,
        0,
        (&list_ab, &[id_a, id_b], None),
        Some(&s0),
        &clock,
        t0,
    );

    let member_a = admitted
        .member_of(&lim_a, 0, (id_a, 0))
        .expect("retry after interrupted join must publish worker A's sender");
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true)
    );
    admitted.sent(
        id_a,
        0,
        Part {
            tokens: 1,
            uncached: 0,
        },
    );
    assert_eq!(member_a.load.sent.requests.load(Relaxed), 1);

    let wide = ranked("http://retry-ranks:8000", None, Some(4));
    let narrow = ranked("http://retry-ranks:8000", None, Some(2));
    let id_r = worker_id(&*wide);
    let list_wide: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    admitted.staffed(&lim_b, 0, (&list_wide, &[id_r], None), None, &clock, t0);
    {
        let mut kept = admitted.kept.lock();
        let super::super::Kept {
            workers,
            by_url,
            expiries,
            ..
        } = &mut *kept;
        let held = workers.get_mut(&(id_r, 0)).expect("wide held");
        let _old = rebind_held(held, &narrow, (id_r, 0), None, by_url, expiries);
    }
    let list_narrow: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&narrow)]);
    admitted.staffed(&lim_b, 0, (&list_narrow, &[id_r], None), None, &clock, t0);
    assert!(admitted.member_of(&lim_b, 0, (id_r, 1)).is_some());
    assert!(
        admitted.member_of(&lim_b, 0, (id_r, 2)).is_none(),
        "retry after interrupted rebind must remove stale shrunk ranks"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn joining_a_worker_after_batch_refresh_leaves_stale_expiries_for_sweep() {
    const EXISTING: usize = 32;
    let registry = Arc::new(WorkerRegistry::new());
    let workers_a: Vec<Arc<dyn Worker>> = (0..EXISTING)
        .map(|at| {
            let w = ready_worker(&format!("http://batch-exp-{at}:8000"), MODEL);
            assert!(registry.register(Arc::clone(&w)).is_some());
            w
        })
        .collect();
    let worker_b = ready_worker("http://batch-exp-b:8000", "model-b");
    assert!(registry.register(Arc::clone(&worker_b)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for worker in &workers_a {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
        let rule = expiring_queued_rule(&mut admitted, 5.0);
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");

    let list_a: Arc<[Arc<dyn Worker>]> = workers_a.into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

    let t1 = t0 + MAX_AGE + Duration::from_millis(10);
    admitted.refresh(&clock, t1);
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
    assert_eq!(admitted.kept.lock().expiries.len(), EXISTING);

    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t1);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    let id_b = worker_id(&*worker_b);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s1), &clock, t1);

    assert_eq!(
        admitted.kept.lock().expiries.len(),
        EXISTING + 1,
        "one-worker join must not drain stale refresh expiries under the admission lock"
    );
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t1 + MAX_AGE));

    admitted.swept(&clock, t1 + Duration::from_secs(1));
    assert_eq!(admitted.kept.lock().expiries.len(), 1);
}
