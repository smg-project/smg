//! List joins stay scoped to the joining list's model and workers.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    io::Write as _,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{
            AtomicBool, AtomicU8, AtomicUsize,
            Ordering::{Relaxed, SeqCst},
        },
        Arc,
    },
    time::{Duration, Instant},
};

use axum::{routing::get, Json, Router};
use smg_worker::{
    identity::{
        basic::{RequestCompletionSink, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadCursor, LoadSnapshot, LoadUpdate},
    test_support::{
        counting_url_reads, panicking_reads, ready_worker, without_runtime_state, LoadReaders,
        WorkerMonitor, WorkerRegistry, PANIC_ROUTING_STATE,
    },
    worker::{NamedValue, WorkerStatus},
};
use tokio::{net::TcpListener, task::JoinSet};

use super::{
    super::{
        at_the_in_flight_read, booked::Key as BookedKey, put_out::Carried, uncounted_bit,
        BandTerms, DeferredDrops, Held, OVER_MASK, UNREPORTED,
    },
    at_the_rejudge, expiring_queued_rule,
    index::index_matches_bindings,
    load_limit, load_panics, look, on_join_runtime_state, ranked, worker_id, Admitted, BandEntries,
    DecisionClock, Hold, IncrementalSink, Lease, LoadLimitRule, LoadLimits, Part, QueuedSample,
    Role, Side, SignalSample, Target, WorkerId, WorkerVerdict, COUNT_ONLY, DECODES, FIRST, MAX_AGE,
    MODEL, QUEUED,
};
use crate::{
    document::spec::QueueOrder,
    load::signals::SignalColumn,
    stages::cost_terms::CostTerm,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

type HeldOfStep = Rc<dyn Fn(&dyn Worker)>;

thread_local! {
    static HELD_OF_STEP: RefCell<Option<HeldOfStep>> = const { RefCell::new(None) };
    static PROVENANCE_PROBES: Cell<usize> = const { Cell::new(0) };
    static PENDING_RETRY_PROBES: Cell<usize> = const { Cell::new(0) };
    static RETRY_CLEANUP_PROBES: Cell<usize> = const { Cell::new(0) };
    static SCOPE_KEY_VISITS: Cell<usize> = const { Cell::new(0) };
    static RESTAFF_LIST_PROBES: Cell<usize> = const { Cell::new(0) };
    static STAGED_RETIRED_PROBES: Cell<usize> = const { Cell::new(0) };
    static POOL_LIST_PROBES: Cell<usize> = const { Cell::new(0) };
    static STAGED_REVAL_PROBES: Cell<usize> = const { Cell::new(0) };
    static UNWIND_KNOWN_PROBES: Cell<usize> = const { Cell::new(0) };
    static PARKED_LIVE_PROBES: Cell<usize> = const { Cell::new(0) };
    static PRE_READ_CLONES: Cell<usize> = const { Cell::new(0) };
}

pub(in crate::engine::framework::admission) fn count_provenance_probe() {
    PROVENANCE_PROBES.with(|count| count.set(count.get() + 1));
}

fn provenance_probes(f: impl FnOnce()) -> usize {
    PROVENANCE_PROBES.with(|count| count.set(0));
    f();
    PROVENANCE_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_pending_retry_probe() {
    PENDING_RETRY_PROBES.with(|count| count.set(count.get() + 1));
}

fn pending_retry_probes(f: impl FnOnce()) -> usize {
    PENDING_RETRY_PROBES.with(|count| count.set(0));
    f();
    PENDING_RETRY_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_retry_cleanup_probe() {
    RETRY_CLEANUP_PROBES.with(|count| count.set(count.get() + 1));
}

fn retry_cleanup_probes(f: impl FnOnce()) -> usize {
    RETRY_CLEANUP_PROBES.with(|count| count.set(0));
    f();
    RETRY_CLEANUP_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_scope_key_visit() {
    SCOPE_KEY_VISITS.with(|count| count.set(count.get() + 1));
}

fn scope_key_visits(f: impl FnOnce()) -> usize {
    SCOPE_KEY_VISITS.with(|count| count.set(0));
    f();
    SCOPE_KEY_VISITS.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_restaff_list_probe() {
    RESTAFF_LIST_PROBES.with(|count| count.set(count.get() + 1));
}

fn restaff_list_probes(f: impl FnOnce()) -> usize {
    RESTAFF_LIST_PROBES.with(|count| count.set(0));
    f();
    RESTAFF_LIST_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_staged_retired_probe() {
    STAGED_RETIRED_PROBES.with(|count| count.set(count.get() + 1));
}

fn staged_retired_probes(f: impl FnOnce()) -> usize {
    STAGED_RETIRED_PROBES.with(|count| count.set(0));
    f();
    STAGED_RETIRED_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_pool_list_probe() {
    POOL_LIST_PROBES.with(|count| count.set(count.get() + 1));
}

fn pool_list_probes(f: impl FnOnce()) -> usize {
    POOL_LIST_PROBES.with(|count| count.set(0));
    f();
    POOL_LIST_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_staged_reval_probe() {
    STAGED_REVAL_PROBES.with(|count| count.set(count.get() + 1));
}

fn staged_reval_probes(f: impl FnOnce()) -> usize {
    STAGED_REVAL_PROBES.with(|count| count.set(0));
    f();
    STAGED_REVAL_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_unwind_known_probe() {
    UNWIND_KNOWN_PROBES.with(|count| count.set(count.get() + 1));
}

fn unwind_known_probes(f: impl FnOnce()) -> usize {
    UNWIND_KNOWN_PROBES.with(|count| count.set(0));
    f();
    UNWIND_KNOWN_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_parked_live_probe() {
    PARKED_LIVE_PROBES.with(|count| count.set(count.get() + 1));
}

fn parked_live_probes(f: impl FnOnce()) -> usize {
    PARKED_LIVE_PROBES.with(|count| count.set(0));
    f();
    PARKED_LIVE_PROBES.with(Cell::get)
}

pub(in crate::engine::framework::admission) fn count_pre_read_clone() {
    PRE_READ_CLONES.with(|count| count.set(count.get() + 1));
}

fn pre_read_clones(f: impl FnOnce()) -> usize {
    PRE_READ_CLONES.with(|count| count.set(0));
    f();
    PRE_READ_CLONES.with(Cell::get)
}

struct HeldOfHookGuard;

impl Drop for HeldOfHookGuard {
    fn drop(&mut self) {
        HELD_OF_STEP.with(|slot| *slot.borrow_mut() = None);
    }
}

fn on_held_of(step: impl Fn(&dyn Worker) + 'static) -> HeldOfHookGuard {
    HELD_OF_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    HeldOfHookGuard
}

pub(in crate::engine::framework::admission) fn run_held_of_step(worker: &dyn Worker) {
    let step = HELD_OF_STEP.with(|slot| slot.borrow().clone());
    if let Some(step) = step {
        step(worker);
    }
}

fn restate_count(admitted: &Admitted, limits: &Arc<LoadLimits>, id: WorkerId) -> u32 {
    admitted
        .member_of(limits, 0, (id, 0))
        .expect("worker stands in admission")
        .load
        .restating
        .load(Relaxed)
}

fn assert_kept_invariants(admitted: &Admitted) {
    assert!(index_matches_bindings(admitted), "by_url matches workers");
    let kept = admitted.kept.lock();
    let mut expected_deadlines: BTreeMap<u64, u32> = BTreeMap::new();
    for held in kept.workers.values() {
        if held.valid_through != u64::MAX {
            *expected_deadlines.entry(held.valid_through).or_insert(0) += 1;
        }
    }
    assert_eq!(
        kept.live_deadlines, expected_deadlines,
        "live_deadlines must match finite Held::valid_through multiset"
    );
    let mut list_pairs = Vec::new();
    for (ki, known) in kept.known.iter().enumerate() {
        for (pool, lists) in known.lists.iter().enumerate() {
            for (lid, _, _, ks) in lists.iter() {
                for &k in ks {
                    list_pairs.push((ki, pool, *lid, k));
                }
            }
        }
    }
    let mut ref_pairs = Vec::new();
    for (&k, es) in &kept.key_lists {
        assert!(!es.is_empty(), "key_lists must not retain empty vecs");
        for &(ki, pool, lid, ..) in es.iter() {
            ref_pairs.push((ki, pool, lid, k));
        }
    }
    list_pairs.sort_unstable_by_key(|&(ki, p, lid, (id, r))| (ki, p, lid, id.0, r));
    ref_pairs.sort_unstable_by_key(|&(ki, p, lid, (id, r))| (ki, p, lid, id.0, r));
    assert_eq!(
        ref_pairs, list_pairs,
        "key_lists provenance must stay 1-to-1 with Known::lists"
    );
    let mut expected_retry = Vec::new();
    for &k in kept.retry.keys.keys() {
        let held = kept
            .workers
            .get(&k)
            .expect("retry key must exist in workers");
        let mut nums: Vec<u64> = held.of.iter().map(|m| m.load_limits.number()).collect();
        nums.sort_unstable();
        nums.dedup();
        for num in nums {
            expected_retry.push((num, k));
        }
    }
    let mut actual_retry = Vec::new();
    for (&num, ks) in &kept.retry.by_limits {
        assert!(!ks.is_empty(), "retry.by_limits must not retain empty sets");
        for &k in ks {
            actual_retry.push((num, k));
        }
    }
    expected_retry.sort_unstable_by_key(|&(n, (id, r))| (n, id.0, r));
    actual_retry.sort_unstable_by_key(|&(n, (id, r))| (n, id.0, r));
    assert_eq!(
        actual_retry, expected_retry,
        "retry.by_limits must stay 1-to-1 with retry.keys x Held::of"
    );
}

#[derive(Debug)]
struct DropPanicSink {
    armed: Arc<AtomicBool>,
    fired: Arc<AtomicBool>,
}

impl RequestCompletionSink for DropPanicSink {
    fn request_completed(&self, _worker: &dyn Worker) {}
}

impl Drop for DropPanicSink {
    fn drop(&mut self) {
        if self.armed.load(SeqCst) {
            self.fired.store(true, SeqCst);
            panic!("worker drop panic");
        }
    }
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
    assert_kept_invariants(&admitted);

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
    assert_kept_invariants(&admitted);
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
    assert_kept_invariants(&admitted);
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
        Some(false)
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
        Some(true)
    );

    admitted.swept(&clock, t1 + Duration::from_secs(1));
    assert!(!admitted.kept.lock().share_changed);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true)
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
    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-solo")] {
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
    let lim_solo = admitted.load_limits(2, "model-solo").expect("adm-solo");

    let list_a: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let ids_a: Vec<_> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&lim_a, 0, (&list_a, &*ids_a, None), Some(&s0), &clock, t0);
    let list_solo: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    admitted.staffed(
        &lim_solo,
        0,
        (&list_solo, &ids_a[..1], None),
        Some(&s0),
        &clock,
        t0,
    );
    assert!(lim_a.open());
    assert!(lim_solo.open());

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
    assert!(!lim_b.open(), "adm-b's sole worker is overloaded");
    assert!(
        !lim_solo.open(),
        "touched admission whose only worker is shared must close its latch"
    );
    assert!(lim_a.open(), "adm-a's remaining workers have room");
    assert_eq!(
        admitted
            .member_of(&lim_a, 0, (ids_a[0], 0))
            .expect("a")
            .memberships
            .load(Relaxed),
        3
    );
    assert_eq!(
        admitted
            .member_of(&lim_b, 0, (ids_a[0], 0))
            .expect("b")
            .memberships
            .load(Relaxed),
        3
    );
    assert_kept_invariants(&admitted);
    drop((list_a, list_b, list_solo));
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
        assert!(admitted.member_of(&limits, 0, (id, rank)).is_none());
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

    assert_eq!(restate_count(&admitted, &lim_a, id_a), restates_a);
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t0 + MAX_AGE));

    admitted.refresh(&clock, t_past);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true)
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(false)
    );
    assert_kept_invariants(&admitted);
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
    let (id_0, id_1) = (worker_id(&*current), worker_id(&*other));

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

    let list_delayed: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&delayed)]);
    admitted.staffed(&limits, 0, (&list_delayed, &[id_0], None), None, &clock, t0);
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

    assert!(admitted.kept.lock().workers[&(id_0, 0)].holds(&current));
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, (id_0, 0)),
        Some(true)
    );
    assert_kept_invariants(&admitted);
    drop((list_current, list_other));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn pruning_a_delayed_list_does_not_rebind_another_admissions_newer_worker() {
    let registry = Arc::new(WorkerRegistry::new());
    let old = ready_worker("http://cross-restore-0:8000", MODEL);
    let current = ready_worker("http://cross-restore-0:8000", "model-b");
    let other = ready_worker("http://cross-restore-1:8000", MODEL);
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
    let (id, id_other) = (worker_id(&*old), worker_id(&*other));

    let l1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&old)]);
    let l2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&old)]);
    admitted.staffed(&lim_a, 0, (&l1, &[id], None), None, &clock, t0);
    admitted.staffed(&lim_a, 0, (&l2, &[id], None), None, &clock, t0);

    let l3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&current)]);
    admitted.staffed(&lim_b, 0, (&l3, &[id], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);

    drop(l1);
    let l4: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(&lim_a, 0, (&l4, &[id_other], None), Some(&s0), &clock, t0);

    assert!(
        admitted.kept.lock().workers[&(id, 0)].holds(&current),
        "pruning pool A must not replace another admission's live registration"
    );
    let t1 = t0 + Duration::from_secs(1);
    monitor.apply_pushed_load(&current, 0, &QueuedSample(1), t1);
    monitor.flush_pushed_for_test();
    admitted.reported(&monitor.load_snapshot(), &clock, t1);
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(false)
    );
    assert_kept_invariants(&admitted);
    drop((l2, l3, l4));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn pruning_restores_shared_key_when_no_live_list_names_departed_object() {
    let registry = Arc::new(WorkerRegistry::new());
    let cur = ready_worker("http://shared-restore-0:8000", MODEL);
    let old = ready_worker("http://shared-restore-0:8000", MODEL);
    let other = ready_worker("http://shared-restore-1:8000", MODEL);
    assert!(registry.register(Arc::clone(&cur)).is_some());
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
    monitor.apply_pushed_load(&cur, 0, &QueuedSample(6), t0);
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
    let (id, id_other) = (worker_id(&*cur), worker_id(&*other));

    let la_cur: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&cur)]);
    let lb_cur: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&cur)]);
    admitted.staffed(&lim_a, 0, (&la_cur, &[id], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&lb_cur, &[id], None), Some(&s0), &clock, t0);

    let la_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&old)]);
    admitted.staffed(&lim_a, 0, (&la_old, &[id], None), None, &clock, t0);
    assert!(admitted.kept.lock().workers[&(id, 0)].holds(&old));
    drop(la_old);

    let la_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(
        &lim_a,
        0,
        (&la_other, &[id_other], None),
        Some(&s0),
        &clock,
        t0,
    );

    assert!(
        admitted.kept.lock().workers[&(id, 0)].holds(&cur),
        "when no live list in any pool names the departed object, pruning must restore cur"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );
    assert_eq!(
        admitted
            .verdicts(&lim_b, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );
    assert_kept_invariants(&admitted);
    drop((la_cur, lb_cur, la_other));
}

#[test]
fn pruning_does_not_upgrade_surviving_lists_or_leak_liveness_across_deferred_drops() {
    #[derive(Debug)]
    struct CheckUnlocked {
        admitted: &'static Admitted,
        saw_unlocked: Arc<AtomicBool>,
        saw_locked: Arc<AtomicBool>,
    }

    impl RequestCompletionSink for CheckUnlocked {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for CheckUnlocked {
        fn drop(&mut self) {
            if self.admitted.kept.is_locked() {
                self.saw_locked.store(true, SeqCst);
            } else {
                self.saw_unlocked.store(true, SeqCst);
            }
        }
    }

    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pool",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let admitted: &'static Admitted = Box::leak(Box::new(admitted));
    let lim = admitted.load_limits(0, MODEL).expect("pool");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let cur = ready_worker("http://no-upg-0:8000", MODEL);
    let excluded = ready_worker("http://no-upg-exc:8000", MODEL);
    let del = ready_worker("http://no-upg-0:8000", MODEL);
    let other = ready_worker("http://no-upg-1:8000", MODEL);
    let (id_cur, id_exc, id_other) = (worker_id(&*cur), worker_id(&*excluded), worker_id(&*other));

    let saw_unlocked = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    cur.set_completion_sink(Some(Arc::new(CheckUnlocked {
        admitted,
        saw_unlocked: Arc::clone(&saw_unlocked),
        saw_locked: Arc::clone(&saw_locked),
    })));

    let l_surv: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&cur), Arc::clone(&excluded)]);
    let weak_surv = Arc::downgrade(&l_surv);
    drop((cur, excluded));
    admitted.staffed(
        &lim,
        0,
        (&l_surv, &[id_cur, id_exc], Some(&[0])),
        None,
        &clock,
        now,
    );

    let l_del: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&del)]);
    admitted.staffed(&lim, 0, (&l_del, &[id_cur], None), None, &clock, now);
    drop(l_del);

    let observed_strong = Arc::new(AtomicUsize::new(0));
    let observed_hook = Arc::clone(&observed_strong);
    let weak_hook = weak_surv.clone();
    let _hook = on_held_of(move |w| {
        if w.url() == "http://no-upg-0:8000" {
            observed_hook.store(weak_hook.strong_count(), SeqCst);
        }
    });

    let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    let mut drops = DeferredDrops::default();
    admitted.staffed_into(
        &lim,
        0,
        (&l_other, &[id_other], None),
        None,
        (&clock, now),
        &mut drops,
    );
    drop(_hook);

    assert_eq!(
        observed_strong.load(SeqCst),
        1,
        "pruning must not upgrade surviving Workers slices"
    );

    // Host releases l_surv while DeferredDrops still stands (as across ticket wakes).
    drop(l_surv);
    assert_eq!(
        weak_surv.strong_count(),
        0,
        "DeferredDrops must not keep a host-dropped surviving list alive"
    );
    let _sweep_drops = admitted.swept(&clock, now + Duration::from_secs(1));
    assert!(
        admitted.member_of(&lim, 0, (id_cur, 0)).is_none(),
        "concurrent sweep must see the discarded list as dead while DeferredDrops stands"
    );
    drop((drops, _sweep_drops));
    assert!(!saw_locked.load(SeqCst), "worker must not drop locked");
    assert!(saw_unlocked.load(SeqCst), "worker must drop unlocked");
    drop(l_other);
}

#[test]
fn two_panicking_workers_with_overlapping_dead_list_do_not_abort() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pool",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("pool");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let old1 = ready_worker("http://ov-panic-1:8000", MODEL);
    let old2 = ready_worker("http://ov-panic-2:8000", MODEL);
    let (id1, id2) = (worker_id(&*old1), worker_id(&*old2));
    let (armed1, fired1) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let (armed2, fired2) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    old1.set_completion_sink(Some(Arc::new(DropPanicSink {
        armed: Arc::clone(&armed1),
        fired: Arc::clone(&fired1),
    })));
    old2.set_completion_sink(Some(Arc::new(DropPanicSink {
        armed: Arc::clone(&armed2),
        fired: Arc::clone(&fired2),
    })));

    let old_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&old1), Arc::clone(&old2)]);
    admitted.staffed(&lim, 0, (&old_list, &[id1, id2], None), None, &clock, now);
    // Add an overlapping list that dies before the replacement join so dead-list pruning runs
    // over keys shared with `old_list`, while `old1` and `old2` stay bound until replaced.
    let del_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&old1), Arc::clone(&old2)]);
    admitted.staffed(&lim, 0, (&del_list, &[id1, id2], None), None, &clock, now);
    drop((del_list, old1, old2));

    let new1 = ready_worker("http://ov-panic-1:8000", MODEL);
    let new2 = ready_worker("http://ov-panic-2:8000", MODEL);
    let new_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&new1), Arc::clone(&new2)]);

    // Host drops its last reference to `old_list` during the joining pass's restate so
    // `DeferredDrops` becomes the last owner of both panicking workers.
    let drop_during_restate = RefCell::new(Some(old_list));
    look::at_the_look(move || {
        drop(drop_during_restate.borrow_mut().take());
    });
    armed1.store(true, SeqCst);
    armed2.store(true, SeqCst);
    let res = catch_unwind(AssertUnwindSafe(|| {
        admitted.staffed(
            &lim,
            0,
            (&new_list, &[id1, id2], None),
            None,
            &clock,
            now + Duration::from_secs(1),
        );
    }));
    look::at_the_look(|| {});
    armed1.store(false, SeqCst);
    armed2.store(false, SeqCst);

    assert!(res.is_err(), "first worker drop panic reaches caller");
    assert!(
        fired1.load(SeqCst) && fired2.load(SeqCst),
        "both panicking workers must drop individually without aborting"
    );
    assert_kept_invariants(&admitted);
    drop(new_list);
}

#[test]
fn concurrent_surviving_list_drop_during_empty_join_marks_pool_unstaffed() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pool",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("pool");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let cur1 = ready_worker("http://race-drop-1:8000", MODEL);
    let cur2 = ready_worker("http://race-drop-2:8000", MODEL);
    let del1 = ready_worker("http://race-drop-1:8000", MODEL);
    let del2 = ready_worker("http://race-drop-2:8000", MODEL);
    let (id1, id2) = (worker_id(&*cur1), worker_id(&*cur2));

    let l_surv: Arc<[Arc<dyn Worker>]> = Arc::from([cur1, cur2]);
    admitted.staffed(&lim, 0, (&l_surv, &[id1, id2], None), None, &clock, now);
    let l_del: Arc<[Arc<dyn Worker>]> = Arc::from([del1, del2]);
    admitted.staffed(&lim, 0, (&l_del, &[id1, id2], None), None, &clock, now);
    drop(l_del);

    // Host drops l_surv mid-prune during the first survivor's Held::of, so the second survivor
    // sees l_surv dead, restarts classification consistently, removes l_surv, and marks unstaffed.
    let surv_slot = Rc::new(RefCell::new(Some(l_surv)));
    let surv_hook = Rc::clone(&surv_slot);
    let _hook = on_held_of(move |_| {
        drop(surv_hook.borrow_mut().take());
    });

    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim, 0, (&empty, &[], None), None, &clock, now);
    drop(_hook);

    assert_eq!(
        lim.members[0].load(Relaxed),
        1,
        "empty join after concurrent drop of surviving list must mark pool unstaffed (1), not staffed (2)"
    );
    assert!(admitted.kept.lock().workers.is_empty());
    assert_kept_invariants(&admitted);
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

    let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other_a)]);
    admitted.staffed(
        &lim_a,
        0,
        (&list_a2, &[worker_id(&*other_a)], None),
        None,
        &clock,
        now,
    );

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
            output: 0,
        },
    );
    assert_eq!(member_b.load.sent.requests.load(Relaxed), 1);

    let list_a3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pinned3)]);
    admitted.staffed(&lim_a, 0, (&list_a3, &[id], None), None, &clock, now);
    admitted.staffed(&lim_c, 0, (&list_c, &[id], None), None, &clock, now);
    drop(list_b);
    let list_b2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other_b)]);
    admitted.staffed(
        &lim_b,
        0,
        (&list_b2, &[worker_id(&*other_b)], None),
        None,
        &clock,
        now,
    );

    assert!(admitted.member_of(&lim_a, 0, (id, 2)).is_some());
    assert!(admitted.member_of(&lim_c, 0, (id, 3)).is_some());
    assert_kept_invariants(&admitted);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retrying_an_interrupted_join_and_unrelated_join_recover_dirty_senders() {
    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "adm-a"), (1, "adm-b"), (2, "adm-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let wa = ready_worker("http://int-a:8000", MODEL);
    let wb = ready_worker("http://int-b:8000", MODEL);
    let wc = ready_worker("http://int-c:8000", "model-c");
    let (id_a, id_b, id_c) = (worker_id(&*wa), worker_id(&*wb), worker_id(&*wc));

    let list_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wa), Arc::clone(&wb)]);
    let failed = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|w| {
            if w.url() == "http://int-b:8000" {
                panic_any("simulated runtime_state panic on B");
            }
        });
        admitted.staffed(
            &lim_a,
            0,
            (&list_ab, &[id_a, id_b], None),
            None,
            &clock,
            now,
        );
    }));
    assert!(failed.is_err());
    assert!(
        !admitted.kept.lock().workers.contains_key(&(id_b, 0)),
        "vacant runtime_state panic must not leave an orphaned empty binding"
    );

    // An unrelated model joining reconciles carried dirty keys against live provenance: A has
    // no live list because list_ab unwound before recording, so A is retired rather than published.
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wc)]);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_c], None), None, &clock, now);
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        None,
        "unrelated join must retire carried dirty key with no live list provenance"
    );

    // Retrying list_ab publishes both A and B cleanly.
    admitted.staffed(
        &lim_a,
        0,
        (&list_ab, &[id_a, id_b], None),
        None,
        &clock,
        now,
    );
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false)
    );
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_b, 0)),
        Some(false)
    );

    // Unpublished pinned binding from an interrupted join must not suppress a live wide sender.
    let wide = ranked("http://unpub-wide:8000", None, Some(4));
    let pin2 = ranked("http://unpub-wide:8000", Some(2), None);
    let bad = ready_worker("http://unpub-bad:8000", "model-b");
    let (id_w, id_bad) = (worker_id(&*wide), worker_id(&*bad));
    let list_pin_bad: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&pin2), Arc::clone(&bad)]);
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|w| {
            if w.url() == "http://unpub-bad:8000" {
                panic_any("interrupted pinned join");
            }
        });
        admitted.staffed(
            &lim_b,
            0,
            (&list_pin_bad, &[id_w, id_bad], None),
            None,
            &clock,
            now,
        );
    }));
    let list_wide: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&wide)]);
    admitted.staffed(&lim_a, 0, (&list_wide, &[id_w], None), None, &clock, now);
    let m_wide = admitted
        .member_of(&lim_a, 0, (id_w, 2))
        .expect("wide binding must remain reachable at rank 2");
    admitted.sent(
        id_w,
        2,
        Part {
            tokens: 1,
            uncached: 0,
            output: 0,
        },
    );
    assert_eq!(m_wide.load.sent.requests.load(Relaxed), 1);
    drop((list_ab, list_c, list_wide));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retrying_an_interrupted_prune_restores_and_publishes_all_survivors() {
    for panic_in_runtime in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let cur1 = ready_worker("http://prune-retry-1:8000", MODEL);
        let cur2 = ready_worker("http://prune-retry-2:8000", MODEL);
        let del1 = ready_worker("http://prune-retry-1:8000", MODEL);
        let del2 = ready_worker("http://prune-retry-2:8000", MODEL);
        let other = ready_worker("http://prune-retry-3:8000", MODEL);
        assert!(registry.register(Arc::clone(&cur1)).is_some());
        assert!(registry.register(Arc::clone(&cur2)).is_some());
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
        monitor.apply_pushed_load(&cur1, 0, &QueuedSample(6), t0);
        monitor.apply_pushed_load(&cur2, 0, &QueuedSample(6), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let mut admitted = Admitted::new(1);
        let terms = if panic_in_runtime {
            vec![(QUEUED, 1.0), (CostTerm::InFlight, 1.0)]
        } else {
            vec![(QUEUED, 1.0)]
        };
        admitted.admit(
            "pool",
            (i32::MIN, -1),
            vec![load_limit(&terms, 5.0, None)],
            COUNT_ONLY,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pool");
        let (id1, id2, id3) = (worker_id(&*cur1), worker_id(&*cur2), worker_id(&*other));

        let l_cur: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&cur1), Arc::clone(&cur2)]);
        admitted.staffed(&lim, 0, (&l_cur, &[id1, id2], None), Some(&s0), &clock, t0);
        let l_del: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&del1), Arc::clone(&del2)]);
        admitted.staffed(&lim, 0, (&l_del, &[id1, id2], None), None, &clock, t0);
        drop(l_del);

        let seen = Arc::new(AtomicUsize::new(0));
        let seen_hook = Arc::clone(&seen);
        let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            if panic_in_runtime {
                let _hook = on_join_runtime_state(move |w| {
                    if w.url() != "http://prune-retry-3:8000" && seen_hook.fetch_add(1, SeqCst) == 1
                    {
                        panic_any("interrupted prune in runtime_state on second survivor");
                    }
                });
                admitted.staffed(&lim, 0, (&l_other, &[id3], None), Some(&s0), &clock, t0);
            } else {
                let _hook = on_held_of(move |w| {
                    if w.url() != "http://prune-retry-3:8000" && seen_hook.fetch_add(1, SeqCst) == 1
                    {
                        panic_any("interrupted prune in Held::of on second survivor");
                    }
                });
                admitted.staffed(&lim, 0, (&l_other, &[id3], None), Some(&s0), &clock, t0);
            }
        }));
        assert!(failed.is_err());

        // Before retry, neither dead list was removed nor earlier survivor retired.
        assert!(admitted.kept.lock().workers[&(id1, 0)].holds(&del1));
        assert!(admitted.kept.lock().workers[&(id2, 0)].holds(&del2));

        admitted.staffed(&lim, 0, (&l_other, &[id3], None), Some(&s0), &clock, t0);
        for (id, cur) in [(id1, &cur1), (id2, &cur2)] {
            assert!(admitted.kept.lock().workers[&(id, 0)].holds(cur));
            let member = admitted
                .member_of(&lim, 0, (id, 0))
                .expect("retry after interrupted prune must publish survivor sender");
            assert_eq!(
                admitted
                    .verdicts(&lim, Some(-100))
                    .overloaded(Role::Single, (id, 0)),
                Some(true)
            );
            admitted.sent(
                id,
                0,
                Part {
                    tokens: 1,
                    uncached: 0,
                    output: 0,
                },
            );
            assert_eq!(member.load.sent.requests.load(Relaxed), 1);
        }
        assert_kept_invariants(&admitted);
        drop((l_cur, l_other));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retiring_or_extending_earliest_deadline_after_refresh_avoids_needless_refresh() {
    const BRIEF_AGE: Duration = Duration::from_secs(2);
    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = ready_worker("http://live-dl-a:8000", MODEL);
    let worker_b = ready_worker("http://live-dl-b:8000", "model-b");
    let worker_c = ready_worker("http://live-dl-c:8000", "model-c");
    let worker_d = ready_worker("http://live-dl-d:8000", "model-d");
    for w in [&worker_a, &worker_b, &worker_c, &worker_d] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let brief_col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
    let held_col = SignalColumn::new("held", "tokens", 1, u32::try_from(MAX_AGE.as_millis()).ok());
    let mut admitted = Admitted::new(4);
    admitted.name_signals(&[brief_col.clone(), held_col.clone()]);
    let held_rule = || LoadLimitRule {
        signals: [(held_col.clone(), 1.0)].into_iter().collect(),
        ..load_limit(&[(QUEUED, 1.0)], 5.0, None)
    };
    let brief_rule = LoadLimitRule {
        signals: [(brief_col, 1.0)].into_iter().collect(),
        ..load_limit(&[], 10.0, None)
    };
    admitted.admit("adm-a", (i32::MIN, -1), vec![held_rule()], COUNT_ONLY, [0]);
    admitted.admit("adm-b", (i32::MIN, -1), vec![held_rule()], COUNT_ONLY, [1]);
    admitted.admit("adm-c", (i32::MIN, -1), vec![held_rule()], COUNT_ONLY, [2]);
    admitted.admit(
        "adm-d",
        (i32::MIN, -1),
        vec![held_rule(), brief_rule],
        COUNT_ONLY,
        [3],
    );
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let lim_c = admitted.load_limits(2, "model-c").expect("adm-c");
    let lim_d = admitted.load_limits(3, "model-d").expect("adm-d");

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let t_b = t0 + Duration::from_secs(2);
    let t_d = t0 + Duration::from_secs(4);
    let t_c = t0 + Duration::from_secs(5);
    monitor.apply_pushed_load(&worker_a, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t_b);
    monitor.apply_pushed_load(&worker_d, 0, &SignalSample(1, 2.0), t_d);
    monitor.apply_pushed_load(&worker_c, 0, &QueuedSample(1), t_c);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let (id_a, id_b, id_c, id_d) = (
        worker_id(&*worker_a),
        worker_id(&*worker_b),
        worker_id(&*worker_c),
        worker_id(&*worker_d),
    );
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_a)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_c)]);
    let list_d: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_d)]);
    admitted.staffed(&lim_a, 0, (&list_a, &[id_a], None), Some(&s0), &clock, t_c);
    admitted.staffed(&lim_b, 0, (&list_b, &[id_b], None), Some(&s0), &clock, t_c);
    admitted.staffed(&lim_c, 0, (&list_c, &[id_c], None), Some(&s0), &clock, t_c);
    admitted.staffed(&lim_d, 0, (&list_d, &[id_d], None), Some(&s0), &clock, t_c);
    admitted.reported(&s0, &clock, t_c);
    let d_before = admitted.kept.lock().workers[&(id_d, 0)].valid_through;
    assert!(
        d_before > clock.micros(t_c) && d_before <= clock.micros(t_d + BRIEF_AGE),
        "D must start on its brief deadline before refresh"
    );

    // Refresh expires D's brief signal (advancing D from t_d+2s to t_d+MAX_AGE) and A (t0+MAX_AGE),
    // leaving stale entries in `expiries` (preserving #12990) while advancing `live_deadlines`.
    let t_after_a = t0 + MAX_AGE + Duration::from_millis(10);
    assert!(t_after_a > t_d + BRIEF_AGE);
    admitted.refresh(&clock, t_after_a);
    let d_after = admitted.kept.lock().workers[&(id_d, 0)].valid_through;
    assert!(
        d_after > clock.micros(t_after_a) && d_after <= clock.micros(t_d + MAX_AGE),
        "refresh must advance D from its brief deadline to its longer deadline"
    );
    assert_eq!(admitted.kept.lock().expiries.len(), 4);
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t_b + MAX_AGE));

    // Extend B before any `reported` or `swept`: `expiries.first()` is still stale (D's old brief
    // or A's expired deadline), yet `valid_through` must advance to D's exact live successor
    // deadline (`t_d + MAX_AGE`), avoiding a needless fleet-wide refresh while not missing D!
    let t_due_b = t_b + MAX_AGE + Duration::from_millis(10);
    monitor.apply_pushed_load(&worker_b, 0, &QueuedSample(1), t_due_b);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let list_b2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_b)]);
    admitted.staffed(
        &lim_b,
        0,
        (&list_b2, &[id_b], None),
        Some(&s1),
        &clock,
        t_due_b,
    );

    assert_eq!(
        admitted.kept.lock().expiries.len(),
        4,
        "join must not drain stale refresh entries from expiries"
    );
    assert!(
        admitted.valid_through.load(Relaxed) > clock.micros(t_due_b),
        "extending B after refresh must advance valid_through past B's old due deadline"
    );
    assert!(
        admitted.valid_through.load(Relaxed) <= clock.micros(t_d + MAX_AGE),
        "valid_through must still track mixed-age D's live successor deadline"
    );

    // Retiring D via empty join on lim_d immediately advances valid_through to C's deadline.
    drop(list_d);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_d, 0, (&empty, &[], None), None, &clock, t_due_b);
    assert!(admitted.valid_through.load(Relaxed) > clock.micros(t_d + MAX_AGE));
    assert!(admitted.valid_through.load(Relaxed) <= clock.micros(t_c + MAX_AGE));
    assert_kept_invariants(&admitted);
    drop((list_a, list_b, list_b2, list_c));
}

#[test]
fn pruning_unobservable_worker_unindexes_kept_unobservable() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "unobs",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("unobs");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let w = without_runtime_state(ready_worker("http://unobs-prune:8000", MODEL));
    let id = worker_id(&*w);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), None, &clock, now);
    assert!(admitted
        .kept
        .lock()
        .unobservable
        .contains_key(&lim.number()));

    drop(list);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim, 0, (&empty, &[], None), None, &clock, now);

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = load_panics::on_worker_load(move |_| {
        reads_cb.fetch_add(1, SeqCst);
    });
    let _ = admitted.recheck_unobservable_in_flight(&lim);
    assert_eq!(reads.load(SeqCst), 0);
    assert!(!admitted
        .kept
        .lock()
        .unobservable
        .contains_key(&lim.number()));
    assert_kept_invariants(&admitted);
    drop(w);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn provenance_and_live_deadlines_match_state_across_joins_prunes_refreshes_and_sweeps() {
    let registry = Arc::new(WorkerRegistry::new());
    let w1 = ready_worker("http://inv-1:8000", MODEL);
    let w1_dup = ready_worker("http://inv-1:8000", MODEL);
    let w2 = ready_worker("http://inv-2:8000", "model-b");
    let w3 = ready_worker("http://inv-3:8000", "model-c");
    for w in [&w1, &w2, &w3] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(2);
    monitor.apply_pushed_load(&w1, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&w2, 0, &QueuedSample(1), t1);
    monitor.apply_pushed_load(&w3, 0, &QueuedSample(1), t1);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "a"), (1, "b"), (2, "c")] {
        let rule = expiring_queued_rule(&mut admitted, 5.0);
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [idx]);
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("a");
    let lim_b = admitted.load_limits(1, "model-b").expect("b");
    let lim_c = admitted.load_limits(2, "model-c").expect("c");
    let (id1, id2, id3) = (worker_id(&*w1), worker_id(&*w2), worker_id(&*w3));

    // Duplicate-key list deduplicates provenance (last worker wins) and retries are idempotent.
    let l_dup: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1_dup), Arc::clone(&w1)]);
    admitted.staffed(
        &lim_a,
        0,
        (&l_dup, &[id1, id1], None),
        Some(&s0),
        &clock,
        t1,
    );
    admitted.staffed(
        &lim_a,
        0,
        (&l_dup, &[id1, id1], None),
        Some(&s0),
        &clock,
        t1,
    );
    assert!(admitted.kept.lock().workers[&(id1, 0)].holds(&w1));
    assert_eq!(admitted.kept.lock().known[0].lists[0].len(), 1);
    assert_eq!(admitted.kept.lock().key_lists[&(id1, 0)].iter().count(), 1);
    assert_kept_invariants(&admitted);

    let l_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2)]);
    admitted.staffed(&lim_b, 0, (&l_b, &[id2], None), Some(&s0), &clock, t1);
    let l_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w3)]);
    admitted.staffed(&lim_c, 0, (&l_c, &[id3], None), Some(&s0), &clock, t1);
    assert_eq!(admitted.kept.lock().live_deadlines.values().sum::<u32>(), 3);
    assert_kept_invariants(&admitted);

    // Refresh expires w1 while w2 and w3 remain finite.
    let t_exp1 = t0 + MAX_AGE + Duration::from_millis(10);
    admitted.refresh(&clock, t_exp1);
    assert_eq!(admitted.kept.lock().live_deadlines.values().sum::<u32>(), 2);
    assert_kept_invariants(&admitted);

    // Prune a finite-deadline worker via empty join before hear_no_report.
    drop(l_b);
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    admitted.staffed(&lim_b, 0, (&empty, &[], None), None, &clock, t_exp1);
    assert_eq!(admitted.kept.lock().live_deadlines.values().sum::<u32>(), 1);
    assert_kept_invariants(&admitted);

    // Sweep retires a finite-deadline worker and decrements live_deadlines to empty.
    drop(l_c);
    admitted.swept(&clock, t_exp1 + Duration::from_millis(10));
    assert!(admitted.kept.lock().live_deadlines.is_empty());
    assert_kept_invariants(&admitted);

    // hear_no_report + reported keeps invariants across withdrawal to u64::MAX and cleanup.
    admitted.hear_no_report();
    assert_kept_invariants(&admitted);
    admitted.reported(&s0, &clock, t_exp1 + Duration::from_millis(20));
    assert_kept_invariants(&admitted);
    drop(l_dup);
    admitted.swept(&clock, t_exp1 + Duration::from_secs(1));
    assert_kept_invariants(&admitted);
    assert!(admitted.kept.lock().workers.is_empty());
    assert!(admitted.kept.lock().key_lists.is_empty());
    assert!(admitted.kept.lock().live_deadlines.is_empty());
    drop(Held::of(&w1));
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
        let models = existing.div_ceil(8).max(1);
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

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn decode_join_reopening_with_expired_prefill_cannot_book_pd_turn() {
    for reopen_existing in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let prefill = ready_worker("http://pd-prefill:8000", MODEL);
        let decode1 = ready_worker("http://pd-decode-1:8000", MODEL);
        let decode2 = ready_worker("http://pd-decode-2:8000", MODEL);
        for w in [&prefill, &decode1, &decode2] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&prefill, 0, &QueuedSample(1), t0);
        monitor.apply_pushed_load(&decode1, 0, &QueuedSample(6), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(1);
        admitted.name_signals(std::slice::from_ref(&held));
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            signals: [(held, 1.0)].into_iter().collect(),
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )
        };
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        admitted.admit(
            "pd",
            (i32::MIN, -1),
            vec![prefill_rule, decode_rule],
            enforce,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pd");
        let (id_p, id_d1, id_d2) = (
            worker_id(&*prefill),
            worker_id(&*decode1),
            worker_id(&*decode2),
        );

        let list_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
        let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode1)]);
        admitted.staffed(&lim, 0, (&list_p, &[id_p], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim, 1, (&list_d1, &[id_d1], None), Some(&s0), &clock, t0);
        lim.waits(true);

        let t_past = t0 + MAX_AGE + Duration::from_millis(10);
        let (join_w, join_id) = if reopen_existing {
            (&decode1, id_d1)
        } else {
            (&decode2, id_d2)
        };
        monitor.apply_pushed_load(join_w, 0, &QueuedSample(1), t_past);
        monitor.flush_pushed_for_test();
        let s1 = monitor.load_snapshot();

        let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(join_w)]);
        let woke = admitted.staffed(
            &lim,
            1,
            (&list_d2, &[join_id], None),
            Some(&s1),
            &clock,
            t_past,
        );
        if reopen_existing {
            assert!(woke, "reopening full decode worker returns reopened");
        }

        let part = Part {
            tokens: 0,
            uncached: 0,
            output: 0,
        };
        assert!(
            !lim.book(part, FIRST | DECODES),
            "decode join with expired prefill must not book a PD turn before refresh (reopen_existing={reopen_existing})"
        );
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Prefill, (id_p, 0)),
            Some(true)
        );
        assert_kept_invariants(&admitted);
        drop((list_p, list_d1, list_d2));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn rebinding_shared_key_retires_dropped_membership_without_live_provenance() {
    for rebind in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let k1 = ready_worker("http://prov-k:8000", MODEL);
        let k2 = if rebind {
            ready_worker("http://prov-k:8000", "model-b")
        } else {
            Arc::clone(&k1)
        };
        let m = ready_worker("http://prov-m:8000", MODEL);
        assert!(registry.register(Arc::clone(&k1)).is_some());
        assert!(registry.register(Arc::clone(&m)).is_some());
        let monitor = Arc::new(WorkerMonitor::with_sink(
            Arc::clone(&registry),
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&k1, 0, &QueuedSample(6), t0);
        monitor.apply_pushed_load(&m, 0, &QueuedSample(6), t0);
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
        let (id_k, id_m) = (worker_id(&*k1), worker_id(&*m));

        let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k1), Arc::clone(&m)]);
        let l_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&m)]);
        admitted.staffed(
            &lim_a,
            0,
            (&l_a1, &[id_k, id_m], None),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.staffed(&lim_a, 0, (&l_a2, &[id_m], None), Some(&s0), &clock, t0);
        drop(l_a1);
        assert!(!lim_a.open());

        let t1 = t0 + Duration::from_millis(10);
        if rebind {
            let _ = registry.remove_by_url(k1.url());
            assert!(registry.register(Arc::clone(&k2)).is_some());
        }
        monitor.apply_pushed_load(&k2, 0, &QueuedSample(1), t1);
        monitor.flush_pushed_for_test();
        let s1 = monitor.load_snapshot();

        let l_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k2)]);
        admitted.staffed(&lim_b, 0, (&l_b, &[id_k], None), Some(&s1), &clock, t1);

        assert!(
            !lim_a.open(),
            "model A must not inherit capacity from key K it no longer lists (rebind={rebind})"
        );
        assert!(
            admitted.member_of(&lim_a, 0, (id_k, 0)).is_none(),
            "stale membership without live provenance must be retired (rebind={rebind})"
        );
        assert!(lim_b.open());
        assert_kept_invariants(&admitted);
        drop((l_a2, l_b));
    }
}

#[test]
fn prune_and_sweep_select_the_same_surviving_registration() {
    for cross_pool in [false, true] {
        let clock = DecisionClock::new();
        let now = Instant::now();
        let w1 = ready_worker("http://surv-k:8000", MODEL);
        w1.set_status(WorkerStatus::NotReady);
        let w2 = ready_worker("http://surv-k:8000", MODEL);
        let w3 = ready_worker("http://surv-k:8000", MODEL);
        let other = ready_worker("http://surv-other:8000", MODEL);
        let (id_k, id_other) = (worker_id(&*w1), worker_id(&*other));

        let setup = || {
            let mut admitted = Admitted::new(2);
            for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
                admitted.admit(
                    name,
                    (i32::MIN, -1),
                    vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
                    COUNT_ONLY,
                    [idx],
                );
            }
            let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
            let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
            let l1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
            let l2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2)]);
            let l3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w3)]);
            admitted.staffed(&lim_a, 0, (&l1, &[id_k], None), None, &clock, now);
            let lim2 = if cross_pool { &lim_b } else { &lim_a };
            admitted.staffed(lim2, 0, (&l2, &[id_k], None), None, &clock, now);
            admitted.staffed(&lim_a, 0, (&l3, &[id_k], None), None, &clock, now);
            drop(l3);
            (admitted, lim_a, lim_b, l1, l2)
        };

        let (adm_prune, lim_ap, _lim_bp, l1p, l2p) = setup();
        let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        adm_prune.staffed(&lim_ap, 0, (&l_other, &[id_other], None), None, &clock, now);

        let (adm_sweep, lim_as, _lim_bs, l1s, l2s) = setup();
        adm_sweep.swept(&clock, now + Duration::from_secs(1));

        assert!(
            adm_prune.kept.lock().workers[&(id_k, 0)].holds(&w2),
            "prune must restore newest live registration w2 (cross_pool={cross_pool})"
        );
        assert!(
            adm_sweep.kept.lock().workers[&(id_k, 0)].holds(&w2),
            "sweep must restore newest live registration w2 (cross_pool={cross_pool})"
        );
        assert_eq!(
            adm_prune
                .verdicts(&lim_ap, Some(-100))
                .overloaded(Role::Single, (id_k, 0)),
            adm_sweep
                .verdicts(&lim_as, Some(-100))
                .overloaded(Role::Single, (id_k, 0)),
        );
        assert_kept_invariants(&adm_prune);
        assert_kept_invariants(&adm_sweep);
        drop((l1p, l2p, l_other, l1s, l2s));
    }
}

#[test]
fn interrupted_rebind_join_does_not_publish_unlisted_replacement_on_unrelated_join() {
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "adm-a"), (1, "adm-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_c = admitted.load_limits(1, "model-c").expect("adm-c");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let a1 = ready_worker("http://unlisted-a:8000", MODEL);
    let a2 = ready_worker("http://unlisted-a:8000", MODEL);
    let b = ready_worker("http://unlisted-b:8000", MODEL);
    let c = ready_worker("http://unlisted-c:8000", "model-c");
    let (id_a, id_b, id_c) = (worker_id(&*a1), worker_id(&*b), worker_id(&*c));

    let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    admitted.staffed(&lim_a, 0, (&l_a1, &[id_a], None), None, &clock, now);

    let l_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2), Arc::clone(&b)]);
    let failed = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|w| {
            if w.url() == "http://unlisted-b:8000" {
                panic_any("simulated runtime_state panic on B");
            }
        });
        admitted.staffed(&lim_a, 0, (&l_ab, &[id_a, id_b], None), None, &clock, now);
    }));
    assert!(failed.is_err());

    let l_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&c)]);
    admitted.staffed(&lim_c, 0, (&l_c, &[id_c], None), None, &clock, now);

    assert!(
        admitted.kept.lock().workers[&(id_a, 0)].holds(&a1),
        "unrelated join must restore live A1 rather than publish unlisted replacement A2"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_a, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false)
    );
    assert_kept_invariants(&admitted);
    drop((l_a1, l_c));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retrying_join_after_restate_panic_retains_restored_survivor_overload_report() {
    for recover_via_retry in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let cur1 = ready_worker("http://restate-p1:8000", MODEL);
        let cur2 = ready_worker("http://restate-p2:8000", MODEL);
        let del1 = ready_worker("http://restate-p1:8000", MODEL);
        let del2 = ready_worker("http://restate-p2:8000", MODEL);
        let other = ready_worker("http://restate-p3:8000", MODEL);
        for w in [&cur1, &cur2, &other] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&cur1, 0, &QueuedSample(6), t0);
        monitor.apply_pushed_load(&cur2, 0, &QueuedSample(6), t0);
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
        let lim = admitted.load_limits(0, MODEL).expect("pool");
        let (id1, id2, id3) = (worker_id(&*cur1), worker_id(&*cur2), worker_id(&*other));

        let l_cur: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&cur1), Arc::clone(&cur2)]);
        admitted.staffed(&lim, 0, (&l_cur, &[id1, id2], None), Some(&s0), &clock, t0);
        admitted.reported(&s0, &clock, t0);
        let l_del: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&del1), Arc::clone(&del2)]);
        admitted.staffed(&lim, 0, (&l_del, &[id1, id2], None), None, &clock, t0);
        drop(l_del);

        let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            look::at_the_look(|| panic_any("simulated restate panic on first key"));
            admitted.staffed(&lim, 0, (&l_other, &[id3], None), Some(&s0), &clock, t0);
        }));
        look::at_the_look(|| {});
        assert!(failed.is_err());

        if recover_via_retry {
            admitted.staffed(&lim, 0, (&l_other, &[id3], None), Some(&s0), &clock, t0);
            admitted.refresh(&clock, t0 + Duration::from_millis(10));
        } else {
            let t1 = t0 + Duration::from_millis(10);
            admitted.refresh(&clock, t1);
            monitor.apply_pushed_load(&other, 0, &QueuedSample(2), t1);
            monitor.flush_pushed_for_test();
            let s1 = monitor.load_snapshot();
            admitted.reported(&s1, &clock, t1);
        }

        for id in [id1, id2] {
            assert_eq!(
                admitted
                    .verdicts(&lim, Some(-100))
                    .overloaded(Role::Single, (id, 0)),
                Some(true),
                "restored survivor must retain overload report after unwind (retry={recover_via_retry})"
            );
        }
        assert_kept_invariants(&admitted);
        drop((l_cur, l_other));
    }
}

#[tokio::test]
async fn withdrawn_report_retains_pending_restate_across_caught_restate_panic() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let builder = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL));
    let worker: Arc<dyn Worker> = Arc::new(builder.dp_config(1, 2).build());
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        readers,
        3600,
        false,
        false,
    ));
    let now = Instant::now();
    let mut over_report = one_rank_load_reqs_only(6, 0.0, 0.0);
    over_report.loads[0].dp_rank = 1;
    over_report.sampled_at = Some(now);
    let s_over = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), over_report)],
        |_| Some(Arc::clone(&worker)),
    );
    let over_pub = s_over
        .update_for(&worker)
        .expect("overload sample")
        .publication();

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let s_withdrawn = loop {
        let snap = feed.borrow().clone();
        if matches!(snap.update_for(&worker), Some(LoadUpdate::Withdrawn(p)) if p > over_pub) {
            break snap;
        }
        tokio::time::timeout(Duration::from_secs(5), feed.changed())
            .await
            .expect("poll answer within timeout")
            .expect("feed open");
    };
    monitor.stop().await;
    server.abort_all();

    let id = worker_id(&*worker);
    for replay in [true, false] {
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "pool",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pool");
        let clock = DecisionClock::new();
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s_over), &clock, now);
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id, 1)),
            Some(true)
        );
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

        let failed = catch_unwind(AssertUnwindSafe(|| {
            look::at_the_look(|| panic_any("simulated restate panic on withdrawal"));
            admitted.reported(&s_withdrawn, &clock, now);
        }));
        look::at_the_look(|| {});
        assert!(failed.is_err());
        assert_kept_invariants(&admitted);

        if replay {
            admitted.reported(&s_withdrawn, &clock, now);
        } else {
            let _ = admitted.swept(&clock, now + Duration::from_secs(1));
        }
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id, 1)),
            Some(false),
            "withdrawn report must clear stale overload veto after caught panic (replay={replay})"
        );
        assert_kept_invariants(&admitted);
        drop(list);
    }
}

#[test]
fn retiring_shared_worker_recomputes_other_admission_staffing_and_wakes_waiters() {
    for empty_live in [true, false] {
        let mut admitted = Admitted::new(2);
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        for (idx, name) in [(0, "adm-a"), (1, "adm-b")] {
            admitted.admit(
                name,
                (i32::MIN, -1),
                vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
                enforce,
                [idx],
            );
        }
        let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
        let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
        let clock = DecisionClock::new();
        let now = Instant::now();

        let k = ready_worker("http://restaff-k:8000", MODEL);
        let id_k = worker_id(&*k);
        let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
        admitted.staffed(&lim_a, 0, (&l_a1, &[id_k], None), None, &clock, now);
        assert!(!lim_a.unstaffed());

        let l_a2 = empty_live.then(|| {
            let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
            admitted.staffed(&lim_a, 0, (&list, &[id_k], Some(&[])), None, &clock, now);
            list
        });
        lim_a.waits(true);
        drop(l_a1);

        let l_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
        let woke = admitted.staffed(&lim_b, 0, (&l_b, &[id_k], None), None, &clock, now);

        if empty_live {
            assert!(
                lim_a.unstaffed(),
                "retiring A's last shared worker must mark A's empty pool unstaffed"
            );
        } else {
            assert!(
                lim_a.unlisted(),
                "retiring A's last shared worker with no live lists must mark A unlisted"
            );
        }
        assert!(
            woke,
            "retiring A's last shared worker with WAITS set must wake waiters (empty_live={empty_live})"
        );
        assert!(admitted.member_of(&lim_a, 0, (id_k, 0)).is_none());
        assert_kept_invariants(&admitted);
        drop((l_a2, l_b));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn join_time_restate_expired_panic_preserves_prefill_expiry_timer() {
    let registry = Arc::new(WorkerRegistry::new());
    let prefill = ready_worker("http://pd-exp-p:8000", MODEL);
    let decode = ready_worker("http://pd-exp-d:8000", MODEL);
    assert!(registry.register(Arc::clone(&prefill)).is_some());
    assert!(registry.register(Arc::clone(&decode)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&prefill, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(6), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let prefill_rule = LoadLimitRule {
        role: "prefill",
        index: 0,
        pool: 0,
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
    };
    let decode_rule = LoadLimitRule {
        role: "decode",
        index: 1,
        pool: 1,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )
    };
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        vec![prefill_rule, decode_rule],
        enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("pd");
    let (id_p, id_d) = (worker_id(&*prefill), worker_id(&*decode));

    let list_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
    let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    admitted.staffed(&lim, 0, (&list_p, &[id_p], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim, 1, (&list_d1, &[id_d], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    lim.waits(true);

    let t_past = t0 + MAX_AGE + Duration::from_millis(10);
    let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let failed = catch_unwind(AssertUnwindSafe(|| {
        look::at_the_look(|| {
            look::at_the_look(|| panic_any("simulated prefill expiry restate panic"));
        });
        admitted.staffed(&lim, 1, (&list_d2, &[id_d], None), None, &clock, t_past);
    }));
    look::at_the_look(|| {});
    assert!(failed.is_err());

    let t_next = t_past + Duration::from_millis(10);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(1), t_next);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    admitted.reported(&s1, &clock, t_next);

    let part = Part {
        tokens: 0,
        uncached: 0,
        output: 0,
    };
    assert!(
        !lim.book(part, FIRST | DECODES),
        "decode-only incremental publication after join-time expiry panic must still expire prefill"
    );
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Prefill, (id_p, 0)),
        Some(true)
    );
    assert_kept_invariants(&admitted);
    drop((list_p, list_d1, list_d2));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn caught_restate_panic_after_retiring_shared_worker_closes_other_admission_latch() {
    let registry = Arc::new(WorkerRegistry::new());
    let k = ready_worker("http://latch-k:8000", MODEL);
    let m = ready_worker("http://latch-m:8000", MODEL);
    assert!(registry.register(Arc::clone(&k)).is_some());
    assert!(registry.register(Arc::clone(&m)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&k, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&m, 0, &QueuedSample(6), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let mut admitted = Admitted::new(2);
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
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
    let (id_k, id_m) = (worker_id(&*k), worker_id(&*m));

    let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k), Arc::clone(&m)]);
    let l_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&m)]);
    admitted.staffed(
        &lim_a,
        0,
        (&l_a1, &[id_k, id_m], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.staffed(&lim_a, 0, (&l_a2, &[id_m], None), Some(&s0), &clock, t0);
    drop(l_a1);
    assert!(lim_a.open());
    assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

    let l_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
    let failed = catch_unwind(AssertUnwindSafe(|| {
        look::at_the_look(|| panic_any("simulated restate panic after retiring A"));
        admitted.staffed(&lim_b, 0, (&l_b, &[id_k], None), Some(&s0), &clock, t0);
    }));
    look::at_the_look(|| {});
    assert!(failed.is_err());
    assert!(
        !lim_a.open(),
        "retiring A's last free slot must close A's latch even when restate unwinds"
    );

    admitted.staffed(&lim_b, 0, (&l_b, &[id_k], None), Some(&s0), &clock, t0);
    assert!(
        !lim_a.open(),
        "retrying B after caught restate panic must keep A's latch closed"
    );
    assert!(lim_b.open());
    assert_kept_invariants(&admitted);
    drop((l_a2, l_b));
}

#[test]
fn joining_shared_worker_across_many_models_reconciles_in_linear_probes() {
    const MODELS: usize = 64;
    let mut admitted = Admitted::new(MODELS + 1);
    for idx in 0..=MODELS {
        admitted.admit(
            &format!("adm-{idx}"),
            (i32::MIN, -1),
            vec![load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lims: Vec<_> = (0..=MODELS)
        .map(|idx| {
            admitted
                .load_limits(idx, &format!("model-{idx}"))
                .expect("admission")
        })
        .collect();
    let clock = DecisionClock::new();
    let now = Instant::now();
    let k = ready_worker("http://shared-linear:8000", "model-0");
    let id_k = worker_id(&*k);

    let mut lists = Vec::with_capacity(MODELS);
    for lim in lims.iter().take(MODELS - 1) {
        let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
        admitted.staffed(lim, 0, (&l, &[id_k], None), None, &clock, now);
        lists.push(Some(l));
    }
    let l_last: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
    let probes = provenance_probes(|| {
        admitted.staffed(
            &lims[MODELS - 1],
            0,
            (&l_last, &[id_k], None),
            None,
            &clock,
            now,
        );
    });
    lists.push(Some(l_last));
    assert!(
        (MODELS..=2 * MODELS).contains(&probes),
        "reconciling {MODELS} live shared memberships must be linear, got {probes} probes"
    );

    for (idx, slot) in lists.iter_mut().enumerate() {
        if idx % 2 == 0 {
            *slot = None;
        }
    }
    let l_extra: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
    let probes_retire = provenance_probes(|| {
        admitted.staffed(
            &lims[MODELS],
            0,
            (&l_extra, &[id_k], None),
            None,
            &clock,
            now,
        );
    });
    assert!(
        (MODELS + 1..=2 * (MODELS + 1)).contains(&probes_retire),
        "reconciling with retired shared memberships must stay linear, got {probes_retire} probes"
    );
    for (idx, lim) in lims.iter().take(MODELS).enumerate() {
        assert_eq!(
            admitted.member_of(lim, 0, (id_k, 0)).is_some(),
            idx % 2 == 1,
            "model {idx} membership should match live list state"
        );
    }
    assert!(admitted.member_of(&lims[MODELS], 0, (id_k, 0)).is_some());

    // Sweep rebind exercises `is_named` and `next_live_before` through the same counting iterator.
    let k2 = ready_worker("http://shared-linear:8000", "model-0");
    let l_rebind: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k2)]);
    admitted.staffed(
        &lims[MODELS],
        0,
        (&l_rebind, &[id_k], None),
        None,
        &clock,
        now,
    );
    drop((l_rebind, l_extra));
    let live_remaining = MODELS / 2;
    let probes_sweep = provenance_probes(|| {
        admitted.swept(&clock, now + Duration::from_secs(1));
    });
    assert!(
        (live_remaining + 1..=2 * live_remaining).contains(&probes_sweep),
        "sweep is_named + next_live_before must count visits and stay linear, got {probes_sweep} probes"
    );
    assert!(admitted.kept.lock().workers[&(id_k, 0)].holds(&k));
    assert_kept_invariants(&admitted);
    drop(lists);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unwind_inside_reconcile_keys_resets_cursor_for_restored_survivor() {
    let registry = Arc::new(WorkerRegistry::new());
    let a1 = ready_worker("http://cur-a:8000", MODEL);
    let a2 = ready_worker("http://cur-a:8000", MODEL);
    let b = ready_worker("http://cur-b:8000", MODEL);
    let s1 = ready_worker("http://cur-s:8000", MODEL);
    let s2 = ready_worker("http://cur-s:8000", MODEL);
    let other = ready_worker("http://cur-other:8000", MODEL);
    for w in [&a1, &s1, &other] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&a1, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&s1, 0, &QueuedSample(6), t0);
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
    let lim = admitted.load_limits(0, MODEL).expect("pool");
    let (id_a, id_b, id_s, id_other) = (
        worker_id(&*a1),
        worker_id(&*b),
        worker_id(&*s1),
        worker_id(&*other),
    );

    let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    let l_s1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&s1)]);
    let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(&lim, 0, (&l_a1, &[id_a], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim, 0, (&l_s1, &[id_s], None), Some(&s0), &clock, t0);
    admitted.staffed(
        &lim,
        0,
        (&l_other, &[id_other], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);

    let l_s2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&s2)]);
    admitted.staffed(&lim, 0, (&l_s2, &[id_s], None), None, &clock, t0);
    drop(l_s2);

    let l_ab: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2), Arc::clone(&b)]);
    let step1 = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_held_of(|w| {
            if w.url() == "http://cur-b:8000" {
                panic_any("simulated Held::of panic on B");
            }
        });
        admitted.staffed(&lim, 0, (&l_ab, &[id_a, id_b], None), None, &clock, t0);
    }));
    assert!(step1.is_err());

    let t1 = t0 + Duration::from_millis(5);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(2), t1);
    monitor.flush_pushed_for_test();
    let s0_prime = monitor.load_snapshot();
    admitted.reported(&s0_prime, &clock, t1);

    let l_other2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    let step3 = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_held_of(|w| {
            if w.url() == "http://cur-a:8000" {
                panic_any("simulated reconcile_keys rebind panic on A1");
            }
        });
        admitted.staffed(&lim, 0, (&l_other2, &[id_other], None), None, &clock, t1);
    }));
    assert!(step3.is_err());
    {
        let kept = admitted.kept.lock();
        assert_eq!(
            kept.last_cursor,
            LoadCursor::default(),
            "unwind inside reconcile_keys must keep last_cursor reset"
        );
        assert!(
            kept.workers[&(id_s, 0)].all_retired(),
            "survivor S must not be partially committed before reconcile_keys succeeds"
        );
    }
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_s, 0)),
        Some(true),
        "retired S must stay vetoed after reconcile_keys unwinds"
    );

    let t2 = t1 + Duration::from_millis(5);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(3), t2);
    monitor.flush_pushed_for_test();
    let s1_pub = monitor.load_snapshot();
    admitted.reported(&s1_pub, &clock, t2);
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_s, 0)),
        Some(true),
        "retired S must stay vetoed across publication before sweep"
    );
    let t_sweep = t2 + Duration::from_secs(1);
    let _ = admitted.swept(&clock, t_sweep);
    {
        let kept = admitted.kept.lock();
        assert!(kept.workers[&(id_s, 0)].holds(&s1));
        assert_eq!(kept.last_cursor, LoadCursor::default());
    }

    let t3 = t_sweep + Duration::from_millis(5);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(4), t3);
    monitor.flush_pushed_for_test();
    let s2_pub = monitor.load_snapshot();
    admitted.reported(&s2_pub, &clock, t3);

    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_s, 0)),
        Some(true),
        "restored survivor S must receive its overload report after reconcile_keys unwinds"
    );
    assert!(admitted.kept.lock().workers[&(id_s, 0)].report.is_some());
    assert_kept_invariants(&admitted);
    drop((l_a1, l_s1, l_other, l_other2));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn sweep_retirement_closes_admission_latch_before_rebind_or_restate_panic() {
    for panic_in_rebind in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let k_old = ready_worker("http://sweep-latch-k-old:8000", MODEL);
        let k_new = ready_worker("http://sweep-latch-k-new:8000", MODEL);
        let m = ready_worker("http://sweep-latch-m:8000", MODEL);
        for w in [&k_old, &k_new, &m] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&k_old, 0, &QueuedSample(1), t0);
        monitor.apply_pushed_load(&k_new, 0, &QueuedSample(1), t0);
        monitor.apply_pushed_load(&m, 0, &QueuedSample(6), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
        let mut admitted = Admitted::new(2);
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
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
        let (id_k, id_m) = (worker_id(&*k_old), worker_id(&*m));

        let b_worker = if panic_in_rebind {
            Arc::clone(&k_new)
        } else {
            Arc::clone(&k_old)
        };
        let l_b: Arc<[Arc<dyn Worker>]> = Arc::from([b_worker]);
        admitted.staffed(&lim_b, 0, (&l_b, &[id_k], None), Some(&s0), &clock, t0);
        let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_old), Arc::clone(&m)]);
        let l_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&m)]);
        admitted.staffed(
            &lim_a,
            0,
            (&l_a1, &[id_k, id_m], None),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.staffed(&lim_a, 0, (&l_a2, &[id_m], None), Some(&s0), &clock, t0);
        drop(l_a1);
        assert!(lim_a.open());
        assert!(lim_b.open());
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

        let failed = catch_unwind(AssertUnwindSafe(|| {
            if panic_in_rebind {
                let _hook = on_held_of(|w| {
                    if w.url() == "http://sweep-latch-k-new:8000" {
                        panic_any("simulated sweep rebind panic");
                    }
                });
                admitted.swept(&clock, t0 + Duration::from_secs(1));
            } else {
                look::at_the_look(|| panic_any("simulated sweep restate panic"));
                admitted.swept(&clock, t0 + Duration::from_secs(1));
            }
        }));
        look::at_the_look(|| {});
        assert!(failed.is_err());
        assert!(
            !lim_a.open(),
            "sweep retirement must close A's latch immediately even when {} panics",
            if panic_in_rebind {
                "rebind_held"
            } else {
                "routing_state"
            }
        );

        admitted.swept(&clock, t0 + Duration::from_secs(2));
        admitted.reported(&s0, &clock, t0 + Duration::from_secs(2));
        assert!(!lim_a.open());
        assert!(lim_b.open());
        assert_kept_invariants(&admitted);
        drop((l_a2, l_b));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn decode_only_join_retries_pending_prefill_overload_before_waking_pd_turn() {
    for reopen_existing in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let mask_p = Arc::new(AtomicU8::new(0));
        let mask_other = Arc::new(AtomicU8::new(0));
        let prefill = panicking_reads(
            ready_worker("http://retry-pd-p:8000", MODEL),
            Arc::clone(&mask_p),
        );
        let decode1 = ready_worker("http://retry-pd-d1:8000", MODEL);
        let decode2 = ready_worker("http://retry-pd-d2:8000", MODEL);
        let other = panicking_reads(
            ready_worker("http://retry-other:8000", "model-other"),
            Arc::clone(&mask_other),
        );
        for w in [&prefill, &decode1, &decode2, &other] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&prefill, 0, &QueuedSample(1), t0);
        monitor.apply_pushed_load(&decode1, 0, &QueuedSample(6), t0);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..load_limit(&terms, 5.0, Some(&tally))
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            ..load_limit(&terms, 5.0, Some(&tally))
        };
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(2);
        admitted.admit(
            "pd",
            (i32::MIN, -1),
            vec![prefill_rule, decode_rule],
            enforce,
            [0],
        );
        admitted.admit(
            "other",
            (i32::MIN, -1),
            vec![load_limit(&terms, 5.0, Some(&tally))],
            enforce,
            [1],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pd");
        let lim_other = admitted.load_limits(1, "model-other").expect("other");
        let (id_p, id_d1, id_d2, id_o) = (
            worker_id(&*prefill),
            worker_id(&*decode1),
            worker_id(&*decode2),
            worker_id(&*other),
        );

        let list_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
        let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode1)]);
        let list_o: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(&lim, 0, (&list_p, &[id_p], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim, 1, (&list_d1, &[id_d1], None), Some(&s0), &clock, t0);
        admitted.staffed(
            &lim_other,
            0,
            (&list_o, &[id_o], None),
            Some(&s0),
            &clock,
            t0,
        );
        assert_eq!(admitted.reported(&s0, &clock, t0), 0);
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);
        lim.waits(true);

        let t1 = t0 + Duration::from_millis(10);
        mask_p.store(PANIC_ROUTING_STATE, SeqCst);
        mask_other.store(PANIC_ROUTING_STATE, SeqCst);
        monitor.apply_pushed_load(&prefill, 0, &QueuedSample(10), t1);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(10), t1);
        monitor.flush_pushed_for_test();
        let s1 = monitor.load_snapshot();
        assert_eq!(admitted.reported(&s1, &clock, t1), 2);
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

        mask_p.store(0, SeqCst);
        let t2 = t1 + Duration::from_millis(10);
        let (join_w, join_id) = if reopen_existing {
            (&decode1, id_d1)
        } else {
            (&decode2, id_d2)
        };
        monitor.apply_pushed_load(join_w, 0, &QueuedSample(1), t2);
        monitor.flush_pushed_for_test();
        let s2 = monitor.load_snapshot();

        let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(join_w)]);
        let mut drops = DeferredDrops::default();
        let (woke, faults) = admitted.staffed_into(
            &lim,
            1,
            (&list_d2, &[join_id], None),
            Some(&s2),
            (&clock, t2),
            &mut drops,
        );
        drop(drops);
        assert_eq!(
            faults, 0,
            "decode-only join must not retry unrelated admission's pending key"
        );
        if reopen_existing {
            assert!(woke, "reopening full decode worker returns reopened");
        }

        let part = Part {
            tokens: 0,
            uncached: 0,
            output: 0,
        };
        assert!(
            !lim.book(part, FIRST | DECODES),
            "decode-only join must retry pending prefill overload before waking a PD turn (reopen_existing={reopen_existing})"
        );
        lim.waits(false);
        assert!(!lim.open());
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Prefill, (id_p, 0)),
            Some(true)
        );
        assert_kept_invariants(&admitted);
        drop((list_p, list_d1, list_d2, list_o));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn join_time_restate_expired_routing_state_panic_uncounts_expired_prefill_before_pd_wake() {
    for drop_first_list in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let mask_p = Arc::new(AtomicU8::new(0));
        let prefill_p = panicking_reads(
            ready_worker("http://exp-rs-p:8000", MODEL),
            Arc::clone(&mask_p),
        );
        let prefill_q = ready_worker("http://exp-rs-q:8000", MODEL);
        let decode = ready_worker("http://exp-rs-d:8000", MODEL);
        for w in [&prefill_p, &prefill_q, &decode] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&prefill_p, 0, &QueuedSample(1), t0);
        monitor.apply_pushed_load(&prefill_q, 0, &QueuedSample(6), t0);
        monitor.apply_pushed_load(&decode, 0, &QueuedSample(6), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(1);
        admitted.name_signals(std::slice::from_ref(&held));
        let prefill_report_only = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..load_limit(&[(QUEUED, 1.0)], 1.0, None)
        };
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 1,
            pool: 0,
            signals: [(held, 1.0)].into_iter().collect(),
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 2,
            pool: 1,
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )
        };
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        admitted.admit(
            "pd",
            (i32::MIN, -1),
            vec![prefill_report_only, prefill_rule, decode_rule],
            enforce,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pd");
        let (id_p, id_q, id_d) = (
            worker_id(&*prefill_p),
            worker_id(&*prefill_q),
            worker_id(&*decode),
        );

        let list_p1: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&prefill_p), Arc::clone(&prefill_q)]);
        let list_p2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill_q)]);
        let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        admitted.staffed(
            &lim,
            0,
            (&list_p1, &[id_p, id_q], None),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.staffed(&lim, 0, (&list_p2, &[id_q], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim, 1, (&list_d1, &[id_d], None), Some(&s0), &clock, t0);
        assert_eq!(admitted.reported(&s0, &clock, t0), 0);
        lim.waits(true);

        let t1 = t0 + Duration::from_secs(5);
        monitor.apply_pushed_load(&prefill_q, 0, &QueuedSample(6), t1);
        monitor.flush_pushed_for_test();
        assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);
        let list_p1 = if drop_first_list {
            drop(list_p1);
            None
        } else {
            Some(list_p1)
        };

        let t_past = t0 + MAX_AGE + Duration::from_millis(10);
        monitor.apply_pushed_load(&decode, 0, &QueuedSample(1), t_past);
        monitor.flush_pushed_for_test();
        let s_d = monitor.load_snapshot();

        mask_p.store(PANIC_ROUTING_STATE, SeqCst);
        let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let mut drops = DeferredDrops::default();
        let (woke, faults) = admitted.staffed_into(
            &lim,
            1,
            (&list_d2, &[id_d], None),
            Some(&s_d),
            (&clock, t_past),
            &mut drops,
        );
        drop(drops);
        assert!(woke, "reopening full decode worker preserves decode wake");
        assert_eq!(
            faults,
            u64::from(!drop_first_list),
            "expired prefill routing_state panic counts one fault when live, zero when pruned"
        );

        let part = Part {
            tokens: 0,
            uncached: 0,
            output: 0,
        };
        assert!(
            !lim.book(part, FIRST | DECODES),
            "join-time expiry panic must uncount expired prefill capacity before waking a PD turn (drop_first_list={drop_first_list})"
        );
        lim.waits(false);
        assert!(!lim.open());
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Prefill, (id_p, 0)),
            (!drop_first_list).then_some(true)
        );
        assert_eq!(
            admitted.refresh(&clock, t_past + Duration::from_millis(1)),
            (false, 0)
        );
        assert_kept_invariants(&admitted);

        if drop_first_list {
            let (swept_drops, swept_faults) =
                admitted.swept(&clock, t_past + Duration::from_secs(1));
            drop(swept_drops);
            assert_eq!(swept_faults, 0);
            assert!(!lim.open());
            assert!(!lim.book(part, FIRST | DECODES));
        } else {
            mask_p.store(0, SeqCst);
            let t_heal = t_past + Duration::from_secs(1);
            monitor.apply_pushed_load(&prefill_p, 0, &QueuedSample(1), t_heal);
            monitor.flush_pushed_for_test();
            assert_eq!(
                admitted.reported(&monitor.load_snapshot(), &clock, t_heal),
                0
            );
            assert!(lim.open());
            assert!(lim.book(part, FIRST | DECODES));
            lim.unbook(FIRST | DECODES);
        }
        assert_kept_invariants(&admitted);
        drop((list_p1, list_p2, list_d1, list_d2));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn uncount_expired_does_not_skip_overloaded_worker_racing_with_unpicked_cancellation() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask = Arc::new(AtomicU8::new(0));
    let worker = panicking_reads(
        ready_worker("http://unpick-race:8000", MODEL),
        Arc::clone(&mask),
    );
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(2), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let rule = LoadLimitRule {
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 3.0)],
            5.0,
            Some(&tally),
        )
    };
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit("single", (i32::MIN, -1), vec![rule], enforce, [0]);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("single");
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    assert!(lim.open());

    let member = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    let part = Part::default();
    member.picked(part, 0);
    assert!(!lim.open(), "unsent pick fills worker at 2 + 3 = 5");

    let t_past = t0 + MAX_AGE + Duration::from_millis(10);
    mask.store(PANIC_ROUTING_STATE, SeqCst);

    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_t_past = t_past;
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_flag = Arc::clone(&hook_ran);
    at_the_rejudge(move || {
        hook_ran_flag.store(true, SeqCst);
        let (woke, faults) = hook_admitted.refresh(&hook_clock, hook_t_past);
        assert!(!woke);
        assert_eq!(faults, 1);
    });
    // `unpicked` drops `on` to (0, 0, 0) before `rejudged` hits the hook and attempts CAS.
    member.unpicked(part, 0, true);
    assert!(hook_ran.load(SeqCst), "rejudge hook must have fired");

    assert!(
        !lim.book(part, FIRST),
        "concurrent cancellation must not reopen an expired worker whose deadline was parked"
    );
    assert!(!lim.open());
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );
    assert_eq!(
        admitted.refresh(&clock, t_past + Duration::from_millis(1)),
        (false, 0)
    );

    mask.store(0, SeqCst);
    let t_heal = t_past + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(1), t_heal);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_heal),
        0
    );
    assert!(lim.open());
    assert!(lim.book(part, FIRST));
    lim.unbook(FIRST);
    assert_kept_invariants(&admitted);
    drop(list);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn uncount_expired_protects_infinite_cap_store_with_restate_turn_against_concurrent_takes() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask0 = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(
        ready_worker("http://turn-cap-0:8000", MODEL),
        Arc::clone(&mask0),
    );
    let w1 = ready_worker("http://turn-cap-1:8000", MODEL);
    assert!(registry.register(Arc::clone(&w0)).is_some());
    assert!(registry.register(Arc::clone(&w1)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();
    monitor.apply_pushed_load(&w0, 0, &QueuedSample(8), t0);
    monitor.apply_pushed_load(&w1, 0, &QueuedSample(8), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let in_flight_rule = LoadLimitRule {
        index: 0,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let token_rule = LoadLimitRule {
        index: 1,
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
            10.0,
            Some(&tally),
        )
    };
    let entry = BandTerms {
        bands: (i32::MIN, -1),
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    };
    let sized = Hold {
        enforce: true,
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    admitted.admit(
        "first_fit",
        (i32::MIN, -1),
        vec![in_flight_rule, token_rule],
        sized,
        [0],
    );
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("first_fit");
    let (id0, id1) = (worker_id(&*w0), worker_id(&*w1));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    admitted.staffed(&lim, 0, (&list, &[id0, id1], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);

    let t1 = t0 + Duration::from_secs(5);
    monitor.apply_pushed_load(&w1, 0, &QueuedSample(8), t1);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);

    let three_tokens = Part {
        tokens: 3,
        uncached: 0,
        output: 0,
    };
    assert!(
        !lim.fits(three_tokens, FIRST),
        "baseline: neither worker at 8/10 fits a 3-token ticket"
    );

    let turn_before = restate_count(&admitted, &lim, id0);
    let t_past = t0 + MAX_AGE + Duration::from_millis(10);
    mask0.store(PANIC_ROUTING_STATE, SeqCst);

    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let fired = Arc::new(AtomicBool::new(false));
    let fired_flag = Arc::clone(&fired);
    at_the_in_flight_read(move || {
        fired_flag.store(true, SeqCst);
        let (_, faults) = hook_admitted.refresh(&hook_clock, t_past);
        assert_eq!(faults, 1);
    });
    let admitted_three = lim.fits(three_tokens, FIRST);
    assert!(fired.load(SeqCst), "in-flight read hook must have fired");
    assert!(
        !admitted_three,
        "uncount_expired must wrap cap=INFINITY in worker::Turn so concurrent takes cannot admit a 3-token ticket"
    );

    let turn_after = restate_count(&admitted, &lim, id0);
    assert_eq!(turn_after & 1, 0, "restating turn must remain balanced");
    assert_eq!(
        turn_after,
        turn_before + 2,
        "uncount_expired must bump restating through a complete Turn"
    );
    assert_eq!(
        admitted.refresh(&clock, t_past + Duration::from_millis(1)),
        (false, 0)
    );

    // Post-turn rejudge protocol: heal w0, arm a deferred rejudge request, and expire again.
    mask0.store(0, SeqCst);
    let t_heal = t_past + Duration::from_secs(1);
    monitor.apply_pushed_load(&w0, 0, &QueuedSample(8), t_heal);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_heal),
        0
    );
    let t_w1_exp = t1 + MAX_AGE + Duration::from_millis(10);
    assert_eq!(admitted.refresh(&clock, t_w1_exp), (false, 0));
    lim.waits(true);
    let m0 = admitted.member_of(&lim, 0, (id0, 0)).expect("w0 member");
    m0.load.rejudge.store(true, SeqCst);
    mask0.store(PANIC_ROUTING_STATE, SeqCst);
    let t_exp2 = t_heal + MAX_AGE + Duration::from_millis(10);
    assert_eq!(
        admitted.refresh(&clock, t_exp2),
        (true, 1),
        "sized pool deferred rejudge during uncount_expired must wake waiters"
    );
    assert!(
        !m0.load.rejudge.load(SeqCst),
        "uncount_expired must drain load.rejudge after its Turn"
    );
    lim.waits(false);
    assert_kept_invariants(&admitted);
    drop(list);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn pending_retry_chain_traverses_affected_admissions_linearly_without_scanning_unrelated() {
    const CHAIN: usize = 24;
    const UNRELATED: usize = 48;

    let registry = Arc::new(WorkerRegistry::new());
    let mut chain_raw: Vec<(WorkerId, Arc<dyn Worker>, Arc<AtomicU8>)> = (0..CHAIN)
        .map(|i| {
            let mask = Arc::new(AtomicU8::new(0));
            let w = panicking_reads(
                ready_worker(&format!("http://chain-k-{i}:8000"), MODEL),
                Arc::clone(&mask),
            );
            assert!(registry.register(Arc::clone(&w)).is_some());
            (worker_id(&*w), w, mask)
        })
        .collect();
    // Sort by Key order so K_i sits on (A_{i-1}, A_i) against sort order when A_N joins.
    chain_raw.sort_by_key(|(id, ..)| *id);

    let unrelated: Vec<(WorkerId, Arc<dyn Worker>, Arc<AtomicU8>)> = (0..UNRELATED)
        .map(|i| {
            let mask = Arc::new(AtomicU8::new(0));
            let w = panicking_reads(
                ready_worker(&format!("http://unrel-u-{i}:8000"), MODEL),
                Arc::clone(&mask),
            );
            assert!(registry.register(Arc::clone(&w)).is_some());
            (worker_id(&*w), w, mask)
        })
        .collect();

    let fresh_other = ready_worker("http://fresh-other:8000", MODEL);
    let fresh_tail = ready_worker("http://fresh-tail:8000", MODEL);
    assert!(registry.register(Arc::clone(&fresh_other)).is_some());
    assert!(registry.register(Arc::clone(&fresh_tail)).is_some());

    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for (_, w, _) in chain_raw.iter().chain(&unrelated) {
        monitor.apply_pushed_load(w, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "chain",
        (i32::MIN, -1),
        vec![load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )],
        Hold {
            enforce: true,
            ..COUNT_ONLY
        },
        [0],
    );

    let chain_lims: Vec<_> = (0..=CHAIN)
        .map(|i| {
            admitted
                .load_limits(0, &format!("chain-{i}"))
                .expect("chain lim")
        })
        .collect();
    let unrel_lims: Vec<_> = (0..UNRELATED)
        .map(|i| {
            admitted
                .load_limits(0, &format!("unrel-{i}"))
                .expect("unrel lim")
        })
        .collect();
    let other_lim = admitted.load_limits(0, "other").expect("other lim");

    let mut live_lists: Vec<Arc<[Arc<dyn Worker>]>> = Vec::new();
    for (idx, (id, w, _)) in chain_raw.iter().enumerate() {
        for lim in [&chain_lims[idx], &chain_lims[idx + 1]] {
            let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
            admitted.staffed(lim, 0, (&l, &[*id], None), Some(&s0), &clock, t0);
            live_lists.push(l);
        }
    }
    for (idx, (id, w, _)) in unrelated.iter().enumerate() {
        let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
        admitted.staffed(
            &unrel_lims[idx],
            0,
            (&l, &[*id], None),
            Some(&s0),
            &clock,
            t0,
        );
        live_lists.push(l);
    }
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);

    // Fault every chain key and every unrelated key on an overload report so all sit in `retry`.
    let t1 = t0 + Duration::from_millis(50);
    for (_, w, mask) in chain_raw.iter().chain(&unrelated) {
        monitor.apply_pushed_load(w, 0, &QueuedSample(10), t1);
        mask.store(PANIC_ROUTING_STATE, SeqCst);
    }
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t1),
        (CHAIN + UNRELATED) as u64
    );

    // Heal the chain keys while leaving all unrelated keys panicking.
    for (_, _, mask) in &chain_raw {
        mask.store(0, SeqCst);
    }

    let t2 = t1 + Duration::from_millis(50);
    let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh_other)]);
    let mut other_faults = 0;
    let unrelated_probes = pending_retry_probes(|| {
        let mut drops = DeferredDrops::default();
        let (_, f) = admitted.staffed_into(
            &other_lim,
            0,
            (&list_other, &[worker_id(&*fresh_other)], None),
            None,
            (&clock, t2),
            &mut drops,
        );
        other_faults = f;
        drop(drops);
    });
    let list_tail: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh_tail)]);
    let mut tail_faults = 0;
    let chain_probes = pending_retry_probes(|| {
        let mut drops = DeferredDrops::default();
        let (_, f) = admitted.staffed_into(
            &chain_lims[CHAIN],
            0,
            (&list_tail, &[worker_id(&*fresh_tail)], None),
            None,
            (&clock, t2),
            &mut drops,
        );
        tail_faults = f;
        drop(drops);
    });
    assert_eq!(other_faults, 0);
    assert_eq!(
        tail_faults, 0,
        "joining chain tail must not touch unrelated panicking retry keys"
    );
    assert!(
        chain_probes <= 2 * CHAIN && unrelated_probes == 0,
        "reverse-order chain of {CHAIN} pending admissions must traverse linearly without scanning {UNRELATED} unrelated keys (got chain_probes={chain_probes}, unrelated_probes={unrelated_probes})"
    );

    for (idx, (id, ..)) in chain_raw.iter().enumerate() {
        assert_eq!(
            admitted
                .verdicts(&chain_lims[idx], Some(-100))
                .overloaded(Role::Single, (*id, 0)),
            Some(true),
            "chain key {idx} must have been retried"
        );
    }
    for (idx, (id, ..)) in unrelated.iter().enumerate() {
        assert_eq!(
            admitted
                .verdicts(&unrel_lims[idx], Some(-100))
                .overloaded(Role::Single, (*id, 0)),
            Some(false),
            "unrelated pending key {idx} must stay untouched"
        );
    }
    assert_kept_invariants(&admitted);

    // Retiring an unrelated pending key via list drop + sweep cleans both retry sets.
    live_lists.pop();
    let (swept_drops, swept_faults) = admitted.swept(&clock, t2 + Duration::from_secs(1));
    drop(swept_drops);
    assert_eq!(swept_faults, (UNRELATED - 1) as u64);
    assert_kept_invariants(&admitted);
    for (_, _, mask) in &unrelated {
        mask.store(0, SeqCst);
    }
    let (heal_drops, heal_faults) = admitted.swept(&clock, t2 + Duration::from_secs(2));
    drop(heal_drops);
    assert_eq!(heal_faults, 0);
    assert!(admitted.kept.lock().retry.is_empty());
    assert_kept_invariants(&admitted);
    drop((live_lists, list_other, list_tail));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retry_clearing_uncounted_bit_wakes_fifo_waiters_on_decode_join() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask_p = Arc::new(AtomicU8::new(0));
    let prefill = panicking_reads(
        ready_worker("http://fifo-wake-p:8000", MODEL),
        Arc::clone(&mask_p),
    );
    let decode = ready_worker("http://fifo-wake-d:8000", MODEL);
    assert!(registry.register(Arc::clone(&prefill)).is_some());
    assert!(registry.register(Arc::clone(&decode)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&prefill, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let prefill_rule = LoadLimitRule {
        role: "prefill",
        index: 0,
        pool: 0,
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )
    };
    let decode_rule = LoadLimitRule {
        role: "decode",
        index: 1,
        pool: 1,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )
    };
    let fifo_enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit(
        "pd_fifo",
        (i32::MIN, -1),
        vec![prefill_rule, decode_rule],
        fifo_enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("pd_fifo");
    let (id_p, id_d) = (worker_id(&*prefill), worker_id(&*decode));
    let list_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
    let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    admitted.staffed(&lim, 0, (&list_p, &[id_p], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim, 1, (&list_d1, &[id_d], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    assert!(lim.open());

    // Expire P while routing_state() panics so P is uncounted (no overload bit set).
    let t_exp = t0 + MAX_AGE + Duration::from_millis(10);
    mask_p.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.refresh(&clock, t_exp), (false, 1));
    assert!(!lim.open());
    let p_member = admitted.member_of(&lim, 0, (id_p, 0)).expect("p member");
    let over_after_exp = p_member.load.over.load(SeqCst);
    assert_ne!(over_after_exp & uncounted_bit(0), 0);
    assert_eq!(over_after_exp & OVER_MASK, 0);

    // Plain FIFO waiter queues behind the closed latch.
    lim.waits(true);

    // Fresh idle report arrives for P while routing_state() still panics.
    let t_fresh = t_exp + Duration::from_millis(10);
    monitor.apply_pushed_load(&prefill, 0, &QueuedSample(1), t_fresh);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_fresh),
        1
    );
    assert!(!lim.open());

    // P heals; rejoining an already-open decode worker retries P and clears only its uncounted bit.
    mask_p.store(0, SeqCst);
    let t_join = t_fresh + Duration::from_millis(10);
    let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let mut drops = DeferredDrops::default();
    let (woke, faults) = admitted.staffed_into(
        &lim,
        1,
        (&list_d2, &[id_d], None),
        None,
        (&clock, t_join),
        &mut drops,
    );
    drop(drops);
    assert_eq!(faults, 0);
    assert!(
        woke,
        "retrying P from uncounted to counted on an enforced queue pool must signal reopening for FIFO waiters"
    );
    let part = Part::default();
    assert!(lim.book(part, FIRST | DECODES));
    lim.unbook(FIRST | DECODES);
    lim.waits(false);
    assert!(lim.open());
    assert_kept_invariants(&admitted);
    drop((list_p, list_d1, list_d2));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn uncount_expired_uncounts_hysteresis_band_rule_against_stale_in_flight_clear() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask = Arc::new(AtomicU8::new(0));
    let worker = panicking_reads(
        ready_worker("http://hyst-cas:8000", MODEL),
        Arc::clone(&mask),
    );
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = Arc::new(DecisionClock::new());
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let mut admitted = Admitted::new(1);
    admitted.share_in_flight_wake(0x7001_0001, Arc::new(|| {}));
    admitted.name_signals(std::slice::from_ref(&held));
    let rule = LoadLimitRule {
        reopen: 50,
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(&[(QUEUED, 1.0), (CostTerm::InFlight, 10.0)], 10.0, None)
    };
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit("hyst", (i32::MIN, -1), vec![rule], enforce, [0]);
    let admitted = Arc::new(admitted);
    let lim = admitted.load_limits(0, MODEL).expect("hyst");
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    assert!(lim.open());

    // Push in_flight 0 -> 1 so load.queued (0) + 10 * sent.in_flight (1) = 10 crosses limit 10.
    worker.increment_load();
    assert!(!lim.open(), "1 in-flight request crosses limit 10");

    let t1 = t0 + Duration::from_secs(1);
    let t_exp = t1 + MAX_AGE + Duration::from_millis(10);
    let hook_admitted = Arc::clone(&admitted);
    let hook_clock = Arc::clone(&clock);
    let hook_monitor = Arc::clone(&monitor);
    let hook_worker = Arc::clone(&worker);
    let hook_mask = Arc::clone(&mask);
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_flag = Arc::clone(&hook_ran);
    at_the_rejudge(move || {
        hook_ran_flag.store(true, SeqCst);
        // Reported load 6 sits inside the [5, 10) hysteresis band and keeps the overload mark set.
        hook_monitor.apply_pushed_load(&hook_worker, 0, &QueuedSample(6), t1);
        hook_monitor.flush_pushed_for_test();
        assert_eq!(
            hook_admitted.reported(&hook_monitor.load_snapshot(), &hook_clock, t1),
            0
        );
        // Fail routing_state() at expiry while the 1->0 decrement CAS is still paused.
        hook_mask.store(PANIC_ROUTING_STATE, SeqCst);
        let (woke, faults) = hook_admitted.refresh(&hook_clock, t_exp);
        assert!(!woke);
        assert_eq!(faults, 1);
    });
    worker.decrement_load();
    assert!(hook_ran.load(SeqCst), "rejudge hook must have fired");

    let part = Part::default();
    assert!(
        !lim.book(part, FIRST),
        "stale in-flight clear CAS must not leave an expired hysteresis-band worker bookable"
    );
    assert!(!lim.open());
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );
    assert_eq!(
        admitted.refresh(&clock, t_exp + Duration::from_millis(1)),
        (false, 0)
    );
    assert_kept_invariants(&admitted);
    drop(list);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn uncount_expired_invalidates_expired_queue_rule_before_eviction_lookahead() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask = Arc::new(AtomicU8::new(0));
    let worker = panicking_reads(
        ready_worker("http://evict-exp:8000", MODEL),
        Arc::clone(&mask),
    );
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(0), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let queued_rule = LoadLimitRule {
        index: 0,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally),
        )
    };
    let expiring_rule = LoadLimitRule {
        index: 1,
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 100.0, None)
    };
    admitted.admit(
        "preempt",
        (i32::MIN, 99),
        vec![queued_rule, expiring_rule],
        look::putting_out(),
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("preempt");
    let id = worker_id(&*worker);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    admitted.staffed(&lim, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    assert!(lim.open_at(0));

    let victim = Part::default();
    let target = Target {
        id,
        ..Target::default()
    };
    assert!(admitted.record(BookedKey::Seed(1), &lim, victim, FIRST, &target));
    let listed = admitted
        .list_placed(&lim, (victim, FIRST, -50), &target, Carried::default())
        .expect("preemptible victim");
    assert!(admitted.sent_booked((0, BookedKey::Seed(1)), FIRST, (id, 0), (victim, Some(0)),));
    lim.sent_listed(&listed, Side::Single, Some((0, 0)));

    // Report counts the victim as queued, closing rule 0 while permissive expiring rule 1 is open.
    let t1 = t0 + Duration::from_millis(50);
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(1), t1);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 0);
    assert!(!lim.open_at(0));

    // Expire rule 1's signal while routing_state() panics.
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let t_exp = t1 + MAX_AGE + Duration::from_millis(10);
    assert_eq!(admitted.refresh(&clock, t_exp), (false, 1));

    // Eviction lookahead must not credit the victim on a worker with an expired queue rule.
    assert_eq!(
        lim.put_out(0, None),
        None,
        "expired queue rule must block eviction lookahead even when another rule is closed"
    );
    let m = admitted.member_of(&lim, 0, (id, 0)).expect("member");
    assert_ne!(
        m.load.over.load(SeqCst) & uncounted_bit(1),
        0,
        "expired expiring_rule must carry its uncounted bit"
    );

    // Once healed with a fresh report, the victim is eligible for eviction again.
    mask.store(0, SeqCst);
    let t_heal = t_exp + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(1), t_heal);
    monitor.flush_pushed_for_test();
    assert_eq!(
        admitted.reported(&monitor.load_snapshot(), &clock, t_heal),
        0
    );
    let out_list = lim.put_out_list().expect("put_out list");
    assert_eq!(lim.put_out(0, None), Some(-50));
    assert!(out_list.let_go(&listed));
    assert!(out_list.ended(&listed));
    assert_kept_invariants(&admitted);
    drop(list);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn fifo_wake_prunes_dropped_decode_list_before_booking_pd_turn() {
    let registry = Arc::new(WorkerRegistry::new());
    let prefill_full = ready_worker("http://pd-fifo-p-full:8000", MODEL);
    let prefill_idle = ready_worker("http://pd-fifo-p-idle:8000", MODEL);
    let decode_idle = ready_worker("http://pd-fifo-d-idle:8000", MODEL);
    let decode_full = ready_worker("http://pd-fifo-d-full:8000", MODEL);
    for w in [&prefill_full, &prefill_idle, &decode_idle, &decode_full] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&prefill_full, 0, &QueuedSample(10), t0);
    monitor.apply_pushed_load(&prefill_idle, 0, &QueuedSample(0), t0);
    monitor.apply_pushed_load(&decode_idle, 0, &QueuedSample(0), t0);
    monitor.apply_pushed_load(&decode_full, 0, &QueuedSample(10), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    let prefill_rule = LoadLimitRule {
        role: "prefill",
        index: 0,
        pool: 0,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )
    };
    let decode_rule = LoadLimitRule {
        role: "decode",
        index: 1,
        pool: 1,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )
    };
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit(
        "pd_prune",
        (i32::MIN, -1),
        vec![prefill_rule, decode_rule],
        enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("pd_prune");
    let (id_pf, id_pi, id_di, id_df) = (
        worker_id(&*prefill_full),
        worker_id(&*prefill_idle),
        worker_id(&*decode_idle),
        worker_id(&*decode_full),
    );

    // Join decode [idle D, full Q] then [Q], and full prefill; drop the first decode list.
    let list_d1: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&decode_idle), Arc::clone(&decode_full)]);
    let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode_full)]);
    let list_p1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill_full)]);
    admitted.staffed(
        &lim,
        1,
        (&list_d1, &[id_di, id_df], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.staffed(&lim, 1, (&list_d2, &[id_df], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim, 0, (&list_p1, &[id_pf], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    drop(list_d1);

    // Ticket waits on full prefill; new idle prefill joins with no expiry or pending retry.
    lim.waits(true);
    let list_p2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill_idle)]);
    let mut drops = DeferredDrops::default();
    let (_, faults) = admitted.staffed_into(
        &lim,
        0,
        (&list_p2, &[id_pi], None),
        Some(&s0),
        (&clock, t0),
        &mut drops,
    );
    drop(drops);
    assert_eq!(faults, 0);

    let part = Part::default();
    assert!(
        !lim.book(part, FIRST | DECODES),
        "new idle prefill must reconcile dropped decode list before FIFO wake can book departed D"
    );
    lim.waits(false);
    assert!(!lim.open());
    assert!(
        admitted.member_of(&lim, 1, (id_di, 0)).is_none(),
        "departed decode worker D must be pruned before waking PD waiters"
    );
    assert_kept_invariants(&admitted);
    drop((list_d2, list_p1, list_p2));
}

#[test]
fn retry_sync_left_stays_linear_and_preserves_shared_pool_links() {
    const MODELS: usize = 64;
    let mut admitted = Admitted::new(MODELS + 1);
    for idx in 0..=MODELS {
        let mut rules = vec![LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)
        }];
        if idx == 1 {
            rules.push(LoadLimitRule {
                role: "decode",
                index: 1,
                pool: 1,
                ..load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)
            });
        }
        admitted.admit(
            &format!("rc-{idx}"),
            (i32::MIN, -1),
            rules,
            COUNT_ONLY,
            [idx],
        );
    }
    let lims: Vec<_> = (0..=MODELS)
        .map(|idx| {
            admitted
                .load_limits(idx, &format!("model-{idx}"))
                .expect("admission")
        })
        .collect();
    let clock = DecisionClock::new();
    let now = Instant::now();
    let mask = Arc::new(AtomicU8::new(0));
    let k = panicking_reads(
        ready_worker("http://retry-cleanup-linear:8000", "model-0"),
        Arc::clone(&mask),
    );
    let id_k = worker_id(&*k);

    let mut lists = Vec::with_capacity(MODELS);
    for lim in lims.iter().take(MODELS) {
        let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
        admitted.staffed(lim, 0, (&l, &[id_k], None), None, &clock, now);
        lists.push(Some(l));
    }
    // Model 1 also holds K in pool 1 so pool-0 departure must preserve model 1's retry link.
    let list_m1_decode: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
    admitted.staffed(
        &lims[1],
        1,
        (&list_m1_decode, &[id_k], None),
        None,
        &clock,
        now,
    );

    // Put K into retry across all 64 models.
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.swept(&clock, now + Duration::from_secs(1)).1, 1);
    assert_kept_invariants(&admitted);

    // Drop 32 pool-0 lists (including model 1's pool-0 list while its pool-1 list survives).
    for (idx, slot) in lists.iter_mut().enumerate() {
        if idx % 2 == 1 {
            *slot = None;
        }
    }
    let l_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k)]);
    let probes = retry_cleanup_probes(|| {
        let mut drops = DeferredDrops::default();
        let _ = admitted.staffed_into(
            &lims[MODELS],
            0,
            (&l_new, &[id_k], None),
            None,
            (&clock, now + Duration::from_secs(2)),
            &mut drops,
        );
        drop(drops);
    });
    // 34 surviving memberships (32 even models + model 1 pool 1 + model 64) vs 32 * 34 = 1088 quadratic.
    assert!(
        (MODELS / 2..=MODELS + 4).contains(&probes),
        "Retry::sync_left must scan surviving memberships once ({}..={}), got {probes} probes",
        MODELS / 2,
        MODELS + 4
    );
    assert!(
        admitted
            .kept
            .lock()
            .retry
            .for_limits(lims[1].number())
            .is_some_and(|ks| ks.contains(&(id_k, 0))),
        "model 1's retry link must stay present while pool 1 still holds K"
    );
    assert_kept_invariants(&admitted);
    mask.store(0, SeqCst);
    drop((lists, list_m1_decode, l_new));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn rebind_panic_invalidates_outgoing_retry_and_retains_dirty_for_reconciliation() {
    #[derive(Clone, Copy, Debug)]
    enum RebindPath {
        Restated,
        PrunePool,
        ReconcileKeys,
    }
    for path in [
        RebindPath::Restated,
        RebindPath::PrunePool,
        RebindPath::ReconcileKeys,
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let a1 = ready_worker("http://revive-a1:8000", MODEL);
        let mask_a2 = Arc::new(AtomicU8::new(0));
        let a2 = panicking_reads(
            ready_worker("http://revive-a2:8000", MODEL),
            Arc::clone(&mask_a2),
        );
        let other = ready_worker("http://revive-other:8000", MODEL);
        for w in [&a1, &a2, &other] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&a1, 0, &QueuedSample(10), t0);
        monitor.apply_pushed_load(&a2, 0, &QueuedSample(0), t0);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(10), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(2);
        let rule = || {
            load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )
        };
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        admitted.admit("revive", (i32::MIN, -1), vec![rule()], enforce, [0]);
        admitted.admit("peer", (i32::MIN, -1), vec![rule()], enforce, [1]);
        let lim = admitted.load_limits(0, MODEL).expect("revive");
        let lim_peer = admitted.load_limits(1, "peer-model").expect("peer");
        let (id_a, id_other) = (worker_id(&*a1), worker_id(&*other));

        let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
        let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(&lim, 0, (&list_a1, &[id_a], None), Some(&s0), &clock, t0);
        admitted.staffed(
            &lim,
            0,
            (&list_other, &[id_other], None),
            Some(&s0),
            &clock,
            t0,
        );
        assert_eq!(admitted.reported(&s0, &clock, t0), 0);
        assert!(!lim.open(), "both A1 and other start full");

        // Join idle A2 at the same key while its routing_state() panics, placing A2 into retry.
        mask_a2.store(PANIC_ROUTING_STATE, SeqCst);
        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
        let mut drops = DeferredDrops::default();
        let (_, faults) = admitted.staffed_into(
            &lim,
            0,
            (&list_a2, &[id_a], None),
            Some(&s0),
            (&clock, t0),
            &mut drops,
        );
        drop(drops);
        assert_eq!(faults, 1);
        assert!(!lim.open());

        // Drop A2's list and let A2 recover.
        drop(list_a2);
        mask_a2.store(0, SeqCst);

        // Restoring A1 panics in Held::of during sweep, prune_pool, or reconcile_keys.
        let t1 = t0 + Duration::from_secs(1);
        let list_peer: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(|w| {
                if w.url() == "http://revive-a1:8000" {
                    panic_any("simulated Held::of panic restoring A1");
                }
            });
            match path {
                RebindPath::Restated => {
                    let _ = admitted.swept(&clock, t1);
                }
                RebindPath::PrunePool => {
                    let list_other2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
                    admitted.staffed(&lim, 0, (&list_other2, &[id_other], None), None, &clock, t1);
                }
                RebindPath::ReconcileKeys => {
                    // Joining shared `other` into `lim_peer` skips `lim`'s prune_pool and reaches
                    // `reconcile_keys` via `pending_for_affected`.
                    admitted.staffed(
                        &lim_peer,
                        0,
                        (&list_peer, &[id_other], None),
                        None,
                        &clock,
                        t1,
                    );
                }
            }
        }));
        assert!(
            unwound.is_err(),
            "Held::of hook must unwind rebind ({path:?})"
        );
        assert!(
            admitted.kept.lock().dirty.contains_key(&(id_a, 0)),
            "dirty must remain retained for subsequent reconciliation ({path:?})"
        );
        assert_kept_invariants(&admitted);

        // Next unrelated incremental publication must NOT retry departed A2 and count it as free.
        let t2 = t1 + Duration::from_millis(50);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(10), t2);
        monitor.flush_pushed_for_test();
        assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t2), 0);
        assert!(
            !lim.book(Part::default(), FIRST),
            "unrelated publication must not revive departed A2 after rebind panic ({path:?})"
        );
        assert!(!lim.open());

        // Once Held::of succeeds, reconciliation restores full A1 cleanly.
        let list_other3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(&lim, 0, (&list_other3, &[id_other], None), None, &clock, t2);
        assert!(
            admitted.kept.lock().workers[&(id_a, 0)].holds(&a1),
            "retained dirty key must reconcile back to A1 ({path:?})"
        );
        assert!(!lim.open());
        assert_kept_invariants(&admitted);
        drop((list_a1, list_other, list_other3, list_peer));
    }
}

#[test]
fn single_pool_affected_admission_prunes_dropped_list_when_other_pool_rebinds_shared_key() {
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };

    // Case 1: decode-only A (1 enforced pool) and two-pool PD B share decode key K.
    {
        let mut admitted = Admitted::new(2);
        let rule = |role: &'static str, index: usize, pool: usize| LoadLimitRule {
            role,
            index,
            pool,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        admitted.admit(
            "decode-a",
            (i32::MIN, -1),
            vec![rule("decode", 0, 1)],
            enforce,
            [0],
        );
        admitted.admit(
            "pd-b",
            (i32::MIN, -1),
            vec![rule("prefill", 0, 0), rule("decode", 1, 1)],
            enforce,
            [1],
        );
        let lim_a = admitted.load_limits(0, "model-a").expect("decode-a");
        let lim_b = admitted.load_limits(1, "model-b").expect("pd-b");
        assert_eq!(lim_a.enforced_queue_pools(), DECODES);
        assert_eq!(lim_b.enforced_queue_pools(), FIRST | DECODES);

        let k_idle = ready_worker("http://single-pool-k:8000", "model-a");
        let k_unready = ready_worker("http://single-pool-k:8000", "model-b");
        k_unready.set_status(WorkerStatus::NotReady);
        let d_idle = ready_worker("http://single-pool-d:8000", "model-a");
        let p_idle = ready_worker("http://single-pool-p:8000", "model-b");
        let (id_k, id_d, id_p) = (
            worker_id(&*k_idle),
            worker_id(&*d_idle),
            worker_id(&*p_idle),
        );
        assert_eq!(id_k, worker_id(&*k_unready));

        // A joins [K, idle D] then [K]; B replaces K with unready K', leaving live D as A's lone slot.
        let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_idle), Arc::clone(&d_idle)]);
        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_idle)]);
        admitted.staffed(&lim_a, 1, (&list_a1, &[id_k, id_d], None), None, &clock, t0);
        admitted.staffed(&lim_a, 1, (&list_a2, &[id_k], None), None, &clock, t0);

        let list_b_dec: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_unready)]);
        admitted.staffed(&lim_b, 1, (&list_b_dec, &[id_k], None), None, &clock, t0);
        assert!(lim_a.book(Part::default(), DECODES));
        assert!(!lim_a.book(Part::default(), DECODES));

        // A drops [K, idle D] while 1 turn is out, B drops K', and B joins prefill P; restoring
        // A's idle K must also prune A's dropped [K, D] before A can grant a second turn.
        drop((list_a1, list_b_dec));
        let list_b_pre: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p_idle)]);
        admitted.staffed(&lim_b, 0, (&list_b_pre, &[id_p], None), None, &clock, t0);

        assert!(
            !lim_a.book(Part::default(), DECODES),
            "single-pool A must prune dropped [K, D] before granting a second turn against departed D"
        );
        assert!(!lim_a.open());
        assert!(
            admitted.member_of(&lim_a, 1, (id_d, 0)).is_none(),
            "departed worker D must be retired from single-pool A"
        );
        assert!(admitted.kept.lock().workers[&(id_k, 0)].holds(&k_idle));

        // Releasing A's one outstanding turn frees exactly K's single slot.
        lim_a.unbook(DECODES);
        assert!(lim_a.book(Part::default(), DECODES));
        assert!(!lim_a.book(Part::default(), DECODES));
        lim_a.unbook(DECODES);
        assert_kept_invariants(&admitted);
        drop((list_a2, list_b_pre));
    }

    // Case 2: both A and B are single-pool admissions on pool 0; pruning (B, 0) must still prune (A, 0).
    {
        let mut admitted = Admitted::new(2);
        let rule = || load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally));
        admitted.admit("single-a", (i32::MIN, -1), vec![rule()], enforce, [0]);
        admitted.admit("single-b", (i32::MIN, -1), vec![rule()], enforce, [1]);
        let lim_a = admitted.load_limits(0, "model-a").expect("single-a");
        let lim_b = admitted.load_limits(1, "model-b").expect("single-b");

        let k_idle = ready_worker("http://single-p0-k:8000", "model-a");
        let k_unready = ready_worker("http://single-p0-k:8000", "model-b");
        k_unready.set_status(WorkerStatus::NotReady);
        let d_idle = ready_worker("http://single-p0-d:8000", "model-a");
        let other = ready_worker("http://single-p0-other:8000", "model-b");
        let (id_k, id_d, id_other) = (worker_id(&*k_idle), worker_id(&*d_idle), worker_id(&*other));

        let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_idle), Arc::clone(&d_idle)]);
        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_idle)]);
        admitted.staffed(&lim_a, 0, (&list_a1, &[id_k, id_d], None), None, &clock, t0);
        admitted.staffed(&lim_a, 0, (&list_a2, &[id_k], None), None, &clock, t0);

        let list_b_k: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_unready)]);
        admitted.staffed(&lim_b, 0, (&list_b_k, &[id_k], None), None, &clock, t0);
        assert!(lim_a.book(Part::default(), FIRST));
        assert!(!lim_a.book(Part::default(), FIRST));

        drop((list_a1, list_b_k));
        let list_b_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(
            &lim_b,
            0,
            (&list_b_other, &[id_other], None),
            None,
            &clock,
            t0,
        );

        assert!(
            !lim_a.book(Part::default(), FIRST),
            "pruning (B, 0) must still prune affected (A, 0) so departed D cannot grant a second turn"
        );
        assert!(admitted.member_of(&lim_a, 0, (id_d, 0)).is_none());
        lim_a.unbook(FIRST);
        assert_kept_invariants(&admitted);
        drop((list_a2, list_b_other));
    }
}

#[test]
fn cross_pool_prune_batches_dead_lists_and_reconciles_shared_worker_linearly() {
    const MODELS: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(MODELS);
    for idx in 0..MODELS {
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        admitted.admit(
            &format!("batch-pd-{idx}"),
            (i32::MIN, -1),
            vec![prefill_rule, decode_rule],
            enforce,
            [idx],
        );
    }
    let lims: Vec<_> = (0..MODELS)
        .map(|idx| {
            admitted
                .load_limits(idx, &format!("model-{idx}"))
                .expect("batch-pd")
        })
        .collect();
    let clock = DecisionClock::new();
    let now = Instant::now();
    let p = ready_worker("http://batch-prune-p:8000", "model-0");
    let d = ready_worker("http://batch-prune-d:8000", "model-0");
    let (id_p, id_d) = (worker_id(&*p), worker_id(&*d));

    let mut prefill_lists = Vec::with_capacity(MODELS);
    let mut decode_lists = Vec::with_capacity(MODELS);
    for lim in &lims {
        let lp: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p)]);
        let ld: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d)]);
        admitted.staffed(lim, 0, (&lp, &[id_p], None), None, &clock, now);
        admitted.staffed(lim, 1, (&ld, &[id_d], None), None, &clock, now);
        prefill_lists.push(lp);
        decode_lists.push(Some(ld));
    }
    // Give model 0 a second decode list to drop alongside models 1..MODELS while keeping its first live.
    let m0_extra_decode: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d)]);
    admitted.staffed(
        &lims[0],
        1,
        (&m0_extra_decode, &[id_d], None),
        None,
        &clock,
        now,
    );
    drop(m0_extra_decode);
    for slot in decode_lists.iter_mut().skip(1) {
        *slot = None;
    }

    let p_rejoin: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p)]);
    let probes = provenance_probes(|| {
        admitted.staffed(&lims[0], 0, (&p_rejoin, &[id_p], None), None, &clock, now);
    });
    // Linear: one scan of P's refs (~65) + one batched scan of D's refs (~65) vs 64 + 63 + ... + 2 (~2200).
    assert!(
        (2 * MODELS..=3 * MODELS).contains(&probes),
        "cross-pool pruning across {MODELS} PD models must batch dead lists linearly ({}..={}), got {probes} probes",
        2 * MODELS,
        3 * MODELS
    );
    assert!(
        admitted.member_of(&lims[0], 1, (id_d, 0)).is_some(),
        "model 0 must keep its surviving live decode list for D"
    );
    assert!(lims[0].open());
    for (idx, lim) in lims.iter().enumerate().skip(1) {
        assert!(
            admitted.member_of(lim, 1, (id_d, 0)).is_none(),
            "dropped decode list for model {idx} must retire D"
        );
        assert!(
            !lim.open(),
            "model {idx} latch must close after decode D retires"
        );
    }
    assert_kept_invariants(&admitted);
    drop((prefill_lists, decode_lists, p_rejoin));
}

#[test]
fn chain_of_survivor_rebinds_scans_newly_discovered_keys_linearly() {
    const CHAIN: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(CHAIN + 1);
    for idx in 0..CHAIN {
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: usize::from(idx == 0),
            pool: 1,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        let rules = if idx == 0 {
            let prefill_rule = LoadLimitRule {
                role: "prefill",
                index: 0,
                pool: 0,
                ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
            };
            vec![prefill_rule, decode_rule]
        } else {
            vec![decode_rule]
        };
        admitted.admit(
            &format!("chain-pd-{idx}"),
            (i32::MIN, -1),
            rules,
            enforce,
            [idx],
        );
    }
    admitted.admit(
        "chain-unrelated",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )],
        enforce,
        [CHAIN],
    );
    let lims: Vec<_> = (0..CHAIN)
        .map(|idx| {
            admitted
                .load_limits(idx, &format!("chain-model-{idx}"))
                .expect("chain-pd")
        })
        .collect();
    let lim_unrelated = admitted
        .load_limits(CHAIN, "chain-unrelated-model")
        .expect("chain-unrelated");

    let clock = DecisionClock::new();
    let now = Instant::now();
    // Seed an unrelated pending retry key so non-empty `retry` also stays linear across rounds.
    let mask_unrelated = Arc::new(AtomicU8::new(0));
    let w_unrelated = panicking_reads(
        ready_worker("http://chain-unrelated:8000", "chain-unrelated-model"),
        Arc::clone(&mask_unrelated),
    );
    let id_unrel = worker_id(&*w_unrelated);
    let list_unrel: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_unrelated)]);
    admitted.staffed(
        &lim_unrelated,
        0,
        (&list_unrel, &[id_unrel], None),
        None,
        &clock,
        now,
    );
    mask_unrelated.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.swept(&clock, now + Duration::from_secs(1)).1, 1);

    let shared_d = ready_worker("http://chain-shared-d:8000", "chain-model-63");
    let id_d = worker_id(&*shared_d);
    let list_d_live: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared_d)]);
    admitted.staffed(
        &lims[CHAIN - 1],
        1,
        (&list_d_live, &[id_d], None),
        None,
        &clock,
        now,
    );

    let mut kept_workers = Vec::with_capacity(CHAIN - 1);
    let mut kept_lists = Vec::with_capacity(CHAIN - 1);
    let mut dropped_lists = Vec::with_capacity(CHAIN - 1);
    let mut key_ids = Vec::with_capacity(CHAIN - 1);
    for idx in 1..CHAIN {
        let url = format!("http://chain-rebind-{idx}:8000");
        let k_keep = ready_worker(&url, &format!("chain-model-{idx}"));
        let k_drop = ready_worker(&url, &format!("chain-model-{}", idx - 1));
        let id = worker_id(&*k_keep);
        assert_eq!(id, worker_id(&*k_drop));
        let l_keep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_keep)]);
        let l_drop: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&k_drop), Arc::clone(&shared_d)]);
        admitted.staffed(&lims[idx], 1, (&l_keep, &[id], None), None, &clock, now);
        admitted.staffed(
            &lims[idx - 1],
            1,
            (&l_drop, &[id, id_d], None),
            None,
            &clock,
            now,
        );
        kept_workers.push(k_keep);
        kept_lists.push(l_keep);
        dropped_lists.push(l_drop);
        key_ids.push(id);
    }
    drop(dropped_lists);

    let p0 = ready_worker("http://chain-p0:8000", "chain-model-0");
    let id_p0 = worker_id(&*p0);
    let list_p0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let mut retry_probes = 0;
    let mut prov_probes = 0;
    let mut list_probes = 0;
    let visits = scope_key_visits(|| {
        retry_probes = pending_retry_probes(|| {
            prov_probes = provenance_probes(|| {
                list_probes = pool_list_probes(|| {
                    admitted.staffed(
                        &lims[0],
                        0,
                        (&list_p0, &[id_p0], None),
                        None,
                        &clock,
                        now + Duration::from_secs(2),
                    );
                });
            });
        });
    });
    assert!(
        (CHAIN..=2 * CHAIN).contains(&visits),
        "rebind chain of {CHAIN} models must expand each newly discovered key once ({CHAIN}..={}), got {visits} visits",
        2 * CHAIN
    );
    assert_eq!(
        retry_probes, 0,
        "unrelated pending retry key must never be probed across the {CHAIN}-round rebind chain"
    );
    assert!(
        (3 * CHAIN..=8 * CHAIN).contains(&prov_probes),
        "shared worker across {CHAIN}-round rebind chain must coalesce provenance probes ({}..={}), got {prov_probes} probes",
        3 * CHAIN,
        8 * CHAIN
    );
    assert!(
        (2 * CHAIN..=12 * CHAIN).contains(&list_probes),
        "{CHAIN}-round rebind chain must scan pool lists linearly ({}..={}), got {list_probes} probes",
        2 * CHAIN,
        12 * CHAIN
    );
    for (offset, (&id, k_keep)) in key_ids.iter().zip(&kept_workers).enumerate() {
        let idx = offset + 1;
        assert!(
            admitted.kept.lock().workers[&(id, 0)].holds(k_keep),
            "chain link {idx} must restore A_{idx}'s surviving registration"
        );
        assert!(admitted.member_of(&lims[idx], 1, (id, 0)).is_some());
        assert!(admitted.member_of(&lims[idx - 1], 1, (id, 0)).is_none());
    }
    assert!(admitted.member_of(&lims[CHAIN - 1], 1, (id_d, 0)).is_some());
    for (idx, lim) in lims.iter().enumerate().take(CHAIN - 1) {
        assert!(
            admitted.member_of(lim, 1, (id_d, 0)).is_none(),
            "shared D must leave dropped decode model {idx}"
        );
    }
    assert_kept_invariants(&admitted);
    mask_unrelated.store(0, SeqCst);
    drop((kept_lists, list_d_live, list_p0, list_unrel));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn rebind_panic_invalidates_outgoing_capacity_and_closes_latch_across_all_paths() {
    #[derive(Clone, Copy, Debug)]
    enum RebindPath {
        Restated,
        PrunePool,
        ReconcileKeys,
    }
    for path in [
        RebindPath::Restated,
        RebindPath::PrunePool,
        RebindPath::ReconcileKeys,
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let a1 = ready_worker("http://inval-a1:8000", MODEL);
        let mask_a2 = Arc::new(AtomicU8::new(0));
        let a2 = panicking_reads(
            ready_worker("http://inval-a2:8000", MODEL),
            Arc::clone(&mask_a2),
        );
        let other = ready_worker("http://inval-other:8000", MODEL);
        for w in [&a1, &a2, &other] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&a1, 0, &QueuedSample(10), t0);
        monitor.apply_pushed_load(&a2, 0, &QueuedSample(0), t0);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(10), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(2);
        let rule = || {
            load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )
        };
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        admitted.admit("inval", (i32::MIN, -1), vec![rule()], enforce, [0]);
        admitted.admit("peer", (i32::MIN, -1), vec![rule()], enforce, [1]);
        let lim = admitted.load_limits(0, MODEL).expect("inval");
        let lim_peer = admitted.load_limits(1, "peer-model").expect("peer");
        let (id_a, id_other) = (worker_id(&*a1), worker_id(&*other));

        let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
        let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(&lim, 0, (&list_a1, &[id_a], None), Some(&s0), &clock, t0);
        admitted.staffed(
            &lim,
            0,
            (&list_other, &[id_other], None),
            Some(&s0),
            &clock,
            t0,
        );
        assert_eq!(admitted.reported(&s0, &clock, t0), 0);
        assert!(!lim.open(), "A1 and other start full");

        // Count idle A2 at the same key, so A2 holds the only free slot.
        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
        admitted.staffed(&lim, 0, (&list_a2, &[id_a], None), Some(&s0), &clock, t0);
        assert!(lim.open(), "idle A2 must open the latch");

        // Full A2 report panics in routing_state(): non-expiring rule keeps A2's free slot pending retry.
        let t1 = t0 + Duration::from_millis(50);
        mask_a2.store(PANIC_ROUTING_STATE, SeqCst);
        monitor.apply_pushed_load(&a2, 0, &QueuedSample(10), t1);
        monitor.flush_pushed_for_test();
        assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 1);
        assert!(
            lim.open(),
            "failed restate on non-expiring rule keeps A2 free pending retry"
        );

        // Drop A2's list and let A2 recover; restoring A1 unwinds in Held::of.
        drop(list_a2);
        mask_a2.store(0, SeqCst);
        let t2 = t1 + Duration::from_secs(1);
        let list_peer: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(|w| {
                if w.url() == "http://inval-a1:8000" {
                    panic_any("simulated Held::of panic restoring A1");
                }
            });
            match path {
                RebindPath::Restated => {
                    let _ = admitted.swept(&clock, t2);
                }
                RebindPath::PrunePool => {
                    let list_other2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
                    admitted.staffed(&lim, 0, (&list_other2, &[id_other], None), None, &clock, t2);
                }
                RebindPath::ReconcileKeys => {
                    admitted.staffed(
                        &lim_peer,
                        0,
                        (&list_peer, &[id_other], None),
                        None,
                        &clock,
                        t2,
                    );
                }
            }
        }));
        assert!(
            unwound.is_err(),
            "Held::of hook must unwind rebind ({path:?})"
        );
        assert!(
            !lim.open(),
            "outgoing latch must close before fallible rebind can unwind ({path:?})"
        );
        assert!(
            !lim.book(Part::default(), FIRST),
            "departed A2's existing free slot must be invalidated before unwind ({path:?})"
        );
        assert!(admitted.kept.lock().dirty.contains_key(&(id_a, 0)));
        assert!(!admitted.kept.lock().retry.contains(&(id_a, 0)));
        assert_kept_invariants(&admitted);

        // Next unrelated incremental publication must not leave departed A2 bookable.
        let t3 = t2 + Duration::from_millis(50);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(10), t3);
        monitor.flush_pushed_for_test();
        assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t3), 0);
        assert!(
            !lim.book(Part::default(), FIRST),
            "unrelated publication must not leave departed A2 bookable after rebind panic ({path:?})"
        );
        assert!(!lim.open());

        // Even an idle publication for A2's own URL must not revive invalidated departed A2.
        let t4 = t3 + Duration::from_millis(50);
        monitor.apply_pushed_load(&a2, 0, &QueuedSample(0), t4);
        monitor.flush_pushed_for_test();
        assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t4), 0);
        assert!(
            !lim.book(Part::default(), FIRST),
            "own-URL publication must not revive departed A2 after rebind panic ({path:?})"
        );
        assert!(!lim.open());

        // Once Held::of stops panicking, restoring idle A1 reopens cleanly (or rejoining A2 rebinds fresh).
        let t5 = t4 + Duration::from_millis(50);
        if matches!(path, RebindPath::ReconcileKeys) {
            // Rejoining A2 itself in a new live list must replace retired members with fresh ones.
            let list_a2_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
            admitted.staffed(&lim, 0, (&list_a2_new, &[id_a], None), None, &clock, t5);
            assert!(
                lim.open(),
                "rejoining A2 in a fresh live list must reopen latch"
            );
            assert!(lim.book(Part::default(), FIRST));
            lim.unbook(FIRST);
            drop(list_a2_new);
        } else {
            monitor.apply_pushed_load(&a1, 0, &QueuedSample(0), t5);
            monitor.flush_pushed_for_test();
            let list_other3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
            admitted.staffed(
                &lim,
                0,
                (&list_other3, &[id_other], None),
                Some(&monitor.load_snapshot()),
                &clock,
                t5,
            );
            assert!(admitted.kept.lock().workers[&(id_a, 0)].holds(&a1));
            assert!(
                lim.open(),
                "restoring idle A1 must reopen latch cleanly ({path:?})"
            );
            assert!(lim.book(Part::default(), FIRST));
            lim.unbook(FIRST);
            drop(list_other3);
        }
        assert_kept_invariants(&admitted);
        drop((list_a1, list_other, list_peer));
    }
}

#[test]
fn failed_survivor_rebind_preserves_placement_veto_for_still_listed_full_worker() {
    #[derive(Clone, Copy, Debug)]
    enum RebindPath {
        Restated,
        PrunePool,
        ReconcileKeys,
    }
    for path in [
        RebindPath::Restated,
        RebindPath::PrunePool,
        RebindPath::ReconcileKeys,
    ] {
        let mut admitted = Admitted::new(3);
        let cap_one = || load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
        admitted.admit("veto", (i32::MIN, -1), vec![cap_one()], COUNT_ONLY, [0]);
        admitted.admit("left", (i32::MIN, -1), vec![cap_one()], COUNT_ONLY, [1]);
        admitted.admit("peer", (i32::MIN, -1), vec![cap_one()], COUNT_ONLY, [2]);
        let lim = admitted.load_limits(0, MODEL).expect("veto");
        let lim_left = admitted.load_limits(1, "left-model").expect("left");
        let lim_peer = admitted.load_limits(2, "peer-model").expect("peer");

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        let a1 = ready_worker("http://veto-a:8000", MODEL);
        a1.increment_load();
        let mask_a2 = Arc::new(AtomicU8::new(0));
        let a2 = panicking_reads(
            ready_worker("http://veto-a:8000", MODEL),
            Arc::clone(&mask_a2),
        );
        let other = ready_worker("http://veto-other:8000", MODEL);
        let (id_a, id_other) = (worker_id(&*a1), worker_id(&*other));
        assert_eq!(id_a, worker_id(&*a2));

        let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
        let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(&lim, 0, (&list_a1, &[id_a], None), None, &clock, t0);
        admitted.staffed(&lim, 0, (&list_other, &[id_other], None), None, &clock, t0);
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id_a, 0)),
            Some(true),
            "full A1 starts vetoed at cap 1 ({path:?})"
        );

        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
        let list_a2_left: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
        admitted.staffed(&lim, 0, (&list_a2, &[id_a], None), None, &clock, t0);
        admitted.staffed(
            &lim_left,
            0,
            (&list_a2_left, &[id_a], None),
            None,
            &clock,
            t0,
        );
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id_a, 0)),
            Some(false)
        );

        let t1 = t0 + Duration::from_secs(1);
        if matches!(path, RebindPath::ReconcileKeys) {
            mask_a2.store(PANIC_ROUTING_STATE, SeqCst);
            assert_eq!(admitted.swept(&clock, t1).1, 1);
            mask_a2.store(0, SeqCst);
        }

        drop((list_a2, list_a2_left));
        let t2 = t1 + Duration::from_secs(1);
        let list_peer: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(|w| {
                if w.url() == "http://veto-a:8000" {
                    panic_any("simulated Held::of panic restoring A1");
                }
            });
            match path {
                RebindPath::Restated => {
                    let _ = admitted.swept(&clock, t2);
                }
                RebindPath::PrunePool => {
                    let list_other2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
                    admitted.staffed(&lim, 0, (&list_other2, &[id_other], None), None, &clock, t2);
                }
                RebindPath::ReconcileKeys => {
                    admitted.staffed(
                        &lim_peer,
                        0,
                        (&list_peer, &[id_other], None),
                        None,
                        &clock,
                        t2,
                    );
                }
            }
        }));
        assert!(unwound.is_err(), "rebind hook must unwind ({path:?})");
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id_a, 0)),
            Some(true),
            "failed survivor rebind must keep placement veto for still-listed full A1 ({path:?})"
        );
        if !matches!(path, RebindPath::PrunePool) {
            assert_eq!(
                admitted
                    .verdicts(&lim_left, Some(-100))
                    .overloaded(Role::Single, (id_a, 0)),
                None,
                "departed membership must not keep a verdict ({path:?})"
            );
        }
        assert_kept_invariants(&admitted);

        let t3 = t2 + Duration::from_secs(1);
        assert_eq!(admitted.swept(&clock, t3).1, 0);
        assert!(admitted.kept.lock().workers[&(id_a, 0)].holds(&a1));
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id_a, 0)),
            Some(true)
        );
        assert_eq!(
            admitted
                .verdicts(&lim_left, Some(-100))
                .overloaded(Role::Single, (id_a, 0)),
            None
        );

        a1.decrement_load();
        let t4 = t3 + Duration::from_secs(1);
        assert_eq!(admitted.swept(&clock, t4).1, 0);
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id_a, 0)),
            Some(false)
        );
        assert_kept_invariants(&admitted);
        drop((list_a1, list_other, list_peer));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn interrupted_rejoin_of_retired_worker_does_not_make_it_bookable_without_live_list() {
    let registry = Arc::new(WorkerRegistry::new());
    let a1 = ready_worker("http://rejoin-a:8000", MODEL);
    a1.increment_load();
    let a2 = ready_worker("http://rejoin-a:8000", MODEL);
    a2.set_status(WorkerStatus::NotReady);
    let b = ready_worker("http://rejoin-b:8000", MODEL);
    let other = ready_worker("http://rejoin-other:8000", "other-model");
    for w in [&a1, &b, &other] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let mut admitted = Admitted::new(2);
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit(
        "cap1",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)],
        enforce,
        [0],
    );
    admitted.admit(
        "other",
        (i32::MIN, -1),
        vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
        COUNT_ONLY,
        [1],
    );
    let lim = admitted.load_limits(0, MODEL).expect("cap1");
    let lim_other = admitted.load_limits(1, "other-model").expect("other");
    let (id_a, id_b, id_other) = (worker_id(&*a1), worker_id(&*b), worker_id(&*other));
    assert_eq!(id_a, worker_id(&*a2));

    let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    admitted.staffed(&lim, 0, (&list_a1, &[id_a], None), None, &clock, t0);
    admitted.staffed(
        &lim_other,
        0,
        (&list_other, &[id_other], None),
        Some(&s0),
        &clock,
        t0,
    );
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    assert!(!lim.open(), "full A1 must keep latch closed");

    let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
    admitted.staffed(&lim, 0, (&list_a2, &[id_a], None), None, &clock, t0);
    assert!(!lim.open(), "unready A2 must keep latch closed");

    drop(list_a2);
    let t1 = t0 + Duration::from_secs(1);
    let unwound_rebind = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_held_of(|w| {
            if w.url() == "http://rejoin-a:8000" {
                panic_any("simulated Held::of panic restoring A1");
            }
        });
        let _ = admitted.swept(&clock, t1);
    }));
    assert!(unwound_rebind.is_err());
    assert!(!lim.open());

    a2.set_status(WorkerStatus::Ready);
    let list_a2_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2), Arc::clone(&b)]);
    let t2 = t1 + Duration::from_secs(1);
    let unwound_join = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|w| {
            if w.url() == "http://rejoin-b:8000" {
                panic_any("simulated runtime_state panic on B");
            }
        });
        admitted.staffed(&lim, 0, (&list_a2_b, &[id_a, id_b], None), None, &clock, t2);
    }));
    assert!(unwound_join.is_err());
    drop(list_a2_b);

    let t3 = t2 + Duration::from_millis(50);
    monitor.apply_pushed_load(&other, 0, &QueuedSample(2), t3);
    monitor.flush_pushed_for_test();
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t3), 0);
    assert!(
        !lim.open(),
        "unrelated publication must not open latch for retired A2 after interrupted rejoin"
    );
    assert!(
        !lim.book(Part::default(), FIRST),
        "unrelated publication must not make retired A2 bookable without a live list"
    );
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true)
    );
    assert_kept_invariants(&admitted);

    let list_a2_b_ok: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2), Arc::clone(&b)]);
    let t4 = t3 + Duration::from_millis(50);
    admitted.staffed(
        &lim,
        0,
        (&list_a2_b_ok, &[id_a, id_b], None),
        None,
        &clock,
        t4,
    );
    assert!(lim.open());
    assert!(lim.book(Part::default(), FIRST));
    lim.unbook(FIRST);
    assert_kept_invariants(&admitted);
    drop((list_a1, list_other, list_a2_b_ok));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn failed_survivor_rebind_clears_finite_deadline_so_refresh_does_not_rescan_fleet() {
    #[derive(Clone, Copy, Debug)]
    enum RebindPath {
        Restated,
        PrunePool,
        ReconcileKeys,
    }
    for path in [
        RebindPath::Restated,
        RebindPath::PrunePool,
        RebindPath::ReconcileKeys,
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let a1 = ready_worker("http://exp-a:8000", MODEL);
        let mask_a2 = Arc::new(AtomicU8::new(0));
        let a2 = panicking_reads(
            ready_worker("http://exp-a:8000", MODEL),
            Arc::clone(&mask_a2),
        );
        let other = ready_worker("http://exp-other:8000", MODEL);
        for w in [&a2, &other] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let brief_col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
        let mut admitted = Admitted::new(2);
        admitted.name_signals(std::slice::from_ref(&brief_col));
        let rule = || LoadLimitRule {
            signals: [(brief_col.clone(), 1.0)].into_iter().collect(),
            ..load_limit(&[], 10.0, None)
        };
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        admitted.admit("exp", (i32::MIN, -1), vec![rule()], enforce, [0]);
        admitted.admit("peer", (i32::MIN, -1), vec![rule()], enforce, [1]);
        let lim = admitted.load_limits(0, MODEL).expect("exp");
        let lim_peer = admitted.load_limits(1, "peer-model").expect("peer");
        let (id_a, id_other) = (worker_id(&*a1), worker_id(&*other));
        assert_eq!(id_a, worker_id(&*a2));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&a2, 0, &SignalSample(1, 2.0), t0);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(1), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
        let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(&lim, 0, (&list_a1, &[id_a], None), Some(&s0), &clock, t0);
        admitted.staffed(
            &lim,
            0,
            (&list_other, &[id_other], None),
            Some(&s0),
            &clock,
            t0,
        );

        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
        admitted.staffed(&lim, 0, (&list_a2, &[id_a], None), Some(&s0), &clock, t0);
        let a2_deadline = admitted.kept.lock().workers[&(id_a, 0)].valid_through;
        assert!(
            a2_deadline != 0 && a2_deadline < u64::MAX,
            "A2 must start with a finite signal deadline ({path:?})"
        );
        assert_eq!(admitted.valid_through.load(Relaxed), a2_deadline);

        let t1 = t0 + Duration::from_millis(50);
        if matches!(path, RebindPath::ReconcileKeys) {
            mask_a2.store(PANIC_ROUTING_STATE, SeqCst);
            monitor.apply_pushed_load(&a2, 0, &SignalSample(1, 3.0), t1);
            monitor.flush_pushed_for_test();
            assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 1);
            mask_a2.store(0, SeqCst);
        }

        drop(list_a2);
        let t2 = t1 + Duration::from_millis(50);
        let list_peer: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(|w| {
                if w.url() == "http://exp-a:8000" {
                    panic_any("simulated Held::of panic restoring A1");
                }
            });
            match path {
                RebindPath::Restated => {
                    let _ = admitted.swept(&clock, t2);
                }
                RebindPath::PrunePool => {
                    let list_other2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
                    admitted.staffed(&lim, 0, (&list_other2, &[id_other], None), None, &clock, t2);
                }
                RebindPath::ReconcileKeys => {
                    admitted.staffed(
                        &lim_peer,
                        0,
                        (&list_peer, &[id_other], None),
                        None,
                        &clock,
                        t2,
                    );
                }
            }
        }));
        assert!(unwound.is_err(), "rebind hook must unwind ({path:?})");
        {
            let kept = admitted.kept.lock();
            assert_eq!(
                kept.workers[&(id_a, 0)].valid_through,
                u64::MAX,
                "retired binding must clear its finite deadline before unwind ({path:?})"
            );
            assert!(kept.live_deadlines.is_empty());
            assert!(kept.expiries.is_empty());
        }
        assert_kept_invariants(&admitted);

        let t_expired = t0 + Duration::from_secs(5);
        admitted.refresh(&clock, t_expired);
        assert_eq!(
            admitted.valid_through.load(Relaxed),
            u64::MAX,
            "refresh after failed rebind must clear expired deadline instead of rescanning fleet ({path:?})"
        );
        admitted.refresh(&clock, t_expired + Duration::from_secs(1));
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

        let t_recover = t_expired + Duration::from_secs(2);
        assert_eq!(admitted.swept(&clock, t_recover).1, 0);
        assert!(admitted.kept.lock().workers[&(id_a, 0)].holds(&a1));
        assert_kept_invariants(&admitted);
        drop((list_a1, list_other, list_peer));
    }
}

#[test]
fn reconciling_many_stale_keys_restaffs_each_departed_pool_once_per_batch() {
    const WORKERS: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "batch-a"), (1, "batch-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(
                &[(CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )],
            enforce,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, "model-a").expect("batch-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("batch-b");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let ws: Vec<Arc<dyn Worker>> = (0..WORKERS)
        .map(|i| ready_worker(&format!("http://stale-batch-{i}:8000"), "model-a"))
        .collect();
    let ids: Vec<WorkerId> = ws.iter().map(|w| worker_id(&**w)).collect();
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from(ws.clone());
    admitted.staffed(&lim_a, 0, (&list_a, &ids, None), None, &clock, now);

    let mut lists_b: Vec<Arc<[Arc<dyn Worker>]>> = Vec::with_capacity(WORKERS);
    for (w, &id) in ws.iter().zip(&ids) {
        let lb: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
        admitted.staffed(&lim_b, 0, (&lb, &[id], None), None, &clock, now);
        lists_b.push(lb);
    }
    drop((list_a, lists_b));

    let fresh = ready_worker("http://stale-batch-new:8000", "model-a");
    let id_fresh = worker_id(&*fresh);
    let list_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh)]);
    let probes = restaff_list_probes(|| {
        admitted.staffed(&lim_a, 0, (&list_new, &[id_fresh], None), None, &clock, now);
    });
    assert!(
        (WORKERS..=2 * WORKERS).contains(&probes),
        "reconciling {WORKERS} stale keys must restaff B once per batch ({WORKERS}..={}), got {probes} probes",
        2 * WORKERS
    );
    assert!(lim_a.open());
    assert!(!lim_b.open());
    assert!(lim_b.unlisted());
    assert!(admitted.kept.lock().known[1].lists[0].is_empty());
    assert_kept_invariants(&admitted);
    drop(list_new);
}

#[test]
fn panic_in_later_prune_round_uncounts_deferred_named_departures_and_closes_latch() {
    for panic_between_rounds in [false, true] {
        const CHAIN: usize = 4;
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(CHAIN);
        for idx in 0..CHAIN {
            let decode_rule = LoadLimitRule {
                role: "decode",
                index: usize::from(idx == 0),
                pool: 1,
                ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
            };
            let rules = if idx == 0 {
                let prefill_rule = LoadLimitRule {
                    role: "prefill",
                    index: 0,
                    pool: 0,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                };
                vec![prefill_rule, decode_rule]
            } else {
                vec![decode_rule]
            };
            admitted.admit(
                &format!("unwind-chain-{idx}"),
                (i32::MIN, -1),
                rules,
                enforce,
                [idx],
            );
        }
        let lims: Vec<_> = (0..CHAIN)
            .map(|idx| {
                admitted
                    .load_limits(idx, &format!("unwind-model-{idx}"))
                    .expect("unwind-chain")
            })
            .collect();

        let clock = DecisionClock::new();
        let now = Instant::now();
        let p0 = ready_worker("http://unwind-p0:8000", "unwind-model-0");
        let id_p0 = worker_id(&*p0);
        let list_p0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
        admitted.staffed(&lims[0], 0, (&list_p0, &[id_p0], None), None, &clock, now);

        let unready_e = ready_worker("http://unwind-e0:8000", "unwind-model-0");
        unready_e.set_status(WorkerStatus::NotReady);
        let id_e = worker_id(&*unready_e);
        let list_e: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unready_e)]);
        admitted.staffed(&lims[0], 1, (&list_e, &[id_e], None), None, &clock, now);

        let shared_d = ready_worker("http://unwind-shared-d:8000", "unwind-model-3");
        let id_d = worker_id(&*shared_d);
        let list_d_live: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared_d)]);
        admitted.staffed(
            &lims[CHAIN - 1],
            1,
            (&list_d_live, &[id_d], None),
            None,
            &clock,
            now,
        );

        let mut kept_workers = Vec::with_capacity(CHAIN - 1);
        let mut kept_lists = Vec::with_capacity(CHAIN - 1);
        let mut dropped_lists = Vec::with_capacity(CHAIN - 1);
        let mut key_ids = Vec::with_capacity(CHAIN - 1);
        for idx in 1..CHAIN {
            let url = format!("http://unwind-k-{idx}:8000");
            let k_keep = ready_worker(&url, &format!("unwind-model-{idx}"));
            let k_drop = ready_worker(&url, &format!("unwind-model-{}", idx - 1));
            let id = worker_id(&*k_keep);
            let l_keep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_keep)]);
            let l_drop: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&k_drop), Arc::clone(&shared_d)]);
            admitted.staffed(&lims[idx], 1, (&l_keep, &[id], None), None, &clock, now);
            admitted.staffed(
                &lims[idx - 1],
                1,
                (&l_drop, &[id, id_d], None),
                None,
                &clock,
                now,
            );
            kept_workers.push(k_keep);
            kept_lists.push(l_keep);
            dropped_lists.push(l_drop);
            key_ids.push(id);
        }

        let mut retry_keep_list: Option<Arc<[Arc<dyn Worker>]>> = None;
        let panic_url = if panic_between_rounds {
            let url = "http://unwind-retry-r:8000";
            let r_keep = ready_worker(url, "unwind-model-1");
            let mask = Arc::new(AtomicU8::new(0));
            let r_drop = panicking_reads(ready_worker(url, "unwind-model-1"), Arc::clone(&mask));
            let id_r = worker_id(&*r_keep);
            let l_r_keep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&r_keep)]);
            let l_r_drop: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&r_drop)]);
            admitted.staffed(&lims[1], 1, (&l_r_keep, &[id_r], None), None, &clock, now);
            admitted.staffed(&lims[1], 1, (&l_r_drop, &[id_r], None), None, &clock, now);
            mask.store(PANIC_ROUTING_STATE, SeqCst);
            assert_eq!(admitted.swept(&clock, now + Duration::from_secs(1)).1, 1);
            mask.store(0, SeqCst);
            drop(l_r_drop);
            retry_keep_list = Some(l_r_keep);
            url.to_string()
        } else {
            "http://unwind-k-2:8000".to_string()
        };

        assert!(lims[0].open());
        drop(dropped_lists);

        let target_url = panic_url.clone();
        let failed = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(move |w| {
                if w.url() == target_url {
                    panic_any("later prune round unwind");
                }
            });
            admitted.staffed(
                &lims[0],
                0,
                (&list_p0, &[id_p0], None),
                None,
                &clock,
                now + Duration::from_secs(2),
            );
        }));
        assert!(failed.is_err(), "expected panic at {panic_url}");
        assert!(
            !lims[0].open(),
            "model 0 latch must close after unwind (between={panic_between_rounds})"
        );
        assert!(
            !lims[0].book(Part::default(), FIRST | DECODES),
            "departed shared D must not remain bookable for model 0 after unwind (between={panic_between_rounds})"
        );
        {
            let kept = admitted.kept.lock();
            let d_held = &kept.workers[&(id_d, 0)];
            assert!(
                !d_held
                    .of
                    .iter()
                    .any(|m| Arc::ptr_eq(&m.load_limits, &lims[0]) && m.pool == 1),
                "model 0 decode membership on D must be removed on unwind (between={panic_between_rounds})"
            );
            if !panic_between_rounds {
                assert!(
                    !d_held
                        .of
                        .iter()
                        .any(|m| Arc::ptr_eq(&m.load_limits, &lims[1]) && m.pool == 1),
                    "model 1 decode membership on D must be removed on round-2 unwind"
                );
            }
            assert!(
                d_held
                    .of
                    .iter()
                    .any(|m| Arc::ptr_eq(&m.load_limits, &lims[CHAIN - 1]) && m.pool == 1),
                "live model 3 decode membership on D must survive unwind"
            );
        }
        assert!(lims[CHAIN - 1].open());
        assert_kept_invariants(&admitted);

        admitted.staffed(
            &lims[0],
            0,
            (&list_p0, &[id_p0], None),
            None,
            &clock,
            now + Duration::from_secs(3),
        );
        assert!(!lims[0].book(Part::default(), FIRST | DECODES));
        assert!(admitted.kept.lock().workers[&(key_ids[1], 0)].holds(&kept_workers[1]));
        assert_kept_invariants(&admitted);
        drop((list_p0, list_e, list_d_live, kept_lists, retry_keep_list));
    }
}

#[test]
fn prune_batch_publishes_unlisted_at_most_once_per_pool() {
    for via_reconcile_first in [false, true] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(3);
        admitted.admit(
            "unlisted-a",
            (i32::MIN, -1),
            vec![
                LoadLimitRule {
                    role: "prefill",
                    index: 0,
                    pool: 0,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                },
                LoadLimitRule {
                    role: "decode",
                    index: 1,
                    pool: 1,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                },
            ],
            enforce,
            [0],
        );
        for (idx, name) in [(1, "unlisted-b"), (2, "unlisted-c")] {
            admitted.admit(
                name,
                (i32::MIN, -1),
                vec![LoadLimitRule {
                    role: "decode",
                    index: 0,
                    pool: 1,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                }],
                enforce,
                [idx],
            );
        }
        let lim_a = admitted.load_limits(0, "unlisted-m0").expect("unlisted-a");
        let lim_b = admitted.load_limits(1, "unlisted-m1").expect("unlisted-b");
        let lim_c = admitted.load_limits(2, "unlisted-m2").expect("unlisted-c");
        let clock = DecisionClock::new();
        let now = Instant::now();

        let k1_keep = ready_worker("http://unlisted-once-k1:8000", "unlisted-m1");
        let k1_drop = ready_worker("http://unlisted-once-k1:8000", "unlisted-m0");
        let k2_keep = ready_worker("http://unlisted-once-k2:8000", "unlisted-m2");
        let k2_drop = ready_worker("http://unlisted-once-k2:8000", "unlisted-m1");
        let (id1, id2) = (worker_id(&*k1_keep), worker_id(&*k2_keep));

        let l_k1_keep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k1_keep)]);
        let l_k2_keep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k2_keep)]);
        admitted.staffed(&lim_b, 1, (&l_k1_keep, &[id1], None), None, &clock, now);
        if via_reconcile_first {
            admitted.staffed(&lim_b, 1, (&l_k2_keep, &[id2], None), None, &clock, now);
            let l_a_drop: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&k1_drop), Arc::clone(&k2_drop)]);
            admitted.staffed(&lim_a, 1, (&l_a_drop, &[id1, id2], None), None, &clock, now);
            // Leave K1 dirty with an unrecorded replacement so reconcile_keys restaffs A before prune_batch.
            let k1_unrec = ready_worker("http://unlisted-once-k1:8000", "unlisted-m1");
            let fail_w = ready_worker("http://unlisted-once-fail:8000", "unlisted-m1");
            let id_fail = worker_id(&*fail_w);
            let l_fail: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&k1_unrec), Arc::clone(&fail_w)]);
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                let _hook = on_held_of(|w| {
                    if w.url() == "http://unlisted-once-fail:8000" {
                        panic_any("seed dirty K1");
                    }
                });
                admitted.staffed(
                    &lim_b,
                    1,
                    (&l_fail, &[id1, id_fail], None),
                    None,
                    &clock,
                    now,
                );
            }));
            assert!(unwound.is_err());
            drop(l_a_drop);
        } else {
            let l_a_drop: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k1_drop)]);
            admitted.staffed(&lim_a, 1, (&l_a_drop, &[id1], None), None, &clock, now);
            admitted.staffed(&lim_c, 1, (&l_k2_keep, &[id2], None), None, &clock, now);
            let l_b_drop: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k2_drop)]);
            admitted.staffed(&lim_b, 1, (&l_b_drop, &[id2], None), None, &clock, now);
            drop((l_a_drop, l_b_drop));
        }

        let p = ready_worker("http://unlisted-once-p:8000", "unlisted-m0");
        let id_p = worker_id(&*p);
        let l_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p)]);
        let mid_unlisted = Arc::new(AtomicUsize::new(0));
        let mid_hook = Arc::clone(&mid_unlisted);
        let lim_a_hook = Arc::clone(&lim_a);
        {
            let _hook = on_held_of(move |w| {
                if w.url() == "http://unlisted-once-k2:8000" && lim_a_hook.unlisted() {
                    mid_hook.fetch_add(1, SeqCst);
                }
            });
            admitted.staffed(
                &lim_a,
                0,
                (&l_p, &[id_p], None),
                None,
                &clock,
                now + Duration::from_secs(1),
            );
        }
        let after = usize::from(lim_a.unlisted());
        let total = mid_unlisted.load(SeqCst) + after;
        assert_eq!(
            total, 1,
            "one staffing batch must publish UNLISTED exactly once per pool (reconcile={via_reconcile_first}, mid={}, after={after})",
            mid_unlisted.load(SeqCst)
        );
        assert!(!lim_a.unlisted());
        assert_kept_invariants(&admitted);
        drop((l_k1_keep, l_k2_keep, l_p));
    }
}

#[test]
fn rejoining_many_retired_workers_stages_in_linear_probes() {
    const WORKERS: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "retired-linear",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )],
        enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("retired-linear");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let cur: Vec<Arc<dyn Worker>> = (0..WORKERS)
        .map(|i| ready_worker(&format!("http://retired-stage-{i}:8000"), MODEL))
        .collect();
    let del: Vec<Arc<dyn Worker>> = (0..WORKERS)
        .map(|i| ready_worker(&format!("http://retired-stage-{i}:8000"), MODEL))
        .collect();
    let ids: Vec<WorkerId> = cur.iter().map(|w| worker_id(&**w)).collect();
    let other = ready_worker("http://retired-stage-other:8000", MODEL);
    let id_other = worker_id(&*other);

    let l_cur: Arc<[Arc<dyn Worker>]> = Arc::from(cur);
    let l_del: Arc<[Arc<dyn Worker>]> = Arc::from(del);
    admitted.staffed(&lim, 0, (&l_cur, &ids, None), None, &clock, now);
    admitted.staffed(&lim, 0, (&l_del, &ids, None), None, &clock, now);
    drop(l_del);

    let seen = Arc::new(AtomicUsize::new(0));
    let seen_hook = Arc::clone(&seen);
    let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_held_of(move |w| {
            if w.url() != "http://retired-stage-other:8000"
                && seen_hook.fetch_add(1, SeqCst) == WORKERS - 1
            {
                panic_any("interrupted prune on last of 64 survivors");
            }
        });
        admitted.staffed(&lim, 0, (&l_other, &[id_other], None), None, &clock, now);
    }));
    assert!(unwound.is_err());
    {
        let kept = admitted.kept.lock();
        for &id in &ids {
            assert!(
                kept.workers[&(id, 0)].retired(),
                "interrupted prune must leave all {WORKERS} survivors retired"
            );
        }
    }

    let mut fresh: Vec<Arc<dyn Worker>> = (0..WORKERS)
        .map(|i| ready_worker(&format!("http://retired-stage-{i}:8000"), MODEL))
        .collect();
    let replaced_weak = Arc::downgrade(&fresh[0]);
    let fresh_0_winner = ready_worker("http://retired-stage-0:8000", MODEL);
    let mut rejoin_workers = Vec::with_capacity(WORKERS + 1);
    rejoin_workers.append(&mut fresh);
    rejoin_workers.push(Arc::clone(&fresh_0_winner));
    let mut rejoin_ids = ids.clone();
    rejoin_ids.push(ids[0]);
    let l_rejoin: Arc<[Arc<dyn Worker>]> = Arc::from(rejoin_workers);

    let mut deferred = DeferredDrops::default();
    let probes = staged_retired_probes(|| {
        admitted.staffed_into(
            &lim,
            0,
            (&l_rejoin, &rejoin_ids, None),
            None,
            (&clock, now + Duration::from_secs(1)),
            &mut deferred,
        );
    });
    assert!(
        (WORKERS..=4 * WORKERS).contains(&probes),
        "staging {WORKERS} retired workers must stay linear ({WORKERS}..={}), got {probes} probes",
        4 * WORKERS
    );
    assert_eq!(
        replaced_weak.strong_count(),
        2,
        "replaced duplicate registration must wait in DeferredDrops until unlocked"
    );
    drop(deferred);
    assert_eq!(replaced_weak.strong_count(), 1);
    {
        let kept = admitted.kept.lock();
        assert!(
            kept.workers[&(ids[0], 0)].holds(&fresh_0_winner),
            "last registration must win for repeated retired key"
        );
        for (i, &id) in ids.iter().enumerate() {
            assert!(!kept.workers[&(id, 0)].retired());
            if i > 0 {
                assert!(kept.workers[&(id, 0)].holds(&l_rejoin[i]));
            }
        }
    }
    assert_kept_invariants(&admitted);
    drop((l_cur, l_other, l_rejoin));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn batched_rebind_revalidates_survivor_list_before_restoring_worker() {
    for has_fallback in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let w_a = ready_worker("http://reval-a:8000", MODEL);
        let w_b = ready_worker("http://reval-b:8000", MODEL);
        let w_new = ready_worker("http://reval-w:8000", MODEL);
        let (first, second) = if worker_id(&*w_a) < worker_id(&*w_b) {
            (w_a, w_b)
        } else {
            (w_b, w_a)
        };
        let (id_first, id_second, id_new) =
            (worker_id(&*first), worker_id(&*second), worker_id(&*w_new));
        let (first_url, second_url) = (first.url().to_string(), second.url().to_string());
        assert!(registry.register(Arc::clone(&first)).is_some());
        assert!(registry.register(Arc::clone(&second)).is_some());
        assert!(registry.register(Arc::clone(&w_new)).is_some());
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&first, 0, &QueuedSample(6), t0);
        monitor.apply_pushed_load(&second, 0, &QueuedSample(6), t0);
        monitor.apply_pushed_load(&w_new, 0, &QueuedSample(6), t0);
        monitor.flush_pushed_for_test();
        let s_full = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "reval-pool",
            (i32::MIN, -1),
            vec![load_limit(
                &[
                    (QUEUED, 1.0),
                    (CostTerm::SentRequests, 1.0),
                    (CostTerm::InFlight, 1.0),
                ],
                5.0,
                Some(&tally),
            )],
            enforce,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("reval-pool");

        let mut fallback_keep = None;
        if has_fallback {
            let second_old = ready_worker(&second_url, MODEL);
            second_old.set_status(WorkerStatus::NotReady);
            let l_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&second_old)]);
            admitted.staffed(
                &lim,
                0,
                (&l_old, &[id_second], None),
                Some(&s_full),
                &clock,
                t0,
            );
            fallback_keep = Some((second_old, l_old));
        }

        let list_first: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&first)]);
        let list_second: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&second)]);
        admitted.staffed(
            &lim,
            0,
            (&list_first, &[id_first], None),
            Some(&s_full),
            &clock,
            t0,
        );
        admitted.staffed(
            &lim,
            0,
            (&list_second, &[id_second], None),
            Some(&s_full),
            &clock,
            t0,
        );
        assert!(!lim.open());
        assert!(!lim.book(Part::default(), FIRST));

        let first_rep = ready_worker(&first_url, MODEL);
        let second_rep = ready_worker(&second_url, MODEL);
        let z = ready_worker("http://reval-z:8000", MODEL);
        let id_z = worker_id(&*z);
        let list_rep: Arc<[Arc<dyn Worker>]> = Arc::from([
            Arc::clone(&first_rep),
            Arc::clone(&second_rep),
            Arc::clone(&z),
        ]);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_join_runtime_state(|w| {
                if w.url() == "http://reval-z:8000" {
                    panic_any("interrupt replacement join at Z runtime_state");
                }
            });
            admitted.staffed(
                &lim,
                0,
                (&list_rep, &[id_first, id_second, id_z], None),
                Some(&s_full),
                &clock,
                t0,
            );
        }));
        assert!(unwound.is_err());

        let t1 = t0 + Duration::from_secs(1);
        monitor.apply_pushed_load(&second, 0, &QueuedSample(0), t1);
        monitor.flush_pushed_for_test();
        let s_idle = monitor.load_snapshot();

        let drop_second = RefCell::new(Some(list_second));
        let hook_first_url = first_url.clone();
        let list_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_new)]);
        {
            let _hook = on_held_of(move |w| {
                if w.url() == hook_first_url {
                    drop(drop_second.borrow_mut().take());
                }
            });
            admitted.staffed(
                &lim,
                0,
                (&list_new, &[id_new], None),
                Some(&s_idle),
                &clock,
                t1,
            );
        }

        {
            let kept = admitted.kept.lock();
            assert!(kept.workers[&(id_first, 0)].holds(&first));
            if let Some((ref second_old, _)) = fallback_keep {
                assert!(
                    kept.workers[&(id_second, 0)].holds(second_old),
                    "revalidation must restore older live fallback instead of dropped list's worker"
                );
            } else {
                assert!(
                    !kept.workers.contains_key(&(id_second, 0)),
                    "dropped survivor Y must not be restored from queued Arc"
                );
            }
        }
        assert!(
            !lim.open(),
            "idle dropped survivor Y must not open latch (fallback={has_fallback})"
        );
        assert!(
            !lim.book(Part::default(), FIRST),
            "idle dropped survivor Y must not be bookable (fallback={has_fallback})"
        );
        assert_kept_invariants(&admitted);
        drop((list_first, list_new, list_rep, fallback_keep));
    }
}

#[test]
fn dropping_survivor_list_during_prune_retires_other_workers_on_that_list() {
    for has_fallback in [false, true] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "drop-surv-list",
            (i32::MIN, -1),
            vec![load_limit(
                &[(CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )],
            enforce,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("drop-surv-list");
        let clock = DecisionClock::new();
        let now = Instant::now();

        let (x_url, y_url) = ("http://surv-list-x:8000", "http://surv-list-y:8000");
        let x = ready_worker(x_url, MODEL);
        let y = ready_worker(y_url, MODEL);
        let idle_d = ready_worker("http://surv-list-d:8000", MODEL);
        let (id_x, id_y, id_d) = (worker_id(&*x), worker_id(&*y), worker_id(&*idle_d));

        let mut l_old_keep = None;
        if has_fallback {
            let x0 = ready_worker(x_url, MODEL);
            let y0 = ready_worker(y_url, MODEL);
            x0.set_status(WorkerStatus::NotReady);
            y0.set_status(WorkerStatus::NotReady);
            let l_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x0), Arc::clone(&y0)]);
            admitted.staffed(&lim, 0, (&l_old, &[id_x, id_y], None), None, &clock, now);
            l_old_keep = Some((x0, y0, l_old));
        }

        let l_orig: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&x), Arc::clone(&y), Arc::clone(&idle_d)]);
        admitted.staffed(
            &lim,
            0,
            (&l_orig, &[id_x, id_y, id_d], None),
            None,
            &clock,
            now,
        );

        let x_rep = ready_worker(x_url, MODEL);
        let y_rep = ready_worker(y_url, MODEL);
        let l_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_rep), Arc::clone(&y_rep)]);
        admitted.staffed(&lim, 0, (&l_rep, &[id_x, id_y], None), None, &clock, now);
        drop(l_rep);

        let unready_u = ready_worker("http://surv-list-u:8000", MODEL);
        unready_u.set_status(WorkerStatus::NotReady);
        let id_u = worker_id(&*unready_u);
        let l_u: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unready_u)]);

        let drop_orig = RefCell::new(Some(l_orig));
        {
            let _hook = on_held_of(move |w| {
                if w.url() == x_url || w.url() == y_url {
                    drop(drop_orig.borrow_mut().take());
                }
            });
            admitted.staffed(
                &lim,
                0,
                (&l_u, &[id_u], None),
                None,
                &clock,
                now + Duration::from_secs(1),
            );
        }

        assert!(
            !lim.open(),
            "latch must close after original survivor list drops (fallback={has_fallback})"
        );
        assert!(
            !lim.book(Part::default(), FIRST),
            "idle D on dropped survivor list must not remain bookable (fallback={has_fallback})"
        );
        {
            let kept = admitted.kept.lock();
            assert!(
                !kept.workers.contains_key(&(id_d, 0)),
                "idle D on dropped survivor list must be retired (fallback={has_fallback})"
            );
            if let Some((ref x0, ref y0, _)) = l_old_keep {
                assert!(kept.workers[&(id_x, 0)].holds(x0));
                assert!(kept.workers[&(id_y, 0)].holds(y0));
            } else {
                assert!(!kept.workers.contains_key(&(id_x, 0)));
                assert!(!kept.workers.contains_key(&(id_y, 0)));
            }
        }
        assert_kept_invariants(&admitted);
        drop((l_u, l_old_keep));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn deferred_fallback_panic_does_not_partially_commit_earlier_survivor() {
    let registry = Arc::new(WorkerRegistry::new());
    let (x_url, y_url) = ("http://part-commit-x:8000", "http://part-commit-y:8000");
    let x0 = ready_worker(x_url, "model-b");
    let x = ready_worker(x_url, "model-b");
    let y0 = ready_worker(y_url, "model-b");
    let y = ready_worker(y_url, "model-b");
    let x_rep = ready_worker(x_url, "model-a");
    let y_rep = ready_worker(y_url, "model-a");
    let w_new = ready_worker("http://part-commit-w:8000", "model-a");
    let (id_x, id_y, id_w) = (worker_id(&*x), worker_id(&*y), worker_id(&*w_new));
    for w in [&x, &y, &w_new] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for w in [&x, &y, &w_new] {
        monitor.apply_pushed_load(w, 0, &QueuedSample(6), t0);
    }
    monitor.flush_pushed_for_test();
    let s_full = monitor.load_snapshot();

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(2);
    for (idx, name) in [(0, "part-a"), (1, "part-b")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )],
            enforce,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, "model-a").expect("part-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("part-b");

    let l_bx0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x0)]);
    let l_bx: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x)]);
    let l_by0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y0)]);
    let l_by: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y)]);
    admitted.staffed(
        &lim_b,
        0,
        (&l_bx0, &[id_x], None),
        Some(&s_full),
        &clock,
        t0,
    );
    admitted.staffed(&lim_b, 0, (&l_bx, &[id_x], None), Some(&s_full), &clock, t0);
    admitted.staffed(
        &lim_b,
        0,
        (&l_by0, &[id_y], None),
        Some(&s_full),
        &clock,
        t0,
    );
    admitted.staffed(&lim_b, 0, (&l_by, &[id_y], None), Some(&s_full), &clock, t0);

    let l_a_drop: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_rep), Arc::clone(&y_rep)]);
    admitted.staffed(
        &lim_a,
        0,
        (&l_a_drop, &[id_x, id_y], None),
        Some(&s_full),
        &clock,
        t0,
    );
    drop(l_a_drop);

    let first_seen = Rc::new(Cell::new(0u8)); // 1 = x first, 2 = y first
    let first_seen_hook = Rc::clone(&first_seen);
    let drop_bx = Rc::new(RefCell::new(Some(l_bx)));
    let drop_by = Rc::new(RefCell::new(Some(l_by)));
    let drop_bx_hook = Rc::clone(&drop_bx);
    let drop_by_hook = Rc::clone(&drop_by);
    let x_ptr = Arc::as_ptr(&x).cast::<()>() as usize;
    let y_ptr = Arc::as_ptr(&y).cast::<()>() as usize;
    let x0_ptr = Arc::as_ptr(&x0).cast::<()>() as usize;
    let y0_ptr = Arc::as_ptr(&y0).cast::<()>() as usize;
    let l_w: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_new)]);

    let t1 = t0 + Duration::from_secs(1);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_held_of(move |w| {
            let p = std::ptr::from_ref(w).cast::<()>() as usize;
            if p == x_ptr && first_seen_hook.get() == 0 {
                first_seen_hook.set(1);
                drop(drop_by_hook.borrow_mut().take());
            } else if p == y_ptr && first_seen_hook.get() == 0 {
                first_seen_hook.set(2);
                drop(drop_bx_hook.borrow_mut().take());
            } else if (first_seen_hook.get() == 1 && p == y0_ptr)
                || (first_seen_hook.get() == 2 && p == x0_ptr)
            {
                panic_any("fallback Held::of panic");
            }
        });
        admitted.staffed(&lim_a, 0, (&l_w, &[id_w], None), Some(&s_full), &clock, t1);
    }));
    assert!(unwound.is_err(), "fallback read must unwind");
    let first_is_x = first_seen.get() == 1;
    assert!(first_seen.get() == 1 || first_seen.get() == 2);
    let first_id = if first_is_x { id_x } else { id_y };
    let first_rep = if first_is_x { &x_rep } else { &y_rep };
    {
        let kept = admitted.kept.lock();
        assert!(
            kept.workers[&(first_id, 0)].holds(first_rep)
                && kept.workers[&(first_id, 0)].all_retired(),
            "earlier survivor must not be partially committed before fallback read succeeds"
        );
    }

    let t2 = t1 + Duration::from_secs(1);
    monitor.apply_pushed_load(&x, 0, &QueuedSample(0), t2);
    monitor.apply_pushed_load(&y, 0, &QueuedSample(0), t2);
    monitor.flush_pushed_for_test();
    let s_idle = monitor.load_snapshot();
    assert_eq!(admitted.reported(&s_idle, &clock, t2), 0);
    assert!(
        !lim_b.open(),
        "publication must not open B on partially committed survivor while senders still holds retired binding"
    );
    assert!(
        !lim_b.book(Part::default(), FIRST),
        "publication must not count earlier survivor while senders still charges retired binding"
    );
    assert_kept_invariants(&admitted);

    let t3 = t2 + Duration::from_secs(1);
    admitted.staffed(&lim_a, 0, (&l_w, &[id_w], None), Some(&s_idle), &clock, t3);
    let (b_since_x, b_since_y) = {
        let kept = admitted.kept.lock();
        let (exp_x, exp_y) = if first_is_x { (&x, &y0) } else { (&x0, &y) };
        assert!(kept.workers[&(id_x, 0)].holds(exp_x));
        assert!(kept.workers[&(id_y, 0)].holds(exp_y));
        let since_b = |id| {
            Arc::clone(
                &kept.workers[&(id, 0)]
                    .of
                    .iter()
                    .find(|m| Arc::ptr_eq(&m.load_limits, &lim_b) && m.pool == 0)
                    .expect("B stands in kept.workers after recovery")
                    .since,
            )
        };
        (since_b(id_x), since_b(id_y))
    };
    let pub_x = admitted
        .member_of(&lim_b, 0, (id_x, 0))
        .expect("senders must publish B for X after recovery");
    assert!(
        Arc::ptr_eq(&pub_x, &b_since_x),
        "senders must publish B's live Since from kept.workers for X after retry"
    );
    let pub_y = admitted
        .member_of(&lim_b, 0, (id_y, 0))
        .expect("senders must publish B for Y after recovery");
    assert!(
        Arc::ptr_eq(&pub_y, &b_since_y),
        "senders must publish B's live Since from kept.workers for Y after retry"
    );
    assert!(lim_b.open());
    assert_kept_invariants(&admitted);
    drop((drop_bx, drop_by, l_bx0, l_by0, l_w));
}

#[test]
fn dropped_intermediate_survivors_preserve_placement_veto_on_fallback_panic() {
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "veto-chain",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("veto-chain");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let url = "http://veto-4:8000";
    let a1 = ready_worker(url, MODEL);
    a1.increment_load();
    let a2 = ready_worker(url, MODEL);
    let a3 = ready_worker(url, MODEL);
    let a4 = ready_worker(url, MODEL);
    let other = ready_worker("http://veto-4-other:8000", MODEL);
    let (id_a, id_other) = (worker_id(&*a1), worker_id(&*other));

    let l_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
    let l_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
    let l_a3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a3)]);
    let l_a4: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a4)]);
    let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    for l in [&l_a1, &l_a2, &l_a3, &l_a4] {
        admitted.staffed(&lim, 0, (l, &[id_a], None), None, &clock, t0);
    }
    admitted.staffed(&lim, 0, (&l_other, &[id_other], None), None, &clock, t0);
    drop(l_a4);

    let a1_ptr = Arc::as_ptr(&a1).cast::<()>() as usize;
    let a2_ptr = Arc::as_ptr(&a2).cast::<()>() as usize;
    let a3_ptr = Arc::as_ptr(&a3).cast::<()>() as usize;
    let drop_a3 = RefCell::new(Some(l_a3));
    let drop_a2 = RefCell::new(Some(l_a2));
    let order = Rc::new(RefCell::new(Vec::new()));
    let order_hook = Rc::clone(&order);
    let l_other2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);

    let t1 = t0 + Duration::from_secs(1);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_held_of(move |w| {
            let p = std::ptr::from_ref(w).cast::<()>() as usize;
            if p == a3_ptr {
                order_hook.borrow_mut().push(3u8);
                drop(drop_a3.borrow_mut().take());
            } else if p == a2_ptr {
                order_hook.borrow_mut().push(2u8);
                drop(drop_a2.borrow_mut().take());
            } else if p == a1_ptr {
                order_hook.borrow_mut().push(1u8);
                panic_any("panic restoring A1");
            }
        });
        admitted.staffed(&lim, 0, (&l_other2, &[id_other], None), None, &clock, t1);
    }));
    assert!(unwound.is_err(), "expected panic restoring A1");
    assert_eq!(order.borrow().as_slice(), &[3, 2, 1]);
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true),
        "dropping intermediate survivors before fallback panic must preserve placement veto for full A1"
    );
    assert_kept_invariants(&admitted);

    let t2 = t1 + Duration::from_secs(1);
    assert_eq!(admitted.swept(&clock, t2).1, 0);
    assert!(admitted.kept.lock().workers[&(id_a, 0)].holds(&a1));
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(true)
    );
    a1.decrement_load();
    let t3 = t2 + Duration::from_secs(1);
    assert_eq!(admitted.swept(&clock, t3).1, 0);
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (id_a, 0)),
        Some(false)
    );
    assert_kept_invariants(&admitted);
    drop((l_a1, l_other, l_other2));
}

#[test]
fn successive_survivor_drops_during_reconcile_stay_linear_in_probes() {
    const REGS: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "linear-reconcile-drops",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0), (CostTerm::InFlight, 1.0)],
            5.0,
            Some(&tally),
        )],
        enforce,
        [0],
    );
    let lim = admitted
        .load_limits(0, MODEL)
        .expect("linear-reconcile-drops");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let url = "http://reconcile-drop-chain:8000";
    let regs: Vec<Arc<dyn Worker>> = (0..REGS).map(|_| ready_worker(url, MODEL)).collect();
    let id_k = worker_id(&*regs[0]);
    let mut lists = Vec::with_capacity(REGS);
    for w in &regs {
        let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
        admitted.staffed(&lim, 0, (&l, &[id_k], None), None, &clock, t0);
        lists.push(Some(l));
    }

    let rep = ready_worker(url, MODEL);
    let z = ready_worker("http://reconcile-drop-z:8000", MODEL);
    let id_z = worker_id(&*z);
    let l_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&rep), Arc::clone(&z)]);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|w| {
            if w.url() == "http://reconcile-drop-z:8000" {
                panic_any("seed unrecorded replacement over 64 registrations");
            }
        });
        admitted.staffed(&lim, 0, (&l_rep, &[id_k, id_z], None), None, &clock, t0);
    }));
    assert!(unwound.is_err());

    let ptrs: Vec<usize> = regs
        .iter()
        .map(|w| Arc::as_ptr(w).cast::<()>() as usize)
        .collect();
    let drop_lists = RefCell::new(lists);
    let dropped = Rc::new(Cell::new(0usize));
    let dropped_hook = Rc::clone(&dropped);
    let fresh = ready_worker("http://reconcile-drop-fresh:8000", MODEL);
    let id_fresh = worker_id(&*fresh);
    let l_fresh: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh)]);

    let t1 = t0 + Duration::from_secs(1);
    let probes = provenance_probes(|| {
        let _hook = on_held_of(move |w| {
            let p = std::ptr::from_ref(w).cast::<()>() as usize;
            if let Some(idx) = ptrs.iter().position(|&q| q == p) {
                if idx > 0 && drop_lists.borrow_mut()[idx].take().is_some() {
                    dropped_hook.set(dropped_hook.get() + 1);
                }
            }
        });
        admitted.staffed(&lim, 0, (&l_fresh, &[id_fresh], None), None, &clock, t1);
    });

    assert_eq!(
        dropped.get(),
        REGS - 1,
        "all 63 newer survivor lists must drop during Held::of"
    );
    assert!(
        admitted.kept.lock().workers[&(id_k, 0)].holds(&regs[0]),
        "oldest surviving registration must be restored"
    );
    assert!(
        (REGS..=6 * REGS).contains(&probes),
        "successive survivor drops across {REGS} registrations must stay linear ({REGS}..={}), got {probes} probes",
        6 * REGS
    );
    assert_kept_invariants(&admitted);
    drop((l_rep, l_fresh));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dropping_admission_list_during_other_survivor_rebind_does_not_regain_shared_worker() {
    for with_idle_d in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let w_a = ready_worker("http://xy-shared-a:8000", "model-a");
        let w_b = ready_worker("http://xy-shared-b:8000", "model-a");
        let w_new = ready_worker("http://xy-shared-w:8000", "model-a");
        let idle_d = ready_worker("http://xy-shared-d:8000", "model-a");
        let (first, second) = if worker_id(&*w_a) < worker_id(&*w_b) {
            (w_a, w_b)
        } else {
            (w_b, w_a)
        };
        let (id_x, id_y, id_w, id_d) = (
            worker_id(&*first),
            worker_id(&*second),
            worker_id(&*w_new),
            worker_id(&*idle_d),
        );
        let (x_url, y_url) = (first.url().to_string(), second.url().to_string());
        for w in [&first, &second, &w_new, &idle_d] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        for w in [&first, &second, &w_new] {
            monitor.apply_pushed_load(w, 0, &QueuedSample(6), t0);
        }
        monitor.apply_pushed_load(&idle_d, 0, &QueuedSample(0), t0);
        monitor.flush_pushed_for_test();
        let s_full = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(2);
        for (idx, name) in [(0, "xy-a"), (1, "xy-b")] {
            admitted.admit(
                name,
                (i32::MIN, -1),
                vec![load_limit(
                    &[
                        (QUEUED, 1.0),
                        (CostTerm::SentRequests, 1.0),
                        (CostTerm::InFlight, 1.0),
                    ],
                    5.0,
                    Some(&tally),
                )],
                enforce,
                [idx],
            );
        }
        let lim_a = admitted.load_limits(0, "model-a").expect("xy-a");
        let lim_b = admitted.load_limits(1, "model-b").expect("xy-b");

        let l_ax: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&first)]);
        let (l_ay, ay_ids): (Arc<[Arc<dyn Worker>]>, Vec<WorkerId>) = if with_idle_d {
            (
                Arc::from([Arc::clone(&second), Arc::clone(&idle_d)]),
                vec![id_y, id_d],
            )
        } else {
            (Arc::from([Arc::clone(&second)]), vec![id_y])
        };
        let l_by: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&second)]);

        admitted.staffed(&lim_a, 0, (&l_ax, &[id_x], None), Some(&s_full), &clock, t0);
        admitted.staffed(&lim_a, 0, (&l_ay, &ay_ids, None), Some(&s_full), &clock, t0);
        // B lists Y AFTER A so B's list is Y's witness when A's only Y list drops.
        admitted.staffed(&lim_b, 0, (&l_by, &[id_y], None), Some(&s_full), &clock, t0);

        let x_rep = ready_worker(&x_url, "model-a");
        let y_rep = ready_worker(&y_url, "model-a");
        let z = ready_worker("http://xy-shared-z:8000", "model-a");
        let id_z = worker_id(&*z);
        let l_rep: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&x_rep), Arc::clone(&y_rep), Arc::clone(&z)]);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_join_runtime_state(|w| {
                if w.url() == "http://xy-shared-z:8000" {
                    panic_any("interrupt replacement join at Z runtime_state");
                }
            });
            admitted.staffed(
                &lim_a,
                0,
                (&l_rep, &[id_x, id_y, id_z], None),
                Some(&s_full),
                &clock,
                t0,
            );
        }));
        assert!(unwound.is_err());

        let t1 = t0 + Duration::from_secs(1);
        monitor.apply_pushed_load(&second, 0, &QueuedSample(0), t1);
        monitor.flush_pushed_for_test();
        let s_idle = monitor.load_snapshot();

        let drop_ay = RefCell::new(Some(l_ay));
        let hook_x_url = x_url.clone();
        let l_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_new)]);
        {
            let _hook = on_held_of(move |w| {
                if w.url() == hook_x_url {
                    drop(drop_ay.borrow_mut().take());
                }
            });
            admitted.staffed(
                &lim_a,
                0,
                (&l_new, &[id_w], None),
                Some(&s_idle),
                &clock,
                t1,
            );
        }

        assert!(
            admitted.member_of(&lim_a, 0, (id_y, 0)).is_none(),
            "A must not regain shared Y after A's only Y list drops during X's restoration (with_idle_d={with_idle_d})"
        );
        assert!(
            admitted.member_of(&lim_b, 0, (id_y, 0)).is_some(),
            "B must keep shared Y through its live witness (with_idle_d={with_idle_d})"
        );
        assert!(
            !lim_a.open(),
            "A's latch must stay closed after losing its only Y list (with_idle_d={with_idle_d})"
        );
        assert!(
            !lim_a.book(Part::default(), FIRST),
            "A must not book idle Y after losing its only Y list (with_idle_d={with_idle_d})"
        );
        assert!(lim_b.open());
        assert!(lim_b.book(Part::default(), FIRST));
        if with_idle_d {
            assert!(
                !admitted.kept.lock().workers.contains_key(&(id_d, 0)),
                "idle D on A's dropped Y list must also be retired"
            );
        }
        assert_kept_invariants(&admitted);
        drop((l_ax, l_by, l_new, l_rep));
    }
}

#[test]
fn unwind_cleanup_prunes_dropped_witness_and_newly_invalidated_admission_pools() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    // Newly invalidated admission B has a dropped idle D outside A's batch when Y panics.
    for b_other_pool in [false, true] {
        let mut admitted = Admitted::new(2);
        admitted.admit(
            "unwind-inv-a",
            (i32::MIN, -1),
            vec![
                LoadLimitRule {
                    role: "prefill",
                    index: 0,
                    pool: 0,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                },
                LoadLimitRule {
                    role: "decode",
                    index: 1,
                    pool: 1,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                },
            ],
            enforce,
            [0],
        );
        let b_rules = if b_other_pool {
            vec![
                LoadLimitRule {
                    role: "prefill",
                    index: 0,
                    pool: 0,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                },
                LoadLimitRule {
                    role: "decode",
                    index: 1,
                    pool: 1,
                    ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
                },
            ]
        } else {
            vec![load_limit(
                &[(CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )]
        };
        admitted.admit("unwind-inv-b", (i32::MIN, -1), b_rules, enforce, [1]);
        let lim_a = admitted.load_limits(0, "model-a").expect("unwind-inv-a");
        let lim_b = admitted.load_limits(1, "model-b").expect("unwind-inv-b");

        let x_url = "http://unwind-inv-x:8000";
        let y_url = "http://unwind-inv-y:8000";
        let x = ready_worker(x_url, "model-b");
        x.set_status(WorkerStatus::NotReady);
        let x_rep = ready_worker(x_url, "model-a");
        let y = ready_worker(y_url, "model-a");
        let y_rep = ready_worker(y_url, "model-a");
        let idle_d = ready_worker("http://unwind-inv-d:8000", "model-b");
        let p_b = ready_worker("http://unwind-inv-pb:8000", "model-b");
        let p_new = ready_worker("http://unwind-inv-pnew:8000", "model-a");
        let (id_x, id_y, id_d, id_pb, id_pnew) = (
            worker_id(&*x),
            worker_id(&*y),
            worker_id(&*idle_d),
            worker_id(&*p_b),
            worker_id(&*p_new),
        );

        let l_bx: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x)]);
        let l_bd: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&idle_d)]);
        let l_bpb: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p_b)]);
        let l_ay: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y)]);
        let l_ax_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_rep)]);
        let l_ay_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y_rep)]);
        let l_pnew: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p_new)]);

        admitted.staffed(&lim_b, 0, (&l_bx, &[id_x], None), None, &clock, t0);
        if b_other_pool {
            admitted.staffed(&lim_b, 0, (&l_bpb, &[id_pb], None), None, &clock, t0);
            admitted.staffed(&lim_b, 1, (&l_bd, &[id_d], None), None, &clock, t0);
        } else {
            admitted.staffed(&lim_b, 0, (&l_bd, &[id_d], None), None, &clock, t0);
        }
        admitted.staffed(&lim_a, 1, (&l_ay, &[id_y], None), None, &clock, t0);
        admitted.staffed(&lim_a, 0, (&l_ax_rep, &[id_x], None), None, &clock, t0);
        admitted.staffed(&lim_a, 1, (&l_ay_rep, &[id_y], None), None, &clock, t0);
        assert!(lim_b.open());

        drop((l_bd, l_ax_rep, l_ay_rep));

        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(move |w| {
                if w.url() == y_url {
                    panic_any("panic restoring Y");
                }
            });
            admitted.staffed(
                &lim_a,
                0,
                (&l_pnew, &[id_pnew], None),
                None,
                &clock,
                t0 + Duration::from_secs(1),
            );
        }));
        assert!(unwound.is_err(), "restoring Y must unwind");
        assert!(
            !lim_b.open(),
            "B latch must close immediately on unwind when newly invalidated B dropped D (b_other_pool={b_other_pool})"
        );
        let road = if b_other_pool { FIRST | DECODES } else { FIRST };
        assert!(
            !lim_b.book(Part::default(), road),
            "departed D must not stay bookable for B after unwind (b_other_pool={b_other_pool})"
        );
        assert!(
            !admitted.kept.lock().workers.contains_key(&(id_d, 0)),
            "D must be retired from kept.workers on unwind (b_other_pool={b_other_pool})"
        );
        assert_kept_invariants(&admitted);
        drop((l_bx, l_bpb, l_ay, l_pnew));
    }

    // Dropped witness list of a staged survivor in a non-enforced pool outside the batch must be
    // pruned on unwind so its other workers do not stay listed.
    let mut admitted = Admitted::new(3);
    admitted.admit(
        "wit-a",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )],
        enforce,
        [0],
    );
    for (idx, name) in [(1, "wit-bx"), (2, "wit-by")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, "wit-a").expect("wit-a");
    let lim_bx = admitted.load_limits(1, "wit-bx").expect("wit-bx");
    let lim_by = admitted.load_limits(2, "wit-by").expect("wit-by");
    assert_eq!(lim_bx.enforced_queue_pools(), 0);
    assert_eq!(lim_by.enforced_queue_pools(), 0);

    let x_url = "http://wit-x:8000";
    let y_url = "http://wit-y:8000";
    let x = ready_worker(x_url, "wit-a");
    let x_rep = ready_worker(x_url, "wit-a");
    let y = ready_worker(y_url, "wit-a");
    let y_rep = ready_worker(y_url, "wit-a");
    let dx = ready_worker("http://wit-dx:8000", "wit-bx");
    let dy = ready_worker("http://wit-dy:8000", "wit-by");
    let fresh = ready_worker("http://wit-fresh:8000", "wit-a");
    let (id_x, id_y, id_dx, id_dy, id_fresh) = (
        worker_id(&*x),
        worker_id(&*y),
        worker_id(&*dx),
        worker_id(&*dy),
        worker_id(&*fresh),
    );

    let l_ax: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x)]);
    let l_ay: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y)]);
    let l_bx: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x), Arc::clone(&dx)]);
    let l_bx_empty: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x)]);
    let l_by: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y), Arc::clone(&dy)]);
    let l_by_empty: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y)]);
    let l_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_rep), Arc::clone(&y_rep)]);
    let l_fresh: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh)]);

    admitted.staffed(&lim_a, 0, (&l_ax, &[id_x], None), None, &clock, t0);
    admitted.staffed(&lim_a, 0, (&l_ay, &[id_y], None), None, &clock, t0);
    admitted.staffed(&lim_bx, 0, (&l_bx, &[id_x, id_dx], None), None, &clock, t0);
    admitted.staffed(
        &lim_bx,
        0,
        (&l_bx_empty, &[id_x], Some(&[])),
        None,
        &clock,
        t0,
    );
    admitted.staffed(&lim_by, 0, (&l_by, &[id_y, id_dy], None), None, &clock, t0);
    admitted.staffed(
        &lim_by,
        0,
        (&l_by_empty, &[id_y], Some(&[])),
        None,
        &clock,
        t0,
    );
    admitted.staffed(&lim_a, 0, (&l_rep, &[id_x, id_y], None), None, &clock, t0);
    drop(l_rep);

    let drop_bx = Rc::new(RefCell::new(Some(l_bx)));
    let drop_by = Rc::new(RefCell::new(Some(l_by)));
    let drop_bx_hook = Rc::clone(&drop_bx);
    let drop_by_hook = Rc::clone(&drop_by);
    let first_seen = Rc::new(Cell::new(0u8));
    let first_hook = Rc::clone(&first_seen);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_held_of(move |w| {
            let tag = if w.url() == x_url {
                1
            } else if w.url() == y_url {
                2
            } else {
                return;
            };
            if first_hook.get() == 0 {
                first_hook.set(tag);
            } else {
                if first_hook.get() == 1 {
                    drop(drop_bx_hook.borrow_mut().take());
                } else {
                    drop(drop_by_hook.borrow_mut().take());
                }
                panic_any("panic after staged survivor witness drops");
            }
        });
        admitted.staffed(
            &lim_a,
            0,
            (&l_fresh, &[id_fresh], None),
            None,
            &clock,
            t0 + Duration::from_secs(1),
        );
    }));
    assert!(unwound.is_err());
    let (id_d_first, lim_first) = if first_seen.get() == 1 {
        (id_dx, &lim_bx)
    } else {
        assert_eq!(first_seen.get(), 2);
        (id_dy, &lim_by)
    };
    assert!(
        !admitted.kept.lock().workers.contains_key(&(id_d_first, 0)),
        "other worker on staged survivor's dropped witness list must be retired on unwind"
    );
    assert!(
        lim_first.unstaffed(),
        "dropped witness pool must be restaffed to unstaffed on unwind"
    );
    assert_kept_invariants(&admitted);
    drop((
        drop_bx, drop_by, l_ax, l_ay, l_bx_empty, l_by_empty, l_fresh,
    ));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn post_read_rescan_restaffs_report_only_pool_controlling_fifo_bypass() {
    for with_decode in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let x_url = "http://ro-bypass-x:8000";
        let x = ready_worker(x_url, "model-b");
        let x_rep = ready_worker(x_url, "model-b");
        let y = ready_worker("http://ro-bypass-y:8000", "model-a");
        let d_full = ready_worker("http://ro-bypass-d:8000", "model-a");
        for w in [&x, &y, &d_full] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&d_full, 0, &QueuedSample(10), t0);
        monitor.apply_pushed_load(&y, 0, &QueuedSample(1), t0);
        monitor.apply_pushed_load(&x, 0, &QueuedSample(1), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(2);
        let mut a_rules = vec![LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..load_limit(&[(QUEUED, 1.0)], 5.0, None)
        }];
        if with_decode {
            a_rules.push(LoadLimitRule {
                role: "decode",
                index: 1,
                pool: 1,
                ..load_limit(
                    &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                    5.0,
                    Some(&tally),
                )
            });
        }
        admitted.admit("ro-a", (i32::MIN, -1), a_rules, enforce, [0]);
        admitted.admit(
            "ro-b",
            (i32::MIN, -1),
            vec![load_limit(
                &[(CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )],
            enforce,
            [1],
        );
        let lim_a = admitted.load_limits(0, "model-a").expect("ro-a");
        let lim_b = admitted.load_limits(1, "model-b").expect("ro-b");
        assert_eq!(lim_a.enforced_queue_pools() & FIRST, 0);

        let (id_x, id_y, id_d) = (worker_id(&*x), worker_id(&*y), worker_id(&*d_full));
        let l_ad: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d_full)]);
        let l_ay: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y)]);
        let l_a_empty: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y)]);
        let l_bx: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x)]);
        let l_bx_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_rep)]);
        let l_by: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&y)]);

        if with_decode {
            admitted.staffed(&lim_a, 1, (&l_ad, &[id_d], None), Some(&s0), &clock, t0);
        }
        admitted.staffed(&lim_a, 0, (&l_ay, &[id_y], None), Some(&s0), &clock, t0);
        admitted.staffed(
            &lim_a,
            0,
            (&l_a_empty, &[id_y], Some(&[])),
            Some(&s0),
            &clock,
            t0,
        );
        admitted.staffed(&lim_b, 0, (&l_bx, &[id_x], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim_b, 0, (&l_bx_rep, &[id_x], None), Some(&s0), &clock, t0);

        if with_decode {
            assert!(!lim_a.open());
        }
        assert!(!lim_a.unstaffed_on(FIRST | DECODES));

        lim_a.waits(true);
        drop(l_bx_rep);

        let drop_ay = RefCell::new(Some(l_ay));
        let woke = {
            let _hook = on_held_of(move |w| {
                if w.url() == x_url {
                    drop(drop_ay.borrow_mut().take());
                }
            });
            admitted.staffed(
                &lim_b,
                0,
                (&l_by, &[id_y], None),
                Some(&s0),
                &clock,
                t0 + Duration::from_secs(1),
            )
        };

        assert!(
            lim_a.unstaffed_on(FIRST | DECODES),
            "dropping A's report-only prefill [Y] during X restoration must restaff A to unstaffed (with_decode={with_decode})"
        );
        assert!(
            woke,
            "transitioning A's report-only prefill to empty must owe a FIFO wake (with_decode={with_decode})"
        );
        assert!(
            admitted.member_of(&lim_a, 0, (id_y, 0)).is_none(),
            "A's dropped prefill membership on Y must be retired (with_decode={with_decode})"
        );
        assert!(admitted.member_of(&lim_b, 0, (id_y, 0)).is_some());
        assert_kept_invariants(&admitted);
        drop((l_ad, l_a_empty, l_bx, l_by));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dropped_joining_pool_retry_link_does_not_expand_unrelated_chain() {
    const CHAIN: usize = 24;
    for with_survivor_read in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let mut chain_raw: Vec<(WorkerId, Arc<dyn Worker>, Arc<AtomicU8>)> = (0..CHAIN)
            .map(|i| {
                let mask = Arc::new(AtomicU8::new(0));
                let w = panicking_reads(
                    ready_worker(&format!("http://dead-link-k-{i}:8000"), MODEL),
                    Arc::clone(&mask),
                );
                assert!(registry.register(Arc::clone(&w)).is_some());
                (worker_id(&*w), w, mask)
            })
            .collect();
        chain_raw.sort_by_key(|(id, ..)| *id);

        let fresh_tail = ready_worker("http://dead-link-fresh:8000", MODEL);
        let x_url = "http://dead-link-x:8000";
        let x_keep = ready_worker(x_url, MODEL);
        let x_rep = ready_worker(x_url, MODEL);
        for w in [&fresh_tail, &x_keep] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }

        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        for (_, w, _) in &chain_raw {
            monitor.apply_pushed_load(w, 0, &QueuedSample(1), t0);
        }
        monitor.apply_pushed_load(&x_keep, 0, &QueuedSample(1), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "dead-link-chain",
            (i32::MIN, -1),
            vec![load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )],
            Hold {
                enforce: true,
                ..COUNT_ONLY
            },
            [0],
        );
        let chain_lims: Vec<_> = (0..=CHAIN)
            .map(|i| {
                admitted
                    .load_limits(0, &format!("dead-link-{i}"))
                    .expect("chain lim")
            })
            .collect();

        let mut live_lists: Vec<Arc<[Arc<dyn Worker>]>> = Vec::new();
        let mut tail_link_list: Option<Arc<[Arc<dyn Worker>]>> = None;
        for (idx, (id, w, _)) in chain_raw.iter().enumerate() {
            let l_left: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
            admitted.staffed(
                &chain_lims[idx],
                0,
                (&l_left, &[*id], None),
                Some(&s0),
                &clock,
                t0,
            );
            live_lists.push(l_left);

            let l_right: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
            admitted.staffed(
                &chain_lims[idx + 1],
                0,
                (&l_right, &[*id], None),
                Some(&s0),
                &clock,
                t0,
            );
            if idx + 1 == CHAIN {
                tail_link_list = Some(l_right);
            } else {
                live_lists.push(l_right);
            }
        }
        let mut keep_x_list: Option<Arc<[Arc<dyn Worker>]>> = None;
        let mut drop_x_list: Option<Arc<[Arc<dyn Worker>]>> = None;
        if with_survivor_read {
            let id_x = worker_id(&*x_keep);
            let lx: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_keep)]);
            let lx_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_rep)]);
            admitted.staffed(
                &chain_lims[CHAIN],
                0,
                (&lx, &[id_x], None),
                Some(&s0),
                &clock,
                t0,
            );
            admitted.staffed(
                &chain_lims[CHAIN],
                0,
                (&lx_rep, &[id_x], None),
                Some(&s0),
                &clock,
                t0,
            );
            keep_x_list = Some(lx);
            drop_x_list = Some(lx_rep);
        }

        // Fault every chain key so all 24 sit in `retry`, then heal them so any retry flips verdict.
        let t1 = t0 + Duration::from_millis(50);
        for (_, w, mask) in &chain_raw {
            monitor.apply_pushed_load(w, 0, &QueuedSample(10), t1);
            mask.store(PANIC_ROUTING_STATE, SeqCst);
        }
        monitor.flush_pushed_for_test();
        assert_eq!(
            admitted.reported(&monitor.load_snapshot(), &clock, t1),
            CHAIN as u64
        );
        for (_, _, mask) in &chain_raw {
            mask.store(0, SeqCst);
        }

        // Drop only the tail model's link to the chain (leaving K_{CHAIN-1} live on chain_{CHAIN-1}).
        drop(tail_link_list.take());
        drop(drop_x_list.take());

        let t2 = t1 + Duration::from_millis(50);
        let list_tail: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh_tail)]);
        let mut tail_faults = 0;
        let chain_probes = pending_retry_probes(|| {
            let mut drops = DeferredDrops::default();
            let (_, f) = admitted.staffed_into(
                &chain_lims[CHAIN],
                0,
                (&list_tail, &[worker_id(&*fresh_tail)], None),
                None,
                (&clock, t2),
                &mut drops,
            );
            tail_faults = f;
            drop(drops);
        });

        assert_eq!(tail_faults, 0);
        assert_eq!(
            chain_probes, 0,
            "dropped tail retry link must not probe unrelated chain models (with_survivor_read={with_survivor_read})"
        );
        let tail_key = (chain_raw[CHAIN - 1].0, 0);
        assert!(admitted
            .member_of(&chain_lims[CHAIN], 0, tail_key)
            .is_none());
        assert!(admitted
            .member_of(&chain_lims[CHAIN - 1], 0, tail_key)
            .is_some());
        for (idx, (id, ..)) in chain_raw.iter().enumerate() {
            assert_eq!(
                admitted
                    .verdicts(&chain_lims[idx], Some(-100))
                    .overloaded(Role::Single, (*id, 0)),
                Some(false),
                "unrelated chain key {idx} must stay untouched (with_survivor_read={with_survivor_read})"
            );
        }
        assert_kept_invariants(&admitted);
        drop((live_lists, keep_x_list, list_tail));
    }
}

#[test]
fn cascading_witness_drops_across_distinct_keys_bound_revalidation_scans() {
    const KEYS: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "cascade-reval",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0), (CostTerm::InFlight, 1.0)],
            5.0,
            Some(&tally),
        )],
        enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("cascade-reval");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let mut entries: Vec<_> = (0..KEYS)
        .map(|i| {
            let url = format!("http://cascade-k-{i}:8000");
            let w_old = ready_worker(&url, MODEL);
            let w_new = ready_worker(&url, MODEL);
            (worker_id(&*w_old), url, w_old, w_new)
        })
        .collect();
    entries.sort_by_key(|(id, ..)| *id);

    let idle_d = ready_worker("http://cascade-idle-d:8000", MODEL);
    let id_d = worker_id(&*idle_d);

    let mut old_lists = Vec::with_capacity(KEYS);
    let mut new_lists = Vec::with_capacity(KEYS);
    for (idx, (id, _, w_old, w_new)) in entries.iter().enumerate() {
        let l_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w_old)]);
        admitted.staffed(&lim, 0, (&l_old, &[*id], None), None, &clock, t0);
        old_lists.push(l_old);

        let (l_new, ids): (Arc<[Arc<dyn Worker>]>, Vec<WorkerId>) = if idx == 2 {
            (
                Arc::from([Arc::clone(w_new), Arc::clone(&idle_d)]),
                vec![*id, id_d],
            )
        } else {
            (Arc::from([Arc::clone(w_new)]), vec![*id])
        };
        admitted.staffed(&lim, 0, (&l_new, &ids, None), None, &clock, t0);
        new_lists.push(Some(l_new));
    }

    let z = ready_worker("http://cascade-z:8000", MODEL);
    let id_z = worker_id(&*z);
    let mut rep_workers: Vec<Arc<dyn Worker>> = entries
        .iter()
        .map(|(_, url, ..)| ready_worker(url, MODEL))
        .collect();
    rep_workers.push(Arc::clone(&z));
    let mut rep_ids: Vec<WorkerId> = entries.iter().map(|(id, ..)| *id).collect();
    rep_ids.push(id_z);
    let l_rep: Arc<[Arc<dyn Worker>]> = Arc::from(rep_workers);

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|w| {
            if w.url() == "http://cascade-z:8000" {
                panic_any("seed 64 dirty keys");
            }
        });
        admitted.staffed(&lim, 0, (&l_rep, &rep_ids, None), None, &clock, t0);
    }));
    assert!(unwound.is_err());

    let last_new_ptr = Arc::as_ptr(&entries[KEYS - 1].3).cast::<()>() as usize;
    let old_ptrs: Vec<usize> = entries
        .iter()
        .map(|(_, _, w_old, _)| Arc::as_ptr(w_old).cast::<()>() as usize)
        .collect();
    let drop_new = Rc::new(RefCell::new(new_lists));
    let drop_new_hook = Rc::clone(&drop_new);
    let fresh = ready_worker("http://cascade-fresh:8000", MODEL);
    let id_fresh = worker_id(&*fresh);
    let l_fresh: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh)]);

    let t1 = t0 + Duration::from_secs(1);
    let mut list_probes = 0;
    let reval_probes = staged_reval_probes(|| {
        list_probes = pool_list_probes(|| {
            let _hook = on_held_of(move |w| {
                let p = std::ptr::from_ref(w).cast::<()>() as usize;
                if p == last_new_ptr {
                    drop(drop_new_hook.borrow_mut()[0].take());
                } else if let Some(idx) = old_ptrs.iter().position(|&q| q == p) {
                    if idx + 1 < KEYS {
                        drop(drop_new_hook.borrow_mut()[idx + 1].take());
                    }
                }
            });
            admitted.staffed(&lim, 0, (&l_fresh, &[id_fresh], None), None, &clock, t1);
        });
    });

    assert!(
        (KEYS..=8 * KEYS).contains(&reval_probes),
        "cascading witness drops across {KEYS} distinct keys must bound revalidation scans ({KEYS}..={}), got {reval_probes} probes",
        8 * KEYS
    );
    assert!(
        (2 * KEYS..=16 * KEYS).contains(&list_probes),
        "cascading witness drops across {KEYS} distinct keys must bound pool-list probes ({}..={}), got {list_probes} probes",
        2 * KEYS,
        16 * KEYS
    );
    assert!(
        !admitted.kept.lock().workers.contains_key(&(id_d, 0)),
        "idle D on capped key's dropped witness list must still be retired"
    );
    {
        let kept = admitted.kept.lock();
        assert!(kept.workers[&(entries[0].0, 0)].holds(&entries[0].2));
        assert!(kept.workers[&(entries[1].0, 0)].holds(&entries[1].2));
        let k2 = &kept.workers[&(entries[2].0, 0)];
        assert!(k2.all_retired(), "unresolved key 2 must stay retired");
        assert_eq!(k2.valid_through, u64::MAX);
        assert!(
            kept.dirty.contains_key(&(entries[2].0, 0)),
            "unresolved key 2 must stay in kept.dirty for retry"
        );
        for (id, _, _, w_new) in &entries[3..] {
            assert!(kept.workers[&(*id, 0)].holds(w_new));
        }
    }
    assert_eq!(
        admitted
            .verdicts(&lim, Some(-100))
            .overloaded(Role::Single, (entries[2].0, 0)),
        Some(true),
        "retained retired key 2 must keep its placement veto"
    );
    assert_kept_invariants(&admitted);

    // Follow-up join recovers the retained dirty key.
    let fresh2 = ready_worker("http://cascade-fresh-2:8000", MODEL);
    let id_fresh2 = worker_id(&*fresh2);
    let l_fresh2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh2)]);
    admitted.staffed(
        &lim,
        0,
        (&l_fresh2, &[id_fresh2], None),
        None,
        &clock,
        t1 + Duration::from_secs(1),
    );
    {
        let kept = admitted.kept.lock();
        assert!(kept.workers[&(entries[2].0, 0)].holds(&entries[2].2));
        assert!(kept.dirty.is_empty());
    }
    assert_kept_invariants(&admitted);
    drop((old_lists, drop_new, l_rep, l_fresh, l_fresh2));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn named_witness_retained_across_retry_expansion_retires_dropped_registration_on_b_read() {
    let registry = Arc::new(WorkerRegistry::new());
    let d_url = "http://ret-wit-d:8000";
    let s_url = "http://ret-wit-s:8000";
    let d1 = ready_worker(d_url, "ret-a");
    d1.set_status(WorkerStatus::NotReady);
    let d2 = ready_worker(d_url, "ret-a");
    let e_c = ready_worker("http://ret-wit-e:8000", "ret-c");
    let r_mask = Arc::new(AtomicU8::new(0));
    let r = panicking_reads(
        ready_worker("http://ret-wit-r:8000", "ret-a"),
        Arc::clone(&r_mask),
    );
    let s1 = ready_worker(s_url, "ret-b");
    let s2 = ready_worker(s_url, "ret-b");
    let fresh_unready = ready_worker("http://ret-wit-fresh:8000", "ret-a");
    fresh_unready.set_status(WorkerStatus::NotReady);
    for w in [&d2, &e_c, &r, &s1] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }

    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    for w in [&d2, &e_c, &r, &s1] {
        monitor.apply_pushed_load(w, 0, &QueuedSample(1), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(3);
    for (idx, name) in [(0, "ret-a"), (1, "ret-b"), (2, "ret-c")] {
        admitted.admit(
            name,
            (i32::MIN, -1),
            vec![load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )],
            enforce,
            [idx],
        );
    }
    let lim_a = admitted.load_limits(0, "ret-a").expect("ret-a");
    let lim_b = admitted.load_limits(1, "ret-b").expect("ret-b");
    let lim_c = admitted.load_limits(2, "ret-c").expect("ret-c");

    let (id_d, id_e, id_r, id_s, id_fresh) = (
        worker_id(&*d1),
        worker_id(&*e_c),
        worker_id(&*r),
        worker_id(&*s1),
        worker_id(&*fresh_unready),
    );
    let l_a_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d1)]);
    let l_a_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d2)]);
    let l_a_r: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&r)]);
    let l_c_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d2), Arc::clone(&e_c)]);
    let l_b_r: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&r)]);
    let l_b_s1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&s1)]);
    let l_b_s2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&s2)]);

    admitted.staffed(&lim_a, 0, (&l_a_d1, &[id_d], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_a, 0, (&l_a_d2, &[id_d], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_a, 0, (&l_a_r, &[id_r], None), Some(&s0), &clock, t0);
    admitted.staffed(
        &lim_c,
        0,
        (&l_c_d2, &[id_d, id_e], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.staffed(&lim_b, 0, (&l_b_r, &[id_r], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&l_b_s1, &[id_s], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_b, 0, (&l_b_s2, &[id_s], None), Some(&s0), &clock, t0);
    assert!(lim_a.open());

    let t1 = t0 + Duration::from_millis(50);
    monitor.apply_pushed_load(&r, 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    r_mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 1);
    r_mask.store(0, SeqCst);

    drop((l_a_d2, l_b_s2));

    let drop_c = Rc::new(RefCell::new(Some(l_c_d2)));
    let drop_c_hook = Rc::clone(&drop_c);
    let l_fresh: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh_unready)]);
    let t2 = t1 + Duration::from_millis(50);
    {
        let _hook = on_held_of(move |w| {
            if w.url() == s_url {
                drop(drop_c_hook.borrow_mut().take());
            }
        });
        admitted.staffed(&lim_a, 0, (&l_fresh, &[id_fresh], None), None, &clock, t2);
    }

    assert!(
        drop_c.borrow().is_none(),
        "B's survivor read must drop C's D2 witness list"
    );
    assert!(
        !lim_a.open(),
        "A latch must close when C drops D2 during B's retry-expanded survivor read"
    );
    assert!(
        !lim_a.book(Part::default(), FIRST),
        "A must not keep departed D2's free slot after C drops its witness list"
    );
    {
        let kept = admitted.kept.lock();
        assert!(
            kept.workers[&(id_d, 0)].holds(&d1),
            "D must restore A's surviving unready D1 registration"
        );
        assert!(
            !kept.workers.contains_key(&(id_e, 0)),
            "other worker E on C's dropped witness list must be retired"
        );
    }
    assert!(admitted.member_of(&lim_c, 0, (id_d, 0)).is_none());
    assert_kept_invariants(&admitted);
    drop((l_a_d1, l_a_r, l_b_r, l_b_s1, l_fresh));
}

#[test]
fn capped_recovery_prunes_newly_affected_admission_before_relatching() {
    const KEYS: usize = 64;
    for b_other_pool in [false, true] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let mut admitted = Admitted::new(2);
        admitted.admit(
            "cap-a",
            (i32::MIN, -1),
            vec![load_limit(
                &[(CostTerm::SentRequests, 1.0), (CostTerm::InFlight, 1.0)],
                5.0,
                Some(&tally),
            )],
            enforce,
            [0],
        );
        let mut b_rules = vec![LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            ..load_limit(
                &[(CostTerm::SentRequests, 1.0), (CostTerm::InFlight, 1.0)],
                5.0,
                Some(&tally),
            )
        }];
        if b_other_pool {
            b_rules.push(LoadLimitRule {
                role: "decode",
                index: 1,
                pool: 1,
                ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
            });
        }
        admitted.admit("cap-b", (i32::MIN, -1), b_rules, enforce, [1]);
        let lim_a = admitted.load_limits(0, "cap-a").expect("cap-a");
        let lim_b = admitted.load_limits(1, "cap-b").expect("cap-b");
        let clock = DecisionClock::new();
        let t0 = Instant::now();

        let mut entries: Vec<_> = (0..KEYS)
            .map(|i| {
                let url = format!("http://cap-k-{i}:8000");
                let w_old = ready_worker(&url, "cap-a");
                let w_new = ready_worker(&url, "cap-a");
                (worker_id(&*w_old), url, w_old, w_new)
            })
            .collect();
        entries.sort_by_key(|(id, ..)| *id);

        let x_url = "http://cap-x:8000";
        let x_unready = ready_worker(x_url, "cap-b");
        x_unready.set_status(WorkerStatus::NotReady);
        let x_rep = ready_worker(x_url, "cap-a");
        let idle_d = ready_worker("http://cap-idle-d:8000", "cap-b");
        let p_b = ready_worker("http://cap-pb:8000", "cap-b");
        let (id_x, id_d, id_pb) = (
            worker_id(&*x_unready),
            worker_id(&*idle_d),
            worker_id(&*p_b),
        );

        let l_bx: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_unready)]);
        let l_bd: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&idle_d)]);
        let l_bpb: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p_b)]);
        admitted.staffed(&lim_b, 0, (&l_bx, &[id_x], None), None, &clock, t0);
        if b_other_pool {
            admitted.staffed(&lim_b, 0, (&l_bpb, &[id_pb], None), None, &clock, t0);
            admitted.staffed(&lim_b, 1, (&l_bd, &[id_d], None), None, &clock, t0);
        } else {
            admitted.staffed(&lim_b, 0, (&l_bd, &[id_d], None), None, &clock, t0);
        }

        let mut old_lists = Vec::with_capacity(KEYS);
        let mut new_lists = Vec::with_capacity(KEYS);
        for (idx, (id, _, w_old, w_new)) in entries.iter().enumerate() {
            let l_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w_old)]);
            admitted.staffed(&lim_a, 0, (&l_old, &[*id], None), None, &clock, t0);
            old_lists.push(l_old);

            let (l_new, ids): (Arc<[Arc<dyn Worker>]>, Vec<WorkerId>) = if idx == 2 {
                (
                    Arc::from([Arc::clone(w_new), Arc::clone(&x_rep)]),
                    vec![*id, id_x],
                )
            } else {
                (Arc::from([Arc::clone(w_new)]), vec![*id])
            };
            admitted.staffed(&lim_a, 0, (&l_new, &ids, None), None, &clock, t0);
            new_lists.push(Some(l_new));
        }
        assert!(lim_b.open());

        let z = ready_worker("http://cap-z:8000", "cap-a");
        let id_z = worker_id(&*z);
        let mut rep_workers: Vec<Arc<dyn Worker>> = entries
            .iter()
            .map(|(_, url, ..)| ready_worker(url, "cap-a"))
            .collect();
        rep_workers.push(Arc::clone(&z));
        let mut rep_ids: Vec<WorkerId> = entries.iter().map(|(id, ..)| *id).collect();
        rep_ids.push(id_z);
        let l_rep: Arc<[Arc<dyn Worker>]> = Arc::from(rep_workers);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_join_runtime_state(|w| {
                if w.url() == "http://cap-z:8000" {
                    panic_any("seed 64 dirty keys");
                }
            });
            admitted.staffed(&lim_a, 0, (&l_rep, &rep_ids, None), None, &clock, t0);
        }));
        assert!(unwound.is_err());

        drop(l_bd);

        let last_new_ptr = Arc::as_ptr(&entries[KEYS - 1].3).cast::<()>() as usize;
        let old_ptrs: Vec<usize> = entries
            .iter()
            .map(|(_, _, w_old, _)| Arc::as_ptr(w_old).cast::<()>() as usize)
            .collect();
        let drop_new = Rc::new(RefCell::new(new_lists));
        let drop_new_hook = Rc::clone(&drop_new);
        let fresh = ready_worker("http://cap-fresh:8000", "cap-a");
        let id_fresh = worker_id(&*fresh);
        let l_fresh: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh)]);

        let t1 = t0 + Duration::from_secs(1);
        {
            let _hook = on_held_of(move |w| {
                let p = std::ptr::from_ref(w).cast::<()>() as usize;
                if p == last_new_ptr {
                    drop(drop_new_hook.borrow_mut()[0].take());
                } else if let Some(idx) = old_ptrs.iter().position(|&q| q == p) {
                    if idx + 1 < KEYS {
                        drop(drop_new_hook.borrow_mut()[idx + 1].take());
                    }
                }
            });
            admitted.staffed(&lim_a, 0, (&l_fresh, &[id_fresh], None), None, &clock, t1);
        }

        assert!(
            !lim_b.open(),
            "capped recovery must prune newly affected B and close its latch (b_other_pool={b_other_pool})"
        );
        let road = if b_other_pool { FIRST | DECODES } else { FIRST };
        assert!(
            !lim_b.book(Part::default(), road),
            "departed D must not stay bookable for B after capped recovery (b_other_pool={b_other_pool})"
        );
        {
            let kept = admitted.kept.lock();
            assert!(
                !kept.workers.contains_key(&(id_d, 0)),
                "B's dropped D must be retired on capped recovery (b_other_pool={b_other_pool})"
            );
            assert!(kept.workers[&(id_x, 0)].all_retired());
            assert!(kept.dirty.contains_key(&(id_x, 0)));
            assert!(kept.dirty.contains_key(&(entries[2].0, 0)));
        }
        assert_kept_invariants(&admitted);

        let fresh2 = ready_worker("http://cap-fresh-2:8000", "cap-a");
        let id_fresh2 = worker_id(&*fresh2);
        let l_fresh2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh2)]);
        admitted.staffed(
            &lim_a,
            0,
            (&l_fresh2, &[id_fresh2], None),
            None,
            &clock,
            t1 + Duration::from_secs(1),
        );
        assert!(admitted.kept.lock().workers[&(id_x, 0)].holds(&x_unready));
        assert!(!lim_b.open());
        assert_kept_invariants(&admitted);
        drop((old_lists, drop_new, l_rep, l_bx, l_bpb, l_fresh, l_fresh2));
    }
}

#[test]
fn report_only_survivor_chain_drains_touched_pools_before_revalidation() {
    const CHAIN: usize = 64;
    let mut admitted = Admitted::new(CHAIN + 1);
    for idx in 0..=CHAIN {
        admitted.admit(
            &format!("ro-chain-{idx}"),
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [idx],
        );
    }
    let lims: Vec<_> = (0..=CHAIN)
        .map(|idx| {
            let lim = admitted
                .load_limits(idx, &format!("ro-chain-model-{idx}"))
                .expect("ro-chain");
            assert_eq!(lim.enforced_queue_pools(), 0);
            lim
        })
        .collect();

    let clock = DecisionClock::new();
    let now = Instant::now();
    let mut kept_workers = Vec::with_capacity(CHAIN);
    let mut kept_lists = Vec::with_capacity(CHAIN);
    let mut dropped_lists = Vec::with_capacity(CHAIN);
    let mut key_ids = Vec::with_capacity(CHAIN);
    for idx in 1..=CHAIN {
        let url = format!("http://ro-chain-k-{idx}:8000");
        let k_keep = ready_worker(&url, &format!("ro-chain-model-{idx}"));
        let k_drop = ready_worker(&url, &format!("ro-chain-model-{}", idx - 1));
        let id = worker_id(&*k_keep);
        assert_eq!(id, worker_id(&*k_drop));
        let l_keep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_keep)]);
        let l_drop: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_drop)]);
        admitted.staffed(&lims[idx], 0, (&l_keep, &[id], None), None, &clock, now);
        admitted.staffed(&lims[idx - 1], 0, (&l_drop, &[id], None), None, &clock, now);
        kept_workers.push(k_keep);
        kept_lists.push(l_keep);
        dropped_lists.push(l_drop);
        key_ids.push(id);
    }
    drop(dropped_lists);

    let fresh = ready_worker("http://ro-chain-fresh:8000", "ro-chain-model-0");
    let id_fresh = worker_id(&*fresh);
    let l_fresh: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh)]);
    let mut list_probes = 0;
    let reval_probes = staged_reval_probes(|| {
        list_probes = pool_list_probes(|| {
            admitted.staffed(
                &lims[0],
                0,
                (&l_fresh, &[id_fresh], None),
                None,
                &clock,
                now + Duration::from_secs(1),
            );
        });
    });

    assert!(
        (CHAIN..=4 * CHAIN).contains(&reval_probes),
        "report-only survivor chain of {CHAIN} links must drain touched pools before revalidation ({CHAIN}..={}), got {reval_probes} probes",
        4 * CHAIN
    );
    assert!(
        (CHAIN..=12 * CHAIN).contains(&list_probes),
        "report-only survivor chain of {CHAIN} links must bound pool-list probes ({CHAIN}..={}), got {list_probes} probes",
        12 * CHAIN
    );
    for (offset, (&id, k_keep)) in key_ids.iter().zip(&kept_workers).enumerate() {
        let idx = offset + 1;
        assert!(admitted.kept.lock().workers[&(id, 0)].holds(k_keep));
        assert!(admitted.member_of(&lims[idx], 0, (id, 0)).is_some());
        assert!(admitted.member_of(&lims[idx - 1], 0, (id, 0)).is_none());
    }
    assert_kept_invariants(&admitted);
    drop((kept_lists, l_fresh));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn retry_chain_with_shared_dropped_worker_batches_provenance_cleanup_linearly() {
    const CHAIN: usize = 64;
    for d_pending in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let mut chain_raw: Vec<(WorkerId, Arc<dyn Worker>, Arc<AtomicU8>)> = (0..CHAIN)
            .map(|i| {
                let mask = Arc::new(AtomicU8::new(0));
                let w = panicking_reads(
                    ready_worker(&format!("http://rwave-k-{i}:8000"), MODEL),
                    Arc::clone(&mask),
                );
                assert!(registry.register(Arc::clone(&w)).is_some());
                (worker_id(&*w), w, mask)
            })
            .collect();
        chain_raw.sort_by_key(|(id, ..)| *id);

        let d_mask = Arc::new(AtomicU8::new(0));
        let shared_d: Arc<dyn Worker> = if d_pending {
            panicking_reads(
                ready_worker("http://rwave-d:8000", MODEL),
                Arc::clone(&d_mask),
            )
        } else {
            ready_worker("http://rwave-d:8000", MODEL)
        };
        let id_d = worker_id(&*shared_d);
        let fresh_tail = ready_worker("http://rwave-fresh:8000", MODEL);
        assert!(registry.register(Arc::clone(&shared_d)).is_some());
        assert!(registry.register(Arc::clone(&fresh_tail)).is_some());

        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now();
        for (_, w, _) in &chain_raw {
            monitor.apply_pushed_load(w, 0, &QueuedSample(1), t0);
        }
        monitor.apply_pushed_load(&shared_d, 0, &QueuedSample(1), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "rwave-chain",
            (i32::MIN, -1),
            vec![load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )],
            Hold {
                enforce: true,
                ..COUNT_ONLY
            },
            [0],
        );
        let chain_lims: Vec<_> = (0..=CHAIN)
            .map(|i| {
                admitted
                    .load_limits(0, &format!("rwave-{i}"))
                    .expect("rwave lim")
            })
            .collect();

        let mut live_lists: Vec<Arc<[Arc<dyn Worker>]>> = Vec::new();
        for (idx, (id, w, _)) in chain_raw.iter().enumerate() {
            for lim in [&chain_lims[idx], &chain_lims[idx + 1]] {
                let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
                admitted.staffed(lim, 0, (&l, &[*id], None), Some(&s0), &clock, t0);
                live_lists.push(l);
            }
        }
        let mut d_lists = Vec::with_capacity(CHAIN + 1);
        for lim in &chain_lims {
            let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared_d)]);
            admitted.staffed(lim, 0, (&l, &[id_d], None), Some(&s0), &clock, t0);
            d_lists.push(Some(l));
        }

        let t1 = t0 + Duration::from_millis(50);
        for (_, w, mask) in &chain_raw {
            monitor.apply_pushed_load(w, 0, &QueuedSample(10), t1);
            mask.store(PANIC_ROUTING_STATE, SeqCst);
        }
        if d_pending {
            monitor.apply_pushed_load(&shared_d, 0, &QueuedSample(10), t1);
            d_mask.store(PANIC_ROUTING_STATE, SeqCst);
        }
        monitor.flush_pushed_for_test();
        let expected_faults = (CHAIN + usize::from(d_pending)) as u64;
        assert_eq!(
            admitted.reported(&monitor.load_snapshot(), &clock, t1),
            expected_faults
        );
        for (_, _, mask) in &chain_raw {
            mask.store(0, SeqCst);
        }
        d_mask.store(0, SeqCst);

        for slot in d_lists.iter_mut().skip(1) {
            *slot = None;
        }

        let t2 = t1 + Duration::from_millis(50);
        let list_tail: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&fresh_tail)]);
        let mut cleanup_probes = 0;
        let prov_probes = provenance_probes(|| {
            cleanup_probes = retry_cleanup_probes(|| {
                admitted.staffed(
                    &chain_lims[CHAIN],
                    0,
                    (&list_tail, &[worker_id(&*fresh_tail)], None),
                    None,
                    &clock,
                    t2,
                );
            });
        });

        assert!(
            (2 * CHAIN..=8 * CHAIN).contains(&prov_probes),
            "retry chain of {CHAIN} waves must batch shared-D provenance linearly ({}..={}), got {prov_probes} probes (d_pending={d_pending})",
            2 * CHAIN,
            8 * CHAIN
        );
        if d_pending {
            assert!(
                (1..=2 * CHAIN).contains(&cleanup_probes),
                "pending shared D must not rescan Held::of quadratically across {CHAIN} retry waves (1..={}), got {cleanup_probes} probes",
                2 * CHAIN
            );
        }
        assert!(admitted.member_of(&chain_lims[0], 0, (id_d, 0)).is_some());
        assert_eq!(
            admitted
                .verdicts(&chain_lims[0], Some(-100))
                .overloaded(Role::Single, (id_d, 0)),
            Some(d_pending),
            "shared D verdict on model 0 must reflect retry status (d_pending={d_pending})"
        );
        for (idx, lim) in chain_lims.iter().enumerate().skip(1) {
            assert!(
                admitted.member_of(lim, 0, (id_d, 0)).is_none(),
                "shared D must leave dropped retry-chain model {idx} (d_pending={d_pending})"
            );
        }
        for (idx, (id, ..)) in chain_raw.iter().enumerate() {
            assert_eq!(
                admitted
                    .verdicts(&chain_lims[idx], Some(-100))
                    .overloaded(Role::Single, (*id, 0)),
                Some(true),
                "retry chain key {idx} must be retried (d_pending={d_pending})"
            );
        }
        assert_kept_invariants(&admitted);
        drop((live_lists, d_lists, list_tail));
    }
}

#[test]
fn recursive_unwind_cleanup_coalesces_shared_worker_and_queues_admissions_linearly() {
    const CHAIN: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(CHAIN);
    for idx in 0..CHAIN {
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: usize::from(idx == 0),
            pool: 1,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
        };
        let rules = if idx == 0 {
            let prefill_rule = LoadLimitRule {
                role: "prefill",
                index: 0,
                pool: 0,
                ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
            };
            vec![prefill_rule, decode_rule]
        } else {
            vec![decode_rule]
        };
        admitted.admit(
            &format!("uw-chain-{idx}"),
            (i32::MIN, -1),
            rules,
            enforce,
            [idx],
        );
    }
    let lims: Vec<_> = (0..CHAIN)
        .map(|idx| {
            admitted
                .load_limits(idx, &format!("uw-model-{idx}"))
                .expect("uw-chain")
        })
        .collect();

    let clock = DecisionClock::new();
    let now = Instant::now();
    let p0 = ready_worker("http://uw-p0:8000", "uw-model-0");
    let id_p0 = worker_id(&*p0);
    let list_p0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    admitted.staffed(&lims[0], 0, (&list_p0, &[id_p0], None), None, &clock, now);

    let shared_d = ready_worker("http://uw-shared-d:8000", "uw-model-63");
    let id_d = worker_id(&*shared_d);
    let list_d_live: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared_d)]);
    admitted.staffed(
        &lims[CHAIN - 1],
        1,
        (&list_d_live, &[id_d], None),
        None,
        &clock,
        now,
    );

    let mut kept_lists = Vec::with_capacity(CHAIN - 1);
    let mut dropped_lists = Vec::with_capacity(CHAIN - 1);
    for idx in 1..CHAIN {
        let url = format!("http://uw-rebind-{idx}:8000");
        let k_keep = ready_worker(&url, &format!("uw-model-{idx}"));
        let k_drop = ready_worker(&url, &format!("uw-model-{}", idx - 1));
        let id = worker_id(&*k_keep);
        assert_eq!(id, worker_id(&*k_drop));
        let l_keep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&k_keep)]);
        let l_drop: Arc<[Arc<dyn Worker>]> =
            Arc::from([Arc::clone(&k_drop), Arc::clone(&shared_d)]);
        admitted.staffed(&lims[idx], 1, (&l_keep, &[id], None), None, &clock, now);
        admitted.staffed(
            &lims[idx - 1],
            1,
            (&l_drop, &[id, id_d], None),
            None,
            &clock,
            now,
        );
        kept_lists.push(l_keep);
        dropped_lists.push(l_drop);
    }
    drop(dropped_lists);

    let p0_new = ready_worker("http://uw-p0-new:8000", "uw-model-0");
    let id_p0_new = worker_id(&*p0_new);
    let list_p0_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0_new)]);
    let mut known_probes = 0;
    let mut list_probes = 0;
    let mut unwound = Ok(());
    let prov_probes = provenance_probes(|| {
        known_probes = unwind_known_probes(|| {
            list_probes = pool_list_probes(|| {
                unwound = catch_unwind(AssertUnwindSafe(|| {
                    let _hook = on_held_of(|w| {
                        if w.url() == "http://uw-rebind-1:8000" {
                            panic_any("panic restoring K1");
                        }
                    });
                    admitted.staffed(
                        &lims[0],
                        0,
                        (&list_p0_new, &[id_p0_new], None),
                        None,
                        &clock,
                        now + Duration::from_secs(1),
                    );
                }));
            });
        });
    });

    assert!(unwound.is_err(), "restoring K1 must unwind");
    assert!(
        (2 * CHAIN..=8 * CHAIN).contains(&prov_probes),
        "recursive unwind across {CHAIN}-model chain must coalesce shared-D provenance ({}..={}), got {prov_probes} probes",
        2 * CHAIN,
        8 * CHAIN
    );
    assert!(
        (CHAIN..=4 * CHAIN).contains(&known_probes),
        "recursive unwind across {CHAIN}-model chain must queue newly invalidated admissions linearly ({CHAIN}..={}), got {known_probes} probes",
        4 * CHAIN
    );
    assert!(
        (2 * CHAIN..=12 * CHAIN).contains(&list_probes),
        "recursive unwind across {CHAIN}-model chain must bound pool-list probes ({}..={}), got {list_probes} probes",
        2 * CHAIN,
        12 * CHAIN
    );
    {
        let kept = admitted.kept.lock();
        let d_held = &kept.workers[&(id_d, 0)];
        assert_eq!(
            d_held.of.len(),
            1,
            "shared D must only retain model {} membership after unwind",
            CHAIN - 1
        );
        assert_eq!(
            d_held.of[0].load_limits.number(),
            lims[CHAIN - 1].number(),
            "shared D surviving membership must belong to model {}",
            CHAIN - 1
        );
        assert!(
            kept.dirty.contains_key(&(id_d, 0)),
            "shared D must be marked dirty for the next sync_senders pass"
        );
    }
    for (idx, lim) in lims.iter().enumerate().take(CHAIN - 1) {
        assert!(
            !lim.open(),
            "model {idx} latch must close immediately on unwind"
        );
        let road = if idx == 0 { FIRST | DECODES } else { DECODES };
        assert!(
            !lim.book(Part::default(), road),
            "departed D must not stay bookable on model {idx} after unwind"
        );
    }
    assert!(lims[CHAIN - 1].open());
    assert_kept_invariants(&admitted);
    drop((kept_lists, list_d_live, list_p0, list_p0_new));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn restored_survivor_restate_unwind_stays_pending_in_retry() {
    for (queued, expect_over) in [(1, false), (6, true)] {
        for mode in 0..3_u8 {
            let registry = Arc::new(WorkerRegistry::new());
            let cur1 = ready_worker("http://surv-unwind-p1:8000", MODEL);
            let cur2 = ready_worker("http://surv-unwind-p2:8000", MODEL);
            let del1 = ready_worker("http://surv-unwind-p1:8000", MODEL);
            let del2 = ready_worker("http://surv-unwind-p2:8000", MODEL);
            let other = ready_worker("http://surv-unwind-p3:8000", MODEL);
            for w in [&cur1, &cur2, &other] {
                assert!(registry.register(Arc::clone(w)).is_some());
            }
            let monitor = Arc::new(WorkerMonitor::with_sink(
                registry,
                Arc::new(IncrementalSink),
                60,
                false,
                false,
            ));
            let clock = DecisionClock::new();
            let t0 = Instant::now();
            monitor.apply_pushed_load(&cur1, 0, &QueuedSample(queued), t0);
            monitor.apply_pushed_load(&cur2, 0, &QueuedSample(queued), t0);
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
            let lim = admitted.load_limits(0, MODEL).expect("pool");
            let (id1, id2, id3) = (worker_id(&*cur1), worker_id(&*cur2), worker_id(&*other));

            let l_cur: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&cur1), Arc::clone(&cur2)]);
            let l_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
            admitted.staffed(&lim, 0, (&l_cur, &[id1, id2], None), Some(&s0), &clock, t0);
            admitted.staffed(&lim, 0, (&l_other, &[id3], None), Some(&s0), &clock, t0);
            admitted.reported(&s0, &clock, t0);
            let l_del: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&del1), Arc::clone(&del2)]);
            admitted.staffed(&lim, 0, (&l_del, &[id1, id2], None), None, &clock, t0);
            drop(l_del);

            // Joining an empty list lands the one-shot restate panic directly on the first survivor.
            let l_empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
            let failed = catch_unwind(AssertUnwindSafe(|| {
                look::at_the_look(|| panic_any("simulated restate panic on restored survivor"));
                admitted.staffed(&lim, 0, (&l_empty, &[], None), Some(&s0), &clock, t0);
            }));
            look::at_the_look(|| {});
            assert!(failed.is_err());
            assert_kept_invariants(&admitted);

            let t1 = t0 + Duration::from_millis(10);
            match mode {
                0 => {
                    admitted.staffed(&lim, 0, (&l_empty, &[], None), Some(&s0), &clock, t1);
                    admitted.refresh(&clock, t1);
                }
                1 => {
                    admitted.refresh(&clock, t1);
                    monitor.apply_pushed_load(&other, 0, &QueuedSample(2), t1);
                    monitor.flush_pushed_for_test();
                    let s1 = monitor.load_snapshot();
                    admitted.reported(&s1, &clock, t1);
                }
                _ => {
                    let _ = admitted.swept(&clock, t0 + Duration::from_secs(1));
                }
            }

            for id in [id1, id2] {
                assert_eq!(
                    admitted
                        .verdicts(&lim, Some(-100))
                        .overloaded(Role::Single, (id, 0)),
                    Some(expect_over),
                    "restored survivor {id:?} must finish pending restate after unwind \
                     (queued={queued}, mode={mode})"
                );
            }
            let mut counted_workers = 0_u32;
            admitted.uses(|u| counted_workers += u.workers);
            assert_eq!(
                counted_workers, 3,
                "both restored survivors and other must be stated after recovery \
                 (queued={queued}, mode={mode})"
            );
            assert_kept_invariants(&admitted);
            drop((l_cur, l_other, l_empty));
        }
    }
}

#[tokio::test]
async fn withdrawn_report_on_fresh_join_retains_pending_restate_across_unwind() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let builder = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL));
    let worker: Arc<dyn Worker> = Arc::new(builder.dp_config(1, 2).build());
    let registry = Arc::new(WorkerRegistry::new());
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        readers,
        3600,
        false,
        false,
    ));
    let now = Instant::now();
    let mut over_report = one_rank_load_reqs_only(6, 0.0, 0.0);
    over_report.loads[0].dp_rank = 1;
    over_report.sampled_at = Some(now);
    let s_over = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker.url().to_owned(), over_report)],
        |_| Some(Arc::clone(&worker)),
    );
    let over_pub = s_over
        .update_for(&worker)
        .expect("overload sample")
        .publication();

    let mut feed = monitor.subscribe();
    monitor.start_event_loop();
    let s_withdrawn = loop {
        let snap = feed.borrow().clone();
        if matches!(snap.update_for(&worker), Some(LoadUpdate::Withdrawn(p)) if p > over_pub) {
            break snap;
        }
        tokio::time::timeout(Duration::from_secs(5), feed.changed())
            .await
            .expect("poll answer within timeout")
            .expect("feed open");
    };
    monitor.stop().await;
    server.abort_all();

    let id = worker_id(&*worker);
    for replay in [true, false] {
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "pool",
            (i32::MIN, -1),
            vec![load_limit(&[(QUEUED, 1.0)], 5.0, None)],
            COUNT_ONLY,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pool");
        let clock = DecisionClock::new();
        let list1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        admitted.staffed(&lim, 0, (&list1, &[id], None), Some(&s_over), &clock, now);
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id, 1)),
            Some(true)
        );
        assert_eq!(admitted.valid_through.load(Relaxed), u64::MAX);

        let list2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            look::at_the_look(|| panic_any("simulated restate panic on join withdrawal"));
            admitted.staffed(
                &lim,
                0,
                (&list2, &[id], None),
                Some(&s_withdrawn),
                &clock,
                now,
            );
        }));
        look::at_the_look(|| {});
        assert!(failed.is_err());
        assert_kept_invariants(&admitted);

        if replay {
            admitted.reported(&s_withdrawn, &clock, now);
        } else {
            let _ = admitted.swept(&clock, now + Duration::from_secs(1));
        }
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Single, (id, 1)),
            Some(false),
            "join withdrawal must stay pending across restate unwind and clear overload veto (replay={replay})"
        );
        assert_kept_invariants(&admitted);
        drop((list1, list2));
    }
}

#[test]
fn reconcile_keys_parks_expired_publication_member_for_reactivation() {
    for shared in [true, false] {
        let mut admitted = Admitted::new(2);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let rule_a = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        let rule_b = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        admitted.admit("batch-a", (i32::MIN, -1), vec![rule_a], enforce, [0]);
        admitted.admit("batch-b", (i32::MIN, -1), vec![rule_b], enforce, [1]);
        let limits_a = admitted.load_limits(0, MODEL).expect("batch-a");
        let limits_b = admitted.load_limits(1, "model-b").expect("batch-b");
        let (clock, now) = (DecisionClock::new(), Instant::now());

        let worker = ready_worker("http://reconcile-park-p0:8000", MODEL);
        let p_id = worker_id(&*worker);
        let p_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let pub_a1 = Arc::new(());
        let pub_b1 = shared.then(|| Arc::new(()));
        admitted.staffed_published(
            &limits_a,
            0,
            (&p_list, Some(&pub_a1), &[p_id], None, 0),
            None,
            &clock,
            now,
        );
        if let Some(pub_b1) = &pub_b1 {
            admitted.staffed_published(
                &limits_b,
                0,
                (&p_list, Some(pub_b1), &[p_id], None, 0),
                None,
                &clock,
                now,
            );
        }
        let since_a = admitted.member_of(&limits_a, 0, (p_id, 0)).expect("a");
        let part = Part {
            tokens: 1,
            uncached: 0,
            output: 0,
        };
        let picked = Target {
            id: p_id,
            ..Target::default()
        };
        assert!(admitted.record(BookedKey::Seed(1), &limits_a, part, FIRST, &picked));
        assert_eq!(since_a.load.on.read().0, 1);

        // Drop A's publication token while p_list stays alive, then let B join a fresh list on K.
        drop(pub_a1);
        let p_list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let pub_b2 = Arc::new(());
        admitted.staffed_published(
            &limits_b,
            0,
            (&p_list_b, Some(&pub_b2), &[p_id], None, 0),
            None,
            &clock,
            now + Duration::from_secs(1),
        );
        assert_eq!(since_a.memberships((p_id, 0)), 0);
        assert!(admitted.member_of(&limits_a, 0, (p_id, 0)).is_none());

        // Republish A's same worker slice with a fresh token; A must reactivate since_a with on == 1.
        let pub_a2 = Arc::new(());
        admitted.staffed_published(
            &limits_a,
            0,
            (&p_list, Some(&pub_a2), &[p_id], None, 0),
            None,
            &clock,
            now + Duration::from_secs(2),
        );
        let rejoined_a = admitted
            .member_of(&limits_a, 0, (p_id, 0))
            .expect("a rejoined");
        assert!(
            Arc::ptr_eq(&rejoined_a, &since_a),
            "reconcile_keys retirement must park A's Since for reactivation (shared={shared})"
        );
        assert_eq!(
            rejoined_a.load.on.read().0,
            1,
            "reactivated Since must preserve A's outstanding booking (shared={shared})"
        );
        assert!(
            !limits_a.book(part, FIRST),
            "reactivated booking must block a second request past sent.requests <= 1 (shared={shared})"
        );
        assert_eq!(
            admitted
                .verdicts(&limits_a, Some(-100))
                .overloaded(Role::Single, (p_id, 0)),
            Some(true)
        );
        assert_kept_invariants(&admitted);
        drop((pub_b1, pub_b2, pub_a2, p_list_b, p_list));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn decode_rejoin_with_idle_report_and_prefill_expiry_unwind_cannot_book_pd_turn() {
    let registry = Arc::new(WorkerRegistry::new());
    let prefill1 = ready_worker("http://pd-exp-unwind-p1:8000", MODEL);
    let prefill2 = ready_worker("http://pd-exp-unwind-p2:8000", MODEL);
    let decode = ready_worker("http://pd-exp-unwind-d:8000", MODEL);
    for w in [&prefill1, &prefill2, &decode] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let clock = DecisionClock::new();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&prefill1, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&prefill2, 0, &QueuedSample(1), t0);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(6), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(1);
    admitted.name_signals(std::slice::from_ref(&held));
    let prefill_rule = LoadLimitRule {
        role: "prefill",
        index: 0,
        pool: 0,
        signals: [(held, 1.0)].into_iter().collect(),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
    };
    let decode_rule = LoadLimitRule {
        role: "decode",
        index: 1,
        pool: 1,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )
    };
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit(
        "pd",
        (i32::MIN, -1),
        vec![prefill_rule, decode_rule],
        enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("pd");
    let (id_p1, id_p2, id_d) = (
        worker_id(&*prefill1),
        worker_id(&*prefill2),
        worker_id(&*decode),
    );

    let list_p: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill1), Arc::clone(&prefill2)]);
    let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    admitted.staffed(
        &lim,
        0,
        (&list_p, &[id_p1, id_p2], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.staffed(&lim, 1, (&list_d1, &[id_d], None), Some(&s0), &clock, t0);
    admitted.reported(&s0, &clock, t0);
    lim.waits(true);

    let t_past = t0 + MAX_AGE + Duration::from_millis(10);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(1), t_past);
    monitor.flush_pushed_for_test();
    let s_decode_idle = monitor.load_snapshot();

    let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let failed = catch_unwind(AssertUnwindSafe(|| {
        // First look restates decode (reopening decode); second look panics on the first expired prefill.
        look::at_the_look(|| {
            look::at_the_look(|| panic_any("simulated prefill expiry restate panic"));
        });
        admitted.staffed(
            &lim,
            1,
            (&list_d2, &[id_d], None),
            Some(&s_decode_idle),
            &clock,
            t_past,
        );
    }));
    look::at_the_look(|| {});
    assert!(failed.is_err());

    let part = Part {
        tokens: 0,
        uncached: 0,
        output: 0,
    };
    lim.waits(false);
    assert!(
        !lim.open(),
        "PD latch must close after prefill expiry unwind uncounts expired capacity"
    );
    assert!(
        !lim.book(part, FIRST | DECODES),
        "decode rejoin wake must not book a PD turn against expired prefill capacity after expiry unwind"
    );
    for id_p in [id_p1, id_p2] {
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Prefill, (id_p, 0)),
            Some(true),
            "every expired prefill worker {id_p:?} must be uncounted before signaling any wake"
        );
    }
    assert_kept_invariants(&admitted);

    let t_next = t_past + Duration::from_millis(10);
    monitor.apply_pushed_load(&decode, 0, &QueuedSample(0), t_next);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    admitted.reported(&s1, &clock, t_next);
    assert!(!lim.book(part, FIRST | DECODES));
    assert_kept_invariants(&admitted);
    drop((list_p, list_d1, list_d2));
}

#[test]
fn unrelated_joins_do_not_scan_parked_workers() {
    const N: usize = 64;
    let mut admitted = Admitted::new(2);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule_a = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let rule_b = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    admitted.admit("adm-a", (i32::MIN, -1), vec![rule_a], COUNT_ONLY, [0]);
    admitted.admit("adm-b", (i32::MIN, -1), vec![rule_b], COUNT_ONLY, [1]);
    let lim_a = admitted.load_limits(0, MODEL).expect("adm-a");
    let lim_b = admitted.load_limits(1, "model-b").expect("adm-b");
    let (clock, now) = (DecisionClock::new(), Instant::now());
    let part = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };

    let mut lists_a = Vec::with_capacity(N);
    let mut ids_a = Vec::with_capacity(N);
    let mut tokens_a = Vec::with_capacity(N);
    let mut sinces_a = Vec::with_capacity(N);
    for i in 0..N {
        let w = ready_worker(&format!("http://park-scan-a-{i}:8000"), MODEL);
        let id = worker_id(&*w);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([w]);
        let tok = Arc::new(());
        admitted.staffed_published(
            &lim_a,
            0,
            (&list, Some(&tok), &[id], None, 0),
            None,
            &clock,
            now,
        );
        let since = admitted.member_of(&lim_a, 0, (id, 0)).expect("a member");
        let picked = Target {
            id,
            ..Target::default()
        };
        assert!(admitted.record(BookedKey::Seed(i as u64 + 1), &lim_a, part, FIRST, &picked));
        lists_a.push(list);
        ids_a.push(id);
        tokens_a.push(tok);
        sinces_a.push(since);
    }
    drop(tokens_a);
    let _ = admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(admitted.kept.lock().parked.len(), N);

    let mut lists_b = Vec::with_capacity(N);
    let probes = parked_live_probes(|| {
        for i in 0..N {
            let w = ready_worker(&format!("http://park-scan-b-{i}:8000"), "model-b");
            let id = worker_id(&*w);
            let list: Arc<[Arc<dyn Worker>]> = Arc::from([w]);
            admitted.staffed(
                &lim_b,
                0,
                (&list, &[id], None),
                None,
                &clock,
                now + Duration::from_secs(2),
            );
            lists_b.push(list);
        }
    });
    assert_eq!(
        probes, 0,
        "unrelated joins must not scan kept.parked (got {probes} ParkedSince::live probes)"
    );

    // Republishing one parked list resumes it and removes its key without scanning the rest.
    let tok_a0 = Arc::new(());
    let resume_probes = parked_live_probes(|| {
        admitted.staffed_published(
            &lim_a,
            0,
            (&lists_a[0], Some(&tok_a0), &[ids_a[0]], None, 0),
            None,
            &clock,
            now + Duration::from_secs(3),
        );
    });
    assert_eq!(resume_probes, 0);
    assert_eq!(admitted.kept.lock().parked.len(), N - 1);
    let resumed = admitted
        .member_of(&lim_a, 0, (ids_a[0], 0))
        .expect("resumed");
    assert!(Arc::ptr_eq(&resumed, &sinces_a[0]));
    assert_eq!(resumed.load.on.read().0, 1);

    // Dropping the remaining parked slices leaves dead entries for sweep to reclaim.
    let first_list = lists_a.swap_remove(0);
    drop(lists_a);
    let _ = admitted.swept(&clock, now + Duration::from_secs(4));
    assert!(
        admitted.kept.lock().parked.is_empty(),
        "sweep must reclaim dead parked entries"
    );
    assert_kept_invariants(&admitted);
    drop((tok_a0, first_list, lists_b, sinces_a));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn rejoined_due_prefill_restate_unwind_uncounts_expired_before_pd_wake() {
    for use_look_unwind in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let mask_p = Arc::new(AtomicU8::new(0));
        let prefill = panicking_reads(
            ready_worker("http://pd-rejoin-due-p:8000", MODEL),
            Arc::clone(&mask_p),
        );
        let decode = ready_worker("http://pd-rejoin-due-d:8000", MODEL);
        for w in [&prefill, &decode] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now() + Duration::from_millis(100);
        monitor.apply_pushed_load(&prefill, 0, &QueuedSample(1), t0);
        monitor.apply_pushed_load(&decode, 0, &QueuedSample(10), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let held = SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(1);
        admitted.name_signals(std::slice::from_ref(&held));
        let prefill_rule = LoadLimitRule {
            role: "prefill",
            index: 0,
            pool: 0,
            signals: [(held, 1.0)].into_iter().collect(),
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )
        };
        let decode_rule = LoadLimitRule {
            role: "decode",
            index: 1,
            pool: 1,
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                5.0,
                Some(&tally),
            )
        };
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        admitted.admit(
            "pd",
            (i32::MIN, -1),
            vec![prefill_rule, decode_rule],
            enforce,
            [0],
        );
        let lim = admitted.load_limits(0, MODEL).expect("pd");
        let (id_p, id_d) = (worker_id(&*prefill), worker_id(&*decode));

        let list_p1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
        let list_d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        admitted.staffed(&lim, 0, (&list_p1, &[id_p], None), Some(&s0), &clock, t0);
        admitted.staffed(&lim, 1, (&list_d1, &[id_d], None), Some(&s0), &clock, t0);
        admitted.reported(&s0, &clock, t0);
        lim.waits(true);

        let t_past = t0 + MAX_AGE + Duration::from_millis(10);
        monitor.apply_pushed_load(&prefill, 0, &QueuedSample(10), t_past);
        monitor.apply_pushed_load(&decode, 0, &QueuedSample(1), t_past);
        monitor.flush_pushed_for_test();
        let s_fresh = monitor.load_snapshot();

        let list_p2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
        let list_d2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
        let mut drops = DeferredDrops::default();
        if use_look_unwind {
            let prefill_first = (id_p, 0) < (id_d, 0);
            let failed = catch_unwind(AssertUnwindSafe(|| {
                if prefill_first {
                    look::at_the_look(|| panic_any("simulated rejoined prefill look panic"));
                } else {
                    look::at_the_look(|| {
                        look::at_the_look(|| panic_any("simulated rejoined prefill look panic"));
                    });
                }
                let pools = [
                    Some((0, (&list_p2, None, &[id_p][..], None, 0))),
                    Some((1, (&list_d2, None, &[id_d][..], None, 0))),
                ];
                admitted.staffed_into_pools(
                    &lim,
                    &pools,
                    Some(&s_fresh),
                    (&clock, t_past),
                    &mut drops,
                    (|_| true, |_| {}),
                );
            }));
            look::at_the_look(|| {});
            assert!(failed.is_err());
            assert!(
                drops.reopened,
                "decode reopening still signals StaffWake during unwind"
            );
        } else {
            mask_p.store(PANIC_ROUTING_STATE, SeqCst);
            let pools = [
                Some((0, (&list_p2, None, &[id_p][..], None, 0))),
                Some((1, (&list_d2, None, &[id_d][..], None, 0))),
            ];
            let (woke, faults) = admitted.staffed_into_pools(
                &lim,
                &pools,
                Some(&s_fresh),
                (&clock, t_past),
                &mut drops,
                (|_| true, |_| {}),
            );
            assert_eq!(faults, 1);
            assert!(woke);
        }
        drop(drops);

        let part = Part {
            tokens: 0,
            uncached: 0,
            output: 0,
        };
        lim.waits(false);
        assert!(
            !lim.open(),
            "PD latch must close after due prefill restate failure (look_unwind={use_look_unwind})"
        );
        assert!(
            !lim.book(part, FIRST | DECODES),
            "PD booking must not consume expired prefill slot after fresh read + restate failure (look_unwind={use_look_unwind})"
        );
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Prefill, (id_p, 0)),
            Some(true)
        );
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Decode, (id_d, 0)),
            Some(false)
        );
        assert_kept_invariants(&admitted);

        mask_p.store(0, SeqCst);
        let t_next = t_past + Duration::from_millis(10);
        monitor.apply_pushed_load(&decode, 0, &QueuedSample(0), t_next);
        monitor.flush_pushed_for_test();
        let s_next = monitor.load_snapshot();
        assert_eq!(admitted.reported(&s_next, &clock, t_next), 0);
        assert!(!lim.book(part, FIRST | DECODES));
        assert_eq!(
            admitted
                .verdicts(&lim, Some(-100))
                .overloaded(Role::Prefill, (id_p, 0)),
            Some(true)
        );
        assert_kept_invariants(&admitted);
        drop((list_p1, list_d1, list_p2, list_d2));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn expiry_unwind_preserves_subsequent_signal_deadline_for_refresh() {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = ready_worker("http://surviving-dl-a:8000", MODEL);
    let peer = ready_worker("http://surviving-dl-peer:8000", "peer-model");
    for w in [&worker, &peer] {
        assert!(registry.register(Arc::clone(w)).is_some());
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let brief_col = SignalColumn::new("brief", "tokens", 0, Some(100));
    let held_col = SignalColumn::new("held", "tokens", 1, Some(300));
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(2);
    admitted.name_signals(&[brief_col.clone(), held_col.clone()]);
    let held_rule = LoadLimitRule {
        signals: [(held_col, 1.0)].into_iter().collect(),
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 5.0, Some(&tally))
    };
    let brief_rule = LoadLimitRule {
        signals: [(brief_col, 1.0)].into_iter().collect(),
        ..load_limit(&[], 10.0, None)
    };
    let peer_rule = load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        5.0,
        Some(&tally),
    );
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    admitted.admit(
        "adm-main",
        (i32::MIN, -1),
        vec![held_rule, brief_rule],
        enforce,
        [0],
    );
    admitted.admit("adm-peer", (i32::MIN, -1), vec![peer_rule], enforce, [1]);
    let lim = admitted.load_limits(0, MODEL).expect("adm-main");
    let lim_peer = admitted.load_limits(1, "peer-model").expect("adm-peer");
    let (id_w, id_peer) = (worker_id(&*worker), worker_id(&*peer));

    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_millis(100);
    monitor.apply_pushed_load(&worker, 0, &SignalSample(0, 0.0), t0);
    monitor.apply_pushed_load(&peer, 0, &QueuedSample(10), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let list_w: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let list_p1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&peer)]);
    admitted.staffed(&lim, 0, (&list_w, &[id_w], None), Some(&s0), &clock, t0);
    admitted.staffed(
        &lim_peer,
        0,
        (&list_p1, &[id_peer], None),
        Some(&s0),
        &clock,
        t0,
    );
    admitted.reported(&s0, &clock, t0);
    lim_peer.waits(true);

    let brief_end = admitted.kept.lock().workers[&(id_w, 0)].valid_through;
    let t_150 = t0 + Duration::from_millis(150);
    assert!(
        clock.micros(t_150) > brief_end,
        "brief 100ms signal must be expired at 150ms"
    );

    // Peer reopens at 150ms while waiting, triggering join-time restate_expired on `worker`,
    // which unwinds on its look step after `brief` expired while 300ms `held` is still live.
    monitor.apply_pushed_load(&peer, 0, &QueuedSample(0), t_150);
    monitor.flush_pushed_for_test();
    let s_150 = monitor.load_snapshot();
    let list_p2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&peer)]);
    let failed = catch_unwind(AssertUnwindSafe(|| {
        look::at_the_look(|| {
            look::at_the_look(|| panic_any("simulated brief expiry unwind at 150ms"));
        });
        admitted.staffed(
            &lim_peer,
            0,
            (&list_p2, &[id_peer], None),
            Some(&s_150),
            &clock,
            t_150,
        );
    }));
    look::at_the_look(|| {});
    assert!(failed.is_err());

    let held_end = admitted.kept.lock().workers[&(id_w, 0)].valid_through;
    assert_ne!(
        held_end,
        u64::MAX,
        "expiry unwind at 150ms must preserve surviving 300ms held deadline instead of u64::MAX"
    );
    assert!(
        held_end > clock.micros(t_150),
        "surviving held deadline must remain in the future at 150ms"
    );
    assert_eq!(
        admitted.valid_through.load(Relaxed),
        held_end,
        "published valid_through must index the surviving 300ms deadline"
    );
    assert_kept_invariants(&admitted);

    // At 350ms (past the 300ms held deadline, before upkeep), refresh must fire and block booking.
    let t_350 = t0 + Duration::from_millis(350);
    assert!(clock.micros(t_350) > held_end);
    let (_, faults) = admitted.refresh(&clock, t_350);
    assert_eq!(faults, 0);
    assert!(
        !lim.open(),
        "refresh at 350ms must expire surviving 300ms held rule and close latch"
    );
    assert!(
        !lim.book(Part::default(), FIRST),
        "request at 350ms must not book after surviving 300ms held deadline expires"
    );
    assert_kept_invariants(&admitted);
    drop((list_w, list_p1, list_p2));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn direct_rejoin_rebind_panic_does_not_revive_dropped_unwind_retry() {
    for via_unwind in [true, false] {
        let registry = Arc::new(WorkerRegistry::new());
        let mask_a2 = Arc::new(AtomicU8::new(0));
        let a1 = ready_worker("http://dir-revive-a1:8000", MODEL);
        let a2 = panicking_reads(
            ready_worker("http://dir-revive-a2:8000", MODEL),
            Arc::clone(&mask_a2),
        );
        let other = ready_worker("http://dir-revive-other:8000", MODEL);
        for w in [&a1, &a2, &other] {
            assert!(registry.register(Arc::clone(w)).is_some());
        }
        let monitor = Arc::new(WorkerMonitor::with_sink(
            registry,
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));

        let clock = DecisionClock::new();
        let t0 = Instant::now();
        monitor.apply_pushed_load(&a1, 0, &QueuedSample(10), t0);
        monitor.apply_pushed_load(&a2, 0, &QueuedSample(0), t0);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(10), t0);
        monitor.flush_pushed_for_test();
        let s0 = monitor.load_snapshot();

        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let mut admitted = Admitted::new(1);
        let rule = load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        );
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        admitted.admit("revive", (i32::MIN, -1), vec![rule], enforce, [0]);
        let lim = admitted.load_limits(0, MODEL).expect("revive");
        let (id_a, id_other) = (worker_id(&*a1), worker_id(&*other));

        let list_a1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
        let list_other: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
        admitted.staffed(&lim, 0, (&list_a1, &[id_a], None), Some(&s0), &clock, t0);
        admitted.staffed(
            &lim,
            0,
            (&list_other, &[id_other], None),
            Some(&s0),
            &clock,
            t0,
        );
        assert_eq!(admitted.reported(&s0, &clock, t0), 0);
        assert!(!lim.open(), "both A1 and other start full");

        // Join idle A2 at the same key while its restatement fails, placing A2 in `kept.retry`.
        let list_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
        if via_unwind {
            let unwound = catch_unwind(AssertUnwindSafe(|| {
                look::at_the_look(|| panic_any("simulated A2 restate unwind"));
                let mut drops = DeferredDrops::default();
                admitted.staffed_into(
                    &lim,
                    0,
                    (&list_a2, &[id_a], None),
                    Some(&s0),
                    (&clock, t0),
                    &mut drops,
                );
                drop(drops);
            }));
            look::at_the_look(|| {});
            assert!(unwound.is_err());
        } else {
            mask_a2.store(PANIC_ROUTING_STATE, SeqCst);
            let mut drops = DeferredDrops::default();
            let (_, faults) = admitted.staffed_into(
                &lim,
                0,
                (&list_a2, &[id_a], None),
                Some(&s0),
                (&clock, t0),
                &mut drops,
            );
            drop(drops);
            assert_eq!(faults, 1);
        }
        assert!(admitted.kept.lock().retry.contains(&(id_a, 0)));
        assert!(!lim.open());

        // Drop A2's list and recover A2, then directly rejoin A1 in a fresh list while Held::of panics.
        drop(list_a2);
        mask_a2.store(0, SeqCst);
        let t1 = t0 + Duration::from_secs(1);
        let list_a1_rejoin: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(|w| {
                if w.url() == "http://dir-revive-a1:8000" {
                    panic_any("simulated Held::of panic on direct rejoin of A1");
                }
            });
            admitted.staffed(&lim, 0, (&list_a1_rejoin, &[id_a], None), None, &clock, t1);
        }));
        assert!(unwound.is_err(), "Held::of hook must unwind direct rebind");
        assert!(admitted.kept.lock().dirty.contains_key(&(id_a, 0)));
        assert!(
            !admitted.kept.lock().retry.contains(&(id_a, 0)),
            "dropped outgoing A2 retry must be removed before fallible direct rebind (via_unwind={via_unwind})"
        );
        assert_kept_invariants(&admitted);

        // Next unrelated incremental publication must NOT force A2's idle verdict.
        let t2 = t1 + Duration::from_millis(50);
        monitor.apply_pushed_load(&other, 0, &QueuedSample(10), t2);
        monitor.flush_pushed_for_test();
        assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t2), 0);
        assert!(
            !lim.book(Part::default(), FIRST),
            "unrelated publication must not revive dropped A2 after direct rebind panic (via_unwind={via_unwind})"
        );
        assert!(!lim.open());

        // Once Held::of succeeds, rejoining A1 restores full A1 cleanly.
        admitted.staffed(&lim, 0, (&list_a1_rejoin, &[id_a], None), None, &clock, t2);
        assert!(admitted.kept.lock().workers[&(id_a, 0)].holds(&a1));
        assert!(!lim.open());

        // A still-live outgoing registration must NOT be invalidated if a replacement Held::of panics.
        let list_a2_live: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a2)]);
        admitted.staffed(
            &lim,
            0,
            (&list_a2_live, &[id_a], None),
            Some(&s0),
            &clock,
            t2,
        );
        assert!(lim.open(), "live idle A2 opens the latch");
        let list_a1_live_rebind: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a1)]);
        let live_unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(|w| {
                if w.url() == "http://dir-revive-a1:8000" {
                    panic_any("simulated Held::of panic over live A2");
                }
            });
            admitted.staffed(
                &lim,
                0,
                (&list_a1_live_rebind, &[id_a], None),
                None,
                &clock,
                t2,
            );
        }));
        assert!(live_unwound.is_err());
        assert!(admitted.kept.lock().workers[&(id_a, 0)].holds(&a2));
        assert!(!admitted.kept.lock().workers[&(id_a, 0)].retired());
        assert!(lim.open(), "still-live A2 must remain open on rebind panic");
        assert_kept_invariants(&admitted);
        drop((
            list_a1,
            list_other,
            list_a1_rejoin,
            list_a2_live,
            list_a1_live_rebind,
        ));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn lagging_expiry_restate_failure_keeps_overload_veto_and_loads_only_rule() {
    let registry = Arc::new(WorkerRegistry::new());
    let mask = Arc::new(AtomicU8::new(0));
    let worker = panicking_reads(
        ready_worker("http://lag-veto-0:8000", MODEL),
        Arc::clone(&mask),
    );
    assert!(registry.register(Arc::clone(&worker)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let mut admitted = Admitted::new(2);
    let exp_rule = expiring_queued_rule(&mut admitted, 5.0);
    let loads_rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
    admitted.admit("expiring", (i32::MIN, -1), vec![exp_rule], COUNT_ONLY, [0]);
    admitted.admit(
        "loads-only",
        (i32::MIN, -1),
        vec![loads_rule],
        COUNT_ONLY,
        [1],
    );
    let lim_exp = admitted.load_limits(0, MODEL).expect("expiring");
    let lim_loads = admitted.load_limits(1, "model-b").expect("loads-only");
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    monitor.apply_pushed_load(&worker, 0, &QueuedSample(10), t0);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    admitted.staffed(&lim_exp, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    admitted.staffed(&lim_loads, 0, (&list, &[id], None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);
    assert_eq!(
        admitted
            .verdicts(&lim_exp, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );
    assert_eq!(
        admitted
            .verdicts(&lim_loads, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true)
    );

    let t1 = t0 + Duration::from_secs(2);
    monitor.apply_pushed_load(&worker, 0, &QueuedSample(10), t1);
    monitor.flush_pushed_for_test();
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(admitted.reported(&monitor.load_snapshot(), &clock, t1), 1);
    assert!(admitted.kept.lock().workers[&(id, 0)].verdict_lagging);

    let t_exp = t0 + MAX_AGE + Duration::from_millis(500);
    assert_eq!(admitted.refresh(&clock, t_exp), (false, 1));
    assert_eq!(
        admitted
            .verdicts(&lim_exp, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "lagging expiry failure on a reported worker must not set UNREPORTED or drop overload veto"
    );
    assert_eq!(
        admitted
            .verdicts(&lim_loads, Some(-100))
            .overloaded(Role::Single, (id, 0)),
        Some(true),
        "lagging expiry failure must preserve loads-only rule veto"
    );
    let over_exp = admitted
        .member_of(&lim_exp, 0, (id, 0))
        .expect("exp member")
        .load
        .over
        .load(SeqCst);
    assert_eq!(over_exp & UNREPORTED, 0);
    assert_ne!(over_exp & uncounted_bit(0), 0);
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.workers)));
    assert_eq!(
        uses,
        [(0.0, 0), (10.0, 1)],
        "expiring signal rule must uncount while loads-only rule stays counted"
    );

    mask.store(0, SeqCst);
    let (deferred, faults) = admitted.swept(&clock, t_exp + Duration::from_millis(1));
    drop(deferred);
    assert_eq!(faults, 0);
    let mut recovered = Vec::new();
    admitted.uses(|u| recovered.push((u.used, u.workers)));
    assert_eq!(recovered, [(10.0, 1), (10.0, 1)]);
    assert_kept_invariants(&admitted);
    drop(list);

    // Withdrawal converse: an actually withdrawn report still sets UNREPORTED after lagging expiry.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let rank_zero = get(|| async { Json(one_rank_load_reqs_only(2, 0.0, 0.0)) });
    let routes = Router::new().route("/v1/loads", rank_zero);
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });

    let mask_wd = Arc::new(AtomicU8::new(0));
    let builder = <BasicWorkerBuilder>::carrying(&ready_worker(&url, MODEL));
    let worker_wd = panicking_reads(
        Arc::new(builder.dp_config(1, 2).build()),
        Arc::clone(&mask_wd),
    );
    let reg_wd = Arc::new(WorkerRegistry::new());
    assert!(reg_wd.register(Arc::clone(&worker_wd)).is_some());
    let mon_wd = Arc::new(WorkerMonitor::new(
        Arc::clone(&reg_wd),
        Arc::new(LoadReaders::Aware),
        3600,
        false,
        false,
    ));
    let tw0 = Instant::now();
    let mut over_report = one_rank_load_reqs_only(10, 0.0, 0.0);
    over_report.loads[0].dp_rank = 1;
    over_report.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    over_report.sampled_at = Some(tw0);
    let s_over = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(worker_wd.url().to_owned(), over_report)],
        |_| Some(Arc::clone(&worker_wd)),
    );
    let over_pub = s_over
        .update_for(&worker_wd)
        .expect("over sample")
        .publication();
    let mut feed = mon_wd.subscribe();
    mon_wd.start_event_loop();
    let s_withdrawn = loop {
        let snap = feed.borrow().clone();
        if matches!(snap.update_for(&worker_wd), Some(LoadUpdate::Withdrawn(p)) if p > over_pub) {
            break snap;
        }
        tokio::time::timeout(Duration::from_secs(5), feed.changed())
            .await
            .expect("poll within timeout")
            .expect("feed open");
    };
    mon_wd.stop().await;
    server.abort_all();

    let mut admitted_wd = Admitted::new(1);
    let wd_rule = expiring_queued_rule(&mut admitted_wd, 5.0);
    admitted_wd.admit("wd", (i32::MIN, -1), vec![wd_rule], COUNT_ONLY, [0]);
    let lim_wd = admitted_wd.load_limits(0, MODEL).expect("wd");
    let list_wd: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker_wd)]);
    let id_wd = worker_id(&*worker_wd);
    let clock_wd = DecisionClock::new();
    admitted_wd.staffed(
        &lim_wd,
        0,
        (&list_wd, &[id_wd], None),
        Some(&s_over),
        &clock_wd,
        tw0,
    );
    assert_eq!(
        admitted_wd
            .verdicts(&lim_wd, Some(-100))
            .overloaded(Role::Single, (id_wd, 1)),
        Some(true)
    );
    mask_wd.store(PANIC_ROUTING_STATE, SeqCst);
    assert_eq!(
        admitted_wd.reported(&s_withdrawn, &clock_wd, tw0 + Duration::from_secs(1)),
        1
    );
    assert!(admitted_wd.kept.lock().workers[&(id_wd, 1)].verdict_lagging);
    assert_eq!(
        admitted_wd.refresh(&clock_wd, tw0 + MAX_AGE + Duration::from_secs(1)),
        (false, 1)
    );
    let over_wd = admitted_wd
        .member_of(&lim_wd, 0, (id_wd, 1))
        .expect("wd member")
        .load
        .over
        .load(SeqCst);
    assert_ne!(over_wd & UNREPORTED, 0);
    assert_eq!(
        admitted_wd
            .verdicts(&lim_wd, Some(-100))
            .overloaded(Role::Single, (id_wd, 1)),
        Some(false)
    );
    drop(list_wd);
}

#[test]
fn failed_direct_rebind_and_republish_preserves_outstanding_booking() {
    for shared in [false, true] {
        let mut admitted = Admitted::new(2);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let enforce = Hold {
            enforce: true,
            ..COUNT_ONLY
        };
        let rule_a = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        let rule_b = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        admitted.admit("batch-a", (i32::MIN, -1), vec![rule_a], enforce, [0]);
        admitted.admit("batch-b", (i32::MIN, -1), vec![rule_b], enforce, [1]);
        let limits_a = admitted.load_limits(0, MODEL).expect("batch-a");
        let limits_b = admitted.load_limits(1, "model-b").expect("batch-b");
        let (clock, now) = (DecisionClock::new(), Instant::now());

        let worker = ready_worker("http://direct-rebind-park-p0:8000", MODEL);
        let p_id = worker_id(&*worker);
        let p_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let pub_a1 = Arc::new(());
        let pub_b1 = shared.then(|| Arc::new(()));
        admitted.staffed_published(
            &limits_a,
            0,
            (&p_list, Some(&pub_a1), &[p_id], None, 0),
            None,
            &clock,
            now,
        );
        if let Some(pub_b1) = &pub_b1 {
            admitted.staffed_published(
                &limits_b,
                0,
                (&p_list, Some(pub_b1), &[p_id], None, 0),
                None,
                &clock,
                now,
            );
        }
        let since_a = admitted.member_of(&limits_a, 0, (p_id, 0)).expect("a");
        let since_b = shared.then(|| admitted.member_of(&limits_b, 0, (p_id, 0)).expect("b"));
        let part = Part {
            tokens: 1,
            uncached: 0,
            output: 0,
        };
        let picked = Target {
            id: p_id,
            ..Target::default()
        };
        assert!(admitted.record(BookedKey::Seed(1), &limits_a, part, FIRST, &picked));
        assert_eq!(since_a.load.on.read().0, 1);
        if shared {
            assert!(admitted.record(BookedKey::Seed(2), &limits_b, part, FIRST, &picked));
        }

        drop(pub_a1);
        drop(pub_b1);
        let replacement = ready_worker("http://direct-rebind-park-p0:8000", MODEL);
        let rep_ptr = Arc::as_ptr(&replacement).cast::<()>() as usize;
        let p_list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&replacement)]);
        let pub_b2 = Arc::new(());
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _hook = on_held_of(move |w| {
                if std::ptr::from_ref(w).cast::<()>() as usize == rep_ptr {
                    panic_any("simulated Held::of panic on direct replacement");
                }
            });
            admitted.staffed_published(
                &limits_b,
                0,
                (&p_list_b, Some(&pub_b2), &[p_id], None, 0),
                None,
                &clock,
                now + Duration::from_secs(1),
            );
        }));
        assert!(unwound.is_err());
        assert!(admitted.kept.lock().workers[&(p_id, 0)].retired());

        let pub_a2 = Arc::new(());
        admitted.staffed_published(
            &limits_a,
            0,
            (&p_list, Some(&pub_a2), &[p_id], None, 0),
            None,
            &clock,
            now + Duration::from_secs(2),
        );
        let rejoined_a = admitted
            .member_of(&limits_a, 0, (p_id, 0))
            .expect("a rejoined");
        assert!(
            Arc::ptr_eq(&rejoined_a, &since_a),
            "republishing after failed direct replacement must reactivate A's retired Since (shared={shared})"
        );
        assert_eq!(
            rejoined_a.load.on.read().0,
            1,
            "reactivated Since must keep A's outstanding booking (shared={shared})"
        );
        assert!(
            !limits_a.book(part, FIRST),
            "reactivated booking must block a second request past limit 1 (shared={shared})"
        );
        assert_eq!(
            admitted
                .verdicts(&limits_a, Some(-100))
                .overloaded(Role::Single, (p_id, 0)),
            Some(true)
        );
        if let Some(since_b) = since_b {
            let pub_b3 = Arc::new(());
            admitted.staffed_published(
                &limits_b,
                0,
                (&p_list, Some(&pub_b3), &[p_id], None, 0),
                None,
                &clock,
                now + Duration::from_secs(3),
            );
            let rejoined_b = admitted
                .member_of(&limits_b, 0, (p_id, 0))
                .expect("b rejoined");
            assert!(Arc::ptr_eq(&rejoined_b, &since_b));
            assert_eq!(rejoined_b.load.on.read().0, 1);
            assert!(!limits_b.book(part, FIRST));
            drop(pub_b3);
        }
        assert_kept_invariants(&admitted);
        drop((pub_b2, pub_a2, p_list_b, p_list));
    }
}

#[test]
fn repeated_key_direct_join_stays_linear_in_provenance_probes() {
    const REGS: usize = 64;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "linear-repeated-direct",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            5.0,
            Some(&tally),
        )],
        enforce,
        [0],
    );
    let lim = admitted
        .load_limits(0, MODEL)
        .expect("linear-repeated-direct");
    let (clock, t0) = (DecisionClock::new(), Instant::now());

    let url = "http://direct-repeat-chain:8000";
    let regs: Vec<Arc<dyn Worker>> = (0..REGS).map(|_| ready_worker(url, MODEL)).collect();
    let id_k = worker_id(&*regs[0]);
    let mut lists = Vec::with_capacity(REGS);
    for w in &regs {
        let l: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(w)]);
        admitted.staffed(&lim, 0, (&l, &[id_k], None), None, &clock, t0);
        lists.push(l);
    }

    let fresh: Vec<Arc<dyn Worker>> = (0..REGS).map(|_| ready_worker(url, MODEL)).collect();
    let ids = vec![id_k; REGS];
    let l_dup: Arc<[Arc<dyn Worker>]> = Arc::from(fresh.clone());
    let probes = provenance_probes(|| {
        admitted.staffed(
            &lim,
            0,
            (&l_dup, &ids, None),
            None,
            &clock,
            t0 + Duration::from_secs(1),
        );
    });
    assert!(
        admitted.kept.lock().workers[&(id_k, 0)].holds(&fresh[REGS - 1]),
        "last fresh registration must win"
    );
    assert!(
        probes <= 4 * REGS,
        "repeated-key direct join over {REGS} live registrations must stay linear (<={}), got {probes} probes",
        4 * REGS
    );

    // Repeating with the currently bound registration last must not rebind or lose bookings.
    let since = admitted.member_of(&lim, 0, (id_k, 0)).expect("bound");
    let part = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let picked = Target {
        id: id_k,
        ..Target::default()
    };
    assert!(admitted.record(BookedKey::Seed(1), &lim, part, FIRST, &picked));
    let other = ready_worker(url, MODEL);
    let l_same_last: Arc<[Arc<dyn Worker>]> = Arc::from([other, Arc::clone(&fresh[REGS - 1])]);
    admitted.staffed(
        &lim,
        0,
        (&l_same_last, &[id_k, id_k], None),
        None,
        &clock,
        t0 + Duration::from_secs(2),
    );
    let after = admitted.member_of(&lim, 0, (id_k, 0)).expect("still bound");
    assert!(Arc::ptr_eq(&after, &since));
    assert_eq!(after.load.on.read().0, 1);

    assert_kept_invariants(&admitted);
    drop((l_same_last, l_dup, lists));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn refresh_does_not_clone_pre_read_signals_for_due_workers() {
    const FLEET: usize = 16;
    const SIGNAL_AGE: Duration = Duration::from_secs(2);

    let registry = Arc::new(WorkerRegistry::new());
    let mut fleet = Vec::with_capacity(FLEET);
    for at in 0..FLEET {
        let worker = ready_worker(&format!("http://pre-read-fleet-{at}:8000"), MODEL);
        assert!(registry.register(Arc::clone(&worker)).is_some());
        fleet.push(worker);
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let brief_col = SignalColumn::new("brief", "tokens", 0, Some(2_000));
    let held_col = SignalColumn::new("held", "tokens", 1, u32::try_from(MAX_AGE.as_millis()).ok());
    let mut admitted = Admitted::new(1);
    admitted.name_signals(&[brief_col.clone(), held_col.clone()]);
    let signal_rule = LoadLimitRule {
        signals: [(brief_col, 1.0)].into_iter().collect(),
        ..load_limit(&[], 10.0, None)
    };
    let queued_rule = LoadLimitRule {
        signals: [(held_col, 1.0)].into_iter().collect(),
        ..load_limit(&[(QUEUED, 1.0)], 10.0, None)
    };
    admitted.admit(
        "mixed",
        (i32::MIN, -1),
        vec![queued_rule, signal_rule],
        COUNT_ONLY,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("mixed");
    let list: Arc<[Arc<dyn Worker>]> = fleet.clone().into();
    let ids: Vec<_> = list.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    for worker in &fleet {
        monitor.apply_pushed_load(worker, 0, &SignalSample(1, 2.0), t0);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();
    admitted.staffed(&lim, 0, (&list, &ids, None), Some(&s0), &clock, t0);
    assert_eq!(admitted.reported(&s0, &clock, t0), 0);

    let t1 = t0 + SIGNAL_AGE + Duration::from_millis(1);
    let refresh_clones = pre_read_clones(|| {
        admitted.refresh(&clock, t1);
    });
    assert_eq!(
        refresh_clones, 0,
        "Update::Refresh supplies no snapshots and must not clone SignalCells for {FLEET} due workers"
    );

    // An actual new report for one due worker still captures PreRead once.
    let t2 = t0 + MAX_AGE + Duration::from_millis(1);
    monitor.apply_pushed_load(&fleet[0], 0, &SignalSample(1, 2.0), t2);
    monitor.flush_pushed_for_test();
    let s1 = monitor.load_snapshot();
    let pub_clones = pre_read_clones(|| {
        assert_eq!(admitted.reported(&s1, &clock, t2), 0);
    });
    assert_eq!(
        pub_clones, 1,
        "only the due worker whose report is replaced should clone PreRead cells"
    );
    assert_kept_invariants(&admitted);
    drop(list);
}

#[test]
fn replacing_unlisted_idle_worker_without_waiters_does_not_wake() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let enforce = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "idle-replace",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally),
        )],
        enforce,
        [0],
    );
    let lim = admitted.load_limits(0, MODEL).expect("idle-replace");
    let (clock, t0) = (DecisionClock::new(), Instant::now());

    let url = "http://idle-replace-0:8000";
    let w1 = ready_worker(url, MODEL);
    let id = worker_id(&*w1);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
    assert!(!admitted.staffed(&lim, 0, (&list1, &[id], None), None, &clock, t0));
    assert_eq!(
        admitted
            .member_of(&lim, 0, (id, 0))
            .expect("w1")
            .load
            .over
            .load(SeqCst),
        0
    );

    // Drop list1 so w1 is unlisted, then replace idle w1 with idle w2 with no waiters.
    drop(list1);
    let w2 = ready_worker(url, MODEL);
    let list2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2)]);
    let woke_idle = admitted.staffed(
        &lim,
        0,
        (&list2, &[id], None),
        None,
        &clock,
        t0 + Duration::from_secs(1),
    );
    assert!(
        !woke_idle,
        "replacing an unlisted idle worker without waiters must not trigger a global wake"
    );

    // Converse: replacing an unlisted overloaded worker still reports reopening.
    let part = Part {
        tokens: 1,
        uncached: 0,
        output: 0,
    };
    let picked = Target {
        id,
        ..Target::default()
    };
    assert!(admitted.record(BookedKey::Seed(1), &lim, part, FIRST, &picked));
    assert_ne!(
        admitted
            .member_of(&lim, 0, (id, 0))
            .expect("w2")
            .load
            .over
            .load(SeqCst)
            & OVER_MASK,
        0
    );
    drop(list2);
    let w3 = ready_worker(url, MODEL);
    let list3: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w3)]);
    let woke_over = admitted.staffed(
        &lim,
        0,
        (&list3, &[id], None),
        None,
        &clock,
        t0 + Duration::from_secs(2),
    );
    assert!(
        woke_over,
        "replacing an unlisted overloaded worker must still report reopening"
    );

    // Sweep path: replacing an unlisted idle worker with a surviving idle registration does not wake.
    let w4 = ready_worker(url, MODEL);
    let list4: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w4)]);
    assert!(!admitted.staffed(
        &lim,
        0,
        (&list4, &[id], None),
        None,
        &clock,
        t0 + Duration::from_secs(3),
    ));
    drop(list4);
    let (deferred, faults) = admitted.swept(&clock, t0 + Duration::from_secs(4));
    assert_eq!(faults, 0);
    assert!(
        !deferred.reopened,
        "sweeping an unlisted idle worker back onto a surviving idle registration must not wake"
    );
    drop(deferred);
    assert_kept_invariants(&admitted);
    drop(list3);
}
