//! The address index (`Kept::by_url`) kept in lockstep with `Kept::workers` by each binding's
//! filed address, without asking held or outgoing workers their URL.

use std::{
    cell::Cell,
    io::Write as _,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{
            AtomicBool, AtomicUsize,
            Ordering::{Relaxed, SeqCst},
        },
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::{RequestCompletionSink, Worker},
    load::state::{one_rank_load_reqs_only, LoadCursor, LoadSnapshot},
    test_support::{
        counting_url_reads, ready_worker, without_runtime_state, WorkerMonitor, WorkerRegistry,
    },
    worker::WorkerStatus,
};

use super::{
    load_limit, look, queued_and_sent, worker_id, Admitted, DecisionClock, DispatchCredit,
    IncrementalSink, Key, LoadLimits, Part, QueuedSample, Role, SentSettings, Target, WorkerId,
    WorkerVerdict, COUNT_ONLY, FIRST, MODEL, QUEUED,
};
use crate::{
    engine::framework::admission::{over_bit, DeferredDrops, UNCOUNTED, UNREPORTED},
    stages::cost_terms::CostTerm,
};

/// Every bound key is filed once under its registration's address, no other key is filed, and no
/// bucket is empty.
pub(super) fn index_matches_bindings(admitted: &Admitted) -> bool {
    let kept = admitted.kept.lock();
    let mut indexed = 0usize;
    for (url, keys) in &kept.by_url {
        if keys.is_empty() {
            return false;
        }
        for key in keys {
            if kept
                .workers
                .get(key)
                .is_none_or(|h| h.filed != *url || h.worker.url() != &**url)
            {
                return false;
            }
            indexed += 1;
        }
    }
    indexed == kept.workers.len()
}

struct Fixture {
    admitted: Admitted,
    plain: Arc<LoadLimits>,
    other: Arc<LoadLimits>,
    clock: DecisionClock,
    now: Instant,
}

impl Fixture {
    fn new() -> Self {
        let mut admitted = Admitted::new(2);
        for (at, name) in ["plain", "other"].into_iter().enumerate() {
            let rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
            admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [at]);
        }
        let plain = admitted.load_limits(0, MODEL).expect("plain admission");
        let other = admitted.load_limits(1, "model-b").expect("other admission");
        Self {
            admitted,
            plain,
            other,
            clock: DecisionClock::new(),
            now: Instant::now(),
        }
    }

    fn staffed(
        &self,
        limits: &Arc<LoadLimits>,
        id: WorkerId,
        worker: &Arc<dyn Worker>,
    ) -> Arc<[Arc<dyn Worker>]> {
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(worker)]);
        self.admitted
            .staffed(limits, 0, (&list, &[id], None), None, &self.clock, self.now);
        list
    }

    fn empty_join(&self) {
        let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
        self.admitted.staffed(
            &self.other,
            0,
            (&empty, &[], None),
            None,
            &self.clock,
            self.now,
        );
    }
}

#[derive(Debug)]
struct DropsLoudly {
    url: String,
    armed: Arc<AtomicBool>,
    fired: Arc<AtomicBool>,
}

impl RequestCompletionSink for DropsLoudly {
    fn request_completed(&self, _worker: &dyn Worker) {}
}

impl Drop for DropsLoudly {
    fn drop(&mut self) {
        if self.armed.load(SeqCst) {
            self.fired.store(true, SeqCst);
            panic!("{}", self.url);
        }
    }
}

/// The panic's words are the worker's URL.
fn arm_drop_panic(worker: &Arc<dyn Worker>) -> (Arc<AtomicBool>, Arc<AtomicBool>) {
    let armed = Arc::new(AtomicBool::new(false));
    let fired = Arc::new(AtomicBool::new(false));
    let sink: Arc<dyn RequestCompletionSink> = Arc::new(DropsLoudly {
        url: worker.url().to_owned(),
        armed: Arc::clone(&armed),
        fired: Arc::clone(&fired),
    });
    worker.set_completion_sink(Some(sink));
    (armed, fired)
}

#[test]
fn a_sweep_asks_no_held_worker_its_url() {
    let f = Fixture::new();
    let reads = Arc::new(AtomicUsize::new(0));
    let worker = counting_url_reads(
        ready_worker("http://worker-swept:8000", MODEL),
        Arc::clone(&reads),
    );
    let _list = f.staffed(&f.plain, worker_id(&*worker), &worker);
    let asked = reads.load(Relaxed);

    f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(
        reads.load(Relaxed) - asked,
        0,
        "a sweep must ask no held worker its URL: the index holds it"
    );
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn a_rebind_asks_the_outgoing_registration_nothing() {
    let url = "http://worker-outgoing:8000";
    for via_sweep in [false, true] {
        for left in [url, "http://worker-outgoing-elsewhere:8000"] {
            let f = Fixture::new();
            let standing = ready_worker(url, MODEL);
            let id = worker_id(&*standing);
            let reads = Arc::new(AtomicUsize::new(0));
            let outgoing = counting_url_reads(ready_worker(left, MODEL), Arc::clone(&reads));

            let _keep = if via_sweep {
                let keep = f.staffed(&f.plain, id, &standing);
                drop(f.staffed(&f.plain, id, &outgoing));
                let asked = reads.load(Relaxed);
                f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
                assert_eq!(
                    reads.load(Relaxed) - asked,
                    0,
                    "sweep {left}: a replaced registration must not be asked its URL"
                );
                keep
            } else {
                let _old = f.staffed(&f.plain, id, &outgoing);
                let asked = reads.load(Relaxed);
                let keep = f.staffed(&f.plain, id, &standing);
                assert_eq!(
                    reads.load(Relaxed) - asked,
                    0,
                    "join {left}: a replaced registration must not be asked its URL"
                );
                keep
            };

            let kept = f.admitted.kept.lock();
            let held = kept.workers.get(&(id, 0)).expect("held survives");
            assert!(held.holds(&standing));
            let indexed: Vec<&str> = kept.by_url.keys().map(|u| &**u).collect();
            assert_eq!(indexed, [url]);
            drop(kept);
            assert!(index_matches_bindings(&f.admitted));
        }
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_key_that_returns_at_another_address_leaves_no_entry_at_the_old_one() {
    const MOVES: usize = 3;
    let registry = Arc::new(WorkerRegistry::new());
    let reads = Arc::new(AtomicUsize::new(0));
    let workers: Vec<Arc<dyn Worker>> = (0..=MOVES)
        .map(|at| {
            let worker = counting_url_reads(
                ready_worker(&format!("http://moves-{at}:8000"), MODEL),
                Arc::clone(&reads),
            );
            assert!(registry.register(Arc::clone(&worker)).is_some());
            worker
        })
        .collect();
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let f = Fixture::new();
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), f.now);
    }
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    // One program-stated id moves across four addresses without a sweep between.
    let ids = [worker_id(&*workers[0])];
    let mut list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    f.admitted
        .staffed(&f.plain, 0, (&list, &ids, None), Some(&s0), &f.clock, f.now);
    for worker in &workers[1..] {
        drop(list);
        f.empty_join();
        list = Arc::from([Arc::clone(worker)]);
        f.admitted
            .staffed(&f.plain, 0, (&list, &ids, None), Some(&s0), &f.clock, f.now);
    }
    f.admitted.reported(&s0, &f.clock, f.now);

    let mut seen = Vec::new();
    for round in 1..=2 {
        let at = f.now + Duration::from_millis(10 * round);
        for worker in &workers[..MOVES] {
            monitor.apply_pushed_load(worker, 0, &QueuedSample(2), at);
        }
        monitor.flush_pushed_for_test();
        reads.store(0, Relaxed);
        f.admitted.reported(&monitor.load_snapshot(), &f.clock, at);
        seen.push((f.admitted.kept.lock().by_url.len(), reads.load(Relaxed)));
        f.admitted.swept(&f.clock, at);
    }
    assert_eq!(
        seen,
        [(1, 0), (1, 0)],
        "(index entries, worker reads on old-address publications), before and after a sweep"
    );

    let at = f.now + Duration::from_millis(30);
    monitor.apply_pushed_load(&workers[MOVES], 0, &QueuedSample(6), at);
    monitor.flush_pushed_for_test();
    f.admitted.reported(&monitor.load_snapshot(), &f.clock, at);
    assert_eq!(
        f.admitted
            .verdicts(&f.plain, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true),
        "publication for the current address must reach the bound key"
    );
    assert!(index_matches_bindings(&f.admitted));

    drop(list);
    f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    let kept = f.admitted.kept.lock();
    assert!(kept.workers.is_empty() && kept.by_url.is_empty());
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_join_that_moves_every_key_updates_only_moved_keys_and_routes_publications() {
    const COUNT: usize = 32;
    let registry = Arc::new(WorkerRegistry::new());
    let outgoing_reads = Arc::new(AtomicUsize::new(0));
    let bystander_reads = Arc::new(AtomicUsize::new(0));
    let incoming_reads = Arc::new(AtomicUsize::new(0));

    let ids: Vec<WorkerId> = (0..COUNT).map(|at| WorkerId(at as u64 + 1)).collect();
    let old_workers: Arc<[Arc<dyn Worker>]> = (0..COUNT)
        .map(|at| {
            let w = counting_url_reads(
                ready_worker(&format!("http://move-old-{at}:8000"), MODEL),
                Arc::clone(&outgoing_reads),
            );
            assert!(registry.register(Arc::clone(&w)).is_some());
            w
        })
        .collect();
    let new_workers: Arc<[Arc<dyn Worker>]> = (0..COUNT)
        .map(|at| {
            let w = counting_url_reads(
                ready_worker(&format!("http://move-new-{at}:8000"), MODEL),
                Arc::clone(&incoming_reads),
            );
            assert!(registry.register(Arc::clone(&w)).is_some());
            w
        })
        .collect();
    // Neighbor shares old_workers[0]'s object and address under its own key; bystander sits elsewhere.
    let neighbor_id = WorkerId(1000);
    let neighbor = Arc::clone(&old_workers[0]);
    let bystander_id = WorkerId(1001);
    let bystander = counting_url_reads(
        ready_worker("http://move-stay:8000", MODEL),
        Arc::clone(&bystander_reads),
    );
    assert!(registry.register(Arc::clone(&bystander)).is_some());

    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let f = Fixture::new();
    for worker in old_workers.iter().chain(new_workers.iter()) {
        monitor.apply_pushed_load(worker, 0, &QueuedSample(1), f.now);
    }
    monitor.apply_pushed_load(&bystander, 0, &QueuedSample(1), f.now);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    f.admitted.staffed(
        &f.plain,
        0,
        (&old_workers, &ids, None),
        None,
        &f.clock,
        f.now,
    );
    let _neighbor_list = f.staffed(&f.other, neighbor_id, &neighbor);
    let _bystander_list = f.staffed(&f.other, bystander_id, &bystander);

    outgoing_reads.store(0, Relaxed);
    bystander_reads.store(0, Relaxed);
    incoming_reads.store(0, Relaxed);
    f.admitted.staffed(
        &f.plain,
        0,
        (&new_workers, &ids, None),
        None,
        &f.clock,
        f.now,
    );

    assert_eq!(
        outgoing_reads.load(Relaxed),
        0,
        "moving keys must not read outgoing workers' URLs"
    );
    assert_eq!(
        bystander_reads.load(Relaxed),
        0,
        "moving keys must not read unrelated workers' URLs"
    );
    assert_eq!(
        incoming_reads.load(Relaxed),
        COUNT,
        "each moved key reads its incoming worker's URL once"
    );

    {
        let kept = f.admitted.kept.lock();
        let bucket = |url: &str| {
            kept.by_url
                .get(url)
                .map(|keys| Vec::from_iter(keys.iter().copied()))
        };
        assert_eq!(
            bucket("http://move-old-0:8000"),
            Some(vec![(neighbor_id, 0)])
        );
        for at in 1..COUNT {
            assert_eq!(bucket(&format!("http://move-old-{at}:8000")), None);
        }
        for (at, &id) in ids.iter().enumerate() {
            assert_eq!(
                bucket(&format!("http://move-new-{at}:8000")),
                Some(vec![(id, 0)])
            );
        }
        assert_eq!(
            bucket("http://move-stay:8000"),
            Some(vec![(bystander_id, 0)])
        );
    }
    assert!(index_matches_bindings(&f.admitted));

    // Seed baseline reports so incremental publications route solely through `by_url`.
    f.admitted.reported(&s0, &f.clock, f.now);
    let t1 = f.now + Duration::from_millis(10);
    monitor.apply_pushed_load(&old_workers[0], 0, &QueuedSample(6), t1);
    monitor.apply_pushed_load(&old_workers[1], 0, &QueuedSample(6), t1);
    monitor.flush_pushed_for_test();
    outgoing_reads.store(0, Relaxed);
    incoming_reads.store(0, Relaxed);
    bystander_reads.store(0, Relaxed);
    f.admitted.reported(&monitor.load_snapshot(), &f.clock, t1);
    assert_eq!(
        (
            outgoing_reads.load(Relaxed),
            incoming_reads.load(Relaxed),
            bystander_reads.load(Relaxed),
        ),
        (1, 0, 0),
        "only the surviving neighbor at old-0 reads the snapshot; old-1, moved keys, and bystander are skipped"
    );
    assert_eq!(
        f.admitted
            .verdicts(&f.other, Some(-100))
            .overloaded(Role::Single, (neighbor_id, 0)),
        Some(true)
    );
    assert_eq!(
        f.admitted
            .verdicts(&f.plain, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(false)
    );
    assert_eq!(
        f.admitted
            .verdicts(&f.plain, Some(-100))
            .overloaded(Role::Single, (ids[1], 0)),
        Some(false)
    );

    let t2 = f.now + Duration::from_millis(20);
    monitor.apply_pushed_load(&new_workers[0], 0, &QueuedSample(6), t2);
    monitor.flush_pushed_for_test();
    outgoing_reads.store(0, Relaxed);
    incoming_reads.store(0, Relaxed);
    bystander_reads.store(0, Relaxed);
    f.admitted.reported(&monitor.load_snapshot(), &f.clock, t2);
    assert_eq!(
        (
            outgoing_reads.load(Relaxed),
            incoming_reads.load(Relaxed),
            bystander_reads.load(Relaxed),
        ),
        (0, 1, 0),
        "only moved key 0 at new-0 reads the snapshot"
    );
    assert_eq!(
        f.admitted
            .verdicts(&f.plain, Some(-100))
            .overloaded(Role::Single, (ids[0], 0)),
        Some(true)
    );
}

#[test]
fn a_drop_panic_in_a_retirement_leaves_the_index_matching_bindings() {
    for via_sweep in [false, true] {
        for with_neighbor in [false, true] {
            let f = Fixture::new();
            let shared_url = "http://retire-drop:8000";
            let retiring = ready_worker(shared_url, MODEL);
            let id = worker_id(&*retiring);
            let (armed, fired) = arm_drop_panic(&retiring);

            let neighbor_id = WorkerId(9001);
            let _neighbor = with_neighbor.then(|| {
                let neighbor = ready_worker(shared_url, MODEL);
                f.staffed(&f.other, neighbor_id, &neighbor)
            });

            drop(f.staffed(&f.plain, id, &retiring));
            drop(retiring);
            armed.store(true, SeqCst);
            let result = catch_unwind(AssertUnwindSafe(|| {
                if via_sweep {
                    f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
                } else {
                    f.empty_join();
                }
            }));
            armed.store(false, SeqCst);

            assert!(fired.load(SeqCst), "the retiring worker's drop must run");
            assert!(result.is_err(), "the drop panic reaches the caller");
            assert!(
                index_matches_bindings(&f.admitted),
                "via_sweep={via_sweep} with_neighbor={with_neighbor}: index must match bindings after drop panic"
            );
            let kept = f.admitted.kept.lock();
            assert!(!kept.workers.contains_key(&(id, 0)));
            if with_neighbor {
                let keys = kept.by_url.get(shared_url).expect("neighbor bucket stays");
                assert_eq!(Vec::from_iter(keys.iter().copied()), vec![(neighbor_id, 0)]);
            } else {
                assert!(!kept.by_url.contains_key(shared_url));
            }
        }
    }
}

#[test]
fn a_drop_panic_in_a_move_leaves_the_key_filed_where_it_is_bound() {
    let old_url = "http://drop-move-a:8000";
    let new_url = "http://drop-move-b:8000";
    for via_sweep in [false, true] {
        let f = Fixture::new();
        let incoming = ready_worker(new_url, MODEL);
        let outgoing = ready_worker(old_url, MODEL);
        let id = worker_id(&*outgoing);
        let (armed, fired) = arm_drop_panic(&outgoing);

        let neighbor_id = WorkerId(9002);
        let neighbor = ready_worker(old_url, MODEL);
        let _neighbor = f.staffed(&f.other, neighbor_id, &neighbor);

        let _standing = if via_sweep {
            let standing = f.staffed(&f.plain, id, &incoming);
            drop(f.staffed(&f.plain, id, &outgoing));
            drop(outgoing);
            armed.store(true, SeqCst);
            let result = catch_unwind(AssertUnwindSafe(|| {
                f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
            }));
            armed.store(false, SeqCst);
            assert!(result.is_err());
            standing
        } else {
            drop(f.staffed(&f.plain, id, &outgoing));
            drop(outgoing);
            armed.store(true, SeqCst);
            let result = catch_unwind(AssertUnwindSafe(|| {
                let _ = f.staffed(&f.plain, id, &incoming);
            }));
            armed.store(false, SeqCst);
            assert!(result.is_err());
            Arc::from([Arc::clone(&incoming)])
        };

        assert!(fired.load(SeqCst), "the outgoing worker's drop must run");
        let kept = f.admitted.kept.lock();
        let held = kept.workers.get(&(id, 0)).expect("held survives");
        assert!(held.holds(&incoming));
        assert_eq!(
            kept.by_url
                .get(old_url)
                .map(|keys| Vec::from_iter(keys.iter().copied())),
            Some(vec![(neighbor_id, 0)])
        );
        assert_eq!(
            kept.by_url
                .get(new_url)
                .map(|keys| Vec::from_iter(keys.iter().copied())),
            Some(vec![(id, 0)])
        );
        drop(kept);
        assert!(index_matches_bindings(&f.admitted));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_drop_panic_in_a_rebind_still_resets_the_cursor_and_restates() {
    let registry = Arc::new(WorkerRegistry::new());
    let incoming = ready_worker("http://drop-recover-b:8000", MODEL);
    let outgoing = ready_worker("http://drop-recover-a:8000", MODEL);
    let unrelated = ready_worker("http://drop-recover-other:8000", MODEL);
    assert!(registry.register(Arc::clone(&incoming)).is_some());
    assert!(registry.register(Arc::clone(&unrelated)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let f = Fixture::new();
    monitor.apply_pushed_load(&incoming, 0, &QueuedSample(6), f.now);
    monitor.apply_pushed_load(&unrelated, 0, &QueuedSample(1), f.now);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let id = worker_id(&*outgoing);
    let key = (id, 0);
    let (armed, fired) = arm_drop_panic(&outgoing);
    let _unrelated = f.staffed(&f.other, worker_id(&*unrelated), &unrelated);
    let _standing = f.staffed(&f.plain, id, &incoming);
    let outgoing_list = f.staffed(&f.plain, id, &outgoing);
    f.admitted.reported(&s0, &f.clock, f.now);
    assert_ne!(f.admitted.kept.lock().last_cursor, LoadCursor::default());

    drop(outgoing_list);
    assert_eq!(
        Arc::strong_count(&outgoing),
        2,
        "only Held and local remain"
    );
    drop(outgoing);
    armed.store(true, SeqCst);
    let t_sweep = f.now + Duration::from_secs(1);
    let result = catch_unwind(AssertUnwindSafe(|| {
        f.admitted.swept(&f.clock, t_sweep);
    }));
    armed.store(false, SeqCst);
    assert!(fired.load(SeqCst) && result.is_err());

    {
        let kept = f.admitted.kept.lock();
        assert_eq!(
            kept.last_cursor,
            LoadCursor::default(),
            "sweep rebind must reset the cursor before dropping the outgoing worker"
        );
        let restates = kept.workers.get(&key).expect("held survives").of[0]
            .since
            .load
            .restating
            .load(Relaxed);
        assert!(
            restates > 0,
            "sweep must restate the replacement before dropping the outgoing worker"
        );
    }

    // An unrelated incremental publication must scan and recover incoming's existing report.
    let t1 = t_sweep + Duration::from_millis(10);
    monitor.apply_pushed_load(&unrelated, 0, &QueuedSample(2), t1);
    monitor.flush_pushed_for_test();
    f.admitted.reported(&monitor.load_snapshot(), &f.clock, t1);
    {
        let kept = f.admitted.kept.lock();
        let held = kept.workers.get(&key).expect("held survives");
        assert!(
            held.report.is_some(),
            "unrelated publication must recover the restored worker's existing report"
        );
        let word = held.of[0].since.load.over.load(SeqCst);
        assert_eq!(
            word & (UNCOUNTED | UNREPORTED),
            0,
            "recovered report must clear uncounted/unreported marks"
        );
        assert_ne!(
            word & over_bit(0, 0),
            0,
            "recovered report must mark the worker overloaded"
        );
    }
    assert_eq!(
        f.admitted
            .verdicts(&f.plain, Some(-100))
            .overloaded(Role::Single, key),
        Some(true),
        "senders were published before the drop panic, so verdict reflects the recovered report immediately"
    );

    // Join-rebind drop panic: the join pass commits restates and senders before dropping outgoing.
    let f2 = Fixture::new();
    let incoming2 = ready_worker("http://drop-refresh-b:8000", MODEL);
    let outgoing2 = ready_worker("http://drop-refresh-a:8000", MODEL);
    let id2 = worker_id(&*outgoing2);
    let key2 = (id2, 0);
    let (armed2, fired2) = arm_drop_panic(&outgoing2);
    drop(f2.staffed(&f2.plain, id2, &outgoing2));
    drop(outgoing2);
    armed2.store(true, SeqCst);
    let result2 = catch_unwind(AssertUnwindSafe(|| {
        let _ = f2.staffed(&f2.plain, id2, &incoming2);
    }));
    armed2.store(false, SeqCst);
    assert!(fired2.load(SeqCst) && result2.is_err());

    let restates = f2
        .admitted
        .kept
        .lock()
        .workers
        .get(&key2)
        .expect("held survives")
        .of[0]
        .since
        .load
        .restating
        .load(Relaxed);
    assert!(
        restates > 0,
        "join pass must restate the rebound binding before dropping the outgoing worker"
    );
    assert_eq!(
        f2.admitted
            .verdicts(&f2.plain, Some(-100))
            .overloaded(Role::Single, key2),
        Some(false),
        "join pass must publish senders before dropping the outgoing worker"
    );
}

#[test]
fn a_drop_panic_in_a_rebind_publishes_senders_before_dropping_outgoing() {
    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    admitted.admit("limited", (i32::MIN, -1), vec![rule], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("limited admission");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let incoming = ready_worker("http://drop-senders-b:8000", MODEL);
    let outgoing = ready_worker("http://drop-senders-a:8000", MODEL);
    outgoing.set_status(WorkerStatus::NotReady);
    let id = worker_id(&*outgoing);
    let (armed, fired) = arm_drop_panic(&outgoing);

    let _standing: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&incoming)]);
    admitted.staffed(&limits, 0, (&_standing, &[id], None), None, &clock, now);
    assert!(limits.open(), "ready incoming worker opens the gate");

    let outgoing_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&outgoing)]);
    admitted.staffed(&limits, 0, (&outgoing_list, &[id], None), None, &clock, now);
    assert!(!limits.open(), "not-ready outgoing worker closes the gate");

    drop(outgoing_list);
    assert_eq!(Arc::strong_count(&outgoing), 2);
    drop(outgoing);
    armed.store(true, SeqCst);
    let t_sweep = now + Duration::from_secs(1);
    let result = catch_unwind(AssertUnwindSafe(|| {
        admitted.swept(&clock, t_sweep);
    }));
    armed.store(false, SeqCst);
    assert!(fired.load(SeqCst) && result.is_err());

    admitted.refresh(&clock, t_sweep + Duration::from_millis(10));
    assert!(limits.open(), "restored ready replacement reopens the gate");

    admitted.sent(id, 0, Part::default());
    assert!(
        !limits.open(),
        "first send must charge the live replacement in senders and close the gate"
    );
}

#[test]
fn a_normal_rebind_does_not_zero_valid_through_mid_pass() {
    let f: &'static Fixture = Box::leak(Box::new(Fixture::new()));
    let old = ready_worker("http://midpass-a:8000", MODEL);
    let new = ready_worker("http://midpass-b:8000", MODEL);
    let id = worker_id(&*old);
    let _old_list = f.staffed(&f.plain, id, &old);
    assert_ne!(f.admitted.valid_through.load(Relaxed), 0);

    let seen = Rc::new(Cell::new(None));
    let capture = Rc::clone(&seen);
    look::at_the_look(move || capture.set(Some(f.admitted.valid_through.load(Relaxed))));
    let _new_list = f.staffed(&f.plain, id, &new);
    assert!(
        seen.get().is_some_and(|v| v != 0),
        "rebind must not store 0 into valid_through mid-pass: saw {:?}",
        seen.get()
    );
}

#[test]
fn two_drop_panics_in_one_pass_commit_and_unwind_without_aborting() {
    let f = Fixture::new();
    let w1 = ready_worker("http://two-drops-1:8000", MODEL);
    let w2 = ready_worker("http://two-drops-2:8000", MODEL);
    let (id1, id2) = (worker_id(&*w1), worker_id(&*w2));
    let (armed1, fired1) = arm_drop_panic(&w1);
    let (armed2, fired2) = arm_drop_panic(&w2);

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1), Arc::clone(&w2)]);
    f.admitted.staffed(
        &f.plain,
        0,
        (&list, &[id1, id2], None),
        None,
        &f.clock,
        f.now,
    );
    drop(list);
    drop((w1, w2));
    armed1.store(true, SeqCst);
    armed2.store(true, SeqCst);
    let result = catch_unwind(AssertUnwindSafe(|| {
        f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    }));
    armed1.store(false, SeqCst);
    armed2.store(false, SeqCst);

    assert!(result.is_err(), "the first drop panic reaches the caller");
    assert!(fired1.load(SeqCst) && fired2.load(SeqCst), "both drops ran");
    assert!(index_matches_bindings(&f.admitted));
    assert!(f.admitted.kept.lock().workers.is_empty());
}

#[test]
fn a_restate_panic_leaves_the_published_deadline_in_place() {
    use smg_worker::worker::NamedValue;

    let mut admitted = Admitted::new(2);
    let plain_rule = load_limit(&[(QUEUED, 1.0)], 5.0, None);
    let other_rule = super::expiring_queued_rule(&mut admitted, 5.0);
    admitted.admit("plain", (i32::MIN, -1), vec![plain_rule], COUNT_ONLY, [0]);
    admitted.admit("other", (i32::MIN, -1), vec![other_rule], COUNT_ONLY, [1]);
    let f = Fixture {
        plain: admitted.load_limits(0, MODEL).expect("plain admission"),
        other: admitted.load_limits(1, "model-b").expect("other admission"),
        admitted,
        clock: DecisionClock::new(),
        now: Instant::now(),
    };
    let incoming = ready_worker("http://restate-iso-b:8000", MODEL);
    let outgoing = ready_worker("http://restate-iso-a:8000", MODEL);
    outgoing.set_status(WorkerStatus::NotReady);
    let healthy = ready_worker("http://restate-iso-other:8000", "model-b");
    let id = worker_id(&*outgoing);

    let mut report = one_rank_load_reqs_only(1, 0.0, 0.0);
    report.sampled_at = Some(f.now);
    report.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    let loads = LoadSnapshot::from_loads_for_test(vec![(healthy.url().to_owned(), report)]);
    let healthy_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&healthy)]);
    f.admitted.staffed(
        &f.other,
        0,
        (&healthy_list, &[worker_id(&*healthy)], None),
        Some(&loads),
        &f.clock,
        f.now,
    );
    let _standing = f.staffed(&f.plain, id, &incoming);
    drop(f.staffed(&f.plain, id, &outgoing));

    let before = f.admitted.valid_through.load(Relaxed);
    assert!(
        before > 0 && before < u64::MAX,
        "healthy worker report establishes a finite published deadline"
    );

    let t_sweep = f.now + Duration::from_secs(1);
    look::at_the_look(|| panic!("restate read"));
    let swept = catch_unwind(AssertUnwindSafe(|| {
        f.admitted.swept(&f.clock, t_sweep);
    }));
    assert!(swept.is_err());

    // The rebound binding stays due, but the shared deadline stays at the value the last pass
    // published so `refresh()` does not retry before that deadline (`#13473` tracks post-expiry
    // restate isolation).
    assert_eq!(
        f.admitted.valid_through.load(Relaxed),
        before,
        "a restate panic must leave the previously published deadline in place"
    );
    look::at_the_look(|| panic!("repeated restate read"));
    let refreshed = catch_unwind(AssertUnwindSafe(|| {
        f.admitted
            .refresh(&f.clock, t_sweep + Duration::from_millis(10))
    }));
    look::at_the_look(|| {});
    assert_eq!(
        refreshed.ok(),
        Some((false, 0)),
        "refresh must not retry before the published deadline"
    );
}

#[test]
fn a_concurrent_pass_does_not_see_a_discarded_list_as_live_while_deferred_drops_stand() {
    let f = Fixture::new();
    let standing = ready_worker("http://liveness-b:8000", MODEL);
    let outgoing = ready_worker("http://liveness-a:8000", MODEL);
    outgoing.set_status(WorkerStatus::NotReady);
    let id = worker_id(&*outgoing);

    let _standing = f.staffed(&f.plain, id, &standing);
    let outgoing_list = f.staffed(&f.plain, id, &outgoing);

    // Hold the sweep's deferred-drop guard alive across a concurrent pass (as `sweep` does
    // across `tickets.sweep()`).
    let _guard = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    drop(outgoing_list);
    drop(outgoing);

    f.empty_join();
    let kept = f.admitted.kept.lock();
    let held = kept.workers.get(&(id, 0)).expect("held survives");
    assert!(
        held.holds(&standing),
        "a concurrent pass must see the discarded list as dropped and restore the standing worker"
    );
}

#[test]
fn two_panicking_outgoing_workers_from_one_list_do_not_abort() {
    let f = Fixture::new();
    let old1 = ready_worker("http://same-list-old-1:8000", MODEL);
    let old2 = ready_worker("http://same-list-old-2:8000", MODEL);
    let (id1, id2) = (worker_id(&*old1), worker_id(&*old2));
    let (armed1, fired1) = arm_drop_panic(&old1);
    let (armed2, fired2) = arm_drop_panic(&old2);

    let old_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&old1), Arc::clone(&old2)]);
    f.admitted.staffed(
        &f.plain,
        0,
        (&old_list, &[id1, id2], None),
        None,
        &f.clock,
        f.now,
    );
    drop((old1, old2));

    let new1 = ready_worker("http://same-list-new-1:8000", MODEL);
    let new2 = ready_worker("http://same-list-new-2:8000", MODEL);
    let new_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&new1), Arc::clone(&new2)]);

    // Host drops its last reference to `old_list` during the joining pass's restate.
    let drop_during_restate = std::cell::RefCell::new(Some(old_list));
    look::at_the_look(move || {
        drop(drop_during_restate.borrow_mut().take());
    });
    armed1.store(true, SeqCst);
    armed2.store(true, SeqCst);
    let result = catch_unwind(AssertUnwindSafe(|| {
        f.admitted.staffed(
            &f.plain,
            0,
            (&new_list, &[id1, id2], None),
            None,
            &f.clock,
            f.now + Duration::from_secs(1),
        );
    }));
    armed1.store(false, SeqCst);
    armed2.store(false, SeqCst);

    assert!(result.is_err(), "the first drop panic reaches the caller");
    assert!(fired1.load(SeqCst) && fired2.load(SeqCst), "both drops ran");
    assert!(index_matches_bindings(&f.admitted));
    let kept = f.admitted.kept.lock();
    assert!(kept.workers.get(&(id1, 0)).expect("id1").holds(&new1));
    assert!(kept.workers.get(&(id2, 0)).expect("id2").holds(&new2));
}

/// The upkeep joins a list that replaces two workers whose last drops panic. They drop with the
/// drops that the join hands back, neither in the join nor in its pass: one panic reaches the
/// caller, and the process does not abort.
#[test]
fn two_panicking_workers_that_the_upkeep_replaces_drop_behind_its_pass() {
    let f = Fixture::new();
    let old = [1, 2].map(|at| ready_worker(&format!("http://ahead-old-{at}:8000"), MODEL));
    let ids = old.each_ref().map(|worker| worker_id(&**worker));
    let armed = old.each_ref().map(arm_drop_panic);
    let old_list: Arc<[Arc<dyn Worker>]> = Arc::from(old);
    f.admitted
        .staffed(&f.plain, 0, (&old_list, &ids, None), None, &f.clock, f.now);
    drop(old_list);

    let new = [1, 2].map(|at| ready_worker(&format!("http://ahead-new-{at}:8000"), MODEL));
    let new_list: Arc<[Arc<dyn Worker>]> = Arc::from(new.clone());
    let join = [Some((0, (&new_list, None, &ids[..], None, 0)))];
    let fired = || armed.iter().filter(|(_, fired)| fired.load(SeqCst)).count();
    armed
        .iter()
        .for_each(|(armed, _)| armed.store(true, SeqCst));
    let mut drops = DeferredDrops::default();
    f.admitted
        .joined_ahead(&f.plain, &join, (Some(&mut drops), None));
    let swept = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(fired(), 0, "neither drops in the join or in its pass");
    let result = catch_unwind(AssertUnwindSafe(|| drop(drops)));
    armed
        .iter()
        .for_each(|(armed, _)| armed.store(false, SeqCst));
    drop(swept);

    assert!(result.is_err(), "the first drop panic reaches the caller");
    assert_eq!(fired(), 2, "both drops ran");
    let kept = f.admitted.kept.lock();
    assert!(kept
        .workers
        .get(&(ids[0], 0))
        .expect("bound")
        .holds(&new[0]));
}

/// A worker's read failed and left a request's newer report pending. The upkeep joins a new list
/// of that worker with no report of its own, and its pass still reads the pending one.
#[test]
fn a_list_that_the_upkeep_joins_keeps_a_pending_report_for_its_pass() {
    let room = super::room(vec![queued_and_sent(4.0)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let later = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 4)], later), &room.clock, later);
    assert!(!room.load_limits.open(), "the worker is full");
    let pending = room.loads(&[(0, 0)], later + Duration::from_millis(500));
    room.admitted
        .kept
        .lock()
        .retry
        .insert((room.ids[0], 0), Some(pending));

    let list: Arc<[Arc<dyn Worker>]> = room.workers.iter().cloned().collect();
    let join = [Some((0, (&list, None, &room.ids[..], None, 0)))];
    let mut drops = DeferredDrops::default();
    room.admitted
        .joined_ahead(&room.load_limits, &join, (Some(&mut drops), None));
    room.admitted
        .swept(&room.clock, later + Duration::from_secs(1));
    assert!(
        room.load_limits.open(),
        "the pending report opens the load limit"
    );
}

/// A request learns by one read whether a pass has judged a list that the upkeep joined: while any
/// key waits for a pass it runs its own, so it walks no key of its list under the lock.
#[test]
fn a_request_reads_one_word_to_learn_that_its_list_is_judged() {
    let f = Fixture::new();
    let workers = ["judged", "pending"].map(|of| ready_worker(&format!("http://{of}:8000"), MODEL));
    let ids = workers.each_ref().map(|worker| worker_id(&**worker));
    let [mine, theirs] = workers.map(|worker| Arc::<[Arc<dyn Worker>]>::from([worker]));
    let mine = [Some((0, (&mine, None, &ids[..1], None, 0)))];
    let theirs = [Some((0, (&theirs, None, &ids[1..], None, 0)))];
    let asked = || f.admitted.joined_ahead(&f.plain, &mine, (None, None));
    let mut drops = DeferredDrops::default();

    f.admitted
        .joined_ahead(&f.plain, &mine, (Some(&mut drops), None));
    assert_eq!(asked(), 0, "its pass is still to run");
    f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(asked(), 1, "its pass ran");
    f.admitted
        .joined_ahead(&f.plain, &theirs, (Some(&mut drops), None));
    assert_eq!(asked(), 0, "another list's pass is still to run");
}

type RebindStep = Box<dyn FnOnce(&Arc<dyn Worker>)>;
type BetweenPoolsStep = Box<dyn FnOnce(usize)>;

thread_local! {
    static REBIND_STEP: std::cell::RefCell<Option<RebindStep>> = const { std::cell::RefCell::new(None) };
    static BETWEEN_POOLS_STEP: std::cell::RefCell<Option<BetweenPoolsStep>> = const { std::cell::RefCell::new(None) };
}

pub(in crate::engine::framework::admission) fn run_the_rebind_step(worker: &Arc<dyn Worker>) {
    if let Some(step) = REBIND_STEP.with(|slot| slot.borrow_mut().take()) {
        step(worker);
    }
}

pub(crate) fn on_rebind(step: impl FnOnce(&Arc<dyn Worker>) + 'static) {
    REBIND_STEP.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(step));
    });
}

pub(in crate::engine::framework::admission) fn run_the_between_pools_step(pool: usize) {
    if let Some(step) = BETWEEN_POOLS_STEP.with(|slot| slot.borrow_mut().take()) {
        step(pool);
    }
}

pub(crate) fn on_between_pools(step: impl FnOnce(usize) + 'static) {
    BETWEEN_POOLS_STEP.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(step));
    });
}

#[test]
fn failed_rebind_during_sweep_unindexes_departed_unobservable_worker() {
    let mut admitted = Admitted::new(2);
    for (at, name) in ["plain", "other"].into_iter().enumerate() {
        let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
        admitted.admit(name, (i32::MIN, -1), vec![rule], COUNT_ONLY, [at]);
    }
    let plain = admitted.load_limits(0, MODEL).expect("plain admission");
    let other = admitted.load_limits(1, "model-b").expect("other admission");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let url = "http://rebind-panic:8000";
    let w_old = without_runtime_state(ready_worker(url, MODEL));
    let w_new = ready_worker(url, MODEL);
    let id = worker_id(&*w_old);

    let list_b_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_new)]);
    admitted.staffed(&other, 0, (&list_b_new, &[id], None), None, &clock, now);
    let list_a_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_old)]);
    admitted.staffed(&plain, 0, (&list_a_old, &[id], None), None, &clock, now);
    let list_b_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_old)]);
    admitted.staffed(&other, 0, (&list_b_old, &[id], None), None, &clock, now);

    // Drop `plain` and old `other` lists while `w_new` still stands in `other` and `w_old` stays alive.
    drop((list_a_old, list_b_old));
    REBIND_STEP.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(|_| panic_any("simulated rebind metadata panic")));
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.swept(&clock, now + Duration::from_secs(1));
    }));
    assert!(unwound.is_err(), "sweep must unwind on panicking rebind");

    // A subsequent sweep after `other` also clears cannot see the already-drained `plain` member.
    drop(list_b_new);
    admitted.swept(&clock, now + Duration::from_secs(2));

    let reads = Arc::new(AtomicUsize::new(0));
    let reads_cb = Arc::clone(&reads);
    let _hook = super::load_panics::on_worker_load(move |_| {
        reads_cb.fetch_add(1, SeqCst);
    });
    let _ = admitted.recheck_unobservable_in_flight(&plain);
    assert_eq!(
        reads.load(SeqCst),
        0,
        "departed unobservable worker must be unindexed even when rebind_held panics"
    );
    assert!(
        !admitted
            .kept
            .lock()
            .unobservable
            .contains_key(&plain.number()),
        "departed room must not retain stale entries in Kept::unobservable"
    );
    drop(w_old);
}

#[derive(Debug)]
struct CheckUnlocked {
    admitted: &'static Admitted,
    saw_unlocked: Arc<AtomicBool>,
}

impl RequestCompletionSink for CheckUnlocked {
    fn request_completed(&self, _worker: &dyn Worker) {}
}

impl Drop for CheckUnlocked {
    fn drop(&mut self) {
        assert!(
            !self.admitted.kept.is_locked(),
            "worker destructor must run after kept unlocks"
        );
        self.saw_unlocked.store(true, SeqCst);
    }
}

/// Whether `worker` has ended, which must happen with `kept` released.
fn ends_unlocked(worker: &Arc<dyn Worker>, admitted: &'static Admitted) -> Arc<AtomicBool> {
    let saw_unlocked = Arc::new(AtomicBool::new(false));
    worker.set_completion_sink(Some(Arc::new(CheckUnlocked {
        admitted,
        saw_unlocked: Arc::clone(&saw_unlocked),
    })));
    saw_unlocked
}

#[test]
fn deferred_worker_drops_run_after_kept_unlocks() {
    let f: &'static Fixture = Box::leak(Box::new(Fixture::new()));
    let incoming = ready_worker("http://unlocked-b:8000", MODEL);
    let outgoing = ready_worker("http://unlocked-a:8000", MODEL);
    let id = worker_id(&*outgoing);
    let saw_worker = ends_unlocked(&outgoing, &f.admitted);
    let _standing = f.staffed(&f.plain, id, &incoming);
    drop(f.staffed(&f.plain, id, &outgoing));
    drop(outgoing);
    f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert!(saw_worker.load(SeqCst));
}

/// A pass during which the host lets a list go: `uncounted`, outside the list's cut, ends with it.
fn passes_over_a_dropped_list(
    f: &Fixture,
    uncounted: Arc<dyn Worker>,
    by_sweep: bool,
    behind_the_drop: impl FnOnce() + 'static,
    deferred: &mut DeferredDrops,
) {
    let counted = ready_worker("http://cut-in:8000", MODEL);
    let ids = [worker_id(&*counted), worker_id(&*uncounted)];
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([counted, uncounted]);
    let cut = (&list, &ids[..], Some(&[0][..]));
    f.admitted.staffed(&f.plain, 0, cut, None, &f.clock, f.now);

    // The next pass finds this registration's list gone and takes the counted worker from `list`.
    let another = ready_worker("http://cut-in:8000", MODEL);
    drop(f.staffed(&f.plain, ids[0], &another));
    on_rebind(move |_| {
        drop(list);
        behind_the_drop();
    });
    if by_sweep {
        *deferred = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1)).0;
    } else {
        let none: Arc<[Arc<dyn Worker>]> = Arc::from([]);
        let at = (&f.clock, f.now);
        f.admitted
            .staffed_into(&f.other, 0, (&none, &[], None), None, at, deferred);
    }
}

#[test]
fn a_worker_outside_the_cut_of_a_list_dropped_during_a_pass_ends_after_kept_unlocks() {
    for (by_sweep, unwinds) in [(false, false), (false, true), (true, false), (true, true)] {
        let f: &'static Fixture = Box::leak(Box::new(Fixture::new()));
        let uncounted = ready_worker("http://cut-out:8000", MODEL);
        let ended = ends_unlocked(&uncounted, &f.admitted);
        let mut deferred = DeferredDrops::default();
        let passed = catch_unwind(AssertUnwindSafe(|| {
            let step = move || assert!(!unwinds, "rebind read");
            passes_over_a_dropped_list(f, uncounted, by_sweep, step, &mut deferred);
        }));
        assert_eq!(passed.is_err(), unwinds);
        assert!(ended.load(SeqCst), "by_sweep={by_sweep} unwinds={unwinds}");
        assert!(!f.admitted.kept.is_locked());
    }
}

#[test]
fn a_drop_panic_in_a_list_of_a_pass_that_panics_does_not_abort() {
    for by_sweep in [false, true] {
        let f = Fixture::new();
        let uncounted = ready_worker("http://cut-out:8000", MODEL);
        let (armed, fired) = arm_drop_panic(&uncounted);
        let mut deferred = DeferredDrops::default();
        let passed = catch_unwind(AssertUnwindSafe(|| {
            let step = move || {
                armed.store(true, SeqCst);
                look::at_the_look(|| panic!("restate read"));
            };
            passes_over_a_dropped_list(&f, uncounted, by_sweep, step, &mut deferred);
        }));
        assert!(fired.load(SeqCst), "by_sweep={by_sweep}");
        let panic = passed.expect_err("the pass's panic reaches the caller");
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"restate read"));
        assert!(!f.admitted.kept.is_locked());
        if !by_sweep {
            assert!(deferred.panic.is_none(), "the list's panic is contained");
        }
    }
}

fn two_drop_panics_in_the_lists_of_a_pass(by_sweep: bool) {
    let f = Fixture::new();
    let uncounted = ["http://cut-out-1:8000", "http://cut-out-2:8000"];
    let [first, second] = uncounted.map(|url| ready_worker(url, MODEL));
    let [(armed1, fired1), (armed2, fired2)] = [&first, &second].map(arm_drop_panic);
    let counted = ready_worker("http://cut-in-2:8000", MODEL);
    let ids = [worker_id(&*counted), worker_id(&*second)];
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([counted, second]);
    let cut = (&list, &ids[..], Some(&[0][..]));
    f.admitted.staffed(&f.other, 0, cut, None, &f.clock, f.now);

    let mut deferred = DeferredDrops::default();
    let passed = catch_unwind(AssertUnwindSafe(|| {
        let step = move || {
            armed1.store(true, SeqCst);
            armed2.store(true, SeqCst);
            look::at_the_look(|| drop(list));
        };
        passes_over_a_dropped_list(&f, first, by_sweep, step, &mut deferred);
    }));
    passed.expect("the pass returns, so its caller can wake the tickets");
    assert!(fired1.load(SeqCst) && fired2.load(SeqCst), "both drops ran");
    assert!(!f.admitted.kept.is_locked());
    let raised = catch_unwind(AssertUnwindSafe(|| drop(deferred)));
    let panic = raised.expect_err("the first drop panic reaches the caller");
    // `f.plain` was made ahead of `f.other`, so its list goes first.
    let said = panic.downcast_ref::<String>().map(String::as_str);
    assert_eq!(said, Some(uncounted[0]));
}

#[test]
fn two_drop_panics_in_the_lists_of_a_join_are_raised_as_one_behind_it() {
    two_drop_panics_in_the_lists_of_a_pass(false);
}

#[test]
fn two_drop_panics_in_the_lists_of_a_sweep_are_raised_as_one_behind_it() {
    two_drop_panics_in_the_lists_of_a_pass(true);
}

#[test]
fn a_wake_that_panics_ahead_of_a_list_panic_does_not_abort() {
    let fired = Arc::new(AtomicBool::new(false));
    let mut drops = DeferredDrops::default();
    drops.reopened = true;
    drops.panic = Some(Box::new(DropsLoudly {
        url: "http://payload:8000".to_owned(),
        armed: Arc::new(AtomicBool::new(true)),
        fired: Arc::clone(&fired),
    }));
    let raised = catch_unwind(AssertUnwindSafe(|| drops.finish(|| panic_any("wake"))));
    let panic = raised.expect_err("the wake's panic reaches the caller");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"wake"));
    assert!(fired.load(SeqCst), "the waiting payload was dropped");
}

#[test]
fn a_waiting_list_panic_alone_reaches_the_caller() {
    let mut drops = DeferredDrops::default();
    drops.panic = Some(Box::new("worker drop"));
    let raised = catch_unwind(AssertUnwindSafe(|| drops.finish(|| {})));
    let panic = raised.expect_err("the waiting panic reaches the caller");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"worker drop"));
}

#[test]
fn a_parked_member_of_another_registration_does_not_return_with_its_list() {
    let f = Fixture::new();
    let first = ready_worker("http://parked-key:8000", MODEL);
    let second = ready_worker("http://parked-key:8000", MODEL);
    let id = worker_id(&*first);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&first)]);
    let publish = || {
        let live = Arc::new(());
        let listed = (&list, Some(&live), &[id][..], None, 0);
        f.admitted
            .staffed_published(&f.plain, 0, listed, None, &f.clock, f.now);
        live
    };
    let member = || {
        let member = f.admitted.member_of(&f.plain, 0, (id, 0));
        member.expect("a load limit counts the worker")
    };
    let live = publish();
    let others = f.staffed(&f.plain, id, &second);
    let of_second = member();
    drop((live, others));
    f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));

    let _live = publish();
    assert!(!Arc::ptr_eq(&member(), &of_second));
    let kept = f.admitted.kept.lock();
    let held = kept.workers.get(&(id, 0)).expect("held");
    assert!(held.holds(&first));
}

#[test]
fn standing_list_dedup_uses_arc_and_cut_identity() {
    let f = Fixture::new();
    let w1 = ready_worker("http://dedup-1:8000", MODEL);
    let w2 = ready_worker("http://dedup-2:8000", MODEL);
    let first_ids = [WorkerId(11), WorkerId(12)];
    let colliding_ids = [WorkerId(11 + (1_u64 << 63)), WorkerId(12 + (1_u64 << 63))];
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([w1, w2]);
    let pub1 = Arc::new(());

    f.admitted.staffed_published(
        &f.plain,
        0,
        (&list, Some(&pub1), &first_ids, Some(&[0, 1]), 1),
        None,
        &f.clock,
        f.now,
    );
    f.admitted.staffed_published(
        &f.plain,
        0,
        (&list, Some(&pub1), &first_ids, Some(&[0, 1]), 1),
        None,
        &f.clock,
        f.now,
    );
    {
        let kept = f.admitted.kept.lock();
        let idx = kept.known_by_number[&f.plain.number()];
        assert_eq!(
            kept.known[idx].lists[0].len(),
            1,
            "same publication and mask must deduplicate without pushing another entry"
        );
    }

    f.admitted.staffed_published(
        &f.plain,
        0,
        (&list, Some(&pub1), &first_ids, Some(&[1]), 2),
        None,
        &f.clock,
        f.now,
    );
    {
        let kept = f.admitted.kept.lock();
        let idx = kept.known_by_number[&f.plain.number()];
        assert_eq!(
            kept.known[idx].lists[0].len(),
            2,
            "distinct mask on the same publication must retain both entries"
        );
    }

    let pub2 = Arc::new(());
    f.admitted.staffed_published(
        &f.plain,
        0,
        (&list, Some(&pub2), &colliding_ids, Some(&[0, 1]), 1),
        None,
        &f.clock,
        f.now,
    );
    {
        let kept = f.admitted.kept.lock();
        let idx = kept.known_by_number[&f.plain.number()];
        assert_eq!(
            kept.known[idx].lists[0].len(),
            3,
            "distinct publication on the same Arc and mask must retain a distinct entry"
        );
        for id in first_ids.into_iter().chain(colliding_ids) {
            assert!(
                kept.workers.contains_key(&(id, 0)),
                "both publications' IDs must stand in kept.workers: missing {id:?}"
            );
        }
    }

    drop(pub2);
    f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    let kept = f.admitted.kept.lock();
    let idx = kept.known_by_number[&f.plain.number()];
    assert_eq!(
        kept.known[idx].lists[0].len(),
        2,
        "dropping pub2 must prune its standing entry on sweep while pub1 still holds list"
    );
    for id in colliding_ids {
        assert!(
            !kept.workers.contains_key(&(id, 0)),
            "dropped publication's worker {id:?} must be retired on sweep"
        );
    }
    for id in first_ids {
        assert!(
            kept.workers.contains_key(&(id, 0)),
            "live publication's worker {id:?} must stay standing on sweep"
        );
    }
    drop(pub1);
}

#[test]
fn reactivated_since_keeps_memberships_nonzero_before_sync_senders() {
    for shared in [true, false] {
        let mut admitted = Admitted::new(2);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule_a = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        let rule_b = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        admitted.admit("batch-a", (i32::MIN, -1), vec![rule_a], COUNT_ONLY, [0]);
        admitted.admit("batch-b", (i32::MIN, -1), vec![rule_b], COUNT_ONLY, [0]);
        let admitted = Arc::new(admitted);
        let limits_a = admitted.load_limits(0, MODEL).expect("batch-a");
        let limits_b = admitted.load_limits(1, MODEL).expect("batch-b");
        let (clock, now) = (DecisionClock::new(), Instant::now());

        let p_id = WorkerId(11);
        let d_id = WorkerId(21);
        let p_list: Arc<[Arc<dyn Worker>]> =
            Arc::from([ready_worker("http://react-p0:8000", MODEL)]);
        let d_list: Arc<[Arc<dyn Worker>]> =
            Arc::from([ready_worker("http://react-d0:8000", MODEL)]);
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
        assert!(admitted.record(Key::Seed(1), &limits_a, part, FIRST, &picked));
        assert_eq!(since_a.load.on.read().0, 1);

        drop(pub_a1);
        admitted.swept(&clock, now + Duration::from_secs(1));
        assert_eq!(since_a.memberships((p_id, 0)), 0);
        if let Some(since_b) = &since_b {
            assert_eq!(since_b.memberships((p_id, 0)), 1);
            assert_eq!(
                admitted
                    .verdicts(&limits_b, Some(-100))
                    .overloaded(Role::Prefill, (p_id, 0)),
                Some(false),
                "admission B must start under its sent.requests limit before A's booking sends"
            );
        }

        let pub_a2 = Arc::new(());
        let d_pub = Arc::new(());
        let admitted_hook = Arc::clone(&admitted);
        let limits_b_hook = Arc::clone(&limits_b);
        let since_a_hook = Arc::clone(&since_a);
        let since_b_hook = since_b.clone();
        let hooked = Arc::new(AtomicBool::new(false));
        let hooked_in = Arc::clone(&hooked);
        let sent_ok = Arc::new(AtomicBool::new(false));
        let sent_ok_in = Arc::clone(&sent_ok);
        let memberships_before_send = Arc::new(AtomicUsize::new(0));
        let memberships_in = Arc::clone(&memberships_before_send);
        let a_on_after_send = Arc::new(AtomicUsize::new(0));
        let a_on_in = Arc::clone(&a_on_after_send);
        let a_sent_after_send = Arc::new(AtomicUsize::new(0));
        let a_sent_in = Arc::clone(&a_sent_after_send);
        let b_on_after_send = Arc::new(AtomicUsize::new(0));
        let b_on_in = Arc::clone(&b_on_after_send);
        let b_sent_after_send = Arc::new(AtomicUsize::new(0));
        let b_sent_in = Arc::clone(&b_sent_after_send);
        let b_overloaded_after_send = Arc::new(AtomicBool::new(false));
        let b_over_in = Arc::clone(&b_overloaded_after_send);
        on_between_pools(move |pool| {
            assert_eq!(pool, 0);
            memberships_in.store(since_a_hook.memberships((p_id, 0)), SeqCst);
            let ok = admitted_hook.sent_booked((0, Key::Seed(1)), FIRST, (p_id, 0), (part, None));
            sent_ok_in.store(ok, SeqCst);
            a_on_in.store(since_a_hook.load.on.read().0.max(0) as usize, SeqCst);
            a_sent_in.store(since_a_hook.load.sent.read().0.max(0) as usize, SeqCst);
            if let Some(since_b) = &since_b_hook {
                b_on_in.store(since_b.load.on.read().0.max(0) as usize, SeqCst);
                b_sent_in.store(since_b.load.sent.read().0.max(0) as usize, SeqCst);
                let over = admitted_hook
                    .verdicts(&limits_b_hook, Some(-100))
                    .overloaded(Role::Prefill, (p_id, 0))
                    == Some(true);
                b_over_in.store(over, SeqCst);
            }
            hooked_in.store(true, SeqCst);
        });

        let mut deferred = DeferredDrops::default();
        let pools = [
            Some((0, (&p_list, Some(&pub_a2), &[p_id][..], None, 0))),
            Some((1, (&d_list, Some(&d_pub), &[d_id][..], None, 0))),
        ];
        let _ = admitted.staffed_into_pools(
            &limits_a,
            &pools,
            None,
            (&clock, now + Duration::from_secs(2), false),
            &mut deferred,
            (|_| true, |_| {}),
        );
        on_between_pools(|_| {});

        assert!(hooked.load(SeqCst), "between-pools hook must run");
        assert!(
            sent_ok.load(SeqCst),
            "Booking::sent must retain dispatched booking on reactivated Since before sync_senders"
        );
        assert_eq!(a_on_after_send.load(SeqCst), 1, "shared={shared}");
        assert_eq!(a_sent_after_send.load(SeqCst), 1, "shared={shared}");
        if let Some(since_b) = &since_b {
            assert_eq!(
                b_on_after_send.load(SeqCst),
                1,
                "live admission B must count A's parked booking dispatch before sync_senders"
            );
            assert_eq!(
                b_sent_after_send.load(SeqCst),
                1,
                "live admission B must record sent.requests for A's parked booking dispatch"
            );
            assert!(
                b_overloaded_after_send.load(SeqCst),
                "live admission B must mark worker overloaded before sync_senders so cached B requests cannot exceed sent.requests"
            );
            assert_eq!(since_a.memberships((p_id, 0)), 2);
            assert_eq!(since_b.memberships((p_id, 0)), 2);
        } else {
            assert_eq!(
                since_a.memberships((p_id, 0)),
                1,
                "sync_senders must restore exact exclusive membership count after reactivation"
            );
        }
        assert!(
            memberships_before_send.load(SeqCst) > 1,
            "reactivate() must store a provisional shared membership count before sync_senders \
             (shared={shared}, got={})",
            memberships_before_send.load(SeqCst)
        );
        drop((pub_a2, pub_b1, d_pub));
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn sweep_rebind_reads_kept_snapshot_for_mixed_load_limit() {
    let registry = Arc::new(WorkerRegistry::new());
    let incoming = ready_worker("http://sweep-mixed-rebind:8000", MODEL);
    let outgoing = ready_worker("http://sweep-mixed-rebind:8000", MODEL);
    assert!(registry.register(Arc::clone(&incoming)).is_some());
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let mut admitted = Admitted::new(1);
    admitted.admit(
        "mixed",
        (i32::MIN, -1),
        vec![queued_and_sent(5.0)],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("mixed admission");
    let clock = DecisionClock::new();
    let now = Instant::now();

    monitor.apply_pushed_load(&incoming, 0, &QueuedSample(6), now);
    monitor.flush_pushed_for_test();
    let s0 = monitor.load_snapshot();

    let id = worker_id(&*incoming);
    assert_eq!(worker_id(&*outgoing), id);
    let key = (id, 0);

    let standing_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&incoming)]);
    let standing_token = Arc::new(());
    admitted.staffed_published(
        &limits,
        0,
        (&standing_list, Some(&standing_token), &[id], None, 0),
        None,
        &clock,
        now,
    );

    let outgoing_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&outgoing)]);
    let outgoing_token = Arc::new(());
    admitted.staffed_published(
        &limits,
        0,
        (&outgoing_list, Some(&outgoing_token), &[id], None, 0),
        None,
        &clock,
        now,
    );

    admitted.reported(&s0, &clock, now);
    assert!(
        admitted.kept.lock().workers[&key].holds(&outgoing),
        "outgoing registration must win before its publication token expires"
    );

    drop(outgoing_token);
    let (_deferred, faults) = admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(faults, 0);
    assert!(
        !limits.open(),
        "sweep rebind must read kept.latest so an overloaded worker stays closed under a mixed limit"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-100))
            .overloaded(Role::Single, key),
        Some(true),
        "sweep rebind must keep the overloaded worker vetoed under a mixed limit"
    );
    {
        let kept = admitted.kept.lock();
        let held = kept.workers.get(&key).expect("held survives");
        assert!(held.holds(&incoming));
        assert!(
            held.report.is_some(),
            "sweep rebind must load the surviving registration's report from kept.latest"
        );
        assert!(
            kept.retry.is_empty(),
            "successful sweep rebind must clear the retry key"
        );
    }
    let mut uses = Vec::new();
    admitted.uses(|u| {
        if u.admission == "mixed" {
            uses.push((u.used, u.ceiling, u.workers));
        }
    });
    assert_eq!(uses, [(6.0, 5.0, 1)]);
    assert!(index_matches_bindings(&admitted));
    drop((outgoing_list, standing_list, standing_token));
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn cost_of_moving_keys_in_one_join() {
    let mut out = std::io::stdout();
    for count in [256_usize, 512, 1024, 2048] {
        let mut took = Vec::new();
        for moves in [false, true] {
            let f = Fixture::new();
            let ids: Vec<WorkerId> = (0..count).map(|at| WorkerId(at as u64 + 1)).collect();
            let list_of = |host: &str| -> Arc<[Arc<dyn Worker>]> {
                (0..count)
                    .map(|at| ready_worker(&format!("http://{host}-{at}:8000"), MODEL))
                    .collect()
            };
            let loads = LoadSnapshot::from_loads_for_test(Default::default());
            let first = list_of("first");
            f.admitted.staffed(
                &f.plain,
                0,
                (&first, &ids, None),
                Some(&loads),
                &f.clock,
                f.now,
            );
            let second = list_of(if moves { "second" } else { "first" });
            let start = Instant::now();
            f.admitted.staffed(
                &f.plain,
                0,
                (&second, &ids, None),
                Some(&loads),
                &f.clock,
                f.now,
            );
            took.push(start.elapsed());
            drop((first, second));
        }
        writeln!(
            out,
            "MOVE-COST | {count} keys | same {:?} | moved {:?} | ratio {:.1}",
            took[0],
            took[1],
            took[1].as_secs_f64() / took[0].as_secs_f64()
        )
        .expect("stdout");
    }
}
