//! Atomic worker-read preparation and restoration isolation for `Held::stand_as`,
//! `Held::join`, `Admitted::staffed_into`, and whole-pass sweeps.

use std::{
    cell::{Cell, RefCell},
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        Arc, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::{RequestCompletionSink, Worker},
    test_support::{ready_worker, without_runtime_state},
};

use super::{
    index::index_matches_bindings, load_limit, measure, worker_id, Admitted, DecisionClock,
    LoadLimitRule, LoadLimits, Role, WorkerId, WorkerVerdict, COUNT_ONLY, MODEL, QUEUED,
};
use crate::{
    engine::framework::admission::{object, DeferredDrops, Held, WorkerLoad},
    stages::cost_terms::CostTerm,
};

type WorkerStep = Rc<dyn Fn(&dyn Worker)>;
type RestoreListStep = Rc<dyn Fn(&Weak<[Arc<dyn Worker>]>)>;

thread_local! {
    static URL_STEP: RefCell<Option<WorkerStep>> = const { RefCell::new(None) };
    static METADATA_STEP: RefCell<Option<WorkerStep>> = const { RefCell::new(None) };
    static RUNTIME_STATE_STEP: RefCell<Option<WorkerStep>> = const { RefCell::new(None) };
    static RESTORE_CANDIDATE_STEP: RefCell<Option<RestoreListStep>> = const { RefCell::new(None) };
    static RESTORE_UPGRADE_STEP: RefCell<Option<RestoreListStep>> = const { RefCell::new(None) };
    static RESTORE_FALLBACK_READS: Cell<usize> = const { Cell::new(0) };
    static RESTORE_MEMBERSHIP_PROBES: Cell<usize> = const { Cell::new(0) };
}

pub(crate) struct WorkerReadHookGuard {
    slot: &'static thread::LocalKey<RefCell<Option<WorkerStep>>>,
}

impl Drop for WorkerReadHookGuard {
    fn drop(&mut self) {
        self.slot.with(|slot| *slot.borrow_mut() = None);
    }
}

struct RestoreListHookGuard {
    slot: &'static thread::LocalKey<RefCell<Option<RestoreListStep>>>,
}

impl Drop for RestoreListHookGuard {
    fn drop(&mut self) {
        self.slot.with(|slot| *slot.borrow_mut() = None);
    }
}

fn on_restore_candidate(step: impl Fn(&Weak<[Arc<dyn Worker>]>) + 'static) -> RestoreListHookGuard {
    RESTORE_CANDIDATE_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    RestoreListHookGuard {
        slot: &RESTORE_CANDIDATE_STEP,
    }
}

fn on_restore_upgrade(step: impl Fn(&Weak<[Arc<dyn Worker>]>) + 'static) -> RestoreListHookGuard {
    RESTORE_UPGRADE_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    RestoreListHookGuard {
        slot: &RESTORE_UPGRADE_STEP,
    }
}

pub(in crate::engine::framework::admission) fn run_restore_candidate_step(
    list: &Weak<[Arc<dyn Worker>]>,
) {
    let step = RESTORE_CANDIDATE_STEP.with(|slot| slot.borrow().clone());
    if let Some(step) = step {
        step(list);
    }
}

pub(in crate::engine::framework::admission) fn run_restore_upgrade_step(
    list: &Weak<[Arc<dyn Worker>]>,
) {
    let step = RESTORE_UPGRADE_STEP.with(|slot| slot.borrow().clone());
    if let Some(step) = step {
        step(list);
    }
}

pub(in crate::engine::framework::admission) fn note_restore_fallback_slot_read() {
    RESTORE_FALLBACK_READS.with(|count| count.set(count.get() + 1));
}

fn take_restore_fallback_slot_reads() -> usize {
    RESTORE_FALLBACK_READS.with(|count| count.replace(0))
}

pub(in crate::engine::framework::admission) fn note_restore_membership_probe() {
    RESTORE_MEMBERSHIP_PROBES.with(|count| count.set(count.get() + 1));
}

fn take_restore_membership_probes() -> usize {
    RESTORE_MEMBERSHIP_PROBES.with(|count| count.replace(0))
}

pub(crate) fn on_worker_runtime_state(step: impl Fn(&dyn Worker) + 'static) -> WorkerReadHookGuard {
    RUNTIME_STATE_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    WorkerReadHookGuard {
        slot: &RUNTIME_STATE_STEP,
    }
}

fn on_worker_url(step: impl Fn(&dyn Worker) + 'static) -> WorkerReadHookGuard {
    URL_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    WorkerReadHookGuard { slot: &URL_STEP }
}

pub(crate) fn on_worker_metadata(step: impl Fn(&dyn Worker) + 'static) -> WorkerReadHookGuard {
    METADATA_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    WorkerReadHookGuard {
        slot: &METADATA_STEP,
    }
}

pub(in crate::engine::framework::admission) fn run_url_step(worker: &dyn Worker) {
    let step = URL_STEP.with(|slot| slot.borrow().clone());
    if let Some(step) = step {
        step(worker);
    }
}

pub(in crate::engine::framework::admission) fn run_metadata_step(worker: &dyn Worker) {
    let step = METADATA_STEP.with(|slot| slot.borrow().clone());
    if let Some(step) = step {
        step(worker);
    }
}

pub(in crate::engine::framework::admission) fn run_runtime_state_step(worker: &dyn Worker) {
    let step = RUNTIME_STATE_STEP.with(|slot| slot.borrow().clone());
    if let Some(step) = step {
        step(worker);
    }
}

#[derive(Clone, Copy, Debug)]
enum ReadKind {
    RuntimeState,
    Url,
    Metadata { on_call: usize },
}

fn matches_target(worker: &dyn Worker, target: usize) -> bool {
    (worker as *const dyn Worker).cast::<()>() as usize == target
}

fn arm_read_panic(
    worker: &Arc<dyn Worker>,
    kind: ReadKind,
    armed: &Arc<AtomicBool>,
) -> WorkerReadHookGuard {
    let target = object(worker) as usize;
    let armed = Arc::clone(armed);
    match kind {
        ReadKind::RuntimeState => on_worker_runtime_state(move |w| {
            if armed.load(SeqCst) && matches_target(w, target) {
                panic_any("injected runtime_state panic");
            }
        }),
        ReadKind::Url => on_worker_url(move |w| {
            if armed.load(SeqCst) && matches_target(w, target) {
                panic_any("injected url panic");
            }
        }),
        ReadKind::Metadata { on_call } => {
            let calls = AtomicUsize::new(0);
            on_worker_metadata(move |w| {
                if armed.load(SeqCst)
                    && matches_target(w, target)
                    && calls.fetch_add(1, SeqCst) + 1 >= on_call
                {
                    panic_any("injected metadata panic");
                }
            })
        }
    }
}

fn in_flight_rule(capacity: f64) -> LoadLimitRule {
    load_limit(&[(CostTerm::InFlight, 1.0)], capacity, None)
}

fn queued_rule(capacity: f64) -> LoadLimitRule {
    load_limit(&[(QUEUED, 1.0)], capacity, None)
}

fn sizing_entries(limits: &LoadLimits, key: (WorkerId, u16)) -> Vec<Arc<WorkerLoad>> {
    limits
        .sizing(0)
        .expect("sized pool")
        .members()
        .iter()
        .filter(|load| (load.worker.0, load.worker.1) == key)
        .cloned()
        .collect()
}

struct PanicFixture {
    admitted: Admitted,
    plain: Arc<LoadLimits>,
    sized_a: Arc<LoadLimits>,
    sized_b: Arc<LoadLimits>,
    clock: DecisionClock,
    now: Instant,
}

impl PanicFixture {
    fn new() -> Self {
        let mut admitted = Admitted::new(3);
        admitted.admit(
            "plain",
            (i32::MIN, -1),
            vec![queued_rule(5.0)],
            COUNT_ONLY,
            [0],
        );
        admitted.admit(
            "sized-a",
            (i32::MIN, -1),
            vec![in_flight_rule(4.0)],
            measure::sizing(COUNT_ONLY),
            [1],
        );
        admitted.admit(
            "sized-b",
            (i32::MIN, -1),
            vec![in_flight_rule(4.0)],
            measure::sizing(COUNT_ONLY),
            [2],
        );
        let plain = admitted.load_limits(0, MODEL).expect("plain");
        let sized_a = admitted.load_limits(1, "model-a2").expect("sized-a");
        let sized_b = admitted.load_limits(2, "model-b").expect("sized-b");
        Self {
            admitted,
            plain,
            sized_a,
            sized_b,
            clock: DecisionClock::new(),
            now: Instant::now(),
        }
    }

    fn staff(
        &self,
        limits: &Arc<LoadLimits>,
        ids: &[WorkerId],
        workers: &[Arc<dyn Worker>],
    ) -> Arc<[Arc<dyn Worker>]> {
        self.staff_pool(limits, 0, ids, workers)
    }

    fn staff_pool(
        &self,
        limits: &Arc<LoadLimits>,
        pool: usize,
        ids: &[WorkerId],
        workers: &[Arc<dyn Worker>],
    ) -> Arc<[Arc<dyn Worker>]> {
        let list: Arc<[Arc<dyn Worker>]> = workers.iter().cloned().collect();
        self.admitted.staffed(
            limits,
            pool,
            (&list, ids, None),
            None,
            &self.clock,
            self.now,
        );
        list
    }
}

#[test]
fn stand_as_runtime_state_panic_keeps_old_registration_and_memberships() {
    let f = PanicFixture::new();
    let old_worker = without_runtime_state(ready_worker("http://stand-old:8000", MODEL));
    let new_worker = ready_worker("http://stand-new:8000", MODEL);
    let id = worker_id(&*old_worker);
    let key = (id, 0);

    let mut held = Held::of(&old_worker);
    held.join(&f.plain, 0, key, None);
    held.join(&f.sized_a, 0, key, None);
    held.join(&f.sized_b, 0, key, None);
    held.set_memberships(3);
    let old_sinces: Vec<_> = held.of.iter().map(|m| Arc::clone(&m.since)).collect();
    assert_eq!(f.sized_a.unobservable_in_flight.load(SeqCst), 1);
    assert_eq!(f.sized_b.unobservable_in_flight.load(SeqCst), 1);

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = arm_read_panic(&new_worker, ReadKind::RuntimeState, &armed);
    let incoming = Held::of(&new_worker);
    let result = catch_unwind(AssertUnwindSafe(|| {
        held.stand_as(incoming, key, None);
    }));
    armed.store(false, SeqCst);

    assert!(result.is_err(), "runtime_state panic must unwind stand_as");
    assert!(
        held.holds(&old_worker),
        "stand_as panic must keep old registration"
    );
    assert_eq!(
        held.of.len(),
        3,
        "stand_as panic must keep all three surviving memberships"
    );
    for (idx, since) in old_sinces.iter().enumerate() {
        assert_eq!(
            since.memberships(key),
            3,
            "membership {idx} must not be retired when stand_as panics"
        );
    }
    let entries_a = sizing_entries(&f.sized_a, key);
    let entries_b = sizing_entries(&f.sized_b, key);
    assert_eq!(
        entries_a.len(),
        1,
        "sized-a must keep exactly one sizing entry"
    );
    assert_eq!(
        entries_b.len(),
        1,
        "sized-b must keep exactly one sizing entry"
    );
    assert!(
        Arc::ptr_eq(&entries_a[0], &old_sinces[1].load),
        "sized-a sizing must still point to old WorkerLoad"
    );
    assert!(
        Arc::ptr_eq(&entries_b[0], &old_sinces[2].load),
        "sized-b sizing must still point to old WorkerLoad"
    );
    assert_eq!(f.sized_a.unobservable_in_flight.load(SeqCst), 1);
    assert_eq!(f.sized_b.unobservable_in_flight.load(SeqCst), 1);
}

#[test]
fn join_runtime_state_panic_leaves_no_orphaned_size_on_or_binding() {
    let f = PanicFixture::new();
    let existing = ready_worker("http://join-existing:8000", MODEL);
    let id_existing = worker_id(&*existing);
    let key_existing = (id_existing, 0);
    let mut held = Held::of(&existing);
    held.join(&f.plain, 0, key_existing, None);

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = arm_read_panic(&existing, ReadKind::RuntimeState, &armed);
    let direct = catch_unwind(AssertUnwindSafe(|| {
        held.join(&f.sized_a, 0, key_existing, None);
    }));
    armed.store(false, SeqCst);

    assert!(direct.is_err());
    assert_eq!(held.of.len(), 1, "existing membership must stay intact");
    assert!(
        sizing_entries(&f.sized_a, key_existing).is_empty(),
        "panicking join must not leave an orphaned sizing entry"
    );

    let vacant = ready_worker("http://join-vacant:8000", MODEL);
    let id_vacant = worker_id(&*vacant);
    let key_vacant = (id_vacant, 0);
    let armed_vacant = Arc::new(AtomicBool::new(true));
    let _hook_vacant = arm_read_panic(&vacant, ReadKind::RuntimeState, &armed_vacant);
    let vacant_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&vacant)]);
    let res = catch_unwind(AssertUnwindSafe(|| {
        f.admitted.staffed(
            &f.sized_a,
            0,
            (&vacant_list, &[id_vacant], None),
            None,
            &f.clock,
            f.now,
        );
    }));
    armed_vacant.store(false, SeqCst);

    assert!(res.is_err());
    assert!(
        sizing_entries(&f.sized_a, key_vacant).is_empty(),
        "vacant staffed panic must not leave an orphaned sizing entry"
    );
    let kept = f.admitted.kept.lock();
    assert!(
        !kept.workers.contains_key(&key_vacant),
        "vacant staffed panic must leave no memberless registration"
    );
    assert!(
        kept.by_url.is_empty(),
        "vacant staffed panic must leave no URL index entry"
    );
    drop(kept);
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn staffed_rebind_then_join_runtime_state_panic_keeps_old_registration() {
    let f = PanicFixture::new();
    let old_w = ready_worker("http://rebind-join-old:8000", MODEL);
    let new_w = ready_worker("http://rebind-join-new:8000", MODEL);
    let id = worker_id(&*old_w);
    let key = (id, 0);
    let _keep_plain = f.staff(&f.plain, &[id], &[Arc::clone(&old_w)]);
    assert_eq!(
        f.admitted
            .verdicts(&f.plain, None)
            .overloaded(Role::Single, key),
        Some(false)
    );

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = arm_read_panic(&new_w, ReadKind::RuntimeState, &armed);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&new_w)]);
    let res = catch_unwind(AssertUnwindSafe(|| {
        f.admitted
            .staffed(&f.sized_a, 0, (&list, &[id], None), None, &f.clock, f.now);
    }));
    armed.store(false, SeqCst);

    assert!(res.is_err());
    assert_eq!(
        f.admitted
            .verdicts(&f.plain, None)
            .overloaded(Role::Single, key),
        Some(false),
        "old plain membership must stay active and observable"
    );
    assert!(
        sizing_entries(&f.sized_a, key).is_empty(),
        "failed rebind+join must leave no sizing entry"
    );
    let kept = f.admitted.kept.lock();
    let held = kept.workers.get(&key).expect("old binding stays");
    assert!(
        held.holds(&old_w),
        "old worker registration must remain intact"
    );
    assert_eq!(held.of.len(), 1);
    assert!(kept.by_url.contains_key(old_w.url()));
    assert!(!kept.by_url.contains_key(new_w.url()));
    drop(kept);
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn staffed_two_workers_later_read_panic_keeps_earlier_published_membership_active() {
    for kind in [
        ReadKind::RuntimeState,
        ReadKind::Url,
        ReadKind::Metadata { on_call: 2 },
    ] {
        for vacant_b in [false, true] {
            let f = PanicFixture::new();
            let a_old = ready_worker("http://two-a-old:8000", MODEL);
            let b_old = ready_worker("http://two-b-old:8000", MODEL);
            let id_a = worker_id(&*a_old);
            let id_b = worker_id(&*b_old);
            let key_a = (id_a, 0);
            let key_b = (id_b, 0);

            let _initial = if vacant_b {
                f.staff(&f.sized_a, &[id_a], &[Arc::clone(&a_old)])
            } else {
                f.staff(
                    &f.sized_a,
                    &[id_a, id_b],
                    &[Arc::clone(&a_old), Arc::clone(&b_old)],
                )
            };
            assert_eq!(
                f.admitted
                    .verdicts(&f.sized_a, None)
                    .overloaded(Role::Single, key_a),
                Some(false)
            );

            let a_new = ready_worker("http://two-a-new:8000", MODEL);
            let b_new = ready_worker("http://two-b-new:8000", MODEL);
            let armed = Arc::new(AtomicBool::new(true));
            let _hook = arm_read_panic(&b_new, kind, &armed);
            let next_list: Arc<[Arc<dyn Worker>]> =
                Arc::from([Arc::clone(&a_new), Arc::clone(&b_new)]);
            let res = catch_unwind(AssertUnwindSafe(|| {
                f.admitted.staffed(
                    &f.sized_a,
                    0,
                    (&next_list, &[id_a, id_b], None),
                    None,
                    &f.clock,
                    f.now,
                );
            }));
            armed.store(false, SeqCst);

            assert!(res.is_err(), "{kind:?} vacant_b={vacant_b}: must unwind");
            assert_eq!(
                f.admitted
                    .verdicts(&f.sized_a, None)
                    .overloaded(Role::Single, key_a),
                Some(false),
                "{kind:?} vacant_b={vacant_b}: worker A's published membership must stay active"
            );
            let kept = f.admitted.kept.lock();
            let held_a = kept.workers.get(&key_a).expect("worker A stays bound");
            assert!(
                held_a.holds(&a_old),
                "{kind:?} vacant_b={vacant_b}: worker A must keep its old registration"
            );
            assert_eq!(held_a.of[0].since.memberships(key_a), 1);
            if vacant_b {
                assert!(!kept.workers.contains_key(&key_b));
            } else {
                assert!(kept
                    .workers
                    .get(&key_b)
                    .expect("worker B stays")
                    .holds(&b_old));
            }
            drop(kept);
            assert!(index_matches_bindings(&f.admitted));
        }
    }
}

#[test]
fn sweep_two_workers_restore_panic_keeps_both_active_retires_leaving_and_counts_fault() {
    for kind in [
        ReadKind::RuntimeState,
        ReadKind::Url,
        ReadKind::Metadata { on_call: 1 },
    ] {
        for panic_first in [false, true] {
            let f = PanicFixture::new();
            let a_stand = ready_worker("http://sweep-a-stand:8000", MODEL);
            let b_stand = ready_worker("http://sweep-b-stand:8000", MODEL);
            let a_temp = ready_worker("http://sweep-a-temp:8000", MODEL);
            let b_temp = ready_worker("http://sweep-b-temp:8000", MODEL);
            let c_drop = ready_worker("http://sweep-c-drop:8000", MODEL);
            let id_a = worker_id(&*a_stand);
            let id_b = worker_id(&*b_stand);
            let id_c = worker_id(&*c_drop);
            let (key_a, key_b, key_c) = ((id_a, 0), (id_b, 0), (id_c, 0));

            let _keep_stand = f.staff(
                &f.sized_a,
                &[id_a, id_b],
                &[Arc::clone(&a_stand), Arc::clone(&b_stand)],
            );
            let temp_list = f.staff(
                &f.sized_a,
                &[id_a, id_b],
                &[Arc::clone(&a_temp), Arc::clone(&b_temp)],
            );
            let drop_list = f.staff(&f.plain, &[id_c], &[Arc::clone(&c_drop)]);
            let c_since = f
                .admitted
                .member_of(&f.plain, 0, key_c)
                .expect("worker C active");
            drop(temp_list);
            drop(drop_list);

            let (panicker, healthy) = if panic_first {
                (&a_stand, &b_stand)
            } else {
                (&b_stand, &a_stand)
            };
            let (panicker_key, healthy_key) = if panic_first {
                (key_a, key_b)
            } else {
                (key_b, key_a)
            };
            let panicker_temp = if panic_first { &a_temp } else { &b_temp };

            let armed = Arc::new(AtomicBool::new(true));
            let _hook = arm_read_panic(panicker, kind, &armed);
            let (d1, faults1) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
            assert_eq!(
                faults1, 1,
                "{kind:?} panic_first={panic_first}: sweep must count one restore fault"
            );
            drop(d1);

            let verdicts = f.admitted.verdicts(&f.sized_a, None);
            assert_eq!(
                verdicts.overloaded(Role::Single, healthy_key),
                Some(false),
                "{kind:?}: healthy restored worker must be active and observable"
            );
            assert_eq!(
                verdicts.overloaded(Role::Single, panicker_key),
                Some(false),
                "{kind:?}: panicking restore must keep old membership active and observable"
            );
            assert_eq!(
                c_since.memberships(key_c),
                0,
                "{kind:?}: dropped list's worker C must be retired"
            );
            {
                let kept = f.admitted.kept.lock();
                assert!(kept.workers[&healthy_key].holds(healthy));
                assert!(kept.workers[&panicker_key].holds(panicker_temp));
                assert!(!kept.workers.contains_key(&key_c));
            }
            assert!(index_matches_bindings(&f.admitted));

            let (d2, faults2) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(2));
            assert_eq!(faults2, 1, "persistent restore panic keeps counting");
            drop(d2);

            armed.store(false, SeqCst);
            let (d3, faults3) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(3));
            assert_eq!(faults3, 0, "recovered restore succeeds with zero faults");
            drop(d3);
            {
                let kept = f.admitted.kept.lock();
                assert!(kept.workers[&panicker_key].holds(panicker));
            }
            assert!(index_matches_bindings(&f.admitted));
        }
    }
}

#[test]
fn sweep_retires_leaving_member_when_same_key_restore_panics() {
    let f = PanicFixture::new();
    let stand = ready_worker("http://same-key-stand:8000", MODEL);
    let temp = ready_worker("http://same-key-temp:8000", MODEL);
    let id = worker_id(&*stand);
    let key = (id, 0);

    let _keep_a = f.staff(&f.sized_a, &[id], &[Arc::clone(&stand)]);
    let temp_b = f.staff(&f.sized_b, &[id], &[Arc::clone(&temp)]);
    let leaving_since = f
        .admitted
        .member_of(&f.sized_b, 0, key)
        .expect("sized-b member exists");
    drop(temp_b);

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = arm_read_panic(&stand, ReadKind::RuntimeState, &armed);
    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    armed.store(false, SeqCst);
    assert_eq!(faults, 1);
    drop(deferred);

    assert_eq!(
        leaving_since.memberships(key),
        0,
        "leaving membership must be retired even when same-key restore panics"
    );
    assert!(
        sizing_entries(&f.sized_b, key).is_empty(),
        "leaving membership's sizing entry must be removed"
    );
    assert_eq!(
        f.admitted
            .verdicts(&f.sized_a, None)
            .overloaded(Role::Single, key),
        Some(false),
        "surviving sized-a membership must remain active"
    );
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn restore_panic_payload_drops_after_kept_unlocks_and_allows_reentrant_sweep() {
    struct ReentrantPayload {
        admitted: &'static Admitted,
        clock: DecisionClock,
        at: Instant,
        dropped_unlocked: Arc<AtomicBool>,
    }

    impl Drop for ReentrantPayload {
        fn drop(&mut self) {
            assert!(
                !self.admitted.kept.is_locked(),
                "caught restore panic payload must drop after kept unlocks"
            );
            let _ = self.admitted.swept(&self.clock, self.at);
            self.dropped_unlocked.store(true, SeqCst);
        }
    }

    let f: &'static PanicFixture = Box::leak(Box::new(PanicFixture::new()));
    let stand = ready_worker("http://payload-stand:8000", MODEL);
    let temp = ready_worker("http://payload-temp:8000", MODEL);
    let id = worker_id(&*stand);

    let _keep = f.staff(&f.sized_a, &[id], &[Arc::clone(&stand)]);
    drop(f.staff(&f.sized_a, &[id], &[Arc::clone(&temp)]));

    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    let armed = Arc::new(AtomicBool::new(true));
    let target = object(&stand) as usize;
    let armed_hook = Arc::clone(&armed);
    let flag_hook = Arc::clone(&dropped_unlocked);
    let reenter_at = f.now + Duration::from_secs(2);
    let _hook = on_worker_runtime_state(move |w| {
        if armed_hook.swap(false, SeqCst) && matches_target(w, target) {
            panic_any(ReentrantPayload {
                admitted: &f.admitted,
                clock: DecisionClock::new(),
                at: reenter_at,
                dropped_unlocked: Arc::clone(&flag_hook),
            });
        }
    });

    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(faults, 1);
    assert!(
        !dropped_unlocked.load(SeqCst),
        "payload must wait for DeferredDrops to drop"
    );
    drop(deferred);
    assert!(
        dropped_unlocked.load(SeqCst),
        "payload must drop unlocked and allow reentrant sweep"
    );
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn staffed_duplicate_keys_in_single_list_commits_last_worker_atomically() {
    let f = PanicFixture::new();
    let a_old = ready_worker("http://dup-a-old:8000", MODEL);
    let a_first = ready_worker("http://dup-a-first:8000", MODEL);
    let a_second = ready_worker("http://dup-a-second:8000", MODEL);
    let b_new = ready_worker("http://dup-b-new:8000", MODEL);
    let id_a = worker_id(&*a_old);
    let id_b = worker_id(&*b_new);
    let key_a = (id_a, 0);

    let keep_old = f.staff(&f.sized_a, &[id_a], &[Arc::clone(&a_old)]);

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = arm_read_panic(&b_new, ReadKind::RuntimeState, &armed);
    let dup_list: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&a_first),
        Arc::clone(&a_second),
        Arc::clone(&b_new),
    ]);
    let res = catch_unwind(AssertUnwindSafe(|| {
        f.admitted.staffed(
            &f.sized_a,
            0,
            (&dup_list, &[id_a, id_a, id_b], None),
            None,
            &f.clock,
            f.now,
        );
    }));
    armed.store(false, SeqCst);

    assert!(res.is_err());
    assert_eq!(
        f.admitted
            .verdicts(&f.sized_a, None)
            .overloaded(Role::Single, key_a),
        Some(false)
    );
    assert!(f.admitted.kept.lock().workers[&key_a].holds(&a_old));
    assert!(index_matches_bindings(&f.admitted));

    f.admitted.staffed(
        &f.sized_a,
        0,
        (&dup_list, &[id_a, id_a, id_b], None),
        None,
        &f.clock,
        f.now,
    );
    assert!(f.admitted.kept.lock().workers[&key_a].holds(&a_second));
    assert!(index_matches_bindings(&f.admitted));

    drop(keep_old);
    let a_temp = ready_worker("http://dup-a-temp:8000", MODEL);
    drop(f.staff(&f.sized_a, &[id_a], &[Arc::clone(&a_temp)]));
    assert!(f.admitted.kept.lock().workers[&key_a].holds(&a_temp));

    let armed_first = Arc::new(AtomicBool::new(true));
    let _hook_first = arm_read_panic(&a_first, ReadKind::RuntimeState, &armed_first);
    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    armed_first.store(false, SeqCst);
    assert_eq!(
        faults, 0,
        "sweep must restore the winning last duplicate without reading skipped duplicates"
    );
    drop(deferred);
    assert!(
        f.admitted.kept.lock().workers[&key_a].holds(&a_second),
        "sweep must restore the winning last duplicate after temporary replacement drops"
    );
    assert!(index_matches_bindings(&f.admitted));
}

#[derive(Debug)]
struct ReentrantWorkerDrop {
    admitted: &'static Admitted,
    at: Instant,
    dropped_unlocked: Arc<AtomicBool>,
}

impl RequestCompletionSink for ReentrantWorkerDrop {
    fn request_completed(&self, _worker: &dyn Worker) {}
}

impl Drop for ReentrantWorkerDrop {
    fn drop(&mut self) {
        assert!(
            !self.admitted.kept.is_locked(),
            "worker must drop after kept unlocks"
        );
        let _ = self.admitted.swept(&DecisionClock::new(), self.at);
        self.dropped_unlocked.store(true, SeqCst);
    }
}

#[test]
fn restore_panic_defers_replacement_worker_drop_after_kept_unlocks() {
    let f: &'static PanicFixture = Box::leak(Box::new(PanicFixture::new()));
    let stand = ready_worker("http://drop-stand:8000", MODEL);
    let temp = ready_worker("http://drop-temp:8000", MODEL);
    let id = worker_id(&*stand);
    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    stand.set_completion_sink(Some(Arc::new(ReentrantWorkerDrop {
        admitted: &f.admitted,
        at: f.now + Duration::from_secs(2),
        dropped_unlocked: Arc::clone(&dropped_unlocked),
    })));

    let stand_list = f.staff(&f.sized_a, &[id], &[Arc::clone(&stand)]);
    let target = object(&stand) as usize;
    drop(stand);
    drop(f.staff(&f.sized_a, &[id], &[Arc::clone(&temp)]));

    let hold_list = RefCell::new(Some(stand_list));
    let _hook = on_worker_runtime_state(move |w| {
        if matches_target(w, target) {
            drop(hold_list.borrow_mut().take());
            panic_any("injected runtime_state panic after host drops list");
        }
    });

    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(faults, 1);
    assert!(
        !dropped_unlocked.load(SeqCst),
        "replacement worker must wait for DeferredDrops to drop"
    );
    drop(deferred);
    assert!(
        dropped_unlocked.load(SeqCst),
        "replacement worker must drop unlocked and allow reentrant sweep"
    );
    assert!(index_matches_bindings(&f.admitted));
}

fn assert_restore_defers_sync_dropped_unbound_worker(
    f: &'static PanicFixture,
    list: Arc<[Arc<dyn Worker>]>,
    id: WorkerId,
    target: usize,
    dropped_unlocked: &Arc<AtomicBool>,
) {
    let weak_list = Arc::downgrade(&list);
    let saw_list_count = Arc::new(AtomicUsize::new(0));
    let saw_count = Arc::clone(&saw_list_count);
    let hold_list = RefCell::new(Some(list));
    let _hook = on_worker_runtime_state(move |w| {
        if matches_target(w, target) {
            saw_count.store(weak_list.strong_count(), SeqCst);
            drop(hold_list.borrow_mut().take());
        }
    });

    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(
        saw_list_count.load(SeqCst),
        1,
        "restoration pass must drop its list handle before worker callbacks"
    );
    assert_eq!(faults, 0);
    assert_eq!(
        deferred.workers.len(),
        2,
        "replaced worker and unbound peer should be deferred"
    );
    assert_eq!(
        f.admitted.kept.lock().workers[&(id, 0)].object() as usize,
        target,
        "sweep must restore the winning worker"
    );
    assert!(
        !dropped_unlocked.load(SeqCst),
        "unbound worker must wait for DeferredDrops to drop"
    );
    drop(deferred);
    assert!(
        dropped_unlocked.load(SeqCst),
        "unbound worker must drop unlocked and allow reentrant sweep"
    );
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn restore_success_defers_skipped_duplicate_worker_drop_after_kept_unlocks() {
    let f: &'static PanicFixture = Box::leak(Box::new(PanicFixture::new()));
    let a_first = ready_worker("http://drop-dup-a:8000", MODEL);
    let a_second = ready_worker("http://drop-dup-a:8000", MODEL);
    let a_temp = ready_worker("http://drop-dup-a:8000", MODEL);
    let id = worker_id(&*a_first);
    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    a_first.set_completion_sink(Some(Arc::new(ReentrantWorkerDrop {
        admitted: &f.admitted,
        at: f.now + Duration::from_secs(2),
        dropped_unlocked: Arc::clone(&dropped_unlocked),
    })));

    let dup_list = f.staff(
        &f.sized_a,
        &[id, id],
        &[Arc::clone(&a_first), Arc::clone(&a_second)],
    );
    let target = object(&a_second) as usize;
    drop((a_first, a_second));
    drop(f.staff(&f.sized_a, &[id], &[Arc::clone(&a_temp)]));

    assert_restore_defers_sync_dropped_unbound_worker(f, dup_list, id, target, &dropped_unlocked);
}

#[test]
fn restore_success_defers_outside_cut_worker_drop_after_kept_unlocks() {
    let f: &'static PanicFixture = Box::leak(Box::new(PanicFixture::new()));
    let outside_cut = ready_worker("http://drop-cut-out:8000", MODEL);
    let in_cut = ready_worker("http://drop-cut-in:8000", MODEL);
    let temp = ready_worker("http://drop-cut-in:8000", MODEL);
    let id_out = worker_id(&*outside_cut);
    let id_in = worker_id(&*in_cut);
    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    outside_cut.set_completion_sink(Some(Arc::new(ReentrantWorkerDrop {
        admitted: &f.admitted,
        at: f.now + Duration::from_secs(2),
        dropped_unlocked: Arc::clone(&dropped_unlocked),
    })));

    let cut_list: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&outside_cut), Arc::clone(&in_cut)]);
    f.admitted.staffed(
        &f.sized_a,
        0,
        (&cut_list, &[id_out, id_in], Some(&[1])),
        None,
        &f.clock,
        f.now,
    );
    let target = object(&in_cut) as usize;
    drop((outside_cut, in_cut));
    drop(f.staff(&f.sized_a, &[id_in], &[Arc::clone(&temp)]));

    assert_restore_defers_sync_dropped_unbound_worker(
        f,
        cut_list,
        id_in,
        target,
        &dropped_unlocked,
    );
}

#[test]
fn bulk_restore_behind_unrelated_lists_pins_only_affected_list_once() {
    let f: &'static PanicFixture = Box::leak(Box::new(PanicFixture::new()));
    let mut unrelated_lists = Vec::new();
    for i in 0..3 {
        let out = ready_worker(&format!("http://unrel-out-{i}:8000"), MODEL);
        let inc = ready_worker(&format!("http://unrel-in-{i}:8000"), MODEL);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&out), Arc::clone(&inc)]);
        // Staff on `plain` (index 0) and `sized_a` (index 1, ahead of `affected_list`) so
        // restoration visits every unrelated list before reaching `affected_list`.
        let limits = if i == 0 { &f.plain } else { &f.sized_a };
        f.admitted.staffed(
            limits,
            0,
            (&list, &[worker_id(&*out), worker_id(&*inc)], Some(&[1])),
            None,
            &f.clock,
            f.now,
        );
        unrelated_lists.push(list);
    }

    let outside_cut = ready_worker("http://bulk-out:8000", MODEL);
    let dup_first = ready_worker("http://bulk-0:8000", MODEL);
    let w0 = ready_worker("http://bulk-0:8000", MODEL);
    let w1 = ready_worker("http://bulk-1:8000", MODEL);
    let w2 = ready_worker("http://bulk-2:8000", MODEL);
    let w3 = ready_worker("http://bulk-3:8000", MODEL);
    let ids = [
        worker_id(&*w0),
        worker_id(&*w1),
        worker_id(&*w2),
        worker_id(&*w3),
    ];
    let out_dropped = Arc::new(AtomicBool::new(false));
    let dup_dropped = Arc::new(AtomicBool::new(false));
    outside_cut.set_completion_sink(Some(Arc::new(ReentrantWorkerDrop {
        admitted: &f.admitted,
        at: f.now + Duration::from_secs(2),
        dropped_unlocked: Arc::clone(&out_dropped),
    })));
    dup_first.set_completion_sink(Some(Arc::new(ReentrantWorkerDrop {
        admitted: &f.admitted,
        at: f.now + Duration::from_secs(2),
        dropped_unlocked: Arc::clone(&dup_dropped),
    })));

    let affected_list: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&outside_cut),
        Arc::clone(&dup_first),
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&w2),
        Arc::clone(&w3),
    ]);
    let affected_ids = [
        worker_id(&*outside_cut),
        ids[0],
        ids[0],
        ids[1],
        ids[2],
        ids[3],
    ];
    f.admitted.staffed(
        &f.sized_a,
        0,
        (&affected_list, &affected_ids, Some(&[1, 2, 3, 4, 5])),
        None,
        &f.clock,
        f.now,
    );
    let targets = [object(&w0), object(&w1), object(&w2), object(&w3)];
    drop((outside_cut, dup_first, w0, w1, w2, w3));

    let temps: Vec<_> = (0..4)
        .map(|i| ready_worker(&format!("http://bulk-temp-{i}:8000"), MODEL))
        .collect();
    drop(f.staff(&f.sized_a, &ids, &temps));
    drop(temps);

    let weak_list = Arc::downgrade(&affected_list);
    let candidate_probes = Arc::new(AtomicUsize::new(0));
    let cprobes = Arc::clone(&candidate_probes);
    let _candidate_hook = on_restore_candidate(move |_| {
        cprobes.fetch_add(1, SeqCst);
    });
    let upgrade_probes = Arc::new(AtomicUsize::new(0));
    let probes = Arc::clone(&upgrade_probes);
    let _upgrade_hook = on_restore_upgrade(move |_| {
        probes.fetch_add(1, SeqCst);
    });
    let saw_list_count = Arc::new(AtomicUsize::new(0));
    let saw_count = Arc::clone(&saw_list_count);
    let hold_list = RefCell::new(Some(affected_list));
    let trigger = targets[0] as usize;
    let _hook = on_worker_runtime_state(move |w| {
        if matches_target(w, trigger) {
            saw_count.store(weak_list.strong_count(), SeqCst);
            drop(hold_list.borrow_mut().take());
        }
    });

    let joiner = ready_worker("http://bulk-joiner:8000", MODEL);
    let join_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&joiner)]);
    let mut deferred = DeferredDrops::default();
    let (_, faults) = f.admitted.staffed_into(
        &f.sized_b,
        0,
        (&join_list, &[worker_id(&*joiner)], None, true),
        None,
        (&f.clock, f.now + Duration::from_secs(1)),
        &mut deferred,
    );

    assert_eq!(
        candidate_probes.load(SeqCst),
        1,
        "bulk restore must inspect only the affected candidate list before filtering, never preceding unrelated lists"
    );
    assert_eq!(
        upgrade_probes.load(SeqCst),
        1,
        "bulk restore must upgrade only the affected list once"
    );
    assert_eq!(
        saw_list_count.load(SeqCst),
        1,
        "affected list must be dropped before restoration callbacks run"
    );
    assert_eq!(faults, 0);
    assert_eq!(
        deferred.workers.len(),
        6,
        "expected 4 replaced temps plus 2 unbound peers pinned once (none from unrelated lists)"
    );
    {
        let kept = f.admitted.kept.lock();
        for (id, target) in ids.into_iter().zip(targets) {
            assert_eq!(kept.workers[&(id, 0)].object(), target);
        }
    }
    assert!(!out_dropped.load(SeqCst) && !dup_dropped.load(SeqCst));
    drop(deferred);
    assert!(out_dropped.load(SeqCst) && dup_dropped.load(SeqCst));
    assert!(index_matches_bindings(&f.admitted));
    drop(unrelated_lists);
}

#[test]
fn bulk_restore_prefers_first_surviving_list_in_order() {
    let f = PanicFixture::new();
    let w0_first = ready_worker("http://order-0-first:8000", MODEL);
    let w0_second = ready_worker("http://order-0-second:8000", MODEL);
    let w1_second = ready_worker("http://order-1-second:8000", MODEL);
    let t0 = ready_worker("http://order-0-temp:8000", MODEL);
    let t1 = ready_worker("http://order-1-temp:8000", MODEL);
    let id0 = worker_id(&*w0_first);
    let id1 = worker_id(&*w1_second);

    let _first_list = f.staff(&f.sized_a, &[id0], &[Arc::clone(&w0_first)]);
    let _second_list = f.staff(
        &f.sized_a,
        &[id0, id1],
        &[Arc::clone(&w0_second), Arc::clone(&w1_second)],
    );
    drop(f.staff(&f.sized_a, &[id0, id1], &[t0, t1]));

    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(faults, 0);
    let kept = f.admitted.kept.lock();
    assert!(
        kept.workers[&(id0, 0)].holds(&w0_first),
        "earlier surviving list must win when multiple affected lists name a key"
    );
    assert!(kept.workers[&(id1, 0)].holds(&w1_second));
    drop(kept);
    drop(deferred);
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn bulk_restore_concurrent_expiry_falls_through_in_order() {
    let f = PanicFixture::new();
    let x_a = ready_worker("http://fall-x:8000", MODEL);
    let x_b = ready_worker("http://fall-x:8000", MODEL);
    let x_c = ready_worker("http://fall-x:8000", MODEL);
    let y_c = ready_worker("http://fall-y:8000", MODEL);
    let x_temp = ready_worker("http://fall-x:8000", MODEL);
    let y_temp = ready_worker("http://fall-y:8000", MODEL);
    let id_x = worker_id(&*x_a);
    let id_y = worker_id(&*y_c);

    // Ordered lists: A=[X], B=[X], C=[X, Y]. If A drops right before upgrade, B must win X.
    let list_a = f.staff(&f.sized_a, &[id_x], &[Arc::clone(&x_a)]);
    let _list_b = f.staff(&f.sized_a, &[id_x], &[Arc::clone(&x_b)]);
    let _list_c = f.staff(
        &f.sized_a,
        &[id_x, id_y],
        &[Arc::clone(&x_c), Arc::clone(&y_c)],
    );
    drop(f.staff(&f.sized_a, &[id_x, id_y], &[x_temp, y_temp]));

    let weak_a = Arc::downgrade(&list_a);
    let hold_a = RefCell::new(Some(list_a));
    let dropped_a = Arc::new(AtomicBool::new(false));
    let dropped_a_flag = Arc::clone(&dropped_a);
    let _upgrade_hook = on_restore_upgrade(move |list| {
        if list.ptr_eq(&weak_a) {
            drop(hold_a.borrow_mut().take());
            dropped_a_flag.store(true, SeqCst);
        }
    });

    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert!(
        dropped_a.load(SeqCst),
        "hook must drop A right before upgrade"
    );
    assert_eq!(faults, 0);
    let kept = f.admitted.kept.lock();
    assert!(
        kept.workers[&(id_x, 0)].holds(&x_b),
        "when A expires before upgrade, ordered fall-through must restore X from B, not C"
    );
    assert!(kept.workers[&(id_y, 0)].holds(&y_c));
    drop(kept);
    drop(deferred);
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn bulk_restore_concurrent_token_expiry_falls_through_in_order() {
    let f = PanicFixture::new();
    let x_a = ready_worker("http://tok-fall-x:8000", MODEL);
    let x_b = ready_worker("http://tok-fall-x:8000", MODEL);
    let x_c = ready_worker("http://tok-fall-x:8000", MODEL);
    let y_c = ready_worker("http://tok-fall-y:8000", MODEL);
    let x_temp = ready_worker("http://tok-fall-x:8000", MODEL);
    let y_temp = ready_worker("http://tok-fall-y:8000", MODEL);
    let id_x = worker_id(&*x_a);
    let id_y = worker_id(&*y_c);

    // Ordered publications: A=[X], B=[X], C=[X, Y]. Drop only A's token before upgrade while A's
    // worker array stays shared; B must win X.
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_a)]);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_b)]);
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&x_c), Arc::clone(&y_c)]);
    let list_temp: Arc<[Arc<dyn Worker>]> = Arc::from([x_temp, y_temp]);
    let token_a = Arc::new(());
    let token_b = Arc::new(());
    let token_c = Arc::new(());
    let token_temp = Arc::new(());

    f.admitted.staffed_published(
        &f.sized_a,
        0,
        (&list_a, Some(&token_a), &[id_x], None, 0),
        None,
        &f.clock,
        f.now,
    );
    f.admitted.staffed_published(
        &f.sized_a,
        0,
        (&list_b, Some(&token_b), &[id_x], None, 0),
        None,
        &f.clock,
        f.now,
    );
    f.admitted.staffed_published(
        &f.sized_a,
        0,
        (&list_c, Some(&token_c), &[id_x, id_y], None, 0),
        None,
        &f.clock,
        f.now,
    );
    f.admitted.staffed_published(
        &f.sized_a,
        0,
        (&list_temp, Some(&token_temp), &[id_x, id_y], None, 0),
        None,
        &f.clock,
        f.now,
    );
    drop((token_temp, list_temp));

    let weak_a = Arc::downgrade(&list_a);
    let hold_token_a = RefCell::new(Some(token_a));
    let dropped_token_a = Arc::new(AtomicBool::new(false));
    let dropped_token_a_flag = Arc::clone(&dropped_token_a);
    let _upgrade_hook = on_restore_upgrade(move |list| {
        if list.ptr_eq(&weak_a) {
            drop(hold_token_a.borrow_mut().take());
            dropped_token_a_flag.store(true, SeqCst);
        }
    });

    let (deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert!(
        dropped_token_a.load(SeqCst),
        "hook must drop A's liveness token right before upgrade"
    );
    assert!(
        Arc::strong_count(&list_a) > 0,
        "A's worker array must stay shared and alive across sweep"
    );
    assert_eq!(faults, 0);
    let kept = f.admitted.kept.lock();
    assert!(
        kept.workers[&(id_x, 0)].holds(&x_b),
        "when only A's token expires before upgrade while its array stays alive, B must win X"
    );
    assert!(kept.workers[&(id_y, 0)].holds(&y_c));
    drop(kept);
    drop((deferred, list_a, list_b, list_c, token_b, token_c));
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn restore_inspects_only_affected_candidates_behind_unrelated_lists_and_on_expiry() {
    let f = PanicFixture::new();
    let mut unrelated = Vec::new();
    for i in 0..3 {
        let u = ready_worker(&format!("http://skip-unrel-{i}:8000"), MODEL);
        let limits = if i == 0 { &f.plain } else { &f.sized_a };
        unrelated.push(f.staff(limits, &[worker_id(&*u)], &[u]));
    }

    let x_a = ready_worker("http://skip-x:8000", MODEL);
    let x_b = ready_worker("http://skip-x:8000", MODEL);
    let x_c = ready_worker("http://skip-x:8000", MODEL);
    let y_c = ready_worker("http://skip-y:8000", MODEL);
    let id_x = worker_id(&*x_a);
    let id_y = worker_id(&*y_c);

    // Ordered lists: U0..U2, A=[X], U3, U4, B=[X], U5, C=[X, Y].
    let list_a = f.staff(&f.sized_a, &[id_x], &[Arc::clone(&x_a)]);
    for i in 3..5 {
        let u = ready_worker(&format!("http://skip-unrel-{i}:8000"), MODEL);
        unrelated.push(f.staff(&f.sized_a, &[worker_id(&*u)], &[u]));
    }
    let _list_b = f.staff(&f.sized_a, &[id_x], &[Arc::clone(&x_b)]);
    let u5 = ready_worker("http://skip-unrel-5:8000", MODEL);
    unrelated.push(f.staff(&f.sized_a, &[worker_id(&*u5)], &[u5]));
    let _list_c = f.staff(
        &f.sized_a,
        &[id_x, id_y],
        &[Arc::clone(&x_c), Arc::clone(&y_c)],
    );

    // Phase 1: restore Y alone behind 6 unrelated lists + A + B without expiry.
    let y_temp = ready_worker("http://skip-y:8000", MODEL);
    drop(f.staff(&f.sized_a, &[id_y], &[y_temp]));

    let inspected = Arc::new(AtomicUsize::new(0));
    let inspected_cb = Arc::clone(&inspected);
    let _cand1 = on_restore_candidate(move |_| {
        inspected_cb.fetch_add(1, SeqCst);
    });
    let upgrades = Arc::new(AtomicUsize::new(0));
    let upgrades_cb = Arc::clone(&upgrades);
    let _up1 = on_restore_upgrade(move |_| {
        upgrades_cb.fetch_add(1, SeqCst);
    });
    let joiner = ready_worker("http://skip-joiner:8000", MODEL);
    let join_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&joiner)]);
    let mut deferred = DeferredDrops::default();
    let (_, faults) = f.admitted.staffed_into(
        &f.sized_b,
        0,
        (&join_list, &[worker_id(&*joiner)], None, true),
        None,
        (&f.clock, f.now + Duration::from_secs(1)),
        &mut deferred,
    );
    drop((_cand1, _up1));
    assert_eq!(faults, 0);
    assert_eq!(
        inspected.load(SeqCst),
        1,
        "restoring one key must inspect only its target candidate list before filtering, never preceding unrelated lists"
    );
    assert_eq!(
        upgrades.load(SeqCst),
        1,
        "restoring one key must attempt an upgrade only on its target list"
    );
    assert!(f.admitted.kept.lock().workers[&(id_y, 0)].holds(&y_c));
    drop(deferred);

    // Phase 2: displace X and Y, expire A before upgrade, and verify only A, B, C are inspected.
    let x_temp = ready_worker("http://skip-x:8000", MODEL);
    let y_temp2 = ready_worker("http://skip-y:8000", MODEL);
    drop(f.staff(&f.sized_a, &[id_x, id_y], &[x_temp, y_temp2]));

    let weak_a = Arc::downgrade(&list_a);
    let hold_a = RefCell::new(Some(list_a));
    inspected.store(0, SeqCst);
    upgrades.store(0, SeqCst);
    let inspected_cb2 = Arc::clone(&inspected);
    let _cand2 = on_restore_candidate(move |_| {
        inspected_cb2.fetch_add(1, SeqCst);
    });
    let upgrades_cb2 = Arc::clone(&upgrades);
    let _up2 = on_restore_upgrade(move |list| {
        upgrades_cb2.fetch_add(1, SeqCst);
        if list.ptr_eq(&weak_a) {
            drop(hold_a.borrow_mut().take());
        }
    });
    let (deferred2, faults2) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(2));
    drop((_cand2, _up2));
    assert_eq!(faults2, 0);
    assert_eq!(
        inspected.load(SeqCst),
        3,
        "expiry fallback must inspect only displaced key candidates (A, B, C) before filtering, never unrelated lists"
    );
    assert_eq!(
        upgrades.load(SeqCst),
        3,
        "expiry fallback must attempt upgrades only on A, B, C"
    );
    let kept = f.admitted.kept.lock();
    assert!(kept.workers[&(id_x, 0)].holds(&x_b));
    assert!(kept.workers[&(id_y, 0)].holds(&y_c));
    drop(kept);
    drop(deferred2);
    assert!(index_matches_bindings(&f.admitted));
    drop(unrelated);
}

#[test]
fn restore_defers_fallback_slots_until_upgrade_failure_and_advances_across_pools() {
    let f = PanicFixture::new();
    let make_set = || -> Vec<Arc<dyn Worker>> {
        (0..4)
            .map(|k| ready_worker(&format!("http://lazy-{k}:8000"), MODEL))
            .collect()
    };

    let u_plain = ready_worker("http://lazy-unrel-plain:8000", MODEL);
    let _u_plain_list = f.staff(&f.plain, &[worker_id(&*u_plain)], &[u_plain]);
    let p0_workers = make_set();
    let ids: Vec<_> = p0_workers.iter().map(|w| worker_id(&**w)).collect();
    let p0 = f.staff(&f.plain, &ids, &p0_workers);
    let p1 = f.staff(&f.plain, &ids, &make_set());
    let p2 = f.staff(&f.plain, &ids, &make_set());

    let u_sized = ready_worker("http://lazy-unrel-sized:8000", MODEL);
    let _u_sized_list = f.staff(&f.sized_a, &[worker_id(&*u_sized)], &[u_sized]);
    let s0 = f.staff(&f.sized_a, &ids, &make_set());
    let s1_workers = make_set();
    let _s1 = f.staff(&f.sized_a, &ids, &s1_workers);
    // Staff pool 1 of `plain` after `sized_a` so `held.of` lists `(1, 0)` before `(0, 1)`.
    let p_pool1_workers = make_set();
    let p_pool1 = f.staff_pool(&f.plain, 1, &ids, &p_pool1_workers);

    // Phase 1: R=4 displaced keys shared by live lists across pools and LoadLimits; P0 succeeds on
    // the first upgrade and must read zero fallback slots or membership probes.
    drop(f.staff(&f.sized_a, &ids, &make_set()));
    let _ = take_restore_fallback_slot_reads();
    let _ = take_restore_membership_probes();
    let inspected = Arc::new(AtomicUsize::new(0));
    let inspected_cb = Arc::clone(&inspected);
    let _cand1 = on_restore_candidate(move |_| {
        inspected_cb.fetch_add(1, SeqCst);
    });
    let joiner = ready_worker("http://lazy-joiner:8000", MODEL);
    let join_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&joiner)]);
    let mut deferred = DeferredDrops::default();
    let (_, faults) = f.admitted.staffed_into(
        &f.sized_b,
        0,
        (&join_list, &[worker_id(&*joiner)], None, true),
        None,
        (&f.clock, f.now + Duration::from_secs(1)),
        &mut deferred,
    );
    drop(_cand1);
    let fallback_reads = take_restore_fallback_slot_reads();
    let membership_probes = take_restore_membership_probes();
    assert_eq!(faults, 0);
    assert_eq!(
        inspected.load(SeqCst),
        1,
        "first placement must inspect only the earliest shared list when its upgrade succeeds"
    );
    assert_eq!(
        fallback_reads, 0,
        "restoration must not read fallback slots upfront when the first candidate succeeds"
    );
    assert_eq!(
        membership_probes, 0,
        "restoration must not probe remaining memberships when the first candidate succeeds"
    );
    {
        let kept = f.admitted.kept.lock();
        for (id, w) in ids.iter().zip(&p0_workers) {
            assert!(kept.workers[&(*id, 0)].holds(w));
        }
    }
    drop(deferred);

    // Phase 2: expire P0, P1, P2 (all slots of plain pool 0) so every key advances from pool 0 to
    // pool 1 of the same LoadLimits (`plain`), winning before the later model `sized_a`.
    drop(f.staff(&f.sized_a, &ids, &make_set()));
    let expiring = RefCell::new(vec![
        (Arc::downgrade(&p0), Some(p0)),
        (Arc::downgrade(&p1), Some(p1)),
        (Arc::downgrade(&p2), Some(p2)),
    ]);
    let _ = take_restore_fallback_slot_reads();
    let _ = take_restore_membership_probes();
    inspected.store(0, SeqCst);
    let inspected_cb2 = Arc::clone(&inspected);
    let _cand2 = on_restore_candidate(move |_| {
        inspected_cb2.fetch_add(1, SeqCst);
    });
    let _up2 = on_restore_upgrade(move |list| {
        for (weak, hold) in expiring.borrow_mut().iter_mut() {
            if list.ptr_eq(weak) {
                drop(hold.take());
                break;
            }
        }
    });
    let (deferred2, faults2) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(2));
    drop((_cand2, _up2));
    let fallback_reads2 = take_restore_fallback_slot_reads();
    let membership_probes2 = take_restore_membership_probes();
    assert_eq!(faults2, 0);
    assert_eq!(
        inspected.load(SeqCst),
        4,
        "same-model pool fallback must inspect only P0, P1, P2, and plain pool 1"
    );
    assert_eq!(
        fallback_reads2, 12,
        "each of the 4 displaced keys should read one fallback slot per failed upgrade (4 x 3)"
    );
    assert_eq!(
        membership_probes2, 12,
        "each of the 4 displaced keys should scan its 3 memberships once on pool-0 exhaustion"
    );
    {
        let kept = f.admitted.kept.lock();
        for (id, w) in ids.iter().zip(&p_pool1_workers) {
            assert!(
                kept.workers[&(*id, 0)].holds(w),
                "pool 1 of the same LoadLimits must win before a later model"
            );
        }
    }
    drop(deferred2);

    // Phase 3: expire plain pool 1 and S0 (first slot of sized_a) so every key advances across
    // LoadLimits into sized_a -> S1.
    drop(f.staff(&f.sized_a, &ids, &make_set()));
    let expiring3 = RefCell::new(vec![
        (Arc::downgrade(&p_pool1), Some(p_pool1)),
        (Arc::downgrade(&s0), Some(s0)),
    ]);
    let _ = take_restore_fallback_slot_reads();
    let _ = take_restore_membership_probes();
    inspected.store(0, SeqCst);
    let inspected_cb3 = Arc::clone(&inspected);
    let _cand3 = on_restore_candidate(move |_| {
        inspected_cb3.fetch_add(1, SeqCst);
    });
    let _up3 = on_restore_upgrade(move |list| {
        for (weak, hold) in expiring3.borrow_mut().iter_mut() {
            if list.ptr_eq(weak) {
                drop(hold.take());
                break;
            }
        }
    });
    let (deferred3, faults3) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(3));
    drop((_cand3, _up3));
    let fallback_reads3 = take_restore_fallback_slot_reads();
    let membership_probes3 = take_restore_membership_probes();
    assert_eq!(faults3, 0);
    assert_eq!(
        inspected.load(SeqCst),
        3,
        "cursor fallback must inspect only plain pool 1, S0, and S1, never unrelated lists"
    );
    assert_eq!(
        fallback_reads3, 8,
        "each of the 4 displaced keys should read one fallback slot per failed upgrade (4 x 2)"
    );
    assert_eq!(
        membership_probes3, 8,
        "each of the 4 displaced keys should scan its 2 remaining memberships once"
    );
    {
        let kept = f.admitted.kept.lock();
        for (id, w) in ids.iter().zip(&s1_workers) {
            assert!(
                kept.workers[&(*id, 0)].holds(w),
                "cursor must advance from exhausted pool 1 into sized_a and restore from S1"
            );
        }
    }
    drop(deferred3);
    assert!(index_matches_bindings(&f.admitted));
}

#[test]
fn restore_orders_remaining_membership_groups_once_across_64_expired_memberships() {
    const GROUPS: usize = 64;
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "plain",
        (i32::MIN, -1),
        vec![queued_rule(5.0)],
        COUNT_ONLY,
        [0],
    );
    let clock = DecisionClock::new();
    let now = Instant::now();
    let limits: Vec<_> = (0..GROUPS)
        .map(|i| {
            admitted
                .load_limits(0, &format!("group-{i}"))
                .expect("group")
        })
        .collect();
    let join_limits = admitted.load_limits(0, "group-join").expect("join");

    let workers: Vec<Arc<dyn Worker>> = (0..GROUPS)
        .map(|_| ready_worker("http://linear-probe:8000", MODEL))
        .collect();
    let id = worker_id(&*workers[0]);
    let mut lists = vec![None; GROUPS];
    // Staff in reverse order so `held.of` is unsorted relative to `(at, pool)`.
    for i in (0..GROUPS).rev() {
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[i])]);
        admitted.staffed(&limits[i], 0, (&list, &[id], None), None, &clock, now);
        lists[i] = Some(list);
    }

    // Phase 1: fast path when the earliest group succeeds -> zero fallback reads or probes.
    let displacer: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://linear-probe:8000", MODEL)]);
    admitted.staffed(&limits[0], 0, (&displacer, &[id], None), None, &clock, now);
    drop(displacer);
    let _ = take_restore_fallback_slot_reads();
    let _ = take_restore_membership_probes();
    let (deferred1, faults1) = admitted.swept(&clock, now + Duration::from_secs(1));
    assert_eq!(faults1, 0);
    assert_eq!(take_restore_fallback_slot_reads(), 0);
    assert_eq!(
        take_restore_membership_probes(),
        0,
        "first-group restoration must not probe or sort remaining memberships"
    );
    assert!(admitted.kept.lock().workers[&(id, 0)].holds(&workers[0]));
    drop(deferred1);

    // Phase 2: expire the first 63 of 64 single-list memberships during first placement.
    let displacer2: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://linear-probe:8000", MODEL)]);
    admitted.staffed(
        &limits[0],
        0,
        (&displacer2, &[id], None),
        None,
        &clock,
        now + Duration::from_secs(2),
    );
    drop(displacer2);
    let expected_order: Vec<_> = lists
        .iter()
        .map(|list| Arc::downgrade(list.as_ref().expect("live list")))
        .collect();
    let expiring = RefCell::new(
        lists[..GROUPS - 1]
            .iter_mut()
            .map(|list| {
                let hold = list.take().expect("expiring list");
                (Arc::downgrade(&hold), Some(hold))
            })
            .collect::<Vec<_>>(),
    );
    let visited = Rc::new(RefCell::new(Vec::new()));
    let visited_cb = Rc::clone(&visited);
    let _ = take_restore_fallback_slot_reads();
    let _ = take_restore_membership_probes();
    let _cand = on_restore_candidate(move |list| {
        visited_cb.borrow_mut().push(list.clone());
    });
    let _up = on_restore_upgrade(move |list| {
        for (weak, hold) in expiring.borrow_mut().iter_mut() {
            if list.ptr_eq(weak) {
                drop(hold.take());
                break;
            }
        }
    });
    let joiner = ready_worker("http://linear-joiner:8000", MODEL);
    let join_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&joiner)]);
    let mut deferred2 = DeferredDrops::default();
    let (_, faults2) = admitted.staffed_into(
        &join_limits,
        0,
        (&join_list, &[worker_id(&*joiner)], None, true),
        None,
        (&clock, now + Duration::from_secs(3)),
        &mut deferred2,
    );
    drop((_cand, _up));
    let fallback_reads = take_restore_fallback_slot_reads();
    let membership_probes = take_restore_membership_probes();
    assert_eq!(faults2, 0);
    assert_eq!(fallback_reads, GROUPS - 1);
    assert_eq!(
        membership_probes, GROUPS,
        "exhausting 63 of 64 single-list memberships must probe memberships once (64), not O(M^2)"
    );
    let visited = visited.borrow();
    assert_eq!(visited.len(), GROUPS);
    for (got, want) in visited.iter().zip(&expected_order) {
        assert!(
            got.ptr_eq(want),
            "fallback groups must be visited in ascending (at, pool) order"
        );
    }
    assert!(
        admitted.kept.lock().workers[&(id, 0)].holds(&workers[GROUPS - 1]),
        "64th surviving membership must restore the displaced key"
    );
    drop(deferred2);
    assert!(index_matches_bindings(&admitted));
    drop(lists);
    drop(join_list);
}

#[test]
fn join_and_sweep_do_not_pin_unbound_workers_from_live_lists() {
    let f = PanicFixture::new();
    let superseded = ready_worker("http://no-pin-a:8000", MODEL);
    let outside_cut = ready_worker("http://no-pin-out:8000", MODEL);
    let dup_first = ready_worker("http://no-pin-a:8000", MODEL);
    let dup_second = ready_worker("http://no-pin-a:8000", MODEL);
    let other = ready_worker("http://no-pin-b:8000", MODEL);
    let id_a = worker_id(&*superseded);
    let id_out = worker_id(&*outside_cut);
    let id_b = worker_id(&*other);

    let _superseded_list = f.staff(&f.sized_a, &[id_a], &[Arc::clone(&superseded)]);
    let existing: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&outside_cut),
        Arc::clone(&dup_first),
        Arc::clone(&dup_second),
    ]);
    f.admitted.staffed(
        &f.sized_a,
        0,
        (&existing, &[id_out, id_a, id_a], Some(&[1, 2])),
        None,
        &f.clock,
        f.now,
    );

    let unrelated: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&other)]);
    let mut join_deferred = DeferredDrops::default();
    f.admitted.staffed_into(
        &f.sized_b,
        0,
        (&unrelated, &[id_b], None, true),
        None,
        (&f.clock, f.now + Duration::from_millis(10)),
        &mut join_deferred,
    );
    assert_eq!(
        join_deferred.workers.len(),
        0,
        "unrelated join must not pin unbound workers from other live lists"
    );

    let (sweep_deferred, faults) = f.admitted.swept(&f.clock, f.now + Duration::from_secs(1));
    assert_eq!(faults, 0);
    assert_eq!(
        sweep_deferred.workers.len(),
        0,
        "steady sweep must not pin unbound workers from live lists"
    );
}

#[test]
fn staffed_into_pools_pool_one_first_metadata_panic_commits_pool_zero() {
    let f = PanicFixture::new();
    let p0_first = ready_worker("http://two-pool-p0-first:8000", MODEL);
    let p0_second = ready_worker("http://two-pool-p0-second:8000", MODEL);
    let p1 = ready_worker("http://two-pool-p1:8000", MODEL);
    let id_0 = worker_id(&*p0_first);
    let id_1 = worker_id(&*p1);
    let l0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0_first), Arc::clone(&p0_second)]);
    let l1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p1)]);

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = arm_read_panic(&p1, ReadKind::Metadata { on_call: 1 }, &armed);
    let mut deferred = DeferredDrops::default();
    let mut committed = [false; 2];
    let pools = [
        Some((0, (&l0, None, &[id_0, id_0][..], None, 0))),
        Some((1, (&l1, None, &[id_1][..], None, 0))),
    ];
    let res = catch_unwind(AssertUnwindSafe(|| {
        f.admitted.staffed_into_pools(
            &f.plain,
            &pools,
            None,
            (&f.clock, f.now),
            &mut deferred,
            (|_| true, |p| committed[p] = true),
        );
    }));
    armed.store(false, SeqCst);

    assert!(res.is_err(), "pool 1 first metadata panic must unwind");
    assert_eq!(
        committed,
        [true, false],
        "pool 1 first metadata read must run inside join_pool catch_unwind so pool 0 commits"
    );
    let kept = f.admitted.kept.lock();
    let held_0 = kept.workers.get(&(id_0, 0)).expect("pool 0 worker bound");
    assert!(
        held_0.holds(&p0_second) && held_0.stands_in(&f.plain, 0),
        "pool 0 must commit the winning last duplicate"
    );
    assert!(!kept.workers.contains_key(&(id_1, 0)));
    drop(kept);
    assert!(index_matches_bindings(&f.admitted));
}
