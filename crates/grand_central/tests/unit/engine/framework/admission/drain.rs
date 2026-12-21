use std::{
    future::Future,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        mpsc,
    },
    task::{Context, Poll, Waker},
    thread,
};

use parking_lot::Mutex;
use serde_json::json;
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    runtime::{published_word, StallReason},
    test_support::{count_worker_reads, without_runtime_state},
};

use super::{super::edges::tests::logged, *};
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        decision::Pair,
        in_process::{InProcess, WorkerLists},
        PlaceRequest, PublishedList, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::Placed,
};

type ReadinessStep = Rc<dyn Fn(&dyn Worker)>;

thread_local! {
    static AT_THE_REJUDGE_CAS: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AT_THE_READINESS: RefCell<Option<ReadinessStep>> = const { RefCell::new(None) };
}

pub(crate) fn run_the_rejudge_cas_step() {
    if let Some(step) = AT_THE_REJUDGE_CAS.with(RefCell::take) {
        step();
    }
}

pub(crate) fn run_the_readiness_step(worker: &dyn Worker) {
    if let Some(step) = AT_THE_READINESS.with(|slot| slot.borrow().clone()) {
        step(worker);
    }
}

struct ReadinessHookGuard;

impl Drop for ReadinessHookGuard {
    fn drop(&mut self) {
        AT_THE_READINESS.with(|slot| *slot.borrow_mut() = None);
    }
}

fn on_readiness(step: impl Fn(&dyn Worker) + 'static) -> ReadinessHookGuard {
    AT_THE_READINESS.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    ReadinessHookGuard
}

fn enforced_room(limit: f64, workers: usize) -> (Room, Arc<DispatchCredit>, Instant) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], limit, Some(&tally))
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let room = room_holding(hold, |_| vec![rule], workers);
    let start = Instant::now();
    let reports: Vec<_> = (0..workers).map(|at| (at, 0)).collect();
    room.staffed(&room.loads(&reports, start), start);
    (room, tally, start)
}

#[test]
fn rejudged_on_draining_worker_does_not_open_pool_room_or_clear_not_ready() {
    let (room, tally, start) = enforced_room(1.0, 2);
    assert!(room.load_limits.open());
    assert_eq!(room.first(), (0.0, 2.0, 2));

    assert!(room.pick(1, 0, Part::default()));
    assert!(room.pick(2, 1, Part::default()));
    assert!(!room.load_limits.open(), "both workers saturated");

    let t1 = start + Duration::from_millis(10);
    room.send(&tally, 1, 0, t1);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(2)),
        (FIRST, false),
        (room.ids[1], 0),
        (Part::default(), None)
    ));

    room.workers[1].set_status(WorkerStatus::Draining);
    room.end(&tally, 1, 0, t1);
    room.admitted.ended_on((room.ids[1], 0));

    assert!(
        !room.load_limits.open(),
        "draining worker completing work must not reopen PoolRoom::free"
    );
    assert_eq!(
        room.first(),
        (1.0, 1.0, 1),
        "draining worker must be marked NOT_READY and excluded from usage and counted workers"
    );

    let t2 = t1 + Duration::from_millis(10);
    room.send(&tally, 0, 0, t2);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(1)),
        (FIRST, false),
        (room.ids[0], 0),
        (Part::default(), None)
    ));
    room.end(&tally, 0, 0, t2);
    room.admitted.ended_on((room.ids[0], 0));
    assert!(
        room.load_limits.open(),
        "surviving ready worker completing work reopens PoolRoom::free"
    );
}

#[test]
fn rejudged_on_idle_draining_worker_closes_pool_room() {
    let (room, _, _) = enforced_room(1.0, 2);
    assert!(room.pick(1, 0, Part::default()));
    assert!(
        room.load_limits.open(),
        "idle worker 1 still holds free room"
    );

    room.workers[1].set_status(WorkerStatus::Draining);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[1], 0))
        .expect("worker 1 is a member");
    assert!(!member.rejudged());

    assert!(
        !room.load_limits.open(),
        "rejudging a non-routable idle worker must mark NOT_READY and close PoolRoom::free"
    );
    assert_eq!(
        room.first(),
        (1.0, 1.0, 1),
        "NOT_READY worker must be excluded from usage aggregation as well as worker count"
    );
}

#[test]
fn rejudged_on_not_ready_and_failed_workers_does_not_open_pool_room() {
    for status in [WorkerStatus::NotReady, WorkerStatus::Failed] {
        let (room, tally, start) = enforced_room(1.0, 2);
        assert!(room.pick(1, 0, Part::default()));
        assert!(room.pick(2, 1, Part::default()));
        assert!(!room.load_limits.open());

        let t1 = start + Duration::from_millis(10);
        room.send(&tally, 1, 0, t1);
        assert!(room.admitted.sent_booked(
            (0, Key::Seed(2)),
            (FIRST, false),
            (room.ids[1], 0),
            (Part::default(), None)
        ));

        room.workers[1].set_status(status);
        room.end(&tally, 1, 0, t1);
        room.admitted.ended_on((room.ids[1], 0));

        assert!(
            !room.load_limits.open(),
            "{status:?} worker must not reopen PoolRoom::free"
        );
        assert_eq!(
            room.first(),
            (1.0, 1.0, 1),
            "{status:?} worker must not stay counted or included in usage"
        );
    }
}

#[test]
fn restated_url_closes_draining_worker_and_reopens_ready_worker() {
    let (room, _, start) = enforced_room(1.0, 2);
    assert!(room.pick(1, 0, Part::default()));
    assert!(room.load_limits.open());
    assert_eq!(room.first(), (1.0, 2.0, 2));

    room.workers[1].set_status(WorkerStatus::Draining);
    let t1 = start + Duration::from_millis(5);
    assert!(
        !room
            .admitted
            .restated_status(Some(room.workers[1].url()), room.clock.micros(t1))
            .0
    );
    assert!(
        !room.load_limits.open(),
        "restated_status must close PoolRoom::free immediately on drain"
    );
    assert_eq!(room.first(), (1.0, 1.0, 1));

    room.load_limits.waits(true);
    room.workers[1].set_status(WorkerStatus::Ready);
    let t2 = t1 + Duration::from_millis(5);
    assert!(
        room.admitted
            .restated_status(Some(room.workers[1].url()), room.clock.micros(t2))
            .0,
        "returning worker to Ready while waiters exist must report reopen"
    );
    room.load_limits.waits(false);
    assert!(room.load_limits.open());
    assert_eq!(room.first(), (1.0, 2.0, 2));
}

#[test]
fn restated_url_on_sized_pool_does_not_wake_waiters_on_drain_and_wakes_on_ready() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let hold = measure::sizing(Hold {
        enforce: true,
        ..COUNT_ONLY
    });
    let room = room_holding(hold, |_| vec![rule], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    assert!(room.pick(1, 0, Part::default()));
    room.load_limits.waits(true);

    room.workers[1].set_status(WorkerStatus::Draining);
    let t1 = start + Duration::from_millis(5);
    assert!(
        !room
            .admitted
            .restated_status(Some(room.workers[1].url()), room.clock.micros(t1))
            .0,
        "draining a worker on a sized pool frees no capacity and must not wake waiters"
    );
    assert!(!room.load_limits.open());
    assert_eq!(room.first(), (1.0, 1.0, 1));

    room.workers[1].set_status(WorkerStatus::Ready);
    let t2 = t1 + Duration::from_millis(5);
    assert!(
        room.admitted
            .restated_status(Some(room.workers[1].url()), room.clock.micros(t2))
            .0,
        "returning a worker to Ready on a sized pool must still wake waiting tickets"
    );
    room.load_limits.waits(false);
    assert!(room.load_limits.open());
    assert_eq!(room.first(), (1.0, 2.0, 2));
}

#[test]
fn rejudged_invalidates_cached_ready_word_when_worker_drains() {
    let (room, tally, start) = enforced_room(1.0, 2);
    // Warm up one rejudge while Ready so `ready_word` caches the published word.
    assert!(room.pick(1, 1, Part::default()));
    let t1 = start + Duration::from_millis(5);
    room.send(&tally, 1, 0, t1);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(1)),
        (FIRST, false),
        (room.ids[1], 0),
        (Part::default(), None)
    ));
    room.end(&tally, 1, 0, t1);
    room.admitted.ended_on((room.ids[1], 0));
    assert!(room.load_limits.open());

    assert!(room.pick(2, 0, Part::default()));
    assert!(room.pick(3, 1, Part::default()));
    assert!(!room.load_limits.open());
    let t2 = t1 + Duration::from_millis(5);
    room.send(&tally, 1, 0, t2);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(3)),
        (FIRST, false),
        (room.ids[1], 0),
        (Part::default(), None)
    ));

    room.workers[1].set_status(WorkerStatus::Draining);
    room.end(&tally, 1, 0, t2);
    room.admitted.ended_on((room.ids[1], 0));
    assert!(
        !room.load_limits.open(),
        "draining after a warm ready_word cache must still mark NOT_READY"
    );
    assert_eq!(room.first(), (1.0, 1.0, 1));
}

#[test]
fn rejudged_reconciles_stale_not_ready_after_aba_restate_across_cas() {
    let (room, _, start) = enforced_room(2.0, 1);
    let room: &'static Room = Box::leak(Box::new(room));
    assert!(room.load_limits.open());
    assert_eq!(room.first(), (0.0, 2.0, 1));

    // Worker drains before the under-limit release reads readiness, then completes a full
    // Draining -> Ready restate cycle right before the release's CAS so `over` returns to 0.
    room.workers[0].set_status(WorkerStatus::Draining);
    let t1 = start + Duration::from_millis(5);
    let t2 = t1 + Duration::from_millis(5);
    AT_THE_REJUDGE_CAS.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let _ = room
                .admitted
                .restated_status(Some(room.workers[0].url()), room.clock.micros(t1));
            room.workers[0].set_status(WorkerStatus::Ready);
            let _ = room
                .admitted
                .restated_status(Some(room.workers[0].url()), room.clock.micros(t2));
        }));
    });

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0 is a member");
    let _ = member.rejudged();

    assert!(
        room.load_limits.open(),
        "stale drain CAS across a completed Ready restate must reconcile and keep PoolRoom::free open"
    );
    assert_eq!(
        room.first(),
        (0.0, 2.0, 1),
        "reconciled Ready worker must remain counted with full capacity"
    );
}

#[test]
fn rejudged_reconciles_recovered_worker_after_transient_liveness_veto() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let room = room_holding(hold, |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert!(room.load_limits.open());

    let g1 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
    let g2 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
    assert!(!room.load_limits.open(), "2/2 in-flight saturates worker");

    assert!(room.workers[0].set_stall(Some(StallReason::Wedged)));
    drop(g1);
    assert!(
        !room.load_limits.open(),
        "release while stalled marks NOT_READY and keeps admission closed"
    );
    assert_eq!(room.first(), (0.0, 0.0, 0));

    // Also run a full restate while stalled so `Held::restate` sees `!ready`; recovery via
    // lock-free `rejudged` must still preserve the worker's usage ceiling.
    room.admitted
        .swept(&room.clock, start + Duration::from_millis(5));
    assert_eq!(room.first(), (0.0, 0.0, 0));

    assert!(room.workers[0].set_stall(None));
    drop(g2);
    assert!(
        room.load_limits.open(),
        "release after liveness veto clears must reconcile NOT_READY and reopen admission"
    );
    assert_eq!(room.first(), (0.0, 2.0, 1));
}

#[test]
fn routable_slow_does_not_read_worker_load_via_default_routing_state() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let load_reads = Arc::new(AtomicUsize::new(0));
    let w: Arc<dyn Worker> = without_runtime_state(count_worker_reads(
        ready_worker("http://worker-0:8000", MODEL),
        Arc::clone(&load_reads),
    ));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    let ids = vec![worker_id(&*w)];
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        &clock,
        start,
    );

    load_reads.store(0, SeqCst);
    let member = admitted
        .member_of(&load_limits, 0, (ids[0], 0))
        .expect("worker member");
    let _ = member.rejudged();
    assert_eq!(
        load_reads.load(SeqCst),
        0,
        "readiness recheck must not call Worker::load via default routing_state()"
    );
}

#[test]
fn readiness_panic_on_prefill_unbook_is_contained_and_releases_decode() {
    let prefill_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let decode_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let prefill_rule = LoadLimitRule {
        role: "prefill",
        pool: 0,
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&prefill_tally))
    };
    let decode_rule = LoadLimitRule {
        role: "decode",
        pool: 1,
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&decode_tally))
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "pair",
        (i32::MIN, -1),
        vec![prefill_rule, decode_rule],
        hold,
        [0],
    );
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let clock = DecisionClock::new();
    let start = Instant::now();

    let prefill: Arc<dyn Worker> =
        without_runtime_state(ready_worker("http://prefill-0:8000", MODEL));
    let decode = ready_worker("http://decode-0:8000", MODEL);
    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let prefill_ids = vec![worker_id(&*prefill)];
    let decode_ids = vec![worker_id(&*decode)];
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&prefills, &prefill_ids, None),
        Some(&empty),
        &clock,
        start,
    );
    admitted.staffed(
        &load_limits,
        1,
        (&decodes, &decode_ids, None),
        Some(&empty),
        &clock,
        start,
    );

    let target = Target {
        id: prefill_ids[0],
        pair: Some(Pair {
            decode_id: decode_ids[0],
            ..Pair::default()
        }),
        ..Target::default()
    };
    assert!(admitted.record(
        Key::Seed(1),
        &load_limits,
        Part::default(),
        FIRST | DECODES,
        &target
    ));
    assert_eq!(load_limits.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(load_limits.pools[1].free[0].load(SeqCst), 0);

    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let prefill_url = prefill.url().to_owned();
    let _hook = on_readiness(move |worker| {
        if armed_cb.load(SeqCst) && worker.url() == prefill_url {
            panic_any("prefill readiness read panicked");
        }
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.unbook(Key::Seed(1), FIRST | DECODES);
    }));
    assert!(
        unwound.is_ok(),
        "readiness panic during prefill release must be contained locally"
    );
    assert_eq!(
        load_limits.pools[1].free[0].load(SeqCst),
        1,
        "decode charge must still be released when prefill readiness panics"
    );
}

#[test]
fn recheck_unobservable_in_flight_does_not_call_routing_state_or_health() {
    let reads = Arc::new(AtomicUsize::new(0));
    let w = count_worker_reads(
        without_runtime_state(ready_worker("http://worker-0:8000", MODEL)),
        Arc::clone(&reads),
    );
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let ids = vec![worker_id(&*w)];
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        &clock,
        start,
    );

    reads.store(0, SeqCst);
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert_eq!(
        reads.load(SeqCst),
        2,
        "unobservable fallback scan must only read load (2 reads: rule + after), not published_available/routing_state"
    );
}

#[test]
fn stale_mixed_pool_scan_does_not_probe_draining_observable_worker() {
    let reads = Arc::new(AtomicUsize::new(0));
    let observable = ready_worker("http://worker-0:8000", MODEL);
    let unobservable = count_worker_reads(
        without_runtime_state(ready_worker("http://worker-1:8000", MODEL)),
        Arc::clone(&reads),
    );
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&observable), unobservable]);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        &clock,
        start,
    );

    observable.set_status(WorkerStatus::Draining);
    let _ = admitted.restated_status(
        Some(observable.url()),
        clock.micros(start + Duration::from_millis(5)),
    );
    load_limits.mark_unobservable_stale();

    let readiness_probes = Arc::new(AtomicUsize::new(0));
    let probes_cb = Arc::clone(&readiness_probes);
    let _hook = on_readiness(move |_| {
        probes_cb.fetch_add(1, SeqCst);
    });
    reads.store(0, SeqCst);

    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert_eq!(
        readiness_probes.load(SeqCst),
        0,
        "stale mixed-pool scan must not probe previously NOT_READY observable workers"
    );
    assert_eq!(reads.load(SeqCst), 2);
}

#[test]
fn recheck_unobservable_does_not_reopen_draining_worker_before_status_event() {
    let survivor = ready_worker("http://worker-0:8000", MODEL);
    let unobservable = without_runtime_state(ready_worker("http://worker-1:8000", MODEL));
    let workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&survivor), Arc::clone(&unobservable)]);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        &clock,
        start,
    );

    let g0 = Placed::from(Arc::clone(&survivor)).guard(None);
    let g1 = Placed::from(Arc::clone(&unobservable)).guard(None);
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert!(!load_limits.open(), "both workers saturated");

    let readiness_probes = Arc::new(AtomicUsize::new(0));
    let probes_cb = Arc::clone(&readiness_probes);
    let _hook = on_readiness(move |_| {
        probes_cb.fetch_add(1, SeqCst);
    });
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert_eq!(
        readiness_probes.load(SeqCst),
        0,
        "steady-state saturated fallback scan must not probe readiness"
    );

    // Worker 1 starts draining and drops its classic guard before StatusChanged is consumed.
    unobservable.set_status(WorkerStatus::Draining);
    drop(g1);
    assert!(
        !admitted.recheck_unobservable_in_flight(&load_limits),
        "draining unobservable worker dropping its guard must not report reopen"
    );
    assert!(
        !load_limits.open(),
        "draining unobservable worker must not reopen admission before StatusChanged"
    );
    let mut usage = None;
    admitted.uses(|u| {
        usage = usage.or(Some((u.used, u.ceiling, u.workers)));
    });
    assert_eq!(
        usage,
        Some((1.0, 1.0, 1)),
        "draining unobservable worker must be marked NOT_READY and excluded from usage"
    );

    readiness_probes.store(0, SeqCst);
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert_eq!(
        readiness_probes.load(SeqCst),
        0,
        "subsequent fallback scans on NOT_READY unobservable worker must stay load-only"
    );
    drop(g0);
}

#[test]
fn rejudged_raced_readiness_clear_keeps_draining_worker_closed_while_restate_runs() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let room = room_holding(hold, |_| vec![rule], 1);
    let room: &'static Room = Box::leak(Box::new(room));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);

    let g1 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
    let g2 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
    assert!(room.workers[0].set_stall(Some(StallReason::Wedged)));
    drop(g1);
    assert!(!room.load_limits.open());
    assert_eq!(room.first(), (0.0, 0.0, 0));

    // Recover from stall so rejudged attempts to clear NOT_READY, then start a Draining
    // restate right before the CAS and hold it mid-turn (odd restating generation).
    assert!(room.workers[0].set_stall(None));
    let (odd_tx, odd_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let handle_slot: Arc<Mutex<Option<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let handle_cb = Arc::clone(&handle_slot);
    let t1 = start + Duration::from_millis(5);
    AT_THE_REJUDGE_CAS.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            room.workers[0].set_status(WorkerStatus::Draining);
            let h = thread::spawn(move || {
                look::at_the_look(move || {
                    odd_tx.send(()).expect("signal odd generation");
                    resume_rx.recv().expect("resume drain restate");
                });
                let _ = room
                    .admitted
                    .restated_status(Some(room.workers[0].url()), room.clock.micros(t1));
            });
            *handle_cb.lock() = Some(h);
            odd_rx.recv().expect("drain restate holds odd turn");
        }));
    });

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0 member");
    assert!(!member.rejudged());
    assert!(
        !room.load_limits.open(),
        "raced readiness clear must not open PoolRoom::free while drain restate is still running"
    );
    assert_eq!(
        room.load_limits.pools[0].free[0].load(SeqCst),
        0,
        "PoolRoom::free must stay 0 while drain restate is still running"
    );
    assert_eq!(
        room.load_limits.counted[0].load(SeqCst),
        0,
        "draining worker must stay uncounted while drain restate is still running"
    );

    resume_tx.send(()).expect("release drain restate");
    handle_slot
        .lock()
        .take()
        .expect("restate thread")
        .join()
        .expect("restate joined");
    assert!(!room.load_limits.open());
    assert_eq!(room.first(), (0.0, 0.0, 0));

    // Verify liveness: when the concurrent restate is for a Ready worker, finishing the
    // restate reconciles and reopens capacity via the deferred rejudge handoff.
    room.workers[0].set_status(WorkerStatus::Ready);
    let (odd_tx, odd_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let handle_cb = Arc::clone(&handle_slot);
    let t2 = t1 + Duration::from_millis(5);
    AT_THE_REJUDGE_CAS.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let h = thread::spawn(move || {
                look::at_the_look(move || {
                    odd_tx.send(()).expect("signal odd generation");
                    resume_rx.recv().expect("resume ready restate");
                });
                let _ = room
                    .admitted
                    .restated_status(Some(room.workers[0].url()), room.clock.micros(t2));
            });
            *handle_cb.lock() = Some(h);
            odd_rx.recv().expect("ready restate holds odd turn");
        }));
    });
    let _ = member.rejudged();
    assert!(
        room.load_limits.open(),
        "ready worker racing a routine restate must stay open while the restate runs"
    );
    resume_tx.send(()).expect("release ready restate");
    handle_slot
        .lock()
        .take()
        .expect("ready restate thread")
        .join()
        .expect("ready restate joined");
    assert!(
        room.load_limits.open(),
        "ready worker must reopen once concurrent restate finishes its deferred rejudge"
    );
    assert_eq!(room.first(), (1.0, 2.0, 1));
    drop(g2);
}

#[test]
fn lag_recovery_is_load_free_and_isolates_worker_panics() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = || LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(2);
    admitted.admit("other", (i32::MIN, -1), vec![rule()], hold, [0]);
    admitted.admit("batch", (i32::MIN, -1), vec![rule()], hold, [1]);
    let admitted: &'static Admitted = Box::leak(Box::new(admitted));
    let other_limits = admitted.load_limits(0, MODEL).expect("other admission");
    let batch_limits = admitted.load_limits(1, MODEL).expect("batch admission");

    let load_reads = Arc::new(AtomicUsize::new(0));
    let w0: Arc<dyn Worker> = without_runtime_state(count_worker_reads(
        ready_worker("http://worker-0:8000", MODEL),
        Arc::clone(&load_reads),
    ));
    let w1 = ready_worker("http://worker-1:8000", MODEL);
    let list0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
    let ids0 = vec![worker_id(&*w0)];
    let ids1 = vec![worker_id(&*w1)];
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &other_limits,
        0,
        (&list0, &ids0, None),
        Some(&empty),
        &clock,
        start,
    );
    admitted.staffed(
        &batch_limits,
        0,
        (&list1, &ids1, None),
        Some(&empty),
        &clock,
        start,
    );

    // Phase 1: lag recovery must not call Worker::load via default routing_state().
    w1.set_status(WorkerStatus::Draining);
    let t1 = start + Duration::from_millis(5);
    let _ = admitted.restated_status(Some(w1.url()), clock.micros(t1));
    assert!(!batch_limits.open());
    batch_limits.waits(true);
    w1.set_status(WorkerStatus::Ready);
    load_reads.store(0, SeqCst);
    let t2 = t1 + Duration::from_millis(5);
    assert_eq!(admitted.restated_status(None, clock.micros(t2)), (true, 0));
    batch_limits.waits(false);
    assert_eq!(
        load_reads.load(SeqCst),
        0,
        "lag recovery must use load-free readiness check rather than default routing_state()"
    );
    assert!(batch_limits.open());

    // Phase 2: a panic inside one worker's restate must be isolated with unlocked payload
    // drop so the other admission still reconciles and publishes its latch.
    w0.set_status(WorkerStatus::Draining);
    w1.set_status(WorkerStatus::Draining);
    let t3 = t2 + Duration::from_millis(5);
    let _ = admitted.restated_status(None, clock.micros(t3));
    assert!(!other_limits.open());
    assert!(!batch_limits.open());
    other_limits.waits(true);
    batch_limits.waits(true);
    w0.set_status(WorkerStatus::Ready);
    w1.set_status(WorkerStatus::Ready);

    struct UnlockedPayload {
        admitted: &'static Admitted,
        dropped_unlocked: Arc<AtomicBool>,
    }
    impl Drop for UnlockedPayload {
        fn drop(&mut self) {
            assert!(
                !self.admitted.kept.is_locked(),
                "panic payload must drop after kept unlocks"
            );
            self.dropped_unlocked.store(true, SeqCst);
        }
    }

    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    let dropped_cb = Arc::clone(&dropped_unlocked);
    look::at_the_look(move || {
        panic_any(UnlockedPayload {
            admitted,
            dropped_unlocked: dropped_cb,
        });
    });
    let t4 = t3 + Duration::from_millis(5);
    let res = catch_unwind(AssertUnwindSafe(|| {
        admitted.restated_status(None, clock.micros(t4))
    }));
    other_limits.waits(false);
    batch_limits.waits(false);
    assert!(
        matches!(res, Ok((true, 1))),
        "lag recovery must isolate one worker's restate panic and finish remaining admissions"
    );
    assert!(
        other_limits.open() || batch_limits.open(),
        "the surviving admission must reconcile and publish its latch"
    );
    assert!(
        dropped_unlocked.load(SeqCst),
        "caught panic payload must drop after kept releases"
    );

    // Phase 3: a panic inside one worker's readiness probe must also be isolated and
    // allow the other admission to recover.
    w1.set_status(WorkerStatus::Draining);
    let t5 = t4 + Duration::from_millis(5);
    let _ = admitted.restated_status(Some(w1.url()), clock.micros(t5));
    assert!(!batch_limits.open());
    batch_limits.waits(true);
    w1.set_status(WorkerStatus::Ready);

    let probe_dropped = Arc::new(AtomicBool::new(false));
    let probe_cb = Arc::clone(&probe_dropped);
    let w0_url = w0.url().to_owned();
    let _hook = on_readiness(move |worker| {
        if worker.url() == w0_url {
            panic_any(UnlockedPayload {
                admitted,
                dropped_unlocked: Arc::clone(&probe_cb),
            });
        }
    });
    let t6 = t5 + Duration::from_millis(5);
    let res = catch_unwind(AssertUnwindSafe(|| {
        admitted.restated_status(None, clock.micros(t6))
    }));
    batch_limits.waits(false);
    assert!(
        matches!(res, Ok((true, 1))),
        "lag recovery must isolate one worker's readiness panic"
    );
    assert!(
        batch_limits.open(),
        "batch admission must reopen and publish latch despite unrelated worker readiness panic"
    );
    assert!(
        probe_dropped.load(SeqCst),
        "readiness panic payload must drop after kept unlocks"
    );
}

#[test]
fn stale_mixed_pool_scan_closes_idle_draining_observable_worker_before_lifting_hold() {
    let observable = ready_worker("http://worker-0:8000", MODEL);
    let unobservable = without_runtime_state(ready_worker("http://worker-1:8000", MODEL));
    let workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&observable), Arc::clone(&unobservable)]);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        &clock,
        start,
    );

    let g1 = Placed::from(Arc::clone(&unobservable)).guard(None);
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert!(
        load_limits.open(),
        "idle observable worker provides 1 free slot"
    );

    let observable_member = admitted
        .member_of(&load_limits, 0, (ids[0], 0))
        .expect("observable member");
    let cached_word = observable_member.ready_word.load(SeqCst);
    assert_ne!(
        cached_word, 0,
        "staffed ready observable worker must cache published_word"
    );
    let readiness_probes = Arc::new(AtomicUsize::new(0));
    let probes_cb = Arc::clone(&readiness_probes);
    let _hook = on_readiness(move |_| {
        probes_cb.fetch_add(1, SeqCst);
    });
    load_limits.mark_unobservable_stale();
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    if published_word() == cached_word {
        assert_eq!(
            readiness_probes.load(SeqCst),
            0,
            "stale scan on unchanged ready observable worker must use cached published_word"
        );
    }
    assert!(load_limits.open());

    load_limits.mark_unobservable_stale();
    observable.set_status(WorkerStatus::Draining);
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert!(
        !load_limits.open(),
        "stale mixed-pool recovery must close idle draining observable worker before lifting hold"
    );
    assert_eq!(load_limits.pools[0].free[0].load(SeqCst), 0);
    let mut usage = None;
    admitted.uses(|u| {
        usage = usage.or(Some((u.used, u.ceiling, u.workers)));
    });
    assert_eq!(usage, Some((1.0, 1.0, 1)));
    drop(g1);
}

#[test]
fn unobservable_worker_reopens_after_transient_breaker_veto_and_second_guard_release() {
    let raw = ready_worker("http://worker-0:8000", MODEL);
    let unobservable = without_runtime_state(Arc::clone(&raw));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unobservable)]);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let ids = vec![worker_id(&*unobservable)];
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        &clock,
        start,
    );

    let g1 = Placed::from(Arc::clone(&unobservable)).guard(None);
    let g2 = Placed::from(Arc::clone(&unobservable)).guard(None);
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert!(!load_limits.open(), "worker saturated at limit 2");

    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        raw.record_circuit_breaker_outcome(false);
    }
    assert!(!unobservable.circuit_breaker_can_execute());
    drop(g1);
    assert!(!admitted.recheck_unobservable_in_flight(&load_limits));
    assert!(!load_limits.open());
    let mut usage = None;
    admitted.uses(|u| {
        usage = usage.or(Some((u.used, u.ceiling, u.workers)));
    });
    assert_eq!(usage, Some((0.0, 0.0, 0)));

    raw.reset_circuit_breaker();
    assert!(unobservable.circuit_breaker_can_execute());
    drop(g2);
    assert!(
        admitted.recheck_unobservable_in_flight(&load_limits),
        "releasing second guard after breaker recovery must clear NOT_READY and reopen unobservable worker"
    );
    assert!(load_limits.open());
    let mut recovered = None;
    admitted.uses(|u| {
        recovered = recovered.or(Some((u.used, u.ceiling, u.workers)));
    });
    assert_eq!(recovered, Some((0.0, 2.0, 1)));

    let readiness_probes = Arc::new(AtomicUsize::new(0));
    let probes_cb = Arc::clone(&readiness_probes);
    let _hook = on_readiness(move |_| {
        probes_cb.fetch_add(1, SeqCst);
    });
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert_eq!(readiness_probes.load(SeqCst), 0);
}

#[test]
fn sized_pool_unobservable_drops_skip_readiness_without_waiters_and_bound_with_waiters() {
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from(
        (0..4)
            .map(|i| without_runtime_state(ready_worker(&format!("http://worker-{i}:8000"), MODEL)))
            .collect::<Vec<_>>(),
    );
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 4.0, None)
    };
    let hold = measure::sizing(Hold {
        enforce: true,
        ..COUNT_ONLY
    });
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        &clock,
        start,
    );

    let guards: Vec<_> = workers
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    drop(guards);

    let readiness_probes = Arc::new(AtomicUsize::new(0));
    let probes_cb = Arc::clone(&readiness_probes);
    let _hook = on_readiness(move |_| {
        probes_cb.fetch_add(1, SeqCst);
    });
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    assert_eq!(
        readiness_probes.load(SeqCst),
        0,
        "sized-pool unobservable drops without waiters must not probe readiness"
    );

    let guards: Vec<_> = workers
        .iter()
        .map(|w| Placed::from(Arc::clone(w)).guard(None))
        .collect();
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    drop(guards);
    load_limits.waits(true);
    readiness_probes.store(0, SeqCst);
    assert!(admitted.recheck_unobservable_in_flight(&load_limits));
    load_limits.waits(false);
    assert_eq!(
        readiness_probes.load(SeqCst),
        1,
        "sized-pool unobservable drops with waiters must probe at most one ready worker per pool"
    );
}

#[tokio::test]
async fn failed_status_restate_closes_draining_worker_warns_and_counts_upkeep_fault() {
    let mut document = PolicySpec::preset("round_robin").expect("preset");
    document.generation = 2;
    let written = json!({
        "load_limits": {
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.requests" }],
                "reopen_at_percent": 100
            }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]
        }
    });
    let admission: Admission = serde_json::from_value(written).expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let admitted = Arc::clone(spec.engine().admitted().expect("admitted"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let w0 = ready_worker("http://worker-0:8000", MODEL);
    let w1 = ready_worker("http://user:secret@worker-1:8000/v1?token=topsecret", MODEL);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    req.priority = -100;
    let placed = engine.place(&req).expect("first worker is free");
    let draining = if placed.worker.url() == w0.url() {
        Arc::clone(&w1)
    } else {
        Arc::clone(&w0)
    };
    let draining_redacted = draining.redacted_url().to_owned();
    draining.set_status(WorkerStatus::Draining);

    struct CheckUnlocked {
        admitted: Arc<Admitted>,
        dropped_unlocked: Arc<AtomicBool>,
    }
    impl Drop for CheckUnlocked {
        fn drop(&mut self) {
            assert!(!self.admitted.kept.is_locked());
            self.dropped_unlocked.store(true, SeqCst);
        }
    }

    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    let dropped_cb = Arc::clone(&dropped_unlocked);
    let admitted_cb = Arc::clone(&admitted);
    look::at_the_look(move || {
        panic_any(CheckUnlocked {
            admitted: admitted_cb,
            dropped_unlocked: dropped_cb,
        });
    });

    let now = Instant::now();
    let log = logged(|| {
        engine.status_changed(Some(draining.url()), now);
    });
    assert!(
        dropped_unlocked.load(SeqCst),
        "failed status restate payload must drop after kept unlocks"
    );
    assert_eq!(
        engine.upkeep_faults(),
        1,
        "failed status restate must record an upkeep fault"
    );
    assert!(
        log.contains("worker status restate panicked") && log.contains(&draining_redacted),
        "failed status restate must warn with redacted url after unlock: {log}"
    );
    assert!(!log.contains("secret") && !log.contains("topsecret"));

    let mut second = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    second.priority = -100;
    let Err(Unplaced::Held(ticket)) = engine.place(&second) else {
        panic!("failed status restate must close draining worker membership until retry");
    };
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Pending);

    draining.set_status(WorkerStatus::Ready);
    engine.status_changed(Some(draining.url()), now + Duration::from_millis(5));
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "retrying status restate after recovery must reopen membership and wake waiters"
    );
    drop(placed);
}

#[test]
fn recheck_unobservable_defers_readiness_and_load_panic_drops_until_unlocked() {
    let unobservable = without_runtime_state(ready_worker("http://worker-0:8000", MODEL));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unobservable)]);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let admitted: &'static Admitted = Box::leak(Box::new(admitted));
    let load_limits = admitted.load_limits(0, MODEL).expect("admission is on");
    let ids = vec![worker_id(&*unobservable)];
    let clock: &'static DecisionClock = Box::leak(Box::new(DecisionClock::new()));
    let start = Instant::now();
    let empty = LoadSnapshot::default();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &ids, None),
        Some(&empty),
        clock,
        start,
    );

    struct ReenterSwept {
        admitted: &'static Admitted,
        clock: &'static DecisionClock,
        at: Instant,
        reentered: Arc<AtomicBool>,
    }
    impl Drop for ReenterSwept {
        fn drop(&mut self) {
            assert!(
                !self.admitted.kept.is_locked(),
                "panic payload must drop after kept unlocks"
            );
            let _ = self.admitted.swept(self.clock, self.at);
            self.reentered.store(true, SeqCst);
        }
    }

    let g1 = Placed::from(Arc::clone(&unobservable)).guard(None);
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    drop(g1);
    let ready_reentered = Arc::new(AtomicBool::new(false));
    let ready_cb = Arc::clone(&ready_reentered);
    let ready_armed = Arc::new(AtomicBool::new(true));
    let ready_armed_cb = Arc::clone(&ready_armed);
    let t1 = start + Duration::from_millis(5);
    let _ready_hook = on_readiness(move |_| {
        if ready_armed_cb.swap(false, SeqCst) {
            panic_any(ReenterSwept {
                admitted,
                clock,
                at: t1,
                reentered: Arc::clone(&ready_cb),
            });
        }
    });
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    drop(_ready_hook);
    assert!(
        ready_reentered.load(SeqCst),
        "readiness panic payload in recheck_unobservable_in_flight must run after kept unlocks without deadlocking"
    );

    let load_reentered = Arc::new(AtomicBool::new(false));
    let load_cb = Arc::clone(&load_reentered);
    let load_armed = Arc::new(AtomicBool::new(true));
    let load_armed_cb = Arc::clone(&load_armed);
    let t2 = t1 + Duration::from_millis(5);
    let _load_hook = load_panics::on_worker_load(move |_| {
        if load_armed_cb.swap(false, SeqCst) {
            panic_any(ReenterSwept {
                admitted,
                clock,
                at: t2,
                reentered: Arc::clone(&load_cb),
            });
        }
    });
    let _ = admitted.recheck_unobservable_in_flight(&load_limits);
    drop(_load_hook);
    assert!(
        load_reentered.load(SeqCst),
        "load panic payload in recheck_unobservable_in_flight must run after kept unlocks without deadlocking"
    );
}
