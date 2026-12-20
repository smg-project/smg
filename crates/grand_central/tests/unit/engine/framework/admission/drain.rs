use std::{
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
};

use smg_worker::{
    runtime::StallReason,
    test_support::{count_worker_reads, without_runtime_state},
};

use super::*;
use crate::{engine::decision::Pair, tracking::Placed};

type ReadinessStep = Rc<dyn Fn(&dyn Worker)>;

thread_local! {
    static AT_THE_REJUDGE_CAS: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
    static AT_THE_READINESS: RefCell<Option<ReadinessStep>> = const { RefCell::new(None) };
}

pub(crate) fn run_the_rejudge_cas_step() {
    if let Some(mut step) = AT_THE_REJUDGE_CAS.with(RefCell::take) {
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
        Key::Seed(2),
        FIRST,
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
        Key::Seed(1),
        FIRST,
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
            Key::Seed(2),
            FIRST,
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
    assert!(!room
        .admitted
        .restated_status(Some(room.workers[1].url()), &room.clock, t1));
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
            .restated_status(Some(room.workers[1].url()), &room.clock, t2),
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
            .restated_status(Some(room.workers[1].url()), &room.clock, t1),
        "draining a worker on a sized pool frees no capacity and must not wake waiters"
    );
    assert!(!room.load_limits.open());
    assert_eq!(room.first(), (1.0, 1.0, 1));

    room.workers[1].set_status(WorkerStatus::Ready);
    let t2 = t1 + Duration::from_millis(5);
    assert!(
        room.admitted
            .restated_status(Some(room.workers[1].url()), &room.clock, t2),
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
        Key::Seed(1),
        FIRST,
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
        Key::Seed(3),
        FIRST,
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
                .restated_status(Some(room.workers[0].url()), &room.clock, t1);
            room.workers[0].set_status(WorkerStatus::Ready);
            let _ = room
                .admitted
                .restated_status(Some(room.workers[0].url()), &room.clock, t2);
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
