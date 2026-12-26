use std::{
    panic::panic_any,
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig},
    identity::{
        basic::{BasicWorker, Worker, WorkerLoadGuard},
        builder::BasicWorkerBuilder,
    },
    model_card::ModelCard,
    runtime::StallReason,
    test_support::{
        count_worker_reads, no_health_check, panicking_reads, panicking_reads_with, ready_worker,
        without_runtime_state, PANIC_ROUTING_STATE, PANIC_STATUS,
    },
    worker::WorkerStatus,
};

use super::{
    super::{DeferredPayloads, NOT_READY, RETIRED},
    at_the_crossing, at_the_rejudge, at_the_restate_cas, at_the_sync_readiness, clear_set_step,
    load_limit,
    load_panics::on_worker_load,
    on_join_runtime_state, on_set_step, room_holding, Admitted, BandEntries, CostTerm,
    DispatchCredit, Hold, LoadLimitRule, OwnLimit, Part, Room, SentSettings, WorkerId, COUNT_ONLY,
    MODEL, QUEUED,
};
use crate::{
    document::spec::QueueOrder,
    engine::{
        decision::Target,
        framework::admission::{over_bit, BandTerms, RequestTerms},
        records::{worker_id, DecisionClock, WorkerVerdict},
        view::Role,
    },
    tracking::lease::{Lease, Side},
};

fn enforced_hold() -> Hold {
    Hold {
        enforce: true,
        queue_size: 8,
        queue_timeout_ms: 60_000,
        ..COUNT_ONLY
    }
}

fn first_fit_hold() -> Hold {
    let entries = BandEntries::of([BandTerms {
        bands: (i32::MIN, -1),
        queue_timeout_ms: 60_000,
        queue_size: 8,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::NOTHING
    }]);
    Hold {
        enforce: true,
        queue_size: 8,
        queue_timeout_ms: 60_000,
        entries,
        ..COUNT_ONLY
    }
}

fn enforced_room(limit: f64, workers: usize) -> (Room, Arc<DispatchCredit>, Instant) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            limit,
            Some(&tally),
        )
    };
    let room = room_holding(enforced_hold(), |_| vec![rule], workers);
    let start = Instant::now();
    let reports: Vec<_> = (0..workers).map(|at| (at, 0)).collect();
    room.staffed(&room.loads(&reports, start), start);
    (room, tally, start)
}

fn basic_breaker_worker(url: &str) -> Arc<BasicWorker> {
    let cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(60),
        window_duration: Duration::from_secs(60),
    };
    let worker = <BasicWorkerBuilder>::new(url)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(cb)
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn arm_expired_open_breaker(worker: &BasicWorker) {
    let expired = CircuitBreaker::with_config_and_label(
        CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::ZERO,
            window_duration: Duration::from_secs(60),
        },
        String::new(),
    );
    expired.record_outcome(false);
    worker.circuit_breaker.store(Arc::new(expired));
}

#[test]
fn draining_idle_worker_immediately_closes_room_and_sweep_reopens() {
    let (room, tally, start) = enforced_room(1.0, 2);
    room.send(&tally, 0, 1, start);
    assert!(room.load_limits.open(), "idle worker 1 still holds room");

    room.workers[1].set_status(WorkerStatus::Draining);
    assert!(
        !room.load_limits.open(),
        "draining sole idle worker must close LoadLimits immediately without a sweep"
    );

    room.workers[1].set_status(WorkerStatus::Ready);
    assert!(
        !room.load_limits.open(),
        "close-only observer keeps room closed until sweep"
    );
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(
        room.load_limits.open(),
        "sweep must reopen recovered worker"
    );
}

#[test]
fn not_ready_and_failed_transitions_immediately_close_room_and_sweep_reopens() {
    let (room, _, start) = enforced_room(1.0, 2);
    // Saturate worker 0 with an unsent pick so it stays full across sweeps.
    assert!(room.pick(1, 0, Part::default()));
    assert!(room.load_limits.open());

    let mut tick = start;
    for down in [WorkerStatus::NotReady, WorkerStatus::Failed] {
        room.workers[1].set_status(down);
        assert!(
            !room.load_limits.open(),
            "{down:?} on sole idle worker must close room immediately"
        );
        room.workers[1].set_status(WorkerStatus::Ready);
        assert!(!room.load_limits.open(), "recovery stays on sweep");
        tick += Duration::from_secs(1);
        room.admitted.swept(&room.clock, tick);
        assert!(
            room.load_limits.open(),
            "sweep must reopen after {down:?} -> Ready"
        );
    }
}

#[test]
fn circuit_breaker_open_immediately_closes_room_and_reset_reopens_on_sweep() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w1 = basic_breaker_worker("http://cb-1:8000");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        ready_worker("http://cb-0:8000", MODEL),
        Arc::clone(&w1) as Arc<dyn Worker>,
    ]);
    let ids: Vec<WorkerId> = workers.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&load_limits, 0, (&workers, &ids, None), None, &clock, start);

    let lease = Lease {
        issued_micros: clock.micros(start),
        ..Default::default()
    };
    let target = Target {
        id: ids[0],
        ..Default::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    admitted.sent(ids[0], 0, Part::default());
    assert!(load_limits.open());

    w1.record_circuit_breaker_outcome(false);
    assert!(
        !load_limits.open(),
        "opening breaker on sole idle worker must close room immediately"
    );

    w1.reset_circuit_breaker();
    assert!(!load_limits.open(), "close-only observer waits for sweep");
    admitted.swept(&clock, start + Duration::from_secs(1));
    assert!(load_limits.open(), "sweep must reopen after breaker reset");
}

#[test]
fn stall_set_immediately_closes_room_and_clear_reopens_on_sweep() {
    let (room, tally, start) = enforced_room(1.0, 2);
    room.send(&tally, 0, 1, start);
    assert!(room.load_limits.open());

    assert!(room.workers[1].set_stall(Some(StallReason::Unreachable)));
    assert!(
        !room.load_limits.open(),
        "setting stall on sole idle worker must close room immediately"
    );

    assert!(room.workers[1].set_stall(None));
    assert!(!room.load_limits.open(), "recovery stays on sweep");
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(room.load_limits.open(), "sweep must reopen cleared stall");
}

#[test]
fn readiness_loss_excludes_worker_from_usage_immediately_without_sweep() {
    let (room, _, start) = enforced_room(4.0, 2);
    assert_eq!(room.first(), (0.0, 8.0, 2));

    room.workers[1].set_status(WorkerStatus::Draining);
    assert_eq!(
        room.first(),
        (0.0, 4.0, 1),
        "draining worker must be excluded from add_usage and counted immediately"
    );

    room.workers[1].set_status(WorkerStatus::Ready);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(
        room.first(),
        (0.0, 8.0, 2),
        "sweep restores usage and worker count"
    );
}

#[test]
fn worker_replacement_departure_retired_callback_and_reactivate() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();

    let w_old = ready_worker("http://rep-0:8000", MODEL);
    let w_peer = ready_worker("http://rep-1:8000", MODEL);
    let list_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_old), Arc::clone(&w_peer)]);
    let ids: Vec<WorkerId> = list_a.iter().map(|w| worker_id(&**w)).collect();
    admitted.staffed(&load_limits, 0, (&list_a, &ids, None), None, &clock, start);
    let old_since = admitted
        .member_of(&load_limits, 0, (ids[0], 0))
        .expect("old member");

    // Replace w_old with a fresh worker at the same URL.
    let w_new = ready_worker("http://rep-0:8000", MODEL);
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_new), Arc::clone(&w_peer)]);
    admitted.staffed(
        &load_limits,
        0,
        (&list_b, &ids, None),
        None,
        &clock,
        start + Duration::from_millis(10),
    );
    assert_ne!(old_since.load.over.load(SeqCst) & RETIRED, 0);

    // Draining replaced w_old must not close the replacement or touch retired Since.
    let lease = Lease {
        issued_micros: clock.micros(start),
        ..Default::default()
    };
    let target = Target {
        id: ids[1],
        ..Default::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    admitted.sent(ids[1], 0, Part::default());
    assert!(load_limits.open());

    let before_retired = old_since.load.over.load(SeqCst);
    w_old.set_status(WorkerStatus::Draining);
    let retired_reads = Arc::new(AtomicUsize::new(0));
    let counted_old = count_worker_reads(Arc::clone(&w_old), Arc::clone(&retired_reads));
    old_since.sync_readiness(&*counted_old);
    assert_eq!(
        retired_reads.load(SeqCst),
        0,
        "retired Since must skip routing_state on stale sync_readiness callbacks"
    );
    assert_eq!(
        old_since.load.over.load(SeqCst),
        before_retired,
        "retired Since must ignore stale sync_readiness callbacks"
    );
    assert!(
        load_limits.open(),
        "old worker's dropped observer must not affect replacement"
    );

    // Park a member by dropping its live token while keeping list_b alive, then reactivate it.
    let token = Arc::new(());
    let mut deferred = super::super::DeferredDrops::default();
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_new)]);
    let ids_c = [ids[0]];
    admitted.staffed_into_pools(
        &load_limits,
        &[Some((0, (&list_c, Some(&token), &ids_c, None, 0)))],
        None,
        (&clock, start + Duration::from_millis(20)),
        &mut deferred,
        (|_| true, |_| {}),
    );
    drop(list_a);
    drop(list_b);
    let parked_since = admitted
        .member_of(&load_limits, 0, (ids[0], 0))
        .expect("member before park");
    let gen_before = parked_since.readiness_gen.load(SeqCst);
    drop(token);
    admitted.swept(&clock, start + Duration::from_secs(1));
    assert_ne!(parked_since.load.over.load(SeqCst) & RETIRED, 0);

    let token2 = Arc::new(());
    let mut deferred2 = super::super::DeferredDrops::default();
    admitted.staffed_into_pools(
        &load_limits,
        &[Some((0, (&list_c, Some(&token2), &ids_c, None, 0)))],
        None,
        (&clock, start + Duration::from_secs(2)),
        &mut deferred2,
        (|_| true, |_| {}),
    );
    let resumed = admitted
        .member_of(&load_limits, 0, (ids[0], 0))
        .expect("reactivated member");
    assert!(Arc::ptr_eq(&parked_since, &resumed), "reused parked Since");
    assert!(
        resumed.readiness_gen.load(SeqCst) > gen_before,
        "Since::reactivate must bump readiness_gen"
    );
    w_new.set_status(WorkerStatus::Draining);
    assert!(
        !load_limits.open(),
        "reactivated member must hold an active readiness observer"
    );
}

#[test]
fn draining_busy_worker_does_not_open_room_when_inflight_completes() {
    let (room, tally, start) = enforced_room(1.0, 2);
    let (l0, t0) = (
        Lease {
            issued_micros: room.clock.micros(start),
            ..Default::default()
        },
        Target {
            id: room.ids[0],
            ..Default::default()
        },
    );
    let (l1, t1) = (
        Lease {
            issued_micros: room.clock.micros(start),
            ..Default::default()
        },
        Target {
            id: room.ids[1],
            ..Default::default()
        },
    );
    tally.dispatched(&l0, &t0, Side::Single, 0, || true);
    room.admitted.sent(room.ids[0], 0, Part::default());
    tally.dispatched(&l1, &t1, Side::Single, 0, || true);
    room.admitted.sent(room.ids[1], 0, Part::default());
    assert!(!room.load_limits.open(), "both workers saturated");
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();

    // Case A: drain arrives before rejudged_step CAS (hook forces CAS retry seeing NOT_READY).
    let draining = Arc::clone(&room.workers[1]);
    at_the_rejudge(move || draining.set_status(WorkerStatus::Draining));
    tally.send_ended(0, (room.ids[1], 0), &l1, Side::Single, 0);
    room.admitted.ended_on((room.ids[1], 0));
    assert!(
        !room.load_limits.open(),
        "completion racing drain at rejudged_step CAS must not open room"
    );
    assert!(
        !room.admitted.takes_owed(),
        "draining worker completion must not owe a ticket wake"
    );
    assert_eq!(
        room.load_limits.pools[0].free[0].load(SeqCst),
        0,
        "PoolRoom::free stays 0"
    );

    // Case B: survivor completes and reopens normally.
    tally.send_ended(0, (room.ids[0], 0), &l0, Side::Single, 0);
    room.admitted.ended_on((room.ids[0], 0));
    assert!(room.admitted.takes_owed(), "survivor completion owes wake");
    room.load_limits.waits(false);
    assert!(
        room.load_limits.open(),
        "survivor completion must reopen room"
    );
}

#[test]
fn unready_rejudge_recrosses_racing_increments_before_sweep_recovery() {
    // Limit 3 with 50% reopen on a sized FirstFit pool to pin both recross and RecheckStep::ready.
    let rule = LoadLimitRule {
        reopen: 50,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 3.0, None)
    };
    let room = room_holding(first_fit_hold(), |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");

    let g1 = WorkerLoadGuard::with_key(Arc::clone(&room.workers[0]), None);
    let g2 = WorkerLoadGuard::with_key(Arc::clone(&room.workers[0]), None);
    let g3 = WorkerLoadGuard::with_key(Arc::clone(&room.workers[0]), None);
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);

    room.workers[0].set_status(WorkerStatus::NotReady);
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();

    // Drop g3 (load=2, stays marked) then drop g2 (load=1 -> clears mark). Before the clear CAS
    // finishes, two racing increments restore load to 3 while worker is unready.
    drop(g3);
    let w = Arc::clone(&room.workers[0]);
    let held_racing = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let slot = Arc::clone(&held_racing);
    at_the_rejudge(move || {
        let mut guards = slot.lock();
        guards.push(WorkerLoadGuard::with_key(Arc::clone(&w), None));
        guards.push(WorkerLoadGuard::with_key(Arc::clone(&w), None));
    });
    drop(g2);
    assert!(
        !room.admitted.takes_owed(),
        "unenforced clear on unready member must not owe a wake"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "stabilize must still run crossed_in recross while unready"
    );

    // Drop one racing guard (load drops 3 -> 2, above 50% reopen mark 1.5), then recover via sweep.
    held_racing.lock().pop();
    room.workers[0].set_status(WorkerStatus::Ready);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "hysteresis mark must survive until load drops to reopen mark"
    );

    // Plain unready clear with no racing increment (recrossed == 0) must still suppress wake via RecheckStep::ready.
    room.workers[0].set_status(WorkerStatus::NotReady);
    let _ = room.admitted.takes_owed();
    held_racing.lock().clear();
    assert_eq!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "load dropped to 1 clears overload mark while unready"
    );
    assert!(
        !room.admitted.takes_owed(),
        "net clear on unready member must not owe a wake"
    );
    drop(g1);
}

#[test]
fn drain_between_rejudged_cas_and_pending_free_flush_keeps_room_closed() {
    // At limit 2, `near` is 1, so dropping 2 -> 1 clears over_bit and enters crossed_in
    // before PendingFree::flush(), exposing that exact window via at_the_crossing.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally))
    };
    let room = room_holding(enforced_hold(), |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let target = Target {
        id: room.ids[0],
        ..Default::default()
    };
    let l1 = Lease {
        issued_micros: room.clock.micros(start),
        ..Default::default()
    };
    let l2 = Lease {
        issued_micros: room.clock.micros(start) + 1,
        ..Default::default()
    };
    for l in [&l1, &l2] {
        tally.dispatched(l, &target, Side::Single, 0, || true);
        room.admitted.sent(room.ids[0], 0, Part::default());
    }
    assert!(!room.load_limits.open());
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);

    let w = Arc::clone(&room.workers[0]);
    let limits = Arc::clone(&room.load_limits);
    let saw_negative_free = Arc::new(AtomicBool::new(false));
    let saw = Arc::clone(&saw_negative_free);
    at_the_crossing(move || {
        // Runs strictly AFTER rejudged_step's clearing CAS and BEFORE PendingFree::flush().
        w.set_status(WorkerStatus::Draining);
        if limits.pools[0].free[0].load(SeqCst) == -1 {
            saw.store(true, SeqCst);
        }
    });
    tally.send_ended(0, (room.ids[0], 0), &l2, Side::Single, 0);
    room.admitted.ended_on((room.ids[0], 0));
    assert!(
        saw_negative_free.load(SeqCst),
        "sync_readiness between CAS and PendingFree::flush must dip free to -1"
    );
    assert_eq!(
        room.load_limits.pools[0].free[0].load(SeqCst),
        0,
        "PendingFree::flush restores free from -1 to 0"
    );
    assert!(
        !room.load_limits.open(),
        "latched() must keep room closed when free flushes back to 0"
    );
}

#[test]
fn unready_sized_rejudge_and_unobservable_recheck_do_not_owe_sizing_wake() {
    // Part A: sized candidate.in_flight pool, member is below ceiling (next == was) and NOT_READY.
    // Dropping a load guard calls since.rejudged() directly and hits notify_resized.
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)
    };
    let hold = first_fit_hold();
    let room = room_holding(hold, |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let g_a1 = WorkerLoadGuard::with_key(Arc::clone(&room.workers[0]), None);
    let g_a2 = WorkerLoadGuard::with_key(Arc::clone(&room.workers[0]), None);
    room.workers[0].set_status(WorkerStatus::Draining);
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();

    drop(g_a2);
    assert!(
        !room.admitted.takes_owed(),
        "unready sized rejudged_step must not owe a sizing wake on next == was"
    );
    drop(g_a1);

    // Part B: unobservable candidate.in_flight worker on sized pool, NOT_READY, load falls
    // below ceiling -> recheck_unobservable must not owe a sizing wake.
    let raw = ready_worker("http://unobs-sized:8000", MODEL);
    let unobs = without_runtime_state(Arc::clone(&raw));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&unobs)]);
    let id = worker_id(&*unobs);
    let mut admitted = Admitted::new(1);
    let if_rule = load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None);
    admitted.admit("batch", (i32::MIN, -1), vec![if_rule], hold, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let g1 = WorkerLoadGuard::with_key(Arc::clone(&raw), None);
    let g2 = WorkerLoadGuard::with_key(Arc::clone(&raw), None);
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    raw.set_status(WorkerStatus::NotReady);
    admitted.swept(&clock, start + Duration::from_secs(1));
    limits.waits(true);
    let _ = admitted.takes_owed();

    drop(g2);
    assert!(
        !admitted.recheck_unobservable_in_flight(&limits),
        "unready unobservable member whose load fell must not signal resized"
    );
    assert!(!admitted.takes_owed());
    drop(g1);
}

#[test]
fn mid_restate_drain_and_aba_preserve_not_ready() {
    let (room, _, start) = enforced_room(4.0, 1);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");

    // Case 1: Ready -> NotReady mid-restate (after read_ready returned true).
    let w = Arc::clone(&room.workers[0]);
    on_set_step(move || {
        w.set_status(WorkerStatus::Draining);
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    clear_set_step();
    assert_ne!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "mid-restate drain must leave NOT_READY set"
    );
    assert!(!room.load_limits.open());

    // Case 2: ABA (was == read == NOT_READY, worker recovers before read_ready so is == 0,
    // then drains again before Since::restated).
    room.workers[0].set_status(WorkerStatus::Ready);
    let w = Arc::clone(&room.workers[0]);
    on_set_step(move || {
        w.set_status(WorkerStatus::Draining);
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    clear_set_step();
    assert_ne!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "ABA NotReady -> Ready -> NotReady mid-restate must preserve NOT_READY"
    );
    assert!(!room.load_limits.open());
}

#[test]
fn mid_restate_drain_at_cas_recloses_without_transient_free() {
    let (room, _, start) = enforced_room(4.0, 1);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    room.workers[0].set_status(WorkerStatus::NotReady);
    assert!(!room.load_limits.open());
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);

    // Race 1: worker recovers, then drains right before Since::restated's CAS (after
    // stale_ready saw false). Post-CAS guard must re-set NOT_READY before moved() (zero +free).
    room.workers[0].set_status(WorkerStatus::Ready);
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let w = Arc::clone(&room.workers[0]);
    at_the_restate_cas(move || {
        w.set_status(WorkerStatus::Draining);
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_ne!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "Race 1: post-CAS guard must reclose NOT_READY on a draining worker"
    );
    assert_eq!(
        room.load_limits.pools[0].free[0].load(SeqCst),
        0,
        "Race 1: PoolRoom::free must stay 0 with no transient +free"
    );
    assert!(!room.load_limits.open(), "Race 1: room must stay closed");
    assert_eq!(room.first(), (0.0, 0.0, 0), "Race 1: parts cleared");

    // Confirm a clean sweep opens after Race 1, then test Since::restated directly.
    let member_b = Arc::clone(&member);
    let limits_b = Arc::clone(&room.load_limits);
    room.load_limits.waits(false);
    room.workers[0].set_status(WorkerStatus::Ready);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert!(room.load_limits.open());
    assert_eq!(limits_b.pools[0].free[0].load(SeqCst), 1);

    room.workers[0].set_status(WorkerStatus::NotReady);
    assert_eq!(limits_b.pools[0].free[0].load(SeqCst), 0);
    room.workers[0].set_status(WorkerStatus::Ready);
    let gen_before = member_b.readiness_gen.load(SeqCst);
    let w2 = Arc::clone(&room.workers[0]);
    at_the_restate_cas(move || {
        w2.set_status(WorkerStatus::Draining);
    });
    let (cleared, gained) = member_b.restated(NOT_READY, 0, gen_before);
    assert!(!cleared && !gained, "raced restate must report no reopen");
    assert_ne!(member_b.load.over.load(SeqCst) & NOT_READY, 0);
    assert_eq!(limits_b.pools[0].free[0].load(SeqCst), 0);
}

#[test]
fn timed_out_breaker_republished_during_restate_reopens_in_same_pass() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = basic_breaker_worker("http://retry-cb-0:8000");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0) as Arc<dyn Worker>]);
    let id = worker_id(&*w0);
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(
        &load_limits,
        0,
        (&workers, &[id], None),
        None,
        &clock,
        start,
    );
    assert!(load_limits.open());

    w0.record_circuit_breaker_outcome(false);
    assert!(!load_limits.open());

    // Arm an already-expired open breaker without publishing yet; the sweep's worker_ready()
    // republishes it synchronously (firing sync_readiness and bumping readiness_gen).
    arm_expired_open_breaker(&w0);
    let member = admitted
        .member_of(&load_limits, 0, (id, 0))
        .expect("member");
    let gen_before = member.readiness_gen.load(SeqCst);

    admitted.swept(&clock, start + Duration::from_secs(1));
    assert!(
        member.readiness_gen.load(SeqCst) > gen_before,
        "worker_ready must have triggered synchronous breaker-timeout observer"
    );
    assert!(
        load_limits.open(),
        "Held::read_ready retry must reopen the worker in the same sweep pass"
    );
}

#[test]
fn mark_not_ready_skips_member_when_readiness_gen_moved() {
    let (room, _, _start) = enforced_room(4.0, 1);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    let key = (room.ids[0], 0);
    assert_eq!(member.load.over.load(SeqCst) & NOT_READY, 0);

    // Snapshot ready_gen while Ready, then simulate a readiness callback moving readiness_gen
    // before mark_not_ready runs: mark_not_ready must skip the stale member.
    {
        let mut kept = room.admitted.kept.lock();
        let held = kept.workers.get_mut(&key).expect("held worker");
        let mut payloads = DeferredPayloads::default();
        assert_eq!(held.read_ready(&mut payloads), Some(true));
        member.readiness_gen.fetch_add(1, SeqCst);
        held.mark_not_ready();
    }
    assert_eq!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "mark_not_ready must not set NOT_READY when readiness_gen moved past ready_gen"
    );
    assert!(room.load_limits.open());
}

#[test]
fn sized_pool_recovery_after_sync_readiness_close_wakes_waiter_when_peer_is_free() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally))
    };
    let hold = first_fit_hold();
    let room = room_holding(hold, |_| vec![rule], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);

    // Worker 0 holds 600/1000 (still free: PoolRoom::free == 2).
    let lease0 = Lease {
        issued_micros: room.clock.micros(start),
        ..Default::default()
    };
    let target0 = Target {
        id: room.ids[0],
        ..Default::default()
    };
    tally.dispatched(&lease0, &target0, Side::Single, 600, || true);
    room.admitted.sent(
        room.ids[0],
        0,
        Part {
            tokens: 600,
            ..Default::default()
        },
    );

    // Worker 1 closes via sync_readiness (leaving member.parts = Some((0, 1000))).
    room.workers[1].set_status(WorkerStatus::Draining);
    assert_eq!(
        room.load_limits.pools[0].free[0].load(SeqCst),
        1,
        "worker 0 keeps free == 1 > turns_out == 0"
    );
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();

    // Worker 1 turns Ready; restated_of_added runs with wake_sized == false.
    room.workers[1].set_status(WorkerStatus::Ready);
    let target1 = Target {
        id: room.ids[1],
        ..Default::default()
    };
    let (reopened, faults) =
        room.admitted
            .restated_of_added(&target1, &room.clock, start + Duration::from_millis(50));
    assert_eq!(faults, 0);
    assert!(
        reopened,
        "recovering worker on sized pool with free peer must still report reopened for waiters"
    );
}

#[test]
fn mid_restate_recovery_keeps_member_parts_for_usage() {
    let (room, _, start) = enforced_room(4.0, 1);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");

    // Simulate the pre-notify window: worker state is NotReady while `over` has NOT_READY == 0.
    room.workers[0].set_status(WorkerStatus::NotReady);
    let was = member.load.over.fetch_and(!NOT_READY, SeqCst);
    room.load_limits.moved(0, was, was & !NOT_READY);

    // Flip Ready inside on_set_step so stale_ready preserves NOT_READY == 0; parts must stay set.
    let flip = Arc::clone(&room.workers[0]);
    on_set_step(move || {
        flip.set_status(WorkerStatus::Ready);
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    clear_set_step();

    assert!(room.load_limits.open(), "stale_ready kept worker open");
    assert_eq!(
        room.first(),
        (0.0, 4.0, 1),
        "live member kept open via stale_ready must keep member.parts for usage"
    );
}

#[test]
fn late_load_panic_with_concurrent_drain_does_not_report_cleared() {
    let clock = DecisionClock::new();
    let start = Instant::now();
    let unbound = LoadLimitRule {
        reopen: 100,
        capacity: Some(OwnLimit::RunningWindow),
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![unbound], COUNT_ONLY, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = ready_worker("http://late-panic-unbound:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let id = worker_id(&*w0);
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    let member = admitted.member_of(&limits, 0, (id, 0)).expect("member");
    member.load.over.fetch_or(over_bit(0, 0), SeqCst);
    limits.waits(true);
    let _ = admitted.takes_owed();

    // Read 1 (in Held::restate) clears over_bit; Read 2 (in judged_with) drains w0 and panics.
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_hook = Arc::clone(&reads);
    let drain_w = Arc::clone(&w0);
    let _hook = on_worker_load(move |_| {
        if reads_hook.fetch_add(1, SeqCst) == 1 {
            drain_w.set_status(WorkerStatus::Draining);
            panic_any("late load panic with concurrent drain");
        }
    });
    let target = Target {
        id,
        ..Default::default()
    };
    let (reopened, _) = admitted.restated_of(&target, &clock, start + Duration::from_millis(10));
    assert!(reads.load(SeqCst) >= 2, "must hit late panic read");
    assert!(
        !reopened,
        "late load panic after concurrent drain must not report cleared/reopened"
    );
    assert_ne!(member.load.over.load(SeqCst) & NOT_READY, 0);
}

#[test]
fn draining_worker_with_panicking_status_still_closes_on_restate() {
    let mask = Arc::new(AtomicU8::new(0));
    let inner = ready_worker("http://panic-status-0:8000", MODEL);
    let worker = panicking_reads(without_runtime_state(Arc::clone(&inner)), Arc::clone(&mask));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    assert!(limits.open());

    inner.set_status(WorkerStatus::Draining);
    mask.store(PANIC_STATUS, SeqCst);
    let (_, faults) = admitted.swept(&clock, start + Duration::from_secs(1));
    assert_eq!(faults, 0, "worker_ready must not call Worker::status()");
    assert!(
        !limits.open(),
        "draining worker whose status() panics must still be marked NOT_READY"
    );
}

#[test]
fn reentrant_readiness_change_in_worker_load_under_judging_single_and_shared_admissions_no_deadlock(
) {
    // Part A: single admission with request terms; Worker::load() under judging triggers
    // synchronous readiness change (both drain and timed-out breaker recovery).
    let w0 = basic_breaker_worker("http://reentrant-single:8000");
    let worker: Arc<dyn Worker> = Arc::clone(&w0) as Arc<dyn Worker>;
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let id = worker_id(&*worker);
    let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
    rule.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    let guard = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
    w0.record_circuit_breaker_outcome(false);
    assert!(!limits.open());
    arm_expired_open_breaker(&w0);

    let (done_tx, done_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let _hook = on_worker_load(|w| {
            let _ = w.routing_state();
        });
        drop(guard);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reentrant readiness callback inside Worker::load() must not self-deadlock");
    handle.join().expect("thread finished");

    // Part B: two admissions sharing one worker; Thread 1 holds since_1.judging and Thread 2
    // holds since_2.judging at a Barrier inside Worker::load(), then both trigger readiness
    // observers across both members -> no AB-BA deadlock.
    let shared = ready_worker("http://reentrant-shared:8000", MODEL);
    let shared_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&shared)]);
    let shared_id = worker_id(&*shared);
    let make_adm = || {
        let mut adm = Admitted::new(1);
        let r = load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None);
        adm.admit("batch", (i32::MIN, -1), vec![r], enforced_hold(), [0]);
        let lim = adm.load_limits(0, MODEL).expect("active");
        adm.staffed(
            &lim,
            0,
            (&shared_list, &[shared_id], None),
            None,
            &clock,
            start,
        );
        (Arc::new(adm), lim)
    };
    let (adm1, lim1) = make_adm();
    let (adm2, lim2) = make_adm();
    let since1 = adm1.member_of(&lim1, 0, (shared_id, 0)).expect("since1");
    let since2 = adm2.member_of(&lim2, 0, (shared_id, 0)).expect("since2");
    let barrier = Arc::new(Barrier::new(2));

    let t1 = thread::spawn({
        let b = Arc::clone(&barrier);
        move || {
            let fired = AtomicBool::new(false);
            let _hook = on_worker_load(move |w| {
                if !fired.swap(true, SeqCst) {
                    b.wait();
                    w.set_status(WorkerStatus::Draining);
                }
            });
            let _ = since1.rejudged();
        }
    });
    let t2 = thread::spawn(move || {
        let fired = AtomicBool::new(false);
        let _hook = on_worker_load(move |w| {
            if !fired.swap(true, SeqCst) {
                barrier.wait();
                while w.published_available() {
                    thread::yield_now();
                }
                w.set_status(WorkerStatus::Ready);
            }
        });
        let _ = since2.rejudged();
    });
    let (join_tx, join_rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        t1.join().expect("side 1");
        t2.join().expect("side 2");
        let _ = join_tx.send(());
    });
    join_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("cross-admission sync_readiness under judging must not AB-BA deadlock");
    waiter.join().expect("waiter");
    shared.set_status(WorkerStatus::Draining);
    assert!(!lim1.open() && !lim2.open());
}

#[test]
fn formatting_live_admitted_with_expired_breaker_does_not_deadlock() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = basic_breaker_worker("http://debug-cb-0:8000");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0) as Arc<dyn Worker>]);
    let id = worker_id(&*w0);
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    w0.record_circuit_breaker_outcome(false);
    arm_expired_open_breaker(&w0);

    let admitted = Arc::new(admitted);
    let adm_clone = Arc::clone(&admitted);
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let rendered = format!("{adm_clone:?}");
        let _ = tx.send(rendered.len());
    });
    let len = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("Debug formatting Admitted with expired breaker must not deadlock kept");
    assert!(len > 0);
    handle.join().expect("debug thread");
}

#[test]
fn verdict_excludes_not_ready_without_marking_worker_overloaded() {
    let (room, _, _) = enforced_room(2.0, 2);
    room.workers[1].set_status(WorkerStatus::Draining);
    let verdicts = room.admitted.verdicts(&room.load_limits, Some(-100));
    assert_eq!(
        verdicts.overloaded(Role::Single, (room.ids[1], 0)),
        Some(false),
        "NOT_READY closes PoolRoom::free without marking worker overloaded for has-capacity"
    );
}

#[test]
fn delayed_sync_readiness_does_not_close_worker_after_ready_recovery_and_restate() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let admitted = Arc::new(admitted);
    let w0 = ready_worker("http://delayed-recover:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let id = worker_id(&*w0);
    let clock = Arc::new(DecisionClock::new());
    let start = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    let member = admitted.member_of(&limits, 0, (id, 0)).expect("member");
    assert!(limits.open());

    // Pause the NotReady callback after reading NotReady; publish Ready and complete a restate
    // on another thread before the delayed callback reaches its CAS loop.
    let w_bg = Arc::clone(&w0);
    let adm_bg = Arc::clone(&admitted);
    let clock_bg = Arc::clone(&clock);
    at_the_sync_readiness(move || {
        thread::spawn(move || {
            w_bg.set_status(WorkerStatus::Ready);
            adm_bg.swept(&clock_bg, start + Duration::from_secs(1));
        })
        .join()
        .expect("recovery thread");
    });
    w0.set_status(WorkerStatus::NotReady);

    assert_eq!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "delayed NotReady callback must not set NOT_READY after Ready recovery and restate"
    );
    assert!(limits.open(), "recovered worker room must stay open");
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 1);
}

#[test]
fn delayed_sync_readiness_does_not_close_reactivated_since() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let admitted = Arc::new(admitted);
    let w0 = ready_worker("http://delayed-reactivate:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let id = worker_id(&*w0);
    let clock = Arc::new(DecisionClock::new());
    let start = Instant::now();
    let token = Arc::new(());
    let mut deferred = super::super::DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[Some((0, (&workers, Some(&token), &[id], None, 0)))],
        None,
        (&clock, start),
        &mut deferred,
        (|_| true, |_| {}),
    );
    let original = admitted.member_of(&limits, 0, (id, 0)).expect("member");
    assert!(limits.open());

    // Pause NotReady callback after reading NotReady; another thread retires, parks, and
    // reactivates the exact same Since while Ready before the stale callback resumes.
    let w_bg = Arc::clone(&w0);
    let workers_bg = Arc::clone(&workers);
    let adm_bg = Arc::clone(&admitted);
    let lim_bg = Arc::clone(&limits);
    let clock_bg = Arc::clone(&clock);
    let orig_bg = Arc::clone(&original);
    let token_slot = Arc::new(parking_lot::Mutex::new(Some(token)));
    let token_bg = Arc::clone(&token_slot);
    let live_token2 = Arc::new(parking_lot::Mutex::new(None));
    let live_bg = Arc::clone(&live_token2);
    at_the_sync_readiness(move || {
        thread::spawn(move || {
            drop(token_bg.lock().take());
            adm_bg.swept(&clock_bg, start + Duration::from_secs(1));
            assert_ne!(orig_bg.load.over.load(SeqCst) & RETIRED, 0);
            w_bg.set_status(WorkerStatus::Ready);
            let token2 = Arc::new(());
            let mut deferred2 = super::super::DeferredDrops::default();
            adm_bg.staffed_into_pools(
                &lim_bg,
                &[Some((0, (&workers_bg, Some(&token2), &[id], None, 0)))],
                None,
                (&clock_bg, start + Duration::from_secs(2)),
                &mut deferred2,
                (|_| true, |_| {}),
            );
            let resumed = adm_bg.member_of(&lim_bg, 0, (id, 0)).expect("reactivated");
            assert!(Arc::ptr_eq(&orig_bg, &resumed), "must reuse parked Since");
            assert!(
                lim_bg.open(),
                "reactivated Since is open before stale resumes"
            );
            *live_bg.lock() = Some(token2);
        })
        .join()
        .expect("reactivation thread");
    });
    w0.set_status(WorkerStatus::NotReady);

    assert_eq!(
        original.load.over.load(SeqCst) & NOT_READY,
        0,
        "delayed NotReady callback must not close a reactivated Since"
    );
    assert!(limits.open(), "reactivated worker room must stay open");
    drop(live_token2.lock().take());
}

#[test]
fn panicking_routing_state_in_readiness_observer_is_contained_and_closes_room() {
    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(
        ready_worker("http://obs-panic-0:8000", MODEL),
        Arc::clone(&mask),
    );
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let id = worker_id(&*w0);
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    assert!(limits.open());

    // Arm routing_state() panic: publishing NotReady must not unwind and must close room.
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    w0.set_status(WorkerStatus::NotReady);
    assert!(
        !limits.open(),
        "panicking routing_state() in observer must close room without unwinding"
    );
    let member = admitted.member_of(&limits, 0, (id, 0)).expect("member");
    assert_ne!(member.load.over.load(SeqCst) & NOT_READY, 0);

    // Payload Drop that re-acquires `kept` during a restate must be deferred until `kept` unlocks.
    let mask2 = Arc::new(AtomicU8::new(0));
    let dropped_outside_kept = Arc::new(AtomicBool::new(false));
    let mut adm2 = Admitted::new(1);
    let rule2 = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    adm2.admit("batch", (i32::MIN, -1), vec![rule2], enforced_hold(), [0]);
    let lim2 = adm2.load_limits(0, MODEL).expect("admission active");
    let adm2 = Arc::new(adm2);
    let adm_weak = Arc::downgrade(&adm2);
    let flag = Arc::clone(&dropped_outside_kept);
    let w2 = panicking_reads_with(
        ready_worker("http://obs-panic-1:8000", MODEL),
        Arc::clone(&mask2),
        Arc::new(move || {
            if let Some(a) = adm_weak.upgrade() {
                a.uses(|_| {});
                flag.store(true, SeqCst);
            }
        }),
    );
    let ws2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2)]);
    let id2 = worker_id(&*w2);
    adm2.staffed(&lim2, 0, (&ws2, &[id2], None), None, &clock, start);

    let (tx, rx) = mpsc::channel();
    let adm_run = Arc::clone(&adm2);
    let w2_run = Arc::clone(&w2);
    let mask2_run = Arc::clone(&mask2);
    let handle = thread::spawn(move || {
        on_set_step(move || {
            mask2_run.store(PANIC_ROUTING_STATE, SeqCst);
            w2_run.set_status(WorkerStatus::NotReady);
        });
        adm_run.swept(
            &DecisionClock::new(),
            Instant::now() + Duration::from_secs(1),
        );
        clear_set_step();
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("deferred observer panic payload must not deadlock kept");
    handle.join().expect("sweep thread");
    assert!(
        dropped_outside_kept.load(SeqCst),
        "panic payload Drop ran cleanly after kept unlocked"
    );
    assert!(!lim2.open());
}

#[test]
fn replacement_runtime_state_panic_preserves_standing_sent_only_membership() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let start = Instant::now();

    let w1 = ready_worker("http://rebind-panic:8000", MODEL);
    let id = worker_id(&*w1);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
    admitted.staffed(&limits, 0, (&list1, &[id], None), None, &clock, start);
    assert!(limits.open());

    let w2 = ready_worker("http://rebind-panic:8000", MODEL);
    let list2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2)]);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _hook = on_join_runtime_state(|_| {
            panic_any("simulated replacement runtime_state panic");
        });
        admitted.staffed(
            &limits,
            0,
            (&list2, &[id], None),
            None,
            &clock,
            start + Duration::from_millis(10),
        );
    }));
    assert!(
        unwound.is_err(),
        "replacement runtime_state panic must unwind"
    );

    // Original binding and its standing membership must remain intact before and after sweep.
    {
        let kept = admitted.kept.lock();
        let held = kept.workers.get(&(id, 0)).expect("original binding kept");
        assert!(held.holds(&w1), "must keep original worker on unwind");
        assert!(
            !held.of.is_empty(),
            "replacement runtime_state panic must not orphan standing membership"
        );
    }
    drop(list2);
    admitted.swept(&clock, start + Duration::from_secs(1));
    assert!(
        limits.open(),
        "standing worker stays live and open after sweep while its list remains alive"
    );
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.ceiling, u.workers)));
    assert_eq!(uses, [(0.0, 1.0, 1)]);
}

#[test]
fn usage_scrape_draining_mid_load_read_keeps_workers_consistent_with_ceiling() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 5.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = ready_worker("http://usage-drain-0:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let id = worker_id(&*w0);
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);

    // Drain w0 during added_for_usage (after add_usage already checked NOT_READY == 0).
    let during = {
        let _hook = on_worker_load(|w| w.set_status(WorkerStatus::Draining));
        let mut out = Vec::new();
        admitted.uses(|u| out.push((u.used, u.ceiling, u.workers)));
        out
    };
    assert_eq!(
        during,
        [(0.0, 5.0, 1)],
        "usage scrape must not report 0 workers alongside a positive ceiling"
    );

    let mut after = Vec::new();
    admitted.uses(|u| after.push((u.used, u.ceiling, u.workers)));
    assert_eq!(
        after,
        [(0.0, 0.0, 0)],
        "next scrape excludes the drained worker from both ceiling and worker count"
    );
}
