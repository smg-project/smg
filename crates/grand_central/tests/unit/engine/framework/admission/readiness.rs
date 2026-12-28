use std::{
    panic::panic_any,
    sync::{
        atomic::{AtomicU8, Ordering::SeqCst},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig},
    identity::{
        basic::{BasicWorker, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    model_card::ModelCard,
    runtime::StallReason,
    test_support::{
        no_health_check, panicking_reads, ready_worker, PANIC_ROUTING_STATE, PANIC_STATUS,
    },
    worker::{NamedValue, WorkerStatus},
};
use tokio::sync::Notify;

use super::{
    super::{NOT_READY, RETIRED},
    at_the_restate_cas, expiring_queued_rule, load_limit, on_join_runtime_state, room_holding,
    Admitted, BandEntries, CostTerm, DispatchCredit, Hold, LoadLimitRule, Room, SentSettings,
    COUNT_ONLY, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    document::spec::QueueOrder,
    engine::{
        framework::admission::BandTerms,
        records::{worker_id, DecisionClock},
    },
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

fn held_loads(
    workers: &[Arc<dyn Worker>],
    entries: &[(usize, i32)],
    at: Instant,
) -> Arc<LoadSnapshot> {
    let reports = entries.iter().map(|&(place, queued)| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        (workers[place].url().to_owned(), report)
    });
    LoadSnapshot::from_loads_for_test(reports.collect())
}

#[test]
fn off_path_recovery_reopens_not_ready_drain_breaker_and_stall_without_sweep() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let wake = Arc::new(Notify::new());
    admitted.share_readiness_wake(Arc::clone(&wake));
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = basic_breaker_worker("http://recover-0:8000");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0) as Arc<dyn Worker>]);
    let id = worker_id(&*w0);
    let clock = DecisionClock::new();
    let mut now = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, now);
    assert!(limits.open());

    let uses_workers = |a: &Admitted| {
        let mut out = Vec::new();
        a.uses(|u| out.push(u.workers));
        out
    };

    for status in [
        WorkerStatus::NotReady,
        WorkerStatus::Draining,
        WorkerStatus::Failed,
    ] {
        w0.set_status(status);
        now += Duration::from_secs(1);
        admitted.swept(&clock, now);
        assert!(!limits.open(), "sweep closes worker for {status:?}");
        assert!(
            !admitted.has_pending_readiness(),
            "non-raced close sweep for {status:?} must not queue pending readiness"
        );
        assert_eq!(uses_workers(&admitted), [0]);

        limits.waits(true);
        w0.set_status(WorkerStatus::Ready);
        assert!(
            admitted.has_pending_readiness(),
            "recovery from {status:?} must queue pending readiness"
        );
        let (woke, faults) = admitted.restated_readiness(&clock, now + Duration::from_millis(5));
        assert_eq!((woke, faults), (true, 0));
        limits.waits(false);
        assert!(limits.open(), "restated_readiness must publish open latch");
        assert!(!admitted.has_pending_readiness());
        assert_eq!(uses_workers(&admitted), [1]);
    }

    w0.record_circuit_breaker_outcome(false);
    now += Duration::from_secs(1);
    admitted.swept(&clock, now);
    assert!(!limits.open());
    limits.waits(true);
    w0.reset_circuit_breaker();
    assert!(admitted.has_pending_readiness());
    assert_eq!(
        admitted.restated_readiness(&clock, now + Duration::from_millis(5)),
        (true, 0)
    );
    limits.waits(false);
    assert!(limits.open());

    assert!(w0.set_stall(Some(StallReason::Unreachable)));
    now += Duration::from_secs(1);
    admitted.swept(&clock, now);
    assert!(!limits.open());
    limits.waits(true);
    assert!(w0.set_stall(None));
    assert!(admitted.has_pending_readiness());
    assert_eq!(
        admitted.restated_readiness(&clock, now + Duration::from_millis(5)),
        (true, 0)
    );
    limits.waits(false);
    assert!(limits.open());
}

#[test]
fn readiness_loss_on_open_member_does_not_queue_pending_or_close() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = basic_breaker_worker("http://open-loss-0:8000");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0) as Arc<dyn Worker>]);
    let id = worker_id(&*w0);
    let clock = DecisionClock::new();
    let now = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, now);
    assert!(limits.open());

    w0.record_circuit_breaker_outcome(false);
    assert!(
        !admitted.has_pending_readiness(),
        "breaker open on an open member is left to the restate and the sweep"
    );
    assert!(
        limits.open(),
        "a loss of readiness on an open member is left to the restate and the sweep"
    );

    w0.reset_circuit_breaker();
    w0.set_status(WorkerStatus::Draining);
    assert!(
        !admitted.has_pending_readiness(),
        "drain on an open member is left to the restate and the sweep"
    );
    assert!(limits.open());
}

#[test]
fn retired_member_readiness_callback_does_not_queue_pending() {
    let (room, _, start) = enforced_room(1.0, 1);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    room.workers[0].set_status(WorkerStatus::NotReady);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_ne!(member.load.over.load(SeqCst) & NOT_READY, 0);

    // Retire `Since` while `Member`'s observer guard is still registered.
    member.gone();
    assert_ne!(member.load.over.load(SeqCst) & RETIRED, 0);

    room.workers[0].set_status(WorkerStatus::Ready);
    assert!(
        !room.admitted.has_pending_readiness(),
        "retired Since must ignore readiness callbacks even though UNCOUNTED includes NOT_READY"
    );
}

#[test]
fn pending_readiness_clears_after_take_and_skips_departed_keys() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = ready_worker("http://depart-0:8000", MODEL);
    let id = worker_id(&*w0);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    admitted.staffed(&limits, 0, (&list, &[id], None), None, &clock, t0);

    assert_eq!(admitted.restated_readiness(&clock, t0), (false, 0));

    w0.set_status(WorkerStatus::NotReady);
    admitted.swept(&clock, t0 + Duration::from_secs(1));
    w0.set_status(WorkerStatus::Ready);
    assert!(admitted.has_pending_readiness());

    // Depart before restated_readiness runs; queue still drains cleanly with zero wakes.
    drop(list);
    admitted.swept(&clock, t0 + Duration::from_secs(2));
    assert!(!admitted.has_pending_readiness());
    admitted.pending_readiness().push((id, 0));
    assert!(admitted.has_pending_readiness());
    assert_eq!(
        admitted.restated_readiness(&clock, t0 + Duration::from_secs(3)),
        (false, 0)
    );
    assert!(
        !admitted.has_pending_readiness(),
        "restated_readiness must clear pending flag after draining keys"
    );
}

#[test]
fn sweep_clears_prior_pending_and_keeps_mid_sweep_recovery() {
    let (room, _, start) = enforced_room(1.0, 2);
    // Keep worker 0 overloaded via queued load report so it does not time out across sweeps.
    room.admitted.reported(
        &room.loads(&[(0, 1), (1, 0)], start + Duration::from_millis(50)),
        &room.clock,
        start + Duration::from_millis(50),
    );
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(!room.load_limits.open());

    room.workers[1].set_status(WorkerStatus::Ready);
    assert!(room.admitted.has_pending_readiness());
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert!(
        !room.admitted.has_pending_readiness(),
        "sweep must clear pending readiness queued before the sweep"
    );
    assert!(room.load_limits.open());

    // Mark worker 1 NotReady via sweep, then trigger its recovery mid-sweep during CAS.
    room.workers[1].set_status(WorkerStatus::NotReady);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(3));
    assert!(!room.load_limits.open());

    let recover = Arc::clone(&room.workers[1]);
    at_the_restate_cas(move || {
        recover.set_status(WorkerStatus::Ready);
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(4));
    assert!(
        room.admitted.has_pending_readiness(),
        "sweep must clear pending_readiness before iterating workers so mid-sweep recovery stays queued"
    );
}

#[test]
fn race2_ready_recovery_before_restated_cas_requeues_off_path() {
    let (room, _, start) = enforced_room(1.0, 1);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    assert_eq!(member.load.over.load(SeqCst) & NOT_READY, 0);

    // Worker is NotReady when read_ready runs, then recovers to Ready right before restated's CAS
    // while NOT_READY is still 0 (so the observer sees NOT_READY == 0 and does not push).
    room.workers[0].set_status(WorkerStatus::NotReady);
    let w0 = Arc::clone(&room.workers[0]);
    at_the_restate_cas(move || {
        w0.set_status(WorkerStatus::Ready);
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_ne!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "stale restate CAS wrote NOT_READY"
    );
    assert!(
        room.admitted.has_pending_readiness(),
        "post-CAS Dekker check must requeue key when readiness_gen moved before setting NOT_READY"
    );

    room.load_limits.waits(true);
    let (woke, faults) = room
        .admitted
        .restated_readiness(&room.clock, start + Duration::from_millis(1010));
    assert_eq!((woke, faults), (true, 0));
    room.load_limits.waits(false);
    assert_eq!(member.load.over.load(SeqCst) & NOT_READY, 0);
    assert!(room.load_limits.open());
}

#[test]
fn mark_not_ready_racing_ready_recovery_requeues_off_path() {
    let (room, _, start) = enforced_room(1.0, 1);
    let key = (room.ids[0], 0);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, key)
        .expect("member");

    room.workers[0].set_status(WorkerStatus::NotReady);
    {
        let mut kept = room.admitted.kept.lock();
        let held = kept.workers.get_mut(&key).expect("held");
        for m in &mut held.of {
            m.ready_gen = m.since.readiness_gen.load(SeqCst);
        }
        room.workers[0].set_status(WorkerStatus::Ready);
        assert!(
            !room.admitted.has_pending_readiness(),
            "observer saw NOT_READY == 0 before mark_not_ready"
        );
        held.mark_not_ready(Some((key, room.admitted.pending_readiness())));
    }
    assert_ne!(member.load.over.load(SeqCst) & NOT_READY, 0);
    assert!(
        room.admitted.has_pending_readiness(),
        "mark_not_ready Dekker post-check must requeue key when readiness_gen moved"
    );
    room.load_limits.waits(true);
    let (woke, faults) = room
        .admitted
        .restated_readiness(&room.clock, start + Duration::from_millis(50));
    assert_eq!((woke, faults), (true, 0));
    room.load_limits.waits(false);
    assert!(room.load_limits.open());
}

#[test]
fn timed_out_breaker_republished_during_restate_reopens_in_same_pass() {
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let w0 = basic_breaker_worker("http://retry-cb-0:8000");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0) as Arc<dyn Worker>]);
    let id = worker_id(&*w0);
    let clock = DecisionClock::new();
    let start = Instant::now();
    admitted.staffed(&limits, 0, (&workers, &[id], None), None, &clock, start);
    assert!(limits.open());

    w0.record_circuit_breaker_outcome(false);
    admitted.swept(&clock, start + Duration::from_secs(1));
    assert!(!limits.open());

    arm_expired_open_breaker(&w0);
    let member = admitted.member_of(&limits, 0, (id, 0)).expect("member");
    let gen_before = member.readiness_gen.load(SeqCst);

    admitted.swept(&clock, start + Duration::from_secs(2));
    assert!(member.readiness_gen.load(SeqCst) > gen_before);
    assert!(
        limits.open(),
        "timed-out breaker republished inside worker_ready must reopen in the same sweep pass"
    );
}

#[test]
fn draining_worker_with_panicking_status_still_closes_on_restate() {
    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(
        ready_worker("http://status-panic:8000", MODEL),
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

    w0.set_status(WorkerStatus::Draining);
    mask.store(PANIC_STATUS, SeqCst);
    let (_, faults) = admitted.swept(&clock, start + Duration::from_secs(1));
    assert_eq!(faults, 0, "worker_ready must not call Worker::status()");
    assert!(!limits.open());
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
    assert!(unwound.is_err());

    {
        let kept = admitted.kept.lock();
        let held = kept.workers.get(&(id, 0)).expect("original binding kept");
        assert!(held.holds(&w1), "must keep original worker on unwind");
        assert!(!held.of.is_empty());
    }
    drop(list2);
    admitted.swept(&clock, start + Duration::from_secs(1));
    assert!(limits.open());
    let mut uses = Vec::new();
    admitted.uses(|u| uses.push((u.used, u.ceiling, u.workers)));
    assert_eq!(uses, [(0.0, 1.0, 1)]);
}

#[test]
fn sweep_replacement_runtime_state_panic_counts_fault_closes_key_and_retries() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = LoadLimitRule {
        reopen: 100,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally))
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("admission active");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let w1 = ready_worker("http://sweep-rebind:8000", MODEL);
    let w2 = ready_worker("http://sweep-rebind:8000", MODEL);
    let id = worker_id(&*w1);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
    let list2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2)]);
    admitted.staffed(&limits, 0, (&list1, &[id], None), None, &clock, t0);
    admitted.staffed(
        &limits,
        0,
        (&list2, &[id], None),
        None,
        &clock,
        t0 + Duration::from_millis(10),
    );
    assert!(limits.open());

    // Drop newer list2 while w2 stays Ready and surviving w1's runtime_state() panics.
    drop(list2);
    {
        let _hook = on_join_runtime_state(|_| {
            panic_any("simulated sweep replacement runtime_state panic");
        });
        let (_, faults) = admitted.swept(&clock, t0 + Duration::from_secs(1));
        assert_eq!(
            faults, 1,
            "sweep must contain runtime_state panic and count 1 fault"
        );
    }
    let member = admitted.member_of(&limits, 0, (id, 0)).expect("member");
    assert_ne!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "failed sweep rebind must close the expired registration and skip restating it"
    );
    assert!(!limits.open());

    // Expired registration's observer was detached so toggling w2 cannot re-queue it.
    w2.set_status(WorkerStatus::NotReady);
    w2.set_status(WorkerStatus::Ready);
    assert!(!admitted.has_pending_readiness());

    // Once w1's runtime_state() succeeds, the next sweep rebinds w1 and reopens the room.
    let (_, faults) = admitted.swept(&clock, t0 + Duration::from_secs(2));
    assert_eq!(faults, 0);
    assert!(admitted
        .kept
        .lock()
        .workers
        .get(&(id, 0))
        .expect("rebound")
        .holds(&w1));
    assert!(limits.open());
    drop(list1);
}

#[test]
fn off_path_recovery_updates_valid_through_parks_on_panic_and_wakes_sized_pool() {
    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(
        ready_worker("http://expiry-0:8000", MODEL),
        Arc::clone(&mask),
    );
    let w1 = ready_worker("http://expiry-1:8000", MODEL);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let ids = [worker_id(&*w0), worker_id(&*w1)];

    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let expiring = expiring_queued_rule(&mut admitted, 4.0);
    let rule = LoadLimitRule {
        reopen: 100,
        signals: expiring.signals,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            4.0,
            Some(&tally),
        )
    };
    admitted.admit("batch", (i32::MIN, -1), vec![rule], first_fit_hold(), [0]);
    let limits = admitted.load_limits(0, MODEL).expect("batch");
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let loads = held_loads(&list, &[(0, 0), (1, 0)], t0);
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&loads), &clock, t0);
    assert!(limits.open());

    // Close w0 via sweep while w1 stays open, then arm routing_state panic before recovery.
    w0.set_status(WorkerStatus::NotReady);
    admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert!(limits.open(), "w1 keeps pool open");
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    w0.set_status(WorkerStatus::Ready);
    assert!(admitted.has_pending_readiness());

    // Panic in restated_readiness after MAX_AGE parks valid_through and records key in retry.
    let t_exp = t0 + MAX_AGE + Duration::from_secs(1);
    let (woke, faults) = admitted.restated_readiness(&clock, t_exp);
    assert_eq!((woke, faults), (false, 1));
    assert!(
        admitted.kept.lock().retry.contains_key(&(ids[0], 0)),
        "failed restated_readiness must record key in retry"
    );
    assert_eq!(
        admitted
            .kept
            .lock()
            .workers
            .get(&(ids[0], 0))
            .expect("w0")
            .valid_through,
        u64::MAX,
        "failed restated_readiness must park due valid_through"
    );

    // Clear panic, publish fresh report on w0 (still NotReady), clear expiries, then recover.
    mask.store(0, SeqCst);
    let t1 = t_exp + Duration::from_secs(1);
    w0.set_status(WorkerStatus::NotReady);
    let loads1 = held_loads(&list, &[(0, 0), (1, 0)], t1);
    admitted.reported(&loads1, &clock, t1);
    admitted.swept(&clock, t1 + Duration::from_secs(1));
    let expected_until = clock.micros(t1 + MAX_AGE);
    assert_eq!(admitted.valid_through.load(SeqCst), expected_until);

    {
        let mut kept = admitted.kept.lock();
        kept.workers
            .get_mut(&(ids[0], 0))
            .expect("w0")
            .valid_through = u64::MAX;
        kept.expiries.clear();
    }
    admitted.valid_through.store(u64::MAX, SeqCst);

    limits.waits(true);
    w0.set_status(WorkerStatus::Ready);
    let (woke, faults) = admitted.restated_readiness(&clock, t1 + Duration::from_secs(2));
    assert_eq!(
        (woke, faults),
        (true, 0),
        "FirstFit recovery with free peer must wake waiters"
    );
    assert_eq!(
        admitted.valid_through.load(SeqCst),
        expected_until,
        "restated_readiness must update expiries and Admitted::valid_through"
    );
}

fn take_wake(wake: &Notify) -> bool {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Waker},
    };
    let mut cx = Context::from_waker(Waker::noop());
    pin!(wake.notified()).poll(&mut cx).is_ready()
}

#[test]
fn building_an_admission_allocates_no_readiness_queue() {
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None);
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
    assert!(
        admitted.pending_readiness.get().is_none(),
        "a spec that is only validated must not allocate the queue"
    );
}

#[test]
fn a_recovery_wakes_through_the_wake_shared_before_or_after_the_first_join() {
    for share_first in [true, false] {
        let rule = LoadLimitRule {
            reopen: 100,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
        };
        let mut admitted = Admitted::new(1);
        admitted.admit("batch", (i32::MIN, -1), vec![rule], enforced_hold(), [0]);
        let limits = admitted.load_limits(0, MODEL).expect("admission active");
        let worker = ready_worker("http://shared-wake-0:8000", MODEL);
        let id = worker_id(&*worker);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let clock = DecisionClock::new();
        let start = Instant::now();
        let wake = Arc::new(Notify::new());
        if share_first {
            admitted.share_readiness_wake(Arc::clone(&wake));
        }
        admitted.staffed(&limits, 0, (&list, &[id], None), None, &clock, start);
        if !share_first {
            admitted.share_readiness_wake(Arc::clone(&wake));
        }

        worker.set_status(WorkerStatus::NotReady);
        admitted.swept(&clock, start + Duration::from_secs(1));
        assert!(!take_wake(&wake), "a loss of readiness wakes nothing");
        worker.set_status(WorkerStatus::Ready);
        assert!(
            take_wake(&wake),
            "share_first={share_first}: the recovery must reach the shared wake"
        );
    }
}
