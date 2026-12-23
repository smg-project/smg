//! Contained `Worker::load` panics inside admission: marks, free counts, turns, warnings and
//! recovery once the worker answers again.

use std::{
    cell::RefCell,
    iter::once,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{
            AtomicBool, AtomicI32, AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering::SeqCst,
        },
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::{
    identity::basic::{Worker, WorkerLoadGuard},
    test_support::{panicking_reads_with, ready_worker, without_runtime_state},
};

use super::{
    at_the_crossing, load_limit, look, measure, one_rank_load_reqs_only, queued_and_sent,
    room_holding, worker_id, Admitted, BandEntries, DecisionClock, DispatchCredit, Hold, Key,
    Lease, LoadLimitRule, LoadSnapshot, OwnLimit, Part, Room, SentSettings, Side, Target,
    COUNT_ONLY, FIRST, MAX_AGE, MODEL,
};
use crate::{
    document::spec::QueueOrder,
    engine::framework::{
        admission::{
            at_the_in_flight_read, edges::tests::logged, over_bit, sizing::tests as sizing_tests,
            BandTerms, Since,
        },
        limits::Charged,
    },
    stages::cost_terms::CostTerm,
    tracking::Placed,
};

type WorkerLoadStep = Rc<dyn Fn(&dyn Worker)>;

thread_local! {
    static WORKER_LOAD_STEP: RefCell<Option<WorkerLoadStep>> = const { RefCell::new(None) };
    static READINESS_STEP: RefCell<Option<WorkerLoadStep>> = const { RefCell::new(None) };
    static LIVENESS_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(crate) struct ReadinessHookGuard;

impl Drop for ReadinessHookGuard {
    fn drop(&mut self) {
        READINESS_STEP.with(|slot| *slot.borrow_mut() = None);
    }
}

pub(crate) fn on_readiness_check(step: impl Fn(&dyn Worker) + 'static) -> ReadinessHookGuard {
    READINESS_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    ReadinessHookGuard
}

pub(in crate::engine::framework::admission) fn run_the_readiness_step(worker: &dyn Worker) {
    let step = READINESS_STEP
        .try_with(|slot| slot.borrow().clone())
        .ok()
        .flatten();
    if let Some(step) = step {
        step(worker);
    }
}

struct LivenessHookGuard;

impl Drop for LivenessHookGuard {
    fn drop(&mut self) {
        LIVENESS_STEP.with(|slot| *slot.borrow_mut() = None);
    }
}

fn on_liveness_step(step: impl FnOnce() + 'static) -> LivenessHookGuard {
    LIVENESS_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
    LivenessHookGuard
}

pub(in crate::engine::framework::admission) fn run_the_liveness_step() {
    if let Some(step) = LIVENESS_STEP
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten()
    {
        step();
    }
}

pub(crate) struct WorkerLoadHookGuard;

impl Drop for WorkerLoadHookGuard {
    fn drop(&mut self) {
        WORKER_LOAD_STEP.with(|slot| *slot.borrow_mut() = None);
    }
}

/// Runs `step` before each [`Worker::load`] inside `WorkerLoad::in_flight` on this thread until
/// the returned guard drops.
pub(crate) fn on_worker_load(step: impl Fn(&dyn Worker) + 'static) -> WorkerLoadHookGuard {
    WORKER_LOAD_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    WorkerLoadHookGuard
}

pub(in crate::engine::framework::admission) fn run_the_worker_load_step(worker: &dyn Worker) {
    let step = WORKER_LOAD_STEP
        .try_with(|slot| slot.borrow().clone())
        .ok()
        .flatten();
    if let Some(step) = step {
        step(worker);
    }
}

fn panic_load_while(armed: &Arc<AtomicBool>) -> WorkerLoadHookGuard {
    let armed = Arc::clone(armed);
    on_worker_load(move |_| {
        if armed.load(SeqCst) {
            panic_any("the worker's load read panics");
        }
    })
}

/// Panics on the `n`th `Worker::load` (0-based) while `armed`; returns the call count.
fn panic_load_on_call(
    n: usize,
    armed: &Arc<AtomicBool>,
) -> (Arc<AtomicUsize>, WorkerLoadHookGuard) {
    let (armed, calls) = (Arc::clone(armed), Arc::new(AtomicUsize::new(0)));
    let seen = Arc::clone(&calls);
    let hook = on_worker_load(move |_| {
        if seen.fetch_add(1, SeqCst) == n && armed.load(SeqCst) {
            panic_any("the worker's load read panics");
        }
    });
    (calls, hook)
}

fn live(index: usize, capacity: f64) -> LoadLimitRule {
    LoadLimitRule {
        index,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], capacity, None)
    }
}

fn unbound_running_window(index: usize) -> LoadLimitRule {
    LoadLimitRule {
        index,
        capacity: Some(OwnLimit::RunningWindow),
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 0.0, None)
    }
}

fn room_with(
    hold: Hold,
    rules: Vec<LoadLimitRule>,
    workers: Arc<[Arc<dyn Worker>]>,
    queued: &[(usize, i32)],
) -> (Room, Instant) {
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), rules, hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("the admission is on");
    let ids = workers.iter().map(|worker| worker_id(&**worker)).collect();
    let room = Room {
        admitted,
        load_limits,
        clock: DecisionClock::new(),
        workers,
        ids,
    };
    let start = Instant::now();
    room.staffed(&room.loads(queued, start), start);
    (room, start)
}

fn single(hold: Hold, rules: Vec<LoadLimitRule>, queued: i32) -> (Room, Arc<Since>, Instant) {
    let room = room_holding(hold, |_| rules, 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, queued)], start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("a load limit counts the worker");
    (room, member, start)
}

#[test]
fn a_restate_whose_load_read_panics_ends_its_turn_and_a_release_is_judged_at_once() {
    for hold in [COUNT_ONLY, measure::sizing(COUNT_ONLY)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        let (room, member, start) = single(hold, vec![requests, live(1, 10.0)], 0);
        assert!(room.pick(1, 0, Part::default()));
        assert!(room.overloaded(0), "one request of one");
        let armed = Arc::new(AtomicBool::new(true));
        let _hook = panic_load_while(&armed);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(
            member.load.restating.load(SeqCst) & 1,
            0,
            "the restate's turn ended"
        );
        let word = member.load.over.load(SeqCst);
        assert_ne!(word & over_bit(0, 0), 0, "one request of one still");
        assert_ne!(word & over_bit(1, 0), 0, "unread live limit reads as full");
        room.admitted.unbook(Key::Seed(1), FIRST);
        let word = member.load.over.load(SeqCst);
        assert_eq!(word & over_bit(0, 0), 0, "release clears sent.requests");
        assert_ne!(word & over_bit(1, 0), 0, "live limit stays closed");
        assert!(room.overloaded(0));
        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(room.load_limits.open());
    }
}

#[test]
fn a_restate_that_unwinds_ends_its_turn() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let (room, member, start) = single(COUNT_ONLY, vec![requests], 0);
    assert!(room.pick(1, 0, Part::default()));
    look::on_the_look_step(|| panic_any("a fault inside the turn"));
    let swept = catch_unwind(AssertUnwindSafe(|| {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
    }));
    assert!(swept.is_err());
    assert_eq!(
        member.load.restating.load(SeqCst) & 1,
        0,
        "the turn ended with the unwind"
    );
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(!room.overloaded(0), "the release is judged at once");
}

#[test]
fn a_panicking_dispatch_completes_its_transfer_and_keeps_the_crossing() {
    let settings = SentSettings {
        report_delay_ms: Some(0),
        ..SentSettings::default()
    };
    let tally = Arc::new(DispatchCredit::new(settings));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let (room, member, start) = single(COUNT_ONLY, vec![tokens, live(1, 10.0)], 0);
    let of = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    assert!(room.pick(1, 0, of(4)));
    assert!(!room.overloaded(0), "four tokens of ten");
    let dispatch_at = start + Duration::from_secs(1);
    let armed = Arc::new(AtomicBool::new(true));
    let _hook = panic_load_while(&armed);
    let lease = Lease {
        issued_micros: room.clock.micros(dispatch_at),
        tokens: 10,
        ..Lease::default()
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    room.admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (of(10), None));
    let word = member.load.over.load(SeqCst);
    assert_ne!(word & over_bit(0, 0), 0, "ten tokens of ten stands");
    assert_ne!(word & over_bit(1, 0), 0, "live limit reads as full");
    assert!(!room.load_limits.open());
    let told = || {
        let mut out = Vec::new();
        room.admitted
            .uses(|limit| out.push((limit.used, limit.ceiling, limit.workers)));
        out
    };
    assert_eq!(
        told(),
        [(10.0, 10.0, 1), (10.0, 10.0, 1)],
        "unread live limit reports use capped at ceiling"
    );
    armed.store(false, SeqCst);
    let covered_at = dispatch_at + Duration::from_secs(1);
    let loads = room.loads(&[(0, 0)], covered_at);
    room.admitted.reported(&loads, &room.clock, covered_at);
    assert_eq!(
        told(),
        [(0.0, 10.0, 1), (0.0, 10.0, 1)],
        "covering report clears transferred tokens without leak"
    );
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
}

#[test]
fn a_first_live_read_panic_in_judged_marks_the_worker_full() {
    let (room, member, start) = single(COUNT_ONLY, vec![live(0, 10.0)], 0);
    let armed = Arc::new(AtomicBool::new(true));
    let _hook = panic_load_while(&armed);
    assert!(room.pick(1, 0, Part::default()));
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "first live read panic closes the worker"
    );
    assert!(room.overloaded(0));
    assert!(!room.load_limits.open());
    armed.store(false, SeqCst);
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(!room.load_limits.open(), "recheck waits for restate retry");
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
}

#[test]
fn a_load_read_that_panics_during_a_restate_publishes_clear_and_signal_expiry() {
    use smg_worker::worker::NamedValue;

    use crate::load::signals::SignalColumn;

    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 80,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let room = room_holding(
        hold,
        |admitted| {
            let held =
                SignalColumn::new("held", "tokens", 0, u32::try_from(MAX_AGE.as_millis()).ok());
            admitted.name_signals(std::slice::from_ref(&held));
            let rule0 = LoadLimitRule {
                signals: [(held, 1.0)].into_iter().collect(),
                ..queued_and_sent(10.0)
            };
            vec![rule0, live(1, 100.0)]
        },
        1,
    );
    let snapshot = |queued: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(
            once((room.workers[0].url().to_owned(), report)).collect(),
        )
    };
    let start = Instant::now();
    room.staffed(&snapshot(9, start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("a load limit counts the worker");
    assert!(room.pick(1, 0, Part::default()));
    let both = over_bit(0, 0) | over_bit(0, 1);
    assert_eq!(member.load.over.load(SeqCst) & both, both);
    let armed = Arc::new(AtomicBool::new(true));
    let _hook = panic_load_while(&armed);
    let report_at = start + Duration::from_secs(1);
    let loads = snapshot(4, report_at);
    room.admitted.reported(&loads, &room.clock, report_at);
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(
        member.load.over.load(SeqCst) & both,
        0,
        "rule 0 cleared both bands on report + cancel"
    );
    assert_ne!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    assert!(!room.load_limits.open_at(0) && !room.load_limits.open_at(1));
    // Signal expiry was published despite the load panic: after MAX_AGE, refresh expires it.
    let expired_at = report_at + MAX_AGE + Duration::from_secs(1);
    let _ = room.admitted.refresh(&room.clock, expired_at);
    let mut told = Vec::new();
    room.admitted
        .uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
    assert_eq!(
        told[0],
        (0.0, 0.0, 0),
        "expired signal uncounts rule 0 on refresh"
    );
    armed.store(false, SeqCst);
    let heal_at = expired_at + Duration::from_secs(1);
    let loads = snapshot(6, heal_at);
    room.admitted.reported(&loads, &room.clock, heal_at);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open_at(0) && room.load_limits.open_at(1));
}

#[test]
fn a_worker_whose_load_panics_reopens_under_its_reopen_mark() {
    let (room, member, start) = single(COUNT_ONLY, vec![live(0, 10.0)], 0);
    for seed in 1..=6 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    assert!(!room.overloaded(0), "six of ten stays open");
    let armed = Arc::new(AtomicBool::new(true));
    let _hook = panic_load_while(&armed);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(room.overloaded(0), "panicking read marks worker full");
    assert!(!room.load_limits.open());
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert!(
        room.overloaded(0),
        "six of ten stays closed above reopen mark of five"
    );
    room.admitted.unbook(Key::Seed(6), FIRST);
    assert_eq!(
        member.load.over.load(SeqCst),
        0,
        "five of ten reaches reopen mark"
    );
    assert!(room.load_limits.open());
}

#[test]
fn a_panicking_load_warns_once_per_episode_bounds_retries_and_restates_other_workers() {
    let raw_url = "http://user:secret@10.0.0.1:8000/v1?token=topsecret";
    let w0 = ready_worker(raw_url, MODEL);
    let w1 = ready_worker("http://worker-1:8000", MODEL);
    let redacted = w0.redacted_url().to_owned();
    assert!(!redacted.contains("secret") && !redacted.contains("topsecret"));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let rules = vec![queued_and_sent(10.0), live(1, 10.0)];
    let (room, start) = room_with(COUNT_ONLY, rules, workers, &[(0, 0), (1, 0)]);
    let target_url = w0.url().to_owned();
    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |worker| {
        if worker.url() == target_url {
            calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) {
                panic_any("persistent worker load panic");
            }
        }
    });
    let output = logged(|| {
        let at = start + Duration::from_secs(1);
        let loads = room.loads(&[(0, 0), (1, 10)], at);
        room.admitted.reported(&loads, &room.clock, at);
        assert!(room.overloaded(0), "panicking worker reads as full");
        assert!(
            room.overloaded(1),
            "other worker follows its report of ten immediately after reported"
        );
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(3));
        assert!(room.pick(1, 0, Part::default()));
        room.admitted.unbook(Key::Seed(1), FIRST);
        room.admitted.uses(|_| {});
    });
    assert_eq!(
        calls.load(SeqCst),
        3,
        "only reported and the two sweeps call worker.load(); pick/unbook/uses skip it"
    );
    let warns: Vec<_> = output
        .lines()
        .filter(|line| line.contains("a worker's load read panicked"))
        .collect();
    assert_eq!(
        warns.len(),
        1,
        "repeated panics in one episode log once: {output}"
    );
    assert!(
        warns[0].contains(&redacted),
        "warning must name redacted address {redacted}: {}",
        warns[0]
    );
    assert!(
        !output.contains("secret") && !output.contains("topsecret"),
        "warning must not leak raw URL credentials or query: {output}"
    );
    // Heal on a sweep, then fail a second time: the new episode logs its own warning once.
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(4));
    assert!(!room.overloaded(0), "healed worker reopens on sweep");
    armed.store(true, SeqCst);
    let second_output = logged(|| {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(5));
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(6));
    });
    let second_warns = second_output
        .lines()
        .filter(|line| line.contains("a worker's load read panicked"))
        .count();
    assert_eq!(
        second_warns, 1,
        "second failure episode logs once: {second_output}"
    );
}

#[test]
fn an_intermittent_load_panic_does_not_loop_stabilize_forever() {
    let (room, _, start) = single(COUNT_ONLY, vec![live(0, 1.0)], 0);
    assert!(room.pick(1, 0, Part::default()));
    assert!(room.overloaded(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed = Arc::new(AtomicBool::new(true));
    let calls_cb = Arc::clone(&calls);
    let armed_cb = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if !armed_cb.load(SeqCst) {
            return;
        }
        let n = calls_cb.fetch_add(1, SeqCst);
        if n >= 12 {
            return;
        }
        if !n.is_multiple_of(3) {
            panic_any("intermittent load panic");
        }
    });
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(
        calls.load(SeqCst),
        2,
        "once the second read panics, stabilize stops calling worker.load()"
    );
    assert!(room.overloaded(0));
    assert!(!room.load_limits.open());
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(!room.overloaded(0));
    assert!(room.load_limits.open());
}

#[test]
fn a_panicking_recheck_rechecks_over_when_a_concurrent_recheck_cleared_it() {
    let (room, member, _) = single(COUNT_ONLY, vec![live(0, 1.0)], 0);
    assert!(room.pick(1, 0, Part::default()));
    assert!(room.overloaded(0));
    let member_cb = Arc::clone(&member);
    let stage = Arc::new(AtomicUsize::new(0));
    let stage_cb = Arc::clone(&stage);
    let b_cleared = Arc::new(AtomicBool::new(false));
    let b_over = Arc::new(AtomicU64::new(u64::MAX));
    let b_cleared_cb = Arc::clone(&b_cleared);
    let b_over_cb = Arc::clone(&b_over);
    let _hook = on_worker_load(move |_| {
        if stage_cb.fetch_add(1, SeqCst) == 0 {
            b_cleared_cb.store(member_cb.rejudged(), SeqCst);
            b_over_cb.store(member_cb.load.over.load(SeqCst), SeqCst);
            panic_any("A panics after B cleared the mark");
        }
    });
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(
        b_cleared.load(SeqCst),
        "B must clear the mark before A's read panics"
    );
    assert_eq!(b_over.load(SeqCst), 0, "B must observe cleared over word");
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "A reloads over and re-sets the mark"
    );
    assert!(!room.load_limits.open());
}

#[test]
fn a_panicking_final_sample_in_recheck_unobservable_does_not_reopen_the_room() {
    let w = without_runtime_state(ready_worker("http://worker-0:8000", MODEL));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    let (room, _) = room_with(COUNT_ONLY, vec![live(0, 1.0)], workers, &[(0, 0)]);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    let guard = Placed::from(Arc::clone(&w)).guard(None);
    assert!(room.pick(1, 0, Part::default()));
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(room.overloaded(0), "guard keeps worker overloaded at 1/1");
    drop(guard);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        if calls_cb.fetch_add(1, SeqCst) == 2 {
            panic_any("final after-sample panics");
        }
    });
    assert!(
        !room
            .admitted
            .recheck_unobservable_in_flight(&room.load_limits),
        "panicking after-sample must not report reopened"
    );
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert!(!room.load_limits.open());
}

#[test]
fn a_transaction_retry_and_late_panic_honor_the_panic_latch() {
    let (room, member, start) = single(COUNT_ONLY, vec![live(0, 10.0)], 0);
    let armed = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) {
            panic_any("concurrent panic during tx retry");
        }
    });
    // Retry after `tx_epoch` advances must see the latch without re-calling `worker.load()`.
    let member_cb = Arc::clone(&member);
    let armed_tx = Arc::clone(&armed);
    at_the_in_flight_read(move || {
        member_cb.load.add_unsent(1);
        member_cb.load.add_unsent(-1);
        armed_tx.store(true, SeqCst);
        assert_eq!(member_cb.load.in_flight(), i64::MAX);
        armed_tx.store(false, SeqCst);
    });
    assert_eq!(
        member.load.in_flight(),
        i64::MAX,
        "tx retry must honor active panic latch"
    );
    assert_eq!(
        calls.load(SeqCst),
        2,
        "retry must not invoke worker.load() a third time while latched"
    );
    // Heal on sweep, then test a late panic without a `tx_epoch` change before acceptance.
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    let after_sweep = calls.load(SeqCst);
    let member_late = Arc::clone(&member);
    let armed_late = Arc::clone(&armed);
    at_the_in_flight_read(move || {
        armed_late.store(true, SeqCst);
        assert_eq!(member_late.load.in_flight(), i64::MAX);
        armed_late.store(false, SeqCst);
    });
    assert_eq!(
        member.load.in_flight(),
        i64::MAX,
        "non-restate read must reject sample if latch activated before acceptance"
    );
    assert_eq!(
        calls.load(SeqCst),
        after_sweep + 2,
        "final read ran both outer sample and nested panic"
    );
}

#[test]
fn a_panicking_usage_scrape_caps_at_ceiling_without_latching_admission() {
    let w = ready_worker("http://user:secret@10.0.0.1:8000/v1?token=topsecret", MODEL);
    let redacted = w.redacted_url().to_owned();
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    let (room, _) = room_with(COUNT_ONLY, vec![live(0, 10.0)], workers, &[(0, 0)]);
    for seed in 1..=7 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    assert!(!room.overloaded(0), "seven of ten stays open");
    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) {
            panic_any("scrape-only load panic");
        }
    });
    let mut told = Vec::new();
    let scrape_log = logged(|| {
        room.admitted
            .uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
        room.admitted.uses(|_| {});
    });
    assert_eq!(
        told,
        [(10.0, 10.0, 1)],
        "scrape caps failed read at ceiling"
    );
    let scrape_warns: Vec<_> = scrape_log
        .lines()
        .filter(|l| l.contains("a worker's load read panicked during a usage scrape"))
        .collect();
    assert_eq!(
        scrape_warns.len(),
        1,
        "repeated scrape panics warn once: {scrape_log}"
    );
    assert!(scrape_warns[0].contains(&redacted));
    assert!(!scrape_log.contains("secret") && !scrape_log.contains("topsecret"));
    armed.store(false, SeqCst);
    room.admitted.unbook(Key::Seed(7), FIRST);
    assert!(
        !room.overloaded(0) && room.load_limits.open(),
        "scrape panic must not latch admission or trip a healthy release"
    );
    // Healthy scrape resets the scrape warning flag so a later scrape-only failure warns again.
    told.clear();
    room.admitted
        .uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
    assert_eq!(told, [(6.0, 10.0, 1)]);
    armed.store(true, SeqCst);
    let second_scrape_log = logged(|| {
        room.admitted.uses(|_| {});
    });
    assert_eq!(
        second_scrape_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked during a usage scrape"))
            .count(),
        1,
        "second scrape failure episode warns once: {second_scrape_log}"
    );
    // When admission itself latches `load_panicked`, a scrape honors it without calling `load()`.
    assert!(room.pick(8, 0, Part::default()));
    assert!(room.overloaded(0));
    let before_scrape = calls.load(SeqCst);
    told.clear();
    room.admitted
        .uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
    assert_eq!(told, [(10.0, 10.0, 1)]);
    assert_eq!(
        calls.load(SeqCst),
        before_scrape,
        "scrape honors existing admission latch"
    );
}

#[test]
fn a_concurrent_recovery_during_payload_drop_does_not_suppress_the_next_warning() {
    struct RecoverOnDrop {
        room: &'static Room,
        at: Instant,
        armed: Arc<AtomicBool>,
    }
    impl Drop for RecoverOnDrop {
        fn drop(&mut self) {
            self.armed.store(false, SeqCst);
            self.room.admitted.swept(&self.room.clock, self.at);
        }
    }

    let room: &'static Room = Box::leak(Box::new(room_holding(
        COUNT_ONLY,
        |_| vec![live(0, 10.0)],
        1,
    )));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let armed = Arc::new(AtomicBool::new(true));
    let drop_recover = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let drop_cb = Arc::clone(&drop_recover);
    let _hook = on_worker_load(move |_| {
        if !armed_cb.load(SeqCst) {
            return;
        }
        if drop_cb.swap(false, SeqCst) {
            panic_any(RecoverOnDrop {
                room,
                at: start + Duration::from_secs(1),
                armed: Arc::clone(&armed_cb),
            });
        }
        panic_any("second episode panic");
    });
    let first_log = logged(|| {
        assert!(room.pick(1, 0, Part::default()));
    });
    assert_eq!(
        first_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked"))
            .count(),
        1
    );
    assert!(!room.overloaded(0), "sweep during payload drop recovered");
    armed.store(true, SeqCst);
    let second_log = logged(|| {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
    });
    assert_eq!(
        second_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked"))
            .count(),
        1,
        "next failure episode still warns after recovery during payload drop: {second_log}"
    );
}

#[test]
fn sized_measure_and_fits_recover_without_deadlock_on_payload_drop() {
    struct RecoverOnDrop {
        room: Arc<Room>,
        at: Instant,
        armed: Arc<AtomicBool>,
    }
    impl Drop for RecoverOnDrop {
        fn drop(&mut self) {
            self.armed.store(false, SeqCst);
            self.room.admitted.swept(&self.room.clock, self.at);
        }
    }

    let room = Arc::new(room_holding(
        measure::sizing(COUNT_ONLY),
        |_| vec![live(0, 10.0)],
        1,
    ));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let room_for_thread = Arc::clone(&room);
    let (done_tx, done_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let armed = Arc::new(AtomicBool::new(true));
        let step_at = Arc::new(AtomicUsize::new(1));
        let armed_cb = Arc::clone(&armed);
        let step_cb = Arc::clone(&step_at);
        let room_cb = Arc::clone(&room_for_thread);
        let _hook = on_worker_load(move |_| {
            if !armed_cb.load(SeqCst) {
                return;
            }
            let secs = u64::try_from(step_cb.fetch_add(1, SeqCst)).unwrap_or(1);
            panic_any(RecoverOnDrop {
                room: Arc::clone(&room_cb),
                at: start + Duration::from_secs(secs),
                armed: Arc::clone(&armed_cb),
            });
        });

        let _ = room_for_thread.load_limits.measure(0);
        assert!(
            !room_for_thread.overloaded(0),
            "reentrant sweep during sized measure() must recover"
        );
        assert_eq!(room_for_thread.load_limits.measure(0).room, 10.0);

        armed.store(true, SeqCst);
        let _ = room_for_thread.load_limits.fits(Part::default(), FIRST);
        assert!(
            !room_for_thread.overloaded(0),
            "reentrant sweep during sized fits() must recover"
        );
        assert!(room_for_thread.load_limits.fits(Part::default(), FIRST));
        let _ = done_tx.send(());
    });
    assert!(
        done_rx.recv_timeout(Duration::from_secs(2)).is_ok(),
        "sized measure()/fits() deadlocked on reentrant sweep during panic payload drop"
    );
    handle.join().expect("recovery thread completed");
}

#[test]
fn a_worker_shared_by_two_admissions_warns_once_per_failed_scrape_and_resets_on_recovery() {
    let w = ready_worker("http://user:secret@10.0.0.1:8000/v1?token=topsecret", MODEL);
    let redacted = w.redacted_url().to_owned();
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    let ids = vec![worker_id(&*w)];
    let mut admitted = Admitted::new(2);
    admitted.admit(
        "alpha",
        (i32::MIN, -1),
        vec![live(0, 10.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit("beta", (i32::MIN, -1), vec![live(0, 20.0)], COUNT_ONLY, [1]);
    let limits_a = admitted.load_limits(0, MODEL).expect("alpha");
    let limits_b = admitted.load_limits(1, MODEL).expect("beta");
    let clock = DecisionClock::new();
    let start = Instant::now();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(start);
    let loads = LoadSnapshot::from_loads_for_test(once((w.url().to_owned(), report)).collect());
    let list = (&workers, &*ids, None);
    admitted.staffed(&limits_a, 0, list, Some(&loads), &clock, start);
    admitted.staffed(&limits_b, 0, list, Some(&loads), &clock, start);

    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if armed_cb.load(SeqCst) {
            panic_any("shared worker scrape panic");
        }
    });
    let mut told = Vec::new();
    let first_log = logged(|| {
        admitted.uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
    });
    assert_eq!(told, [(10.0, 10.0, 1), (20.0, 20.0, 1)]);
    let first_warns: Vec<_> = first_log
        .lines()
        .filter(|l| l.contains("a worker's load read panicked during a usage scrape"))
        .collect();
    assert_eq!(
        first_warns.len(),
        1,
        "shared worker emits one warning across both admissions: {first_log}"
    );
    assert!(first_warns[0].contains(&redacted));
    assert!(!first_log.contains("secret") && !first_log.contains("topsecret"));

    armed.store(false, SeqCst);
    told.clear();
    admitted.uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
    assert_eq!(told, [(0.0, 10.0, 1), (0.0, 20.0, 1)]);

    armed.store(true, SeqCst);
    let second_log = logged(|| {
        admitted.uses(|_| {});
    });
    assert_eq!(
        second_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked during a usage scrape"))
            .count(),
        1,
        "second scrape episode warns once across both admissions: {second_log}"
    );
}

#[test]
fn a_partial_healthy_scrape_across_shared_admissions_does_not_reset_the_warning() {
    let w = ready_worker("http://user:secret@10.0.0.1:8000/v1?token=topsecret", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    let ids = vec![worker_id(&*w)];
    let mut admitted = Admitted::new(2);
    admitted.admit(
        "alpha",
        (i32::MIN, -1),
        vec![live(0, 10.0)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit("beta", (i32::MIN, -1), vec![live(0, 20.0)], COUNT_ONLY, [1]);
    let limits_a = admitted.load_limits(0, MODEL).expect("alpha");
    let limits_b = admitted.load_limits(1, MODEL).expect("beta");
    let clock = DecisionClock::new();
    let start = Instant::now();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(start);
    let loads = LoadSnapshot::from_loads_for_test(once((w.url().to_owned(), report)).collect());
    let list = (&workers, &*ids, None);
    admitted.staffed(&limits_a, 0, list, Some(&loads), &clock, start);
    admitted.staffed(&limits_b, 0, list, Some(&loads), &clock, start);

    // Alpha panics and beta succeeds on every scrape: beta must not reset the warning mid-pass.
    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        if armed_cb.load(SeqCst) && calls_cb.fetch_add(1, SeqCst).is_multiple_of(2) {
            panic_any("alpha panics while beta succeeds");
        }
    });
    let mut told = Vec::new();
    let partial_log = logged(|| {
        admitted.uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
        admitted.uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
    });
    assert_eq!(
        told,
        [
            (10.0, 10.0, 1),
            (0.0, 20.0, 1),
            (10.0, 10.0, 1),
            (0.0, 20.0, 1)
        ]
    );
    assert_eq!(
        partial_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked during a usage scrape"))
            .count(),
        1,
        "partial healthy scrape must not reset warning between passes: {partial_log}"
    );

    // Only a fully healthy scrape across both admissions resets the warning for a future episode.
    armed.store(false, SeqCst);
    admitted.uses(|_| {});
    armed.store(true, SeqCst);
    calls.store(0, SeqCst);
    let after_recovery_log = logged(|| {
        admitted.uses(|_| {});
    });
    assert_eq!(
        after_recovery_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked during a usage scrape"))
            .count(),
        1,
        "new episode warns once after a fully healthy scrape: {after_recovery_log}"
    );
}

#[test]
fn a_panicking_readiness_read_marks_not_ready_and_warns_once_with_redacted_url() {
    use smg_worker::worker::WorkerStatus;

    let raw_url = "http://user:secret@10.0.0.2:8000/v1?token=topsecret";
    let w0 = ready_worker(raw_url, MODEL);
    let redacted = w0.redacted_url().to_owned();
    assert!(!redacted.contains("secret") && !redacted.contains("topsecret"));
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let (room, _) = room_with(
        COUNT_ONLY,
        vec![rule],
        Arc::from([Arc::clone(&w0)]),
        &[(0, 0)],
    );

    let panics = Arc::new(AtomicUsize::new(0));
    let arm_panic = |counter: &Arc<AtomicUsize>| {
        let counter = Arc::clone(counter);
        on_readiness_check(move |_| {
            counter.fetch_add(1, SeqCst);
            panic_any("simulated readiness panic");
        })
    };
    fn count_warns(output: &str) -> Vec<&str> {
        output
            .lines()
            .filter(|l| l.contains("readiness read panicked"))
            .collect()
    }

    assert!(room.pick(1, 0, Part::default()));
    let hook = arm_panic(&panics);

    let output = logged(|| {
        room.admitted.unbook(Key::Seed(1), FIRST);
    });
    assert!(panics.load(SeqCst) >= 1);
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(room.load_limits.pools[0].open[0].load(SeqCst), 0);
    let warns = count_warns(&output);
    assert_eq!(
        warns.len(),
        1,
        "panicking readiness check must emit a contained warning: {output}"
    );
    assert!(
        warns[0].contains(&redacted),
        "warning must name redacted address {redacted}: {}",
        warns[0]
    );
    assert!(
        !warns[0].contains("secret") && !warns[0].contains("topsecret"),
        "warning must not leak credentials: {}",
        warns[0]
    );

    // A second panicking read via the readiness observer in the same episode stays silent.
    let before_second = panics.load(SeqCst);
    let second = logged(|| {
        w0.set_status(WorkerStatus::Draining);
    });
    assert!(
        panics.load(SeqCst) > before_second,
        "observer must execute a second panicking readiness read"
    );
    assert_eq!(
        count_warns(&second).len(),
        0,
        "once-per-episode latch must suppress repeat warnings: {second}"
    );

    // Clear the hook, let a readiness read succeed so the latch resets, then panic again.
    drop(hook);
    w0.set_status(WorkerStatus::Ready);
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(room.load_limits.pools[0].open[0].load(SeqCst), 1);

    let _hook = arm_panic(&panics);
    let before_third = panics.load(SeqCst);
    let third = logged(|| {
        w0.set_status(WorkerStatus::Draining);
    });
    assert!(panics.load(SeqCst) > before_third);
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(room.load_limits.pools[0].open[0].load(SeqCst), 0);
    assert_eq!(
        count_warns(&third).len(),
        1,
        "recovery must reset the latch so a new panic episode warns once: {third}"
    );
}

#[test]
fn a_later_unbound_running_window_panic_in_restate_closes_earlier_finite_in_flight_limit() {
    let banded = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 80,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let cases = [
        (COUNT_ONLY, 1, 1, over_bit(0, 0), over_bit(1, 0)),
        (
            banded,
            1,
            2,
            over_bit(0, 0) | over_bit(0, 1),
            over_bit(1, 0) | over_bit(1, 1),
        ),
        (
            measure::sizing(COUNT_ONLY),
            2,
            1,
            over_bit(0, 0),
            over_bit(1, 0),
        ),
    ];
    for (hold, panic_call, levels, rule0_bits, rule1_bits) in cases {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        let mut without = Vec::new();
        room.admitted
            .uses(|limit| without.push(limit.without_window));
        assert_eq!(
            without,
            [0, 1],
            "rule 1 must be unbound without a running window"
        );
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));

        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == panic_call {
                panic_any("unbound running-window rule panics after finite rule");
            }
        });
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));

        assert_eq!(calls.load(SeqCst), panic_call + 1);
        assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_eq!(
            word & rule0_bits,
            rule0_bits,
            "earlier finite candidate.in_flight rule must close when later unbound rule panics"
        );
        assert_eq!(
            word & rule1_bits,
            0,
            "unbound running-window rule keeps no overload mark"
        );
        assert!(room.overloaded(0));
        assert!((0..levels).all(|level| !room.load_limits.open_at(level)));

        assert!(room.pick(1, 0, Part::default()));
        room.admitted.unbook(Key::Seed(1), FIRST);
        room.admitted.uses(|_| {});
        assert_eq!(
            calls.load(SeqCst),
            panic_call + 1,
            "latched panic skips worker.load() until the next restate"
        );
        assert!(room.overloaded(0));
        assert!((0..levels).all(|level| !room.load_limits.open_at(level)));

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(!room.overloaded(0));
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));
    }
}

#[test]
fn a_later_unbound_running_window_panic_keeps_banded_limit_closed_without_waking_waiters() {
    let cases = [(80, true, 1), (50, false, 4)];
    for (limit_percent, drop_both, panic_call) in cases {
        let entry = BandTerms {
            bands: (-100, -11),
            limit_percent,
            ..BandTerms::default()
        };
        let hold = Hold {
            entries: BandEntries::of([entry]),
            ..COUNT_ONLY
        };
        let worker = without_runtime_state(ready_worker("http://worker-0:8000", MODEL));
        let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
        let (room, start) = room_with(
            hold,
            vec![live(0, 2.0), unbound_running_window(1)],
            workers,
            &[(0, 0)],
        );
        let member = room
            .admitted
            .member_of(&room.load_limits, 0, (room.ids[0], 0))
            .expect("a load limit counts the worker");
        let g1 = Placed::from(Arc::clone(&worker)).guard(None);
        let g2 = Placed::from(Arc::clone(&worker)).guard(None);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        let both = over_bit(0, 0) | over_bit(0, 1);
        assert_eq!(member.load.over.load(SeqCst) & both, both);
        assert!(!room.load_limits.open_at(0) && !room.load_limits.open_at(1));
        drop(g1);
        let kept = if drop_both {
            drop(g2);
            None
        } else {
            Some(g2)
        };
        assert_eq!(
            member.load.over.load(SeqCst) & both,
            both,
            "unobservable worker stays marked overloaded until restate"
        );
        room.load_limits.waits(true);

        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == panic_call {
                panic_any("later unbound rule panics while earlier rule clears");
            }
        });
        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let (woke, _) =
            room.admitted
                .restated_of_added(&target, &room.clock, start + Duration::from_secs(2));
        assert_eq!(calls.load(SeqCst), panic_call + 1);
        assert!(!woke, "panicking restate must not spuriously wake waiters");
        let word = member.load.over.load(SeqCst);
        assert_eq!(word & both, both, "all band levels of rule 0 stay closed");
        assert_eq!(word & (over_bit(1, 0) | over_bit(1, 1)), 0);
        room.load_limits.waits(false);
        assert!(!room.load_limits.open_at(0) && !room.load_limits.open_at(1));

        drop(kept);
        room.load_limits.waits(true);
        armed.store(false, SeqCst);
        let (reopened, _) =
            room.admitted
                .restated_of_added(&target, &room.clock, start + Duration::from_secs(3));
        assert!(reopened, "healthy restate reopens and wakes waiters");
        assert_eq!(member.load.over.load(SeqCst), 0);
        room.load_limits.waits(false);
        assert!(room.load_limits.open_at(0) && room.load_limits.open_at(1));
    }
}

#[test]
fn a_later_unbound_running_window_panic_on_sized_pool_does_not_wake_waiters() {
    let (room, member, start) = single(
        measure::sizing(COUNT_ONLY),
        vec![live(0, 10.0), unbound_running_window(1)],
        0,
    );
    let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    drop(guard);
    room.load_limits.waits(true);

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n >= 2 {
            panic_any("later unbound rule panics on sized pool");
        }
    });
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let (woke, _) =
        room.admitted
            .restated_of_added(&target, &room.clock, start + Duration::from_secs(2));
    assert!(
        !woke,
        "sized pool must not wake waiters when a later unbound rule panics"
    );
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    room.load_limits.waits(true);
    let (woke_again, _) =
        room.admitted
            .restated_of_added(&target, &room.clock, start + Duration::from_secs(3));
    assert!(
        !woke_again,
        "persistent panic on sized pool must not wake waiters"
    );
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());
    drop(_hook);

    let settings = SentSettings {
        report_delay_ms: Some(0),
        ..SentSettings::default()
    };
    let tally = Arc::new(DispatchCredit::new(settings));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    let (room, member, start) = single(
        measure::sizing(COUNT_ONLY),
        vec![tokens, live(1, 10.0), unbound_running_window(2)],
        0,
    );
    let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
    let part = Part {
        tokens: 4,
        uncached: 0,
        output: 0,
    };
    assert!(room.pick(1, 0, part));
    let dispatch_at = start + Duration::from_secs(1);
    let lease = Lease {
        issued_micros: room.clock.micros(dispatch_at),
        tokens: 4,
        ..Lease::default()
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    room.admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (part, None));
    room.admitted.swept(&room.clock, dispatch_at);
    drop(guard);
    room.load_limits.waits(true);

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n >= 2 {
            panic_any("later unbound rule panics on takes-ends sized pool");
        }
    });
    let (woke, _) =
        room.admitted
            .restated_of_added(&target, &room.clock, dispatch_at + Duration::from_secs(1));
    assert!(
        !woke,
        "takes-ends sized pool must not wake waiters when only panic-forced mark triggers revalidation"
    );
    assert_ne!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
    assert_eq!(
        member.load.over.load(SeqCst) & (over_bit(0, 0) | over_bit(2, 0)),
        0
    );
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    room.load_limits.waits(true);
    let (woke_again, _) =
        room.admitted
            .restated_of_added(&target, &room.clock, dispatch_at + Duration::from_secs(2));
    assert!(
        !woke_again,
        "persistent panic on takes-ends sized pool must not wake waiters"
    );
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    room.load_limits.waits(true);
    armed.store(false, SeqCst);
    let (reopened, _) =
        room.admitted
            .restated_of_added(&target, &room.clock, dispatch_at + Duration::from_secs(3));
    assert!(
        reopened,
        "healthy restate on takes-ends sized pool reopens and wakes waiters"
    );
    assert_eq!(member.load.over.load(SeqCst), 0);
    room.load_limits.waits(false);
    assert!(room.load_limits.open());
}

#[test]
fn a_later_unbound_running_window_panic_in_deferred_recheck_closes_earlier_finite_in_flight_limit()
{
    for (hold, panic_call) in [
        (COUNT_ONLY, 3),
        (measure::sizing(COUNT_ONLY), 2),
        (measure::sizing(COUNT_ONLY), 4),
    ] {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        room.load_limits.waits(true);

        let mut guard = Some(guard);
        look::on_the_look_step(move || {
            if let Some(guard) = guard.take() {
                thread::spawn(move || drop(guard))
                    .join()
                    .expect("drop guard on concurrent thread");
            }
        });
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == panic_call {
                panic_any("unbound running-window rule panics in deferred recheck");
            }
        });
        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let (woke, _) =
            room.admitted
                .restated_of_added(&target, &room.clock, start + Duration::from_secs(2));
        assert_eq!(calls.load(SeqCst), panic_call + 1);
        assert!(!woke, "deferred-recheck panic must not wake waiters");
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_ne!(
            word & over_bit(0, 0),
            0,
            "earlier finite candidate.in_flight rule must close when deferred recheck panics"
        );
        assert_eq!(word & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        room.load_limits.waits(true);
        armed.store(false, SeqCst);
        let (reopened, _) =
            room.admitted
                .restated_of_added(&target, &room.clock, start + Duration::from_secs(3));
        assert!(
            reopened,
            "healthy restate after deferred-recheck panic reopens and wakes waiters"
        );
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        room.load_limits.waits(false);
        assert!(room.load_limits.open());
    }
}

#[test]
fn deferred_recheck_panic_on_unbound_running_window_wakes_new_and_reactivated_fifo_member() {
    for (reactivate, with_finite) in [(false, false), (true, false), (false, true)] {
        let rules = if with_finite {
            vec![live(0, 10.0), unbound_running_window(1)]
        } else {
            vec![unbound_running_window(0)]
        };
        let panic_call = if with_finite { 3 } else { 1 };
        let mut admitted = Admitted::new(1);
        admitted.admit("batch", (i32::MIN, -1), rules, COUNT_ONLY, [0]);
        let limits = admitted.load_limits(0, MODEL).expect("admission on");
        let clock = DecisionClock::new();
        let start = Instant::now();
        let worker = ready_worker("http://unbound-fifo-recheck:8000", MODEL);
        let id = worker_id(&*worker);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);

        let parked = reactivate.then(|| {
            let pub1 = Arc::new(());
            admitted.staffed_published(
                &limits,
                0,
                (&list, Some(&pub1), &[id], None, 0),
                None,
                &clock,
                start,
            );
            let since = admitted.member_of(&limits, 0, (id, 0)).expect("staffed");
            drop(pub1);
            admitted.swept(&clock, start + Duration::from_secs(1));
            assert_eq!(since.memberships((id, 0)), 0);
            since
        });

        limits.waits(true);
        let mut guard = Some(Placed::from(Arc::clone(&worker)).guard(None));
        look::on_the_look_step(move || drop(guard.take()));
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            if calls_cb.fetch_add(1, SeqCst) == panic_call {
                panic_any("unbound running-window rule panics in deferred recheck");
            }
        });
        let pub2 = Arc::new(());
        let woke = admitted.staffed_published(
            &limits,
            0,
            (&list, Some(&pub2), &[id], None, 0),
            None,
            &clock,
            start + Duration::from_secs(2),
        );
        assert_eq!(calls.load(SeqCst), panic_call + 1);
        let member = admitted.member_of(&limits, 0, (id, 0)).expect("member");
        if let Some(prev) = parked {
            assert!(
                Arc::ptr_eq(&member, &prev),
                "rejoin must reactivate parked Since"
            );
        }
        assert!(member.load.load_panicked.load(SeqCst));
        if with_finite {
            assert!(
                !woke,
                "finite candidate.in_flight rule closed room; must not spuriously wake waiters"
            );
            assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        } else {
            assert!(
                woke,
                "unbound RunningWindow member still has FIFO room and must wake waiters \
                 (reactivate={reactivate})"
            );
            assert_eq!(member.load.over.load(SeqCst), 0);
        }
        limits.waits(false);
    }
}

#[test]
fn a_post_restate_recheck_clear_beside_a_panic_forced_mark_owes_no_wake() {
    for panics in [false, true] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        let (room, member, start) = single(
            COUNT_ONLY,
            vec![requests, live(1, 10.0), unbound_running_window(2)],
            0,
        );
        let room: &'static Room = Box::leak(Box::new(room));
        assert!(room.pick(1, 0, Part::default()));
        assert_eq!(member.load.over.load(SeqCst), over_bit(0, 0));
        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();

        // The restate judges rule 0 over, then its first live read releases the pick and leaves
        // the rejudge to the restate. The recheck's second live read, the unbound rule's, panics.
        let released_in_turn = Arc::new(AtomicU8::new(0));
        let after_turn = Arc::new(AtomicUsize::new(0));
        let (released_cb, after_cb, member_cb) = (
            Arc::clone(&released_in_turn),
            Arc::clone(&after_turn),
            Arc::clone(&member),
        );
        let _hook = on_worker_load(move |_| {
            let in_turn = member_cb.load.restating.load(SeqCst) & 1 != 0;
            if released_cb.load(SeqCst) == 0 {
                released_cb.store(1 + u8::from(in_turn), SeqCst);
                room.admitted.unbook(Key::Seed(1), FIRST);
            } else if !in_turn && after_cb.fetch_add(1, SeqCst) == 1 && panics {
                panic_any("the later unbound rule's read panics in the recheck");
            }
        });
        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let (woke, _) =
            room.admitted
                .restated_of_added(&target, &room.clock, start + Duration::from_secs(1));
        drop(_hook);
        assert_eq!(
            released_in_turn.load(SeqCst),
            2,
            "the release must run inside the restate's turn"
        );
        let free = room.load_limits.pools[0].free[0].load(SeqCst);
        if panics {
            assert!(member.load.load_panicked.load(SeqCst));
            assert_eq!(member.load.over.load(SeqCst), over_bit(1, 0));
            assert_eq!(free, 0);
            assert!(
                !woke,
                "a recheck clear beside a panic-forced mark restores no room and owes no wake"
            );
        } else {
            assert_eq!(member.load.over.load(SeqCst), 0);
            assert_eq!(free, 1);
            assert!(woke, "a recheck clear that restores room wakes waiters");
        }
        room.load_limits.waits(false);
    }
}

#[test]
fn a_later_unbound_running_window_panic_closes_earlier_request_in_flight_room() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    for (deferred, panic_call) in [(false, 2), (true, 2), (true, 4)] {
        let mut request_rule = live(0, 1000.0);
        request_rule.terms.in_flight = 100.0;
        request_rule.request_terms = super::super::RequestTerms {
            prompt: 1.0,
            output: 0.0,
        };
        let mut sent_request_rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1000.0, None);
        sent_request_rule.index = 2;
        sent_request_rule.request_terms = super::super::RequestTerms {
            prompt: 1.0,
            output: 0.0,
        };
        let (room, member, start) = single(
            measure::sizing(COUNT_ONLY),
            vec![request_rule, unbound_running_window(1), sent_request_rule],
            0,
        );
        let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        if deferred {
            let mut guard = Some(guard);
            look::on_the_look_step(move || {
                if let Some(guard) = guard.take() {
                    thread::spawn(move || drop(guard))
                        .join()
                        .expect("drop guard on concurrent thread");
                }
            });
        } else {
            drop(guard);
        }
        room.load_limits.waits(true);
        room.admitted.owes.0.store(false, SeqCst);
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == panic_call {
                panic_any("later unbound rule panics after request in_flight rule");
            }
        });
        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let (woke, _) =
            room.admitted
                .restated_of_added(&target, &room.clock, start + Duration::from_secs(2));
        assert_eq!(calls.load(SeqCst), panic_call + 1);
        assert!(
            !woke && !room.admitted.owes.0.load(SeqCst),
            "request-room rule must not spuriously wake waiters when a later unbound rule panics"
        );
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
        assert_eq!(
            room.admitted
                .verdicts(&room.load_limits, None)
                .for_request(1, 0)
                .overloaded(Role::Single, (room.ids[0], 0)),
            Some(true),
            "request room must close when a later unbound rule panics"
        );
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        room.load_limits.waits(true);
        armed.store(false, SeqCst);
        let (reopened, _) =
            room.admitted
                .restated_of_added(&target, &room.clock, start + Duration::from_secs(3));
        assert!(
            reopened,
            "healthy restate reopens request room and wakes waiters"
        );
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert_eq!(
            room.admitted
                .verdicts(&room.load_limits, None)
                .for_request(100, 0)
                .overloaded(Role::Single, (room.ids[0], 0)),
            Some(false),
            "recovered request room must accept fitting requests"
        );
        room.load_limits.waits(false);
        assert!(room.load_limits.open());
    }
}

#[test]
fn guard_drop_panic_retry_at_finite_limit_keeps_member_closed_without_owing_wake() {
    let (room, member, start) = single(
        measure::sizing(COUNT_ONLY),
        vec![live(0, 1.0), unbound_running_window(1)],
        0,
    );
    let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert!(!room.load_limits.open());

    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n == 1 {
            panic_any("unbound running-window rule panics on guard drop");
        }
    });
    drop(guard);

    assert_eq!(calls.load(SeqCst), 2);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert!(
        !room.admitted.takes_owed(),
        "panic retry keeping finite limit closed must not owe a sized-ticket wake"
    );
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());
}

#[test]
fn publish_request_room_second_read_panic_closes_over_and_blocks_next_arrival() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    let mut request_rule = live(0, 1000.0);
    request_rule.terms.in_flight = 100.0;
    request_rule.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let (room, member, start) = single(measure::sizing(COUNT_ONLY), vec![request_rule], 0);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());

    room.load_limits.waits(true);
    room.admitted.owes.0.store(false, SeqCst);
    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n == 1 {
            panic_any("second read inside publish_request_room panics");
        }
    });
    assert!(room.pick(1, 0, Part::default()));

    assert_eq!(calls.load(SeqCst), 2);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "newly latched panic in publish_request_room must mark over"
    );
    assert!(room.overloaded(0));
    assert!(!room.admitted.owes.0.load(SeqCst) && !room.admitted.takes_owed());
    room.load_limits.waits(false);
    assert!(
        !room.load_limits.open(),
        "newly latched panic in publish_request_room must close latch before next arrival"
    );
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(1, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(true)
    );

    room.admitted.unbook(Key::Seed(1), FIRST);
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(100, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false)
    );
}

#[test]
fn publish_request_room_second_rule_panic_closes_earlier_room_and_over_without_owing_wake() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    let mut rule0 = live(0, 1000.0);
    rule0.terms.in_flight = 100.0;
    rule0.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut rule1 = live(1, 1000.0);
    rule1.terms.in_flight = 100.0;
    rule1.request_terms = super::super::RequestTerms {
        prompt: 0.0,
        output: 1.0,
    };
    let worker = without_runtime_state(ready_worker("http://worker-0:8000", MODEL));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let (room, start) = room_with(
        measure::sizing(COUNT_ONLY),
        vec![rule0, rule1],
        workers,
        &[(0, 0)],
    );
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("a load limit counts the worker");

    let g1 = Placed::from(Arc::clone(&worker)).guard(None);
    let g2 = Placed::from(Arc::clone(&worker)).guard(None);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(member.load.stated[0].room(0) < 850.0);
    assert!(room.load_limits.open());
    drop((g1, g2));

    room.load_limits.waits(true);
    room.admitted.owes.0.store(false, SeqCst);
    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n == 2 {
            panic_any("second request rule inside publish_request_room panics");
        }
    });
    assert!(room.pick(1, 0, Part::default()));

    assert_eq!(calls.load(SeqCst), 3);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
    assert_eq!(member.load.stated[1].room(0), f64::NEG_INFINITY);
    assert!(
        !room.admitted.owes.0.load(SeqCst) && !room.admitted.takes_owed(),
        "second-rule panic in publish_request_room must not owe a wake from rule 0's raised room"
    );
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_ne!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
    assert!(room.overloaded(0));
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    room.admitted.unbook(Key::Seed(1), FIRST);
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(100, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false)
    );
}

fn double_counted_request_room() -> (Arc<Room>, Arc<Since>, Instant, [WorkerLoadGuard; 2]) {
    use crate::engine::{records::WorkerVerdict, view::Role};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut rule = load_limit(
        &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 10.0)],
        1000.0,
        Some(&tally),
    );
    rule.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let (room, member, start) = single(measure::sizing(COUNT_ONLY), vec![rule], 0);
    let room = Arc::new(room);
    room.load_limits.waits(true);
    let tok = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let lease_of = |tokens, at| Lease {
        issued_micros: room.clock.micros(at),
        tokens,
        ..Lease::default()
    };

    assert!(room.pick(10, 0, tok(100)));
    let (g0, _, _) = room.admitted.pair_primary_guard(
        Some(Key::Seed(10)),
        Some((room.ids[0], 0)),
        false,
        || Placed::from(Arc::clone(&room.workers[0])).guard(None),
    );
    let l0 = lease_of(100, start + Duration::from_millis(1));
    tally.dispatched(&l0, &target, Side::Single, 0, || true);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(10)),
        FIRST,
        (room.ids[0], 0),
        (tok(100), None),
    ));

    assert!(room.pick(1, 0, tok(300)));
    let (g1, _, _) =
        room.admitted
            .pair_primary_guard(Some(Key::Seed(1)), Some((room.ids[0], 0)), false, || {
                Placed::from(Arc::clone(&room.workers[0])).guard(None)
            });
    let l1 = lease_of(300, start + Duration::from_millis(2));
    tally.dispatched(&l1, &target, Side::Single, 0, || true);
    assert!(room.pick(2, 0, tok(0)));
    assert!(member.load.stated[0].room(0) < 300.0);
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(300, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(true),
        "double-counted room ~270 rejects 300-token prompt before conversion"
    );
    let _ = room.admitted.takes_owed();
    (room, member, start, [g0, g1])
}

#[test]
fn publish_request_room_panic_during_restate_preserves_leave_to_restate_handoff_and_wakes_waiters()
{
    use crate::engine::{records::WorkerVerdict, view::Role};

    let (room, member, start, _guards) = double_counted_request_room();
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let tok300 = Part {
        tokens: 300,
        uncached: 0,
        output: 0,
    };

    let (start_restate_tx, start_restate_rx) = mpsc::channel();
    let (in_turn_tx, in_turn_rx) = mpsc::channel();
    let (release_restate_tx, release_restate_rx) = mpsc::channel();
    let (restate_done_tx, restate_done_rx) = mpsc::channel();
    let release_tx = Arc::new(Mutex::new(Some(release_restate_tx)));
    let restate_woke = Arc::new(AtomicBool::new(false));
    let rejudge_observed = Arc::new(AtomicBool::new(false));

    let wait = Duration::from_secs(2);
    let room_b = Arc::clone(&room);
    let member_b = Arc::clone(&member);
    let restate_woke_b = Arc::clone(&restate_woke);
    let rejudge_observed_b = Arc::clone(&rejudge_observed);
    let restate_thread = thread::spawn(move || {
        start_restate_rx.recv_timeout(wait).expect("start restate");
        let member_step = Arc::clone(&member_b);
        let rejudge_step = Arc::clone(&rejudge_observed_b);
        look::at_the_look(move || {
            in_turn_tx.send(()).expect("signal odd restating turn");
            release_restate_rx
                .recv_timeout(wait)
                .expect("release restate");
            rejudge_step.store(member_step.load.rejudge.load(SeqCst), SeqCst);
        });
        let (woke, _) = room_b.admitted.restated_of_added(
            &target,
            &room_b.clock,
            start + Duration::from_secs(1),
        );
        restate_woke_b.store(woke, SeqCst);
        let _ = restate_done_tx.send(());
    });

    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let start_tx = RefCell::new(Some(start_restate_tx));
    let in_turn_rx = RefCell::new(Some(in_turn_rx));
    let done_rx = RefCell::new(Some(restate_done_rx));
    let release_tx_cb = Arc::clone(&release_tx);
    let hook = on_worker_load(move |_| {
        if armed_cb.swap(false, SeqCst) {
            start_tx
                .borrow_mut()
                .take()
                .expect("start_tx")
                .send(())
                .expect("wake restate thread");
            in_turn_rx
                .borrow_mut()
                .take()
                .expect("in_turn_rx")
                .recv_timeout(wait)
                .expect("wait for odd restating turn");
            let release_step = Arc::clone(&release_tx_cb);
            let done_rx = done_rx.borrow_mut().take().expect("done_rx");
            super::at_the_room_step(move || {
                if let Some(tx) = release_step.lock().take() {
                    let _ = tx.send(());
                }
                done_rx
                    .recv_timeout(wait)
                    .expect("wait for restate completion");
            });
            panic_any("publish_request_room panics while restate is in turn");
        }
    });

    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (tok300, None),));
    drop(hook);
    super::at_the_room_step(|| {});
    super::run_the_room_step();
    if let Some(tx) = release_tx.lock().take() {
        let _ = tx.send(());
    }
    restate_thread.join().expect("restate thread completes");

    assert!(
        restate_woke.load(SeqCst) || room.admitted.takes_owed(),
        "concurrent restate recovering from equal-size conversion panic must wake sized waiters"
    );
    assert!(
        rejudge_observed.load(SeqCst),
        "publish_request_room must hand off through leave_to_restate before unlocking room_lock"
    );
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(member.load.stated[0].room(0) > 500.0);
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(300, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false)
    );
}

#[test]
fn publish_request_room_panic_recovery_before_stabilize_wakes_waiters_from_raised_room() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    let (room, member, start, _guards) = double_counted_request_room();
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let tok300 = Part {
        tokens: 300,
        uncached: 0,
        output: 0,
    };

    let restate_woke = Arc::new(AtomicBool::new(false));
    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let room_cb = Arc::clone(&room);
    let restate_woke_cb = Arc::clone(&restate_woke);
    let _hook = on_worker_load(move |_| {
        if armed_cb.swap(false, SeqCst) {
            let room_step = Arc::clone(&room_cb);
            let woke_step = Arc::clone(&restate_woke_cb);
            super::at_the_room_step(move || {
                let (woke, _) = room_step.admitted.restated_of_added(
                    &target,
                    &room_step.clock,
                    start + Duration::from_secs(1),
                );
                woke_step.store(woke, SeqCst);
            });
            panic_any("publish_request_room panics before restate recovers");
        }
    });

    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (tok300, None),));

    assert!(
        restate_woke.load(SeqCst) || room.admitted.takes_owed(),
        "restate recovering between room_lock unlock and stabilize must wake sized waiters when room rises"
    );
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(member.load.stated[0].room(0) > 500.0);
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(300, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false)
    );
}

#[test]
fn healthy_restate_keeping_hysteresis_overload_mark_does_not_wake_sized_waiters() {
    let settings = SentSettings {
        report_delay_ms: Some(0),
        ..SentSettings::default()
    };
    let tally = Arc::new(DispatchCredit::new(settings));
    let mut request_rule = live(0, 10.0);
    request_rule.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    tokens.index = 1;
    let (room, member, start) = single(measure::sizing(COUNT_ONLY), vec![request_rule, tokens], 0);
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    for seed in 1..=6 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    let (_, faults) =
        room.admitted
            .restated_of_added(&target, &room.clock, start + Duration::from_secs(1));
    assert_eq!(faults, 0);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(member.load.stated[0].room(0) > 3.0);

    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();

    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if armed_cb.load(SeqCst) {
            panic_any("standalone publish_request_room panic at six in flight");
        }
    });
    room.admitted.ended_on((room.ids[0], 0));
    assert!(member.load.load_panicked.load(SeqCst));
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
    assert!(!room.admitted.takes_owed());

    armed.store(false, SeqCst);
    let (reopened, faults) =
        room.admitted
            .restated_of_added(&target, &room.clock, start + Duration::from_secs(2));
    assert_eq!(faults, 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "six of ten stays closed above reopen mark of five"
    );
    assert!(member.load.stated[0].room(0) > 3.0);
    assert!(
        !reopened,
        "healthy restate keeping hysteresis overload mark must not wake sized waiters"
    );
    assert!(!room.admitted.takes_owed());

    room.admitted.unbook(Key::Seed(6), FIRST);
    assert_eq!(
        member.load.over.load(SeqCst),
        0,
        "five of ten reaches reopen mark"
    );
    assert!(room.admitted.takes_owed());
    room.load_limits.waits(false);
    assert!(room.load_limits.open());
}

#[test]
fn ended_on_publish_request_room_panic_closes_member_without_owing_wake() {
    let settings = SentSettings {
        report_delay_ms: Some(0),
        ..SentSettings::default()
    };
    let tally = Arc::new(DispatchCredit::new(settings));
    let mut request_rule = live(0, 1000.0);
    request_rule.terms.in_flight = 100.0;
    request_rule.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    tokens.index = 1;
    let (room, member, start) = single(measure::sizing(COUNT_ONLY), vec![request_rule, tokens], 0);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());

    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n == 0 {
            panic_any("ended_on publish_request_room panics on call 0");
        }
    });
    room.admitted.ended_on((room.ids[0], 0));

    assert_eq!(calls.load(SeqCst), 1);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "ended_on panic must close finite candidate.in_flight rule"
    );
    assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
    assert!(
        !room.admitted.takes_owed(),
        "ended_on must not owe a sized-ticket wake after publish_request_room latches panic on a finite rule"
    );
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());

    let mut req_tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    req_tokens.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let (non_finite, nf_member, _) = single(
        measure::sizing(COUNT_ONLY),
        vec![req_tokens, unbound_running_window(1)],
        0,
    );
    non_finite.load_limits.waits(true);
    let _ = non_finite.admitted.takes_owed();
    nf_member.load.load_panicked.store(true, SeqCst);
    non_finite.admitted.ended_on((non_finite.ids[0], 0));
    assert_eq!(nf_member.load.over.load(SeqCst), 0);
    assert!(
        non_finite.admitted.takes_owed(),
        "member without finite candidate.in_flight rule still wakes on ended_on when load_panicked is latched"
    );
}

#[test]
fn unbooking_request_in_flight_load_panic_recovers_on_drop_without_deadlocking_room_lock() {
    use std::sync::mpsc;

    use crate::engine::{records::WorkerVerdict, view::Role};

    struct RecoverOnDrop {
        room: &'static Room,
        at: Instant,
        armed: Arc<AtomicBool>,
    }
    impl Drop for RecoverOnDrop {
        fn drop(&mut self) {
            self.armed.store(false, SeqCst);
            self.room.admitted.swept(&self.room.clock, self.at);
        }
    }

    let room: &'static Room = Box::leak(Box::new(room_holding(
        COUNT_ONLY,
        |_| {
            let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
            rule.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            vec![rule]
        },
        1,
    )));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert!(room.pick(1, 0, Part::default()));

    let armed = Arc::new(AtomicBool::new(true));
    let drop_recover = Arc::new(AtomicBool::new(true));
    let (done_tx, done_rx) = mpsc::channel();
    let armed_bg = Arc::clone(&armed);
    let drop_bg = Arc::clone(&drop_recover);
    thread::spawn(move || {
        let armed_cb = Arc::clone(&armed_bg);
        let drop_cb = Arc::clone(&drop_bg);
        let _hook = on_worker_load(move |_| {
            if !armed_cb.load(SeqCst) {
                return;
            }
            if drop_cb.swap(false, SeqCst) {
                panic_any(RecoverOnDrop {
                    room,
                    at: start + Duration::from_secs(1),
                    armed: Arc::clone(&armed_cb),
                });
            }
            panic_any("second episode panic");
        });
        let first_log = logged(|| {
            room.admitted.unbook(Key::Seed(1), FIRST);
        });
        let _ = done_tx.send(first_log);
    });

    let first_log = done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("unbooking with RecoverOnDrop payload must not deadlock on room_lock");
    assert_eq!(
        first_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked"))
            .count(),
        1
    );
    assert!(!room.overloaded(0), "sweep during payload drop recovered");
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(100, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false),
        "recovered request room must accept fitting request"
    );
    armed.store(true, SeqCst);
    let armed_cb = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if armed_cb.load(SeqCst) {
            panic_any("second episode panic");
        }
    });
    let second_log = logged(|| {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
    });
    assert_eq!(
        second_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked"))
            .count(),
        1,
        "next failure episode still warns after recovery during payload drop: {second_log}"
    );
}

#[test]
fn thread_teardown_dropping_worker_load_guard_with_request_in_flight_rule_does_not_abort() {
    use std::cell::RefCell;

    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::engine::{records::WorkerVerdict, view::Role};

    let room = room_holding(
        COUNT_ONLY,
        |_| {
            let mut rule = load_limit(&[(CostTerm::InFlight, 100.0)], 1000.0, None);
            rule.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            vec![rule]
        },
        1,
    );
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert!(
        room.workers[0].runtime_state().is_some(),
        "test requires an observable worker whose guard drop invokes rejudged"
    );

    thread::scope(|s| {
        let room_ref = &room;
        s.spawn(move || {
            thread_local! {
                static HOST_GUARD: RefCell<Option<WorkerLoadGuard>> = const { RefCell::new(None) };
            }
            // Register HOST_GUARD's TLS destructor before acquiring the guard (whose increment
            // runs `judged` -> `publish_request_room`) so LIFO TLS teardown drops HOST_GUARD after
            // any TLS slot initialized during increment.
            HOST_GUARD.with(|slot| assert!(slot.borrow().is_none()));
            let guard = WorkerLoadGuard::with_key(Arc::clone(&room_ref.workers[0]), None);
            assert_eq!(
                room_ref
                    .admitted
                    .verdicts(&room_ref.load_limits, None)
                    .for_request(950, 0)
                    .overloaded(Role::Single, (room_ref.ids[0], 0)),
                Some(true),
                "increment must publish reduced room 900 before thread teardown"
            );
            HOST_GUARD.with(|slot| *slot.borrow_mut() = Some(guard));
        })
        .join()
        .expect("thread exit dropping WorkerLoadGuard must not panic or abort");
    });

    assert_eq!(room.workers[0].load(), 0);
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(950, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false),
        "published request room must reopen to 1000 after thread-exit guard drop"
    );
}

#[test]
fn dirty_slot_retry_panic_on_unbound_running_window_marks_finite_in_flight_full() {
    let finite = live(0, 10.0);
    let unbound = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..live(1, 10.0)
    };
    let (room, member, start) = single(measure::sizing(COUNT_ONLY), vec![finite, unbound], 0);
    assert!(room.pick(1, 0, Part::default()));
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(!room.overloaded(0));
    assert_eq!(sizing_tests::dirty_slots(&room.load_limits, 0), vec![0]);

    let limits = Arc::clone(&room.load_limits);
    let member_look = Arc::clone(&member);
    let member_load = Arc::clone(&member);
    let saw_odd_lookup = Arc::new(AtomicBool::new(false));
    let odd_fit = Arc::new(AtomicBool::new(false));
    let rejudge_requested = Arc::new(AtomicBool::new(false));
    let retry_reads = Arc::new(AtomicUsize::new(0));
    let saw_look = Arc::clone(&saw_odd_lookup);
    let fit_look = Arc::clone(&odd_fit);
    let rejudge_look = Arc::clone(&rejudge_requested);
    look::at_the_look(move || {
        fit_look.store(limits.fits(Part::default(), FIRST), SeqCst);
        rejudge_look.store(member_look.load.rejudge.load(SeqCst), SeqCst);
        saw_look.store(true, SeqCst);
    });

    let saw_cb = Arc::clone(&saw_odd_lookup);
    let reads_cb = Arc::clone(&retry_reads);
    let _hook = on_worker_load(move |_| {
        if saw_cb.load(SeqCst)
            && member_load.load.restating.load(SeqCst) & 1 == 0
            && reads_cb.fetch_add(1, SeqCst) == 1
        {
            panic_any("dirty-slot retry running-window panic");
        }
    });

    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(
        saw_odd_lookup.load(SeqCst),
        "look hook must run during restate"
    );
    assert!(
        !odd_fit.load(SeqCst),
        "odd-turn fit defers until post-restate"
    );
    assert!(
        rejudge_requested.load(SeqCst),
        "odd-turn lookup must request dirty-slot retry"
    );
    assert_eq!(
        retry_reads.load(SeqCst),
        2,
        "finite rule must succeed and unbound rule panic during dirty-slot retry"
    );
    assert!(
        member.load.load_panicked.load(SeqCst),
        "retry panic must latch load_panicked"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "finite candidate.in_flight rule must be marked overloaded after dirty-slot retry panic"
    );
    assert!(
        room.overloaded(0),
        "worker must not remain available after dirty-slot retry panic"
    );
    assert!(!room.load_limits.open());
    assert!(!room.load_limits.fits(Part::default(), FIRST));
    assert!(
        sizing_tests::dirty_slots(&room.load_limits, 0).is_empty(),
        "post-rejudge refresh_slot must clear dirty slot"
    );

    saw_odd_lookup.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert!(!member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
    assert!(room.load_limits.fits(Part::default(), FIRST));
}

#[test]
fn unsized_retry_panic_on_unbound_running_window_marks_finite_in_flight_full() {
    let finite = live(0, 10.0);
    let unbound = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..live(1, 10.0)
    };
    let (room, member, start) = single(COUNT_ONLY, vec![finite, unbound], 0);
    assert!(!room.overloaded(0));
    assert!(room.load_limits.open());

    let member_look = Arc::clone(&member);
    let member_load = Arc::clone(&member);
    let saw_look = Arc::new(AtomicBool::new(false));
    let retry_reads = Arc::new(AtomicUsize::new(0));
    let saw_hook = Arc::clone(&saw_look);
    look::at_the_look(move || {
        member_look.load.rejudge.store(true, SeqCst);
        saw_hook.store(true, SeqCst);
    });

    let saw_cb = Arc::clone(&saw_look);
    let reads_cb = Arc::clone(&retry_reads);
    let _hook = on_worker_load(move |_| {
        if saw_cb.load(SeqCst)
            && member_load.load.restating.load(SeqCst) & 1 == 0
            && reads_cb.fetch_add(1, SeqCst) == 1
        {
            panic_any("unsized retry running-window panic");
        }
    });

    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert!(saw_look.load(SeqCst), "look hook must run during restate");
    assert_eq!(
        retry_reads.load(SeqCst),
        2,
        "finite rule must succeed and unbound rule panic during post-turn retry"
    );
    assert!(
        member.load.load_panicked.load(SeqCst),
        "retry panic must latch load_panicked"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "finite candidate.in_flight rule must be marked overloaded after unsized retry panic"
    );
    assert!(
        room.overloaded(0),
        "worker must not remain available after unsized retry panic"
    );
    assert!(!room.load_limits.open());

    saw_look.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert!(!member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!room.overloaded(0));
    assert!(room.load_limits.open());
}

#[test]
fn deferred_observer_drain_isolates_wake_panic_for_remaining_readiness_events() {
    use smg_worker::worker::WorkerStatus;

    let w0 = ready_worker("http://drain-isolate-w0:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let ids = vec![worker_id(&*w0)];
    let woke_b = Arc::new(AtomicUsize::new(0));
    let woke_b_cb = Arc::clone(&woke_b);

    let mut admitted_a = Admitted::new(1);
    admitted_a.admit(
        "alpha",
        (i32::MIN, -1),
        vec![live(0, 10.0)],
        COUNT_ONLY,
        [0],
    );
    admitted_a.share_in_flight_wake(1, Arc::new(|| panic_any("deferred wake panic")));

    let mut admitted_b = Admitted::new(1);
    admitted_b.admit("beta", (i32::MIN, -1), vec![live(0, 10.0)], COUNT_ONLY, [0]);
    admitted_b.share_in_flight_wake(
        2,
        Arc::new(move || {
            woke_b_cb.fetch_add(1, SeqCst);
        }),
    );

    let limits_a = admitted_a.load_limits(0, MODEL).expect("alpha");
    let limits_b = admitted_b.load_limits(0, MODEL).expect("beta");
    let clock = DecisionClock::new();
    let start = Instant::now();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(start);
    let loads = LoadSnapshot::from_loads_for_test(once((w0.url().to_owned(), report)).collect());
    let list = (&workers, &*ids, None);
    admitted_a.staffed(&limits_a, 0, list, Some(&loads), &clock, start);
    admitted_b.staffed(&limits_b, 0, list, Some(&loads), &clock, start);

    // Move w0 to Draining so both memberships close free/open.
    w0.set_status(WorkerStatus::Draining);
    assert_eq!(limits_a.pools[0].open[0].load(SeqCst), 0);
    assert_eq!(limits_b.pools[0].open[0].load(SeqCst), 0);

    // Defer both memberships' Ready observers; alpha's wake panics, beta must still update.
    let deferred_panic = catch_unwind(AssertUnwindSafe(|| {
        let _defer = super::super::defer_in_flight_observers();
        w0.set_status(WorkerStatus::Ready);
    }));
    assert_eq!(
        deferred_panic
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("deferred wake panic"),
        "deferred drain must resume the first wake panic"
    );
    assert_eq!(limits_a.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(limits_a.pools[0].open[0].load(SeqCst), 1);
    assert_eq!(
        limits_b.pools[0].free[0].load(SeqCst),
        1,
        "beta must still recover free when alpha's deferred wake panics"
    );
    assert_eq!(
        limits_b.pools[0].open[0].load(SeqCst),
        1,
        "beta must still recover open when alpha's deferred wake panics"
    );
    assert_eq!(
        woke_b.load(SeqCst),
        1,
        "beta's wake must still run when alpha's deferred wake panics"
    );

    // Same recovery during a uses_told callback must preserve WorkerRuntime panic isolation.
    w0.set_status(WorkerStatus::Draining);
    woke_b.store(0, SeqCst);
    assert_eq!(limits_b.pools[0].open[0].load(SeqCst), 0);
    let scrape_panic = catch_unwind(AssertUnwindSafe(|| {
        admitted_a.uses_told(|_, _| {
            w0.set_status(WorkerStatus::Ready);
        });
    }));
    assert_eq!(
        scrape_panic
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("deferred wake panic"),
        "scrape callback readiness transition must resume the first wake panic"
    );
    assert_eq!(limits_b.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(limits_b.pools[0].open[0].load(SeqCst), 1);
    assert_eq!(woke_b.load(SeqCst), 1);
}

#[test]
fn follow_hosts_request_in_flight_load_panic_drops_after_locks_and_allows_reentrant_sweep() {
    use std::num::NonZeroU32;

    use serde_json::json;

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            decision_engine::DecisionEngine,
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            PlaceRequest, Prompt,
        },
        stages::registry::StageRegistry,
    };

    struct RecoverOnDrop {
        engine: &'static InProcess,
        at: Instant,
        armed: Arc<AtomicBool>,
        saw_kept_locked: Arc<AtomicBool>,
        saw_turning_locked: Arc<AtomicBool>,
        reentered: Arc<AtomicUsize>,
    }
    impl Drop for RecoverOnDrop {
        fn drop(&mut self) {
            self.armed.store(false, SeqCst);
            let (kept_locked, turning_locked) = self.engine.with_spec(|spec| {
                let admitted = spec.engine().admitted().expect("admitted");
                (admitted.kept.is_locked(), admitted.turning.is_locked())
            });
            self.saw_kept_locked.store(kept_locked, SeqCst);
            self.saw_turning_locked.store(turning_locked, SeqCst);
            self.engine
                .set_hosts(NonZeroU32::new(3).expect("three hosts"));
            self.engine.sweep(self.at);
            self.reentered.fetch_add(1, SeqCst);
        }
    }

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": {
            "batch": {
                "share": "auto",
                "load_limits": {
                    "single": [{
                        "limit": 1000,
                        "metrics": [
                            { "name": "candidate.in_flight", "multiplier": 100 },
                            { "name": "request.prompt_tokens" }
                        ]
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid policy spec");
    let catalog = StageRegistry::builtin()
        .stating_hosts()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("auto-share spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let start = Instant::now();
    engine.set_hosts(NonZeroU32::new(1).expect("one host"));
    engine.sweep(start);
    assert!(!engine.awaits_hosts());

    let w: Arc<dyn Worker> = ready_worker("http://w0:8000", MODEL);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w)]);
    let members = PublishedList::new(workers);
    let tokens_100 = vec![1_u32; 100];
    let mut prime = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    prime.prompt = Prompt {
        tokens: Some(&tokens_100),
        ..Prompt::NONE
    };
    let placed = engine.place(&prime).expect("prime staffs worker");
    drop(placed);

    let armed = Arc::new(AtomicBool::new(true));
    let drop_recover = Arc::new(AtomicBool::new(true));
    let saw_kept_locked = Arc::new(AtomicBool::new(false));
    let saw_turning_locked = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = mpsc::channel();
    let armed_bg = Arc::clone(&armed);
    let drop_bg = Arc::clone(&drop_recover);
    let kept_bg = Arc::clone(&saw_kept_locked);
    let turning_bg = Arc::clone(&saw_turning_locked);
    let reentered_bg = Arc::clone(&reentered);
    let at = start + Duration::from_secs(1);
    thread::spawn(move || {
        let armed_cb = Arc::clone(&armed_bg);
        let drop_cb = Arc::clone(&drop_bg);
        let _hook = on_worker_load(move |_| {
            if !armed_cb.load(SeqCst) {
                return;
            }
            if drop_cb.swap(false, SeqCst) {
                panic_any(RecoverOnDrop {
                    engine,
                    at,
                    armed: Arc::clone(&armed_cb),
                    saw_kept_locked: Arc::clone(&kept_bg),
                    saw_turning_locked: Arc::clone(&turning_bg),
                    reentered: Arc::clone(&reentered_bg),
                });
            }
            panic_any("follow_hosts load panic");
        });
        let first_log = logged(|| {
            engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
            engine.sweep(at);
        });
        let _ = done_tx.send(first_log);
    });

    let first_log = done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("follow_hosts with RecoverOnDrop payload must not deadlock on kept or turning");
    assert_eq!(
        first_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked"))
            .count(),
        1
    );
    assert!(
        !saw_kept_locked.load(SeqCst),
        "turn must unlock kept before dropping panic payload"
    );
    assert!(
        !saw_turning_locked.load(SeqCst),
        "turn must unlock turning before dropping panic payload"
    );
    assert_eq!(
        reentered.load(SeqCst),
        1,
        "RecoverOnDrop must re-enter sweep cleanly after follow_hosts"
    );
    assert_eq!(
        engine.with_spec(|spec| spec.engine().admitted().expect("admitted").hosts()),
        3,
        "re-entrant follow_hosts inside payload drop must apply host count change"
    );

    let mut check = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    check.prompt = Prompt {
        tokens: Some(&tokens_100),
        ..Prompt::NONE
    };
    engine
        .place(&check)
        .expect("recovered worker must accept fitting request after re-entrant sweep");

    armed.store(true, SeqCst);
    let armed_cb = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if armed_cb.load(SeqCst) {
            panic_any("second follow_hosts episode panic");
        }
    });
    let second_log = logged(|| {
        engine.set_hosts(NonZeroU32::new(4).expect("four hosts"));
        engine.sweep(start + Duration::from_secs(2));
    });
    assert_eq!(
        second_log
            .lines()
            .filter(|l| l.contains("a worker's load read panicked"))
            .count(),
        1,
        "next failure episode still warns after recovery during payload drop: {second_log}"
    );
}

#[test]
fn pair_unbook_releases_decode_when_prefill_deferred_wake_panics() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, test_support::no_health_check, worker::WorkerStatus,
    };

    use crate::engine::{
        framework::admission::{RequestTerms, DECODES, NOT_READY},
        records::WorkerVerdict,
        view::Role,
        Pair,
    };

    let retired: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://pair-unbook-prefill:8000")
            .health_config(no_health_check())
            .build(),
    );
    retired.set_status(WorkerStatus::Ready);
    let prefill: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://pair-unbook-prefill:8000")
            .health_config(no_health_check())
            .build(),
    );
    assert!(prefill.inherit_shared_state_from(&*retired));
    retired.abort_background_tasks();
    let decode = ready_worker("http://pair-unbook-decode:8000", MODEL);

    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);
    let prefill_ids = [worker_id(&*prefill)];
    let decode_ids = [worker_id(&*decode)];

    let mut pair_admitted = Admitted::new(1);
    let tally_p = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_d = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut rule_p = LoadLimitRule {
        role: "prefill",
        index: 0,
        pool: 0,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally_p))
    };
    rule_p.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let rule_d = LoadLimitRule {
        role: "decode",
        index: 0,
        pool: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally_d))
    };
    pair_admitted.admit(
        "pair",
        (i32::MIN, -1),
        vec![rule_p, rule_d],
        COUNT_ONLY,
        [0],
    );

    let mut other_admitted = Admitted::new(1);
    other_admitted.admit(
        "other",
        (i32::MIN, -1),
        vec![live(0, 10.0)],
        COUNT_ONLY,
        [0],
    );
    let pair_limits = pair_admitted.load_limits(0, MODEL).expect("pair");
    let decode_seen_in_wake = Arc::new((AtomicI32::new(-1), AtomicI32::new(-1)));
    let decode_seen_cb = Arc::clone(&decode_seen_in_wake);
    let pair_limits_cb = Arc::clone(&pair_limits);
    other_admitted.share_in_flight_wake(
        1,
        Arc::new(move || {
            decode_seen_cb
                .0
                .store(pair_limits_cb.pools[1].free[0].load(SeqCst), SeqCst);
            decode_seen_cb
                .1
                .store(pair_limits_cb.pools[1].open[0].load(SeqCst), SeqCst);
            panic_any("pair unbook deferred wake panic");
        }),
    );

    let other_limits = other_admitted.load_limits(0, MODEL).expect("other");
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(t0);
    let loads = LoadSnapshot::from_loads_for_test(
        [
            (prefill.url().to_owned(), report.clone()),
            (decode.url().to_owned(), report),
        ]
        .into_iter()
        .collect(),
    );
    pair_admitted.staffed(
        &pair_limits,
        0,
        (&prefill_list, &prefill_ids, None),
        Some(&loads),
        &clock,
        t0,
    );
    pair_admitted.staffed(
        &pair_limits,
        1,
        (&decode_list, &decode_ids, None),
        Some(&loads),
        &clock,
        t0,
    );
    other_admitted.staffed(
        &other_limits,
        0,
        (&prefill_list, &prefill_ids, None),
        Some(&loads),
        &clock,
        t0,
    );

    let prefill_member = pair_admitted
        .member_of(&pair_limits, 0, (prefill_ids[0], 0))
        .expect("prefill member");
    let decode_member = pair_admitted
        .member_of(&pair_limits, 1, (decode_ids[0], 0))
        .expect("decode member");
    let other_member = other_admitted
        .member_of(&other_limits, 0, (prefill_ids[0], 0))
        .expect("other member");
    assert!(prefill_member.load_limits.reads_request());

    // Mark only `other_admitted`'s membership NOT_READY so a Ready republish reopens it.
    {
        let _panic_once = on_readiness_check(|_| panic_any("mark other room not ready"));
        let _ = other_member.readiness_changed();
    }
    assert_ne!(other_member.load.over.load(SeqCst) & NOT_READY, 0);
    assert_eq!(other_limits.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(other_limits.pools[0].open[0].load(SeqCst), 0);
    assert_eq!(prefill_member.load.over.load(SeqCst) & NOT_READY, 0);

    let target = Target {
        id: prefill_ids[0],
        dp_rank: 0,
        pair: Some(Pair {
            decode_id: decode_ids[0],
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let part = Part {
        tokens: 100,
        uncached: 100,
        output: 0,
    };
    assert!(pair_admitted.record(Key::Lease(42), &pair_limits, part, FIRST | DECODES, &target,));
    assert_eq!(prefill_member.load.on.read().1, 100);
    assert_eq!(decode_member.load.on.read().1, 100);
    assert_eq!(pair_limits.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(pair_limits.pools[1].free[0].load(SeqCst), 0);
    assert_eq!(pair_limits.pools[1].open[0].load(SeqCst), 0);

    // Republish a stale state from the retired worker during prefill's readiness check so
    // `prefill.routing_state()` synchronously queues `other_admitted`'s panicking wake under
    // `stabilize_with`'s observer deferral.
    let fired = Arc::new(AtomicBool::new(false));
    let retired_cb = Arc::clone(&retired);
    let fired_cb = Arc::clone(&fired);
    let _hook = on_readiness_check(move |_| {
        if !fired_cb.swap(true, SeqCst) {
            retired_cb.republish_state();
        }
    });

    let result = catch_unwind(AssertUnwindSafe(|| {
        pair_admitted.unbook(Key::Lease(42), FIRST | DECODES);
    }));
    drop(_hook);

    assert!(fired.load(SeqCst), "prefill readiness hook must fire");
    assert_eq!(
        result.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("pair unbook deferred wake panic"),
        "deferred wake panic must propagate after both pools unbook"
    );
    assert_eq!(
        (
            decode_seen_in_wake.0.load(SeqCst),
            decode_seen_in_wake.1.load(SeqCst),
        ),
        (1, 1),
        "decode pool free and open must already be 1 before deferred observers run"
    );
    assert_eq!(
        other_limits.pools[0].free[0].load(SeqCst),
        1,
        "other room must reopen during deferred observer drain"
    );
    assert_eq!(
        prefill_member.load.on.read(),
        (0, 0, 0),
        "prefill unsent tally must be released"
    );
    assert_eq!(
        decode_member.load.on.read(),
        (0, 0, 0),
        "decode unsent tally must not leak when prefill's deferred wake panics"
    );
    assert_eq!(
        pair_limits.pools[0].free[0].load(SeqCst),
        1,
        "prefill pool must reopen"
    );
    assert_eq!(
        pair_limits.pools[1].free[0].load(SeqCst),
        1,
        "decode pool must reopen after unbooking"
    );
    assert_eq!(
        pair_limits.pools[1].open[0].load(SeqCst),
        1,
        "decode pool open count must recover after unbooking"
    );
    assert_eq!(
        pair_admitted
            .verdicts(&pair_limits, None)
            .overloaded(Role::Decode, (decode_ids[0], 0)),
        Some(false),
        "decode worker must not remain overloaded"
    );

    pair_admitted.swept(&clock, t0 + Duration::from_secs(1));
    assert_eq!(
        decode_member.load.on.read(),
        (0, 0, 0),
        "decode unsent tally must stay clear across restates"
    );
    assert_eq!(pair_limits.pools[1].free[0].load(SeqCst), 1);
    assert_eq!(pair_limits.pools[1].open[0].load(SeqCst), 1);
}

#[test]
fn sent_booked_releases_unsent_in_flight_when_deferred_wake_panics() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, test_support::no_health_check, worker::WorkerStatus,
    };

    use crate::engine::framework::admission::{RequestTerms, NOT_READY};

    let retired: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://sent-booked-worker:8000")
            .health_config(no_health_check())
            .build(),
    );
    retired.set_status(WorkerStatus::Ready);
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://sent-booked-worker:8000")
            .health_config(no_health_check())
            .build(),
    );
    assert!(worker.inherit_shared_state_from(&*retired));
    retired.abort_background_tasks();

    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let ids = [worker_id(&*worker)];

    let mut admitted = Admitted::new(1);
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut rule_tokens = LoadLimitRule {
        index: 0,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    rule_tokens.request_terms = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    admitted.admit(
        "dispatch",
        (i32::MIN, -1),
        vec![rule_tokens, live(1, 10.0)],
        COUNT_ONLY,
        [0],
    );

    let limits = admitted.load_limits(0, MODEL).expect("dispatch limits");
    let clock = DecisionClock::new();
    let t0 = Instant::now();
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.sampled_at = Some(t0);
    let loads = LoadSnapshot::from_loads_for_test(
        [(worker.url().to_owned(), report)].into_iter().collect(),
    );
    admitted.staffed(&limits, 0, (&list, &ids, None), Some(&loads), &clock, t0);

    let member = admitted
        .member_of(&limits, 0, (ids[0], 0))
        .expect("dispatch member");
    assert!(member.load_limits.reads_request());
    assert!(member.load.live_worker.is_some());
    assert_eq!(member.load.in_flight(), 0);

    let mut other_admitted = Admitted::new(1);
    other_admitted.admit(
        "other",
        (i32::MIN, -1),
        vec![live(0, 10.0)],
        COUNT_ONLY,
        [0],
    );
    let in_flight_seen_in_wake = Arc::new(AtomicI64::new(-1));
    let seen_cb = Arc::clone(&in_flight_seen_in_wake);
    let member_cb = Arc::clone(&member);
    other_admitted.share_in_flight_wake(
        1,
        Arc::new(move || {
            seen_cb.store(member_cb.load.in_flight(), SeqCst);
            panic_any("sent_booked deferred wake panic");
        }),
    );
    let other_limits = other_admitted.load_limits(0, MODEL).expect("other limits");
    other_admitted.staffed(
        &other_limits,
        0,
        (&list, &ids, None),
        Some(&loads),
        &clock,
        t0,
    );
    let other_member = other_admitted
        .member_of(&other_limits, 0, (ids[0], 0))
        .expect("other member");
    {
        let _panic_once = on_readiness_check(|_| panic_any("mark other room not ready"));
        let _ = other_member.readiness_changed();
    }
    assert_ne!(other_member.load.over.load(SeqCst) & NOT_READY, 0);
    assert_eq!(member.load.over.load(SeqCst) & NOT_READY, 0);

    let target = Target {
        id: ids[0],
        dp_rank: 0,
        ..Target::default()
    };
    let booked_part = Part {
        tokens: 100,
        uncached: 100,
        output: 0,
    };
    assert!(admitted.record(Key::Seed(1), &limits, booked_part, FIRST, &target));
    assert_eq!(member.load.in_flight(), 1);
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 0);

    let fired = Arc::new(AtomicBool::new(false));
    let retired_cb = Arc::clone(&retired);
    let fired_cb = Arc::clone(&fired);
    let _hook = on_readiness_check(move |_| {
        if !fired_cb.swap(true, SeqCst) {
            retired_cb.republish_state();
        }
    });

    let sent_part = Part {
        tokens: 10,
        uncached: 10,
        output: 0,
    };
    let lease = Lease {
        issued_micros: clock.micros(t0),
        tokens: 10,
        ..Lease::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    let result = catch_unwind(AssertUnwindSafe(|| {
        admitted.sent_booked((0, Key::Seed(1)), FIRST, (ids[0], 0), (sent_part, None))
    }));
    drop(_hook);

    assert!(fired.load(SeqCst), "dispatch readiness hook must fire");
    assert_eq!(
        result.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("sent_booked deferred wake panic"),
        "deferred wake panic must propagate after unsent in-flight release"
    );
    assert_eq!(
        in_flight_seen_in_wake.load(SeqCst),
        0,
        "unsent in-flight decrement must complete before deferred observers drain"
    );
    assert_eq!(
        member.load.in_flight(),
        0,
        "candidate.in_flight must return to its pre-booking value without leaking"
    );
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(limits.pools[0].open[0].load(SeqCst), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn follow_hosts_falling_share_defers_readiness_wake_past_kept_unlock() {
    use std::{num::NonZeroU32, sync::atomic::AtomicU32};

    use serde_json::json;
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, test_support::no_health_check, worker::WorkerStatus,
    };

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            decision_engine::DecisionEngine,
            framework::admission::{at_the_unobservable_recheck, NOT_READY},
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            PlaceRequest, Prompt, Turn, Unplaced,
        },
        stages::registry::StageRegistry,
    };

    const AUTO_MODEL: &str = "m_auto";
    const QUEUED_MODEL: &str = "m_queued";

    let retired: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://turn-auto:8000")
            .health_config(no_health_check())
            .build(),
    );
    retired.set_status(WorkerStatus::Ready);
    let w_auto: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://turn-auto:8000")
            .health_config(no_health_check())
            .build(),
    );
    assert!(w_auto.inherit_shared_state_from(&*retired));
    retired.abort_background_tasks();
    let w_unobs = without_runtime_state(ready_worker("http://turn-unobs:8000", QUEUED_MODEL));
    assert!(w_unobs.runtime_state().is_none());

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "auto": {
                "share": "auto",
                "load_limits": {
                    "single": [
                        {
                            "limit": 2,
                            "metrics": [{ "name": "sent.requests" }]
                        },
                        {
                            "limit": 1000,
                            "metrics": [
                                { "name": "candidate.in_flight", "multiplier": 100 },
                                { "name": "request.prompt_tokens" }
                            ]
                        }
                    ]
                }
            },
            "queued": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 60_000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": AUTO_MODEL }, "profile": "default", "admission": "auto" },
            { "match": { "model": QUEUED_MODEL }, "profile": "default", "admission": "queued" }
        ]
    }))
    .expect("valid policy spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .stating_hosts()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let start = Instant::now();
    engine.set_hosts(NonZeroU32::new(2).expect("two hosts"));
    engine.sweep(start);
    assert!(!engine.awaits_hosts());

    let auto_list = PublishedList::new(Arc::from([Arc::clone(&w_auto)]));
    let queued_list = PublishedList::new(Arc::from([Arc::clone(&w_auto), Arc::clone(&w_unobs)]));
    let tokens_100 = vec![1_u32; 100];

    let mut auto_req = PlaceRequest::of(AUTO_MODEL, WorkerLists::Single(auto_list.lent()));
    auto_req.prompt = Prompt {
        tokens: Some(&tokens_100),
        ..Prompt::NONE
    };
    let mut placed_auto = engine
        .place(&auto_req)
        .expect("one send at share 1/2 marks sent.requests overloaded");
    placed_auto.sent(Side::Single);

    let mut queued_req = PlaceRequest::of(QUEUED_MODEL, WorkerLists::Single(queued_list.lent()));
    queued_req.priority = -100;
    drop(engine.place(&queued_req).expect("prime queued room"));

    let busy_unobs = Placed::from(Arc::clone(&w_unobs)).guard(None);
    let w_auto_id = worker_id(&*w_auto);
    let (auto_member, queued_limits, queued_member) = engine.with_spec(|spec| {
        let admitted = spec.engine().admitted().expect("admitted");
        let idx = |name: &str| {
            admitted
                .admissions
                .iter()
                .position(|of| &*of.name == name)
                .expect("admission index")
        };
        let auto_limits = admitted
            .load_limits(idx("auto"), AUTO_MODEL)
            .expect("auto limits");
        let queued_limits = admitted
            .load_limits(idx("queued"), QUEUED_MODEL)
            .expect("queued limits");
        let auto_member = admitted
            .member_of(&auto_limits, 0, (w_auto_id, 0))
            .expect("auto member");
        let queued_member = admitted
            .member_of(&queued_limits, 0, (w_auto_id, 0))
            .expect("queued member");
        (auto_member, queued_limits, queued_member)
    });
    assert!(auto_member.load_limits.reads_request());
    assert_ne!(
        auto_member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "sent.requests must start overloaded at two hosts"
    );
    assert_eq!(auto_member.load.over.load(SeqCst) & NOT_READY, 0);
    assert!(queued_limits.needs_unobservable_recheck());

    // Mark only `queued`'s membership NOT_READY so a stale-state republish reopens it.
    {
        let _panic_once = on_readiness_check(|_| panic_any("mark queued worker not ready"));
        let _ = queued_member.readiness_changed();
    }
    assert_ne!(queued_member.load.over.load(SeqCst) & NOT_READY, 0);

    let Err(Unplaced::Held(ticket)) = engine.place(&queued_req) else {
        panic!("queued request must hold while w_auto is NOT_READY and w_unobs is full");
    };

    let restating_before = auto_member.load.restating.load(SeqCst);
    let republished = Arc::new(AtomicBool::new(false));
    let recheck_hits = Arc::new(AtomicUsize::new(0));
    let recheck_kept_locked = Arc::new(AtomicBool::new(true));
    let recheck_turning_locked = Arc::new(AtomicBool::new(true));
    let recheck_hosts = Arc::new(AtomicU32::new(0));
    let recheck_restating = Arc::new(AtomicU32::new(u32::MAX));
    let (done_tx, done_rx) = mpsc::channel();

    let republished_bg = Arc::clone(&republished);
    let recheck_hits_bg = Arc::clone(&recheck_hits);
    let recheck_kept_bg = Arc::clone(&recheck_kept_locked);
    let recheck_turning_bg = Arc::clone(&recheck_turning_locked);
    let recheck_hosts_bg = Arc::clone(&recheck_hosts);
    let recheck_restating_bg = Arc::clone(&recheck_restating);
    let auto_member_bg = Arc::clone(&auto_member);
    let w_auto_url = w_auto.url().to_owned();
    let at = start + Duration::from_secs(1);
    let rt = tokio::runtime::Handle::current();

    let handle = thread::spawn(move || {
        let _entered = rt.enter();
        at_the_unobservable_recheck(move |kept_locked| {
            recheck_hits_bg.fetch_add(1, SeqCst);
            recheck_kept_bg.store(kept_locked, SeqCst);
            recheck_restating_bg.store(auto_member_bg.load.restating.load(SeqCst), SeqCst);
            let (turning_locked, hosts) = engine.with_spec(|spec| {
                let admitted = spec.engine().admitted().expect("admitted");
                (admitted.turning.is_locked(), admitted.hosts())
            });
            recheck_turning_bg.store(turning_locked, SeqCst);
            recheck_hosts_bg.store(hosts, SeqCst);
        });
        let panic_once = Arc::new(AtomicBool::new(true));
        let load_url = w_auto_url.clone();
        let _load_hook = on_worker_load(move |worker| {
            if worker.url() == load_url && panic_once.swap(false, SeqCst) {
                panic_any("turn publish_request_room load panic");
            }
        });
        let ready_url = w_auto_url;
        let _ready_hook = on_readiness_check(move |worker| {
            if worker.url() == ready_url && !republished_bg.swap(true, SeqCst) {
                retired.republish_state();
            }
        });
        let log = logged(|| {
            engine.set_hosts(NonZeroU32::new(1).expect("one host"));
            engine.sweep(at);
        });
        let _ = done_tx.send(log);
    });

    let log = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("falling Admitted::turn must defer readiness wakes past kept unlock");
    handle.join().expect("turn probe thread");

    assert!(
        republished.load(SeqCst),
        "stale-state readiness hook must fire"
    );
    assert_eq!(
        recheck_hits.load(SeqCst),
        1,
        "deferred readiness wake must refresh the queued unobservable room"
    );
    assert!(
        !recheck_kept_locked.load(SeqCst),
        "kept must be unlocked before deferred readiness wake refreshes unobservable room"
    );
    assert!(
        !recheck_turning_locked.load(SeqCst),
        "turning must be unlocked before deferred readiness wake runs"
    );
    assert_eq!(
        recheck_hosts.load(SeqCst),
        1,
        "updated host count must be visible when deferred readiness wake runs"
    );
    assert_eq!(
        recheck_restating.load(SeqCst),
        restating_before,
        "unobservable refresh must run during Admitted::turn drain before sweep restates"
    );
    assert_eq!(
        log.lines()
            .filter(|l| l.contains("a worker's load read panicked"))
            .count(),
        1
    );
    assert_eq!(
        auto_member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "falling host share must clear sent.requests overload mark"
    );
    assert_eq!(
        queued_member.load.over.load(SeqCst) & NOT_READY,
        0,
        "queued membership must reopen on deferred readiness drain"
    );
    assert_eq!(
        engine.turn(ticket).await,
        Turn::Now,
        "queued ticket must wake after Admitted::turn drains deferred observers"
    );
    drop((placed_auto, busy_unobs));
}

#[tokio::test(flavor = "current_thread")]
async fn reactivated_worker_after_failed_initial_readiness_read_does_not_open_on_ready_event() {
    use std::sync::atomic::AtomicU8;

    use serde_json::json;
    use smg_worker::{
        load::state::one_rank_load,
        test_support::{panicking_reads, PANIC_ROUTING_STATE},
        worker::WorkerStatus,
    };

    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        engine::{
            decision_engine::DecisionEngine,
            framework::admission::NOT_READY,
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            PlaceRequest, Ticket, Turn, Unplaced,
        },
        stages::registry::StageRegistry,
    };

    fn req_for(list: &PublishedList, ticket: Option<Ticket>) -> PlaceRequest<'_> {
        PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        }
    }

    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.bindings[0].overload = Some(
        serde_json::from_value(json!({ "enabled": true, "shed_when_all_vetoed": false }))
            .expect("overload"),
    );
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{
                "limit": 4,
                "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
            }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 5 },
            "queues": [{ "priority": -1, "size": 16, "timeout_ms": 60_000 }],
        },
    }))
    .expect("admission");
    doc.admissions.insert("batch".to_owned(), admission);
    doc.bindings[0].admission = Some("batch".to_owned());

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validated spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(
        ready_worker("http://reactivate-full-w0:8000", MODEL),
        Arc::clone(&mask),
    );
    let w1 = ready_worker("http://reactivate-full-w1:8000", MODEL);
    let w0_id = worker_id(&*w0);
    let snapshot = |rows: &[(&Arc<dyn Worker>, i32)], at: Instant| {
        let entries = rows
            .iter()
            .map(|(w, running)| {
                let mut load = one_rank_load(0, 0.0, 0.0);
                load.loads[0].num_running_reqs = *running;
                load.sampled_at = Some(at);
                (w.url().to_owned(), load)
            })
            .collect();
        LoadSnapshot::from_loads_for_test(entries)
    };

    let start = Instant::now();
    engine.admitted_loads(&snapshot(&[(&w0, 3), (&w1, 4)], start), start);
    let w0_slice: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let list_w0 = PublishedList::new(Arc::clone(&w0_slice));
    let list_w1 = PublishedList::new(Arc::from([Arc::clone(&w1)]));

    let p0 = engine
        .place(&req_for(&list_w0, None))
        .expect("w0 accepts 4th pick at 3/4")
        .kept();
    let (limits, since_w0) = engine.with_spec(|spec| {
        let admitted = spec.engine().admitted().expect("admitted");
        let limits = admitted.load_limits(0, MODEL).expect("model limits");
        let since = admitted
            .member_of(&limits, 0, (w0_id, 0))
            .expect("w0 staffed");
        (limits, since)
    });
    assert!(since_w0.load.restating.load(SeqCst) > 0);

    let t1 = start + Duration::from_millis(50);
    engine.admitted_loads(&snapshot(&[(&w0, 4), (&w1, 4)], t1), t1);
    let Err(Unplaced::Held(ticket)) = engine.place(&req_for(&list_w1, None)) else {
        panic!("must hold while w1 is full");
    };
    let t2 = start + Duration::from_millis(100);
    engine.admitted_loads(&snapshot(&[(&w0, 4), (&w1, 3)], t2), t2);
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    // Park w0's Since (w0_slice and p0/since_w0 keep list and Since alive across list expiry).
    drop(list_w0);
    drop(list_w1);
    let t3 = start + Duration::from_secs(1);
    engine.sweep(t3);
    assert_eq!(since_w0.memberships((w0_id, 0)), 0);
    assert_eq!(limits.pools[0].open[0].load(SeqCst), 0);
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 0);

    // Store a full report for w0, then reactivate it while the initial readiness read fails.
    let t4 = t3 + Duration::from_millis(50);
    engine.admitted_loads(&snapshot(&[(&w0, 4)], t4), t4);
    let list_w0_rejoined = PublishedList::new(Arc::clone(&w0_slice));
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let Err(Unplaced::Held(arrival)) = engine.place(&req_for(&list_w0_rejoined, None)) else {
        panic!("reactivated worker with failed initial readiness read must not admit arrival");
    };
    drop(engine.turn(arrival));
    mask.store(0, SeqCst);

    let reactivated = engine.with_spec(|spec| {
        let admitted = spec.engine().admitted().expect("admitted");
        admitted
            .member_of(&limits, 0, (w0_id, 0))
            .expect("w0 reactivated")
    });
    assert!(
        Arc::ptr_eq(&reactivated, &since_w0),
        "rejoining the same slice must reactivate the parked Since"
    );
    assert!(
        reactivated.load.restating.load(SeqCst) > 0,
        "reactivated Since keeps its nonzero restating counter"
    );
    assert_eq!(limits.pools[0].open[0].load(SeqCst), 0);
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 0);

    // A Ready event before any restate verdict for this activation must not open capacity.
    w0.set_status(WorkerStatus::Draining);
    w0.set_status(WorkerStatus::Ready);
    assert_eq!(
        limits.pools[0].open[0].load(SeqCst),
        0,
        "Ready event before initial restate verdict must not add reactivated worker to open"
    );
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 0);
    assert_ne!(
        reactivated.load.over.load(SeqCst) & NOT_READY,
        0,
        "NOT_READY must remain set until a successful restate runs"
    );

    let Err(Unplaced::Held(again)) = engine.place(&req_for(&list_w0_rejoined, Some(ticket))) else {
        panic!("returning ticket must not admit onto full reactivated worker before restate");
    };
    assert_eq!(again.id, ticket.id);

    // Once a successful restate evaluates the full report, the worker stays closed until load drops.
    let t5 = t4 + Duration::from_millis(50);
    engine.admitted_loads(&snapshot(&[(&w0, 4)], t5), t5);
    assert_eq!(limits.pools[0].open[0].load(SeqCst), 0);
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 0);
    assert_ne!(reactivated.load.over.load(SeqCst) & over_bit(0, 0), 0);

    drop(p0);
    let t6 = t5 + Duration::from_millis(50);
    engine.admitted_loads(&snapshot(&[(&w0, 3)], t6), t6);
    assert_eq!(limits.pools[0].open[0].load(SeqCst), 1);
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(engine.turn(again).await, Turn::Now);
    let placed = engine
        .place(&req_for(&list_w0_rejoined, Some(again)))
        .expect("returning ticket admits once load drops below limit");
    drop(placed);

    // After the initial verdict, Ready recovery works normally without another restate.
    w0.set_status(WorkerStatus::Draining);
    assert_eq!(limits.pools[0].open[0].load(SeqCst), 0);
    w0.set_status(WorkerStatus::Ready);
    assert_eq!(limits.pools[0].open[0].load(SeqCst), 1);
    assert_eq!(limits.pools[0].free[0].load(SeqCst), 1);
}

#[test]
fn staffed_into_pools_preserves_join_panic_when_deferred_observer_wake_panics() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::{
        identity::builder::BasicWorkerBuilder,
        test_support::{no_health_check, panicking_reads_with, PANIC_METADATA},
        worker::{WorkerSpec, WorkerStatus, WorkerType},
    };

    use crate::engine::framework::admission::{DeferredDrops, NOT_READY};

    let prefill_spec = || WorkerSpec {
        worker_type: WorkerType::Prefill,
        ..WorkerSpec::new("grpc://staff-join-panic-prefill:9000".to_owned())
    };
    let retired: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::from_spec(prefill_spec())
            .health_config(no_health_check())
            .build(),
    );
    retired.set_status(WorkerStatus::Ready);
    let prefill: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::from_spec(prefill_spec())
            .health_config(no_health_check())
            .build(),
    );
    assert!(prefill.inherit_shared_state_from(&*retired));
    retired.abort_background_tasks();
    let prefill_id = worker_id(&*prefill);
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefill)]);

    let clock = DecisionClock::new();
    let start = Instant::now();

    let wake_ran = Arc::new(AtomicBool::new(false));
    let wake_ran_cb = Arc::clone(&wake_ran);
    let mut other = Admitted::new(1);
    other.admit(
        "other",
        (i32::MIN, -1),
        vec![live(0, 10.0)],
        COUNT_ONLY,
        [0],
    );
    other.share_in_flight_wake(
        1,
        Arc::new(move || {
            wake_ran_cb.store(true, SeqCst);
            panic_any("deferred observer wake panic");
        }),
    );
    let other_limits = other.load_limits(0, MODEL).expect("other limits");
    let other_pub = Arc::new(());
    other.staffed_published(
        &other_limits,
        0,
        (&prefill_list, Some(&other_pub), &[prefill_id], None, 0),
        None,
        &clock,
        start,
    );
    let other_member = other
        .member_of(&other_limits, 0, (prefill_id, 0))
        .expect("other member");
    assert_eq!(other_member.load.over.load(SeqCst) & NOT_READY, 0);

    // Mark `other` NOT_READY while leaving STALE_BIT set on `prefill` so `worker_ready` inside
    // `staffed_into_pools`'s restate republishes readiness and queues `other`'s panicking wake.
    {
        let _mark = on_readiness_check(|_| panic_any("mark other not ready"));
        retired.republish_state();
    }
    assert_ne!(other_member.load.over.load(SeqCst) & NOT_READY, 0);

    let drop_count = Arc::new(AtomicUsize::new(0));
    let dropped_while_unwinding = Arc::new(AtomicBool::new(false));
    let drop_count_cb = Arc::clone(&drop_count);
    let unwind_cb = Arc::clone(&dropped_while_unwinding);
    let decode = panicking_reads_with(
        ready_worker("http://staff-join-panic-decode:8000", MODEL),
        Arc::new(AtomicU8::new(PANIC_METADATA)),
        Arc::new(move || {
            drop_count_cb.fetch_add(1, SeqCst);
            if thread::panicking() {
                unwind_cb.store(true, SeqCst);
            }
        }),
    );
    let decode_id = worker_id(&*decode);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decode)]);

    let mut decode_rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None);
    decode_rule.pool = 1;
    decode_rule.role = "decode";
    decode_rule.index = 1;
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (i32::MIN, -1),
        vec![
            load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None),
            decode_rule,
        ],
        COUNT_ONLY,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("pair limits");
    let p_pub = Arc::new(());
    let d_pub = Arc::new(());
    let mut deferred = DeferredDrops::default();
    let pools = [
        Some((0, (&prefill_list, Some(&p_pub), &[prefill_id][..], None, 0))),
        Some((1, (&decode_list, Some(&d_pub), &[decode_id][..], None, 0))),
    ];

    let caught = catch_unwind(AssertUnwindSafe(|| {
        admitted.staffed_into_pools(
            &limits,
            &pools,
            None,
            (&clock, start + Duration::from_millis(10)),
            &mut deferred,
            (|_| true, |_| {}),
        )
    }))
    .expect_err("staffed_into_pools must propagate the pool-1 join panic");

    assert!(
        wake_ran.load(SeqCst),
        "deferred observer wake must still drain during unwind"
    );
    assert!(
        !admitted.kept.is_locked(),
        "kept must be unlocked before draining observers or unwinding"
    );
    assert_eq!(
        drop_count.load(SeqCst),
        0,
        "join_panic payload must propagate intact instead of dropping during observer drain"
    );
    assert!(
        !dropped_while_unwinding.load(SeqCst),
        "join_panic payload must never drop while unwinding"
    );
    assert_ne!(
        caught.downcast_ref::<&str>().copied(),
        Some("deferred observer wake panic"),
        "secondary observer wake panic must not replace join_panic"
    );
    drop(caught);
    assert_eq!(
        drop_count.load(SeqCst),
        1,
        "caught panic payload must be the original pool-1 join_panic"
    );
}

#[test]
fn crossed_on_pick_panic_on_later_unbound_rule_closes_earlier_finite_in_flight_limit() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    for (hold, with_request_terms) in [
        (COUNT_ONLY, false),
        (measure::sizing(COUNT_ONLY), false),
        (measure::sizing(COUNT_ONLY), true),
    ] {
        let mut finite = if with_request_terms {
            let mut rule = load_limit(
                &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 100.0)],
                1000.0,
                None,
            );
            rule.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            rule
        } else {
            load_limit(
                &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)],
                10.0,
                None,
            )
        };
        finite.index = 0;
        let (room, member, start) = single(hold, vec![finite, unbound_running_window(1)], 0);
        let guards: Vec<_> = (0..4)
            .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
            .collect();
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(room.load_limits.open());

        room.load_limits.waits(true);
        room.admitted.owes.0.store(false, SeqCst);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == 2 {
                panic_any("later unbound running-window rule panics in crossed on pick");
            }
        });
        assert!(room.pick(1, 0, Part::default()));

        assert_eq!(calls.load(SeqCst), 3);
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_ne!(
            word & over_bit(0, 0),
            0,
            "earlier finite candidate.in_flight rule must close when later unbound rule panics in crossed"
        );
        assert_eq!(word & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.owes.0.load(SeqCst) && !room.admitted.takes_owed());
        if with_request_terms {
            assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
            assert_eq!(
                room.admitted
                    .verdicts(&room.load_limits, None)
                    .for_request(1, 0)
                    .overloaded(Role::Single, (room.ids[0], 0)),
                Some(true)
            );
        }
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        room.admitted.unbook(Key::Seed(1), FIRST);
        drop(guards);
        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
        if with_request_terms {
            assert_eq!(
                room.admitted
                    .verdicts(&room.load_limits, None)
                    .for_request(100, 0)
                    .overloaded(Role::Single, (room.ids[0], 0)),
                Some(false)
            );
        }
    }
}

#[test]
fn crossed_on_send_and_increment_panic_on_later_unbound_rule_closes_earlier_finite_in_flight_limit()
{
    let mut finite = load_limit(
        &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)],
        10.0,
        None,
    );
    finite.index = 0;
    let (room, member, start) = single(COUNT_ONLY, vec![finite, unbound_running_window(1)], 0);
    let guards: Vec<_> = (0..5)
        .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
        .collect();
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n == 2 {
            panic_any("later unbound running-window rule panics in crossed on send");
        }
    });
    room.admitted.sent(room.ids[0], 0, Part::default());

    assert_eq!(calls.load(SeqCst), 3);
    assert!(member.load.load_panicked.load(SeqCst));
    let word = member.load.over.load(SeqCst);
    assert_ne!(word & over_bit(0, 0), 0);
    assert_eq!(word & over_bit(1, 0), 0);
    assert!(room.overloaded(0));
    assert!(!room.load_limits.open());

    drop(guards);
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());
    drop(_hook);

    use crate::engine::{records::WorkerVerdict, view::Role};

    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 80,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
    let mut guards: Vec<_> = (0..8)
        .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
        .collect();
    assert_eq!(member.load.over.load(SeqCst), over_bit(0, 1));
    assert!(room.overloaded(0));
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(false)
    );
    assert!(room.load_limits.open_at(0) && !room.load_limits.open_at(1));

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        let n = calls_cb.fetch_add(1, SeqCst);
        if armed_cb.load(SeqCst) && n == 2 {
            panic_any("later unbound running-window rule panics in crossed on increment");
        }
    });
    guards.push(Placed::from(Arc::clone(&room.workers[0])).guard(None));

    assert_eq!(calls.load(SeqCst), 3);
    assert!(member.load.load_panicked.load(SeqCst));
    let word = member.load.over.load(SeqCst);
    assert_ne!(word & over_bit(0, 0), 0);
    assert_ne!(word & over_bit(0, 1), 0);
    assert_eq!(word & (over_bit(1, 0) | over_bit(1, 1)), 0);
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(true)
    );
    assert!(!room.load_limits.open_at(0) && !room.load_limits.open_at(1));

    drop(guards);
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open_at(0) && room.load_limits.open_at(1));
}

#[test]
fn stabilize_recross_panic_on_later_unbound_rule_keeps_finite_limit_closed() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    for (hold, with_request_terms) in [
        (COUNT_ONLY, false),
        (measure::sizing(COUNT_ONLY), false),
        (measure::sizing(COUNT_ONLY), true),
    ] {
        let mut finite = if with_request_terms {
            let mut rule = load_limit(
                &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 100.0)],
                1000.0,
                None,
            );
            rule.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
            rule
        } else {
            load_limit(
                &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)],
                10.0,
                None,
            )
        };
        finite.index = 0;
        finite.reopen = 100;
        let (room, member, start) = single(hold, vec![finite, unbound_running_window(1)], 0);
        let mut guards: Vec<_> = (0..10)
            .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
            .collect();
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert!(!room.load_limits.open());

        room.load_limits.waits(true);
        room.admitted.owes.0.store(false, SeqCst);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == 4 {
                panic_any("later unbound running-window rule panics in stabilize recross");
            }
        });
        drop(guards.pop());

        assert_eq!(calls.load(SeqCst), 5);
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_ne!(
            word & over_bit(0, 0),
            0,
            "stabilize recross panic must keep earlier finite candidate.in_flight rule closed"
        );
        assert_eq!(word & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        if with_request_terms {
            // The first rejudged_step pass already raised room and owed a sized wake before recross panicked.
            assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
            assert_eq!(
                room.admitted
                    .verdicts(&room.load_limits, None)
                    .for_request(1, 0)
                    .overloaded(Role::Single, (room.ids[0], 0)),
                Some(true)
            );
        } else {
            assert!(
                !room.admitted.takes_owed(),
                "stabilize recross panic must not flush free capacity or owe a wake"
            );
        }
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        drop(guards);
        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
    }
}

#[test]
fn rejudged_step_panic_on_later_unbound_rule_closes_open_finite_in_flight_limit() {
    for hold in [COUNT_ONLY, measure::sizing(COUNT_ONLY)] {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(room.load_limits.open());

        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == 1 {
                panic_any("later unbound running-window rule panics on open decrement rejudge");
            }
        });
        drop(guard);

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
        drop(_hook);

        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        assert!(room.pick(1, 0, Part::default()));
        assert_eq!(member.load.over.load(SeqCst), 0);

        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == 1 {
                panic_any("later unbound running-window rule panics on unpicked rejudge");
            }
        });
        room.admitted.unbook(Key::Seed(1), FIRST);

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
        drop(_hook);

        let mut finite = load_limit(
            &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)],
            10.0,
            None,
        );
        finite.index = 0;
        let (room, member, start) = single(hold, vec![finite, unbound_running_window(1)], 0);
        let booked = Part {
            tokens: 2,
            ..Part::default()
        };
        let sent = Part {
            tokens: 1,
            ..Part::default()
        };
        assert!(room.pick(1, 0, booked));
        assert_eq!(member.load.over.load(SeqCst), 0);

        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            let n = calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) && n == 1 {
                panic_any("later unbound running-window rule panics on moved_by rejudge");
            }
        });
        assert!(room.admitted.sent_booked(
            (0, Key::Seed(1)),
            FIRST,
            (room.ids[0], 0),
            (sent, None)
        ));

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
    }
}

#[test]
fn crossed_recovery_and_fresh_panic_on_later_unbound_rule_closes_finite_in_flight_limit() {
    let mut finite = load_limit(
        &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)],
        10.0,
        None,
    );
    finite.index = 0;
    let (room, member, start) = single(COUNT_ONLY, vec![finite, unbound_running_window(1)], 0);
    let room = Arc::new(room);
    let guards: Vec<_> = (0..4)
        .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
        .collect();
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());

    member.load.load_panicked.store(true, SeqCst);
    let armed = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |_| {
        if !armed_cb.load(SeqCst) {
            return;
        }
        if calls_cb.fetch_add(1, SeqCst) == 1 {
            panic_any("fresh panic on later unbound rule after concurrent recovery");
        }
    });

    let recovered = Arc::new(AtomicBool::new(false));
    let recovered_cb = Arc::clone(&recovered);
    let room_cb = Arc::clone(&room);
    let member_cb = Arc::clone(&member);
    let armed_step = Arc::clone(&armed);
    super::interleaved::at_the_crossing(move || {
        room_cb
            .admitted
            .swept(&room_cb.clock, start + Duration::from_secs(1));
        recovered_cb.store(!member_cb.load.load_panicked.load(SeqCst), SeqCst);
        armed_step.store(true, SeqCst);
    });

    room.admitted.sent(room.ids[0], 0, Part::default());

    assert!(
        recovered.load(SeqCst),
        "concurrent restate must clear load_panicked before rule 0 reads live load"
    );
    assert_eq!(calls.load(SeqCst), 2);
    assert!(member.load.load_panicked.load(SeqCst));
    let word = member.load.over.load(SeqCst);
    assert_ne!(
        word & over_bit(0, 0),
        0,
        "finite candidate.in_flight rule must close when recovery clears latch and later unbound rule panics"
    );
    assert_eq!(word & over_bit(1, 0), 0);
    assert!(room.overloaded(0));
    assert!(!room.load_limits.open());

    drop(guards);
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());
}

#[test]
fn pick_record_and_record_charged_load_panic_drops_payload_after_booking_shard_unlock() {
    use crate::engine::framework::limits::Charged;

    struct UnbookOnDrop {
        room: Arc<Room>,
        other: Key,
        unbooked: Arc<AtomicUsize>,
    }
    impl Drop for UnbookOnDrop {
        fn drop(&mut self) {
            self.room.admitted.unbook(self.other, FIRST);
            self.unbooked.fetch_add(1, SeqCst);
        }
    }

    for use_charged in [false, true] {
        let mut finite = load_limit(
            &[(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)],
            10.0,
            None,
        );
        finite.index = 0;
        let (room, member, start) = single(COUNT_ONLY, vec![finite, unbound_running_window(1)], 0);
        let room = Arc::new(room);
        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let other_key = Key::Lease(1);
        let pick_key = Key::Seed(1);
        assert!(room.admitted.record(
            other_key,
            &room.load_limits,
            Part {
                tokens: 1,
                ..Part::default()
            },
            FIRST,
            &target,
        ));
        assert_eq!(member.load.on.read().1, 1);

        let guards: Vec<_> = (0..3)
            .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
            .collect();
        let calls = Arc::new(AtomicUsize::new(0));
        let unbooked = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel();
        let room_bg = Arc::clone(&room);
        let calls_bg = Arc::clone(&calls);
        let unbooked_bg = Arc::clone(&unbooked);
        thread::spawn(move || {
            let room_cb = Arc::clone(&room_bg);
            let calls_cb = Arc::clone(&calls_bg);
            let unbooked_cb = Arc::clone(&unbooked_bg);
            let _hook = on_worker_load(move |_| {
                if calls_cb.fetch_add(1, SeqCst) == 2 {
                    panic_any(UnbookOnDrop {
                        room: Arc::clone(&room_cb),
                        other: other_key,
                        unbooked: Arc::clone(&unbooked_cb),
                    });
                }
            });
            let booked = if use_charged {
                room_bg
                    .admitted
                    .record_charged(
                        pick_key,
                        (&room_bg.load_limits, Part::default(), FIRST, &target),
                        Charged::NONE,
                    )
                    .0
            } else {
                room_bg.admitted.record(
                    pick_key,
                    &room_bg.load_limits,
                    Part::default(),
                    FIRST,
                    &target,
                )
            };
            let _ = done_tx.send(booked);
        });

        let booked = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("pick load panic payload drop must not deadlock on booking shard mutex");
        assert!(booked);
        assert_eq!(calls.load(SeqCst), 3);
        assert_eq!(unbooked.load(SeqCst), 1);
        assert_eq!(
            member.load.on.read().1,
            0,
            "payload drop must unbook same-shard booking after unlock"
        );
        assert!(member.load.load_panicked.load(SeqCst));
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert!(!room.load_limits.open());

        room.admitted.unbook(pick_key, FIRST);
        drop(guards);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
    }
}

#[test]
fn orphaned_booking_unbook_after_worker_weak_expires_with_latched_panic_terminates() {
    let near_zero = LoadLimitRule {
        index: 1,
        ..queued_and_sent(1.0)
    };
    let (room, member, start) = single(COUNT_ONLY, vec![live(0, 10.0), near_zero], 1);
    assert_eq!(member.load.near.requests.load(SeqCst), 0);
    assert!(room.pick(1, 0, Part::default()));
    assert_eq!(member.load.unsent_in_flight.load(SeqCst), 1);

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = panic_load_while(&armed);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    drop(_hook);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(member.load.near.requests.load(SeqCst), 0);

    let bookings = room.admitted.shared_bookings();
    drop(room);
    assert!(
        member
            .load
            .live_worker
            .as_ref()
            .is_some_and(|worker| worker.upgrade().is_none()),
        "worker Weak must be expired once Admitted and worker Arcs drop"
    );

    let (done_tx, done_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        bookings.unbook(Key::Seed(1), FIRST);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("orphaned booking release after Weak expires must not spin in stabilize");
    handle
        .join()
        .expect("orphaned booking unbook thread panicked");
    assert_eq!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(member.load.unsent_in_flight.load(SeqCst), 0);
}

#[test]
fn crossed_pass_end_liveness_check_does_not_upgrade_or_drop_last_worker_arc() {
    struct UnbookOnWorkerDrop {
        bookings: Arc<super::super::booked::Bookings>,
        key: Key,
        unbooked: Arc<AtomicUsize>,
    }
    impl Drop for UnbookOnWorkerDrop {
        fn drop(&mut self) {
            self.bookings.unbook(self.key, FIRST);
            self.unbooked.fetch_add(1, SeqCst);
        }
    }

    let unbooked = Arc::new(AtomicUsize::new(0));
    let on_drop_guard = Arc::new(Mutex::new(None::<UnbookOnWorkerDrop>));
    let guard_holder = Arc::clone(&on_drop_guard);
    let on_drop: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        let _ = &guard_holder;
    });
    let worker = panicking_reads_with(
        ready_worker("http://w0:8000", MODEL),
        Arc::new(AtomicU8::new(0)),
        on_drop,
    );
    let rules = vec![
        LoadLimitRule {
            index: 0,
            pool: 0,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
        },
        LoadLimitRule {
            index: 1,
            pool: 1,
            ..live(1, 10.0)
        },
    ];
    let (room, _start) = room_with(COUNT_ONLY, rules, Arc::from([Arc::clone(&worker)]), &[]);
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.admitted.record(
        Key::Lease(1),
        &room.load_limits,
        Part::default(),
        FIRST,
        &target,
    ));
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool 0 member must exist");
    assert!(member.load.live_worker.is_some());
    assert_eq!(member.load.on.read().0, 1);
    member.load.load_panicked.store(true, SeqCst);

    let bookings = room.admitted.shared_bookings();
    *on_drop_guard.lock() = Some(UnbookOnWorkerDrop {
        bookings,
        key: Key::Lease(1),
        unbooked: Arc::clone(&unbooked),
    });
    drop(on_drop_guard);
    drop(room);
    assert_eq!(Arc::strong_count(&worker), 1);
    assert_eq!(
        unbooked.load(SeqCst),
        0,
        "the unbook must wait for the worker to drop"
    );

    let hook_ran = Arc::new(AtomicBool::new(false));
    let strong_during_check = Arc::new(AtomicUsize::new(0));
    let unbooked_right_after_drop = Arc::new(AtomicUsize::new(0));
    let hook_ran_bg = Arc::clone(&hook_ran);
    let strong_bg = Arc::clone(&strong_during_check);
    let unbooked_bg = Arc::clone(&unbooked);
    let unbooked_after_bg = Arc::clone(&unbooked_right_after_drop);
    let _liveness_hook = on_liveness_step(move || {
        hook_ran_bg.store(true, SeqCst);
        strong_bg.store(Arc::strong_count(&worker), SeqCst);
        assert_eq!(
            unbooked_bg.load(SeqCst),
            0,
            "the unbook must wait for the worker to drop"
        );
        drop(worker);
        unbooked_after_bg.store(unbooked_bg.load(SeqCst), SeqCst);
    });

    let _ = member.crossed();

    assert!(
        hook_ran.load(SeqCst),
        "pass-end liveness check hook must run"
    );
    assert_eq!(
        strong_during_check.load(SeqCst),
        1,
        "pass-end liveness check must not temporarily upgrade the worker Weak into an Arc"
    );
    assert_eq!(
        unbooked_right_after_drop.load(SeqCst),
        1,
        "dropping the sole owner Arc must immediately drop the worker and unbook rather than deferring drop to a temporary Arc in the pass-end liveness check"
    );
    assert_eq!(
        unbooked.load(SeqCst),
        1,
        "worker drop must fire the same-shard unbook"
    );
    assert_eq!(
        member.load.on.read().0,
        0,
        "same-shard unbook on worker drop must remove the booking"
    );
}

#[test]
fn a_later_unbound_running_window_panic_in_judged_closes_earlier_finite_in_flight_limit() {
    use crate::engine::{records::WorkerVerdict, view::Role};

    let banded = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 80,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let pick_cases = [
        (COUNT_ONLY, 1, over_bit(0, 0), over_bit(1, 0)),
        (
            banded,
            2,
            over_bit(0, 0) | over_bit(0, 1),
            over_bit(1, 0) | over_bit(1, 1),
        ),
        (
            measure::sizing(COUNT_ONLY),
            1,
            over_bit(0, 0),
            over_bit(1, 0),
        ),
    ];
    for (hold, levels, rule0_bits, rule1_bits) in pick_cases {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        for _ in 0..10 {
            room.admitted.sent(room.ids[0], 0, Part::default());
        }
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));

        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let (calls, _hook) = panic_load_on_call(1, &armed);
        assert!(room.pick(1, 0, Part::default()));

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_eq!(
            word & rule0_bits,
            rule0_bits,
            "earlier finite candidate.in_flight rule must close on first panicking crossing after pick"
        );
        assert_eq!(word & rule1_bits, 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!((0..levels).all(|level| !room.load_limits.open_at(level)));

        room.admitted.unbook(Key::Seed(1), FIRST);
        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));
    }

    let mut request_rule = live(0, 1000.0);
    request_rule.terms.in_flight = 100.0;
    request_rule.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let (room, member, start) = single(
        measure::sizing(COUNT_ONLY),
        vec![request_rule, unbound_running_window(1)],
        0,
    );
    for _ in 0..10 {
        room.admitted.sent(room.ids[0], 0, Part::default());
    }
    assert_eq!(member.load.over.load(SeqCst), 0);
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let (calls, _hook) = panic_load_on_call(1, &armed);
    assert!(room.pick(1, 0, Part::default()));
    assert_eq!(calls.load(SeqCst), 2);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, None)
            .for_request(1, 0)
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(true)
    );
    assert!(!room.admitted.takes_owed());
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());
    room.admitted.unbook(Key::Seed(1), FIRST);
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
    drop(_hook);

    for hold in [COUNT_ONLY, measure::sizing(COUNT_ONLY)] {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        for _ in 0..9 {
            room.admitted.sent(room.ids[0], 0, Part::default());
        }
        assert_eq!(member.load.over.load(SeqCst), 0);
        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let (calls, _hook) = panic_load_on_call(1, &armed);
        room.admitted.sent(room.ids[0], 0, Part::default());

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        assert_ne!(
            member.load.over.load(SeqCst) & over_bit(0, 0),
            0,
            "earlier finite candidate.in_flight rule must close on panicking crossing after send"
        );
        assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
    }

    for hold in [COUNT_ONLY, measure::sizing(COUNT_ONLY)] {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        for _ in 0..10 {
            room.admitted.sent(room.ids[0], 0, Part::default());
        }
        assert_eq!(member.load.over.load(SeqCst), 0);
        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let (calls, _hook) = panic_load_on_call(1, &armed);
        let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        assert_ne!(
            member.load.over.load(SeqCst) & over_bit(0, 0),
            0,
            "earlier finite candidate.in_flight rule must close on panicking observer increment"
        );
        assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        drop(guard);
        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
    }
}

#[test]
fn a_later_unbound_running_window_panic_on_decrement_recheck_closes_earlier_finite_limit() {
    let banded = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 80,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let open_cases = [
        (COUNT_ONLY, 1, over_bit(0, 0), over_bit(1, 0)),
        (
            banded,
            2,
            over_bit(0, 0) | over_bit(0, 1),
            over_bit(1, 0) | over_bit(1, 1),
        ),
        (
            measure::sizing(COUNT_ONLY),
            1,
            over_bit(0, 0),
            over_bit(1, 0),
        ),
    ];
    for (hold, levels, rule0_bits, rule1_bits) in open_cases {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        let g1 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        let g2 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        assert_eq!(member.load.over.load(SeqCst), 0);

        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let (calls, _hook) = panic_load_on_call(1, &armed);
        drop(g1);

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_eq!(
            word & rule0_bits,
            rule0_bits,
            "decrement recheck panic on later unbound rule must close earlier finite rule"
        );
        assert_eq!(word & rule1_bits, 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!((0..levels).all(|level| !room.load_limits.open_at(level)));

        drop(g2);
        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));
    }

    for hold in [COUNT_ONLY, measure::sizing(COUNT_ONLY)] {
        let (room, member, start) = single(hold, vec![live(0, 2.0), unbound_running_window(1)], 0);
        for _ in 0..2 {
            room.admitted.sent(room.ids[0], 0, Part::default());
        }
        let g1 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        let g2 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
        assert!(!room.load_limits.open());

        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let (calls, _hook) = panic_load_on_call(3, &armed);
        drop(g1);

        assert_eq!(calls.load(SeqCst), 4);
        assert!(member.load.load_panicked.load(SeqCst));
        assert_ne!(
            member.load.over.load(SeqCst) & over_bit(0, 0),
            0,
            "recross panic after clear must re-close finite rule and cancel deferred free"
        );
        assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        drop(g2);
        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
    }
}

#[test]
fn a_later_unbound_running_window_panic_in_unpicked_and_moved_by_closes_earlier_finite_limit() {
    let banded = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 80,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let unpicked_cases = [
        (COUNT_ONLY, 1, over_bit(0, 0), over_bit(1, 0)),
        (
            banded,
            2,
            over_bit(0, 0) | over_bit(0, 1),
            over_bit(1, 0) | over_bit(1, 1),
        ),
        (
            measure::sizing(COUNT_ONLY),
            1,
            over_bit(0, 0),
            over_bit(1, 0),
        ),
    ];
    for (hold, levels, rule0_bits, rule1_bits) in unpicked_cases {
        let (room, member, start) = single(hold, vec![live(0, 10.0), unbound_running_window(1)], 0);
        assert!(room.pick(1, 0, Part::default()));
        assert_eq!(member.load.over.load(SeqCst), 0);

        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let (calls, _hook) = panic_load_on_call(1, &armed);
        room.admitted.unbook(Key::Seed(1), FIRST);

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_eq!(
            word & rule0_bits,
            rule0_bits,
            "unpicked panic on later unbound rule must close earlier finite rule"
        );
        assert_eq!(word & rule1_bits, 0);
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!((0..levels).all(|level| !room.load_limits.open_at(level)));

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));
    }

    let (room, member, start) = single(
        measure::sizing(COUNT_ONLY),
        vec![live(0, 2.0), unbound_running_window(1)],
        0,
    );
    for _ in 0..2 {
        room.admitted.sent(room.ids[0], 0, Part::default());
    }
    assert!(room.pick(10, 0, Part::default()));
    assert!(room.pick(11, 0, Part::default()));
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let (calls, _hook) = panic_load_on_call(3, &armed);
    room.admitted.unbook(Key::Seed(11), FIRST);
    assert_eq!(calls.load(SeqCst), 4);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
    assert!(!room.admitted.takes_owed());
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());
    room.admitted.unbook(Key::Seed(10), FIRST);
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
    drop(_hook);

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let (room, member, start) = single(
        measure::sizing(COUNT_ONLY),
        vec![requests, live(1, 10.0), unbound_running_window(2)],
        0,
    );
    assert!(room.pick(1, 0, Part::default()));
    assert_eq!(member.load.over.load(SeqCst), over_bit(0, 0));
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let (calls, _hook) = panic_load_on_call(1, &armed);
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(calls.load(SeqCst), 2);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.over.load(SeqCst), over_bit(1, 0));
    assert!(
        !room.admitted.takes_owed(),
        "clearing sent.requests while panic closes candidate.in_flight must not owe a wake"
    );
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());
    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
    drop(_hook);

    let of = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    for (booked_tokens, was_over) in [(20, false), (100, true)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
        let (room, member, start) = single(
            measure::sizing(COUNT_ONLY),
            vec![tokens, live(1, 10.0), unbound_running_window(2)],
            0,
        );
        assert!(room.pick(1, 0, of(booked_tokens)));
        assert_eq!(
            member.load.over.load(SeqCst) & over_bit(0, 0) != 0,
            was_over
        );
        room.load_limits.waits(true);
        let _ = room.admitted.takes_owed();
        let armed = Arc::new(AtomicBool::new(true));
        let (calls, _hook) = panic_load_on_call(1, &armed);
        assert!(room.admitted.sent_booked(
            (0, Key::Seed(1)),
            FIRST,
            (room.ids[0], 0),
            (of(10), None),
        ));

        assert_eq!(calls.load(SeqCst), 2);
        assert!(member.load.load_panicked.load(SeqCst));
        assert_eq!(
            member.load.over.load(SeqCst),
            over_bit(1, 0),
            "moved_by panic on later unbound rule must close finite candidate.in_flight rule"
        );
        assert!(room.overloaded(0));
        assert!(!room.admitted.takes_owed());
        room.load_limits.waits(false);
        assert!(!room.load_limits.open());

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
    }
}

#[test]
fn sized_pool_suppresses_resized_on_panic_forced_unchanged_verdict_and_wakes_on_healthy_unchanged()
{
    let of = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    let (room, member, start) = single(
        measure::sizing(COUNT_ONLY),
        vec![tokens, live(1, 2.0), unbound_running_window(2)],
        0,
    );

    assert!(room.pick(1, 0, of(80)));
    assert_eq!(member.load.over.load(SeqCst), 0);
    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(1)), FIRST, (room.ids[0], 0), (of(40), None),));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(
        room.admitted.takes_owed(),
        "healthy unchanged verdict on a sized pool must still signal resized()"
    );
    room.load_limits.waits(false);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);

    assert!(room.pick(2, 0, of(40)));
    assert!(room.pick(3, 0, of(10)));
    assert_eq!(member.load.over.load(SeqCst), over_bit(1, 0));
    assert!(!room.load_limits.open());

    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let (calls, _hook) = panic_load_on_call(1, &armed);
    room.admitted.unbook(Key::Seed(3), FIRST);
    assert_eq!(calls.load(SeqCst), 2);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.over.load(SeqCst), over_bit(1, 0));
    assert!(
        !room.admitted.takes_owed(),
        "panic-forced unchanged verdict in unpicked must suppress resized() on sized pool"
    );

    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(2)), FIRST, (room.ids[0], 0), (of(10), None),));
    assert_eq!(calls.load(SeqCst), 2);
    assert_eq!(member.load.over.load(SeqCst), over_bit(1, 0));
    assert!(
        !room.admitted.takes_owed(),
        "latched panic unchanged verdict in moved_by must suppress resized() on sized pool"
    );
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(2));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());
    drop(_hook);

    let tally2 = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens2 = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally2));
    let (non_finite, nf_member, _) = single(
        measure::sizing(COUNT_ONLY),
        vec![tokens2, unbound_running_window(1)],
        0,
    );
    assert!(non_finite.pick(1, 0, of(80)));
    non_finite.load_limits.waits(true);
    let _ = non_finite.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let (calls, _hook) = panic_load_on_call(0, &armed);
    assert!(non_finite.admitted.sent_booked(
        (0, Key::Seed(1)),
        FIRST,
        (non_finite.ids[0], 0),
        (of(40), None),
    ));
    assert_eq!(calls.load(SeqCst), 1);
    assert!(nf_member.load.load_panicked.load(SeqCst));
    assert_eq!(nf_member.load.over.load(SeqCst), 0);
    assert!(
        non_finite.admitted.takes_owed(),
        "sized pool with no finite candidate.in_flight rule must still signal resized() when only an unbound rule panics"
    );
    non_finite.load_limits.waits(false);
    assert!(non_finite.load_limits.open());
}

#[test]
fn partial_clear_on_banded_first_fit_preserves_sizing_wake_unless_reads_full() {
    let of = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let banded_first_fit = Hold {
        entries: BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                limit_percent: 100,
                queue_order: QueueOrder::FirstFit,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-100, -11),
                limit_percent: 50,
                queue_order: QueueOrder::Fifo,
                ..BandTerms::default()
            },
        ]),
        ..COUNT_ONLY
    };

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally));
    let mut tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    tokens.index = 1;
    let (room, member, _) = single(banded_first_fit, vec![requests, tokens], 0);
    assert_eq!(room.load_limits.hold().entries.level_of(-1), 0);
    assert_eq!(room.load_limits.hold().entries.level_of(-11), 1);

    assert!(room.pick(1, 0, of(60)));
    assert!(room.pick(2, 0, of(10)));
    assert!(room.pick(3, 0, of(10)));
    assert_eq!(
        member.load.over.load(SeqCst),
        over_bit(0, 1) | over_bit(1, 1)
    );
    assert!(room.load_limits.open_at(0));
    assert!(!room.load_limits.open_at(1));
    assert!(!room.load_limits.fits(of(40), FIRST));

    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(member.load.over.load(SeqCst), over_bit(0, 1));
    assert!(room.load_limits.fits(of(40), FIRST));
    assert!(
        room.admitted.takes_owed(),
        "unpicked partial clear on banded first-fit must signal resized() when level 0 stays open"
    );

    assert!(room.pick(4, 0, of(60)));
    assert_eq!(
        member.load.over.load(SeqCst),
        over_bit(0, 1) | over_bit(1, 1)
    );
    let _ = room.admitted.takes_owed();
    assert!(room
        .admitted
        .sent_booked((0, Key::Seed(4)), FIRST, (room.ids[0], 0), (of(5), None)));
    assert_eq!(member.load.over.load(SeqCst), over_bit(0, 1));
    assert!(room.load_limits.fits(of(40), FIRST));
    assert!(
        room.admitted.takes_owed(),
        "moved_by partial clear on banded first-fit must signal resized() when level 0 stays open"
    );
    room.load_limits.waits(false);

    let tally2 = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests2 = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally2));
    let mut tokens2 = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally2));
    tokens2.index = 1;
    let (room, member, _) = single(
        banded_first_fit,
        vec![requests2, tokens2, unbound_running_window(2)],
        0,
    );
    assert!(room.pick(1, 0, of(60)));
    assert!(room.pick(2, 0, of(10)));
    assert!(room.pick(3, 0, of(10)));
    assert_eq!(
        member.load.over.load(SeqCst),
        over_bit(0, 1) | over_bit(1, 1)
    );

    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    let armed = Arc::new(AtomicBool::new(true));
    let (calls, _hook) = panic_load_on_call(0, &armed);
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(calls.load(SeqCst), 1);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.over.load(SeqCst), over_bit(0, 1));
    assert!(room.load_limits.fits(of(40), FIRST));
    assert!(
        room.admitted.takes_owed(),
        "unbound-only panic during partial clear must still signal resized() when !reads_full"
    );
    room.load_limits.waits(false);
}

#[test]
fn a_second_unbound_running_window_panic_after_concurrent_restate_closes_finite_in_flight_limit() {
    let room: &'static Room = Box::leak(Box::new(room_holding(
        COUNT_ONLY,
        |_| vec![live(0, 10.0), unbound_running_window(1)],
        1,
    )));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("a load limit counts the worker");

    let armed = Arc::new(AtomicBool::new(true));
    let first_hook = panic_load_while(&armed);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    drop(first_hook);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_eq!(member.load.over.load(SeqCst), over_bit(0, 0));

    room.load_limits.waits(true);
    let _ = room.admitted.takes_owed();
    armed.store(false, SeqCst);
    let (calls, _hook) = panic_load_on_call(1, &armed);
    let (calls_cb, armed_cb, member_cb) =
        (Arc::clone(&calls), Arc::clone(&armed), Arc::clone(&member));
    at_the_crossing(move || {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
        assert!(!member_cb.load.load_panicked.load(SeqCst));
        assert_eq!(member_cb.load.over.load(SeqCst), 0);
        calls_cb.store(0, SeqCst);
        armed_cb.store(true, SeqCst);
    });
    room.admitted.sent(room.ids[0], 0, Part::default());

    assert_eq!(calls.load(SeqCst), 2);
    assert!(member.load.load_panicked.load(SeqCst));
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "second panic episode after concurrent healthy restate must close earlier finite rule"
    );
    assert_eq!(member.load.over.load(SeqCst) & over_bit(1, 0), 0);
    assert!(room.overloaded(0));
    assert!(!room.admitted.takes_owed());
    room.load_limits.waits(false);
    assert!(!room.load_limits.open());

    armed.store(false, SeqCst);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(3));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open());
}

#[test]
fn record_and_record_charged_defer_load_panic_payload_past_booking_shard_lock() {
    struct UnbookOnDrop {
        room: &'static Room,
        seed: u64,
        dropped: Arc<AtomicBool>,
    }
    impl Drop for UnbookOnDrop {
        fn drop(&mut self) {
            self.room.admitted.unbook(Key::Seed(self.seed), FIRST);
            self.dropped.store(true, SeqCst);
        }
    }

    let mut runs = Vec::new();
    for use_charged in [false, true] {
        let room: &'static Room = Box::leak(Box::new(room_holding(
            COUNT_ONLY,
            |_| vec![live(0, 1.0)],
            1,
        )));
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let member = room
            .admitted
            .member_of(&room.load_limits, 0, (room.ids[0], 0))
            .expect("a load limit counts the worker");
        assert!(room.pick(1, 0, Part::default()));
        assert_eq!(member.load.on.read().0, 1);

        let dropped = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = mpsc::channel();
        let dropped_bg = Arc::clone(&dropped);
        thread::spawn(move || {
            let fire = Arc::new(AtomicBool::new(true));
            let dropped_cb = Arc::clone(&dropped_bg);
            let _hook = on_worker_load(move |_| {
                if fire.swap(false, SeqCst) {
                    panic_any(UnbookOnDrop {
                        room,
                        seed: 1,
                        dropped: Arc::clone(&dropped_cb),
                    });
                }
            });
            let target = Target {
                id: room.ids[0],
                ..Target::default()
            };
            let booked = if use_charged {
                room.admitted
                    .record_charged(
                        Key::Seed(17),
                        (&room.load_limits, Part::default(), FIRST, &target),
                        Charged::NONE,
                    )
                    .0
            } else {
                room.admitted.record(
                    Key::Seed(17),
                    &room.load_limits,
                    Part::default(),
                    FIRST,
                    &target,
                )
            };
            let _ = done_tx.send(booked);
        });
        runs.push((use_charged, room, member, dropped, done_rx));
    }

    let mut timed_out = Vec::new();
    for (use_charged, room, member, dropped, done_rx) in runs {
        let label = if use_charged {
            "record_charged"
        } else {
            "record"
        };
        match done_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(booked) => {
                assert!(booked, "{label}: seed 17 booking must succeed");
                assert!(
                    dropped.load(SeqCst),
                    "{label}: panic payload destructor must unbook seed 1 after shard unlocks"
                );
                assert!(member.load.load_panicked.load(SeqCst));
                assert_eq!(
                    member.load.on.read().0,
                    1,
                    "{label}: only seed 17 booking should remain after seed 1 unbooked on drop"
                );
                room.admitted.unbook(Key::Seed(17), FIRST);
            }
            Err(_) => timed_out.push(label),
        }
    }
    assert!(
        timed_out.is_empty(),
        "load panic payload unbooking same-shard seed 1 while recording seed 17 deadlocked in: {timed_out:?}"
    );
}
