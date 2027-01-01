//! Contained `Worker::load` panics inside admission: marks, free counts, turns, warnings and
//! recovery once the worker answers again.

use std::{
    cell::RefCell,
    iter::once,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::SeqCst},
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
    engine::{
        framework::{
            admission::{
                at_the_in_flight_read, edges::tests::logged, over_bit,
                sizing::tests as sizing_tests, BandTerms, Since,
            },
            limits::Charged,
        },
        in_process::InProcess,
    },
    stages::cost_terms::CostTerm,
    tracking::Placed,
};

/// The wait for a thread that may be deadlocked. A busy machine can keep a sound thread off the
/// processor for seconds, and a run that passes does not wait this out.
const STUCK: Duration = Duration::from_secs(60);

type WorkerLoadStep = Rc<dyn Fn(&dyn Worker)>;
type MarkLoadStep = Rc<dyn Fn(&super::super::WorkerLoad, u64)>;

thread_local! {
    static WORKER_LOAD_STEP: RefCell<Option<WorkerLoadStep>> = const { RefCell::new(None) };
    static LIVENESS_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static MARK_STEP: RefCell<Option<MarkLoadStep>> = const { RefCell::new(None) };
}

struct MarkHookGuard;

impl Drop for MarkHookGuard {
    fn drop(&mut self) {
        MARK_STEP.with(|slot| *slot.borrow_mut() = None);
    }
}

fn on_mark_load(step: impl Fn(&super::super::WorkerLoad, u64) + 'static) -> MarkHookGuard {
    MARK_STEP.with(|slot| *slot.borrow_mut() = Some(Rc::new(step)));
    MarkHookGuard
}

pub(in crate::engine::framework::admission) fn run_the_mark_step(
    load: &super::super::WorkerLoad,
    marks: u64,
) {
    let step = MARK_STEP
        .try_with(|slot| slot.borrow().clone())
        .ok()
        .flatten();
    if let Some(step) = step {
        step(load, marks);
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
        done_rx.recv_timeout(STUCK).is_ok(),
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
        look::on_the_look_step(move || drop(guard.take()));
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
            look::on_the_look_step(move || drop(guard.take()));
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

    let wait = STUCK;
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
            // Longer than the wait that watches it, and an end where no step releases it.
            release_restate_rx
                .recv_timeout(2 * wait)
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
    let step_stuck = Arc::new(AtomicBool::new(false));
    let step_stuck_cb = Arc::clone(&step_stuck);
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
            let step_stuck = Arc::clone(&step_stuck_cb);
            super::at_the_room_step(move || {
                step_stuck.store(true, SeqCst);
                if let Some(tx) = release_step.lock().take() {
                    tx.send(()).expect("the restate waits for its release");
                }
                done_rx
                    .recv_timeout(wait)
                    .expect("wait for restate completion");
                step_stuck.store(false, SeqCst);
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
        tx.send(()).expect("the restate waits for its release");
    }
    restate_thread.join().expect("restate thread completes");
    assert!(
        !step_stuck.load(SeqCst),
        "the restate must end while the room step holds its caller"
    );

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
        .recv_timeout(STUCK)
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
        .recv_timeout(STUCK)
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
            .recv_timeout(STUCK)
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
        .recv_timeout(STUCK)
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
        match done_rx.recv_timeout(STUCK) {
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

#[test]
fn takes_refuses_and_closes_finite_in_flight_rule_when_later_unbounded_rule_panics() {
    use crate::engine::framework::admission::{DeferredPayloads, LoadDefer};

    for mixed_request in [false, true] {
        let mut rule0 = live(0, if mixed_request { 1000.0 } else { 2.0 });
        if mixed_request {
            rule0.terms.in_flight = 100.0;
            rule0.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
        }
        let (room, member, start) = single(
            measure::sizing(COUNT_ONLY),
            vec![rule0, unbound_running_window(1)],
            0,
        );
        let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(room.load_limits.open());

        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            if calls_cb.fetch_add(1, SeqCst) == 1 && armed_cb.load(SeqCst) {
                panic_any("later unbound running-window rule panics in takes");
            }
        });
        let fits = {
            let mut payloads = DeferredPayloads::default();
            let _defer = LoadDefer::enter(&mut payloads);
            room.load_limits.fits(Part::default(), FIRST)
        };
        assert_eq!(calls.load(SeqCst), 2);
        assert!(
            !fits,
            "mixed={mixed_request}: fits must refuse worker after later unbounded rule panics"
        );
        assert!(member.load.load_panicked.load(SeqCst));
        let word = member.load.over.load(SeqCst);
        assert_ne!(
            word & over_bit(0, 0),
            0,
            "mixed={mixed_request}: earlier finite candidate.in_flight rule must close"
        );
        assert_eq!(word & over_bit(1, 0), 0);
        if mixed_request {
            assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
        }
        assert!(room.overloaded(0));
        assert!(!room.load_limits.open());
        assert!(!room.load_limits.book(Part::default(), FIRST));

        armed.store(false, SeqCst);
        drop(guard);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!(room.load_limits.open());
        if mixed_request {
            assert!(member.load.stated[0].room(0).is_finite());
        }
    }
}

#[test]
fn takes_rejects_worker_retired_between_over_and_load_reads() {
    use super::super::{RETIRED, UNCOUNTED};

    let worker = without_runtime_state(ready_worker("http://worker-0:8000", MODEL));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&worker)]);
    let (room, _start) = room_with(
        measure::sizing(COUNT_ONLY),
        vec![live(0, 2.0)],
        workers,
        &[(0, 0)],
    );
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker registered on room");
    let g1 = Placed::from(Arc::clone(&worker)).guard(None);
    let g2 = Placed::from(Arc::clone(&worker)).guard(None);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert_eq!(worker.load(), 2);

    // Worker has load 2/2 (does not fit +1 while eligible); retire and drop g1 mid-`takes`.
    let g1 = std::cell::Cell::new(Some(g1));
    let member_cb = Arc::clone(&member);
    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if armed_cb.swap(false, SeqCst) {
            member_cb.gone();
            drop(g1.take());
        }
    });
    let accepted =
        room.load_limits
            .takes_for_test(&member.load, 0, (0, Part::default()), true, None);
    assert!(!armed.load(SeqCst), "takes must have read worker.load()");
    assert!(
        !accepted,
        "takes must reject a worker retired between its over read and its load reads"
    );
    assert_ne!(member.load.over.load(SeqCst) & (UNCOUNTED | RETIRED), 0);
    drop(g2);
}

#[test]
fn reopens_rejects_worker_retired_between_over_and_load_reads() {
    use super::super::{
        put_out::{Carried, PutOut},
        RETIRED, UNCOUNTED,
    };
    use crate::document::spec::QueuePreemptible;

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -11),
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    for retire_call in [2, 3] {
        let hold = Hold {
            entries,
            ..COUNT_ONLY
        };
        let (room, member, start) = single(hold, vec![live(0, 2.0)], 0);
        let g1 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        let g2 = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);

        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let listed = room
            .admitted
            .list_placed(
                &room.load_limits,
                (Part::default(), FIRST, -100),
                &target,
                Carried::default(),
            )
            .expect("victim listed");
        listed.guard_added();

        // Retire inside each `holds` look (call 2 committing, call 3 no-eviction) after `over`.
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let member_cb = Arc::clone(&member);
        let _hook = on_worker_load(move |_| {
            if calls_cb.fetch_add(1, SeqCst) == retire_call {
                member_cb.gone();
            }
        });
        let outcome = room.load_limits.put_out_checked((-10, false), None, true);

        assert_eq!(
            calls.load(SeqCst),
            retire_call + 1,
            "retire_call={retire_call}: put_out_checked must reach the targeted holds look"
        );
        assert!(
            matches!(outcome, PutOut::None),
            "retire_call={retire_call}: reopens must not evict for a worker retired mid-read: {outcome:?}"
        );
        assert_ne!(member.load.over.load(SeqCst) & (UNCOUNTED | RETIRED), 0);
        drop((listed, g1, g2));
    }
}

#[test]
fn reopens_rejects_worker_removed_without_extra_strong_ref_during_final_probe() {
    use super::super::put_out::{Carried, PutOut};

    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (-100, -1),
        vec![live(0, 2.0)],
        Hold {
            entries: pd_preempt_entries(),
            ..COUNT_ONLY
        },
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("admission on");
    let clock = Arc::new(DecisionClock::new());
    let start = Instant::now();
    let w0 = ready_worker("http://single-removed:8000", MODEL);
    let id = worker_id(&*w0);
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
    let workers = Arc::new(Mutex::new(Some(list)));
    let loads = Arc::new(LoadSnapshot::default());
    admitted.staffed(
        &limits,
        0,
        (workers.lock().as_ref().expect("staffed list"), &[id], None),
        Some(&loads),
        &clock,
        start,
    );
    let member_weak = Arc::downgrade(&admitted.member_of(&limits, 0, (id, 0)).expect("member"));
    let g1 = Placed::from(Arc::clone(&w0)).guard(None);
    let g2 = Placed::from(Arc::clone(&w0)).guard(None);
    admitted.swept(&clock, start + Duration::from_secs(1));
    assert_eq!(limits.lacking_checked(0), (FIRST, false));
    assert!(member_weak.strong_count() > 0);

    let target = Target {
        id,
        ..Target::default()
    };
    let listed = admitted
        .list_placed(
            &limits,
            (Part::default(), FIRST, -100),
            &target,
            Carried::default(),
        )
        .expect("victim listed");
    listed.guard_added();

    // Remove the worker list and sweep during call 3 (final no-eviction probe) with no extra
    // strong `Arc<Since>` held so `Weak::upgrade` fails once that probe returns.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let workers_cb = Arc::clone(&workers);
    let admitted_cb = Arc::clone(&admitted);
    let clock_cb = Arc::clone(&clock);
    let _hook = on_worker_load(move |_| {
        if calls_cb.fetch_add(1, SeqCst) == 3 {
            workers_cb.lock().take();
            admitted_cb.swept(&clock_cb, start + Duration::from_secs(2));
        }
    });
    let outcome = limits.put_out_checked((-10, false), None, true);

    assert_eq!(
        calls.load(SeqCst),
        4,
        "put_out_checked must run both serves looks and both holds looks"
    );
    assert_eq!(
        member_weak.strong_count(),
        0,
        "worker membership must have no remaining strong reference after sweep"
    );
    assert!(
        matches!(outcome, PutOut::None),
        "disappeared worker membership must not evict: {outcome:?}"
    );
    assert!(
        limits.put_out_list().expect("list").commit(&listed),
        "victim must stay listed when worker disappears during final probe"
    );
    drop((_hook, listed, g1, g2));
}

#[test]
fn takes_closes_finite_in_flight_rule_when_report_only_rule_is_uncounted() {
    use super::super::{uncounted_bit, DeferredPayloads, LoadDefer};
    use crate::stages::cost_terms::LoadField;

    let banded = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 80,
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let cases = [
        (false, measure::sizing(COUNT_ONLY), 1, over_bit(0, 0)),
        (true, measure::sizing(COUNT_ONLY), 1, over_bit(0, 0)),
        (false, banded, 2, over_bit(0, 0) | over_bit(0, 1)),
    ];
    for (mixed_request, hold, levels, rule0_bits) in cases {
        let mut rule0 = live(0, if mixed_request { 1000.0 } else { 2.0 });
        if mixed_request {
            rule0.terms.in_flight = 100.0;
            rule0.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
        }
        let mut report_only = load_limit(&[(CostTerm::Load(LoadField::Running), 1.0)], 10.0, None);
        report_only.index = 2;
        let room = room_holding(
            hold,
            |_| vec![rule0, unbound_running_window(1), report_only],
            1,
        );
        let start = Instant::now();
        // Staff with an empty LoadSnapshot so report-only rule 2 stays uncounted (`UNREPORTED`).
        room.staffed(&Arc::new(LoadSnapshot::default()), start);
        let member = room
            .admitted
            .member_of(&room.load_limits, 0, (room.ids[0], 0))
            .expect("worker registered on room");
        let guard = Placed::from(Arc::clone(&room.workers[0])).guard(None);
        assert_ne!(
            member.load.over.load(SeqCst) & uncounted_bit(2),
            0,
            "report-only rule 2 must start uncounted before first load report"
        );
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));

        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            if calls_cb.fetch_add(1, SeqCst) == 1 && armed_cb.load(SeqCst) {
                panic_any("later unbound rule panics while report-only rule is uncounted");
            }
        });
        let fits = {
            let mut payloads = DeferredPayloads::default();
            let _defer = LoadDefer::enter(&mut payloads);
            room.load_limits.fits(Part::default(), FIRST)
        };
        assert_eq!(calls.load(SeqCst), 2);
        assert!(
            !fits,
            "mixed={mixed_request}: fits must refuse panicked worker with uncounted report-only rule"
        );
        let word = member.load.over.load(SeqCst);
        assert_eq!(
            word & rule0_bits,
            rule0_bits,
            "mixed={mixed_request}: finite rule 0 must close even when report-only rule 2 is uncounted"
        );
        assert_eq!(word & over_bit(1, 0), 0);
        if mixed_request {
            assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
        }
        assert!(room.overloaded(0));
        assert!((0..levels).all(|level| !room.load_limits.open_at(level)));
        assert!(!room.load_limits.book(Part::default(), FIRST));

        armed.store(false, SeqCst);
        drop(guard);
    }
}

#[test]
fn fits_rechecks_usable_capacity_after_mid_scan_load_panic_closes_a_worker() {
    use super::super::{DeferredPayloads, LoadDefer};

    let mut request_only = load_limit(&[], 10.0, None);
    request_only.index = 2;
    request_only.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let room = room_holding(
        measure::sizing(COUNT_ONLY),
        |_| vec![live(0, 2.0), unbound_running_window(1), request_only],
        3,
    );
    let start = Instant::now();
    // All three workers start free; rule 2 (`request.prompt_tokens`) refuses worker 2 only
    // after we mark its request rule over, leaving free == 3 and usable == 2.
    room.staffed(&room.loads(&[(0, 0), (1, 0), (2, 0)], start), start);
    let m0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("w0");
    let m2 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[2], 0))
        .expect("w2");
    m2.mark(over_bit(2, 0));
    assert!(room.load_limits.book(Part::default(), FIRST));

    // One turn is out (free == 3, usable == 2). Panicking on w0's rule 1 closes w0 (free -> 2,
    // usable -> 1), while w1 still satisfies `taken_on`. `fits` must recheck `usable` and refuse.
    let w0_url = room.workers[0].url().to_owned();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let _hook = on_worker_load(move |w| {
        if w.url() == w0_url && calls_cb.fetch_add(1, SeqCst) == 1 {
            panic_any("w0 rule 1 panics mid-scan");
        }
    });
    let fits = {
        let mut payloads = DeferredPayloads::default();
        let _defer = LoadDefer::enter(&mut payloads);
        room.load_limits.fits(Part::default(), FIRST)
    };
    assert_eq!(calls.load(SeqCst), 2);
    assert!(m0.load.load_panicked.load(SeqCst));
    assert_ne!(m0.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert!(
        !fits,
        "fits must revalidate usable capacity after a mid-scan panic closes a worker"
    );
    room.load_limits.unbook(FIRST);
}

#[test]
fn pd_preemption_aborts_decode_eviction_when_prefill_load_panic_exhausts_prefill_room() {
    use super::super::{
        booked::DECODES,
        put_out::{Carried, PutOut},
        DeferredPayloads, LoadDefer,
    };
    use crate::{document::spec::QueuePreemptible, engine::decision::Pair};

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -11),
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        entries,
        ..COUNT_ONLY
    };
    let mut prefill_fin = live(0, 2.0);
    prefill_fin.role = "prefill";
    let mut prefill_unb = unbound_running_window(1);
    prefill_unb.role = "prefill";
    let decode_rule = LoadLimitRule {
        index: 2,
        role: "decode",
        pool: 1,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (-100, -1),
        vec![prefill_fin, prefill_unb, decode_rule],
        hold,
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("admission on");
    let clock = DecisionClock::new();
    let start = Instant::now();
    let p0 = ready_worker("http://prefill-0:8000", MODEL);
    let p1 = ready_worker("http://prefill-1:8000", MODEL);
    let d0 = ready_worker("http://decode-0:8000", MODEL);
    let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let p_ids = vec![worker_id(&*p0), worker_id(&*p1)];
    let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let d_ids = vec![worker_id(&*d0)];
    let loads = Arc::new(LoadSnapshot::default());
    admitted.staffed(
        &limits,
        0,
        (&p_workers, &p_ids, None),
        Some(&loads),
        &clock,
        start,
    );
    admitted.staffed(
        &limits,
        1,
        (&d_workers, &d_ids, None),
        Some(&loads),
        &clock,
        start,
    );

    // Prefill has 2 free workers with 1 turn out (open); decode has 1 worker filled by a victim.
    assert!(limits.book(Part::default(), FIRST));
    let decode_target = Target {
        pair: Some(Pair {
            decode_id: d_ids[0],
            ..Pair::default()
        }),
        ..Target::default()
    };
    assert!(admitted.record(
        Key::Seed(1),
        &limits,
        Part::default(),
        DECODES,
        &decode_target,
    ));
    let listed = admitted
        .list_placed(
            &limits,
            (Part::default(), DECODES, -100),
            &decode_target,
            Carried::default(),
        )
        .expect("decode victim listed");

    // `first = untaken()` reads p0 healthy (calls 0 and 1); `holds`'s `untaken()` panics on p0's
    // rule 1 (call 3), reducing prefill free 2 -> 1 == turns_out while p1 still satisfies taken_on.
    let p0_url = p0.url().to_owned();
    let p0_calls = Arc::new(AtomicUsize::new(0));
    let p0_cb = Arc::clone(&p0_calls);
    let _hook = on_worker_load(move |w| {
        if w.url() == p0_url && p0_cb.fetch_add(1, SeqCst) == 3 {
            panic_any("p0 rule 1 panics inside holds untaken()");
        }
    });
    let outcome = {
        let mut payloads = DeferredPayloads::default();
        let _defer = LoadDefer::enter(&mut payloads);
        limits.put_out_checked((-10, false), Some((Part::default(), FIRST | DECODES)), true)
    };

    assert_eq!(p0_calls.load(SeqCst), 4);
    assert!(
        matches!(outcome, PutOut::None),
        "PD preemption must abort decode eviction after prefill panic exhausts prefill room: {outcome:?}"
    );
    drop(listed);
    admitted.unbook(Key::Seed(1), DECODES);
    limits.unbook(FIRST);
}

#[test]
fn pd_preemption_aborts_decode_eviction_when_pick_consumes_prefill_room_between_reads() {
    use super::super::{
        booked::DECODES,
        put_out::{Carried, PutOut},
    };
    use crate::{document::spec::QueuePreemptible, engine::decision::Pair};

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -11),
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let hold = Hold {
        entries,
        ..COUNT_ONLY
    };
    let mut prefill_tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, None);
    prefill_tokens.index = 0;
    prefill_tokens.role = "prefill";
    let mut prefill_if = live(1, 100.0);
    prefill_if.role = "prefill";
    let decode_rule = LoadLimitRule {
        index: 2,
        role: "decode",
        pool: 1,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (-100, -1),
        vec![prefill_tokens, prefill_if, decode_rule],
        hold,
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("admission on");
    let clock = DecisionClock::new();
    let start = Instant::now();
    let p0 = ready_worker("http://prefill-0:8000", MODEL);
    let p1 = ready_worker("http://prefill-1:8000", MODEL);
    let d0 = ready_worker("http://decode-0:8000", MODEL);
    let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let p_ids = vec![worker_id(&*p0), worker_id(&*p1)];
    let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let d_ids = vec![worker_id(&*d0)];
    let loads = Arc::new(LoadSnapshot::default());
    admitted.staffed(
        &limits,
        0,
        (&p_workers, &p_ids, None),
        Some(&loads),
        &clock,
        start,
    );
    admitted.staffed(
        &limits,
        1,
        (&d_workers, &d_ids, None),
        Some(&loads),
        &clock,
        start,
    );

    let part = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let p0_target = Target {
        id: p_ids[0],
        ..Target::default()
    };
    let p1_target = Target {
        id: p_ids[1],
        ..Target::default()
    };
    let d0_target = Target {
        pair: Some(Pair {
            decode_id: d_ids[0],
            ..Pair::default()
        }),
        ..Target::default()
    };
    // Prefill: p0 sits at 7/10, p1 sits at 0/10, 1 turn out (free == 2 > 1). Decode: d0 full.
    assert!(admitted.record(Key::Seed(1), &limits, part(7), FIRST, &p0_target));
    assert!(limits.book(part(2), FIRST));
    assert!(admitted.record(Key::Seed(2), &limits, part(1), DECODES, &d0_target));
    let listed = admitted
        .list_placed(
            &limits,
            (part(1), DECODES, -100),
            &d0_target,
            Carried::default(),
        )
        .expect("decode victim listed");

    // Between `serves` and `holds`, fill p1 (leaving only p0 at 7/10 with 1 turn out: free == 1).
    let look_ran = Arc::new(AtomicBool::new(false));
    let look_booked = Arc::new(AtomicBool::new(false));
    let look_ran_cb = Arc::clone(&look_ran);
    let look_booked_cb = Arc::clone(&look_booked);
    let adm_look = Arc::clone(&admitted);
    let lim_look = Arc::clone(&limits);
    look::on_the_look_step(move || {
        look_ran_cb.store(true, SeqCst);
        let booked = adm_look.record(Key::Seed(3), &lim_look, part(10), FIRST, &p1_target);
        look_booked_cb.store(booked, SeqCst);
    });
    // If `holds` ran `untaken()` before `lacking_checked`, the outstanding pick lands 2 tokens
    // on p0 (7/10 -> 9/10, still free) and drops its turn between the two reads.
    let p0_url = p0.url().to_owned();
    let p0_reads = Arc::new(AtomicUsize::new(0));
    let p0_cb = Arc::clone(&p0_reads);
    let pick_booked = Arc::new(AtomicBool::new(false));
    let pick_booked_cb = Arc::clone(&pick_booked);
    let adm_pick = Arc::clone(&admitted);
    let lim_pick = Arc::clone(&limits);
    let _hook = on_worker_load(move |w| {
        if w.url() == p0_url && p0_cb.fetch_add(1, SeqCst) == 1 {
            let booked = adm_pick.record(Key::Seed(4), &lim_pick, part(2), FIRST, &p0_target);
            pick_booked_cb.store(booked, SeqCst);
            lim_pick.unbook(FIRST);
        }
    });

    let outcome = limits.put_out_checked((-10, false), Some((part(3), FIRST | DECODES)), true);
    drop(_hook);
    assert!(look_ran.load(SeqCst), "between-look callback must run");
    assert!(
        look_booked.load(SeqCst),
        "between-look booking of p1 must succeed"
    );
    assert_eq!(
        p0_reads.load(SeqCst),
        1,
        "before-scan lacking_checked must prevent the second untaken() scan on p0"
    );
    assert!(!pick_booked.load(SeqCst));
    assert!(
        matches!(outcome, PutOut::None),
        "PD preemption must not evict decode when pick consumes prefill room between reads: {outcome:?}"
    );

    // Healthy case: once p1 opens and no turn is out, a 3-token PD arrival evicts the decode victim.
    admitted.unbook(Key::Seed(3), FIRST);
    limits.unbook(FIRST);
    let healthy = limits.put_out_checked((-10, false), Some((part(3), FIRST | DECODES)), true);
    assert!(
        matches!(healthy, PutOut::Evicted(-100)),
        "healthy PD preemption must evict decode victim when prefill has room: {healthy:?}"
    );
    drop(listed);
    admitted.unbook(Key::Seed(1), FIRST);
    admitted.unbook(Key::Seed(2), DECODES);
}

#[test]
fn gone_brackets_retirement_marks_with_odd_then_even_restating_generation() {
    use super::super::{RETIRED, UNCOUNTED};

    let (room, member, _start) = single(measure::sizing(COUNT_ONLY), vec![live(0, 2.0)], 0);
    let before = member.load.restating.load(SeqCst);
    assert_eq!(before & 1, 0, "restating starts even");

    let observed_odd = Arc::new(AtomicBool::new(false));
    let reader_rejected = Arc::new(AtomicBool::new(false));
    let odd_cb = Arc::clone(&observed_odd);
    let rej_cb = Arc::clone(&reader_rejected);
    let limits_cb = Arc::clone(&room.load_limits);
    let target_ptr = Arc::as_ptr(&member.load).addr();
    let _hook = on_mark_load(move |load, marks| {
        if std::ptr::from_ref(load).addr() == target_ptr && marks & RETIRED != 0 {
            let over = load.over.load(SeqCst);
            assert_eq!(
                over & (UNCOUNTED | RETIRED),
                UNCOUNTED | RETIRED,
                "retirement bits must already be published at the mark checkpoint"
            );
            let during = load.restating.load(SeqCst);
            assert_eq!(
                during,
                before.wrapping_add(1),
                "restating must be odd while retirement marks are published (before={before}, during={during})"
            );
            odd_cb.store(true, SeqCst);
            let accepted = limits_cb.takes_for_test(load, 0, (0, Part::default()), false, None);
            assert!(
                !accepted,
                "reader sampling during retirement turn must reject"
            );
            rej_cb.store(true, SeqCst);
        }
    });

    member.gone();

    assert!(
        observed_odd.load(SeqCst),
        "mark checkpoint must have run during gone()"
    );
    assert!(reader_rejected.load(SeqCst));
    let after = member.load.restating.load(SeqCst);
    assert_eq!(
        after,
        before.wrapping_add(2),
        "restating must finish even at before + 2 after gone()"
    );
}

#[test]
fn room_on_closes_finite_in_flight_rule_on_load_panic() {
    use super::super::{booked::Measure, uncounted_bit, DeferredPayloads, LoadDefer};
    use crate::{
        engine::{records::WorkerVerdict, view::Role},
        stages::cost_terms::LoadField,
    };

    let banded = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 80,
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let cases = [
        (
            "plain",
            measure::sizing(COUNT_ONLY),
            false,
            false,
            1,
            over_bit(0, 0),
        ),
        (
            "mixed",
            measure::sizing(COUNT_ONLY),
            true,
            false,
            1,
            over_bit(0, 0),
        ),
        (
            "banded-uncounted",
            banded,
            false,
            true,
            2,
            over_bit(0, 0) | over_bit(0, 1),
        ),
    ];
    for (label, hold, mixed_request, with_uncounted, levels, rule0_bits) in cases {
        let raw_url = "http://user:secret@10.0.0.1:8000/v1?token=topsecret";
        let w0 = ready_worker(raw_url, MODEL);
        let redacted = w0.redacted_url().to_owned();
        let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let mut rule0 = live(0, if mixed_request { 1000.0 } else { 2.0 });
        if mixed_request {
            rule0.terms.in_flight = 100.0;
            rule0.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
        }
        let mut rules = vec![rule0];
        if with_uncounted {
            let mut report_only =
                load_limit(&[(CostTerm::Load(LoadField::Running), 1.0)], 10.0, None);
            report_only.index = 1;
            rules.push(report_only);
        }
        let mut admitted = Admitted::new(1);
        admitted.admit("batch", (i32::MIN, -1), rules, hold, [0]);
        let load_limits = admitted.load_limits(0, MODEL).expect("admission on");
        let ids = vec![worker_id(&*w0)];
        let room = Room {
            admitted,
            load_limits,
            clock: DecisionClock::new(),
            workers,
            ids,
        };
        let start = Instant::now();
        if with_uncounted {
            room.staffed(&Arc::new(LoadSnapshot::default()), start);
        } else {
            room.staffed(&room.loads(&[(0, 0)], start), start);
        }
        let member = room
            .admitted
            .member_of(&room.load_limits, 0, (room.ids[0], 0))
            .expect("worker registered on room");
        if with_uncounted {
            assert_ne!(member.load.over.load(SeqCst) & uncounted_bit(1), 0);
        }
        assert_eq!(member.load.over.load(SeqCst) & rule0_bits, 0);
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));

        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            calls_cb.fetch_add(1, SeqCst);
            if armed_cb.load(SeqCst) {
                panic_any("worker load panics inside room_on");
            }
        });
        let mut measured = Measure::NONE;
        let output = logged(|| {
            let mut payloads = DeferredPayloads::default();
            let _defer = LoadDefer::enter(&mut payloads);
            measured = room.load_limits.measure(levels - 1);
        });
        assert_eq!(calls.load(SeqCst), 1);
        assert_eq!(
            measured,
            Measure::FULL,
            "{label}: measure must return FULL when sole worker panics in room_on"
        );
        assert!(member.load.load_panicked.load(SeqCst));
        assert_eq!(
            member.load.over.load(SeqCst) & rule0_bits,
            rule0_bits,
            "{label}: finite candidate.in_flight marks must close immediately on room_on panic"
        );
        assert!(room.overloaded(0));
        assert!(
            (0..levels).all(|level| !room.load_limits.open_at(level)),
            "{label}: every band level must close immediately after room_on panic"
        );
        assert!(!room.load_limits.book(Part::default(), FIRST));
        if mixed_request {
            assert_eq!(member.load.stated[0].room(0), f64::NEG_INFINITY);
            assert_eq!(
                room.admitted
                    .verdicts(&room.load_limits, None)
                    .for_request(1, 0)
                    .overloaded(Role::Single, (room.ids[0], 0)),
                Some(true)
            );
        }
        let warns: Vec<_> = output
            .lines()
            .filter(|line| line.contains("a worker's load read panicked"))
            .collect();
        assert_eq!(
            warns.len(),
            1,
            "{label}: room_on panic must warn once per episode: {output}"
        );
        assert!(warns[0].contains(&redacted));
        assert!(!output.contains("secret") && !output.contains("topsecret"));

        armed.store(false, SeqCst);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
        assert_eq!(member.load.over.load(SeqCst) & rule0_bits, 0);
        assert!(!member.load.load_panicked.load(SeqCst));
        assert!((0..levels).all(|level| room.load_limits.open_at(level)));
        if mixed_request {
            assert!(member.load.stated[0].room(0).is_finite());
        }
        assert!(room.load_limits.book(Part::default(), FIRST));
        room.load_limits.unbook(FIRST);
    }
}

#[test]
fn room_on_excludes_panicked_worker_stale_request_room_from_two_worker_measure() {
    use super::super::{DeferredPayloads, LoadDefer};

    let mut mixed = live(0, 1000.0);
    mixed.terms.in_flight = 100.0;
    mixed.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let room = room_holding(measure::sizing(COUNT_ONLY), |_| vec![mixed], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let m0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("w0");
    let m1 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[1], 0))
        .expect("w1");
    let w1_guards: Vec<_> = (0..8)
        .map(|_| Placed::from(Arc::clone(&room.workers[1])).guard(None))
        .collect();
    assert!(m0.load.stated[0].room(0) > 900.0);
    assert!(m1.load.stated[0].room(0) < 250.0);
    let w0_url = room.workers[0].url().to_owned();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == w0_url {
            panic_any("w0 panics in two-worker mixed room_on");
        }
    });
    let measured = {
        let mut payloads = DeferredPayloads::default();
        let _defer = LoadDefer::enter(&mut payloads);
        room.load_limits.measure(0)
    };
    assert_ne!(m0.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(m0.load.stated[0].room(0), f64::NEG_INFINITY);
    assert_eq!(m1.load.over.load(SeqCst), 0);
    assert!(
        measured.request_room > 0.0 && measured.request_room < 250.0,
        "panicked w0's stale request_room must not pollute measure over healthy w1: {measured:?}"
    );
    assert!(room.load_limits.open());
    drop(_hook);
    drop(w1_guards);
}

#[test]
fn room_on_load_panic_defers_reentrant_payload_drop_past_sizing_lock() {
    use super::super::{booked::Measure, DeferredPayloads, LoadDefer, RETIRED};

    struct GoneOnDrop {
        member: Arc<Since>,
        dropped: Arc<AtomicBool>,
    }
    impl Drop for GoneOnDrop {
        fn drop(&mut self) {
            self.member.gone();
            self.dropped.store(true, SeqCst);
        }
    }

    let (room, member, _) = single(measure::sizing(COUNT_ONLY), vec![live(0, 10.0)], 0);
    let room = Arc::new(room);
    let dropped = Arc::new(AtomicBool::new(false));
    let (done_tx, done_rx) = mpsc::channel();
    let room_bg = Arc::clone(&room);
    let member_bg = Arc::clone(&member);
    let dropped_bg = Arc::clone(&dropped);
    let handle = thread::spawn(move || {
        let fire = Arc::new(AtomicBool::new(true));
        let member_cb = Arc::clone(&member_bg);
        let dropped_cb = Arc::clone(&dropped_bg);
        let _hook = on_worker_load(move |_| {
            if fire.swap(false, SeqCst) {
                panic_any(GoneOnDrop {
                    member: Arc::clone(&member_cb),
                    dropped: Arc::clone(&dropped_cb),
                });
            }
        });
        let measured = {
            let mut payloads = DeferredPayloads::default();
            let _defer = LoadDefer::enter(&mut payloads);
            room_bg.load_limits.measure(0)
        };
        let _ = done_tx.send(measured);
    });
    let measured = done_rx
        .recv_timeout(STUCK)
        .expect("room_on panic under LoadDefer must not deadlock Sizing::inner on payload drop");
    handle.join().expect("room_on LoadDefer thread completed");
    assert_eq!(measured, Measure::FULL);
    assert!(dropped.load(SeqCst));
    assert_ne!(member.load.over.load(SeqCst) & RETIRED, 0);
    assert!(!room.load_limits.open());
}

fn sized_queue_engine(order: &str, rules: serde_json::Value) -> &'static InProcess {
    use serde_json::json;

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        stages::registry::StageRegistry,
    };

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "random"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": { "single": rules },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 4,
                        "timeout_ms": 60_000,
                        "order": order
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid sized queue policy spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
    Box::leak(Box::new(InProcess::new(applied)))
}

#[test]
fn first_fit_queue_closes_panicking_worker_inside_room_on() {
    use serde_json::json;

    use crate::{
        engine::{
            decision_engine::DecisionEngine,
            in_process::{lists::PublishedList, WorkerLists},
            records::WorkerVerdict,
            view::Role,
            PlaceRequest, Prompt, Unplaced,
        },
        tracking::{lease::ReleaseReason, placement::Placement},
    };

    let engine = sized_queue_engine(
        "first-fit",
        json!([
            { "limit": 100, "reopen_at_percent": 100, "metrics": [{ "name": "sent.tokens" }] },
            { "limit": 10, "reopen_at_percent": 100, "metrics": [{ "name": "candidate.in_flight" }] }
        ]),
    );
    let w0: Arc<dyn Worker> = ready_worker("http://ff-w0:8000", MODEL);
    let w1: Arc<dyn Worker> = ready_worker("http://ff-w1:8000", MODEL);
    let id0 = worker_id(&*w0);
    let id1 = worker_id(&*w1);
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let tokens80 = vec![1_u32; 80];
    let tokens10 = vec![1_u32; 10];
    let place = |tokens: &[u32], ticket| {
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        req.priority = -10;
        req.ticket = ticket;
        req.prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        engine.place(&req).map(Placement::kept)
    };
    let prime = place(&tokens10, None).expect("prime staffs both first-fit workers");
    drop(prime);
    let (admitted, limits) = engine.with_spec(|spec| {
        let admitted = Arc::clone(spec.engine().admitted().expect("admitted"));
        let limits = admitted.load_limits(0, MODEL).expect("load limits");
        (admitted, limits)
    });
    let m0 = admitted
        .member_of(&limits, 0, (id0, 0))
        .expect("ff_w0 member");
    let m1 = admitted
        .member_of(&limits, 0, (id1, 0))
        .expect("ff_w1 member");
    let t0 = Target {
        id: id0,
        ..Target::default()
    };
    let t1_target = Target {
        id: id1,
        ..Target::default()
    };
    let tok = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    assert!(admitted.record(Key::Seed(101), &limits, tok(50), FIRST, &t0));
    assert!(admitted.record(Key::Seed(102), &limits, tok(50), FIRST, &t0));
    assert!(admitted.record(Key::Seed(103), &limits, tok(50), FIRST, &t1_target));
    assert!(admitted.record(Key::Seed(104), &limits, tok(50), FIRST, &t1_target));
    assert!(!limits.open());
    let Err(Unplaced::Held(t1)) = place(&tokens80, None) else {
        panic!("first-fit: 80-token arrival must queue when both workers are full");
    };
    let Err(Unplaced::Held(t2)) = place(&tokens10, None) else {
        panic!("first-fit: 10-token t2 must queue behind t1");
    };
    let Err(Unplaced::Held(t3)) = place(&tokens10, None) else {
        panic!("first-fit: 10-token t3 must queue behind t2");
    };

    admitted.unbook(Key::Seed(102), FIRST);
    admitted.unbook(Key::Seed(104), FIRST);
    assert_eq!(m0.load.over.load(SeqCst), 0);
    assert_eq!(m1.load.over.load(SeqCst), 0);
    let w1_url = w1.url().to_owned();
    let armed = Arc::new(AtomicBool::new(true));
    let panicked = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let panicked_cb = Arc::clone(&panicked);
    let m1_cb = Arc::clone(&m1);
    let _hook = on_worker_load(move |worker| {
        if worker.url() == w1_url
            && armed_cb.load(SeqCst)
            && !m1_cb.load.judging.is_locked()
            && m1_cb.load.restating.load(SeqCst) & 1 == 0
        {
            panicked_cb.fetch_add(1, SeqCst);
            panic_any("ff_w1 panics inside first-fit room_on");
        }
    });
    engine.sweep(Instant::now() + Duration::from_secs(1));

    assert_eq!(
        panicked.load(SeqCst),
        1,
        "first-fit: sweep wake must panic on ff_w1 inside room_on"
    );
    assert!(m1.load.load_panicked.load(SeqCst));
    assert_ne!(
        m1.load.over.load(SeqCst) & over_bit(1, 0),
        0,
        "first-fit: finite candidate.in_flight rule on ff_w1 must close when room_on panics"
    );
    assert_eq!(m0.load.over.load(SeqCst), 0);
    assert!(
        !limits.open(),
        "first-fit: room must have zero free workers beyond t2's turn after ff_w1 panics"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-10))
            .overloaded(Role::Single, (id1, 0)),
        Some(true),
        "first-fit: verdicts must report panicked ff_w1 overloaded"
    );
    let Err(Unplaced::Held(_)) = place(&tokens10, Some(t3)) else {
        panic!("first-fit: t3 must NOT be granted a second turn after ff_w1 panicked in room_on");
    };
    let p_t2 = place(&tokens10, Some(t2)).expect("first-fit: t2 places on healthy ff_w0");

    armed.store(false, SeqCst);
    drop(_hook);
    engine.sweep(Instant::now() + Duration::from_secs(2));
    assert!(!m1.load.load_panicked.load(SeqCst));
    assert_eq!(m1.load.over.load(SeqCst), 0);
    let p_t3 = place(&tokens10, Some(t3)).expect("first-fit: t3 places after ff_w1 recovers");
    engine.give_up(t1, ReleaseReason::ClientGone);
    drop((p_t2, p_t3));
    admitted.unbook(Key::Seed(101), FIRST);
    admitted.unbook(Key::Seed(103), FIRST);
}

#[test]
fn best_fit_queue_closes_panicking_worker_inside_room_on() {
    use serde_json::json;

    use crate::{
        engine::{
            decision_engine::DecisionEngine,
            in_process::{lists::PublishedList, WorkerLists},
            records::WorkerVerdict,
            view::Role,
            PlaceRequest, Prompt, Unplaced,
        },
        tracking::{lease::ReleaseReason, placement::Placement},
    };

    let engine = sized_queue_engine(
        "best-fit",
        json!([
            { "limit": 2, "reopen_at_percent": 100, "metrics": [{ "name": "candidate.in_flight" }] }
        ]),
    );
    let w0: Arc<dyn Worker> = without_runtime_state(ready_worker("http://bf-w0:8000", MODEL));
    let w1: Arc<dyn Worker> = without_runtime_state(ready_worker("http://bf-w1:8000", MODEL));
    let id0 = worker_id(&*w0);
    let id1 = worker_id(&*w1);
    let members = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let tokens10 = vec![1_u32; 10];
    let place = |tokens: &[u32], ticket| {
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        req.priority = -10;
        req.ticket = ticket;
        req.prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        engine.place(&req).map(Placement::kept)
    };
    let prime = place(&tokens10, None).expect("prime staffs both best-fit workers");
    drop(prime);
    let (admitted, limits) = engine.with_spec(|spec| {
        let admitted = Arc::clone(spec.engine().admitted().expect("admitted"));
        let limits = admitted.load_limits(0, MODEL).expect("load limits");
        (admitted, limits)
    });
    let m0 = admitted
        .member_of(&limits, 0, (id0, 0))
        .expect("bf_w0 member");
    let m1 = admitted
        .member_of(&limits, 0, (id1, 0))
        .expect("bf_w1 member");
    let g0a = Placed::from(Arc::clone(&w0)).guard(None);
    let g0b = Placed::from(Arc::clone(&w0)).guard(None);
    let g1a = Placed::from(Arc::clone(&w1)).guard(None);
    let g1b = Placed::from(Arc::clone(&w1)).guard(None);
    engine.sweep(Instant::now() + Duration::from_secs(1));
    assert!(!limits.open());
    let Err(Unplaced::Held(bt1)) = place(&tokens10, None) else {
        panic!("best-fit: bt1 must queue when both workers are full");
    };
    let Err(Unplaced::Held(bt2)) = place(&tokens10, None) else {
        panic!("best-fit: bt2 must queue behind bt1");
    };
    let Err(Unplaced::Held(bt3)) = place(&tokens10, None) else {
        panic!("best-fit: bt3 must queue behind bt2");
    };

    drop((g0b, g1b));
    let w1_url = w1.url().to_owned();
    let armed = Arc::new(AtomicBool::new(true));
    let w1_calls = Arc::new(AtomicUsize::new(0));
    let panicked = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let w1_calls_cb = Arc::clone(&w1_calls);
    let panicked_cb = Arc::clone(&panicked);
    let m1_cb = Arc::clone(&m1);
    let _hook = on_worker_load(move |worker| {
        if worker.url() == w1_url
            && armed_cb.load(SeqCst)
            && !m1_cb.load.judging.is_locked()
            && m1_cb.load.restating.load(SeqCst) & 1 == 0
            && w1_calls_cb.fetch_add(1, SeqCst) == 1
        {
            panicked_cb.fetch_add(1, SeqCst);
            panic_any("bf_w1 panics inside best-fit second room_on pass");
        }
    });
    engine.sweep(Instant::now() + Duration::from_secs(2));

    assert_eq!(
        panicked.load(SeqCst),
        1,
        "best-fit: second BestFit::next measure must panic on bf_w1"
    );
    assert!(m1.load.load_panicked.load(SeqCst));
    assert_ne!(
        m1.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "best-fit: bf_w1 must close immediately when room_on panics"
    );
    assert_eq!(m0.load.over.load(SeqCst), 0);
    assert!(
        !limits.open(),
        "best-fit: room must have zero remaining free workers beyond bt1's turn"
    );
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-10))
            .overloaded(Role::Single, (id1, 0)),
        Some(true)
    );
    let Err(Unplaced::Held(_)) = place(&tokens10, Some(bt2)) else {
        panic!("best-fit: bt2 must NOT be granted a second turn after bf_w1 panicked in room_on");
    };
    let p_bt1 = place(&tokens10, Some(bt1)).expect("best-fit: bt1 places on healthy bf_w0");

    armed.store(false, SeqCst);
    drop(_hook);
    engine.sweep(Instant::now() + Duration::from_secs(3));
    assert!(!m1.load.load_panicked.load(SeqCst));
    assert_eq!(m1.load.over.load(SeqCst), 0);
    let p_bt2 = place(&tokens10, Some(bt2)).expect("best-fit: bt2 places after bf_w1 recovers");
    engine.give_up(bt3, ReleaseReason::ClientGone);
    drop((p_bt1, p_bt2, g0a, g1a));
}

fn pd_preempt_entries() -> BandEntries {
    use crate::document::spec::QueuePreemptible;

    BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        },
        BandTerms {
            bands: (-100, -11),
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ])
}

fn banded_preempt_hold() -> Hold {
    use crate::document::spec::QueuePreemptible;

    Hold {
        entries: BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                limit_percent: 100,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-50, -11),
                limit_percent: 50,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-100, -51),
                limit_percent: 50,
                ..BandTerms::default()
            },
        ])
        .putting_out([
            (false, QueuePreemptible::Never),
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]),
        ..COUNT_ONLY
    }
}

#[test]
fn reopens_closes_finite_in_flight_rule_on_pd_load_panic() {
    use super::super::{
        booked::DECODES,
        put_out::{Carried, PutOut},
    };
    use crate::engine::{decision::Pair, records::WorkerVerdict, view::Role};

    let part = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    for (panic_call, mixed_request) in [(0, false), (1, false), (2, false), (3, false), (0, true)] {
        let mut p_tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, None);
        p_tokens.index = 0;
        p_tokens.role = "prefill";
        let mut p_if = live(1, if mixed_request { 1000.0 } else { 10.0 });
        p_if.role = "prefill";
        if mixed_request {
            p_if.terms.in_flight = 100.0;
            p_if.request_terms = super::super::RequestTerms {
                prompt: 1.0,
                output: 0.0,
            };
        }
        let d_rule = LoadLimitRule {
            index: 2,
            role: "decode",
            pool: 1,
            ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
        };
        let mut admitted = Admitted::new(1);
        admitted.admit(
            "batch",
            (-100, -1),
            vec![p_tokens, p_if, d_rule],
            Hold {
                entries: pd_preempt_entries(),
                ..COUNT_ONLY
            },
            [0],
        );
        let limits = admitted.load_limits(0, MODEL).expect("admission on");
        let clock = DecisionClock::new();
        let start = Instant::now();
        let p0 = ready_worker(
            "http://user:secret@prefill-0:8000/v1?token=topsecret",
            MODEL,
        );
        let redacted = p0.redacted_url().to_owned();
        let d0 = ready_worker("http://decode-0:8000", MODEL);
        let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
        let p_ids = vec![worker_id(&*p0)];
        let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
        let d_ids = vec![worker_id(&*d0)];
        let loads = Arc::new(LoadSnapshot::default());
        admitted.staffed(
            &limits,
            0,
            (&p_workers, &p_ids, None),
            Some(&loads),
            &clock,
            start,
        );
        admitted.staffed(
            &limits,
            1,
            (&d_workers, &d_ids, None),
            Some(&loads),
            &clock,
            start,
        );
        let p0_member = admitted
            .member_of(&limits, 0, (p_ids[0], 0))
            .expect("prefill member");
        let pair_target = Target {
            id: p_ids[0],
            pair: Some(Pair {
                decode_id: d_ids[0],
                ..Pair::default()
            }),
            ..Target::default()
        };
        assert!(admitted.record(
            Key::Seed(1),
            &limits,
            part(8),
            FIRST | DECODES,
            &pair_target
        ));
        let listed = admitted
            .list_placed(
                &limits,
                (part(8), FIRST | DECODES, -100),
                &pair_target,
                Carried::default(),
            )
            .expect("pair victim listed");
        listed.guard_added();
        assert_eq!(p0_member.load.over.load(SeqCst), 0);
        assert_eq!(limits.lacking_checked(0), (DECODES, false));

        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let armed_cb = Arc::clone(&armed);
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            if calls_cb.fetch_add(1, SeqCst) == panic_call && armed_cb.load(SeqCst) {
                panic_any("prefill load panics inside reopens");
            }
        });
        let mut outcome = PutOut::OffPath;
        let output = logged(|| {
            outcome = limits.put_out_checked((-10, false), Some((part(5), FIRST | DECODES)), true);
        });
        assert_eq!(calls.load(SeqCst), panic_call + 1);
        assert!(
            matches!(outcome, PutOut::None),
            "call={panic_call}, mixed={mixed_request}: reopens panic must not evict: {outcome:?}"
        );
        assert!(p0_member.load.load_panicked.load(SeqCst));
        assert_eq!(
            p0_member.load.over.load(SeqCst) & over_bit(1, 0),
            over_bit(1, 0),
            "call={panic_call}, mixed={mixed_request}: finite candidate.in_flight rule must close"
        );
        assert_eq!(
            limits.lacking_checked(0),
            (FIRST | DECODES, false),
            "call={panic_call}, mixed={mixed_request}: prefill pool must close immediately"
        );
        assert_eq!(
            admitted
                .verdicts(&limits, Some(-10))
                .overloaded(Role::Prefill, (p_ids[0], 0)),
            Some(true)
        );
        if mixed_request {
            assert_eq!(p0_member.load.stated[1].room(0), f64::NEG_INFINITY);
        }
        let warns: Vec<_> = output
            .lines()
            .filter(|line| line.contains("a worker's load read panicked"))
            .collect();
        assert_eq!(warns.len(), 1, "reopens panic must warn once: {output}");
        assert!(warns[0].contains(&redacted));
        assert!(!output.contains("secret") && !output.contains("topsecret"));

        armed.store(false, SeqCst);
        admitted.swept(&clock, start + Duration::from_secs(1));
        assert_eq!(p0_member.load.over.load(SeqCst), 0);
        assert!(!p0_member.load.load_panicked.load(SeqCst));
        assert_eq!(limits.lacking_checked(0), (DECODES, false));
        if mixed_request {
            assert!(p0_member.load.stated[1].room(0).is_finite());
        }
        drop(listed);
        admitted.unbook(Key::Seed(1), FIRST | DECODES);
    }
}

#[test]
fn reopens_aborts_pd_eviction_when_serves_panic_exhausts_prefill_room() {
    use super::super::{
        booked::DECODES,
        put_out::{Carried, PutOut},
    };
    use crate::engine::decision::Pair;

    let part = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let mut p_tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, None);
    p_tokens.index = 0;
    p_tokens.role = "prefill";
    let mut p_if = live(1, 10.0);
    p_if.role = "prefill";
    let d_rule = LoadLimitRule {
        index: 2,
        role: "decode",
        pool: 1,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (-100, -1),
        vec![p_tokens, p_if, d_rule],
        Hold {
            entries: pd_preempt_entries(),
            ..COUNT_ONLY
        },
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("admission on");
    let clock = DecisionClock::new();
    let start = Instant::now();
    let p0 = ready_worker("http://prefill-0:8000", MODEL);
    let p1 = ready_worker("http://prefill-1:8000", MODEL);
    let d0 = ready_worker("http://decode-0:8000", MODEL);
    let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let p_ids = vec![worker_id(&*p0), worker_id(&*p1)];
    let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let d_ids = vec![worker_id(&*d0)];
    let loads = Arc::new(LoadSnapshot::default());
    admitted.staffed(
        &limits,
        0,
        (&p_workers, &p_ids, None),
        Some(&loads),
        &clock,
        start,
    );
    admitted.staffed(
        &limits,
        1,
        (&d_workers, &d_ids, None),
        Some(&loads),
        &clock,
        start,
    );
    let p0_member = admitted
        .member_of(&limits, 0, (p_ids[0], 0))
        .expect("p0 member");
    let t_p0 = Target {
        id: p_ids[0],
        pair: Some(Pair {
            decode_id: d_ids[0],
            ..Pair::default()
        }),
        ..Target::default()
    };
    let t_p1 = Target {
        id: p_ids[1],
        pair: Some(Pair {
            decode_id: d_ids[0],
            ..Pair::default()
        }),
        ..Target::default()
    };
    assert!(limits.book(part(0), FIRST));
    assert!(admitted.record(Key::Seed(1), &limits, part(8), FIRST | DECODES, &t_p1));
    assert!(admitted.record(Key::Seed(2), &limits, part(8), FIRST, &t_p0));
    let v1 = admitted
        .list_placed(
            &limits,
            (part(8), FIRST | DECODES, -100),
            &t_p1,
            Carried::default(),
        )
        .expect("v1 listed");
    v1.guard_added();
    let v0 = admitted
        .list_placed(
            &limits,
            (part(8), FIRST | DECODES, -100),
            &t_p0,
            Carried::default(),
        )
        .expect("v0 listed");
    v0.guard_added();
    let p0_url = p0.url().to_owned();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == p0_url {
            panic_any("p0 panics in serves while p1 stays healthy");
        }
    });
    let aborted = limits.put_out_checked((-10, false), Some((part(5), FIRST | DECODES)), true);
    assert!(
        matches!(aborted, PutOut::None),
        "closing p0 in serves must exhaust prefill free <= turns_out and abort eviction: {aborted:?}"
    );
    assert_ne!(p0_member.load.over.load(SeqCst) & over_bit(1, 0), 0);
    drop(_hook);
    limits.unbook(FIRST);
    admitted.swept(&clock, start + Duration::from_secs(1));
    let healthy = limits.put_out_checked((-10, false), Some((part(5), FIRST | DECODES)), true);
    assert!(
        matches!(healthy, PutOut::Evicted(-100)),
        "healthy reopens must still evict once capacity recovers: {healthy:?}"
    );
    drop((v0, v1));
    admitted.unbook(Key::Seed(1), FIRST | DECODES);
    admitted.unbook(Key::Seed(2), FIRST);
}

#[test]
fn reopens_aborts_pd_eviction_when_holds_free_probe_panic_exhausts_prefill_room() {
    use super::super::{
        booked::DECODES,
        put_out::{Carried, PutOut},
    };
    use crate::engine::decision::Pair;

    let part = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    let mut p_tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, None);
    p_tokens.index = 0;
    p_tokens.role = "prefill";
    let mut p_if = live(1, 10.0);
    p_if.role = "prefill";
    let d_rule = LoadLimitRule {
        index: 2,
        role: "decode",
        pool: 1,
        reopen: 25,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, None)
    };
    let mut admitted = Admitted::new(1);
    admitted.admit(
        "batch",
        (-100, -1),
        vec![p_tokens, p_if, d_rule],
        Hold {
            entries: pd_preempt_entries(),
            ..COUNT_ONLY
        },
        [0],
    );
    let limits = admitted.load_limits(0, MODEL).expect("admission on");
    let clock = DecisionClock::new();
    let start = Instant::now();
    let p0 = ready_worker("http://prefill-0:8000", MODEL);
    let p1 = ready_worker("http://prefill-1:8000", MODEL);
    let d0 = ready_worker("http://decode-0:8000", MODEL);
    let d1 = ready_worker("http://decode-1:8000", MODEL);
    let p_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0), Arc::clone(&p1)]);
    let p_ids = vec![worker_id(&*p0), worker_id(&*p1)];
    let d_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0), Arc::clone(&d1)]);
    let d_ids = vec![worker_id(&*d0), worker_id(&*d1)];
    let loads = Arc::new(LoadSnapshot::default());
    admitted.staffed(
        &limits,
        0,
        (&p_workers, &p_ids, None),
        Some(&loads),
        &clock,
        start,
    );
    admitted.staffed(
        &limits,
        1,
        (&d_workers, &d_ids, None),
        Some(&loads),
        &clock,
        start,
    );
    let admitted = Arc::new(admitted);
    let p0_member = admitted
        .member_of(&limits, 0, (p_ids[0], 0))
        .expect("p0 member");
    let t_p0 = Target {
        id: p_ids[0],
        pair: Some(Pair {
            decode_id: d_ids[0],
            ..Pair::default()
        }),
        ..Target::default()
    };
    let t_p1 = Target {
        id: p_ids[1],
        pair: Some(Pair {
            decode_id: d_ids[1],
            ..Pair::default()
        }),
        ..Target::default()
    };
    assert!(limits.book(part(0), FIRST));
    assert!(admitted.record(Key::Seed(1), &limits, part(2), FIRST | DECODES, &t_p0));
    for seed in 2..=4 {
        assert!(admitted.record(Key::Seed(seed), &limits, part(0), DECODES, &t_p0));
    }
    admitted.unbook(Key::Seed(3), DECODES);
    admitted.unbook(Key::Seed(4), DECODES);
    assert!(admitted.record(Key::Seed(5), &limits, part(8), FIRST | DECODES, &t_p1));
    for seed in 6..=8 {
        assert!(admitted.record(Key::Seed(seed), &limits, part(0), DECODES, &t_p1));
    }
    admitted.unbook(Key::Seed(8), DECODES);
    assert_eq!(limits.lacking_checked(0), (DECODES, false));

    let v0 = admitted
        .list_placed(
            &limits,
            (part(2), FIRST | DECODES, -100),
            &t_p0,
            Carried::default(),
        )
        .expect("v0 listed");
    v0.guard_added();
    let v1 = admitted
        .list_placed(
            &limits,
            (part(8), FIRST | DECODES, -100),
            &t_p1,
            Carried::default(),
        )
        .expect("v1 listed");
    v1.guard_added();

    let panic_p0 = Arc::new(AtomicBool::new(false));
    let panic_arm = Arc::clone(&panic_p0);
    let admitted_look = Arc::clone(&admitted);
    let limits_look = Arc::clone(&limits);
    look::at_the_look(move || {
        assert!(admitted_look.record(Key::Seed(9), &limits_look, part(6), FIRST, &t_p0));
        panic_arm.store(true, SeqCst);
    });
    let p0_url = p0.url().to_owned();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == p0_url && panic_p0.load(SeqCst) {
            panic_any("p0 panics during holds free probe while p1 stays healthy");
        }
    });

    let aborted = limits.put_out_checked((-10, false), Some((part(5), FIRST | DECODES)), true);
    assert!(
        matches!(aborted, PutOut::None),
        "closing p0 in holds free probe must exhaust prefill room and abort eviction: {aborted:?}"
    );
    assert!(p0_member.load.load_panicked.load(SeqCst));
    assert_ne!(p0_member.load.over.load(SeqCst) & over_bit(1, 0), 0);
    assert_eq!(limits.lacking_checked(0), (FIRST | DECODES, false));
    assert!(
        limits.put_out_list().expect("list").commit(&v1),
        "v1 must stay listed when holds free probe panic closes prefill pool"
    );
    drop((_hook, v0, v1));
    limits.unbook(FIRST);
    admitted.unbook(Key::Seed(1), FIRST | DECODES);
    admitted.unbook(Key::Seed(2), DECODES);
    admitted.unbook(Key::Seed(5), FIRST | DECODES);
    admitted.unbook(Key::Seed(6), DECODES);
    admitted.unbook(Key::Seed(7), DECODES);
    admitted.unbook(Key::Seed(9), FIRST);
}

#[test]
fn reopens_panic_on_unbounded_only_in_flight_rule_leaves_rule_unmarked() {
    use super::super::put_out::{Carried, PutOut};

    for panic_call in [0, 3] {
        let (room, member, _) = single(
            Hold {
                entries: pd_preempt_entries(),
                ..COUNT_ONLY
            },
            vec![
                load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, None),
                unbound_running_window(1),
            ],
            0,
        );
        assert!(room.pick(1, 0, Part::default()));
        assert_eq!(member.load.over.load(SeqCst), over_bit(0, 0));
        let target = Target {
            id: room.ids[0],
            ..Target::default()
        };
        let listed = room
            .admitted
            .list_placed(
                &room.load_limits,
                (Part::default(), FIRST, -100),
                &target,
                Carried::default(),
            )
            .expect("unbounded victim listed");
        listed.guard_added();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let _hook = on_worker_load(move |_| {
            if calls_cb.fetch_add(1, SeqCst) == panic_call {
                panic_any("unbounded in-flight load panics inside reopens");
            }
        });
        let outcome = room.load_limits.put_out_checked((-10, false), None, true);
        assert_eq!(calls.load(SeqCst), panic_call + 1);
        assert!(
            matches!(outcome, PutOut::None),
            "call={panic_call}: reopens panic must not evict: {outcome:?}"
        );
        assert!(member.load.load_panicked.load(SeqCst));
        assert_eq!(
            member.load.over.load(SeqCst),
            over_bit(0, 0),
            "call={panic_call}: unbounded-only candidate.in_flight panic must not mark unbound rule"
        );
        drop((_hook, listed));
        room.admitted.unbook(Key::Seed(1), FIRST);
    }
}

#[test]
fn reopens_panic_on_lower_band_closes_open_higher_band() {
    use super::super::put_out::{Carried, PutOut};
    use crate::engine::{records::WorkerVerdict, view::Role};

    let mut rule0 = live(0, 10.0);
    rule0.reopen = 100;
    let (room, member, start) = single(banded_preempt_hold(), vec![rule0], 0);
    let guards: Vec<_> = (0..5)
        .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
        .collect();
    assert_eq!(member.load.over.load(SeqCst), over_bit(0, 1));
    assert!(room.load_limits.open_at(0));
    assert!(!room.load_limits.open_at(1));
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (Part::default(), FIRST, -100),
            &target,
            Carried::default(),
        )
        .expect("low-band victim listed");
    listed.guard_added();

    let armed = Arc::new(AtomicBool::new(true));
    let _hook = panic_load_while(&armed);
    let outcome = room.load_limits.put_out_checked((-20, false), None, true);
    assert!(matches!(outcome, PutOut::None));
    assert!(member.load.load_panicked.load(SeqCst));
    let all_levels = over_bit(0, 0) | over_bit(0, 1);
    assert_eq!(
        member.load.over.load(SeqCst) & all_levels,
        all_levels,
        "reopens panic on lower band must also close open higher band level 0"
    );
    assert!(
        !room.load_limits.open_at(0),
        "higher band level 0 must close immediately after lower-band reopens panic"
    );
    assert_eq!(
        room.admitted
            .verdicts(&room.load_limits, Some(-10))
            .overloaded(Role::Single, (room.ids[0], 0)),
        Some(true)
    );
    armed.store(false, SeqCst);
    drop(_hook);
    drop((listed, guards));
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(!member.load.load_panicked.load(SeqCst));
    assert!(room.load_limits.open_at(0));
    assert!(room.load_limits.open_at(1));
}

#[test]
fn reopens_load_panic_defers_reentrant_shard_drop_past_listed_lock() {
    use super::super::{
        put_out::{Carried, PutOut},
        RETIRED,
    };

    struct ReenterShardOnDrop {
        room: Arc<Room>,
        target: Target,
        at: Instant,
        dropped: Arc<AtomicBool>,
    }
    impl Drop for ReenterShardOnDrop {
        fn drop(&mut self) {
            let extra = self.room.admitted.list_placed(
                &self.room.load_limits,
                (Part::default(), FIRST, -100),
                &self.target,
                Carried::default(),
            );
            drop(extra);
            self.room.admitted.swept(&self.room.clock, self.at);
            self.dropped.store(true, SeqCst);
        }
    }

    let mut rule0 = live(0, 10.0);
    rule0.reopen = 100;
    let (room, member, start) = single(banded_preempt_hold(), vec![rule0], 0);
    let room = Arc::new(room);
    let guards: Vec<_> = (0..5)
        .map(|_| Placed::from(Arc::clone(&room.workers[0])).guard(None))
        .collect();
    assert!(room.load_limits.open_at(0) && !room.load_limits.open_at(1));
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (Part::default(), FIRST, -100),
            &target,
            Carried::default(),
        )
        .expect("low-band victim listed");
    listed.guard_added();

    let dropped = Arc::new(AtomicBool::new(false));
    let (done_tx, done_rx) = mpsc::channel();
    let room_bg = Arc::clone(&room);
    let dropped_bg = Arc::clone(&dropped);
    let handle = thread::spawn(move || {
        let fire = Arc::new(AtomicBool::new(true));
        let room_cb = Arc::clone(&room_bg);
        let dropped_cb = Arc::clone(&dropped_bg);
        let _hook = on_worker_load(move |_| {
            if fire.swap(false, SeqCst) {
                panic_any(ReenterShardOnDrop {
                    room: Arc::clone(&room_cb),
                    target,
                    at: start + Duration::from_secs(1),
                    dropped: Arc::clone(&dropped_cb),
                });
            }
        });
        let outcome = room_bg
            .load_limits
            .put_out_checked((-20, false), None, true);
        let _ = done_tx.send(outcome);
    });
    let outcome = done_rx
        .recv_timeout(STUCK)
        .expect("reopens panic under LoadDefer must not deadlock shard.listed on payload drop");
    handle.join().expect("reopens LoadDefer thread completed");
    assert!(matches!(outcome, PutOut::None));
    assert!(dropped.load(SeqCst));
    assert_eq!(member.load.over.load(SeqCst) & RETIRED, 0);
    drop((listed, guards));
}

#[test]
fn reopens_panic_during_release_deferred_seek_closes_open_higher_band() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Waker},
    };

    use serde_json::json;

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            decision_engine::DecisionEngine,
            in_process::{lists::PublishedList, WorkerLists},
            records::WorkerVerdict,
            view::Role,
            PlaceRequest, Unplaced,
        },
        stages::registry::StageRegistry,
        tracking::lease::ReleaseReason,
    };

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
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "reopen_at_percent": 100,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        { "priority": -1, "size": 4, "timeout_ms": 60_000, "limit_percent": 100 },
                        { "priority": -11, "size": 4, "timeout_ms": 60_000, "limit_percent": 50, "can_preempt": true },
                        { "priority": -51, "size": 4, "timeout_ms": 60_000, "limit_percent": 50, "preemptible": "before_first_byte" }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid banded preemption policy spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let w0: Arc<dyn Worker> = ready_worker("http://rel-w0:8000", MODEL);
    let w1: Arc<dyn Worker> = ready_worker("http://rel-w1:8000", MODEL);
    let id0 = worker_id(&*w0);
    let id1 = worker_id(&*w1);
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let members = PublishedList::new(workers);
    let place_prio = |priority: i32| {
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        req.priority = priority;
        engine.place(&req)
    };
    let mut victims = Vec::new();
    let mut w0_guards = Vec::new();
    let mut w1_guards = Vec::new();
    for _ in 0..2 {
        let w0_before = w0.load();
        let (placed, wait) = engine.preemptible(|| place_prio(-100));
        let mut kept = placed.expect("low-band victim places").kept();
        let guard = kept.guard(None);
        let picked = if w0.load() > w0_before {
            w0.url().to_owned()
        } else {
            w1.url().to_owned()
        };
        victims.push((picked, kept, guard, wait));
    }
    assert_eq!((w0.load(), w1.load()), (1, 1));
    while w0.load() < 5 {
        w0_guards.push(Placed::from(Arc::clone(&w0)).guard(None));
    }
    while w1.load() < 5 {
        w1_guards.push(Placed::from(Arc::clone(&w1)).guard(None));
    }
    let Err(Unplaced::Held(t1)) = place_prio(-20) else {
        panic!("mid-band arrival must queue at 5/10 and evict one low-band victim");
    };
    let Err(Unplaced::Held(t2)) = place_prio(-20) else {
        panic!("second mid-band arrival must queue behind t1");
    };
    let (admitted, limits) = engine.with_spec(|spec| {
        let admitted = Arc::clone(spec.engine().admitted().expect("admitted"));
        let limits = admitted.load_limits(0, MODEL).expect("load limits");
        (admitted, limits)
    });
    assert_eq!(limits.lacking_checked(0), (0, false));
    assert_eq!(limits.lacking_checked(1), (FIRST, false));

    let mut cx = Context::from_waker(Waker::noop());
    let evicted_idx = victims
        .iter()
        .position(|(_, _, _, wait)| {
            wait.as_ref()
                .is_some_and(|w| pin!(w.preempted()).poll(&mut cx).is_ready())
        })
        .expect("t1 must evict one low-band victim");
    let evicted_victim = victims.remove(evicted_idx);
    let other_url = victims[0].0.clone();
    let other_id = if other_url == w0.url() { id0 } else { id1 };
    let other_member = admitted
        .member_of(&limits, 0, (other_id, 0))
        .expect("other worker registered on room");
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-10))
            .overloaded(Role::Single, (other_id, 0)),
        Some(false)
    );

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let other_url_cb = other_url.clone();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == other_url_cb && armed_cb.load(SeqCst) {
            calls_cb.fetch_add(1, SeqCst);
            panic_any("evicted victim release seek panics inside reopens");
        }
    });
    drop(evicted_victim);
    let all_levels = over_bit(0, 0) | over_bit(0, 1);
    assert_eq!(calls.load(SeqCst), 1);
    assert!(other_member.load.load_panicked.load(SeqCst));
    assert_eq!(
        other_member.load.over.load(SeqCst) & all_levels,
        all_levels,
        "release-triggered deferred seek panic in reopens must close higher band level 0"
    );
    assert_eq!(limits.lacking_checked(0), (FIRST, false));
    assert_eq!(
        admitted
            .verdicts(&limits, Some(-10))
            .overloaded(Role::Single, (other_id, 0)),
        Some(true)
    );
    let Err(Unplaced::Held(t_hi)) = place_prio(-10) else {
        panic!("high-band arrival after release-path reopens panic must queue, not place on panicked worker");
    };
    engine.give_up(t_hi, ReleaseReason::ClientGone);
    engine.give_up(t1, ReleaseReason::ClientGone);
    engine.give_up(t2, ReleaseReason::ClientGone);
    armed.store(false, SeqCst);
    drop(_hook);
    drop((victims, w0_guards, w1_guards));
    engine.sweep(Instant::now() + Duration::from_secs(1));
    assert_eq!(other_member.load.over.load(SeqCst), 0);
    assert!(limits.open_at(0) && limits.open_at(1));
}
