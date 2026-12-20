//! Contained `Worker::load` panics inside admission: marks, free counts, turns, warnings and
//! recovery once the worker answers again.

use std::{
    cell::RefCell,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering::SeqCst},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::{
    load_limit, look, measure, queued_and_sent, room_holding, worker_id, Admitted, BandEntries,
    DecisionClock, DispatchCredit, Hold, Key, Lease, LoadLimitRule, Part, Room, SentSettings, Side,
    Target, COUNT_ONLY, FIRST, MAX_AGE, MODEL,
};
use crate::{
    engine::framework::admission::{edges::tests::logged, over_bit, BandTerms, Since},
    stages::cost_terms::CostTerm,
};

type WorkerLoadStep = Rc<dyn Fn(&dyn Worker)>;

thread_local! {
    static WORKER_LOAD_STEP: RefCell<Option<WorkerLoadStep>> = const { RefCell::new(None) };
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
    let step = WORKER_LOAD_STEP.with(|slot| slot.borrow().clone());
    if let Some(step) = step {
        step(worker);
    }
}

/// Panics every `Worker::load` read on this thread while `armed` is true.
fn panic_load_while(armed: &Arc<AtomicBool>) -> WorkerLoadHookGuard {
    let armed = Arc::clone(armed);
    on_worker_load(move |_| {
        if armed.load(SeqCst) {
            panic_any("the worker's load read panics");
        }
    })
}

fn live(index: usize, capacity: f64) -> LoadLimitRule {
    LoadLimitRule {
        index,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], capacity, None)
    }
}

fn room_with(
    hold: Hold,
    rules: Vec<LoadLimitRule>,
    workers: Arc<[Arc<dyn Worker>]>,
    queued: &[(usize, i32)],
) -> (Room, Instant) {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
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

/// #13125. Contained load panics leave the turn ended and judge releases at once.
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

/// #13125. Even a non-load unwind inside the turn leaves `restating` even.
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

/// #13289. A panicking dispatch recheck finishes `load.sent.add`, keeps the crossing, caps usage
/// at ceiling while panicking, and returns usage to zero once a covering report arrives.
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
        .sent_booked(Key::Seed(1), FIRST, (room.ids[0], 0), (of(10), None));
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

/// #13289. When `on.past(near)` is false, `Since::judged`'s first live read is caught and sets
/// the overload mark.
#[test]
fn a_first_live_read_panic_in_judged_marks_the_worker_full() {
    let (room, member, _) = single(COUNT_ONLY, vec![live(0, 10.0)], 0);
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
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
}

/// A load panic during a restate still lets the other rules clear and publishes report expiry.
#[test]
fn a_load_read_that_panics_during_a_restate_publishes_clear_and_report_expiry() {
    let entry = BandTerms {
        bands: (-10, -1),
        reserved_share: 0.2,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let rules = vec![queued_and_sent(10.0), live(1, 100.0)];
    let (room, member, start) = single(hold, rules, 9);
    assert!(room.pick(1, 0, Part::default()));
    let both = over_bit(0, 0) | over_bit(0, 1);
    assert_eq!(member.load.over.load(SeqCst) & both, both);
    let armed = Arc::new(AtomicBool::new(true));
    let _hook = panic_load_while(&armed);
    let report_at = start + Duration::from_secs(1);
    let loads = room.loads(&[(0, 4)], report_at);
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
    // Report expiry was published despite the load panic: after MAX_AGE, refresh expires it.
    let expired_at = report_at + MAX_AGE + Duration::from_secs(1);
    let _ = room.admitted.refresh(&room.clock, expired_at);
    let mut told = Vec::new();
    room.admitted
        .uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
    assert_eq!(
        told[0],
        (0.0, 0.0, 0),
        "expired report uncounts rule 0 on refresh"
    );
    armed.store(false, SeqCst);
    let heal_at = expired_at + Duration::from_secs(1);
    let loads = room.loads(&[(0, 6)], heal_at);
    room.admitted.reported(&loads, &room.clock, heal_at);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open_at(0) && room.load_limits.open_at(1));
}

/// A worker whose load panics stays closed until a later read succeeds at or under its reopen mark.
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

/// The warning uses the masked address, logs once per membership across repeated panics, and
/// workers behind the panicking one are still restated in the same pass.
#[test]
fn a_panicking_load_warns_once_with_redacted_url_and_restates_other_workers() {
    let raw_url = "http://user:secret@10.0.0.1:8000/v1?token=topsecret";
    let w0 = ready_worker(raw_url, MODEL);
    let w1 = ready_worker("http://worker-1:8000", MODEL);
    let redacted = w0.redacted_url().to_owned();
    assert!(!redacted.contains("secret") && !redacted.contains("topsecret"));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
    let rules = vec![queued_and_sent(10.0), live(1, 10.0)];
    let (room, start) = room_with(COUNT_ONLY, rules, workers, &[(0, 0), (1, 0)]);
    let target_url = w0.url().to_owned();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == target_url {
            panic_any("persistent worker load panic");
        }
    });
    let output = logged(|| {
        let at = start + Duration::from_secs(1);
        let loads = room.loads(&[(0, 0), (1, 10)], at);
        room.admitted.reported(&loads, &room.clock, at);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(3));
        assert!(room.pick(1, 0, Part::default()));
        room.admitted.unbook(Key::Seed(1), FIRST);
    });
    let warns: Vec<_> = output
        .lines()
        .filter(|line| line.contains("a worker's load read panicked"))
        .collect();
    assert_eq!(
        warns.len(),
        1,
        "repeated panics on one membership log once: {output}"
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
    assert!(room.overloaded(0), "panicking worker reads as full");
    assert!(
        room.overloaded(1),
        "other worker in the same pass still follows its report of ten"
    );
}
