//! A pick's move and a send's judgment against the reads and the restate that run inside them.

use std::{
    any::Any,
    cell::{Cell, RefCell},
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use super::{
    at_the_rejudge, between, load_limit, load_panics::on_worker_load, look,
    one_rank_load_reqs_only, room, room_holding, DispatchCredit, Hold, Key, LoadField,
    LoadLimitRule, LoadSnapshot, OwnLimit, Part, Room, SentSettings, BETWEEN, COUNT_ONLY, FIRST,
    QUEUED,
};
use crate::{
    engine::framework::admission::{over_bit, Since, WorkerLoad, CROSSED},
    stages::cost_terms::CostTerm,
};

thread_local! {
    /// What a case runs inside a worker's judgment by the test of the bound, between its read
    /// of what a restate stated and its read of the worker's tally.
    static AT_THE_CROSSING: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
    static AT_THE_STATED: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AT_THE_WAIT: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// What a case runs inside a latch, between its read of the counts and its exchange.
    static AT_THE_LATCH: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(crate) fn run_the_latch_step() {
    if let Some(step) = AT_THE_LATCH.try_with(RefCell::take).ok().flatten() {
        step();
    }
}

pub(super) fn at_the_latch(step: impl FnOnce() + 'static) {
    AT_THE_LATCH.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

/// Runs the step once, where one is set: `Since::crossed` calls it under the test gate.
pub(crate) fn run_the_crossing_step() {
    if let Some(mut step) = AT_THE_CROSSING.with(RefCell::take) {
        step();
    }
}

pub(crate) fn run_the_stated_step() {
    if let Some(step) = AT_THE_STATED.try_with(RefCell::take).ok().flatten() {
        step();
    }
}

fn at_the_stated(step: impl FnOnce() + 'static) {
    AT_THE_STATED.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

pub(crate) fn run_the_wait_step(held: bool) {
    let step = held.then(|| AT_THE_WAIT.try_with(RefCell::take).ok().flatten());
    if let Some(step) = step.flatten() {
        step();
    }
}

fn at_the_second_rule(step: impl FnOnce() + 'static) {
    let mut step = Some(step);
    let mut second: Option<Box<dyn FnMut()>> = Some(Box::new(move || {
        if let Some(step) = step.take() {
            step();
        }
    }));
    let first = move || AT_THE_CROSSING.with(|at| *at.borrow_mut() = second.take());
    AT_THE_CROSSING.with(|at| *at.borrow_mut() = Some(Box::new(first)));
}

type Other = (bool, thread::JoinHandle<()>);

/// Runs `other` on a second thread; returns once it ends or blocks on the lock.
fn beside(other: impl FnOnce() + Send + 'static) -> Other {
    let (said, heard) = mpsc::channel();
    let waits = said.clone();
    let other = thread::spawn(move || {
        let wait = move || {
            let _ = waits.send(true);
        };
        AT_THE_WAIT.with(|step| *step.borrow_mut() = Some(Box::new(wait)));
        other();
        let _ = said.send(false);
    });
    (heard.recv().expect("the other thread's word"), other)
}

pub(super) fn at_the_crossing(step: impl FnMut() + 'static) {
    AT_THE_CROSSING.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

/// One worker under `rules`, its list asked, leaked for a step that reads it.
fn leaked(rules: Vec<LoadLimitRule>) -> (&'static Room, Instant) {
    let room: &'static Room = Box::leak(Box::new(room(rules, 1)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    (room, start)
}

#[test]
fn a_send_of_another_size_than_its_pick_moves_the_tally_by_the_difference() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    let of = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    assert!(room.pick(1, 0, of(60)));
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let seen = Rc::new(RefCell::new(Vec::new()));
    let (inside, judged) = (Rc::clone(&seen), Arc::clone(&member));
    between(move || {
        inside.borrow_mut().push(judged.load.on.read().1);
        judged.crossed();
    });
    let moved = room
        .admitted
        .sent_booked((0, Key::Seed(1)), FIRST, named, (of(61), None));
    drop(BETWEEN.with(RefCell::take));
    assert!(moved, "the part stood on the worker it went to");
    let most = seen.borrow().iter().copied().max();
    assert!(most.is_some_and(|most| most <= 61), "read inside: {seen:?}");
    assert_eq!(member.load.on.read(), (1, 61, 61));
    assert!(room.load_limits.open(), "61 of 100");
}

#[test]
fn unsized_booking_and_send_record_full_prompt_as_left_on_first_pool() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 500.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    let of = |tokens| Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    assert!(room.pick(1, 0, of(200)));
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    assert_eq!(member.load.on.read(), (1, 200, 200));
    assert_eq!(member.left_of(of(150), Some(50)), 150);
}

#[test]
fn a_restate_inside_a_sends_judgment_is_no_second_count_of_the_send() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally))
    };
    let (room, start) = leaked(vec![requests, tokens]);
    let sent = start + Duration::from_secs(1);
    let ran = Rc::new(Cell::new(false));
    let restated = Rc::clone(&ran);
    let restate = move || {
        room.admitted.swept(&room.clock, sent);
        restated.set(true);
    };
    room.send(&tally, 0, 6, sent);
    AT_THE_CROSSING.with(|step| *step.borrow_mut() = Some(Box::new(restate)));
    room.send(&tally, 0, 3, sent);
    assert!(ran.get(), "the second send was judged by the bound");
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    assert_eq!(
        member.load.on.read(),
        (0, 0, 0),
        "the restate took the sends"
    );
    assert_eq!(member.load.stated[1].read().0 .0, 9.0, "and stated them");
    let word = member.load.over.load(SeqCst);
    assert_ne!(word & over_bit(0, 0), 0, "two requests of two");
    assert_eq!(word & over_bit(1, 0), 0, "9 tokens of 10, counted once");
}

#[test]
fn a_restate_that_lost_its_exchange_to_a_clear_judges_the_worker_again() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    assert!(room.pick(1, 0, Part::default()));
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    // The restate read the mark and kept it, and a clear ran before its exchange.
    let mark = over_bit(0, 0);
    member.restated(mark, mark, (0, 0, 0, 0));
    assert_eq!(
        member.load.over.load(SeqCst) & mark,
        0,
        "one request of four"
    );
}

#[test]
fn a_restate_keeps_no_mark_that_a_clear_dropped_since_its_read() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    for seed in 0..6 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    // The restate read the mark at 10; a release cleared it at 4 and picks raised it to 6.
    let mark = over_bit(0, 0);
    member.restated(mark, mark, (0, 0, 0, 0));
    assert_eq!(
        member.load.over.load(SeqCst) & mark,
        0,
        "six requests of ten, under the mark of ten"
    );
}

#[test]
fn a_close_after_the_latch_read_keeps_the_last_worker_closed() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    let limits = &room.load_limits;
    for already_closed in [false, true] {
        if already_closed {
            limits.latch.fetch_or(CROSSED, SeqCst);
        }
        let before = limits.latch.load(SeqCst);
        let closed = limits.closed();
        assert_eq!(closed, 0);
        assert!(room.pick(1, 0, Part::default()));
        assert!(!limits.open());
        assert!(limits.publish_levels(before, closed).is_err());
        assert!(!limits.open(), "a stale read cannot reopen the worker");
        room.admitted.unbook(Key::Seed(1), FIRST);
        assert!(limits.open());
    }
}

#[test]
fn a_report_only_rule_never_disables_the_next_rules_send_threshold() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let reported = load_limit(&[(QUEUED, 1.0)], 12.0, None);
    let sent = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let (room, start) = leaked(vec![reported, sent]);
    let mut first = true;
    between(move || {
        if first {
            first = false;
            assert!(room.pick(1, 0, Part::default()));
            assert!(
                !room.load_limits.open(),
                "the pick closed the worker before the next rule"
            );
        }
    });
    room.admitted.swept(&room.clock, start);
    drop(BETWEEN.with(RefCell::take));
    assert!(!room.load_limits.open());
}

#[test]
fn a_send_that_saw_the_old_mark_inside_a_restate_keeps_the_worker_closed() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sent = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let reported = load_limit(&[(QUEUED, 1.0)], 12.0, None);
    let (room, start) = leaked(vec![sent, reported]);
    room.send(&tally, 0, 0, start);
    assert!(!room.load_limits.open());
    room.end(&tally, 0, 0, start);
    let mut steps = 0;
    between(move || {
        steps += 1;
        if steps == 2 {
            room.send(&tally, 0, 0, start + Duration::from_secs(1));
        }
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    drop(BETWEEN.with(RefCell::take));
    assert!(
        !room.load_limits.open(),
        "the second send still fills the worker"
    );
}

#[test]
fn a_release_inside_a_restate_leaves_the_worker_to_the_restates_judgment() {
    for (sent, booked, open) in [(6, 4, false), (4, 6, true)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
        let (room, start) = leaked(vec![rule]);
        let at = start + Duration::from_secs(1);
        room.send(&tally, 0, sent, at);
        let part = Part {
            tokens: booked,
            uncached: 0,
            output: 0,
        };
        assert!(room.pick(1, 0, part));
        assert!(
            !room.load_limits.open(),
            "{sent} sent and {booked} booked of 10"
        );
        // The release reads the worker after the restate took its sends and before it states them.
        look::on_the_look_step(move || room.admitted.unbook(Key::Seed(1), FIRST));
        room.admitted.swept(&room.clock, at);
        assert_eq!(
            room.load_limits.open(),
            open,
            "{sent} sent against the reopen mark of 5"
        );
    }
}

#[test]
fn a_release_waits_for_the_pick_that_judges_its_worker_and_clears_its_mark() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let (room, _) = leaked(vec![requests, tokens]);
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    assert!(room.pick(1, 0, Part::default()));
    let waited = Rc::new(Cell::new(None));
    let inside = Rc::clone(&waited);
    at_the_second_rule(move || {
        let release = move || room.admitted.unbook(Key::Seed(1), FIRST);
        inside.set(Some(beside(release)));
    });
    assert!(room.pick(2, 0, Part::default()));
    let (waits, release): Other = waited.take().expect("the pick was judged by the bound");
    release.join().expect("the release ends");
    assert_eq!(member.load.on.read(), (1, 0, 0));
    assert_eq!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "one request of two, at the reopen mark of one"
    );
    assert!(room.load_limits.open(), "the worker has room");
    assert!(waits, "the release waited for the pick's judgment");
}

#[test]
fn picks_wait_for_the_release_that_judges_their_worker_and_mark_it_behind_its_clear() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    for seed in 1..=4 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    room.admitted.unbook(Key::Seed(1), FIRST);
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let mark = over_bit(0, 0);
    assert_ne!(member.load.over.load(SeqCst) & mark, 0, "marked at four");
    let waited = Rc::new(Cell::new(None));
    let inside = Rc::clone(&waited);
    at_the_rejudge(move || {
        let others = move || {
            assert!(room.pick(5, 0, Part::default()) && room.pick(6, 0, Part::default()));
            room.admitted.unbook(Key::Seed(3), FIRST);
        };
        inside.set(Some(beside(others)));
    });
    room.admitted.unbook(Key::Seed(2), FIRST);
    let (waits, others): Other = waited.take().expect("the release judged the mark clear");
    others.join().expect("the picks and the release end");
    assert_eq!(member.load.on.read(), (3, 0, 0), "two, four, then three");
    assert_ne!(
        member.load.over.load(SeqCst) & mark,
        0,
        "three requests of four, above the reopen mark of two"
    );
    assert!(waits, "the picks waited for the release's judgment");
}

#[test]
fn a_pick_waits_for_the_restate_that_judges_its_worker_and_marks_it_behind_its_clear() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally));
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally))
    };
    let (room, start) = leaked(vec![requests, tokens]);
    for seed in 1..=4 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    room.admitted.unbook(Key::Seed(1), FIRST);
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let mark = over_bit(0, 0);
    assert_ne!(member.load.over.load(SeqCst) & mark, 0, "marked at four");
    look::on_the_look_step(move || room.admitted.unbook(Key::Seed(2), FIRST));
    let waited = Rc::new(Cell::new(None));
    let (inside, judged) = (Rc::clone(&waited), Arc::clone(&member));
    let mut rules = 0;
    between(move || {
        rules += usize::from(judged.load.restating.load(SeqCst) & 1 != 0);
        if rules == 2 {
            let others = move || {
                assert!(room.pick(5, 0, Part::default()) && room.pick(6, 0, Part::default()));
                room.admitted.unbook(Key::Seed(3), FIRST);
            };
            inside.set(Some(beside(others)));
            rules += 1;
        }
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    drop(BETWEEN.with(RefCell::take));
    let (waits, others): Other = waited.take().expect("the restate judged both rules");
    others.join().expect("the picks and the release end");
    assert_eq!(member.load.on.read(), (3, 0, 0), "two, four, then three");
    assert_ne!(
        member.load.over.load(SeqCst) & mark,
        0,
        "three requests of four, above the reopen mark of two"
    );
    assert!(waits, "the pick waited for the restate's judgment");
}

#[test]
fn a_pick_on_a_leaving_worker_returns_with_the_latch_closed() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let mut room = room(vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert!(room.load_limits.open(), "the only worker has room");
    // The host drops the list, so the next sweep lets its worker go.
    room.workers = Arc::from([]);
    let room: &'static Room = Box::leak(Box::new(room));
    let (waited, returned_open) = (Rc::new(Cell::new(None)), Arc::new(AtomicBool::new(false)));
    let (inside, seen) = (Rc::clone(&waited), Arc::clone(&returned_open));
    at_the_latch(move || {
        inside.set(Some(beside(move || {
            assert!(room.pick(1, 0, Part::default()));
            seen.store(room.load_limits.open(), SeqCst);
        })));
    });
    room.admitted.swept(&room.clock, start);
    let (waits, pick): Other = waited.take().expect("the departure closed the latch");
    pick.join().expect("the pick ends");
    assert!(
        !returned_open.load(SeqCst),
        "the pick returned while the latch still said that a worker has room"
    );
    assert!(waits, "the pick waited for the departure");
}

fn panic_text(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string payload")
}

fn judged_on_six_threads(run: Duration) -> Option<String> {
    const WORKERS: usize = 3;
    const CALLERS: usize = 6;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 2.0, Some(&tally));
    let room = room(vec![rule], WORKERS);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0), (2, 0)], start), start);
    let picks: [AtomicI64; WORKERS] = Default::default();
    let halted = || {
        let mut open = false;
        for (worker, picks) in picks.iter().enumerate() {
            let member = (room.ids[worker], 0);
            let Some(member) = room.admitted.member_of(&room.load_limits, 0, member) else {
                return Some(format!("worker {worker}: no load limit counts it"));
            };
            let (on, picks) = (member.load.on.read().0, picks.load(SeqCst));
            let marked = member.load.over.load(SeqCst) & over_bit(0, 0) != 0;
            open |= !marked;
            if on != picks || marked != (on >= 2) {
                return Some(format!("worker {worker}: {on} of two, marked {marked}"));
            }
        }
        (room.load_limits.open() != open).then(|| format!("the latch, with room: {open}"))
    };
    let (go, halt) = (Barrier::new(CALLERS), Barrier::new(CALLERS));
    let (over, wrong) = (AtomicBool::new(false), Mutex::new(None));
    thread::scope(|scope| {
        for caller in 0..CALLERS as u64 {
            let (room, picks, halted) = (&room, &picks, &halted);
            let (go, halt, over, wrong) = (&go, &halt, &over, &wrong);
            scope.spawn(move || {
                let (mut draw, mut seed) = (caller + 1, caller << 32);
                let mut own: Option<(u64, usize)> = None;
                loop {
                    go.wait();
                    if over.load(SeqCst) {
                        break;
                    }
                    draw = draw.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    if let Err(panic) = catch_unwind(AssertUnwindSafe(|| {
                        if draw >> 61 == 0 {
                            room.admitted.swept(&room.clock, start);
                        } else if let Some((seed, worker)) = own.take() {
                            room.admitted.unbook(Key::Seed(seed), FIRST);
                            picks[worker].fetch_sub(1, SeqCst);
                        } else {
                            let worker = (draw >> 40) as usize % WORKERS;
                            seed += 1;
                            let _ = room.pick(seed, worker, Part::default());
                            picks[worker].fetch_add(1, SeqCst);
                            own = Some((seed, worker));
                        }
                    })) {
                        let mut wrong = wrong.lock();
                        wrong.get_or_insert_with(|| {
                            format!("caller {caller} panicked: {}", panic_text(&*panic))
                        });
                    }
                    if halt.wait().is_leader() {
                        let mut wrong = wrong.lock();
                        if wrong.is_none() {
                            *wrong = match catch_unwind(AssertUnwindSafe(halted)) {
                                Ok(found) => found,
                                Err(panic) => Some(format!(
                                    "leader panicked in halted: {}",
                                    panic_text(&*panic)
                                )),
                            };
                        }
                        over.store(wrong.is_some() || start.elapsed() >= run, SeqCst);
                    }
                }
                if let (Some((seed, worker)), true) = (own, wrong.lock().is_none()) {
                    room.admitted.unbook(Key::Seed(seed), FIRST);
                    picks[worker].fetch_sub(1, SeqCst);
                }
            });
        }
    });
    wrong.into_inner().or_else(halted)
}

#[test]
fn judgments_on_six_threads_leave_each_worker_marked_as_its_tally_says() {
    assert_eq!(judged_on_six_threads(Duration::from_millis(500)), None);
}

#[test]
#[ignore = "a stress run of a minute, run by name"]
fn judgments_on_six_threads_for_a_minute_leave_each_worker_marked_as_its_tally_says() {
    assert_eq!(judged_on_six_threads(Duration::from_secs(60)), None);
}

#[test]
fn a_late_mark_behind_a_dip_clears_before_a_later_pick_runs() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally));
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let (room, _) = leaked(vec![requests, tokens]);
    for seed in 1..=3 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let mark = over_bit(0, 0);
    assert_eq!(member.load.over.load(SeqCst) & mark, 0, "three of four");
    let waited = Rc::new(Cell::new(None));
    let inside = Rc::clone(&waited);
    at_the_second_rule(move || {
        let others = move || {
            room.admitted.unbook(Key::Seed(1), FIRST);
            room.admitted.unbook(Key::Seed(2), FIRST);
            assert!(room.pick(5, 0, Part::default()));
        };
        inside.set(Some(beside(others)));
    });
    assert!(room.pick(4, 0, Part::default()));
    let (waits, others): Other = waited.take().expect("pick 4 was judged by the bound");
    others.join().expect("the releases and pick 5 end");
    assert_eq!(member.load.on.read(), (3, 0, 0), "four, two, then three");
    assert_eq!(
        member.load.over.load(SeqCst) & mark,
        0,
        "three requests of four, behind a dip to two"
    );
    assert!(waits, "the first release waited for pick 4's judgment");
}

#[test]
fn a_clear_without_a_later_crossing_keeps_the_worker_open_below_the_ceiling() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 10.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    for seed in 1..=10 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    for seed in 1..=4 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let mark = over_bit(0, 0);
    assert_ne!(member.load.over.load(SeqCst) & mark, 0, "marked at ten");
    let waited = Rc::new(Cell::new(None));
    let inside = Rc::clone(&waited);
    at_the_rejudge(move || {
        let others = move || {
            room.admitted.unbook(Key::Seed(6), FIRST);
            assert!(room.pick(11, 0, Part::default()) && room.pick(12, 0, Part::default()));
        };
        inside.set(Some(beside(others)));
    });
    room.admitted.unbook(Key::Seed(5), FIRST);
    let (waits, others): Other = waited.take().expect("release 5 judged the mark clear");
    others.join().expect("release 6 and the picks end");
    assert_eq!(member.load.on.read(), (6, 0, 0), "five, four, then six");
    assert_eq!(
        member.load.over.load(SeqCst) & mark,
        0,
        "six requests of ten, with no crossing behind the clear"
    );
    assert!(waits, "release 6 waited for release 5's judgment");
}

#[test]
fn a_members_counters_with_their_lock_take_192_bytes() {
    assert_eq!(size_of::<WorkerLoad>(), 192);
}

#[test]
fn a_load_panic_payload_drops_outside_the_judgment_lock_on_pick_send_and_release() {
    struct RecoverOutsideLock {
        room: &'static Room,
        member: Arc<Since>,
        at: Instant,
        armed: Arc<AtomicBool>,
        unlocked: Arc<AtomicBool>,
    }
    impl Drop for RecoverOutsideLock {
        fn drop(&mut self) {
            self.unlocked
                .store(!self.member.load.judging.is_locked(), SeqCst);
            self.armed.store(false, SeqCst);
            self.room.admitted.swept(&self.room.clock, self.at);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Pick,
        Send,
        ReleaseFirstLoad,
        ReleasePostClearProbe,
    }

    for case in [
        Case::Pick,
        Case::Send,
        Case::ReleaseFirstLoad,
        Case::ReleasePostClearProbe,
    ] {
        let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None);
        let (room, start) = leaked(vec![rule]);
        let member = room
            .admitted
            .member_of(&room.load_limits, 0, (room.ids[0], 0))
            .expect("a load limit counts the worker");
        assert!(room.pick(1, 0, Part::default()));
        if matches!(case, Case::ReleasePostClearProbe) {
            assert!(room.pick(2, 0, Part::default()));
            assert_ne!(
                member.load.over.load(SeqCst) & over_bit(0, 0),
                0,
                "marked at two"
            );
        }
        let panic_on_call = match case {
            Case::ReleasePostClearProbe => 2,
            Case::Pick | Case::Send | Case::ReleaseFirstLoad => 1,
        };
        let armed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let locked_at_panic = Arc::new(AtomicBool::new(false));
        let unlocked = Arc::new(AtomicBool::new(false));
        let (armed_cb, calls_cb, locked_cb, unlocked_cb, member_cb) = (
            Arc::clone(&armed),
            Arc::clone(&calls),
            Arc::clone(&locked_at_panic),
            Arc::clone(&unlocked),
            Arc::clone(&member),
        );
        let at = start + Duration::from_secs(1);
        let _hook = on_worker_load(move |_| {
            if armed_cb.load(SeqCst) && calls_cb.fetch_add(1, SeqCst) + 1 == panic_on_call {
                locked_cb.store(member_cb.load.judging.is_locked(), SeqCst);
                panic_any(RecoverOutsideLock {
                    room,
                    member: Arc::clone(&member_cb),
                    at,
                    armed: Arc::clone(&armed_cb),
                    unlocked: Arc::clone(&unlocked_cb),
                });
            }
        });
        match case {
            Case::Pick => assert!(room.pick(2, 0, Part::default())),
            Case::Send => room.admitted.sent(room.ids[0], 0, Part::default()),
            Case::ReleaseFirstLoad | Case::ReleasePostClearProbe => {
                room.admitted.unbook(Key::Seed(1), FIRST);
            }
        }
        assert_eq!(
            calls.load(SeqCst),
            panic_on_call,
            "{case:?}: armed read must fire on call {panic_on_call}"
        );
        assert!(
            locked_at_panic.load(SeqCst),
            "{case:?}: armed worker.load() must run while judging is held"
        );
        assert!(
            unlocked.load(SeqCst),
            "{case:?}: panic payload must drop after judging unlocks"
        );
        assert!(
            !member.load.load_panicked.load(SeqCst),
            "{case:?}: swept in payload drop recovered the worker"
        );
        match case {
            Case::Pick => {
                room.admitted.unbook(Key::Seed(1), FIRST);
                room.admitted.unbook(Key::Seed(2), FIRST);
            }
            Case::Send => room.admitted.unbook(Key::Seed(1), FIRST),
            Case::ReleaseFirstLoad => {}
            Case::ReleasePostClearProbe => room.admitted.unbook(Key::Seed(2), FIRST),
        }
    }
}

#[test]
fn a_pick_waits_while_a_restate_publishes_stated_load_and_ceiling() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let running = LoadLimitRule {
        capacity: Some(OwnLimit::RunningWindow),
        rest: 100,
        ..load_limit(
            &[
                (CostTerm::Load(LoadField::Running), 1.0),
                (CostTerm::SentRequests, 1.0),
            ],
            0.0,
            Some(&tally),
        )
    };
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let (room, start) = leaked(vec![running, tokens]);
    let report = |running, window, at| {
        let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
        load.sampled_at = Some(at);
        load.loads[0].num_running_reqs = running;
        load.loads[0].max_running_requests = window;
        LoadSnapshot::from_loads_for_test([(room.workers[0].url().to_owned(), load)].into())
    };
    room.admitted
        .reported(&report(4, 10, start), &room.clock, start);
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let mark = over_bit(0, 0);
    assert_eq!(member.load.over.load(SeqCst) & mark, 0, "four of ten");
    let waited = Rc::new(Cell::new(None));
    let inside = Rc::clone(&waited);
    at_the_stated(move || {
        let pick = move || {
            let part = Part {
                tokens: 100,
                uncached: 0,
                output: 0,
            };
            assert!(room.pick(1, 0, part));
        };
        inside.set(Some(beside(pick)));
    });
    let at = start + Duration::from_secs(1);
    room.admitted.reported(&report(12, 20, at), &room.clock, at);
    let (waits, pick): Other = waited
        .take()
        .expect("the restate published the new stated load");
    pick.join().expect("the pick ends");
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(
        member.load.over.load(SeqCst) & mark,
        0,
        "twelve requests of twenty, never crossing ten"
    );
    assert!(room.load_limits.open(), "the worker stays open at 12 of 20");
    assert!(
        waits,
        "the pick waited for the restate to publish load and ceiling"
    );
}

#[test]
fn a_restate_that_marks_the_last_free_worker_closes_the_latch_before_a_waiting_pick_returns() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let worker_zero = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0 is counted");

    let waited = Rc::new(Cell::new(None));
    let observed = Rc::new(Cell::new(None));
    let (inside, seen) = (Rc::clone(&waited), Rc::clone(&observed));
    at_the_stated(move || {
        let first = usize::from(!worker_zero.load.judging.is_owned_by_current_thread());
        assert!(room.pick(1, 1 - first, Part::default()));
        assert!(room.load_limits.open(), "one worker still has room");
        inside.set(Some(beside(move || {
            assert!(room.pick(2, first, Part::default()));
        })));
        let waited_for_join = Rc::clone(&inside);
        let seen_after_pick = Rc::clone(&seen);
        look::at_the_look(move || {
            let (waits, handle): Other = waited_for_join
                .take()
                .expect("the first restate spawned the pick");
            handle
                .join()
                .expect("the pick on the last free worker ends");
            seen_after_pick.set(Some((
                waits,
                room.load_limits.open(),
                room.load_limits.open_at(0),
            )));
        });
    });

    let at = start + Duration::from_secs(1);
    room.admitted.swept(&room.clock, at);

    let (waits, open, open_at) = observed
        .get()
        .expect("the second worker ran before Admitted::latched");
    room.admitted.unbook(Key::Seed(1), FIRST);
    room.admitted.unbook(Key::Seed(2), FIRST);
    assert!(waits, "the pick waited on the restate's judging lock");
    assert!(
        !open && !open_at,
        "latch stayed open after both workers filled and the second pick returned"
    );
}

#[test]
fn a_report_overloading_the_last_free_worker_closes_the_latch_before_restating_other_workers() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        1.0,
        Some(&tally),
    );
    let hold = Hold {
        enforce: true,
        ..COUNT_ONLY
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let worker_zero = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0 is counted");

    let observed = Rc::new(Cell::new(None));
    let seen = Rc::clone(&observed);
    at_the_stated(move || {
        let other = usize::from(worker_zero.load.judging.is_owned_by_current_thread());
        assert!(room.pick(1, other, Part::default()));
        assert!(room.load_limits.open(), "one worker still has room");
        let seen_mid_pass = Rc::clone(&seen);
        look::at_the_look(move || {
            seen_mid_pass.set(Some((room.load_limits.open(), room.load_limits.open_at(0))));
        });
    });

    let at = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 1), (1, 1)], at), &room.clock, at);

    let (open, open_at) = observed
        .get()
        .expect("the second worker ran before Admitted::latched");
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(
        !open && !open_at,
        "latch stayed open mid-report after the last free worker was marked overloaded"
    );
}

#[test]
fn ceiling_reopen_marks_do_not_arm_narrow_reopen_tracking() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let make_rule = || LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            112.0,
            Some(&tally),
        )
    };
    let room = room_holding(hold, |_| vec![make_rule()], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 56), (1, 56)], start), start);
    let at1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 55), (1, 56)], at1), &room.clock, at1);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0 is counted");
    let bit = over_bit(0, 1);
    let was = member.load.over.load(SeqCst);
    assert_ne!(was & bit, 0, "worker 0 stays closed at 55 above 50.4");

    let rule = make_rule();
    let (mut ro, mut ceiling_track) = (0_u8, (0, 0, 0, 0));
    let still = member.judge_level(
        (was, 0, 1),
        (&rule, (56.0, 56.0), (55.0, 0.0), 0.0),
        (0, 0),
        (&mut ro, &mut ceiling_track),
    );
    assert!(!still, "55 < 56 reopens under ceiling marks");
    assert_eq!(
        ceiling_track.0, 0,
        "ceiling reopen (marks.1 == marks.0) must not arm narrow-reopen tracking"
    );
    let _ = member.restated(was, was & !bit, ceiling_track);
    assert_eq!(
        member.load.over.load(SeqCst) & bit,
        0,
        "ceiling-reopened worker stays open at 55 without immediate re-close"
    );

    let (mut ro_h, mut hyst_track) = (0_u8, (0, 0, 0, 0));
    let still_hyst = member.judge_level(
        (was, 0, 1),
        (&rule, (56.0, 50.4), (50.0, 0.0), 0.0),
        (0, 0),
        (&mut ro_h, &mut hyst_track),
    );
    assert!(!still_hyst, "50 <= 50.4 reopens under hysteresis marks");
    assert_eq!(
        hyst_track.0, bit,
        "hysteresis reopen (marks.1 < marks.0) arms narrow-reopen tracking"
    );
}

#[test]
fn stabilize_recrosses_narrow_reopen_when_pick_lands_before_remark_below_near() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room = room_holding(hold, |_| vec![rule], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 40), (1, 50)], start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0 is counted");
    let bit = over_bit(0, 1);

    for seed in 1..=10 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    assert_ne!(member.load.over.load(SeqCst) & bit, 0, "W0 closed at 50");
    for seed in 1..=4 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
    assert_ne!(
        member.load.over.load(SeqCst) & bit,
        0,
        "W0 stays closed at 46 > 45"
    );

    let racing = Arc::clone(&member);
    at_the_rejudge(move || {
        // Concurrent pick lands after rejudged_step reads on=5 and stays below near=10 (6 < 10).
        racing.load.on.add(Part::default(), 0);
    });
    room.admitted.unbook(Key::Seed(5), FIRST);

    assert_ne!(
        member.load.over.load(SeqCst) & bit,
        0,
        "stabilize re-cross must re-close narrow reopen when concurrent pick raises load to 46 > 45"
    );
    assert!(
        !room.load_limits.open_at(1),
        "level-1 latch stays closed with W0 at 46 and W1 at 50"
    );
    for seed in 6..=10 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
    member.load.on.less((1, 0, 0));
}

#[test]
fn narrow_reopened_worker_skips_crossed_lock_while_well_below_reopen_mark() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room = room_holding(hold, |_| vec![rule], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 50), (1, 50)], start), start);
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 45), (1, 50)], t1), &room.clock, t1);
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 20), (1, 50)], t2), &room.clock, t2);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0 is counted");
    let bit = over_bit(0, 1);

    let crossed_calls = Arc::new(AtomicUsize::new(0));
    for seed in 1..=20 {
        let count = Arc::clone(&crossed_calls);
        AT_THE_CROSSING.with(move |at| {
            *at.borrow_mut() = Some(Box::new(move || {
                count.fetch_add(1, SeqCst);
            }));
        });
        assert!(room.pick(seed, 0, Part::default()));
    }
    AT_THE_CROSSING.with(|at| *at.borrow_mut() = None);
    assert_eq!(
        crossed_calls.load(SeqCst),
        0,
        "picks 20 -> 40 well below reopen mark 45 must not enter crossed() or take judging lock"
    );
    assert_eq!(member.load.over.load(SeqCst) & bit, 0, "still open at 40");

    for seed in 21..=26 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    assert_ne!(
        member.load.over.load(SeqCst) & bit,
        0,
        "pick crossing 45 -> 46 still triggers crossed() and re-closes level 1"
    );
    for seed in 1..=26 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn wide_gen_expiry_clears_narrow_cap_without_judging_reopened_worker() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 100.0, Some(&tally))
    };
    let room = room_holding(hold, |_| vec![rule], 4);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0)], start), start);
    let bit = over_bit(0, 1);

    // Fill all 4 workers to 50 so all 4 close at level 1.
    for worker in 0..4_u64 {
        for slot in 0..50_u64 {
            assert!(room.pick(worker * 100 + slot + 1, worker as usize, Part::default()));
        }
    }
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0, "W0 closed at 50");

    // 1. W0 reopens while narrow (1 of 4 open).
    for slot in 0..5_u64 {
        room.admitted.unbook(Key::Seed(slot + 1), FIRST);
    }
    assert_eq!(w0.load.over.load(SeqCst) & bit, 0, "W0 reopened at 45");

    // 2. W1 reopens via add_free (2 of 4 open -> wide -> bumps wide_gen); W0 is never judged.
    for slot in 0..5_u64 {
        room.admitted.unbook(Key::Seed(100 + slot + 1), FIRST);
    }

    // 3. W1 re-closes (1 of 4 open -> narrow again); W0 is still never judged.
    for slot in 0..5_u64 {
        assert!(room.pick(500 + slot, 1, Part::default()));
    }

    // 4. Picks on W0 must see expired reopen_gen and fill full 45 -> 50 ceiling (not close at 46).
    for slot in 0..4_u64 {
        assert!(room.pick(600 + slot, 0, Part::default()));
        assert_eq!(
            w0.load.over.load(SeqCst) & bit,
            0,
            "W0 must stay open at {} after wide_gen expiry",
            46 + slot
        );
    }
    assert!(room.pick(604, 0, Part::default()));
    assert_ne!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "W0 closes at ceiling 50"
    );
}

#[test]
fn concurrent_pick_during_wide_publication_does_not_close_reopened_worker() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 3)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0), (2, 0)], start), start);
    let members: Vec<Arc<Since>> = (0..3)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();

    // Discover which worker is visited first in FxHashMap order so a second worker runs after it.
    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 0), (1, 0), (2, 0)], t1), &room.clock, t1);
    let target = first_idx.get().expect("first worker observed");

    // Close only `target` at 50 while the other 2 of 3 workers stay open (pool is wide throughout).
    let mut closed = [(0, 0), (1, 0), (2, 0)];
    closed[target].1 = 50;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&closed, t2), &room.clock, t2);
    let bit = over_bit(0, 1);
    assert_ne!(
        members[target].load.over.load(SeqCst) & bit,
        0,
        "target closed at 50"
    );

    // Reopen `target` from 50 -> 45; inject a pick on `target` (45 -> 46) during the next worker's
    // restate, after `target` reopened and before `settle_wide()` runs.
    let picked = Rc::new(Cell::new(false));
    let picked_flag = Rc::clone(&picked);
    at_the_stated(move || {
        let flag = Rc::clone(&picked_flag);
        at_the_stated(move || {
            assert!(room.pick(99, target, Part::default()));
            flag.set(true);
        });
    });
    let mut reopen = [(0, 0), (1, 0), (2, 0)];
    reopen[target].1 = 45;
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&reopen, t3), &room.clock, t3);
    assert!(picked.get(), "concurrent pick ran before settle_wide");
    assert_eq!(
        members[target].load.over.load(SeqCst) & bit,
        0,
        "wide pool must not close reopened worker at 46 on a concurrent pick before settle_wide"
    );

    // Verify all 4 remaining slots (46 -> 50) stay usable.
    for seed in 100..103 {
        assert!(room.pick(seed, target, Part::default()));
        assert_eq!(
            members[target].load.over.load(SeqCst) & bit,
            0,
            "target stays open below ceiling 50"
        );
    }
    assert!(room.pick(103, target, Part::default()));
    assert_ne!(
        members[target].load.over.load(SeqCst) & bit,
        0,
        "target closes at ceiling 50"
    );
    for seed in 99..=103 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn rearming_reopen_bit_in_new_generation_after_panic_refreshes_near() {
    use crate::{
        document::spec::QueueOrder,
        engine::framework::admission::{booked::Under, BandEntries, BandTerms},
    };

    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            queue_order: QueueOrder::FirstFit,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 100.0, None)
    };
    let room = room_holding(hold, |_| vec![rule], 2);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let bit = over_bit(0, 1);

    // Fill W0 and W1 to 50 (both closed at level 1).
    for slot in 0..50_u64 {
        assert!(room.pick(slot + 1, 0, Part::default()));
        assert!(room.pick(100 + slot + 1, 1, Part::default()));
    }
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0, "W0 closed at 50");

    // 1. Reopen W0 narrowly at 45 (gen G); 2. Reopen W1 at 45 (wide -> gen G+1); 3. Refill W1 to 50.
    for slot in 0..5_u64 {
        room.admitted.unbook(Key::Seed(slot + 1), FIRST);
    }
    assert_eq!(w0.load.over.load(SeqCst) & bit, 0, "W0 reopened at 45");
    for slot in 0..5_u64 {
        room.admitted.unbook(Key::Seed(100 + slot + 1), FIRST);
    }
    for slot in 0..5_u64 {
        assert!(room.pick(200 + slot, 1, Part::default()));
    }

    // 4. Sizing-read panic on W0 marks W0 overloaded via close_panicked_in_flight (keeps stale reopen bit).
    let w0_url = room.workers[0].url().to_owned();
    let _hook = on_worker_load(move |w| {
        if w.url() == w0_url {
            panic_any("simulated sizing load panic");
        }
    });
    assert!(
        !room.load_limits.fits(
            Under {
                part: Part::default(),
                level: 1,
            },
            FIRST,
        ),
        "panicked W0 closes via close_panicked_in_flight"
    );
    drop(_hook);
    assert_ne!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "W0 marked overloaded by panic"
    );

    // 5. Recovery restate at 45 re-arms the same bit under gen G+1 and must refresh `near` to 45.
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 0), (1, 0)], t1), &room.clock, t1);
    assert_eq!(w0.load.over.load(SeqCst) & bit, 0, "W0 recovers at 45");

    assert!(room.pick(300, 0, Part::default()));
    assert_ne!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "rearmed narrow reopen in new generation must refresh near and re-close W0 at 46"
    );
    room.admitted.unbook(Key::Seed(300), FIRST);
}

#[test]
fn sequential_arrivals_during_narrow_publication_cannot_bypass_reopen_cap() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 5)));
    let start = Instant::now();
    room.staffed(
        &room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], start),
        start,
    );
    let members: Vec<Arc<Since>> = (0..5)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], t1),
        &room.clock,
        t1,
    );
    let w_open = first_idx.get().expect("first worker observed");
    let w_prev = (w_open + 1) % 5;

    // [50, 49, 50, 50, 50] -> [45, 50, 50, 50, 50] (narrow 1/5 throughout, visiting w_open first).
    let mut before = [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50)];
    before[w_prev].1 = 49;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&before, t2), &room.clock, t2);
    let bit = over_bit(0, 1);
    assert_ne!(members[w_open].load.over.load(SeqCst) & bit, 0);

    let closed_after_first = Rc::new(Cell::new(None));
    let observed = Rc::clone(&closed_after_first);
    let target = Arc::clone(&members[w_open]);
    at_the_stated(move || {
        let obs = Rc::clone(&observed);
        let m = Arc::clone(&target);
        at_the_stated(move || {
            assert!(room.pick(71, w_open, Part::default()));
            obs.set(Some(m.load.over.load(SeqCst) & bit != 0));
        });
    });
    let mut after = [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50)];
    after[w_open].1 = 45;
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&after, t3), &room.clock, t3);

    assert_eq!(
        closed_after_first.get(),
        Some(true),
        "reopened worker in narrow publication must close immediately at 46 before a second arrival lands"
    );
    room.admitted.unbook(Key::Seed(71), FIRST);
}

#[test]
fn peer_filling_between_wide_settlement_and_reconcile_cannot_resurrect_narrow_cap() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 50), (1, 49)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let bit = over_bit(0, 1);
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0, "W0 closed at 50");

    // [50, 49] -> [45, 49] settles wide; W1 fills 49 -> 50 right after settle_wide before reconcile.
    let filled = Rc::new(Cell::new(false));
    let filled_flag = Rc::clone(&filled);
    super::at_the_settle(move || {
        assert!(room.pick(81, 1, Part::default()));
        filled_flag.set(true);
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 45), (1, 49)], t1), &room.clock, t1);
    assert!(filled.get(), "W1 filled between settle_wide and reconcile");
    assert_eq!(w0.load.over.load(SeqCst) & bit, 0, "W0 open at 45");

    for seed in 82..86 {
        assert!(room.pick(seed, 0, Part::default()));
        assert_eq!(
            w0.load.over.load(SeqCst) & bit,
            0,
            "W0 must stay open below 50 after wide settlement even if W1 filled before reconcile"
        );
    }
    assert!(room.pick(86, 0, Part::default()));
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0, "W0 closes at 50");
    for seed in 81..=86 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn unbooking_during_uncommitted_peer_close_retains_narrow_cap() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let bit = over_bit(0, 1);
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };

    assert!(room.pick(1, 0, tok(44)));
    assert!(room.pick(2, 0, tok(6)));
    assert!(room.pick(3, 1, tok(49)));
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0, "W0 closed at 50");

    // Pause W1 after marking over_bit and before debiting free; run W0 unbook (50 -> 44) up to
    // flush, let W1 debit free (1 -> 0), then let W0 flush (0 -> 1, never wide).
    let w0_before_flush = Arc::new(Barrier::new(2));
    let w1_debited = Arc::new(Barrier::new(2));
    let b_before = Arc::clone(&w0_before_flush);
    let b_debited = Arc::clone(&w1_debited);
    let handle: Rc<RefCell<Option<thread::JoinHandle<()>>>> = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&handle);
    let fired = Rc::new(Cell::new(false));
    let _mark_hook = super::load_panics::on_mark_load(move |_, marks| {
        if marks & bit != 0 && !fired.replace(true) {
            let b1 = Arc::clone(&b_before);
            let b2 = Arc::clone(&b_debited);
            let join = thread::spawn(move || {
                super::at_the_flush(move || {
                    b1.wait();
                    b2.wait();
                });
                room.admitted.unbook(Key::Seed(2), FIRST);
            });
            *slot.borrow_mut() = Some(join);
            b_before.wait();
        }
    });
    assert!(room.pick(4, 1, tok(1)));
    drop(_mark_hook);
    w1_debited.wait();
    handle
        .borrow_mut()
        .take()
        .expect("W0 unbook thread spawned")
        .join()
        .expect("W0 unbook finished");

    assert_eq!(w0.load.over.load(SeqCst) & bit, 0, "W0 open at 44");
    assert!(room.pick(5, 0, tok(2)));
    assert_ne!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "W0 must retain narrow cap and close at 46 (> 45) when published free went 1 -> 0 -> 1"
    );
    for seed in [1, 3, 4, 5] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn picks_between_reopen_cas_and_sync_wait_on_lowered_near() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 5)));
    let start = Instant::now();
    room.staffed(
        &room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], start),
        start,
    );
    let members: Vec<Arc<Since>> = (0..5)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], t1),
        &room.clock,
        t1,
    );
    let w_open = first_idx.get().expect("first worker observed");
    let w_prev = (w_open + 1) % 5;

    let mut before = [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50)];
    before[w_prev].1 = 49;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&before, t2), &room.clock, t2);
    let bit = over_bit(0, 1);
    assert_ne!(members[w_open].load.over.load(SeqCst) & bit, 0);

    let other_slot: Rc<RefCell<Option<Other>>> = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&other_slot);
    let closed_after_first = Arc::new(AtomicBool::new(false));
    let closed_cb = Arc::clone(&closed_after_first);
    let target = Arc::clone(&members[w_open]);
    super::at_the_reopen_cas(move || {
        let other = beside(move || {
            assert!(room.pick(71, w_open, Part::default()));
            let closed = target.load.over.load(SeqCst) & bit != 0;
            closed_cb.store(closed, SeqCst);
            if !closed {
                assert!(room.pick(72, w_open, Part::default()));
            }
        });
        *slot.borrow_mut() = Some(other);
    });
    let mut after = [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50)];
    after[w_open].1 = 45;
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&after, t3), &room.clock, t3);

    let (waited, handle) = other_slot
        .borrow_mut()
        .take()
        .expect("reopen CAS hook fired");
    handle.join().expect("picker thread finished");
    assert!(
        waited,
        "pick after reopen CAS must see lowered near and block on judging before sync_reopened"
    );
    assert!(
        closed_after_first.load(SeqCst),
        "first pick after reopen CAS must close W0 at 46 rather than letting a second pick land"
    );
    room.admitted.unbook(Key::Seed(71), FIRST);
    room.admitted.unbook(Key::Seed(72), FIRST);
}

#[test]
fn provisional_narrow_close_cannot_double_count_worker_in_settle_wide() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 5)));
    let start = Instant::now();
    room.staffed(
        &room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], start),
        start,
    );
    let members: Vec<Arc<Since>> = (0..5)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], t1),
        &room.clock,
        t1,
    );
    let w_open = first_idx.get().expect("first worker observed");
    let w_peer = (w_open + 1) % 5;

    let mut closed = [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50)];
    closed[w_peer].1 = 49;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&closed, t2), &room.clock, t2);
    let bit = over_bit(0, 1);
    assert_ne!(members[w_open].load.over.load(SeqCst) & bit, 0);

    // Pause a pick raising w_open 45 -> 46 right before moved() debits free while settle_wide runs.
    let paused = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let handle_slot: Rc<RefCell<Option<thread::JoinHandle<()>>>> = Rc::new(RefCell::new(None));
    let p_in = Arc::clone(&paused);
    let r_in = Arc::clone(&release);
    let h_in = Rc::clone(&handle_slot);
    at_the_stated(move || {
        let p = Arc::clone(&p_in);
        let r = Arc::clone(&r_in);
        let h = Rc::clone(&h_in);
        at_the_stated(move || {
            let p_bg = Arc::clone(&p);
            let r_bg = Arc::clone(&r);
            let join = thread::spawn(move || {
                super::at_the_moved(move || {
                    p_bg.wait();
                    r_bg.wait();
                });
                assert!(room.pick(91, w_open, Part::default()));
            });
            *h.borrow_mut() = Some(join);
            p.wait();
            let r_settle = Arc::clone(&r);
            let h_settle = Rc::clone(&h);
            super::at_the_settle(move || {
                r_settle.wait();
                h_settle
                    .borrow_mut()
                    .take()
                    .expect("picker spawned")
                    .join()
                    .expect("picker finished");
            });
        });
    });

    let mut reopen = [(0, 50), (1, 50), (2, 50), (3, 50), (4, 50)];
    reopen[w_open].1 = 45;
    reopen[w_peer].1 = 49;
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&reopen, t3), &room.clock, t3);

    assert_ne!(
        members[w_open].load.over.load(SeqCst) & bit,
        0,
        "2 of 5 open must stay narrow and keep w_open closed at 46 without double-counting"
    );
    room.admitted.unbook(Key::Seed(91), FIRST);
}

#[test]
fn reconcile_wide_preserves_newer_narrow_reopen_after_settlement() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 50), (1, 49)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let bit = over_bit(0, 1);
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0);

    // After [50, 49] -> [45, 49] settles wide, fill W1, fill W0 to 50, and cancel W0 back to 45.
    let w0_hook = Arc::clone(&w0);
    super::at_the_settle(move || {
        assert!(room.pick(101, 1, Part::default()));
        for seed in 102..107 {
            assert!(room.pick(seed, 0, Part::default()));
        }
        assert_ne!(w0_hook.load.over.load(SeqCst) & bit, 0, "W0 filled to 50");
        for seed in 102..107 {
            room.admitted.unbook(Key::Seed(seed), FIRST);
        }
        assert_eq!(w0_hook.load.over.load(SeqCst) & bit, 0, "W0 rearmed at 45");
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 45), (1, 49)], t1), &room.clock, t1);

    assert!(room.pick(108, 0, Part::default()));
    assert_ne!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "reconcile_wide must not erase W0's newer narrow reopen armed under the new generation"
    );
    room.admitted.unbook(Key::Seed(101), FIRST);
    room.admitted.unbook(Key::Seed(108), FIRST);
}

#[test]
fn second_pick_before_wide_settlement_preserves_provisional_narrow_close() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([
            BandTerms {
                bands: (-100, -51),
                limit_percent: 40,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-50, -11),
                limit_percent: 50,
                ..BandTerms::default()
            },
        ]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 3)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0), (2, 0)], start), start);
    let members: Vec<Arc<Since>> = (0..3)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 0), (1, 0), (2, 0)], t1), &room.clock, t1);
    let w_open = first_idx.get().expect("first worker observed");

    let mut before = [(0, 0), (1, 0), (2, 0)];
    before[w_open].1 = 50;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&before, t2), &room.clock, t2);
    let bit1 = over_bit(0, 1);
    assert_ne!(members[w_open].load.over.load(SeqCst) & bit1, 0);

    // Reopen w_open to 45 with two continuously open peers; land two top-band picks before settle.
    at_the_stated(move || {
        at_the_stated(move || {
            assert!(room.pick(111, w_open, Part::default()));
            assert!(room.pick(112, w_open, Part::default()));
        });
    });
    let mut after = [(0, 0), (1, 0), (2, 0)];
    after[w_open].1 = 45;
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&after, t3), &room.clock, t3);

    assert_eq!(
        members[w_open].load.over.load(SeqCst) & bit1,
        0,
        "second crossing check before wide settlement must preserve provisional narrow closure"
    );
    for seed in 113..115 {
        assert!(room.pick(seed, w_open, Part::default()));
        assert_eq!(members[w_open].load.over.load(SeqCst) & bit1, 0);
    }
    assert!(room.pick(115, w_open, Part::default()));
    assert_ne!(members[w_open].load.over.load(SeqCst) & bit1, 0);
    for seed in 111..=115 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn unbooking_wide_transition_uses_committed_fetch_add_count() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let bit = over_bit(0, 1);
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };

    assert!(room.pick(1, 0, tok(44)));
    assert!(room.pick(2, 0, tok(6)));
    assert!(room.pick(3, 1, tok(49)));
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0);

    // W1 fills 49 -> 50 right after W0's credit commits 1 -> 2, before any later reread.
    super::at_the_free(move || {
        assert_eq!(room.load_limits.pools[0].free_at(1), 2);
        assert!(room.pick(4, 1, tok(1)));
    });
    room.admitted.unbook(Key::Seed(2), FIRST);

    assert!(room.pick(5, 0, tok(2)));
    assert_eq!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "committed free reaching 2 of 2 must advance wide_gen even if W1 fills immediately after"
    );
    for seed in [1, 3, 4, 5] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn load_panic_during_reconcile_wide_closes_top_band_and_invalidates_rooms() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let mut rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(QUEUED, 1.0), (CostTerm::InFlight, 1.0)], 100.0, None)
    };
    rule.request_terms = super::super::RequestTerms {
        prompt: 0.001,
        output: 0.0,
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let members: Vec<Arc<Since>> = (0..2)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 0), (1, 0)], t1), &room.clock, t1);
    let w_open = first_idx.get().expect("first worker observed");

    let mut closed = [(0, 0), (1, 0)];
    closed[w_open].1 = 50;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&closed, t2), &room.clock, t2);
    assert_ne!(members[w_open].load.over.load(SeqCst) & over_bit(0, 1), 0);
    assert_eq!(members[w_open].load.over.load(SeqCst) & over_bit(0, 0), 0);

    let armed = Arc::new(AtomicBool::new(false));
    let armed_cb = Arc::clone(&armed);
    let target_url = room.workers[w_open].url().to_owned();
    let _hook = on_worker_load(move |w| {
        if armed_cb.load(SeqCst) && w.url() == target_url {
            panic_any("reconcile_wide load panic");
        }
    });

    // Provisionally close w_open at level 1 during wide publication, then panic in reconcile_wide.
    let armed_settle = Arc::clone(&armed);
    at_the_stated(move || {
        let a = Arc::clone(&armed_settle);
        at_the_stated(move || {
            assert!(room.pick(121, w_open, Part::default()));
            super::at_the_settle(move || {
                a.store(true, SeqCst);
            });
        });
    });
    let mut reopen = [(0, 0), (1, 0)];
    reopen[w_open].1 = 45;
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&reopen, t3), &room.clock, t3);
    drop(_hook);

    assert!(
        members[w_open].load.load_panicked.load(SeqCst),
        "reconcile_wide must observe the latched load panic"
    );
    assert_ne!(
        members[w_open].load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "load panic during reconcile_wide must close top band level 0"
    );
    let room_slot = members[w_open].load.stated[0]
        .room
        .as_deref()
        .expect("mixed request room");
    assert_eq!(
        f64::from_bits(room_slot[0].load(SeqCst)),
        f64::NEG_INFINITY,
        "load panic during reconcile_wide must invalidate request rooms"
    );
    room.admitted.unbook(Key::Seed(121), FIRST);
}

#[test]
fn post_flush_recheck_panic_payload_drops_outside_judging_lock() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::engine::framework::admission::{BandEntries, BandTerms};

    struct RecoverOutsideLock {
        room: &'static Room,
        member: Arc<Since>,
        at: Instant,
        armed: Arc<AtomicBool>,
        unlocked: Arc<AtomicBool>,
    }
    impl Drop for RecoverOutsideLock {
        fn drop(&mut self) {
            self.unlocked
                .store(!self.member.load.judging.is_locked(), SeqCst);
            self.armed.store(false, SeqCst);
            self.room.admitted.swept(&self.room.clock, self.at);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Case {
        InFlightProbe,
        CrossedCall,
    }

    for case in [Case::InFlightProbe, Case::CrossedCall] {
        let hold = Hold {
            entries: BandEntries::of([BandTerms {
                bands: (-100, -11),
                limit_percent: 50,
                ..BandTerms::default()
            }]),
            ..COUNT_ONLY
        };
        let rule = LoadLimitRule {
            reopen: 90,
            ..load_limit(&[(CostTerm::InFlight, 1.0)], 100.0, None)
        };
        let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
        let w0 = room
            .admitted
            .member_of(&room.load_limits, 0, (room.ids[0], 0))
            .expect("worker 0");

        let mut w1_guards = Vec::new();
        for _ in 0..50 {
            w1_guards.push(WorkerLoadGuard::with_key(
                Arc::clone(&room.workers[1]),
                None,
            ));
        }
        let mut w0_guards = Vec::new();
        match case {
            Case::InFlightProbe => {
                for _ in 0..50 {
                    w0_guards.push(WorkerLoadGuard::with_key(
                        Arc::clone(&room.workers[0]),
                        None,
                    ));
                }
                let t1 = start + Duration::from_secs(1);
                room.admitted
                    .reported(&room.loads(&[(0, 0), (1, 0)], t1), &room.clock, t1);
                for _ in 0..4 {
                    w0_guards.pop();
                }
            }
            Case::CrossedCall => {
                for slot in 0..50_u64 {
                    assert!(room.pick(slot + 1, 0, Part::default()));
                }
                for slot in 0..4_u64 {
                    room.admitted.unbook(Key::Seed(slot + 1), FIRST);
                }
            }
        }
        assert_ne!(w0.load.over.load(SeqCst) & over_bit(0, 1), 0);

        let armed = Arc::new(AtomicBool::new(false));
        let locked_at_panic = Arc::new(AtomicBool::new(false));
        let unlocked = Arc::new(AtomicBool::new(false));
        let (armed_cb, locked_cb, unlocked_cb, w0_cb) = (
            Arc::clone(&armed),
            Arc::clone(&locked_at_panic),
            Arc::clone(&unlocked),
            Arc::clone(&w0),
        );
        let target_url = room.workers[0].url().to_owned();
        let at = start + Duration::from_secs(2);
        let _hook = on_worker_load(move |w| {
            if armed_cb.load(SeqCst) && w.url() == target_url {
                locked_cb.store(w0_cb.load.judging.is_locked(), SeqCst);
                panic_any(RecoverOutsideLock {
                    room,
                    member: Arc::clone(&w0_cb),
                    at,
                    armed: Arc::clone(&armed_cb),
                    unlocked: Arc::clone(&unlocked_cb),
                });
            }
        });
        let armed_flush = Arc::clone(&armed);
        super::at_the_flush(move || {
            armed_flush.store(true, SeqCst);
        });

        match case {
            Case::InFlightProbe => drop(w0_guards.pop()),
            Case::CrossedCall => room.admitted.unbook(Key::Seed(5), FIRST),
        }
        drop(_hook);

        assert!(
            locked_at_panic.load(SeqCst),
            "{case:?}: post-flush recheck panicked while judging was held"
        );
        assert!(
            unlocked.load(SeqCst),
            "{case:?}: post-flush panic payload must drop outside judging lock"
        );
        drop((w0_guards, w1_guards));
        if matches!(case, Case::CrossedCall) {
            for slot in 5..50_u64 {
                room.admitted.unbook(Key::Seed(slot + 1), FIRST);
            }
        }
    }
}

#[test]
fn concurrent_pick_on_earlier_reopened_worker_during_wide_publication_reconciles() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 4)));
    let start = Instant::now();
    room.staffed(
        &room.loads(&[(0, 50), (1, 50), (2, 50), (3, 50)], start),
        start,
    );
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let bit = over_bit(0, 1);

    // Pub 1: W0 reopens alone (1 of 4, narrow).
    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 45), (1, 47), (2, 47), (3, 47)], t1),
        &room.clock,
        t1,
    );
    assert_eq!(w0.load.over.load(SeqCst) & bit, 0, "W0 open after Pub 1");

    // Pub 2: W1 also reopens (2 of 4, wide). A concurrent pick hits W0 before settle_wide.
    let picked = Rc::new(Cell::new(false));
    let flag = Rc::clone(&picked);
    at_the_stated(move || {
        assert!(room.pick(131, 0, Part::default()));
        flag.set(true);
    });
    let t2 = t1 + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 45), (1, 45), (2, 47), (3, 47)], t2),
        &room.clock,
        t2,
    );
    assert!(picked.get(), "concurrent pick ran during Pub 2");
    assert_eq!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "wide settlement must reconcile W0 even when W0 reopened in an earlier publication"
    );
    for seed in 132..135 {
        assert!(room.pick(seed, 0, Part::default()));
        assert_eq!(w0.load.over.load(SeqCst) & bit, 0);
    }
    assert!(room.pick(135, 0, Part::default()));
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0);
    for seed in 131..=135 {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn peer_closing_debit_cannot_falsely_expire_lone_open_workers_cap() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let bit = over_bit(0, 1);
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };

    assert!(room.pick(1, 0, tok(44)));
    assert!(room.pick(2, 0, tok(6)));
    assert!(room.pick(3, 1, tok(49)));
    assert_ne!(w0.load.over.load(SeqCst) & bit, 0);

    // Pause W1's fill to 50 right after it debits published free (1 -> 0), then unbook W0 to 44.
    super::at_the_debit(move || {
        assert_eq!(room.load_limits.pools[0].free_at(1), 0);
        room.admitted.unbook(Key::Seed(2), FIRST);
    });
    assert!(room.pick(4, 1, tok(1)));

    assert_eq!(w0.load.over.load(SeqCst) & bit, 0, "W0 reopened at 44");
    assert!(room.pick(5, 0, tok(2)));
    assert_ne!(
        w0.load.over.load(SeqCst) & bit,
        0,
        "W0 must close at 46 when published free went 1 -> 0 -> 1 without ever being wide"
    );
    for seed in [1, 3, 4, 5] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn delayed_wide_gen_increment_cannot_expire_newer_narrow_reopen() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 5)));
    let start = Instant::now();
    room.staffed(
        &room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], start),
        start,
    );
    let w3 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[3], 0))
        .expect("worker 3");
    let bit = over_bit(0, 1);
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };

    // Start at [50, 49, 49, 50, 50]: 2 of 5 open.
    assert!(room.pick(1, 0, tok(44)));
    assert!(room.pick(2, 0, tok(6)));
    assert!(room.pick(3, 1, tok(49)));
    assert!(room.pick(4, 2, tok(49)));
    assert!(room.pick(5, 3, tok(44)));
    assert!(room.pick(6, 3, tok(6)));
    assert!(room.pick(7, 4, tok(50)));

    // Pause W0's 50 -> 44 credit at 3/5 open; fill W1 and W2, then unbook W3 to 44 (2/5 open).
    super::at_the_free(move || {
        assert!(room.pick(8, 1, tok(1)));
        assert!(room.pick(9, 2, tok(1)));
        room.admitted.unbook(Key::Seed(6), FIRST);
    });
    room.admitted.unbook(Key::Seed(2), FIRST);

    assert_eq!(w3.load.over.load(SeqCst) & bit, 0, "W3 reopened at 44");
    assert!(room.pick(10, 3, tok(2)));
    assert_ne!(
        w3.load.over.load(SeqCst) & bit,
        0,
        "W3 reopened at 2/5 open must not have its narrow cap expired by W0's earlier wide moment"
    );
    for seed in [1, 3, 4, 5, 7, 8, 9, 10] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn pending_closing_commits_free_debit_and_prov_credit_together() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    #[derive(Clone, Copy, Debug)]
    enum Path {
        RejudgedStep,
        CrossedIn,
    }

    for path in [Path::RejudgedStep, Path::CrossedIn] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            entries: BandEntries::of([BandTerms {
                bands: (-100, -11),
                limit_percent: 50,
                ..BandTerms::default()
            }]),
            ..COUNT_ONLY
        };
        let rule = LoadLimitRule {
            reopen: 90,
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
                100.0,
                Some(&tally),
            )
        };
        let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
        let members: Vec<Arc<Since>> = (0..2)
            .map(|i| {
                room.admitted
                    .member_of(&room.load_limits, 0, (room.ids[i], 0))
                    .expect("counted worker")
            })
            .collect();
        let bit = over_bit(0, 1);
        let tok = |tokens| Part {
            tokens,
            ..Part::default()
        };

        let first_idx = Rc::new(Cell::new(None));
        let seen = Rc::clone(&first_idx);
        let probe = members.clone();
        at_the_stated(move || {
            let idx = probe
                .iter()
                .position(|m| m.load.judging.is_owned_by_current_thread())
                .expect("one member holds judging");
            seen.set(Some(idx));
        });
        let t1 = start + Duration::from_secs(1);
        room.admitted
            .reported(&room.loads(&[(0, 0), (1, 0)], t1), &room.clock, t1);
        let w_open = first_idx.get().expect("first worker observed");

        let mut closed = [(0, 0), (1, 0)];
        closed[w_open].1 = 50;
        if matches!(path, Path::CrossedIn) {
            closed[1 - w_open].1 = 50;
        }
        let t2 = t1 + Duration::from_secs(1);
        room.admitted
            .reported(&room.loads(&closed, t2), &room.clock, t2);
        assert_ne!(members[w_open].load.over.load(SeqCst) & bit, 0);

        let (hit_tx, hit_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel();
        let handle = Rc::new(RefCell::new(None));
        let handle_cb = Rc::clone(&handle);

        at_the_stated(move || {
            let go_tx = Mutex::new(Some(go_tx));
            let go_rx = Mutex::new(Some(go_rx));
            let hit_tx = Mutex::new(Some(hit_tx));
            let hit_rx = Mutex::new(Some(hit_rx));
            let handle_inner = Rc::clone(&handle_cb);
            at_the_stated(move || {
                match path {
                    Path::RejudgedStep => {
                        assert!(room.pick(201, w_open, tok(0)));
                    }
                    Path::CrossedIn => {
                        assert!(room.pick(201, w_open, tok(5)));
                    }
                }
                let hit_tx = hit_tx.lock().take().expect("hit_tx");
                let go_rx = go_rx.lock().take().expect("go_rx");
                let h = thread::spawn(move || match path {
                    Path::RejudgedStep => {
                        super::at_the_closing(move || {
                            let _ = hit_tx.send(());
                            let _ = go_rx.recv();
                        });
                        assert!(room.admitted.sent_booked(
                            (0, Key::Seed(201)),
                            FIRST,
                            (room.ids[w_open], 0),
                            (tok(1), None),
                        ));
                    }
                    Path::CrossedIn => {
                        at_the_rejudge(move || {
                            assert!(room.pick(202, w_open, tok(1)));
                        });
                        super::at_the_closing(move || {
                            let _ = hit_tx.send(());
                            let _ = go_rx.recv();
                        });
                        room.admitted.unbook(Key::Seed(201), FIRST);
                    }
                });
                *handle_inner.borrow_mut() = Some(h);
                hit_rx
                    .lock()
                    .take()
                    .expect("hit_rx")
                    .recv()
                    .expect("closing reached");
                super::at_the_settle(move || {
                    let _ = go_tx.lock().take().expect("go_tx").send(());
                });
            });
        });

        let mut reopen = [(0, 0), (1, 0)];
        reopen[w_open].1 = 45;
        if matches!(path, Path::CrossedIn) {
            reopen[1 - w_open].1 = 45;
        }
        let t3 = t2 + Duration::from_secs(1);
        room.admitted
            .reported(&room.loads(&reopen, t3), &room.clock, t3);
        handle
            .borrow_mut()
            .take()
            .expect("worker handle")
            .join()
            .expect("worker thread");

        assert_eq!(
            members[w_open].load.over.load(SeqCst) & bit,
            0,
            "{path:?}: wide settlement must count provisional capacity atomically with free debit"
        );
        room.admitted.unbook(Key::Seed(201), FIRST);
        if matches!(path, Path::CrossedIn) {
            room.admitted.unbook(Key::Seed(202), FIRST);
        }
    }
}

#[test]
fn credit_after_narrow_settlement_excludes_confirmed_provisional_closure() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let members: Vec<Arc<Since>> = (0..2)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();
    let bit = over_bit(0, 1);
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 0), (1, 0)], t1), &room.clock, t1);
    let w_open = first_idx.get().expect("first worker observed");
    let w_peer = 1 - w_open;

    let mut closed = [(0, 0), (1, 0)];
    closed[w_open].1 = 50;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&closed, t2), &room.clock, t2);
    assert!(room.pick(211, w_peer, tok(44)));
    assert!(room.pick(212, w_peer, tok(6)));
    assert_ne!(members[w_open].load.over.load(SeqCst) & bit, 0);
    assert_ne!(members[w_peer].load.over.load(SeqCst) & bit, 0);

    // W0 reopens at 45 and provisionally closes at 46 while W1 is at 50 (narrow settlement).
    // Right after settlement drops reconcile, W1 unbooks to 44 (only W1 is open: 1 of 2).
    at_the_stated(move || {
        at_the_stated(move || {
            assert!(room.pick(213, w_open, tok(1)));
            super::at_the_settle(move || {
                room.admitted.unbook(Key::Seed(212), FIRST);
            });
        });
    });
    let mut reopen = [(0, 0), (1, 0)];
    reopen[w_open].1 = 45;
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&reopen, t3), &room.clock, t3);

    assert_ne!(
        members[w_open].load.over.load(SeqCst) & bit,
        0,
        "W0 confirmed closed by narrow settlement must not reopen when W1 unbooks after settlement"
    );
    for seed in [211, 213] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn propagated_narrow_cap_over_expired_deeper_level_terminates() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([
            BandTerms {
                bands: (-50, -11),
                limit_percent: 54,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-100, -51),
                limit_percent: 50,
                ..BandTerms::default()
            },
        ]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let (bit1, bit2) = (over_bit(0, 1), over_bit(0, 2));
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };

    fn guard_crossing(limit: usize) {
        let count = Rc::new(Cell::new(0usize));
        fn arm(count: Rc<Cell<usize>>, limit: usize) {
            at_the_crossing(move || {
                let n = count.get() + 1;
                count.set(n);
                assert!(
                    n <= limit,
                    "crossed_in must not recurse indefinitely on propagated narrow cap"
                );
                arm(Rc::clone(&count), limit);
            });
        }
        arm(count, limit);
    }

    fn guard_room(limit: usize) {
        let count = Rc::new(Cell::new(0usize));
        fn arm(count: Rc<Cell<usize>>, limit: usize) {
            super::at_the_room_step(move || {
                let n = count.get() + 1;
                count.set(n);
                assert!(
                    n <= limit,
                    "rejudged_step must not loop indefinitely on propagated narrow cap"
                );
                arm(Rc::clone(&count), limit);
            });
        }
        arm(count, limit);
    }

    // 1. Direct test of crossed_in with L1 active and L2 expired.
    assert!(room.pick(301, 0, tok(44)));
    assert!(room.pick(302, 0, tok(10)));
    assert!(room.pick(303, 1, tok(54)));
    room.admitted.unbook(Key::Seed(302), FIRST);
    assert_eq!(w0.load.over.load(SeqCst) & (bit1 | bit2), 0);
    room.load_limits.pools[0].narrow.lock().wide_gen[1] += 1;
    guard_crossing(8);
    assert!(room.pick(305, 0, tok(5)));
    AT_THE_CROSSING.with(|at| *at.borrow_mut() = None);
    assert_ne!(w0.load.over.load(SeqCst) & bit1, 0);
    assert_ne!(w0.load.over.load(SeqCst) & bit2, 0);

    // 2. Direct test of rejudged_step with L1 active and L2 expired.
    room.admitted.unbook(Key::Seed(305), FIRST);
    assert_eq!(w0.load.over.load(SeqCst) & (bit1 | bit2), 0);
    assert!(room.pick(306, 0, tok(0)));
    room.load_limits.pools[0].narrow.lock().wide_gen[1] += 1;
    guard_room(8);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(306)),
        FIRST,
        (room.ids[0], 0),
        (tok(5), None),
    ));
    super::at_the_room_step(|| {});
    assert_ne!(w0.load.over.load(SeqCst) & bit1, 0);
    assert_ne!(w0.load.over.load(SeqCst) & bit2, 0);

    for seed in [301, 303, 306] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn propagated_narrow_cap_in_rejudged_step_terminates() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([
            BandTerms {
                bands: (-50, -11),
                limit_percent: 54,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-100, -51),
                limit_percent: 50,
                ..BandTerms::default()
            },
        ]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let w0 = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker 0");
    let (bit1, bit2) = (over_bit(0, 1), over_bit(0, 2));
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };

    assert!(room.pick(311, 0, tok(44)));
    assert!(room.pick(312, 0, tok(10)));
    assert!(room.pick(313, 1, tok(54)));
    room.admitted.unbook(Key::Seed(312), FIRST);
    assert!(room.pick(314, 0, tok(0)));
    room.load_limits.pools[0].narrow.lock().wide_gen[1] += 1;

    let count = Rc::new(Cell::new(0usize));
    fn arm(count: Rc<Cell<usize>>) {
        super::at_the_room_step(move || {
            let n = count.get() + 1;
            count.set(n);
            assert!(
                n <= 8,
                "rejudged_step must not loop indefinitely on propagated narrow cap"
            );
            arm(Rc::clone(&count));
        });
    }
    arm(count);
    assert!(room.admitted.sent_booked(
        (0, Key::Seed(314)),
        FIRST,
        (room.ids[0], 0),
        (tok(5), None),
    ));
    super::at_the_room_step(|| {});
    assert_ne!(w0.load.over.load(SeqCst) & bit1, 0);
    assert_ne!(w0.load.over.load(SeqCst) & bit2, 0);
    for seed in [311, 313, 314] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}

#[test]
fn sizing_read_panic_clears_provisional_narrow_close_above_reopen_mark() {
    use crate::{
        document::spec::QueueOrder,
        engine::framework::admission::{BandEntries, BandTerms},
    };

    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            queue_order: QueueOrder::BestFit,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&[(QUEUED, 1.0), (CostTerm::InFlight, 1.0)], 100.0, None)
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 3)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0), (2, 0)], start), start);
    let members: Vec<Arc<Since>> = (0..3)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();
    let bit1 = over_bit(0, 1);

    // Discover which worker is visited last so a hook on the first worker runs before W0 restates.
    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 50), (1, 50), (2, 50)], t1),
        &room.clock,
        t1,
    );
    let w_first = first_idx.get().expect("first worker observed");
    let w0 = (w_first + 1) % 3;

    // Pub 1: W0 reopens alone at 45 (1 of 3, narrow).
    let mut pub1 = [(0, 50), (1, 50), (2, 50)];
    pub1[w0].1 = 45;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&pub1, t2), &room.clock, t2);
    assert_eq!(members[w0].load.over.load(SeqCst) & bit1, 0);

    // Pub 2: peers reopen (wide). Before W0's restate, pick closes W0 provisionally at 46,
    // then a top-band sizing read panics on W0. Healthy restate at 46 must keep W0 closed.
    let armed = Arc::new(AtomicBool::new(false));
    let armed_cb = Arc::clone(&armed);
    let target_url = room.workers[w0].url().to_owned();
    let _hook = on_worker_load(move |w| {
        if armed_cb.load(SeqCst) && w.url() == target_url {
            panic_any("top-band sizing read panic");
        }
    });
    let armed_pub = Arc::clone(&armed);
    at_the_stated(move || {
        assert!(room.pick(401, w0, Part::default()));
        armed_pub.store(true, SeqCst);
        let _ = room.load_limits.measure(0);
        armed_pub.store(false, SeqCst);
    });
    let t3 = t2 + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 45), (1, 45), (2, 45)], t3),
        &room.clock,
        t3,
    );
    drop(_hook);

    assert_ne!(
        members[w0].load.over.load(SeqCst) & bit1,
        0,
        "panic-forced overload must not be undone above hysteresis reopen mark by wide settlement"
    );
    room.admitted.unbook(Key::Seed(401), FIRST);
}

#[test]
fn unwound_publication_retains_settling_keys_for_next_end_wide() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([BandTerms {
            bands: (-100, -11),
            limit_percent: 50,
            ..BandTerms::default()
        }]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    let members: Vec<Arc<Since>> = (0..2)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();
    let bit1 = over_bit(0, 1);

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t1 = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 50), (1, 50)], t1), &room.clock, t1);
    let w_first = first_idx.get().expect("first worker observed");
    let w0 = 1 - w_first;

    let mut narrow = [(0, 50), (1, 50)];
    narrow[w0].1 = 45;
    let t2 = t1 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&narrow, t2), &room.clock, t2);
    assert_eq!(members[w0].load.over.load(SeqCst) & bit1, 0);

    // Queue W0 into settling during publication, then unwind before finish_wide.
    at_the_stated(move || {
        assert!(room.pick(501, w0, Part::default()));
        panic_any("simulated publication unwind");
    });
    let t3 = t2 + Duration::from_secs(1);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted
            .reported(&room.loads(&[(0, 45), (1, 45)], t3), &room.clock, t3);
    }));
    assert!(unwound.is_err(), "publication must unwind at hook");

    // Next incremental publication restates only w_first; W0 must still reconcile via settling.
    let t4 = t3 + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(w_first, 45)], t4), &room.clock, t4);

    assert_eq!(
        members[w0].load.over.load(SeqCst) & bit1,
        0,
        "unwound publication's settling key must reopen on the next publication's end_wide"
    );
    assert_eq!(
        room.load_limits.pools[0].narrow.lock().counts[0][2],
        0,
        "unwound publication must not leak W0's provisional count"
    );
    room.admitted.unbook(Key::Seed(501), FIRST);
}

#[test]
fn recross_during_publication_discounts_pending_prov_release() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let running = CostTerm::Load(LoadField::Running);
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };
    let loads_rq = |room: &Room, rows: &[(usize, i32, i32)], at: Instant| {
        let entries = rows
            .iter()
            .map(|&(idx, r, q)| {
                let mut load = one_rank_load_reqs_only(q, 0.0, 0.0);
                load.loads[0].num_running_reqs = r;
                load.sampled_at = Some(at);
                (room.workers[idx].url().to_owned(), load)
            })
            .collect();
        LoadSnapshot::from_loads_for_test(entries)
    };

    // Path 1: crossed_in re-cross during publication must not double-count W0's prov unit.
    {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            entries: BandEntries::of([BandTerms {
                bands: (-100, -11),
                limit_percent: 50,
                ..BandTerms::default()
            }]),
            ..COUNT_ONLY
        };
        let rule = LoadLimitRule {
            reopen: 90,
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
                100.0,
                Some(&tally),
            )
        };
        let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![rule], 2)));
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
        let members: Vec<Arc<Since>> = (0..2)
            .map(|i| {
                room.admitted
                    .member_of(&room.load_limits, 0, (room.ids[i], 0))
                    .expect("counted worker")
            })
            .collect();
        let bit1 = over_bit(0, 1);

        let first_idx = Rc::new(Cell::new(None));
        let seen = Rc::clone(&first_idx);
        let probe = members.clone();
        at_the_stated(move || {
            let idx = probe
                .iter()
                .position(|m| m.load.judging.is_owned_by_current_thread())
                .expect("one member holds judging");
            seen.set(Some(idx));
        });
        let t1 = start + Duration::from_secs(1);
        room.admitted
            .reported(&room.loads(&[(0, 50), (1, 50)], t1), &room.clock, t1);
        let w_first = first_idx.get().expect("first worker observed");
        let w0 = 1 - w_first;

        let mut narrow = [(0, 50), (1, 50)];
        narrow[w0].1 = 45;
        let t2 = t1 + Duration::from_secs(1);
        room.admitted
            .reported(&room.loads(&narrow, t2), &room.clock, t2);
        assert_eq!(members[w0].load.over.load(SeqCst) & bit1, 0);

        let exposed = Arc::new(AtomicBool::new(false));
        let exposed_cb = Arc::clone(&exposed);
        at_the_stated(move || {
            assert!(room.pick(511, w0, Part::default()));
            super::at_the_free(move || {
                exposed_cb.store(true, SeqCst);
            });
            at_the_rejudge(move || {
                assert!(room.pick(512, w0, Part::default()));
            });
            room.admitted.unbook(Key::Seed(511), FIRST);
        });
        let t3 = t2 + Duration::from_secs(1);
        room.admitted
            .reported(&room.loads(&[(w_first, 50)], t3), &room.clock, t3);
        super::at_the_free(|| {});

        assert!(
            !exposed.load(SeqCst),
            "crossed_in re-cross must not expose transient free capacity by double-counting prov"
        );
        assert_ne!(members[w0].load.over.load(SeqCst) & bit1, 0);
        room.admitted.unbook(Key::Seed(512), FIRST);
    }

    // Path 2: rejudged_step re-evaluation with pending credit + prov_rel must also discount prov.
    {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            entries: BandEntries::of([
                BandTerms {
                    bands: (-100, -11),
                    limit_percent: 50,
                    ..BandTerms::default()
                },
                BandTerms {
                    bands: (-10, -1),
                    limit_percent: 54,
                    ..BandTerms::default()
                },
            ]),
            ..COUNT_ONLY
        };
        let r0 = LoadLimitRule {
            reopen: 90,
            ..load_limit(
                &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
                100.0,
                Some(&tally),
            )
        };
        let r1 = LoadLimitRule {
            reopen: 90,
            ..load_limit(
                &[(running, 1.0), (CostTerm::SentRequests, 1.0)],
                100.0,
                Some(&tally),
            )
        };
        let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![r0, r1], 2)));
        let start = Instant::now();
        room.staffed(&loads_rq(room, &[(0, 0, 0), (1, 0, 0)], start), start);
        let members: Vec<Arc<Since>> = (0..2)
            .map(|i| {
                room.admitted
                    .member_of(&room.load_limits, 0, (room.ids[i], 0))
                    .expect("counted worker")
            })
            .collect();
        let bit1 = over_bit(0, 1);

        let first_idx = Rc::new(Cell::new(None));
        let seen = Rc::clone(&first_idx);
        let probe = members.clone();
        at_the_stated(move || {
            let idx = probe
                .iter()
                .position(|m| m.load.judging.is_owned_by_current_thread())
                .expect("one member holds judging");
            seen.set(Some(idx));
        });
        let t0 = start + Duration::from_secs(1);
        room.admitted.reported(
            &loads_rq(room, &[(0, 0, 0), (1, 0, 0)], t0),
            &room.clock,
            t0,
        );
        let w_first = first_idx.get().expect("first worker observed");
        let w0 = 1 - w_first;

        let t1 = t0 + Duration::from_secs(1);
        room.admitted.reported(
            &loads_rq(room, &[(w0, 0, 54), (w_first, 54, 54)], t1),
            &room.clock,
            t1,
        );
        let t2 = t1 + Duration::from_secs(1);
        room.admitted.reported(
            &loads_rq(room, &[(w0, 47, 45), (w_first, 54, 54)], t2),
            &room.clock,
            t2,
        );
        // Record one send after t2 so tally counts it and stabilize runs its second iteration.
        room.send(&tally, w0, 0, t2 + Duration::from_millis(1));
        assert_eq!(members[w0].load.over.load(SeqCst) & bit1, 0);

        let exposed = Arc::new(AtomicBool::new(false));
        let exposed_cb = Arc::clone(&exposed);
        let handles = Rc::new(RefCell::new(Vec::new()));
        let handles_cb = Rc::clone(&handles);
        let w0_member = Arc::clone(&members[w0]);
        at_the_stated(move || {
            assert!(room.pick(521, w0, tok(4)));
            super::at_the_free(move || {
                exposed_cb.store(true, SeqCst);
            });
            super::at_the_room_step(move || {
                // Iteration 1 clears Rule 0 L1/L2 while setting Rule 1 L2 (step.added != 0).
                assert!(room.pick(522, w0, tok(0)));
                let h1 = thread::spawn(move || {
                    assert!(room.pick(523, w0, tok(0)));
                });
                while w0_member.load.on.requests.load(SeqCst) < 3 {
                    std::hint::spin_loop();
                }
                handles_cb.borrow_mut().push(h1);
                let handles_inner = Rc::clone(&handles_cb);
                let w0_m = Arc::clone(&w0_member);
                super::at_the_room_step(move || {
                    // Iteration 2 sees on.tokens = 4 (load 49) while pending holds L1 (+1, prov).
                    let h2 = thread::spawn(move || {
                        assert!(room.pick(524, w0, tok(4)));
                    });
                    while w0_m.load.on.tokens.load(SeqCst) < 4 {
                        std::hint::spin_loop();
                    }
                    handles_inner.borrow_mut().push(h2);
                });
            });
            room.admitted.unbook(Key::Seed(521), FIRST);
        });
        let t3 = t2 + Duration::from_secs(1);
        room.admitted
            .reported(&loads_rq(room, &[(w_first, 54, 54)], t3), &room.clock, t3);
        super::at_the_free(|| {});
        assert_eq!(
            handles.borrow().len(),
            2,
            "second rejudged_step iteration must run"
        );
        for h in handles.borrow_mut().drain(..) {
            h.join().expect("pick joined");
        }

        assert!(
            !exposed.load(SeqCst),
            "rejudged_step must not expose transient free capacity by double-counting prov"
        );
        assert_ne!(members[w0].load.over.load(SeqCst) & bit1, 0);
        for seed in [522, 523, 524] {
            room.admitted.unbook(Key::Seed(seed), FIRST);
        }
    }
}

#[test]
fn upper_band_credit_does_not_defer_hard_closed_lower_band_prov_release() {
    use crate::engine::framework::admission::{BandEntries, BandTerms};

    let running = CostTerm::Load(LoadField::Running);
    let tok = |tokens| Part {
        tokens,
        ..Part::default()
    };
    let loads_rq = |room: &Room, rows: &[(usize, i32, i32)], at: Instant| {
        let entries = rows
            .iter()
            .map(|&(idx, r, q)| {
                let mut load = one_rank_load_reqs_only(q, 0.0, 0.0);
                load.loads[0].num_running_reqs = r;
                load.sampled_at = Some(at);
                (room.workers[idx].url().to_owned(), load)
            })
            .collect();
        LoadSnapshot::from_loads_for_test(entries)
    };

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let hold = Hold {
        entries: BandEntries::of([
            BandTerms {
                bands: (-100, -11),
                limit_percent: 50,
                ..BandTerms::default()
            },
            BandTerms {
                bands: (-10, -1),
                limit_percent: 54,
                ..BandTerms::default()
            },
        ]),
        ..COUNT_ONLY
    };
    let r0 = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(running, 1.0), (CostTerm::SentRequests, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let r1 = LoadLimitRule {
        reopen: 90,
        ..load_limit(
            &[(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)],
            100.0,
            Some(&tally),
        )
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| vec![r0, r1], 2)));
    let start = Instant::now();
    room.staffed(&loads_rq(room, &[(0, 0, 0), (1, 0, 0)], start), start);
    let members: Vec<Arc<Since>> = (0..2)
        .map(|i| {
            room.admitted
                .member_of(&room.load_limits, 0, (room.ids[i], 0))
                .expect("counted worker")
        })
        .collect();
    let bit_l2 = over_bit(0, 2) | over_bit(1, 2);

    let first_idx = Rc::new(Cell::new(None));
    let seen = Rc::clone(&first_idx);
    let probe = members.clone();
    at_the_stated(move || {
        let idx = probe
            .iter()
            .position(|m| m.load.judging.is_owned_by_current_thread())
            .expect("one member holds judging");
        seen.set(Some(idx));
    });
    let t0 = start + Duration::from_secs(1);
    room.admitted.reported(
        &loads_rq(room, &[(0, 0, 0), (1, 0, 0)], t0),
        &room.clock,
        t0,
    );
    let w1 = first_idx.get().expect("first worker observed");
    let w0 = 1 - w1;

    // W0 opens 54%/50% via Rule 1 while Rule 0 sits open at 48; W1 stays closed.
    let t1 = t0 + Duration::from_secs(1);
    room.admitted.reported(
        &loads_rq(room, &[(w0, 0, 54), (w1, 54, 54)], t1),
        &room.clock,
        t1,
    );
    let t2 = t1 + Duration::from_secs(1);
    room.admitted.reported(
        &loads_rq(room, &[(w0, 48, 45), (w1, 54, 54)], t2),
        &room.clock,
        t2,
    );
    assert_eq!(members[w0].load.over.load(SeqCst) & bit_l2, 0);

    // During publication where W1 reopens at (45, 45), W0 closes provisionally at 54%/50% then
    // cancels 4-token pick alongside two 1-token picks -> (50, 47): only 54% regains room.
    let (hit_tx, hit_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let handle = Rc::new(RefCell::new(None));
    let handle_cb = Rc::clone(&handle);
    let w0_member = Arc::clone(&members[w0]);
    at_the_stated(move || {
        assert!(room.pick(601, w0, tok(4)));
        let w0_m = Arc::clone(&w0_member);
        let h = thread::spawn(move || {
            let pick_h = Rc::new(RefCell::new(None));
            let pick_h_cb = Rc::clone(&pick_h);
            super::at_the_room_step(move || {
                assert!(room.pick(602, w0, tok(1)));
                let ph = thread::spawn(move || {
                    assert!(room.pick(603, w0, tok(1)));
                });
                while w0_m.load.on.requests.load(SeqCst) < 2 {
                    std::hint::spin_loop();
                }
                *pick_h_cb.borrow_mut() = Some(ph);
            });
            super::at_the_free(move || {
                let _ = hit_tx.send(());
                let _ = go_rx.recv();
            });
            room.admitted.unbook(Key::Seed(601), FIRST);
            pick_h
                .borrow_mut()
                .take()
                .expect("pick 603 handle")
                .join()
                .expect("pick 603 joined");
        });
        *handle_cb.borrow_mut() = Some(h);
        hit_rx.recv().expect("level-1 add_free reached");
        let go_tx = Mutex::new(Some(go_tx));
        super::at_the_settle(move || {
            let _ = go_tx.lock().take().expect("go_tx").send(());
        });
    });
    let t3 = t2 + Duration::from_secs(1);
    room.admitted
        .reported(&loads_rq(room, &[(w1, 45, 45)], t3), &room.clock, t3);
    handle
        .borrow_mut()
        .take()
        .expect("unbook handle")
        .join()
        .expect("unbook thread");

    // W1 is the sole open worker at 50%; a pick to (46, 46) must close W1 under its narrow cap.
    assert!(room.pick(604, w1, tok(1)));
    assert_ne!(
        members[w1].load.over.load(SeqCst) & bit_l2,
        0,
        "hard-closed W0 must not keep a deferred 50% prov unit that expires W1's narrow cap"
    );
    for seed in [602, 603, 604] {
        room.admitted.unbook(Key::Seed(seed), FIRST);
    }
}
