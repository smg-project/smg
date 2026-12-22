//! A pick's move and a send's judgment against the reads and the restate that run inside them.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{atomic::Ordering::SeqCst, Arc},
    time::{Duration, Instant},
};

use super::{
    between, load_limit, look, room, DispatchCredit, Key, LoadLimitRule, Part, Room, SentSettings,
    BETWEEN, FIRST, QUEUED,
};
use crate::{
    engine::framework::admission::{over_bit, CROSSED},
    stages::cost_terms::CostTerm,
};

thread_local! {
    /// What a case runs inside a worker's judgment by the test of the bound, between its read
    /// of what a restate stated and its read of the worker's tally.
    static AT_THE_CROSSING: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

/// Runs the step once, where one is set: `Since::crossed` calls it under the test gate.
pub(crate) fn run_the_crossing_step() {
    if let Some(mut step) = AT_THE_CROSSING.with(RefCell::take) {
        step();
    }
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
    member.restated(mark, mark, None);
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
    member.restated(mark, mark, None);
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
fn clearing_restate_racing_pick_does_not_expose_transient_free_or_open() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    assert!(room.pick(1, 0, Part::default()));
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    let seen = Rc::new(RefCell::new(None));
    let probe = Rc::clone(&seen);
    at_the_crossing(move || {
        let free = room.load_limits.pools[0].free[0].load(SeqCst);
        let open = room.load_limits.pools[0].open[0].load(SeqCst);
        *probe.borrow_mut() = Some((free, open));
    });
    let mark = over_bit(0, 0);
    member.restated(mark, 0, None);
    assert_eq!(
        *seen.borrow(),
        Some((0, 0)),
        "clearing restate must defer +free and +open until follow-up crossing settles"
    );
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(room.load_limits.pools[0].open[0].load(SeqCst), 0);
    assert_ne!(member.load.over.load(SeqCst) & mark, 0);
}

#[test]
fn not_ready_clearing_cas_still_recrosses_concurrent_overload() {
    use smg_worker::{
        test_support::{ready_worker, without_runtime_state},
        worker::WorkerStatus,
    };

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let mut r = room(vec![rule], 0);
    let w0 = without_runtime_state(ready_worker("http://not-ready-recross:8000", super::MODEL));
    r.ids.push(super::worker_id(&*w0));
    r.workers = Arc::from([Arc::clone(&w0)]);
    let start = Instant::now();
    r.staffed(&r.loads(&[(0, 0)], start), start);
    let room: &'static Room = Box::leak(Box::new(r));

    assert!(room.pick(1, 0, Part::default()));
    assert!(room.overloaded(0));

    // Worker transitions to Draining with no runtime observer so NOT_READY is added on clear.
    w0.set_status(WorkerStatus::Draining);
    // Right before the clearing CAS writes NOT_READY with over_bit=0, pick 2 sees the old
    // over_bit and skips its fetch_or.
    super::at_the_rejudge(move || {
        assert!(room.pick(2, 0, Part::default()));
    });
    room.admitted.unbook(Key::Seed(1), FIRST);

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "clearing CAS that added NOT_READY must still re-cross concurrent overload"
    );
    assert!(
        room.overloaded(0),
        "worker at limit 1 must still read as overloaded when NOT_READY is stripped"
    );
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(room.load_limits.pools[0].open[0].load(SeqCst), 0);
}

#[test]
fn draining_cas_racing_ready_observer_revalidates_added_not_ready() {
    use smg_worker::{test_support::ready_worker, worker::WorkerStatus};

    use crate::engine::framework::admission::NOT_READY;

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let mut r = room(vec![rule], 0);
    let w0 = ready_worker("http://drain-race-ready:8000", super::MODEL);
    r.ids.push(super::worker_id(&*w0));
    r.workers = Arc::from([Arc::clone(&w0)]);
    let start = Instant::now();
    r.staffed(&r.loads(&[(0, 0)], start), start);
    let room: &'static Room = Box::leak(Box::new(r));
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(room.load_limits.pools[0].open[0].load(SeqCst), 1);

    // Pause the Draining observer right before its CAS adds NOT_READY, flip w0 back to Ready on
    // another thread so the concurrent Ready observer runs immediately, sees NOT_READY still clear
    // and returns early, then let the stale Draining CAS commit.
    let w0_cb = Arc::clone(&w0);
    super::at_the_rejudge(move || {
        std::thread::spawn(move || w0_cb.set_status(WorkerStatus::Ready))
            .join()
            .expect("ready thread");
    });
    w0.set_status(WorkerStatus::Draining);

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("member");
    assert_eq!(
        member.load.over.load(SeqCst) & NOT_READY,
        0,
        "added NOT_READY must be revalidated against live Ready state after CAS"
    );
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(room.load_limits.pools[0].open[0].load(SeqCst), 1);
}

#[test]
fn stale_state_readiness_drain_under_request_metrics_does_not_self_deadlock() {
    use std::sync::mpsc;

    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        test_support::no_health_check,
        worker::WorkerStatus,
    };

    use crate::engine::framework::admission::NOT_READY;

    let config = || CircuitBreakerConfig {
        failure_threshold: 1,
        ..CircuitBreakerConfig::default()
    };
    let retired: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://stale-room-lock:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(config())
            .build(),
    );
    retired.set_status(WorkerStatus::Ready);
    let replacement: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("http://stale-room-lock:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(config())
            .build(),
    );
    assert!(replacement.inherit_shared_state_from(&*retired));
    retired.abort_background_tasks();

    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally));
    rule.request_terms = super::super::RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let mut r = room(vec![rule], 0);
    r.ids.push(super::worker_id(&*replacement));
    r.workers = Arc::from([Arc::clone(&replacement)]);
    let start = Instant::now();
    r.staffed(&r.loads(&[(0, 0)], start), start);
    assert_eq!(r.load_limits.pools[0].free[0].load(SeqCst), 1);
    assert_eq!(r.load_limits.pools[0].open[0].load(SeqCst), 1);

    let member = r
        .admitted
        .member_of(&r.load_limits, 0, (r.ids[0], 0))
        .expect("member");
    assert!(member.load.room_lock.is_some());

    // Tripping the shared breaker through the retired worker inside swept()'s observer deferral
    // queues a stale-state notification that drains into rejudged_step under room_lock.
    let (tx, rx) = mpsc::channel();
    let retired_cb = Arc::clone(&retired);
    let member_check = Arc::clone(&member);
    let limits_check = Arc::clone(&r.load_limits);
    let handle = std::thread::spawn(move || {
        let t1 = start + Duration::from_secs(1);
        look::at_the_look(move || {
            retired_cb.record_circuit_breaker_outcome(false);
        });
        let (_, faults) = r.admitted.swept(&r.clock, t1);
        assert_eq!(faults, 0);
        let _ = tx.send(());
        r
    });
    assert!(
        rx.recv_timeout(Duration::from_secs(2)).is_ok(),
        "draining stale-state readiness notification under request-metrics room_lock deadlocked"
    );
    let _r = handle.join().expect("swept thread");
    assert_ne!(
        member_check.load.over.load(SeqCst) & NOT_READY,
        0,
        "tripped shared breaker must mark replacement NOT_READY"
    );
    assert_eq!(limits_check.pools[0].free[0].load(SeqCst), 0);
    assert_eq!(limits_check.pools[0].open[0].load(SeqCst), 0);
}
