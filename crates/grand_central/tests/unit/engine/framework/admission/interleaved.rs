//! A pick's move and a send's judgment against the reads and the restate that run inside them.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::ready_worker,
};

use super::{
    between, list, load_limit, look, room, worker_id, Admitted, DispatchCredit, Hold, Key,
    LoadLimitRule, Part, Room, SentSettings, BETWEEN, FIRST, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    engine::{
        decision::Target,
        framework::admission::{over_bit, Since, CROSSED},
        records::DecisionClock,
        RefusedPlaces,
    },
    stages::cost_terms::CostTerm,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RefusedSyncPoint {
    BeforeLock,
    BeforePublish,
    AfterPublish,
}

type RefusedSyncHook = Box<dyn FnMut(RefusedSyncPoint, usize)>;

thread_local! {
    /// What a case runs inside a worker's judgment by the test of the bound, between its read
    /// of what a restate stated and its read of the worker's tally.
    static AT_THE_CROSSING: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
    static AT_REFUSED_SYNC: RefCell<Option<RefusedSyncHook>> = const { RefCell::new(None) };
}

/// Runs the step once, where one is set: `Since::crossed` calls it under the test gate.
pub(crate) fn run_the_crossing_step() {
    if let Some(mut step) = AT_THE_CROSSING.with(RefCell::take) {
        step();
    }
}

pub(crate) fn refused_step(point: u8, member: &Since) {
    let point = match point {
        0 => RefusedSyncPoint::BeforeLock,
        1 => RefusedSyncPoint::BeforePublish,
        _ => RefusedSyncPoint::AfterPublish,
    };
    let step = AT_REFUSED_SYNC.with(RefCell::take);
    if let Some(mut step) = step {
        step(point, std::ptr::from_ref(member) as usize);
        AT_REFUSED_SYNC.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(step);
            }
        });
    }
}

fn on_refused_sync(step: impl FnMut(RefusedSyncPoint, usize) + 'static) {
    AT_REFUSED_SYNC.with(|cell| *cell.borrow_mut() = Some(Box::new(step)));
}

fn clear_refused_sync() {
    AT_REFUSED_SYNC.with(|cell| *cell.borrow_mut() = None);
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
        .sent_booked(Key::Seed(1), FIRST, named, (of(61), None));
    drop(BETWEEN.with(RefCell::take));
    assert!(moved, "the part stood on the worker it went to");
    let most = seen.borrow().iter().copied().max();
    assert!(most.is_some_and(|most| most <= 61), "read inside: {seen:?}");
    assert_eq!(member.load.on.read(), (1, 61, 0));
    assert!(room.load_limits.open(), "61 of 100");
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
    // Behind the report's sample: the restate keeps the sends.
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
    member.restated(mark, mark);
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
    member.restated(mark, mark);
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
        // Behind the report's sample: the restate keeps the sends.
        let at = start + Duration::from_secs(1);
        room.send(&tally, 0, sent, at);
        let part = Part {
            tokens: booked,
            uncached: 0,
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
fn forced_refused_sync_cannot_miss_a_joining_list_across_a_release_retry() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let room = Arc::new(room(vec![rule], 1));
    let start = Instant::now();
    let loads = room.loads(&[(0, 0)], start);
    let (_, list_old) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&room.workers, &*room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    let list_old = list_old.expect("initial list refused");
    assert!(room.pick(1, 0, Part::default()));
    assert_eq!(list_old.level_set(0).expect("level 0").refused_count(), 1);

    let named = (room.ids[0], 0);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, named)
        .expect("pool-0 member");
    let workers_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&room.workers[0])]);

    let (at_recheck_tx, at_recheck_rx) = mpsc::channel();
    let (resume_r_tx, resume_r_rx) = mpsc::channel();
    let room_r = Arc::clone(&room);
    let thread_r = thread::spawn(move || {
        let mut fired = false;
        on_refused_sync(move |point, _| {
            if point == RefusedSyncPoint::AfterPublish && !fired {
                fired = true;
                at_recheck_tx.send(()).expect("signal release at recheck");
                resume_r_rx.recv().expect("resume release");
            }
        });
        room_r.admitted.unbook(Key::Seed(1), FIRST);
        clear_refused_sync();
    });
    at_recheck_rx.recv().expect("release paused at recheck");

    let (j_tx, j_rx) = mpsc::channel();
    let j_tx_lock = j_tx.clone();
    let room_j = Arc::clone(&room);
    let loads_j = Arc::clone(&loads);
    let thread_j = thread::spawn(move || {
        let mut notified = false;
        on_refused_sync(move |point, _| {
            if point == RefusedSyncPoint::BeforeLock && !notified {
                notified = true;
                let _ = j_tx_lock.send(false);
            }
        });
        let (_, list_new) = room_j.admitted.staffed_with_refused(
            &room_j.load_limits,
            0,
            (&workers_new, &*room_j.ids, None),
            Some(&loads_j),
            &room_j.clock,
            start,
        );
        clear_refused_sync();
        let _ = j_tx.send(true);
        list_new.expect("joined list refused")
    });
    j_rx.recv().expect("join either returned or reached lock");

    member.load.over.fetch_or(over_bit(0, 0), SeqCst);
    resume_r_tx.send(()).expect("resume release");
    thread_r.join().expect("release finishes");
    member.sync_refused(false);
    let list_new = thread_j.join().expect("join finishes");

    assert_eq!(
        list_new.level_set(0).expect("level 0").refused_count(),
        1,
        "newly joined list must not remain open while member is overloaded"
    );
}

#[test]
fn retired_member_cannot_clear_its_replacements_refusal() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let room = Arc::new(room(vec![rule], 1));
    let start = Instant::now();
    let loads = room.loads(&[(0, 0)], start);
    let (_, list_old) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&room.workers, &*room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    let list_old = list_old.expect("initial list refused");
    let named = (room.ids[0], 0);
    let old_member = room
        .admitted
        .member_of(&room.load_limits, 0, named)
        .expect("old member");

    // Simulate an in-flight crossing on old_member that has written list_old but not
    // yet stored refused_levels.
    old_member.load.over.fetch_or(over_bit(0, 0), SeqCst);
    let (at_publish_tx, at_publish_rx) = mpsc::channel();
    let (resume_t1_tx, resume_t1_rx) = mpsc::channel();
    let old_t1 = Arc::clone(&old_member);
    let thread_t1 = thread::spawn(move || {
        let mut fired = false;
        on_refused_sync(move |point, _| {
            if point == RefusedSyncPoint::BeforePublish && !fired {
                fired = true;
                at_publish_tx.send(()).expect("signal before publish");
                resume_t1_rx.recv().expect("resume old writer");
            }
        });
        old_t1.sync_refused(false);
        clear_refused_sync();
    });
    at_publish_rx
        .recv()
        .expect("old writer paused before publish");

    let replacement = ready_worker(room.workers[0].url(), MODEL);
    let workers_new: Arc<[Arc<dyn Worker>]> = Arc::from([replacement]);
    let (g_tx, g_rx) = mpsc::channel();
    let g_tx_lock = g_tx.clone();
    let room_g = Arc::clone(&room);
    let loads_g = Arc::clone(&loads);
    let old_ptr = Arc::as_ptr(&old_member) as usize;
    let thread_g = thread::spawn(move || {
        let mut notified = false;
        on_refused_sync(move |point, member| {
            if point == RefusedSyncPoint::BeforeLock && member == old_ptr && !notified {
                notified = true;
                let _ = g_tx_lock.send(false);
            }
        });
        let (_, list_new) = room_g.admitted.staffed_with_refused(
            &room_g.load_limits,
            0,
            (&workers_new, &*room_g.ids, None),
            Some(&loads_g),
            &room_g.clock,
            start,
        );
        clear_refused_sync();
        let _ = g_tx.send(true);
        list_new.expect("replacement list refused")
    });

    let returned_early = g_rx.recv().expect("gone either skipped or reached lock");
    resume_t1_tx.send(()).expect("resume old writer");
    thread_t1.join().expect("old writer finishes");
    let list_new = thread_g.join().expect("replacement finishes");

    assert!(
        !returned_early,
        "gone() must wait on old member's refused_state lock before returning"
    );
    assert_eq!(
        list_old.level_set(0).expect("level 0").refused_count(),
        0,
        "gone() must drain and clear old member's stale refusal on surviving list before replacement is booked"
    );
    assert_eq!(
        list_new.level_set(0).expect("level 0").refused_count(),
        0,
        "unbooked replacement list must start open"
    );
    assert!(room.pick(99, 0, Part::default()));
    assert_eq!(
        list_old.level_set(0).expect("level 0").refused_count(),
        1,
        "booking replacement must refuse surviving list"
    );
    assert_eq!(
        list_new.level_set(0).expect("level 0").refused_count(),
        1,
        "booking replacement must refuse new list"
    );
}

#[test]
fn crossing_closes_the_latch_before_waiting_for_refused_sync() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let room = Arc::new(room(vec![rule], 1));
    let start = Instant::now();
    let loads = room.loads(&[(0, 0)], start);
    room.staffed(&loads, start);
    let named = (room.ids[0], 0);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, named)
        .expect("pool-0 member");

    let guard = member.refused_state.lock();
    let (at_lock_tx, at_lock_rx) = mpsc::channel();
    let room_c = Arc::clone(&room);
    let thread_c = thread::spawn(move || {
        let mut fired = false;
        on_refused_sync(move |point, _| {
            if point == RefusedSyncPoint::BeforeLock && !fired {
                fired = true;
                at_lock_tx.send(()).expect("signal crossing at lock");
            }
        });
        assert!(room_c.pick(1, 0, Part::default()));
        clear_refused_sync();
    });

    at_lock_rx
        .recv()
        .expect("crossing reached refused_state lock");
    let closed_before_lock = !room.load_limits.open();
    drop(guard);
    thread_c.join().expect("crossing finishes");

    assert!(
        closed_before_lock,
        "admission latch must close before sync_refused_slow waits on refused_state"
    );
}

#[test]
fn joining_a_list_does_not_sync_unrelated_models_refused_sets() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = || {
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally),
        )]
    };
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit("batch", (i32::MIN, -1), rules(), Hold::NONE, [0]);
    let admitted = Arc::new(admitted);
    let limits_a = admitted.load_limits(0, "model-a").expect("model-a limits");
    let limits_b = admitted.load_limits(0, "model-b").expect("model-b limits");
    let workers_a = list(0, 1);
    let workers_b = list(1, 1);
    let ids_a: Box<[_]> = workers_a.iter().map(|w| worker_id(&**w)).collect();
    let ids_b: Box<[_]> = workers_b.iter().map(|w| worker_id(&**w)).collect();
    let clock = Arc::new(DecisionClock::new());
    let now = Instant::now();

    let (_, list_b) =
        admitted.staffed_with_refused(&limits_b, 0, (&workers_b, &*ids_b, None), None, &clock, now);
    let list_b = list_b.expect("model-b list refused");
    let target_b = Target {
        id: ids_b[0],
        ..Target::default()
    };
    assert!(admitted.record(Key::Seed(1), &limits_b, Part::default(), FIRST, &target_b));
    assert_eq!(list_b.level_set(0).expect("level 0").refused_count(), 1);

    let member_b = admitted
        .member_of(&limits_b, 0, (ids_b[0], 0))
        .expect("model-b member");
    let guard_b = member_b.refused_state.lock();

    let (done_tx, done_rx) = mpsc::channel();
    let admitted_a = Arc::clone(&admitted);
    let limits_a_t = Arc::clone(&limits_a);
    let workers_a_t = Arc::clone(&workers_a);
    let ids_a_t = ids_a.clone();
    let clock_t = Arc::clone(&clock);
    let thread_a = thread::spawn(move || {
        let (_, list_a) = admitted_a.staffed_with_refused(
            &limits_a_t,
            0,
            (&workers_a_t, &*ids_a_t, None),
            None,
            &clock_t,
            now,
        );
        let _ = done_tx.send(list_a.is_some());
    });

    let finished = done_rx.recv_timeout(Duration::from_millis(200));
    drop(guard_b);
    thread_a.join().expect("model-a join finishes");

    assert_eq!(
        finished,
        Ok(true),
        "joining a list for model-a must not block on model-b's refused_state"
    );
}

#[test]
fn restate_does_not_expose_provisional_capacity_while_waiting_on_refused_sync() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sent = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let reported = load_limit(&[(QUEUED, 1.0)], 12.0, None);
    let room = Arc::new(room(vec![sent, reported], 1));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    room.send(&tally, 0, 0, start);
    assert!(!room.load_limits.open());
    room.end(&tally, 0, 0, start);

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");
    let guard = member.refused_state.lock();

    let (at_lock_tx, at_lock_rx) = mpsc::channel();
    let room_s = Arc::clone(&room);
    let room_send = Arc::clone(&room);
    let tally_send = Arc::clone(&tally);
    let thread_s = thread::spawn(move || {
        let mut steps = 0;
        between(move || {
            steps += 1;
            if steps == 2 {
                room_send.send(&tally_send, 0, 0, start + Duration::from_secs(1));
            }
        });
        let mut fired = false;
        on_refused_sync(move |point, _| {
            if point == RefusedSyncPoint::BeforeLock && !fired {
                fired = true;
                let _ = at_lock_tx.send(());
            }
        });
        room_s
            .admitted
            .swept(&room_s.clock, start + Duration::from_secs(1));
        clear_refused_sync();
        drop(BETWEEN.with(RefCell::take));
    });

    at_lock_rx
        .recv()
        .expect("restate reached refused_state lock");
    let saw_provisional_capacity = room.load_limits.candidate(Part::default());
    drop(guard);
    thread_s.join().expect("restate finishes");

    assert!(
        !saw_provisional_capacity,
        "restate must not expose provisional capacity before rechecking a racing send"
    );
    assert!(
        !room.load_limits.open(),
        "the racing send still fills the worker"
    );
}

#[test]
fn joining_list_publishes_unrelated_model_latch_closure_before_forced_refused_sync() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = vec![load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        10.0,
        Some(&tally),
    )];
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit("batch", (i32::MIN, -1), rules, Hold::NONE, [0]);
    let admitted = Arc::new(admitted);
    let limits_a = admitted.load_limits(0, "model-a").expect("model-a limits");
    let limits_b = admitted.load_limits(0, "model-b").expect("model-b limits");
    let limits_c = admitted.load_limits(0, "model-c").expect("model-c limits");
    let workers_a = list(0, 1);
    let workers_b = list(1, 1);
    let workers_c = list(2, 1);
    let ids_a: Box<[_]> = workers_a.iter().map(|w| worker_id(&**w)).collect();
    let ids_b: Box<[_]> = workers_b.iter().map(|w| worker_id(&**w)).collect();
    let ids_c: Box<[_]> = workers_c.iter().map(|w| worker_id(&**w)).collect();
    let clock = Arc::new(DecisionClock::new());
    let now = Instant::now();

    let report_of = |w: &Arc<dyn Worker>, queued: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.sampled_at = Some(at);
        (w.url().to_owned(), report)
    };
    let open_loads = LoadSnapshot::from_loads_for_test(
        [
            report_of(&workers_a[0], 0, now),
            report_of(&workers_b[0], 0, now),
            report_of(&workers_c[0], 0, now),
        ]
        .into_iter()
        .collect(),
    );
    let _ = admitted.staffed_with_refused(
        &limits_a,
        0,
        (&workers_a, &*ids_a, None),
        Some(&open_loads),
        &clock,
        now,
    );
    let _ = admitted.staffed_with_refused(
        &limits_b,
        0,
        (&workers_b, &*ids_b, None),
        Some(&open_loads),
        &clock,
        now,
    );
    let _ = admitted.staffed_with_refused(
        &limits_c,
        0,
        (&workers_c, &*ids_c, None),
        Some(&open_loads),
        &clock,
        now,
    );
    assert!(limits_b.open());
    assert!(limits_c.open());

    // Drop model-c's list and overload model-b via report; hold idle model-a member's bitmap lock.
    drop(workers_c);
    let later = now + Duration::from_secs(1);
    let busy_b = LoadSnapshot::from_loads_for_test(
        [
            report_of(&workers_a[0], 0, later),
            report_of(&workers_b[0], 20, later),
        ]
        .into_iter()
        .collect(),
    );
    let member_a = admitted
        .member_of(&limits_a, 0, (ids_a[0], 0))
        .expect("model-a idle member");
    let member_a_ptr = Arc::as_ptr(&member_a) as usize;
    let guard_a = member_a.refused_state.lock();

    let workers_a2: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers_a[0])]);
    let (at_lock_tx, at_lock_rx) = mpsc::channel();
    let admitted_t = Arc::clone(&admitted);
    let limits_a_t = Arc::clone(&limits_a);
    let ids_a_t = ids_a.clone();
    let clock_t = Arc::clone(&clock);
    let thread_a = thread::spawn(move || {
        let mut fired = false;
        on_refused_sync(move |point, member| {
            if point == RefusedSyncPoint::BeforeLock && member == member_a_ptr && !fired {
                fired = true;
                let _ = at_lock_tx.send(());
            }
        });
        let _ = admitted_t.staffed_with_refused(
            &limits_a_t,
            0,
            (&workers_a2, &*ids_a_t, None),
            Some(&busy_b),
            &clock_t,
            later,
        );
        clear_refused_sync();
    });

    at_lock_rx
        .recv()
        .expect("forced sync reached idle model-a member's refused_state lock");
    let b_closed = !limits_b.open();
    let c_closed = !limits_c.open();
    drop(guard_a);
    thread_a.join().expect("model-a join finishes");

    assert!(!limits_b.open(), "model-b report must overload model-b");
    assert!(!limits_c.open(), "dropping model-c list must close model-c");
    assert!(
        b_closed,
        "unrelated model-b latch closure must publish before forced refused sync waits"
    );
    assert!(
        c_closed,
        "unrelated model-c dropped-list closure must publish before forced refused sync waits"
    );
}

#[test]
fn duplicate_worker_positions_attach_and_sync_refused_once() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let room = room(vec![rule], 1);
    let start = Instant::now();
    let loads = room.loads(&[(0, 0)], start);

    let workers_dup: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&room.workers[0]),
        Arc::clone(&room.workers[0]),
        Arc::clone(&room.workers[0]),
        Arc::clone(&room.workers[0]),
    ]);
    let ids_dup = [room.ids[0]; 4];

    let sync_locks = Arc::new(AtomicUsize::new(0));
    let sync_locks_hook = Arc::clone(&sync_locks);
    on_refused_sync(move |point, _| {
        if point == RefusedSyncPoint::BeforeLock {
            sync_locks_hook.fetch_add(1, SeqCst);
        }
    });
    let (_, list_dup) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&workers_dup, &ids_dup, None),
        Some(&loads),
        &room.clock,
        start,
    );
    clear_refused_sync();
    let list_dup = list_dup.expect("duplicate-position list refused");

    assert_eq!(
        sync_locks.load(SeqCst),
        1,
        "a worker appearing at four positions must run forced refused sync once"
    );
    assert!(room.pick(1, 0, Part::default()));
    assert_eq!(
        list_dup.level_set(0).expect("level 0").refused_count(),
        4,
        "all four duplicate positions must be marked refused"
    );
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(
        list_dup.level_set(0).expect("level 0").refused_count(),
        0,
        "all four duplicate positions must reopen on unbook"
    );
}

#[test]
fn bulk_replacement_rebuilds_refused_links_across_surviving_and_new_lists() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let room = room(vec![rule], 4);
    let start = Instant::now();
    let loads = room.loads(&[(0, 0), (1, 0), (2, 0), (3, 0)], start);

    let (_, list_old) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&room.workers, &*room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    let list_old = list_old.expect("initial list refused");

    let replacements: Arc<[Arc<dyn Worker>]> = Arc::from(
        room.workers
            .iter()
            .map(|w| ready_worker(w.url(), MODEL))
            .collect::<Vec<_>>(),
    );
    let (_, list_new) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&replacements, &*room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    let list_new = list_new.expect("replacement list refused");

    for i in 0..4 {
        assert!(room.pick(10 + i as u64, i, Part::default()));
    }
    assert_eq!(
        list_old.level_set(0).expect("level 0").refused_count(),
        4,
        "all replaced workers must update surviving list"
    );
    assert_eq!(
        list_new.level_set(0).expect("level 0").refused_count(),
        4,
        "all replaced workers must update new list"
    );
    assert_eq!(room.load_limits.overloaded_single_count(0), 4);
}
