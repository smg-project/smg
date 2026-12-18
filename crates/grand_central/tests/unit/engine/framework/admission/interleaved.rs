//! A pick's move and a send's judgment against the reads and the restate that run inside them.

use std::{
    cell::{Cell, RefCell},
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst},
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
    between, list, load_limit, look, measure, room, room_holding, worker_id, Admitted,
    DecisionClock, DispatchCredit, Hold, Key, LoadLimitRule, Part, Room, SentSettings, BETWEEN,
    COUNT_ONLY, FIRST, MAX_AGE, MODEL, QUEUED,
};
use crate::{
    engine::{
        decision::Target,
        framework::admission::{
            at_the_in_flight_read, over_bit, put_out::Carried, uncounted_bit, Since, CROSSED,
            UNCOUNTED,
        },
        records::WorkerVerdict,
        view::Role,
        RefusedPlaces,
    },
    stages::cost_terms::CostTerm,
    tracking::lease::{Lease, Side},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RefusedSyncPoint {
    BeforeLock,
    BeforePublish,
    AfterPublish,
    Prune,
}

type RefusedSyncHook = Box<dyn FnMut(RefusedSyncPoint, usize)>;

thread_local! {
    /// What a case runs inside a worker's judgment by the test of the bound, between its read
    /// of what a restate stated and its read of the worker's tally.
    static AT_THE_CROSSING: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
    /// Once before reading `Worker::runtime_state()` during admission membership changes.
    static AT_THE_RUNTIME_STATE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// Once before reading `Worker::url()` during admission membership changes.
    static AT_THE_URL: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AT_REFUSED_SYNC: RefCell<Option<RefusedSyncHook>> = const { RefCell::new(None) };
}

/// Runs the step once, where one is set: `Since::crossed` calls it under the test gate.
pub(crate) fn run_the_crossing_step() {
    if let Some(mut step) = AT_THE_CROSSING.with(RefCell::take) {
        step();
    }
}

/// Runs the step once, where one is set: `Worker::runtime_state()` resolution calls it under test.
pub(crate) fn run_the_runtime_state_step() {
    if let Some(step) = AT_THE_RUNTIME_STATE.with(RefCell::take) {
        step();
    }
}

/// Runs the step once, where one is set: `Worker::url()` resolution calls it under test.
pub(crate) fn run_the_url_step() {
    if let Some(step) = AT_THE_URL.with(RefCell::take) {
        step();
    }
}

fn at_the_runtime_state(step: impl FnOnce() + 'static) {
    AT_THE_RUNTIME_STATE.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

fn at_the_url(step: impl FnOnce() + 'static) {
    AT_THE_URL.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

pub(crate) fn refused_step(point: u8, member: &Since) {
    let point = match point {
        0 => RefusedSyncPoint::BeforeLock,
        1 => RefusedSyncPoint::BeforePublish,
        2 => RefusedSyncPoint::AfterPublish,
        _ => RefusedSyncPoint::Prune,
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

fn assert_injected_panic(result: thread::Result<()>, expected: &str) {
    let payload = result.expect_err("injected hook must unwind");
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    assert_eq!(
        message,
        Some(expected),
        "catch_unwind must catch the injected panic rather than a setup assertion"
    );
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
fn restate_panic_restores_restating_parity_and_subsequent_release_clears() {
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let (room, start) = leaked(vec![rule]);
    assert!(room.pick(1, 0, Part::default()));
    assert!(room.overloaded(0));
    assert!(!room.load_limits.open());
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");

    at_the_in_flight_read(|| panic!("simulated Worker::load panic during restate"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
    }));
    assert!(unwound.is_err(), "hook must trigger restate unwind");
    assert_eq!(
        member.load.restating.load(SeqCst) & 1,
        0,
        "restate unwind must restore even restating parity"
    );

    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(
        !room.overloaded(0),
        "release after restate unwind must clear overload immediately"
    );
    assert!(
        room.load_limits.open(),
        "latch must reopen immediately after release"
    );
}

#[test]
fn restate_panic_drains_deferred_rejudge_without_aborting() {
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let (room, start) = leaked(vec![rule]);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");

    assert!(room.pick(1, 0, Part::default()));
    assert!(room.overloaded(0));
    at_the_in_flight_read(move || {
        room.admitted.unbook(Key::Seed(1), FIRST);
        panic!("simulated Worker::load panic after deferred release");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(1));
    }));
    assert!(unwound.is_err());
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    assert!(!member.load.rejudge.load(SeqCst));
    assert!(
        !room.overloaded(0),
        "drop guard must drain deferred rejudge on unwind"
    );
    assert!(room.load_limits.open());

    // A second panic inside the drop guard's deferred rejudge must be contained, not abort.
    assert!(room.pick(2, 0, Part::default()));
    assert!(room.overloaded(0));
    at_the_in_flight_read(move || {
        room.admitted.unbook(Key::Seed(2), FIRST);
        at_the_in_flight_read(|| panic!("second Worker::load panic during drop rejudge"));
        panic!("first Worker::load panic during restate");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
    }));
    assert!(unwound.is_err());
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    assert!(!member.load.rejudge.load(SeqCst));
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(3));
    assert!(!room.overloaded(0));
    assert!(room.load_limits.open());
}

#[test]
fn join_runtime_state_panic_leaves_no_orphaned_size_on() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit(
        "in-flight",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)],
        measure::sizing(COUNT_ONLY),
        [0],
    );
    admitted.admit(
        "plain",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally),
        )],
        COUNT_ONLY,
        [1],
    );
    let limits_a = admitted.load_limits(0, "model-a").expect("model-a");
    let limits_b = admitted.load_limits(1, "model-b").expect("model-b");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let w_old = ready_worker("http://worker-join-unwind:8000", "model-a");
    let id = worker_id(&*w_old);
    let key = (id, 0);
    let list_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_old)]);
    let empty_loads = LoadSnapshot::from_loads_for_test(Default::default());
    admitted.staffed(
        &limits_b,
        0,
        (&list_old, &[id], None),
        Some(&empty_loads),
        &clock,
        now,
    );

    let member_b_before = admitted
        .member_of(&limits_b, 0, key)
        .expect("model-b member");
    at_the_runtime_state(|| panic!("simulated runtime_state panic in join"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.staffed(
            &limits_a,
            0,
            (&list_old, &[id], None),
            Some(&empty_loads),
            &clock,
            now,
        );
    }));
    assert!(unwound.is_err());
    let sizing_a = limits_a.pools[0].sizing.as_deref().expect("sized pool");
    assert!(
        sizing_a.lock().is_empty(),
        "panicking join must not leave an orphaned size_on entry"
    );
    assert_eq!(member_b_before.memberships(key), 1);
    assert!(limits_b.open());
}

#[test]
fn stand_as_runtime_state_panic_keeps_registration_and_memberships() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit(
        "in-flight",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)],
        measure::sizing(COUNT_ONLY),
        [0],
    );
    admitted.admit(
        "plain",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally),
        )],
        COUNT_ONLY,
        [1],
    );
    let limits_a = admitted.load_limits(0, "model-a").expect("model-a");
    let limits_b = admitted.load_limits(1, "model-b").expect("model-b");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let url = "http://worker-unwind:8000";

    let w_old = ready_worker(url, "model-a");
    let id = worker_id(&*w_old);
    let key = (id, 0);
    let list_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_old)]);
    let empty_loads = LoadSnapshot::from_loads_for_test(Default::default());
    admitted.staffed(
        &limits_a,
        0,
        (&list_old, &[id], None),
        Some(&empty_loads),
        &clock,
        now,
    );
    admitted.staffed(
        &limits_b,
        0,
        (&list_old, &[id], None),
        Some(&empty_loads),
        &clock,
        now,
    );
    let member_a_before = admitted
        .member_of(&limits_a, 0, key)
        .expect("model-a member");
    let member_b_before = admitted
        .member_of(&limits_b, 0, key)
        .expect("model-b member");
    let sizing_a = limits_a.pools[0].sizing.as_deref().expect("sized pool");
    assert!(limits_a.open());
    assert!(limits_b.open());

    // stand_as when held has both in_flight (sized) and plain memberships.
    let w_bad = ready_worker(url, "model-a");
    let list_bad: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_bad)]);
    at_the_runtime_state(|| panic!("simulated runtime_state panic during stand_as"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.staffed(
            &limits_a,
            0,
            (&list_bad, &[id], None),
            Some(&empty_loads),
            &clock,
            now,
        );
    }));
    assert!(unwound.is_err());
    {
        let kept = admitted.kept.lock();
        let held = kept.workers.get(&key).expect("held survives");
        assert!(
            held.holds(&w_old),
            "stand_as panic must keep old registration"
        );
        assert_eq!(held.of.len(), 2, "all memberships must stay attached");
        assert!(Arc::ptr_eq(&held.of[0].since, &member_a_before));
        assert!(Arc::ptr_eq(&held.of[1].since, &member_b_before));
    }
    assert_eq!(member_a_before.memberships(key), 2);
    assert_eq!(member_b_before.memberships(key), 2);
    assert!(
        sizing_a
            .lock()
            .get(&key)
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|load| Arc::ptr_eq(&load, &member_a_before.load)),
        "size_on must still point to old registration's load"
    );
    assert!(limits_a.open());
    assert!(limits_b.open());

    // stand_as when held only has a non-in_flight member and joins an in_flight limit.
    let url2 = "http://worker-unwind-2:8000";
    let w2_old = ready_worker(url2, "model-a");
    let id2 = worker_id(&*w2_old);
    let key2 = (id2, 0);
    let list2_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2_old)]);
    admitted.staffed(
        &limits_b,
        0,
        (&list2_old, &[id2], None),
        Some(&empty_loads),
        &clock,
        now,
    );
    let member2_b = admitted
        .member_of(&limits_b, 0, key2)
        .expect("worker 2 model-b member");
    let w2_bad = ready_worker(url2, "model-a");
    let list2_bad: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w2_bad)]);
    at_the_runtime_state(|| panic!("simulated runtime_state panic before stand_as+join"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.staffed(
            &limits_a,
            0,
            (&list2_bad, &[id2], None),
            Some(&empty_loads),
            &clock,
            now,
        );
    }));
    assert!(unwound.is_err());
    {
        let kept = admitted.kept.lock();
        let held = kept.workers.get(&key2).expect("held survives");
        assert!(
            held.holds(&w2_old),
            "old worker registration must remain intact"
        );
        assert_eq!(held.of.len(), 1);
    }
    assert_eq!(member2_b.memberships(key2), 1);
    assert!(limits_b.open());

    // Whole-pass sweep retires leaving members before stand_as can panic on surviving list.
    let w_rep = ready_worker(url, "model-a");
    let list_rep: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_rep)]);
    admitted.staffed(
        &limits_a,
        0,
        (&list_rep, &[id], None),
        Some(&empty_loads),
        &clock,
        now,
    );
    let member_a_rep = admitted
        .member_of(&limits_a, 0, key)
        .expect("replacement model-a member");
    let member_b_rep = admitted
        .member_of(&limits_b, 0, key)
        .expect("replacement model-b member");
    let limits_c = admitted.load_limits(1, "model-c").expect("model-c");
    let list_c: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_rep)]);
    admitted.staffed(
        &limits_c,
        0,
        (&list_c, &[id], None),
        Some(&empty_loads),
        &clock,
        now,
    );
    let member_c_rep = admitted
        .member_of(&limits_c, 0, key)
        .expect("model-c member");
    drop(list_rep);
    drop(list_c);
    at_the_runtime_state(|| panic!("simulated runtime_state panic during sweep stand_as"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.swept(&clock, now + Duration::from_secs(1));
    }));
    assert!(unwound.is_err());
    assert_eq!(
        member_c_rep.memberships(key),
        0,
        "leaving membership must be retired even when stand_as panics"
    );
    assert_ne!(member_a_rep.memberships(key), 0);
    assert_ne!(member_b_rep.memberships(key), 0);
}

#[test]
fn restate_defers_free_capacity_across_racing_send_recheck() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let sent = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let reported = load_limit(&[(QUEUED, 1.0)], 12.0, None);
    let (room, start) = leaked(vec![sent, reported]);
    room.send(&tally, 0, 0, start);
    assert!(!room.load_limits.open());
    room.end(&tally, 0, 0, start);

    let observed = Rc::new(Cell::new(None));
    let observed_in = Rc::clone(&observed);
    let mut steps = 0;
    between(move || {
        steps += 1;
        if steps == 2 {
            room.send(&tally, 0, 0, start + Duration::from_secs(1));
            let observed_cross = Rc::clone(&observed_in);
            AT_THE_CROSSING.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    let free = room.load_limits.pools[0].free[0].load(SeqCst);
                    let candidate = room.load_limits.candidate(Part::default());
                    observed_cross.set(Some((free, candidate)));
                }));
            });
        }
    });
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    drop(BETWEEN.with(RefCell::take));

    let (free_seen, saw_candidate) = observed
        .get()
        .expect("racing-send recheck must run inside restated");
    assert_eq!(
        free_seen, 0,
        "restate must not publish provisional +free before rechecking a racing send"
    );
    assert!(
        !saw_candidate,
        "restate must not expose provisional candidate capacity before rechecking a racing send"
    );
    assert!(!room.load_limits.open());
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
}

#[test]
fn restate_restores_marks_on_recheck_unwind_and_reports_initial_room() {
    // Part A: first restate moving UNCOUNTED|UNREPORTED -> 0 must report restored room.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let queued = load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        10.0,
        Some(&tally),
    );
    let room_a = room_holding(COUNT_ONLY, |_| vec![queued], 1);
    let start = Instant::now();
    let empty = LoadSnapshot::from_loads_for_test(Default::default());
    room_a.staffed(&empty, start);
    let member_a = room_a
        .admitted
        .member_of(&room_a.load_limits, 0, (room_a.ids[0], 0))
        .expect("pool-0 member");
    let initial = member_a.load.over.load(SeqCst);
    assert_ne!(initial & UNCOUNTED, 0);
    assert_eq!(room_a.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(
        member_a.restated(initial, 0),
        "first restate restoring free room must return true to wake waiters"
    );
    assert_eq!(room_a.load_limits.pools[0].free[0].load(SeqCst), 1);

    // Part B: panic during racing-send recheck restores cleared marks and keeps capacity closed.
    let sent = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let reported = load_limit(&[(QUEUED, 1.0)], 12.0, None);
    let (room_b, start_b) = leaked(vec![sent, reported]);
    let member_b = room_b
        .admitted
        .member_of(&room_b.load_limits, 0, (room_b.ids[0], 0))
        .expect("pool-0 member");
    room_b.send(&tally, 0, 0, start_b);
    assert!(!room_b.load_limits.open());
    room_b.end(&tally, 0, 0, start_b);

    let mut steps = 0;
    let tally_in = Arc::clone(&tally);
    between(move || {
        steps += 1;
        if steps == 2 {
            room_b.send(&tally_in, 0, 0, start_b + Duration::from_secs(1));
            AT_THE_CROSSING.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(|| {
                    panic!("simulated panic during restated racing-send recheck");
                }));
            });
        }
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room_b
            .admitted
            .swept(&room_b.clock, start_b + Duration::from_secs(1));
    }));
    drop(BETWEEN.with(RefCell::take));
    assert!(unwound.is_err());
    assert_eq!(
        member_b.load.restating.load(SeqCst) & 1,
        0,
        "restating must return to even after recheck unwind"
    );
    assert_ne!(
        member_b.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "interrupted recheck must restore cleared overload mark"
    );
    assert_eq!(
        room_b.load_limits.pools[0].free[0].load(SeqCst),
        0,
        "interrupted recheck must not publish provisional +free"
    );
    assert!(
        !room_b.load_limits.open(),
        "interrupted recheck must keep the latch closed"
    );
    assert!(
        !room_b.load_limits.candidate(Part::default()),
        "interrupted recheck must not expose provisional candidate capacity"
    );
    assert!(
        room_b.overloaded(0),
        "interrupted recheck must keep the overload verdict true"
    );

    // Once the racing send ends, a clean restate revalidates and reopens.
    room_b.end(&tally, 0, 0, start_b + Duration::from_secs(1));
    room_b
        .admitted
        .swept(&room_b.clock, start_b + Duration::from_secs(2));
    assert_eq!(member_b.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(room_b.load_limits.pools[0].free[0].load(SeqCst), 1);
    assert!(room_b.load_limits.open());
}

#[test]
fn restate_unwind_before_publish_restores_drained_sends() {
    for (sent, booked, open) in [(6, 4, false), (4, 6, true)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
        let (room, start) = leaked(vec![rule]);
        let member = room
            .admitted
            .member_of(&room.load_limits, 0, (room.ids[0], 0))
            .expect("pool-0 member");
        let at = start + Duration::from_secs(1);
        room.send(&tally, 0, sent, at);
        let part = Part {
            tokens: booked,
            uncached: 0,
        };
        assert!(room.pick(1, 0, part));
        assert!(!room.load_limits.open());

        look::on_the_look_step(move || {
            room.admitted.unbook(Key::Seed(1), FIRST);
            panic!("simulated panic between send drain and stated publication");
        });
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            room.admitted.swept(&room.clock, at);
        }));
        assert!(unwound.is_err());
        assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
        assert_eq!(
            member.load.on.read(),
            (1, i64::from(sent), 0),
            "drained sends must be restored to on tally on unwind"
        );
        assert_eq!(
            member.load.sent.read(),
            (1, i64::from(sent), 0),
            "drained sends must be restored to sent tally on unwind"
        );
        assert_eq!(
            room.load_limits.open(),
            open,
            "{sent} sent against the reopen mark of 5 after unwind"
        );
        assert_eq!(room.overloaded(0), !open);

        // Follow-up restate drains the restored sends cleanly with no drift.
        room.admitted.swept(&room.clock, at);
        assert_eq!(member.load.on.read(), (0, 0, 0));
        assert_eq!(member.load.sent.read(), (0, 0, 0));
        assert_eq!(room.load_limits.open(), open);
    }
}

#[test]
fn restate_unwind_after_stated_restores_prior_stated_values() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let reported = load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        2.0,
        Some(&tally),
    );
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room, start) = leaked(vec![reported, in_flight]);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");
    // Fresh report with 2 queued -> rule 0 is overloaded; rule 1 is under cap.
    let reported_at = start + Duration::from_secs(1);
    room.admitted.reported(
        &room.loads(&[(0, 2)], reported_at),
        &room.clock,
        reported_at,
    );
    assert!(room.overloaded(0));
    assert!(!room.load_limits.open());
    // Hold one booking so releasing it during the next restate sets `rejudge`.
    assert!(room.pick(1, 0, Part::default()));

    // Advance past report expiry so loop 1 marks rule 0 uncounted (`stated[0].cap = INFINITY`),
    // then panic in loop 2 when reading rule 1's live `in_flight` before `since.restated`.
    let expired = reported_at + MAX_AGE + Duration::from_secs(1);
    at_the_in_flight_read(move || {
        room.admitted.unbook(Key::Seed(1), FIRST);
        panic!("simulated Worker::load panic after loop 1 updated stated");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.swept(&room.clock, expired);
    }));
    assert!(unwound.is_err());
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "unwind before restated must restore prior stated.cap so deferred rejudge keeps rule 0 overloaded"
    );
    assert!(!room.load_limits.open());
}

#[test]
fn stabilize_restores_marks_on_recheck_unwind() {
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let (room, _) = leaked(vec![rule]);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");
    assert!(room.pick(1, 0, Part::default()));
    assert!(!room.load_limits.open());

    // First `load.in_flight()` runs in `rejudged_step` (sees 0, clears the mark);
    // second runs in `in_flight_past_near` during the racing-send recheck and panics.
    at_the_in_flight_read(move || {
        at_the_in_flight_read(move || {
            panic!("simulated Worker::load panic during stabilize recheck");
        });
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.unbook(Key::Seed(1), FIRST);
    }));
    assert!(unwound.is_err());
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "stabilize unwind during recheck must restore cleared overload mark"
    );
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(!room.load_limits.open());
}

#[test]
fn stand_as_skipped_runtime_resolution_does_not_mask_join() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(2, max_age);
    admitted.admit(
        "in-flight",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None)],
        COUNT_ONLY,
        [0],
    );
    admitted.admit(
        "plain",
        (i32::MIN, -1),
        vec![load_limit(
            &[(CostTerm::SentRequests, 1.0)],
            1.0,
            Some(&tally),
        )],
        COUNT_ONLY,
        [1],
    );
    let limits_if = admitted.load_limits(0, "model-a").expect("model-a");
    let limits_plain = admitted.load_limits(1, "model-b").expect("model-b");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let url = "http://worker-stand-as-none:8000";
    let w1 = ready_worker(url, "model-a");
    let id = worker_id(&*w1);
    let key = (id, 0);
    let list1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w1)]);
    let empty_loads = LoadSnapshot::from_loads_for_test(Default::default());
    admitted.staffed(
        &limits_plain,
        0,
        (&list1, &[id], None),
        Some(&empty_loads),
        &clock,
        now,
    );

    let w2 = ready_worker(url, "model-a");
    assert!(w2.runtime_state().is_some(), "ready_worker has a runtime");
    let mut kept = admitted.kept.lock();
    let held = kept.workers.get_mut(&key).expect("worker held");
    let mut to_sync = Vec::new();
    let resolved = held.stand_as(&w2, key, None, false, None, &mut to_sync);
    assert!(
        resolved.is_none(),
        "stand_as must return None when runtime resolution was skipped"
    );
    held.join(&limits_if, 0, key, None, resolved.as_ref());
    let member = held
        .of
        .iter()
        .find(|m| m.pool == 0 && Arc::ptr_eq(&m.load_limits, &limits_if))
        .expect("in-flight member joined");
    assert!(
        !member.unobservable,
        "join must resolve runtime_state when stand_as skipped it"
    );
    assert!(
        !limits_if.needs_unobservable_recheck(),
        "worker with a runtime must register an observer instead of unobservable"
    );
}

#[test]
fn restate_rollback_rejudges_racing_pick_and_closes_when_recheck_panics() {
    // Part A: report drop raises `near` from 1 to 2; racing pick sets no mark;
    // later rule panics in loop 2; rollback restores queued=1 and must rejudge to close.
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let reported = load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        2.0,
        Some(&tally),
    );
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room_a, start_a) = leaked(vec![reported, in_flight]);
    let member_a = room_a
        .admitted
        .member_of(&room_a.load_limits, 0, (room_a.ids[0], 0))
        .expect("pool-0 member");
    let t1 = start_a + Duration::from_secs(1);
    room_a
        .admitted
        .reported(&room_a.loads(&[(0, 1)], t1), &room_a.clock, t1);
    assert!(room_a.load_limits.open());
    assert!(!room_a.overloaded(0));

    let t2 = start_a + Duration::from_secs(2);
    let member_a_in = Arc::clone(&member_a);
    let picked_a = Arc::new(AtomicBool::new(false));
    let rejudge_before_a = Arc::new(AtomicBool::new(true));
    let over_before_a = Arc::new(AtomicU64::new(u64::MAX));
    let picked_a_in = Arc::clone(&picked_a);
    let rejudge_before_a_in = Arc::clone(&rejudge_before_a);
    let over_before_a_in = Arc::clone(&over_before_a);
    at_the_in_flight_read(move || {
        picked_a_in.store(room_a.pick(1, 0, Part::default()), SeqCst);
        rejudge_before_a_in.store(member_a_in.load.rejudge.load(SeqCst), SeqCst);
        over_before_a_in.store(member_a_in.load.over.load(SeqCst), SeqCst);
        panic!("simulated Worker::load panic after racing pick");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room_a
            .admitted
            .reported(&room_a.loads(&[(0, 0)], t2), &room_a.clock, t2);
    }));
    assert_injected_panic(unwound, "simulated Worker::load panic after racing pick");
    assert!(picked_a.load(SeqCst), "racing pick must succeed");
    assert!(
        !rejudge_before_a.load(SeqCst),
        "racing pick against raised near must not set rejudge"
    );
    assert_eq!(
        over_before_a.load(SeqCst) & over_bit(0, 0),
        0,
        "racing pick against raised near must not set overload mark"
    );
    assert_eq!(member_a.load.restating.load(SeqCst) & 1, 0);
    assert_ne!(
        member_a.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "rollback must rejudge restored snapshot and mark rule 0 overloaded at 2/2"
    );
    assert_eq!(room_a.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(!room_a.load_limits.open());
    assert!(room_a.overloaded(0));

    room_a.admitted.unbook(Key::Seed(1), FIRST);
    assert!(room_a.load_limits.open());
    assert!(!room_a.overloaded(0));

    // Part B: send lands between send drain and panic in object_stated (no report change);
    // rollback restores drained sends and must rejudge to mark 6 + 5 >= 10 overloaded.
    let tally_b = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally_b));
    let (room_b, start_b) = leaked(vec![tokens]);
    let member_b = room_b
        .admitted
        .member_of(&room_b.load_limits, 0, (room_b.ids[0], 0))
        .expect("pool-0 member");
    let at_b = start_b + Duration::from_secs(1);
    room_b.send(&tally_b, 0, 6, at_b);
    assert!(room_b.load_limits.open());

    let tally_b_in = Arc::clone(&tally_b);
    let member_b_in = Arc::clone(&member_b);
    let over_before_b = Arc::new(AtomicU64::new(u64::MAX));
    let over_before_b_in = Arc::clone(&over_before_b);
    look::on_the_look_step(move || {
        room_b.send(&tally_b_in, 0, 5, at_b);
        over_before_b_in.store(member_b_in.load.over.load(SeqCst), SeqCst);
        panic!("simulated panic between send drain and stated publication");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room_b.admitted.swept(&room_b.clock, at_b);
    }));
    assert_injected_panic(
        unwound,
        "simulated panic between send drain and stated publication",
    );
    assert_eq!(
        over_before_b.load(SeqCst) & over_bit(0, 0),
        0,
        "send against drained tally must not set overload mark"
    );
    assert_eq!(member_b.load.restating.load(SeqCst) & 1, 0);
    assert_ne!(
        member_b.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "rollback must rejudge after restoring drained sends with racing send"
    );
    assert_eq!(room_b.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(!room_b.load_limits.open());
    assert!(room_b.overloaded(0));

    // Part C: persistent Worker::load panic also fails rollback's recheck;
    // admission must stay closed until a clean restate succeeds.
    let tally_c = Arc::new(DispatchCredit::new(SentSettings::default()));
    let reported_c = load_limit(
        &[(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)],
        2.0,
        Some(&tally_c),
    );
    let in_flight_c = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room_c, start_c) = leaked(vec![reported_c, in_flight_c]);
    let member_c = room_c
        .admitted
        .member_of(&room_c.load_limits, 0, (room_c.ids[0], 0))
        .expect("pool-0 member");
    let c1 = start_c + Duration::from_secs(1);
    room_c
        .admitted
        .reported(&room_c.loads(&[(0, 1)], c1), &room_c.clock, c1);
    assert!(room_c.load_limits.open());

    let c2 = start_c + Duration::from_secs(2);
    let picked_c = Arc::new(AtomicBool::new(false));
    let picked_c_in = Arc::clone(&picked_c);
    at_the_in_flight_read(move || {
        picked_c_in.store(room_c.pick(1, 0, Part::default()), SeqCst);
        at_the_in_flight_read(|| panic!("persistent Worker::load panic during rollback recheck"));
        panic!("simulated Worker::load panic in loop 2");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room_c
            .admitted
            .reported(&room_c.loads(&[(0, 0)], c2), &room_c.clock, c2);
    }));
    assert_injected_panic(unwound, "simulated Worker::load panic in loop 2");
    assert!(picked_c.load(SeqCst), "racing pick must succeed");
    assert_eq!(member_c.load.restating.load(SeqCst) & 1, 0);
    assert_eq!(
        room_c.load_limits.pools[0].free[0].load(SeqCst),
        0,
        "failed rollback recheck must not leave worker room open"
    );
    assert!(
        !room_c.load_limits.open(),
        "failed rollback recheck must keep admission closed"
    );
    assert!(room_c.overloaded(0));

    // Once Worker::load stops panicking and load drops, a clean restate reopens.
    room_c.admitted.unbook(Key::Seed(1), FIRST);
    room_c
        .admitted
        .swept(&room_c.clock, start_c + Duration::from_secs(3));
    assert!(room_c.load_limits.open());
    assert!(!room_c.overloaded(0));
}

#[test]
fn failed_rollback_recheck_reopens_at_unchanged_load_and_preserves_genuine_overload() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room, start) = leaked(vec![tokens, in_flight]);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");
    let at = start + Duration::from_secs(1);

    // Steady at 6/10 tokens (above the 50% reopen mark of 5, below the ceiling of 10).
    room.send(&tally, 0, 6, at);
    room.admitted.swept(&room.clock, at);
    assert_eq!(room.first().0, 6.0);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
    assert!(!room.overloaded(0));

    // Both restate and its rollback recheck panic on Worker::load.
    at_the_in_flight_read(|| {
        at_the_in_flight_read(|| panic!("persistent Worker::load panic during rollback recheck"));
        panic!("simulated Worker::load panic in loop 2");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.swept(&room.clock, at);
    }));
    assert_injected_panic(unwound, "simulated Worker::load panic in loop 2");
    let over_after_panic = member.load.over.load(SeqCst);
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(!room.load_limits.open());
    assert!(room.overloaded(0));
    assert_eq!(
        room.first(),
        (0.0, 0.0, 0),
        "uncounted fallback member must be excluded from usage metrics"
    );

    // Once Worker::load recovers, a clean restate at unchanged 6/10 load must reopen.
    room.admitted.swept(&room.clock, at);
    assert_eq!(room.first().0, 6.0);
    assert!(
        room.load_limits.open(),
        "clean restate at unchanged 6/10 load must reopen a rule that never crossed"
    );
    assert!(!room.overloaded(0));
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert_eq!(
        over_after_panic & (over_bit(0, 0) | over_bit(1, 0)),
        0,
        "failed rollback recheck must not record genuine overload bits"
    );
    assert_eq!(
        over_after_panic & (uncounted_bit(0) | uncounted_bit(1)),
        uncounted_bit(0) | uncounted_bit(1),
        "failed rollback recheck must mark send-reading rules uncounted"
    );

    // A genuine prior overload crossing must stay closed by hysteresis at 6/10 across a double panic.
    let four = Part {
        tokens: 4,
        uncached: 0,
    };
    assert!(room.pick(1, 0, four));
    assert!(!room.load_limits.open());
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert!(!room.load_limits.open());

    at_the_in_flight_read(|| {
        at_the_in_flight_read(|| panic!("persistent Worker::load panic during rollback recheck"));
        panic!("simulated Worker::load panic in loop 2");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.swept(&room.clock, at);
    }));
    assert_injected_panic(unwound, "simulated Worker::load panic in loop 2");
    assert_ne!(member.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_ne!(member.load.over.load(SeqCst) & uncounted_bit(0), 0);
    assert!(!room.load_limits.open());

    room.admitted.swept(&room.clock, at);
    assert_eq!(
        member.load.over.load(SeqCst) & (uncounted_bit(0) | uncounted_bit(1)),
        0
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "genuine overload hysteresis must survive a failed rollback recheck"
    );
    assert!(!room.load_limits.open());
    assert!(room.overloaded(0));

    // Dropping below the reopen mark clears the genuine overload.
    room.end(&tally, 0, 6, at);
    room.admitted.swept(&room.clock, at);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
    assert!(!room.overloaded(0));
}

#[test]
fn restate_rollback_keeps_prior_parts_and_before_end_without_double_counting() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(
        look::putting_out(),
        |_| vec![tokens, in_flight],
        1,
    )));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let at = start + Duration::from_secs(1);

    // Request 1 (6 tokens) is listed in a preemptible band, dispatched, and stated.
    let victim = Part {
        tokens: 6,
        uncached: 0,
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, victim));
    let listed = room
        .admitted
        .list_placed(
            &room.load_limits,
            (victim, FIRST, -50),
            &target,
            Carried::default(),
        )
        .expect("preemptible band is listed");
    let lease = Lease {
        issued_micros: room.clock.micros(at),
        tokens: 6,
        ..Lease::default()
    };
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    assert!(room
        .admitted
        .sent_booked(Key::Seed(1), FIRST, (room.ids[0], 0), (victim, None)));
    room.load_limits
        .sent_listed(&listed, Side::Single, Some((6, 0)));
    room.admitted.swept(&room.clock, at);
    assert_eq!(room.first().0, 6.0);
    assert!(!room.overloaded(0));

    // Request 2 (4 tokens) fills the worker to 10/10 and marks rule 0 overloaded.
    room.send(&tally, 0, 4, at);
    assert_eq!(room.first().0, 10.0);
    assert!(room.overloaded(0));

    // Next restate stages 10 tokens in loop 1 then panics in loop 2; rollback restores on=4.
    at_the_in_flight_read(|| panic!("simulated Worker::load panic after loop 1"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.swept(&room.clock, at);
    }));
    assert!(unwound.is_err());

    let usage = room.first().0;
    let evicted = room.load_limits.put_out(0, None);
    assert_eq!(
        (usage, evicted),
        (10.0, Some(-50)),
        "rolled-back restate must keep prior member.parts (usage 10, not 14) and before_end (evicting 6 leaves 4 <= 5)"
    );

    // Follow-up clean restate drains restored sends and keeps usage accurate.
    let list = room
        .load_limits
        .put_out_list()
        .expect("preemption list exists");
    assert!(list.let_go(&listed));
    room.admitted.swept(&room.clock, at);
    assert_eq!(room.first().0, 10.0);
}

#[test]
fn failed_rollback_recheck_preserves_confirmed_local_crossing() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room, start) = leaked(vec![tokens, in_flight]);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");
    let at = start + Duration::from_secs(1);

    // Six sent tokens are held in `sent`/`on` before the next restate drains them.
    room.send(&tally, 0, 6, at);
    assert!(room.load_limits.open());

    // A 4-token booking arrives while the 6 sent tokens are drained; both loop 2 and rollback's
    // recheck panic on rule 1's live `in_flight` read before the CAS can commit rule 0's 10/10 mark.
    let picked = Arc::new(AtomicBool::new(false));
    let picked_in = Arc::clone(&picked);
    let over_in_drain = Arc::new(AtomicU64::new(u64::MAX));
    let over_in_drain_in = Arc::clone(&over_in_drain);
    let member_in = Arc::clone(&member);
    look::on_the_look_step(move || {
        let four = Part {
            tokens: 4,
            uncached: 0,
        };
        picked_in.store(room.pick(1, 0, four), SeqCst);
        over_in_drain_in.store(member_in.load.over.load(SeqCst), SeqCst);
        at_the_in_flight_read(|| {
            at_the_in_flight_read(|| {
                panic!("persistent Worker::load panic during rollback recheck")
            });
            panic!("simulated Worker::load panic in loop 2");
        });
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.swept(&room.clock, at);
    }));
    assert_injected_panic(unwound, "simulated Worker::load panic in loop 2");
    assert!(picked.load(SeqCst), "4-token booking must succeed");
    assert_eq!(
        over_in_drain.load(SeqCst) & over_bit(0, 0),
        0,
        "booking against drained tally must not set rule 0 overload mark yet"
    );
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    let after_panic = member.load.over.load(SeqCst);
    assert_eq!(
        after_panic & (uncounted_bit(0) | uncounted_bit(1)),
        uncounted_bit(0) | uncounted_bit(1),
        "failed rollback recheck must still mark send-reading rules uncounted"
    );
    assert_ne!(
        after_panic & over_bit(0, 0),
        0,
        "failed rollback recheck must preserve confirmed 10/10 crossing on rule 0"
    );
    assert!(!room.load_limits.open());
    assert!(room.overloaded(0));

    // Releasing the 4-token booking leaves 6/10 tokens (above reopen mark 5); a clean restate
    // must keep rule 0 closed by hysteresis until usage drops to 5 or below.
    room.admitted.unbook(Key::Seed(1), FIRST);
    room.admitted.swept(&room.clock, at);
    assert_eq!(
        member.load.over.load(SeqCst) & (uncounted_bit(0) | uncounted_bit(1)),
        0
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "clean restate at 6/10 must keep rule 0 overloaded after confirmed 10/10 crossing"
    );
    assert!(!room.load_limits.open());
    assert!(room.overloaded(0));

    room.end(&tally, 0, 6, at);
    room.admitted.swept(&room.clock, at);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open());
}

#[test]
fn uncounted_recovery_defers_free_across_resized_dispatch_and_restores_on_unwind() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 4096.0, Some(&tally));
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room, start) = leaked(vec![tokens, in_flight]);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");
    let at = start + Duration::from_secs(1);

    let initial = Part {
        tokens: 1024,
        uncached: 0,
    };
    assert!(room.pick(1, 0, initial));

    // Put the member into the uncounted fail-closed state via a double panic.
    at_the_in_flight_read(|| {
        at_the_in_flight_read(|| panic!("rollback recheck panic"));
        panic!("initial loop 2 panic");
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.swept(&room.clock, at);
    }));
    assert_injected_panic(unwound, "initial loop 2 panic");
    assert_eq!(
        member.load.over.load(SeqCst) & (uncounted_bit(0) | uncounted_bit(1)),
        uncounted_bit(0) | uncounted_bit(1)
    );
    assert_eq!(room.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(!room.load_limits.candidate(Part::default()));

    // Part A: during the recovery restate, after rule 0 samples 1,024 tokens, a racing dispatch
    // resizes the booking to 4,096 while `restating` is odd, and the recovery recheck panics.
    let resized_ok = Arc::new(AtomicBool::new(false));
    let resized_ok_in = Arc::clone(&resized_ok);
    let rejudge_set = Arc::new(AtomicBool::new(false));
    let rejudge_set_in = Arc::clone(&rejudge_set);
    let member_in = Arc::clone(&member);
    let mut steps = 0;
    between(move || {
        steps += 1;
        if steps == 2 {
            let full = Part {
                tokens: 4096,
                uncached: 0,
            };
            let moved =
                room.admitted
                    .sent_booked(Key::Seed(1), FIRST, (room.ids[0], 0), (full, None));
            resized_ok_in.store(moved, SeqCst);
            rejudge_set_in.store(member_in.load.rejudge.load(SeqCst), SeqCst);
            // First `in_flight()` is loop 2 on rule 1 (passes); second is the recovery recheck.
            at_the_in_flight_read(|| {
                at_the_in_flight_read(|| panic!("recovery recheck in_flight panic"));
            });
        }
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.swept(&room.clock, at);
    }));
    drop(BETWEEN.with(RefCell::take));
    assert_injected_panic(unwound, "recovery recheck in_flight panic");
    assert!(resized_ok.load(SeqCst), "resized dispatch must land");
    assert!(
        rejudge_set.load(SeqCst),
        "moved_by during odd restating must defer via rejudge"
    );
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    assert_eq!(
        room.load_limits.pools[0].free[0].load(SeqCst),
        0,
        "interrupted uncounted recovery must not publish +free"
    );
    assert!(
        !room.load_limits.candidate(Part::default()),
        "interrupted uncounted recovery must keep candidate() false"
    );
    assert_eq!(
        member.load.over.load(SeqCst) & (uncounted_bit(0) | uncounted_bit(1)),
        uncounted_bit(0) | uncounted_bit(1),
        "interrupted uncounted recovery must restore uncounted bits"
    );
    assert!(room.overloaded(0));

    // Part B: without a panic, uncounted recovery must also defer +free across the re-cross check
    // for a racing resize and never expose candidate capacity.
    let tally_b = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens_b = load_limit(&[(CostTerm::SentTokens, 1.0)], 4096.0, Some(&tally_b));
    let in_flight_b = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room_b, start_b) = leaked(vec![tokens_b, in_flight_b]);
    let at_b = start_b + Duration::from_secs(1);
    assert!(room_b.pick(1, 0, initial));
    at_the_in_flight_read(|| {
        at_the_in_flight_read(|| panic!("rollback recheck panic b"));
        panic!("initial loop 2 panic b");
    });
    let unwound_b = catch_unwind(AssertUnwindSafe(|| {
        room_b.admitted.swept(&room_b.clock, at_b);
    }));
    assert_injected_panic(unwound_b, "initial loop 2 panic b");

    let observed = Arc::new(AtomicU64::new(u64::MAX));
    let observed_in = Arc::clone(&observed);
    let saw_candidate = Arc::new(AtomicBool::new(true));
    let saw_candidate_in = Arc::clone(&saw_candidate);
    let mut steps_b = 0;
    between(move || {
        steps_b += 1;
        if steps_b == 2 {
            let full = Part {
                tokens: 4096,
                uncached: 0,
            };
            let _ =
                room_b
                    .admitted
                    .sent_booked(Key::Seed(1), FIRST, (room_b.ids[0], 0), (full, None));
            let observed_cross = Arc::clone(&observed_in);
            let saw_candidate_cross = Arc::clone(&saw_candidate_in);
            AT_THE_CROSSING.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    let free = room_b.load_limits.pools[0].free[0].load(SeqCst);
                    observed_cross.store(free as u64, SeqCst);
                    saw_candidate_cross
                        .store(room_b.load_limits.candidate(Part::default()), SeqCst);
                }));
            });
        }
    });
    room_b.admitted.swept(&room_b.clock, at_b);
    drop(BETWEEN.with(RefCell::take));
    assert_eq!(
        observed.load(SeqCst),
        0,
        "uncounted recovery must defer +free until racing resize recheck completes"
    );
    assert!(
        !saw_candidate.load(SeqCst),
        "uncounted recovery must not expose candidate capacity during recheck"
    );
    assert_eq!(room_b.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(!room_b.load_limits.open());
    assert!(room_b.overloaded(0));

    // Part C: even when the restate clears no bits (`was == 0, next == 0`), a panic in the
    // deferred `rejudge` after a racing resize must fail closed and preserve rule 0's crossing.
    let tally_c = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens_c = load_limit(&[(CostTerm::SentTokens, 1.0)], 4096.0, Some(&tally_c));
    let in_flight_c = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let (room_c, start_c) = leaked(vec![tokens_c, in_flight_c]);
    let member_c = room_c
        .admitted
        .member_of(&room_c.load_limits, 0, (room_c.ids[0], 0))
        .expect("pool-0 member");
    let at_c = start_c + Duration::from_secs(1);
    assert!(room_c.pick(1, 0, initial));

    let mut steps_c = 0;
    between(move || {
        steps_c += 1;
        if steps_c == 2 {
            let full = Part {
                tokens: 4096,
                uncached: 0,
            };
            let _ =
                room_c
                    .admitted
                    .sent_booked(Key::Seed(1), FIRST, (room_c.ids[0], 0), (full, None));
            at_the_in_flight_read(|| {
                at_the_in_flight_read(|| panic!("deferred rejudge panic on open member"));
            });
        }
    });
    let unwound_c = catch_unwind(AssertUnwindSafe(|| {
        room_c.admitted.swept(&room_c.clock, at_c);
    }));
    drop(BETWEEN.with(RefCell::take));
    assert_injected_panic(unwound_c, "deferred rejudge panic on open member");
    assert_eq!(member_c.load.restating.load(SeqCst) & 1, 0);
    assert_eq!(room_c.load_limits.pools[0].free[0].load(SeqCst), 0);
    assert!(!room_c.load_limits.open());
    assert!(!room_c.load_limits.candidate(Part::default()));
    assert_ne!(member_c.load.over.load(SeqCst) & over_bit(0, 0), 0);
    assert_eq!(
        member_c.load.over.load(SeqCst) & (uncounted_bit(0) | uncounted_bit(1)),
        uncounted_bit(0) | uncounted_bit(1)
    );
}

#[test]
fn url_panic_in_rebind_and_vacant_staffed_preserves_live_membership_and_sizing() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit(
        "sized",
        (i32::MIN, -1),
        vec![load_limit(&[(CostTerm::InFlight, 1.0)], 2.0, None)],
        measure::sizing(COUNT_ONLY),
        [0],
    );
    let limits = admitted.load_limits(0, "model-a").expect("model-a");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let empty_loads = LoadSnapshot::from_loads_for_test(Default::default());

    // Part A: vacant staffed panicking in `Worker::url()` must not orphan a `size_on` entry.
    let w_vacant = ready_worker("http://worker-url-vacant:8000", "model-a");
    let id_vacant = worker_id(&*w_vacant);
    let key_vacant = (id_vacant, 0);
    let list_vacant: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_vacant)]);
    at_the_url(|| panic!("simulated Worker::url panic on vacant join"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        admitted.staffed(
            &limits,
            0,
            (&list_vacant, &[id_vacant], None),
            Some(&empty_loads),
            &clock,
            now,
        );
    }));
    assert_injected_panic(unwound, "simulated Worker::url panic on vacant join");
    let sizing = limits.pools[0].sizing.as_deref().expect("sized pool");
    assert!(
        sizing.lock().is_empty(),
        "url panic on vacant staffed must not leave an orphaned size_on entry"
    );
    {
        let kept = admitted.kept.lock();
        assert!(!kept.workers.contains_key(&key_vacant));
        assert!(!kept.by_url.contains_key(w_vacant.url()));
    }

    // Part B: rebind panicking in `Worker::url()` (on either old or new worker) must keep the
    // live registration, its published sender memberships, and `Verdicts::overloaded`.
    let old_url = "http://worker-url-old:8000";
    let w_old = ready_worker(old_url, "model-a");
    let id = worker_id(&*w_old);
    let key = (id, 0);
    let list_old: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_old)]);
    admitted.staffed(
        &limits,
        0,
        (&list_old, &[id], None),
        Some(&empty_loads),
        &clock,
        now,
    );
    let member_old = admitted
        .member_of(&limits, 0, key)
        .expect("live old member");
    assert_eq!(member_old.memberships(key), 1);
    assert_eq!(
        admitted
            .verdicts(&limits, None)
            .overloaded(Role::Single, key),
        Some(false)
    );

    let w_new = ready_worker("http://worker-url-new:8000", "model-a");
    let list_new: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_new)]);
    for panic_on_second in [false, true] {
        let msg = if panic_on_second {
            "simulated second Worker::url panic in rebind"
        } else {
            "simulated first Worker::url panic in rebind"
        };
        if panic_on_second {
            at_the_url(move || {
                at_the_url(move || panic!("{msg}"));
            });
        } else {
            at_the_url(move || panic!("{msg}"));
        }
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            admitted.staffed(
                &limits,
                0,
                (&list_new, &[id], None),
                Some(&empty_loads),
                &clock,
                now,
            );
        }));
        assert_injected_panic(unwound, msg);
        assert_eq!(
            member_old.memberships(key),
            1,
            "url panic during rebind must not retire the live registration"
        );
        assert_eq!(
            admitted
                .verdicts(&limits, None)
                .overloaded(Role::Single, key),
            Some(false),
            "published verdict must stay active after url panic in rebind"
        );
        let kept = admitted.kept.lock();
        let held = kept.workers.get(&key).expect("old held survives");
        assert!(held.holds(&w_old));
        assert!(kept.by_url.contains_key(old_url));
        assert!(!kept.by_url.contains_key("http://worker-url-new:8000"));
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
}

#[test]
fn idle_same_url_replacement_wakes_fifo_ticket_filed_during_retirement() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use serde_json::json;

    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        engine::{
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            PlaceRequest, Turn, Unplaced,
        },
        stages::registry::StageRegistry,
    };

    let mut document = PolicySpec::preset("round_robin").expect("round_robin preset");
    document.view.max_report_age_ms = Some(60_000);
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let url = "http://127.0.0.1:19991";
    let list_old: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(url, MODEL)]);
    let members_old = PublishedList::new(Arc::clone(&list_old));
    let req_old = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members_old.lent()))
    };
    drop(engine.place(&req_old).expect("prime old list"));

    let spec = engine.spec();
    let admitted = spec.engine().admitted().expect("admitted");
    let limits = admitted.load_limits(0, MODEL).expect("model limits");
    let old_member = admitted
        .member_of(&limits, 0, (worker_id(&*list_old[0]), 0))
        .expect("old pool-0 member");
    let old_ptr = Arc::as_ptr(&old_member) as usize;
    let guard = old_member.refused_state.lock();

    let list_new: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(url, MODEL)]);
    let members_new = PublishedList::new(Arc::clone(&list_new));
    let (at_lock_tx, at_lock_rx) = mpsc::channel();
    let thread_new = thread::spawn(move || {
        let mut fired = false;
        on_refused_sync(move |point, member| {
            if point == RefusedSyncPoint::BeforeLock && member == old_ptr && !fired {
                fired = true;
                let _ = at_lock_tx.send(());
            }
        });
        let req_new = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members_new.lent()))
        };
        let _ = engine.place(&req_new);
        clear_refused_sync();
    });

    at_lock_rx
        .recv()
        .expect("gone() reached old member's refused_state lock");
    assert!(
        !limits.open(),
        "gone() must close the latch while retiring the last worker"
    );
    let Err(Unplaced::Held(ticket)) = engine.place(&req_old) else {
        panic!("cached arrival during retirement must file a FIFO ticket");
    };

    drop(guard);
    thread_new.join().expect("replacement join finishes");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("tokio runtime");
    let _enter = runtime.enter();
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(
        pin!(engine.turn(ticket)).poll(&mut cx),
        Poll::Ready(Turn::Now),
        "idle same-URL replacement must wake a FIFO ticket filed during retirement"
    );
}

#[test]
fn restate_panic_in_live_load_recheck_still_syncs_refused_set() {
    let in_flight_rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let queued_rule = LoadLimitRule {
        index: 1,
        ..load_limit(&[(QUEUED, 1.0)], 10.0, None)
    };
    let room = Arc::new(room(vec![in_flight_rule, queued_rule], 1));
    let start = Instant::now();
    let busy = room.loads(&[(0, 20)], start);
    let (_, list_refused) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&room.workers, &*room.ids, None),
        Some(&busy),
        &room.clock,
        start,
    );
    let list_refused = list_refused.expect("pool-0 list refused");
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("pool-0 member");
    assert_eq!(
        list_refused.level_set(0).expect("level 0").refused_count(),
        1,
        "busy report must refuse the worker"
    );

    let picked_during_restate = Arc::new(AtomicBool::new(false));
    let over_after_race = Arc::new(AtomicU64::new(0));
    let refused_before_panic = Arc::new(AtomicUsize::new(usize::MAX));
    let room_hook = Arc::clone(&room);
    let member_hook = Arc::clone(&member);
    let list_hook = Arc::clone(&list_refused);
    let picked_hook = Arc::clone(&picked_during_restate);
    let over_hook = Arc::clone(&over_after_race);
    let refused_hook = Arc::clone(&refused_before_panic);
    // Race a pick+unbook inside Held::restate (`was != read`, `cleared_bits != 0`), then let
    // reads 1..3 run (restate, commit_restate re-cross, rejudged_step clear+sync) and panic on 4.
    look::on_the_look_step(move || {
        picked_hook.store(room_hook.pick(1, 0, Part::default()), SeqCst);
        over_hook.store(member_hook.load.over.load(SeqCst), SeqCst);
        room_hook.admitted.unbook(Key::Seed(1), FIRST);
        let list_hook = Arc::clone(&list_hook);
        let refused_hook = Arc::clone(&refused_hook);
        at_the_in_flight_read(move || {
            at_the_in_flight_read(move || {
                at_the_in_flight_read(move || {
                    at_the_in_flight_read(move || {
                        refused_hook.store(
                            list_hook.level_set(0).expect("level 0").refused_count(),
                            SeqCst,
                        );
                        panic!(
                            "simulated custom Worker::load panic during commit_restate stabilize recheck"
                        );
                    });
                });
            });
        });
    });
    let later = start + Duration::from_secs(1);
    let idle = room.loads(&[(0, 0)], later);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.reported(&idle, &room.clock, later);
    }));
    assert_injected_panic(
        unwound,
        "simulated custom Worker::load panic during commit_restate stabilize recheck",
    );
    assert!(
        picked_during_restate.load(SeqCst),
        "racing pick must book during Held::restate"
    );
    assert_ne!(
        over_after_race.load(SeqCst) & over_bit(0, 0),
        0,
        "racing pick must set rule 0 overload mark before commit_restate"
    );
    assert_eq!(
        refused_before_panic.load(SeqCst),
        0,
        "rejudged_step must open the refusal bitmap before the recheck panics"
    );
    assert_eq!(
        member.load.restating.load(SeqCst) & 1,
        0,
        "restate unwind must restore even restating parity"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "PendingFree must restore the cleared in_flight mark on unwind"
    );
    assert_eq!(
        list_refused.level_set(0).expect("level 0").refused_count(),
        1,
        "SyncRefused in commit_restate must re-close the bitmap after unwind restores marks"
    );
    room.admitted.swept(&room.clock, later);
    assert_eq!(
        list_refused.level_set(0).expect("level 0").refused_count(),
        0,
        "clean sweep after caught commit_restate recheck panic must open the refusal bitmap"
    );
}

#[test]
fn decode_replacement_and_sweep_restore_transfer_surviving_refused_links() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let pool0 = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let mut pool1 = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    pool1.role = "decode";
    pool1.pool = 1;
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit("batch", (i32::MIN, -1), vec![pool0, pool1], Hold::NONE, [0]);
    let limits_a = admitted.load_limits(0, "model-a").expect("model-a limits");
    let limits_b = admitted.load_limits(0, "model-b").expect("model-b limits");
    let workers_a = list(0, 1);
    let workers_b = list(1, 1);
    let ids_a: Box<[_]> = workers_a.iter().map(|w| worker_id(&**w)).collect();
    let ids_b: Box<[_]> = workers_b.iter().map(|w| worker_id(&**w)).collect();
    let clock = DecisionClock::new();
    let now = Instant::now();

    let (_, list_a) =
        admitted.staffed_with_refused(&limits_a, 0, (&workers_a, &*ids_a, None), None, &clock, now);
    let list_a = list_a.expect("model-a pool-0 list refused");
    let (_, list_b) =
        admitted.staffed_with_refused(&limits_b, 0, (&workers_b, &*ids_b, None), None, &clock, now);
    let _list_b = list_b.expect("model-b pool-0 list refused");

    // Record any sync attempt on unrelated model-b while model-a replaces worker 0 or sweeps.
    let member_b = admitted
        .member_of(&limits_b, 0, (ids_b[0], 0))
        .expect("model-b member");
    let member_b_ptr = Arc::as_ptr(&member_b) as usize;
    let model_b_syncs = Arc::new(AtomicUsize::new(0));
    let model_b_syncs_hook = Arc::clone(&model_b_syncs);
    on_refused_sync(move |point, member| {
        if point == RefusedSyncPoint::BeforeLock && member == member_b_ptr {
            model_b_syncs_hook.fetch_add(1, SeqCst);
        }
    });

    let decode_replacement: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker(workers_a[0].url(), MODEL)]);
    let (_, decode_refused) = admitted.staffed_with_refused(
        &limits_a,
        1,
        (&decode_replacement, &*ids_a, None),
        None,
        &clock,
        now,
    );
    assert!(decode_refused.is_none(), "decode pool has no pool-0 bitmap");
    assert_eq!(
        model_b_syncs.load(SeqCst),
        0,
        "model-a decode replacement must not sync unrelated model-b"
    );

    // Booking the replaced pool-0 worker must mark surviving list_a refused.
    let target_a = Target {
        id: ids_a[0],
        ..Target::default()
    };
    let picked = admitted.record(Key::Seed(101), &limits_a, Part::default(), FIRST, &target_a);
    assert!(picked);
    assert_eq!(
        list_a.level_set(0).expect("level 0").refused_count(),
        1,
        "decode-triggered stand_as must transfer surviving pool-0 refusal links"
    );
    admitted.unbook(Key::Seed(101), FIRST);
    assert_eq!(list_a.level_set(0).expect("level 0").refused_count(), 0);

    // Dropping the decode replacement list lets sweep restore the original worker via stand_as.
    drop(decode_replacement);
    admitted.swept(&clock, now + Duration::from_secs(1));
    clear_refused_sync();
    assert_eq!(
        model_b_syncs.load(SeqCst),
        0,
        "model-a sweep restore must not sync unrelated model-b"
    );
    assert!(admitted.record(Key::Seed(102), &limits_a, Part::default(), FIRST, &target_a));
    assert_eq!(
        list_a.level_set(0).expect("level 0").refused_count(),
        1,
        "sweep-restored stand_as must keep surviving pool-0 refusal links"
    );
    admitted.unbook(Key::Seed(102), FIRST);
}

#[test]
fn unsorted_distinct_and_duplicate_positions_sync_once_per_member() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let room = room(vec![rule], 3);
    let start = Instant::now();
    let loads = room.loads(&[(0, 0), (1, 0), (2, 0)], start);

    // Reverse/interleaved worker order with a repeated worker at positions 0 and 3.
    let mixed: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&room.workers[2]),
        Arc::clone(&room.workers[0]),
        Arc::clone(&room.workers[1]),
        Arc::clone(&room.workers[2]),
    ]);
    let mixed_ids = [room.ids[2], room.ids[0], room.ids[1], room.ids[2]];

    let sync_locks = Arc::new(AtomicUsize::new(0));
    let sync_locks_hook = Arc::clone(&sync_locks);
    on_refused_sync(move |point, _| {
        if point == RefusedSyncPoint::BeforeLock {
            sync_locks_hook.fetch_add(1, SeqCst);
        }
    });
    let (_, list_mixed) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&mixed, &mixed_ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    clear_refused_sync();
    let list_mixed = list_mixed.expect("mixed list refused");

    assert_eq!(
        sync_locks.load(SeqCst),
        3,
        "three distinct workers across four unsorted positions must force-sync once each"
    );
    assert!(room.pick(201, 2, Part::default()));
    assert_eq!(
        list_mixed.level_set(0).expect("level 0").refused_count(),
        2,
        "both duplicate positions of worker 2 must be marked refused"
    );
    room.admitted.unbook(Key::Seed(201), FIRST);
    assert_eq!(list_mixed.level_set(0).expect("level 0").refused_count(), 0);
}

#[test]
fn duplicate_key_distinct_objects_transfers_links_once() {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let pool0 = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let mut pool1 = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    pool1.role = "decode";
    pool1.pool = 1;
    let mut admitted = Admitted::new(1, max_age);
    admitted.admit("batch", (i32::MIN, -1), vec![pool0, pool1], Hold::NONE, [0]);
    let limits = admitted.load_limits(0, MODEL).expect("model limits");
    let clock = DecisionClock::new();
    let now = Instant::now();

    let w_a: Arc<dyn Worker> = ready_worker("http://127.0.0.1:19995", MODEL);
    let w_b: Arc<dyn Worker> = ready_worker("http://127.0.0.1:19995", MODEL);
    let id = worker_id(&*w_a);
    let list_old_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_a)]);
    let (_, list_old) = admitted.staffed_with_refused(
        &limits,
        0,
        (&list_old_workers, &[id], None),
        None,
        &clock,
        now,
    );
    let list_old = list_old.expect("initial pool-0 list refused");

    // Pool-0 list alternating six times between two registrations of the same key.
    let alternating: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&w_a),
        Arc::clone(&w_b),
        Arc::clone(&w_a),
        Arc::clone(&w_b),
        Arc::clone(&w_a),
        Arc::clone(&w_b),
    ]);
    let alt_ids = [id; 6];
    let sync_locks = Arc::new(AtomicUsize::new(0));
    let sync_locks_hook = Arc::clone(&sync_locks);
    on_refused_sync(move |point, _| {
        if point == RefusedSyncPoint::BeforeLock {
            sync_locks_hook.fetch_add(1, SeqCst);
        }
    });
    let (_, list_alt) = admitted.staffed_with_refused(
        &limits,
        0,
        (&alternating, &alt_ids, None),
        None,
        &clock,
        now,
    );
    clear_refused_sync();
    let list_alt = list_alt.expect("alternating pool-0 list refused");
    assert_eq!(
        sync_locks.load(SeqCst),
        2,
        "six alternating positions for one key must run stand_as once (1 gone + 1 forced sync)"
    );

    let target = Target {
        id,
        ..Target::default()
    };
    assert!(admitted.record(Key::Seed(301), &limits, Part::default(), FIRST, &target));
    assert_eq!(list_old.level_set(0).expect("level 0").refused_count(), 1);
    assert_eq!(list_alt.level_set(0).expect("level 0").refused_count(), 6);
    admitted.unbook(Key::Seed(301), FIRST);
    assert_eq!(list_old.level_set(0).expect("level 0").refused_count(), 0);
    assert_eq!(list_alt.level_set(0).expect("level 0").refused_count(), 0);

    // Pool-1 (no ListRefused) alternating back to w_a must also run stand_as once.
    let decode_alt: Arc<[Arc<dyn Worker>]> = Arc::from([
        Arc::clone(&w_b),
        Arc::clone(&w_a),
        Arc::clone(&w_b),
        Arc::clone(&w_a),
        Arc::clone(&w_b),
        Arc::clone(&w_a),
    ]);
    sync_locks.store(0, SeqCst);
    let sync_locks_hook = Arc::clone(&sync_locks);
    on_refused_sync(move |point, _| {
        if point == RefusedSyncPoint::BeforeLock {
            sync_locks_hook.fetch_add(1, SeqCst);
        }
    });
    let (_, decode_refused) =
        admitted.staffed_with_refused(&limits, 1, (&decode_alt, &alt_ids, None), None, &clock, now);
    clear_refused_sync();
    assert!(decode_refused.is_none());
    assert_eq!(
        sync_locks.load(SeqCst),
        2,
        "pool-1 alternating positions must run stand_as once for surviving pool-0 links"
    );
    assert!(admitted.record(Key::Seed(302), &limits, Part::default(), FIRST, &target));
    assert_eq!(list_old.level_set(0).expect("level 0").refused_count(), 1);
    assert_eq!(list_alt.level_set(0).expect("level 0").refused_count(), 6);
    admitted.unbook(Key::Seed(302), FIRST);
}

#[test]
fn batched_dropped_lists_prune_each_member_once() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let room = room(vec![rule], 1);
    let start = Instant::now();
    let loads = room.loads(&[(0, 0)], start);

    let mut surviving_workers = Vec::new();
    let mut surviving_refused = Vec::new();
    for _ in 0..8 {
        let w: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&room.workers[0])]);
        let (_, r) = room.admitted.staffed_with_refused(
            &room.load_limits,
            0,
            (&w, &*room.ids, None),
            Some(&loads),
            &room.clock,
            start,
        );
        surviving_workers.push(w);
        surviving_refused.push(r.expect("surviving list refused"));
    }

    let mut doomed_workers = Vec::new();
    let mut doomed_refused = Vec::new();
    for _ in 0..8 {
        let w: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&room.workers[0])]);
        let (_, r) = room.admitted.staffed_with_refused(
            &room.load_limits,
            0,
            (&w, &*room.ids, None),
            Some(&loads),
            &room.clock,
            start,
        );
        doomed_workers.push(w);
        doomed_refused.push(r.expect("doomed list refused"));
    }
    // Drop the doomed worker lists while keeping their ListRefused Arcs alive.
    drop(doomed_workers);

    let replacement: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker(room.workers[0].url(), MODEL)]);
    let prune_calls = Arc::new(AtomicUsize::new(0));
    let prune_calls_hook = Arc::clone(&prune_calls);
    on_refused_sync(move |point, _| {
        if point == RefusedSyncPoint::Prune {
            prune_calls_hook.fetch_add(1, SeqCst);
        }
    });
    let (_, rep_refused) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&replacement, &*room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    clear_refused_sync();
    let rep_refused = rep_refused.expect("replacement list refused");

    assert_eq!(
        prune_calls.load(SeqCst),
        1,
        "eight dropped lists sharing one member must call prune_refused once per member"
    );
    assert!(room.pick(401, 0, Part::default()));
    for refused in &surviving_refused {
        assert_eq!(refused.level_set(0).expect("level 0").refused_count(), 1);
    }
    assert_eq!(
        rep_refused.level_set(0).expect("level 0").refused_count(),
        1
    );
    for refused in &doomed_refused {
        assert_eq!(
            refused.level_set(0).expect("level 0").refused_count(),
            0,
            "dropped list bitmap must be detached and left open"
        );
    }
    room.admitted.unbook(Key::Seed(401), FIRST);
    drop(surviving_workers);
}

#[test]
fn replacement_runtime_state_panic_keeps_surviving_refused_bitmap_connected() {
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let room = room(vec![rule], 1);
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
    let list_old = list_old.expect("surviving list refused");

    let bad: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(room.workers[0].url(), MODEL)]);
    at_the_runtime_state(|| panic!("simulated runtime_state panic during replacement"));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _ = room.admitted.staffed_with_refused(
            &room.load_limits,
            0,
            (&bad, &*room.ids, None),
            Some(&loads),
            &room.clock,
            start,
        );
    }));
    assert!(unwound.is_err());

    let good: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(room.workers[0].url(), MODEL)]);
    let (_, list_good) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&good, &*room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    let list_good = list_good.expect("replacement list refused");

    assert!(room.pick(501, 0, Part::default()));
    assert_eq!(
        list_old.level_set(0).expect("level 0").refused_count(),
        1,
        "surviving list bitmap must remain connected after caught runtime_state panic and later replacement"
    );
    assert_eq!(list_good.level_set(0).expect("level 0").refused_count(), 1);
    room.admitted.unbook(Key::Seed(501), FIRST);
    assert_eq!(list_old.level_set(0).expect("level 0").refused_count(), 0);
}

#[test]
fn stabilize_recheck_unwind_resyncs_restored_refused_bitmap() {
    let rule = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let room = room(vec![rule], 1);
    let start = Instant::now();
    let loads = room.loads(&[(0, 0)], start);
    let (_, list_refused) = room.admitted.staffed_with_refused(
        &room.load_limits,
        0,
        (&room.workers, &*room.ids, None),
        Some(&loads),
        &room.clock,
        start,
    );
    let list_refused = list_refused.expect("pool-0 list refused");
    assert!(room.pick(601, 0, Part::default()));
    assert_eq!(
        list_refused.level_set(0).expect("level 0").refused_count(),
        1
    );

    // First in_flight() runs in rejudged_step (clears mark and opens bitmap);
    // second runs in in_flight_past_near during racing-send recheck and panics.
    at_the_in_flight_read(|| {
        at_the_in_flight_read(|| {
            panic!("simulated Worker::load panic during stabilize recheck");
        });
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        room.admitted.unbook(Key::Seed(601), FIRST);
    }));
    assert!(unwound.is_err());
    assert_eq!(
        list_refused.level_set(0).expect("level 0").refused_count(),
        1,
        "stabilize unwind must resync bitmap to match restored overload mark"
    );
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(
        list_refused.level_set(0).expect("level 0").refused_count(),
        0
    );
}
