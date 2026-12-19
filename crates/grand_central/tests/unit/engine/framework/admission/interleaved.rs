//! A pick's move and a send's judgment against the reads and the restate that run inside them,
//! and a membership change against a worker's read that panics inside it.

use std::{
    cell::{Cell, RefCell},
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
    sync::{
        atomic::{
            AtomicUsize,
            Ordering::{Relaxed, SeqCst},
        },
        Arc, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::state::LoadSnapshot,
    test_support::{counting_url_reads, ready_worker},
};

use super::{
    between, load_limit, look, measure, room, worker_id, Admitted, DecisionClock, DispatchCredit,
    Key, LoadLimitRule, LoadLimits, Part, Room, SentSettings, WorkerId, BETWEEN, COUNT_ONLY, FIRST,
    MAX_AGE, QUEUED,
};
use crate::{
    engine::{
        framework::admission::{over_bit, CROSSED},
        records::WorkerVerdict,
        view::Role,
    },
    stages::cost_terms::CostTerm,
};

thread_local! {
    /// What a case runs inside a worker's judgment by the test of the bound, between its read
    /// of what a restate stated and its read of the worker's tally.
    static AT_THE_CROSSING: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
    /// Once before reading `Worker::runtime_state()` during admission membership changes.
    static AT_THE_RUNTIME_STATE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// Once before reading `Worker::url()` during admission membership changes.
    static AT_THE_URL: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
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

pub(crate) fn at_the_url(step: impl FnOnce() + 'static) {
    AT_THE_URL.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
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

/// Two load limits, each under a model of its own: `sized` reads a worker's live count and
/// sizes tickets, `plain` counts sends.
struct TwoLimits {
    admitted: Admitted,
    sized: Arc<LoadLimits>,
    plain: Arc<LoadLimits>,
    clock: DecisionClock,
    now: Instant,
}

fn two_limits() -> TwoLimits {
    let max_age = u64::try_from(MAX_AGE.as_micros()).expect("a few seconds");
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let mut admitted = Admitted::new(2, max_age);
    let in_flight = load_limit(&[(CostTerm::InFlight, 1.0)], 1.0, None);
    let sizing = measure::sizing(COUNT_ONLY);
    admitted.admit("in-flight", (i32::MIN, -1), vec![in_flight], sizing, [0]);
    let sends = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    admitted.admit("plain", (i32::MIN, -1), vec![sends], COUNT_ONLY, [1]);
    TwoLimits {
        sized: admitted.load_limits(0, "model-a").expect("model-a"),
        plain: admitted.load_limits(1, "model-b").expect("model-b"),
        admitted,
        clock: DecisionClock::new(),
        now: Instant::now(),
    }
}

/// How many workers of `limits` have room in the first pool, at the highest level.
fn with_room(limits: &LoadLimits) -> i32 {
    limits.pools[0].free[0].load(SeqCst)
}

impl TwoLimits {
    /// Asks a list of `worker` alone under `limits`, as `id`: its members stand while the
    /// caller keeps the list.
    fn staffed(
        &self,
        limits: &Arc<LoadLimits>,
        id: WorkerId,
        worker: &Arc<dyn Worker>,
    ) -> Arc<[Arc<dyn Worker>]> {
        self.joined(limits, id, worker).0
    }

    /// [`Self::staffed`], and how many restoring reads the join's pass held.
    fn joined(
        &self,
        limits: &Arc<LoadLimits>,
        id: WorkerId,
        worker: &Arc<dyn Worker>,
    ) -> (Arc<[Arc<dyn Worker>]>, u64) {
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(worker)]);
        let loads = LoadSnapshot::from_loads_for_test(Default::default());
        let asked = (&list, &[id][..], None);
        let (admitted, clock) = (&self.admitted, &self.clock);
        let (_, faults) = admitted.staffed(limits, 0, asked, Some(&loads), clock, self.now);
        (list, faults)
    }

    /// [`Self::staffed`] with a step set that panics with `injected` inside it, caught as the
    /// engine catches a decision's panic.
    fn staffed_unwinds(
        &self,
        limits: &Arc<LoadLimits>,
        id: WorkerId,
        worker: &Arc<dyn Worker>,
        injected: &str,
    ) {
        let staffed = || drop(self.staffed(limits, id, worker));
        assert_injected_panic(catch_unwind(AssertUnwindSafe(staffed)), injected);
    }
}

#[test]
fn join_runtime_state_panic_leaves_no_orphaned_size_on() {
    let two = two_limits();
    let worker = ready_worker("http://worker-join-unwind:8000", "model-a");
    let id = worker_id(&*worker);
    let _plain = two.staffed(&two.plain, id, &worker);
    let plain = two.admitted.member_of(&two.plain, 0, (id, 0));
    let plain = plain.expect("the plain member");

    at_the_runtime_state(|| panic!("runtime_state in join"));
    two.staffed_unwinds(&two.sized, id, &worker, "runtime_state in join");
    let sizing = two.sized.pools[0].sizing.as_deref().expect("a sized pool");
    assert!(
        sizing.lock().is_empty(),
        "panicking join must not leave an orphaned size_on entry"
    );
    assert_eq!(plain.memberships((id, 0)), 1);
    assert!(two.plain.open());
}

#[test]
fn stand_as_runtime_state_panic_keeps_registration_and_memberships() {
    let two = two_limits();
    let url = "http://worker-unwind:8000";
    let old = ready_worker(url, "model-a");
    let id = worker_id(&*old);
    let key = (id, 0);
    let _sized = two.staffed(&two.sized, id, &old);
    let _plain = two.staffed(&two.plain, id, &old);
    let sized = two.admitted.member_of(&two.sized, 0, key);
    let sized = sized.expect("the sized member");
    let plain = two.admitted.member_of(&two.plain, 0, key);
    let plain = plain.expect("the plain member");
    assert_eq!((with_room(&two.sized), with_room(&two.plain)), (1, 1));

    // The sized member reads the live count, so the stand itself reads the new worker's state.
    let new = ready_worker(url, "model-a");
    at_the_runtime_state(|| panic!("runtime_state in stand_as"));
    two.staffed_unwinds(&two.sized, id, &new, "runtime_state in stand_as");
    {
        let kept = two.admitted.kept.lock();
        let held = kept.workers.get(&key).expect("held survives");
        assert!(
            held.holds(&old),
            "stand_as panic must keep old registration"
        );
        assert_eq!(held.of.len(), 2, "all memberships must stay attached");
        assert!(Arc::ptr_eq(&held.of[0].since, &sized));
        assert!(Arc::ptr_eq(&held.of[1].since, &plain));
    }
    assert_eq!(sized.memberships(key), 2);
    assert_eq!(plain.memberships(key), 2);
    let sizing = two.sized.pools[0].sizing.as_deref().expect("a sized pool");
    let stands = sizing.lock().get(&key).and_then(Weak::upgrade);
    assert!(
        stands.is_some_and(|load| Arc::ptr_eq(&load, &sized.load)),
        "size_on must still point to old registration's load"
    );
    assert_eq!(
        (with_room(&two.sized), with_room(&two.plain)),
        (1, 1),
        "the room counts must stand as they were"
    );
    assert!(two.sized.open() && two.plain.open());
}

#[test]
fn stand_as_then_join_runtime_state_panic_keeps_registration() {
    let two = two_limits();
    let url = "http://worker-unwind-2:8000";
    let old = ready_worker(url, "model-a");
    let id = worker_id(&*old);
    let key = (id, 0);
    let _plain = two.staffed(&two.plain, id, &old);
    let plain = two.admitted.member_of(&two.plain, 0, key);
    let plain = plain.expect("the plain member");

    // No member reads the live count yet: the join behind the stand is the first that does.
    let new = ready_worker(url, "model-a");
    at_the_runtime_state(|| panic!("runtime_state before stand_as and join"));
    two.staffed_unwinds(
        &two.sized,
        id,
        &new,
        "runtime_state before stand_as and join",
    );
    {
        let kept = two.admitted.kept.lock();
        let held = kept.workers.get(&key).expect("held survives");
        assert!(
            held.holds(&old),
            "old worker registration must remain intact"
        );
        assert_eq!(held.of.len(), 1);
        assert!(Arc::ptr_eq(&held.of[0].since, &plain));
    }
    assert_eq!(plain.memberships(key), 1);
    assert!(two.plain.open());
}

#[test]
fn stand_as_and_the_join_behind_it_read_the_runtime_state_once() {
    let two = two_limits();
    let url = "http://worker-one-read:8000";
    let old = ready_worker(url, "model-a");
    let id = worker_id(&*old);
    let _plain = two.staffed(&two.plain, id, &old);

    // A second read would run behind the stand's changes, where a panic leaves them half made.
    let new = ready_worker(url, "model-a");
    let reads = Rc::new(Cell::new(0));
    let (first, second) = (Rc::clone(&reads), Rc::clone(&reads));
    at_the_runtime_state(move || {
        first.set(1);
        at_the_runtime_state(move || second.set(2));
    });
    let _sized = two.staffed(&two.sized, id, &new);
    assert_eq!(
        reads.get(),
        1,
        "the join behind the stand takes the state the stand read"
    );
    assert!(
        two.plain.open() && two.sized.open(),
        "the pass counts the replacement, and both pools stand open"
    );
}

#[test]
fn stand_as_skipped_runtime_resolution_does_not_mask_join() {
    let two = two_limits();
    let url = "http://worker-stand-as-none:8000";
    let w1 = ready_worker(url, "model-a");
    let id = worker_id(&*w1);
    let key = (id, 0);
    let _plain = two.staffed(&two.plain, id, &w1);

    let w2 = ready_worker(url, "model-a");
    assert!(w2.runtime_state().is_some(), "ready_worker has a runtime");
    let mut kept = two.admitted.kept.lock();
    let held = kept.workers.get_mut(&key).expect("worker held");
    let resolved = held.stand_as(&w2, key, None, false);
    assert!(
        resolved.is_none(),
        "stand_as must return None when runtime resolution was skipped"
    );
    held.join(&two.sized, 0, key, None, resolved.as_ref());
    let member = held
        .of
        .iter()
        .find(|m| m.pool == 0 && Arc::ptr_eq(&m.load_limits, &two.sized))
        .expect("in-flight member joined");
    assert!(
        !member.unobservable,
        "join must resolve runtime_state when stand_as skipped it"
    );
    assert!(
        !two.sized.needs_unobservable_recheck(),
        "worker with a runtime must register an observer instead of unobservable"
    );
}

#[test]
fn sweep_retires_leaving_members_before_a_rebind_can_panic() {
    let two = two_limits();
    let url = "http://worker-sweep-unwind:8000";
    let first = ready_worker(url, "model-a");
    let id = worker_id(&*first);
    let key = (id, 0);
    // The first registration's list stands throughout: the sweep rebinds the key to it.
    let _standing = two.staffed(&two.sized, id, &first);
    let second = ready_worker(url, "model-a");
    let dropped = (
        two.staffed(&two.sized, id, &second),
        two.staffed(&two.plain, id, &second),
    );
    let stays = two.admitted.member_of(&two.sized, 0, key);
    let stays = stays.expect("the sized member");
    let leaves = two.admitted.member_of(&two.plain, 0, key);
    let leaves = leaves.expect("the plain member");
    assert!(two.plain.open());
    drop(dropped);

    at_the_runtime_state(|| panic!("runtime_state in the sweep's rebind"));
    let later = two.now + Duration::from_secs(1);
    let swept = || two.admitted.swept(&two.clock, later);
    let swept = catch_unwind(AssertUnwindSafe(swept));
    assert_eq!(
        leaves.memberships(key),
        0,
        "leaving membership must be retired even when stand_as panics"
    );
    assert_ne!(stays.memberships(key), 0);
    assert!(
        !two.plain.open(),
        "the pool whose last member left must close"
    );
    let faults = swept.expect("a restoration's panic must not end the sweep");
    assert_eq!(faults, 1, "the sweep must count the read that it held");
    assert_eq!(
        two.admitted.swept(&two.clock, later),
        0,
        "the next sweep meets no panic"
    );
    let kept = two.admitted.kept.lock();
    let held = kept.workers.get(&key).expect("held survives");
    assert!(
        held.holds(&first),
        "the next sweep restores the registration"
    );
}

#[test]
fn a_sweep_counts_each_restoring_read_that_panics() {
    let two = two_limits();
    let urls = ["http://worker-count-a:8000", "http://worker-count-b:8000"];
    let standing = urls.map(|url| ready_worker(url, "model-a"));
    let ids = [worker_id(&*standing[0]), worker_id(&*standing[1])];
    // Each standing registration's list stays: a whole pass restores both keys.
    let _standing = [0, 1].map(|at| two.staffed(&two.plain, ids[at], &standing[at]));
    let replaced = [0, 1].map(|at| {
        let second = ready_worker(urls[at], "model-a");
        two.staffed(&two.plain, ids[at], &second)
    });
    drop(replaced);

    at_the_url(|| {
        at_the_url(|| panic!("the second key's URL"));
        panic!("the first key's URL");
    });
    let later = two.now + Duration::from_secs(1);
    assert_eq!(
        two.admitted.swept(&two.clock, later),
        2,
        "each restoring read that panics must count"
    );
    assert_eq!(
        two.admitted.swept(&two.clock, later),
        0,
        "the next sweep meets no panic"
    );
    let kept = two.admitted.kept.lock();
    for (id, standing) in ids.iter().zip(&standing) {
        let held = kept.workers.get(&(*id, 0)).expect("held survives");
        assert!(
            held.holds(standing),
            "the next sweep restores both registrations"
        );
    }
}

#[test]
fn a_sweep_asks_no_held_worker_its_url() {
    let two = two_limits();
    let reads = Arc::new(AtomicUsize::new(0));
    let worker = ready_worker("http://worker-swept:8000", "model-a");
    let worker = counting_url_reads(worker, Arc::clone(&reads));
    let _list = two.staffed(&two.plain, worker_id(&*worker), &worker);
    let asked = reads.load(Relaxed);

    // A worker whose `url()` panics from here on must not end a sweep: nothing calls it.
    let later = two.now + Duration::from_secs(1);
    assert_eq!(two.admitted.swept(&two.clock, later), 0);
    assert_eq!(
        reads.load(Relaxed) - asked,
        0,
        "a sweep must ask no held worker its URL: the index holds it"
    );
}

#[test]
fn a_rebind_asks_the_outgoing_registration_nothing() {
    let url = "http://worker-outgoing:8000";
    for left in [url, "http://worker-outgoing-elsewhere:8000"] {
        let two = two_limits();
        let standing = ready_worker(url, "model-a");
        let id = worker_id(&*standing);
        // The standing registration's list stays: a whole pass restores the key to it.
        let _standing = two.staffed(&two.plain, id, &standing);
        let reads = Arc::new(AtomicUsize::new(0));
        let outgoing = counting_url_reads(ready_worker(left, "model-a"), Arc::clone(&reads));
        drop(two.staffed(&two.plain, id, &outgoing));
        let asked = reads.load(Relaxed);

        // An outgoing registration whose `url()` panics must not keep the key: nothing calls it.
        let later = two.now + Duration::from_secs(1);
        assert_eq!(two.admitted.swept(&two.clock, later), 0);
        assert_eq!(
            reads.load(Relaxed) - asked,
            0,
            "{left}: a registration that is replaced must not be asked its URL"
        );
        let kept = two.admitted.kept.lock();
        let held = kept.workers.get(&(id, 0)).expect("held survives");
        assert!(
            held.holds(&standing),
            "{left}: the sweep restores the standing registration"
        );
        let indexed: Vec<&str> = kept.by_url.keys().map(|url| &**url).collect();
        assert_eq!(indexed, [url], "{left}: the key is indexed where it stands");
        drop(kept);
        assert!(super::index_matches_bindings(&two.admitted));
    }
}

#[test]
fn restore_read_panic_ends_no_join_of_another_list() {
    let two = two_limits();
    let url = "http://worker-restore-unwind:8000";
    let first = ready_worker(url, "model-a");
    let id = worker_id(&*first);
    let key = (id, 0);
    // The first registration's list stands throughout: each whole pass restores the key to it.
    let _standing = two.staffed(&two.sized, id, &first);
    let second = ready_worker(url, "model-a");
    drop(two.staffed(&two.sized, id, &second));

    let other = ready_worker("http://worker-restore-other:8000", "model-a");
    let other_id = worker_id(&*other);
    at_the_runtime_state(|| panic!("runtime_state in a join's restoration"));
    let joined = || two.joined(&two.plain, other_id, &other);
    let joined = catch_unwind(AssertUnwindSafe(joined));
    let (_joined, faults) =
        joined.expect("a restoration's panic must not end the join of another list");
    assert_eq!(faults, 1, "the join must count the read that it held");
    assert_eq!(with_room(&two.plain), 1, "the pass counts the joiner");
    assert!(two.plain.open());
    assert_eq!(with_room(&two.sized), 1, "the key's member still counts");
    let kept = two.admitted.kept.lock();
    let held = kept.workers.get(&key).expect("held survives");
    assert!(held.holds(&second), "the key keeps its registration");
}

#[test]
fn read_panic_in_rebind_keeps_live_membership_and_url_index() {
    let two = two_limits();
    let (old_url, new_url) = ("http://worker-url-old:8000", "http://worker-url-new:8000");
    let old = ready_worker(old_url, "model-a");
    let id = worker_id(&*old);
    let key = (id, 0);
    let _sized = two.staffed(&two.sized, id, &old);
    let member = two.admitted.member_of(&two.sized, 0, key);
    let member = member.expect("the live member");
    let overloaded = || {
        let verdicts = two.admitted.verdicts(&two.sized, None);
        verdicts.overloaded(Role::Single, key)
    };
    assert_eq!(overloaded(), Some(false));

    let new = ready_worker(new_url, "model-a");
    for read in ["url", "runtime_state"] {
        if read == "url" {
            at_the_url(move || panic!("{read}"));
        } else {
            at_the_runtime_state(move || panic!("{read}"));
        }
        two.staffed_unwinds(&two.sized, id, &new, read);
        {
            let kept = two.admitted.kept.lock();
            assert!(
                kept.by_url.contains_key(old_url),
                "{read}: the old URL must stay indexed"
            );
            assert!(
                !kept.by_url.contains_key(new_url),
                "{read}: the new URL must not be indexed"
            );
            let held = kept.workers.get(&key).expect("held survives");
            assert!(held.holds(&old), "{read}: the old registration must stay");
        }
        assert_eq!(
            member.memberships(key),
            1,
            "{read}: the live registration must not retire"
        );
        assert_eq!(
            overloaded(),
            Some(false),
            "{read}: the published verdict must stay"
        );
    }
    // With no read that panics, the key moves and the index follows it. Another key at the
    // old address keeps its entry.
    let neighbor = (worker_id(&*new), 0);
    let _neighbor = two.staffed(&two.plain, neighbor.0, &old);
    let _moved = two.staffed(&two.sized, id, &new);
    let kept = two.admitted.kept.lock();
    let at = |url| {
        kept.by_url
            .get(url)
            .map(|keys| Vec::from_iter(keys.iter().copied()))
    };
    assert_eq!(
        (at(old_url), at(new_url)),
        (Some(vec![neighbor]), Some(vec![key])),
        "a rebind to another address must move the key's index entry, and no other key's"
    );
}

#[test]
fn read_panic_in_vacant_staffed_leaves_no_registration() {
    let two = two_limits();
    let url = "http://worker-url-vacant:8000";
    let worker = ready_worker(url, "model-a");
    let id = worker_id(&*worker);
    for read in ["url", "runtime_state"] {
        if read == "url" {
            at_the_url(move || panic!("{read}"));
        } else {
            at_the_runtime_state(move || panic!("{read}"));
        }
        two.staffed_unwinds(&two.sized, id, &worker, read);
        let kept = two.admitted.kept.lock();
        assert!(
            !kept.workers.contains_key(&(id, 0)),
            "{read}: no registration may stand without a membership"
        );
        assert!(
            !kept.by_url.contains_key(url),
            "{read}: no URL may be indexed for it"
        );
        let sizing = two.sized.pools[0].sizing.as_deref().expect("a sized pool");
        assert!(
            sizing.lock().is_empty(),
            "{read}: no orphaned size_on entry"
        );
    }
}

/// Reads the latch of `limits` inside the next restate, as an arrival beside the pass reads it.
fn latch_inside_the_next_restate(limits: &Arc<LoadLimits>) -> Rc<Cell<Option<bool>>> {
    let read = Rc::new(Cell::new(None));
    let (inside, limits) = (Rc::clone(&read), Arc::clone(limits));
    look::at_the_look(move || inside.set(Some(limits.open())));
    read
}

#[test]
fn rebind_closes_no_latch_before_the_pass_counts_the_replacement() {
    let two = two_limits();
    let url = "http://worker-rebind-latch:8000";
    let old = ready_worker(url, "model-a");
    let id = worker_id(&*old);
    let _old = two.staffed(&two.plain, id, &old);
    assert!(two.plain.open());

    // An arrival that read the latch closed here would wait, and no wake follows the pass.
    let new = ready_worker(url, "model-a");
    let read = latch_inside_the_next_restate(&two.plain);
    let _new = two.staffed(&two.plain, id, &new);
    assert_eq!(
        read.get(),
        Some(true),
        "the latch must stand open inside the replacement's first restate"
    );
    assert!(two.plain.open());
}

#[test]
fn leave_and_join_in_one_pass_close_no_latch_between_them() {
    let two = two_limits();
    let leaves = ready_worker("http://worker-leaves:8000", "model-a");
    let left = two.staffed(&two.plain, worker_id(&*leaves), &leaves);
    assert!(two.plain.open());
    drop(left);

    let joins = ready_worker("http://worker-joins:8000", "model-a");
    let read = latch_inside_the_next_restate(&two.plain);
    let _joined = two.staffed(&two.plain, worker_id(&*joins), &joins);
    assert_eq!(
        read.get(),
        Some(true),
        "the latch must stand open inside the joiner's first restate"
    );
    assert!(two.plain.open());
}
