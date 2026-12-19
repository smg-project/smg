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

/// One worker under `rules`, its list asked, leaked for a step that reads it.
fn leaked(rules: Vec<LoadLimitRule>) -> (&'static Room, Instant) {
    let room: &'static Room = Box::leak(Box::new(room(rules, 1)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    (room, start)
}

/// Sets the step of the next judgment by the test of the bound. A step books or releases under
/// a seed of another booking shard than the judging call's, which holds its own locked.
pub(super) fn at_the_crossing(step: impl FnMut() + 'static) {
    AT_THE_CROSSING.with(|at| *at.borrow_mut() = Some(Box::new(step)));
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
fn a_pick_that_marks_its_worker_behind_a_release_judges_the_worker_again() {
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
    assert!(member.load.live_worker.is_none(), "no rule reads live load");
    assert!(room.pick(1, 0, Part::default()));
    // The second rule's step runs between the first rule's tally read and the write of its mark.
    // Seeds 1 and 2 stand in different booking shards: the pick holds seed 2's locked.
    let release = move || room.admitted.unbook(Key::Seed(1), FIRST);
    let at_the_first_rule =
        move || AT_THE_CROSSING.with(|step| *step.borrow_mut() = Some(Box::new(release)));
    AT_THE_CROSSING.with(|step| *step.borrow_mut() = Some(Box::new(at_the_first_rule)));
    assert!(room.pick(2, 0, Part::default()));
    assert_eq!(
        member.load.on.read(),
        (1, 0, 0),
        "the release ran inside the pick"
    );
    assert_eq!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "one request of two, at the reopen mark of one"
    );
    assert!(room.load_limits.open(), "the worker has room");
}

/// One worker under a limit of three requests that reopens at 80 %, half reserved to the bands
/// from -10 up: their mark is 3 (reopen 2.4), the others' 1.5. A second limit, never reached,
/// gives a judgment its second step.
fn reserving_half() -> &'static Room {
    use crate::engine::framework::admission::BandTerms;
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let entry = BandTerms {
        bands: (-10, -1),
        reserved_share: 0.5,
        ..BandTerms::default()
    };
    let hold = super::Hold {
        entries: super::BandEntries::of([entry]),
        ..super::COUNT_ONLY
    };
    let requests = LoadLimitRule {
        reopen: 80,
        ..load_limit(&[(CostTerm::SentRequests, 1.0)], 3.0, Some(&tally))
    };
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 100.0, Some(&tally))
    };
    let room = super::room_holding(hold, move |_| vec![requests, tokens], 1);
    let room: &'static Room = Box::leak(Box::new(room));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 0)], start), start);
    room
}

#[test]
fn a_recheck_that_marks_its_worker_behind_a_release_judges_the_worker_again() {
    let room = reserving_half();
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    assert!(member.load.live_worker.is_none(), "no rule reads live load");
    let (whole, others) = (over_bit(0, 0), over_bit(0, 1));
    assert!(room.pick(1, 0, Part::default()));
    // The second pick marks the other bands. Behind its first rule's tally read a third pick
    // adds its part and stops ahead of its judgment, so the second pick's recheck reads three.
    // The first pick is released between that read and the recheck's exchange.
    let at_the_second_rule = move || {
        let third = room.admitted.member_of(&room.load_limits, 0, named);
        third.expect("the member").load.on.add(Part::default(), 0);
        super::at_the_rejudge(move || room.admitted.unbook(Key::Seed(1), FIRST));
    };
    at_the_crossing(move || at_the_crossing(at_the_second_rule));
    assert!(room.pick(2, 0, Part::default()));
    // The third pick goes on, and finds no new mark to judge again.
    member.judged();
    assert_eq!(
        member.load.on.read(),
        (2, 0, 0),
        "the release ran inside the recheck"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & others,
        0,
        "two requests, over the other bands' 1.5"
    );
    assert_eq!(
        member.load.over.load(SeqCst) & whole,
        0,
        "two requests of three, under the reopen mark of 2.4"
    );
    assert!(room.load_limits.open_at(0), "a reserved band has room");
}

#[test]
fn a_recross_that_marks_its_worker_behind_a_release_judges_the_worker_again() {
    let room = reserving_half();
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let (whole, others) = (over_bit(0, 0), over_bit(0, 1));
    for seed in 1..=3 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    assert_eq!(
        member.load.over.load(SeqCst) & (whole | others),
        whole | others,
        "three requests of three"
    );
    // The first pick's release clears the whole mark at two, and judges again by the test of
    // the bound: two is over the other bands' 1.5. Inside that judgment a fourth pick lands
    // ahead of the first rule's tally read and is released behind it.
    let ran = Rc::new(Cell::new(false));
    let released = Rc::clone(&ran);
    at_the_crossing(move || {
        assert!(room.pick(4, 0, Part::default()));
        let released = Rc::clone(&released);
        at_the_crossing(move || {
            room.admitted.unbook(Key::Seed(4), FIRST);
            released.set(true);
        });
    });
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(
        ran.get(),
        "the release judged again by the test of the bound"
    );
    assert_eq!(
        member.load.on.read(),
        (2, 0, 0),
        "the first and the fourth pick are gone"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & others,
        0,
        "two requests, over the other bands' 1.5"
    );
    assert_eq!(
        member.load.over.load(SeqCst) & whole,
        0,
        "two requests of three, under the reopen mark of 2.4"
    );
    assert!(room.load_limits.open_at(0), "a reserved band has room");
}

#[test]
fn a_clear_that_lands_behind_a_crossing_is_judged_again_by_the_reopen_mark() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 4.0, Some(&tally));
    let (room, _) = leaked(vec![rule]);
    let named = (room.ids[0], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, named);
    let member = member.expect("a load limit counts the worker");
    let mark = over_bit(0, 0);
    for seed in 1..=4 {
        assert!(room.pick(seed, 0, Part::default()));
    }
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_ne!(member.load.over.load(SeqCst) & mark, 0, "marked at four");
    // The second release reads two, the reopen mark, and computes a clear. Ahead of its exchange
    // two picks raise the worker to four, where the mark is found set, and a release leaves three.
    let ran = Rc::new(Cell::new(false));
    let crossed = Rc::clone(&ran);
    super::at_the_rejudge(move || {
        assert!(room.pick(5, 0, Part::default()) && room.pick(6, 0, Part::default()));
        room.admitted.unbook(Key::Seed(3), FIRST);
        crossed.set(true);
    });
    room.admitted.unbook(Key::Seed(2), FIRST);
    assert!(ran.get(), "the second release computed a clear");
    assert_eq!(
        member.load.on.read(),
        (3, 0, 0),
        "two, then four, then three"
    );
    assert_ne!(
        member.load.over.load(SeqCst) & mark,
        0,
        "three requests of four, above the reopen mark of two"
    );
    assert!(!room.load_limits.open(), "the worker has no room");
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
