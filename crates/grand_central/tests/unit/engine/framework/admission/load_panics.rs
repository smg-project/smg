//! A worker's load read that panics inside a restate or a recheck: what the marks, the free
//! counts and the restate's turn hold once the unwind has passed.

use std::{
    cell::Cell,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    rc::Rc,
    sync::{atomic::Ordering::SeqCst, Arc},
    time::{Duration, Instant},
};

use super::{
    load_limit, look, measure, queued_and_sent, room_holding, DispatchCredit, Hold, Key,
    LoadLimitRule, Part, Room, SentSettings, COUNT_ONLY, FIRST,
};
use crate::{
    engine::framework::admission::{
        at_the_in_flight_read, over_bit, BandEntries, BandTerms, Since,
    },
    stages::cost_terms::CostTerm,
};

const LOAD_PANIC: &str = "the worker's load read panics";

/// From the next one on, every read of a worker's live count on this thread panics, until
/// `healed` is set.
fn load_reads_panic(healed: &Rc<Cell<bool>>) {
    let healed = Rc::clone(healed);
    at_the_in_flight_read(move || {
        if !healed.get() {
            load_reads_panic(&healed);
            panic_any(LOAD_PANIC);
        }
    });
}

/// Counts into `reads` every read of a worker's live count on this thread.
fn count_load_reads(reads: &Rc<Cell<u32>>) {
    let reads = Rc::clone(reads);
    at_the_in_flight_read(move || {
        reads.set(reads.get() + 1);
        count_load_reads(&reads);
    });
}

/// Runs `call`, which the load read's panic must unwind: a failed assertion inside it is no
/// such unwind.
fn unwound_by_the_load_read(call: impl FnOnce()) {
    let payload = catch_unwind(AssertUnwindSafe(call)).expect_err("the load read panicked");
    assert_eq!(payload.downcast_ref::<&str>(), Some(&LOAD_PANIC));
}

/// The load limit at `index` of its list that reads the live count alone.
fn live(index: usize, capacity: f64) -> LoadLimitRule {
    LoadLimitRule {
        index,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], capacity, None)
    }
}

/// One worker under `rules` and `hold`, its list asked under a report of `queued`: the room,
/// leaked for a step that reads it, the worker's member and the report's instant.
fn leaked(
    hold: Hold,
    rules: Vec<LoadLimitRule>,
    queued: i32,
) -> (&'static Room, Arc<Since>, Instant) {
    let room: &'static Room = Box::leak(Box::new(room_holding(hold, |_| rules, 1)));
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, queued)], start), start);
    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0));
    (room, member.expect("a load limit counts the worker"), start)
}

/// #13125. A sized pool reads the live count once more, ahead of the restate's judgment.
#[test]
fn a_restate_whose_load_read_panics_ends_its_turn_and_a_release_is_judged_at_once() {
    for hold in [COUNT_ONLY, measure::sizing(COUNT_ONLY)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
        let (room, member, start) = leaked(hold, vec![requests, live(1, 10.0)], 0);
        assert!(room.pick(1, 0, Part::default()));
        assert!(room.overloaded(0), "one request of one");
        let healed = Rc::new(Cell::new(false));
        load_reads_panic(&healed);
        unwound_by_the_load_read(|| {
            room.admitted
                .swept(&room.clock, start + Duration::from_secs(1));
        });
        assert_eq!(
            member.load.restating.load(SeqCst) & 1,
            0,
            "the restate's turn ended"
        );
        let word = member.load.over.load(SeqCst);
        assert_ne!(word & over_bit(0, 0), 0, "one request of one still");
        // The release is judged at once, by the rule that needs no live count: the load read
        // unwinds it behind that judgment.
        unwound_by_the_load_read(|| room.admitted.unbook(Key::Seed(1), FIRST));
        assert_eq!(
            member.load.over.load(SeqCst) & over_bit(0, 0),
            0,
            "no request of one"
        );
        assert!(room.overloaded(0), "the live count is unread");
        healed.set(true);
        room.admitted
            .swept(&room.clock, start + Duration::from_secs(2));
        assert_eq!(member.load.over.load(SeqCst), 0);
        assert!(room.load_limits.open());
    }
}

/// #13125. A fault of the restate's own, behind its take of the sends.
#[test]
fn a_restate_that_unwinds_ends_its_turn() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let requests = load_limit(&[(CostTerm::SentRequests, 1.0)], 1.0, Some(&tally));
    let (room, member, start) = leaked(COUNT_ONLY, vec![requests], 0);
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

/// A dispatch at another size than its pick is judged by a recheck alone: a crossing that the
/// recheck lost stood nowhere.
#[test]
fn a_recheck_whose_load_read_panics_keeps_the_crossing_of_a_rule_that_reads_no_live_count() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 10.0, Some(&tally));
    let (room, member, start) = leaked(COUNT_ONLY, vec![tokens, live(1, 10.0)], 0);
    let of = |tokens| Part {
        tokens,
        uncached: 0,
    };
    assert!(room.pick(1, 0, of(4)));
    assert!(!room.overloaded(0), "four tokens of ten");
    // The dispatch's first recheck, behind its unsent unit, reads the live count. The second,
    // behind the move of the tally to the sent size, reads it no more.
    let healed = Rc::new(Cell::new(false));
    let from_the_second = Rc::clone(&healed);
    at_the_in_flight_read(move || load_reads_panic(&from_the_second));
    let named = (room.ids[0], 0);
    unwound_by_the_load_read(|| {
        room.admitted
            .sent_booked(Key::Seed(1), FIRST, named, (of(10), None));
    });
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "ten tokens of ten: the crossing stands"
    );
    assert!(!room.load_limits.open());
    let told = || {
        let mut told = Vec::new();
        room.admitted
            .uses(|limit| told.push((limit.used, limit.ceiling, limit.workers)));
        told
    };
    // A scrape reads no live count of a worker whose count is unread, and counts it nowhere.
    assert_eq!(told(), [(0.0, 0.0, 0), (0.0, 0.0, 0)]);
    healed.set(true);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(told(), [(10.0, 10.0, 1), (0.0, 10.0, 1)]);
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "ten tokens of ten still"
    );
}

/// Two rules weigh the live count. The read that judges the first is the last that answers.
#[test]
fn a_crossing_judged_by_one_live_count_stands_when_the_next_load_read_panics() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(CostTerm::SentTokens, 1.0), (CostTerm::InFlight, 1.0)];
    let mixed = load_limit(&terms, 10.0, Some(&tally));
    let (room, member, start) = leaked(COUNT_ONLY, vec![mixed, live(1, 10.0)], 0);
    let at = start + Duration::from_secs(1);
    let booked = Part {
        tokens: 3,
        uncached: 0,
    };
    assert!(room.pick(1, 0, booked));
    let healed = Rc::new(Cell::new(false));
    let from_the_second = Rc::clone(&healed);
    at_the_in_flight_read(move || load_reads_panic(&from_the_second));
    // Nine tokens and one request in flight reach the mixed rule's ten.
    unwound_by_the_load_read(|| room.send(&tally, 0, 6, at));
    assert_ne!(
        member.load.over.load(SeqCst) & over_bit(0, 0),
        0,
        "ten of ten: the crossing stands"
    );
    healed.set(true);
    room.admitted.unbook(Key::Seed(1), FIRST);
    room.admitted.swept(&room.clock, at);
    assert_eq!(
        member.load.over.load(SeqCst),
        over_bit(0, 0),
        "six of ten, over the reopen mark of five: the crossing stands, and it alone"
    );
}

/// Ceilings of ten and of eight, reopen marks of five and of four. A report clears the upper
/// mark alone, and the request is cancelled inside the load read behind that clear.
#[test]
fn a_load_read_that_panics_behind_a_restates_clear_restores_no_mark() {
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
    let (room, member, start) = leaked(hold, rules, 9);
    assert!(room.pick(1, 0, Part::default()));
    let both = over_bit(0, 0) | over_bit(0, 1);
    assert_eq!(
        member.load.over.load(SeqCst) & both,
        both,
        "nine queued and one sent, of ten and of eight"
    );
    let report = |queued, second| {
        let at = start + Duration::from_secs(second);
        let loads = room.loads(&[(0, queued)], at);
        room.admitted.reported(&loads, &room.clock, at);
    };
    // The restate's judgment reads the live count first; the recheck behind its clear is next.
    let healed = Rc::new(Cell::new(false));
    let inside = Rc::clone(&healed);
    at_the_in_flight_read(move || {
        at_the_in_flight_read(move || {
            room.admitted.unbook(Key::Seed(1), FIRST);
            load_reads_panic(&inside);
            panic_any(LOAD_PANIC);
        });
    });
    unwound_by_the_load_read(|| report(4, 1));
    let word = member.load.over.load(SeqCst);
    assert_eq!(
        word & both,
        0,
        "four of ten and of eight, at the lower reopen mark: the cancel is judged"
    );
    assert_eq!(member.load.restating.load(SeqCst) & 1, 0);
    assert!(
        !member.load.rejudge.load(SeqCst),
        "the recheck left to the restate ran"
    );
    assert!(!room.load_limits.open_at(0) && !room.load_limits.open_at(1));
    healed.set(true);
    report(6, 2);
    assert_eq!(
        member.load.over.load(SeqCst),
        0,
        "six of ten and of eight crosses neither"
    );
    assert!(room.load_limits.open_at(0) && room.load_limits.open_at(1));
}

#[test]
fn a_worker_whose_live_count_is_unread_has_no_room_until_a_recheck_reads_it() {
    let (room, member, _) = leaked(COUNT_ONLY, vec![live(0, 10.0)], 0);
    assert!(room.pick(1, 0, Part::default()));
    assert!(room.pick(2, 0, Part::default()));
    let healed = Rc::new(Cell::new(false));
    load_reads_panic(&healed);
    unwound_by_the_load_read(|| room.admitted.unbook(Key::Seed(1), FIRST));
    assert!(room.overloaded(0), "one in flight of ten, and unread");
    assert!(!room.load_limits.open());
    healed.set(true);
    room.admitted.unbook(Key::Seed(2), FIRST);
    assert_eq!(member.load.over.load(SeqCst), 0);
    assert!(room.load_limits.open(), "none in flight of ten, and read");
}

#[test]
fn a_pass_reads_the_live_count_once_for_every_rule_that_weighs_it() {
    let (room, _, start) = leaked(COUNT_ONLY, vec![live(0, 10.0), live(1, 20.0)], 0);
    assert!(room.pick(1, 0, Part::default()));
    let reads = Rc::new(Cell::new(0));
    count_load_reads(&reads);
    room.admitted
        .swept(&room.clock, start + Duration::from_secs(1));
    assert_eq!(reads.take(), 1, "a restate's judgment of both rules");
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert_eq!(reads.take(), 1, "a recheck of both rules");
}
