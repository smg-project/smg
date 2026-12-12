//! The cases of a hold whose part follows the count of hosts that decide
//! alone (`share: auto`): it keeps a booking from its start, holds a part
//! of zero until a count is stated, and reads the count in force behind
//! each turn, which it divides by. The share's rule holds under a count
//! that moves:
//! nothing placed is taken back, and a part over the host's new part still
//! holds where the room takes it.

use std::{
    sync::{atomic::Ordering::Relaxed, Arc},
    time::{Duration, Instant},
};

use super::{
    load_limit, request, room_holding, Hold, LoadLimitRule, LoadLimits, Part, Room, COUNT_ONLY,
    FIRST, MODEL, QUEUED,
};
use crate::{
    stages::cost_terms::CostTerm,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

/// The words of a hold under `enforce` whose part follows the count of
/// hosts.
const FOLLOWING: Hold = Hold {
    enforce: true,
    share: Hold::FOLLOWS,
    ..COUNT_ONLY
};

/// A room of two workers, twelve each, under a hold that follows the
/// count of hosts. Its load limit reads the workers' queues and this
/// host's sends. Its list was asked at `start`, under reports that state
/// nothing.
fn following(start: Instant) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let rule = load_limit(&terms, 12.0, Some(&tally));
    let room = room_holding(FOLLOWING, |_| vec![rule], 2);
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    room
}

/// A room of one worker whose load limit holds 1,000 and reopens at 900,
/// under a hold that follows the count of hosts. The load limit reads the
/// worker's queue and the tokens of this host's sends, so a part asks its
/// tokens.
fn of_a_thousand(start: Instant) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)];
    let rule = LoadLimitRule {
        reopen: 0.9,
        ..load_limit(&terms, 1000.0, Some(&tally))
    };
    let room = room_holding(FOLLOWING, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    room
}

/// The word in force of `load_limits`: a part of one at the most, or
/// above one the count of hosts that a following hold divides by.
fn part_of(load_limits: &LoadLimits) -> f64 {
    f64::from_bits(load_limits.share.load(Relaxed))
}

/// How many parts more book on `room`'s load limits, one behind the other,
/// until one does not: each stays booked.
fn booking(room: &Room, part: Part) -> usize {
    std::iter::repeat_with(|| room.load_limits.book(part, FIRST))
        .take_while(|booked| *booked)
        .count()
}

/// A part of `tokens` tokens.
const fn sized(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
    }
}

/// A hold that follows the count of hosts keeps a booking, under
/// `count-only` too, and says that it follows. A hold under a number says
/// neither more than it did.
#[test]
fn a_hold_that_follows_the_count_keeps_a_booking_from_its_start() {
    let counting = Hold {
        enforce: false,
        ..FOLLOWING
    };
    assert!(counting.follows() && counting.keeps());
    assert!(FOLLOWING.follows() && FOLLOWING.keeps());
    for share in [1.0, 0.5, f64::MIN_POSITIVE] {
        let numbered = Hold {
            share,
            ..COUNT_ONLY
        };
        assert!(!numbered.follows(), "{share}");
        assert_eq!(numbered.keeps(), share < 1.0, "{share}");
    }
}

/// Until a count is stated the part is zero: one part books where the
/// room holds it and the host's own side is empty, as at any part, and
/// no second. A count of zero says that none is stated, and turns
/// nothing. At one host the whole room books: 23 more beside the one.
#[test]
fn until_a_count_is_stated_the_part_is_zero() {
    let start = Instant::now();
    let room = following(start);
    let part = Part::of(&request(-100));
    assert_eq!(part_of(&room.load_limits), 0.0);
    assert_eq!(room.admitted.hosts(), 0);
    room.admitted.turn(|| 0, &room.clock, start);
    assert_eq!(room.admitted.hosts(), 0, "no count is stated");
    assert!(room.admitted.awaits_hosts());
    assert_eq!(part_of(&room.load_limits), 0.0);
    assert_eq!(booking(&room, part), 1, "one part, and no second");
    assert!(!room.load_limits.candidate(part, FIRST));
    room.admitted.turn(|| 1, &room.clock, start);
    assert!(!room.admitted.awaits_hosts(), "from the first turn on");
    assert_eq!(part_of(&room.load_limits), 1.0);
    assert_eq!(booking(&room, part), 23);
}

/// A turn moves the part of the load limits made so far and of those made
/// later. At four hosts a quarter of a room of 24 is six parts, and one
/// part more books. At two hosts twelve and one more. At eight hosts the
/// part is three: the host stands over it, books nothing more, and
/// nothing booked is taken back. Once its own side has fallen to three,
/// one part more books again.
#[test]
fn a_turn_moves_the_part_and_takes_nothing_back() {
    let start = Instant::now();
    let room = following(start);
    let part = Part::of(&request(-100));
    room.admitted.turn(|| 4, &room.clock, start);
    assert_eq!(room.admitted.hosts(), 4);
    assert_eq!(part_of(&room.load_limits), 4.0, "the count itself");
    assert_eq!(booking(&room, part), 7, "a quarter of 24, and one more");
    room.admitted.turn(|| 2, &room.clock, start);
    assert_eq!(booking(&room, part), 6, "a half of 24 and one more: 13");
    room.admitted.turn(|| 8, &room.clock, start);
    assert_eq!(booking(&room, part), 0, "over an eighth of 24");
    assert!(
        !room.load_limits.candidate(part, FIRST),
        "and a look says what the booking says"
    );
    // Ten of the thirteen end: three stand, an eighth of 24.
    for _ in 0..10 {
        room.load_limits.unbook(part, FIRST);
    }
    assert_eq!(booking(&room, part), 1, "one part more beside the three");
    // The load limits of a model asked later start at the part in force.
    let later = room.admitted.load_limits(0, "model-b");
    let later = later.expect("the admission is on");
    assert_eq!(part_of(&later), 8.0);
    assert_eq!(part_of(&room.load_limits), 8.0, "{MODEL}");
    // Back at one host the whole room books: twenty more beside the four.
    room.admitted.turn(|| 1, &room.clock, start);
    assert_eq!(booking(&room, part), 20);
}

/// A room that the count divides whole gives that whole number. One
/// worker holds 98, and of 49 hosts each has two: two parts book inside
/// the host's part, and one more where the room takes it. Times 1 over
/// 49 the room read just under two, and the third was held.
#[test]
fn a_room_that_the_count_divides_whole_gives_that_whole_number() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let rule = load_limit(&terms, 98.0, Some(&tally));
    let room = room_holding(FOLLOWING, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    room.admitted.turn(|| 49, &room.clock, start);
    let part = Part::of(&request(-100));
    assert_eq!(booking(&room, part), 3, "two of 98 among 49, and one more");
}

/// The share's rule holds under a count that moves. A part of 400 is
/// larger than a quarter of a room of 1,000: it holds where the room takes
/// it and the host's other parts stand inside the host's part. So the
/// first books at four hosts, and a second does not. At one host the
/// second books, and the room has none for a third. At eight hosts the
/// two stay, and nothing more books. With both ended, a part of 400 books
/// again, over the host's part of 125: a request over the new part still
/// gets its turn.
#[test]
fn the_shares_rule_holds_under_a_count_that_moves() {
    let start = Instant::now();
    let room = of_a_thousand(start);
    let (clock, load_limits) = (&room.clock, &room.load_limits);
    let part = sized(400);
    room.admitted.turn(|| 4, clock, start);
    assert!(
        load_limits.book(part, FIRST),
        "over its part, in an empty room"
    );
    assert!(
        !load_limits.book(part, FIRST),
        "400 stand over a part of 250"
    );
    room.admitted.turn(|| 1, clock, start);
    assert!(load_limits.book(part, FIRST), "the whole room takes 800");
    assert!(!load_limits.book(part, FIRST), "and no 1,200");
    room.admitted
        .turn(|| 8, clock, start + Duration::from_secs(1));
    assert!(
        !load_limits.book(part, FIRST),
        "800 stand over a part of 125"
    );
    assert!(!load_limits.book(sized(1), FIRST), "and one token too");
    load_limits.unbook(part, FIRST);
    load_limits.unbook(part, FIRST);
    assert!(load_limits.book(part, FIRST), "a turn for the large part");
    assert!(load_limits.candidate(sized(1), FIRST) == load_limits.book(sized(1), FIRST));
}

/// A document none of whose admissions follows the count is never turned,
/// and awaits none: its holds keep the share they were built at.
#[test]
fn a_hold_under_a_number_is_never_turned() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let hold = Hold {
        enforce: true,
        share: 0.25,
        ..COUNT_ONLY
    };
    let rule = load_limit(&terms, 12.0, Some(&tally));
    let room = room_holding(hold, |_| vec![rule], 2);
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    assert!(!room.admitted.awaits_hosts());
    room.admitted.turn(|| 2, &room.clock, start);
    assert_eq!(room.admitted.hosts(), 0, "no turn");
    assert_eq!(part_of(&room.load_limits), 0.25);
    assert_eq!(booking(&room, Part::of(&request(-100))), 7);
}
