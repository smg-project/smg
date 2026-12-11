//! The cases of a hold whose part follows the count of hosts that decide
//! alone (`share: auto`): it keeps a booking from its start, takes one
//! request a worker until a count is stated, and reads the count in force
//! behind each turn, which it divides by on each worker. The share's rule
//! holds under a count that moves: nothing placed is taken back, and a
//! worker under its host's part takes the next request whatever its size.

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
/// count of hosts, beside the count of sends that its load limit reads.
/// The load limit reads the workers' queues and this host's sends. Its
/// list was asked at `start`, under reports that state nothing.
fn following(start: Instant) -> (Room, Arc<DispatchCredit>) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let rule = load_limit(&terms, 12.0, Some(&tally));
    let room = room_holding(FOLLOWING, |_| vec![rule], 2);
    room.staffed(&room.loads(&[(0, 0), (1, 0)], start), start);
    (room, tally)
}

/// A room of one worker whose load limit holds 1,000 and reopens at 900,
/// under a hold that follows the count of hosts, beside the count of
/// sends that the load limit reads. The load limit reads the worker's
/// queue and the tokens of this host's sends.
fn of_a_thousand(start: Instant) -> (Room, Arc<DispatchCredit>) {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentTokens, 1.0)];
    let rule = LoadLimitRule {
        reopen: 90,
        ..load_limit(&terms, 1000.0, Some(&tally))
    };
    let room = room_holding(FOLLOWING, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    (room, tally)
}

/// The word in force of `load_limits`: a part of one at the most, or
/// above one the count of hosts that a following hold divides by.
fn part_of(load_limits: &LoadLimits) -> f64 {
    f64::from_bits(load_limits.share.load(Relaxed))
}

/// States `hosts` as the count of hosts at `now` and restates every
/// worker behind it, as the engine's upkeep does.
fn turned(room: &Room, hosts: u32, now: Instant) {
    room.admitted.turn(|| hosts, &room.clock, now);
    room.admitted.swept(&room.clock, now);
}

/// Whether `worker` has room under the room's one load limit: its word
/// bears no mark, and the load limit counts it.
fn has_room(room: &Room, worker: usize) -> bool {
    let picked = (room.ids[worker], 0);
    let member = room.admitted.member_of(&room.load_limits, 0, picked);
    let (member, _) = member.expect("a worker that the load limit counts");
    member.over.load(Relaxed) == 0
}

/// Places requests of no tokens at `at`, one behind the other, each on
/// the first worker that has room, until no turn stands: how many went on
/// each worker. No room of these cases takes a hundred.
fn filling(room: &Room, tally: &DispatchCredit, at: Instant) -> Vec<usize> {
    let mut went = vec![0; room.ids.len()];
    for _ in 0..100 {
        if !room.load_limits.book(sized(0), FIRST) {
            break;
        }
        let free = (0..room.ids.len()).find(|&worker| has_room(room, worker));
        let worker = free.expect("a turn stands where a worker has room");
        room.send(tally, worker, 0, at);
        room.load_limits.unbook(FIRST);
        went[worker] += 1;
    }
    went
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

/// Until a count is stated the part is zero. A host with nothing of its
/// own on a worker is judged there by the worker's whole load, so each
/// worker takes one request; at a part of zero that request reaches every
/// mark, and the worker takes no second. A count of zero says that none
/// is stated, and turns nothing. A first count moves the part, and the
/// upkeep's pass behind it judges each worker by it: at one host each
/// worker takes its whole twelve, the one it holds among them.
#[test]
fn until_a_count_is_stated_each_worker_takes_one_request() {
    let start = Instant::now();
    let (room, tally) = following(start);
    let part = Part::of(&request(-100));
    assert_eq!(part_of(&room.load_limits), 0.0);
    assert_eq!(room.admitted.hosts(), 0);
    room.admitted.turn(|| 0, &room.clock, start);
    assert_eq!(room.admitted.hosts(), 0, "no count is stated");
    assert!(room.admitted.awaits_hosts());
    assert_eq!(part_of(&room.load_limits), 0.0);
    // Behind the reports' sample: a restate keeps the sends.
    let first = start + Duration::from_millis(500);
    assert_eq!(filling(&room, &tally, first), [1, 1], "one a worker");
    assert!(!room.load_limits.book(part, FIRST), "no worker has room");
    assert!(!room.load_limits.candidate(part), "and a look says so too");
    let sent = start + Duration::from_secs(1);
    turned(&room, 1, sent);
    assert!(!room.admitted.awaits_hosts(), "from the first turn on");
    assert_eq!(part_of(&room.load_limits), 1.0);
    assert_eq!(filling(&room, &tally, sent), [11, 11]);
}

/// A turn moves the part of the load limits made so far and of those made
/// later, and the upkeep's pass behind it judges each worker by the new
/// part. At four hosts a quarter of a worker's twelve is three: three
/// requests go on each worker. At two hosts each takes three more, a half
/// of twelve. At eight hosts each stands over its part of one and a half:
/// no worker has room, and nothing placed is taken back. Once a worker's
/// own side has ended it takes two: one inside the part, and the one that
/// reaches it.
#[test]
fn a_turn_moves_the_part_and_takes_nothing_back() {
    let start = Instant::now();
    let (room, tally) = following(start);
    let part = Part::of(&request(-100));
    let sent = start + Duration::from_secs(1);
    turned(&room, 4, sent);
    assert_eq!(room.admitted.hosts(), 4);
    assert_eq!(part_of(&room.load_limits), 4.0, "the count itself");
    assert_eq!(filling(&room, &tally, sent), [3, 3], "a quarter of twelve");
    turned(&room, 2, sent);
    assert_eq!(filling(&room, &tally, sent), [3, 3], "a half of twelve");
    turned(&room, 8, sent);
    assert_eq!(filling(&room, &tally, sent), [0, 0], "over an eighth of it");
    assert!(
        !room.load_limits.candidate(part),
        "and a look says what the turn says"
    );
    assert_eq!(room.first(), (12.0, 24.0, 2), "nothing is taken back");
    // The first worker's six end: it stands under an eighth of twelve.
    for _ in 0..6 {
        room.end(&tally, 0, 0, sent);
    }
    room.admitted.swept(&room.clock, sent);
    assert_eq!(filling(&room, &tally, sent), [2, 0], "one and a half");
    // The load limits of a model asked later start at the part in force.
    let later = room.admitted.load_limits(0, "model-b");
    let later = later.expect("the admission is on");
    assert_eq!(part_of(&later), 8.0);
    assert_eq!(part_of(&room.load_limits), 8.0, "{MODEL}");
    // Back at one host each worker takes its whole twelve: ten beside the
    // first worker's two, and six beside the second's six.
    turned(&room, 1, sent);
    assert_eq!(filling(&room, &tally, sent), [10, 6]);
}

/// A worker's room that the count divides whole gives that whole number.
/// One worker holds 273, and of 91 hosts each has three: three requests
/// go on the worker, and no fourth. Times 1 over 91 the part read just
/// over three, and a fourth went.
#[test]
fn a_room_that_the_count_divides_whole_gives_that_whole_number() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let terms = [(QUEUED, 1.0), (CostTerm::SentRequests, 1.0)];
    let rule = load_limit(&terms, 273.0, Some(&tally));
    let room = room_holding(FOLLOWING, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    turned(&room, 91, sent);
    let rounded = 1.0 / f64::from(room.admitted.hosts());
    assert!(273.0 * rounded > 3.0, "times a rounded part: over three");
    assert_eq!(filling(&room, &tally, sent), [3], "273 among 91");
}

/// The share's rule holds under a count that moves. No load limit sizes a
/// request: a worker under its host's part takes the next request
/// whatever its size. So a request of 400 tokens goes at four hosts,
/// where the part is 250, and stands over it: a second waits. At one host
/// the worker takes two more, the third at 800 of its 1,000, and no
/// fourth. At eight hosts the three stay, and nothing more goes. With the
/// three ended, a request of 400 goes again, over the host's part of 125.
#[test]
fn the_shares_rule_holds_under_a_count_that_moves() {
    let start = Instant::now();
    let (room, tally) = of_a_thousand(start);
    let load_limits = &room.load_limits;
    let part = sized(400);
    let sent = start + Duration::from_secs(1);
    turned(&room, 4, sent);
    assert!(
        room.placed(&tally, 0, 400, sent),
        "under its part, with nothing of the host's on it"
    );
    assert!(
        !load_limits.book(part, FIRST),
        "400 stand over a part of 250"
    );
    turned(&room, 1, sent);
    assert!(room.placed(&tally, 0, 400, sent), "400 of its 1,000");
    assert!(room.placed(&tally, 0, 400, sent), "and 800 of them");
    assert!(!load_limits.book(part, FIRST), "1,200 stand over it");
    turned(&room, 8, sent);
    assert!(
        !load_limits.book(part, FIRST),
        "1,200 stand over a part of 125"
    );
    assert!(!load_limits.book(sized(1), FIRST), "and one token too");
    for _ in 0..3 {
        room.end(&tally, 0, 400, sent);
    }
    room.admitted.swept(&room.clock, sent);
    assert!(
        room.placed(&tally, 0, 400, sent),
        "a turn for the large request"
    );
    assert!(!load_limits.candidate(sized(1)), "400 over a part of 125");
    assert!(!load_limits.book(sized(1), FIRST), "and the turn says so");
}

/// A document none of whose admissions follows the count is never turned,
/// and awaits none: its holds keep the share they were built at. A
/// quarter of a worker's twelve is three, on each of the two workers.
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
    let sent = start + Duration::from_secs(1);
    turned(&room, 2, sent);
    assert_eq!(room.admitted.hosts(), 0, "no turn");
    assert_eq!(part_of(&room.load_limits), 0.25);
    assert_eq!(filling(&room, &tally, sent), [3, 3]);
}

/// Under a count of hosts no part is divided: the count stands on the
/// use's side of the test. Three hosts share one worker bounded at 12.
/// Three of this host's own requests leave the worker room, and the fourth
/// reaches the mark: three times four is twelve.
#[test]
fn three_hosts_reach_a_mark_of_twelve_at_four_own_requests_each() {
    let start = Instant::now();
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentRequests, 1.0)], 12.0, Some(&tally));
    let room = room_holding(FOLLOWING, |_| vec![rule], 1);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    turned(&room, 3, start);
    for _ in 0..3 {
        room.send(&tally, 0, 0, start);
    }
    assert!(has_room(&room, 0), "three own requests: nine of twelve");
    room.send(&tally, 0, 0, start);
    assert!(!has_room(&room, 0), "the fourth reaches the mark");
}
