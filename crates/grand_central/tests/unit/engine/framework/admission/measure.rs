//! The measure of a turn of a band that says `best-fit`: the tightest of
//! the load limits that size a request, and what a part leaves on it.

use super::*;
use crate::engine::framework::admission::{booked::Measure, BandTerms};

/// A part of `tokens` tokens that states no tokens left to prefill.
fn of(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
    }
}

/// A room of one worker under `hold`, with the load limits of `limits` in
/// their order: each a metric and what the worker holds of it at the most.
/// Its list was asked, so each load limit counts the worker, whose report
/// states a queue of three.
fn limited(hold: Hold, limits: &'static [(CostTerm, f64)]) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| {
        let rule = |&(term, capacity): &(CostTerm, f64)| {
            let sent = (!term.reads_load()).then_some(&tally);
            load_limit(&[(term, 1.0)], capacity, sent)
        };
        limits.iter().map(rule).collect()
    };
    let room = room_holding(hold, rules, 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 3)], start), start);
    room
}

/// The measure is the load limit whose room is the smallest share of its
/// ceiling, among those that size a request, and a tie goes to the first
/// listed. Here a queue's load limit stands at three of four: it is the
/// tightest of all, and no part adds to it, so it is never the measure.
#[test]
fn the_measure_is_the_tightest_load_limit_that_sizes_a_request() {
    let limits = &[
        (QUEUED, 4.0),
        (CostTerm::SentRequests, 10.0),
        (CostTerm::SentTokens, 1000.0),
    ];
    let room = limited(COUNT_ONLY, limits);
    let load_limits = &room.load_limits;
    let requests = Measure {
        room: 10.0,
        whole: 10.0,
        below: 0.0,
        request: 1.0,
        token: 0.0,
        uncached: 0.0,
        pool: FIRST,
    };
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        below: 0.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
    };
    // Nothing is booked, and the two stand whole: the first listed.
    assert_eq!(load_limits.measure(0), requests);

    // 9 of 10 requests are left, and 600 of 1,000 tokens.
    assert!(load_limits.book(of(400), FIRST));
    assert_eq!(load_limits.measure(0), tokens);
    assert!(load_limits.candidate(of(600), FIRST), "a look judges");
    assert_eq!(load_limits.measure(0), tokens, "and no look wrote");

    // 3 of 10 requests are left, and 540 of 1,000 tokens.
    for _ in 0..6 {
        assert!(load_limits.book(of(10), FIRST));
    }
    let left = Measure {
        room: 3.0,
        ..requests
    };
    assert_eq!(load_limits.measure(0), left);
}

/// A band reads its own ceiling: the load limit's, less the reserves of
/// the entries over the band. Here an entry reserves half of the load
/// limit, so a band under it has 300 of its 500 tokens left where a band
/// of the entry has 800 of 1,000.
#[test]
fn the_measure_reads_the_bands_own_ceiling() {
    let entry = BandTerms {
        bands: (-10, -1),
        reserved_share: 0.5,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let room = limited(hold, &[(CostTerm::SentTokens, 1000.0)]);
    let load_limits = &room.load_limits;
    assert!(load_limits.book(of(200), FIRST));
    let level = load_limits.hold().entries.level_of(-100);
    assert_eq!(level, 1, "one reserve lies over the band");
    assert_eq!(load_limits.measure(0).room, 800.0);
    assert_eq!(load_limits.measure(level).room, 300.0);
}

/// Load limits that count no worker have no measure: no part fits there.
/// Neither have load limits none of which sizes a request.
#[test]
fn load_limits_that_take_no_part_have_no_measure() {
    let unasked = {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
        room(vec![rule], 1)
    };
    assert_eq!(unasked.load_limits.measure(0), Measure::NONE);

    let queue = limited(COUNT_ONLY, &[(QUEUED, 4.0)]);
    assert_eq!(queue.load_limits.measure(0), Measure::NONE);
}

/// A measure at its ceiling is full, and the judgment then holds no part:
/// not the smallest, and not one that books on another pool alone. One
/// token under the ceiling the measure is not full, and that token fits.
/// No measure is never full.
#[test]
fn a_full_measure_holds_no_part() {
    let room = limited(COUNT_ONLY, &[(CostTerm::SentTokens, 1000.0)]);
    let load_limits = &room.load_limits;
    assert!(load_limits.book(of(999), FIRST));
    assert!(!load_limits.measure(0).full(), "one token is left");
    assert!(load_limits.candidate(of(1), FIRST));

    assert!(load_limits.book(of(1), FIRST));
    let full = load_limits.measure(0);
    assert_eq!(full.room, 0.0);
    assert!(full.full());
    assert!(!load_limits.candidate(of(1), DECODES), "another pool's");
    assert!(!load_limits.candidate(of(1), FIRST), "the smallest part");

    assert!(!Measure::NONE.full());
}

/// A part leaves the measure's room less what it adds there, as its
/// booking counts it. A part that books nothing on the measure's pool
/// leaves the room whole. A part that asks more than the room cannot fit
/// there, and leaves nothing to say: but one over the load limit's whole
/// ceiling may book where the load limit stands low, and leaves none.
#[test]
fn a_part_leaves_the_measures_room_less_what_it_adds_there() {
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        below: 0.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
    };
    assert_eq!(tokens.left_by(of(400), FIRST), Some(200.0));
    assert_eq!(tokens.left_by(of(600), FIRST | DECODES), Some(0.0));
    assert_eq!(tokens.left_by(of(601), FIRST), None, "over the room");
    assert_eq!(tokens.left_by(of(999), FIRST), None, "under the ceiling");
    assert_eq!(tokens.left_by(of(1001), FIRST), Some(0.0), "over it");
    assert_eq!(
        tokens.left_by(of(400), DECODES),
        Some(600.0),
        "another pool"
    );

    // A load limit of two metrics: two for the request, half a token.
    let both = Measure {
        room: 100.0,
        request: 2.0,
        token: 0.5,
        ..tokens
    };
    assert_eq!(both.left_by(of(100), FIRST), Some(48.0));

    // The tokens left to prefill: a part that states them counts by
    // them, and one that states none counts whole.
    let left = Measure {
        room: 1000.0,
        token: 0.0,
        uncached: 1.0,
        ..tokens
    };
    let stated = Part {
        tokens: 800,
        uncached: 300,
    };
    assert_eq!(left.left_by(stated, FIRST), Some(700.0));
    assert_eq!(left.left_by(of(800), FIRST), Some(200.0));

    // A part within a rounding of the room is left to the look: a sum of
    // tenths rounds, and nine of them leave a hair under the tenth.
    let tenths = Measure {
        room: 1.0 - 9.0 * 0.1,
        whole: 1.0,
        request: 0.1,
        token: 0.0,
        ..tokens
    };
    assert!(tenths.room < 0.1, "a hair under");
    assert_eq!(tenths.left_by(of(800), FIRST), Some(0.0));

    // A room over the whole ceiling: a part over that ceiling leaves none
    // there too, whether the room would hold it or not.
    let lifted = Measure {
        room: 2000.0,
        ..tokens
    };
    assert_eq!(lifted.left_by(of(900), FIRST), Some(1100.0));
    assert_eq!(lifted.left_by(of(1100), FIRST), Some(0.0), "in the room");
    assert_eq!(lifted.left_by(of(2100), FIRST), Some(0.0), "over it");

    // What the workers hold far under 0 stands with each bound of the
    // judgment, whose slack is taken of it too: a part that stands
    // within that of the room is left to the look.
    let far = Measure {
        room: 0.5,
        whole: 1.0,
        below: 1e6,
        request: 0.5 + 5e-7,
        token: 0.0,
        ..tokens
    };
    assert_eq!(far.left_by(of(1), FIRST), Some(0.0));
    let none = Measure { below: 0.0, ..far };
    assert_eq!(none.left_by(of(1), FIRST), None, "nothing under 0");

    assert_eq!(Measure::NONE.left_by(of(800), FIRST), Some(0.0));
}

/// A load metric with a negative multiplier lifts a load limit's room over its
/// ceiling. A part over the whole ceiling leaves none on such a measure
/// too: two such tickets tie, and the earliest goes. The look takes each
/// of them, by the judgment's own rule for a part over the ceiling.
#[test]
fn a_part_over_the_whole_ceiling_leaves_none_where_the_room_is_lifted() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| {
        let terms = [(QUEUED, -100.0), (CostTerm::SentTokens, 1.0)];
        vec![load_limit(&terms, 1000.0, Some(&tally))]
    };
    let room = room_holding(COUNT_ONLY, rules, 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 3)], start), start);
    let load_limits = &room.load_limits;

    // The worker's queue of three reads 300 under nothing: 1,300 of room.
    let measure = load_limits.measure(0);
    assert_eq!((measure.room, measure.whole), (1300.0, 1000.0));
    assert_eq!(measure.below, 300.0, "the queue's part, as a size");
    assert_eq!(measure.left_by(of(900), FIRST), Some(400.0));
    for over in [1100, 1400] {
        assert_eq!(measure.left_by(of(over), FIRST), Some(0.0), "{over}");
        assert!(load_limits.candidate(of(over), FIRST), "{over} tokens");
    }
}

/// A room of one worker whose one load limit reads `term` by `weight` and
/// holds `capacity` at the most, under `hold`.
fn weighted(hold: Hold, term: CostTerm, weight: f64, capacity: f64) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| vec![load_limit(&[(term, weight)], capacity, Some(&tally))];
    let room = room_holding(hold, rules, 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 3)], start), start);
    room
}

/// A part that the measure says cannot fit is one the look refuses: the
/// measure spares a look, and never decides against the judgment. Held
/// here at every state of three load limits as bookings fill them: one
/// that counts tokens, one that counts a tenth a request, whose sums
/// round, and one whose host keeps to half of the room.
#[test]
fn a_part_the_measure_says_cannot_fit_is_refused_by_the_look() {
    let half = Hold {
        share: 0.5,
        ..COUNT_ONLY
    };
    let rooms = [
        weighted(COUNT_ONLY, CostTerm::SentTokens, 1.0, 1000.0),
        weighted(COUNT_ONLY, CostTerm::SentRequests, 0.1, 1.0),
        weighted(half, CostTerm::SentTokens, 1.0, 1000.0),
    ];
    let mut spared = 0;
    for room in &rooms {
        let load_limits = &room.load_limits;
        loop {
            let measure = load_limits.measure(0);
            for tokens in (1..=1500).step_by(7) {
                let fits = load_limits.candidate(of(tokens), FIRST);
                if measure.left_by(of(tokens), FIRST).is_none() {
                    assert!(!fits, "{tokens} tokens against {measure:?}");
                    spared += 1;
                }
            }
            if measure.full() || !load_limits.book(of(90), FIRST) {
                break;
            }
        }
    }
    assert!(spared > 100, "the measure spared {spared} looks");
}
