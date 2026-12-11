//! The measure of a turn of a band that says `best-fit`, and the sized look of `first-fit` and
//! `best-fit`: each is set against the worker that offered the most room while a ticket waited.

use super::*;
use crate::engine::framework::admission::{booked::Measure, BandTerms};

/// A part of `tokens` tokens that states no tokens left to prefill.
fn of(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
    }
}

/// A room of `workers` workers under `hold`, with the load limits of `limits` in their order:
/// each a metric and what a worker holds of it at the most. A ticket waits and the list was
/// asked, so each worker's restate offered its room; each report states a queue of three.
fn limited(hold: Hold, limits: &'static [(CostTerm, f64)], workers: usize) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| {
        let rule = |&(term, capacity): &(CostTerm, f64)| {
            let sent = (!term.reads_load()).then_some(&tally);
            load_limit(&[(term, 1.0)], capacity, sent)
        };
        limits.iter().map(rule).collect()
    };
    let room = room_holding(hold, rules, workers);
    room.load_limits.waits(true);
    restated(&room);
    room
}

/// Asks the room's list where none stands, and restates every worker: each offers its room.
fn restated(room: &Room) {
    let now = Instant::now();
    let queues: Vec<_> = (0..room.workers.len()).map(|worker| (worker, 3)).collect();
    room.staffed(&room.loads(&queues, now), now);
}

const TOKENS: &[(CostTerm, f64)] = &[(CostTerm::SentTokens, 1000.0)];

/// The measure is the load limit under which the worker has the smallest share of its mark
/// left, among those that size a request, and a tie goes to the first listed. A queue's load
/// limit stands at three of four: the tightest of all, and no part adds to it, so it is never
/// the measure.
#[test]
fn the_measure_is_the_tightest_load_limit_that_sizes_a_request() {
    let limits = &[
        (QUEUED, 4.0),
        (CostTerm::SentRequests, 10.0),
        (CostTerm::SentTokens, 1000.0),
    ];
    let room = limited(COUNT_ONLY, limits, 1);
    let load_limits = &room.load_limits;
    let requests = Measure {
        room: 10.0,
        whole: 10.0,
        request: 1.0,
        token: 0.0,
        uncached: 0.0,
        pool: FIRST,
    };
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
    };
    // Nothing stands on the worker, and the two stand whole: the first listed.
    assert_eq!(load_limits.measure(0), requests);

    // 9 of 10 requests are left, and 600 of 1,000 tokens.
    assert!(room.pick(1, 0, of(400)));
    assert_eq!(load_limits.measure(0), tokens);
    assert!(load_limits.fits(of(600), FIRST), "a look judges");
    assert_eq!(load_limits.measure(0), tokens, "and no look wrote");

    // 3 of 10 requests are left, and 540 of 1,000 tokens.
    for seed in 2..8 {
        assert!(room.pick(seed, 0, of(10)));
    }
    let left = Measure {
        room: 3.0,
        ..requests
    };
    assert_eq!(load_limits.measure(0), left);
}

/// A band reads its own mark: the worker's cap, less the reserves of the entries over the band.
/// Here an entry reserves half, so a band under it has 300 of its 500 tokens left where a band
/// of the entry has 800 of 1,000.
#[test]
fn the_measure_reads_the_bands_own_mark() {
    let entry = BandTerms {
        bands: (-10, -1),
        reserved_share: 0.5,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let room = limited(hold, TOKENS, 1);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(200)));
    let level = load_limits.hold().entries.level_of(-100);
    assert_eq!(level, 1, "one reserve lies over the band");
    assert_eq!(load_limits.measure(0).room, 800.0);
    assert_eq!(load_limits.measure(level).room, 300.0);
}

/// No worker is offered where no ticket waits, and where no list was asked: there is no
/// measure, and the sized look sizes nothing. Neither is there one where no load limit sizes a
/// request.
#[test]
fn no_worker_offered_and_no_load_limit_that_sizes_are_no_measure() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let unwaited = room(vec![rule], 1);
    assert_eq!(unwaited.load_limits.measure(0), Measure::FULL, "unasked");
    restated(&unwaited);
    assert_eq!(unwaited.load_limits.measure(0), Measure::NONE);
    assert!(unwaited.pick(1, 0, of(400)));
    assert!(
        unwaited.load_limits.fits(of(999), FIRST),
        "nothing is sized"
    );
    // A ticket waits from here: the worker's next restate offers its room.
    unwaited.load_limits.waits(true);
    assert_eq!(unwaited.load_limits.measure(0), Measure::NONE);
    restated(&unwaited);
    assert_eq!(unwaited.load_limits.measure(0).room, 600.0);
    assert!(!unwaited.load_limits.fits(of(999), FIRST));

    let queue = limited(COUNT_ONLY, &[(QUEUED, 4.0)], 1);
    assert_eq!(queue.load_limits.measure(0), Measure::NONE);
    assert!(
        queue.load_limits.fits(of(u32::MAX), FIRST),
        "no load limit sizes"
    );
}

/// The size is set against the worker that offered the most room: here the second of two, with
/// 900 of its 1,000 tokens left where the first has 600. A part over that room does not fit
/// while a smaller one does, and a turn sizes neither.
#[test]
fn a_part_is_sized_against_the_worker_that_offered_the_most_room() {
    let room = limited(COUNT_ONLY, TOKENS, 2);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(400)) && room.pick(2, 1, of(100)));
    restated(&room);
    assert_eq!(load_limits.measure(0).room, 900.0);
    assert!(load_limits.fits(of(900), FIRST), "the worker's whole room");
    assert!(!load_limits.fits(of(901), FIRST), "one token over it");
    assert!(
        load_limits.candidate(of(901)),
        "a look for a turn sizes nothing"
    );
    assert!(load_limits.book(of(901), FIRST), "nor does the turn");
    load_limits.unbook(FIRST);

    // The second worker fills to 300 left. No ticket waits: no restate offers the first.
    load_limits.waits(false);
    assert!(room.pick(3, 1, of(600)));
    restated(&room);
    assert_eq!(load_limits.measure(0).room, 300.0);
    load_limits.waits(true);
    restated(&room);
    assert_eq!(load_limits.measure(0).room, 600.0, "the first worker's");
}

/// A part over a load limit's whole cap fits where the worker stands at or under its reopen
/// mark, here 500 of 1,000, and nowhere over it.
#[test]
fn a_part_over_the_whole_cap_fits_at_the_reopen_mark() {
    let room = limited(COUNT_ONLY, TOKENS, 1);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(500)));
    assert!(load_limits.fits(of(1001), FIRST), "at its reopen mark");
    assert!(
        !load_limits.fits(of(501), FIRST),
        "under the cap, over the room"
    );
    assert!(room.pick(2, 0, of(1)));
    assert!(
        !load_limits.fits(of(1001), FIRST),
        "one token over the mark"
    );
    assert!(load_limits.fits(of(499), FIRST), "what is left");
}

/// Where no worker has room beyond the turns out the measure is full, and no part fits,
/// whatever it asks: the count's gate is closed. One token under the worker's mark it is not,
/// and that token fits. No measure is never full.
#[test]
fn a_closed_gate_is_a_full_measure_that_holds_no_part() {
    let room = limited(COUNT_ONLY, TOKENS, 1);
    let load_limits = &room.load_limits;
    assert!(room.pick(1, 0, of(999)));
    assert!(!load_limits.measure(0).full(), "one token is left");
    assert!(load_limits.fits(of(1), FIRST));

    // The one worker's turn is out: nobody is left for a second.
    assert!(load_limits.book(of(1), FIRST));
    assert_eq!(load_limits.measure(0), Measure::FULL);
    assert!(!load_limits.fits(of(1), FIRST), "behind the turn out");
    load_limits.unbook(FIRST);
    assert!(!load_limits.measure(0).full());

    assert!(room.pick(2, 0, of(1)));
    let full = load_limits.measure(0);
    assert_eq!(full, Measure::FULL, "the worker stands at its mark");
    assert!(full.full());
    assert!(!load_limits.fits(of(1), DECODES), "another pool's");
    assert!(!load_limits.fits(of(1), FIRST), "the smallest part");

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

    assert_eq!(Measure::NONE.left_by(of(800), FIRST), Some(0.0));
}

/// A room of one worker whose one load limit reads `term` by `weight` and holds `capacity` at
/// the most, under `hold`, where a ticket waits.
fn weighted(hold: Hold, term: CostTerm, weight: f64, capacity: f64) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| vec![load_limit(&[(term, weight)], capacity, Some(&tally))];
    let room = room_holding(hold, rules, 1);
    room.load_limits.waits(true);
    restated(&room);
    room
}

/// A part that the measure says cannot fit is one the sized look refuses: the measure spares a
/// look, and never decides against it. Held here at every state of three load limits as picks
/// fill their worker: one that counts tokens, one that counts a tenth a request, whose sums
/// round, and one whose host keeps to half of the worker.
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
        for seed in 1.. {
            let measure = load_limits.measure(0);
            for tokens in (1..=1500).step_by(7) {
                let fits = load_limits.fits(of(tokens), FIRST);
                if measure.left_by(of(tokens), FIRST).is_none() {
                    assert!(!fits, "{tokens} tokens against {measure:?}");
                    spared += 1;
                }
            }
            if measure.full() || !room.pick(seed, 0, of(90)) {
                break;
            }
        }
    }
    assert!(spared > 100, "the measure spared {spared} looks");
}
