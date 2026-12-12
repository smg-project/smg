//! The measure of a turn of a band that says `best-fit`, and the sized look of `first-fit` and
//! `best-fit`: a candidate must fit one worker in each pool.

use super::*;
use crate::{
    document::spec::QueueOrder,
    engine::framework::admission::{booked::Measure, BandTerms},
};

pub(super) fn sizing(hold: Hold) -> Hold {
    if !hold.entries.is_empty() {
        return hold;
    }
    let entry = BandTerms {
        bands: (i32::MIN, -1),
        queue_order: QueueOrder::BestFit,
        ..BandTerms::default()
    };
    Hold {
        entries: BandEntries::of([entry]),
        ..hold
    }
}

/// A part of `tokens` tokens that states no tokens left to prefill.
fn of(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
    }
}

/// A room of `workers` workers under `hold`, with the load limits of `limits` in their order:
/// each a metric and what a worker holds of it at the most. Each report states a queue of three.
fn limited(hold: Hold, limits: &'static [(CostTerm, f64)], workers: usize) -> Room {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rules = move |_: &mut Admitted| {
        let rule = |&(term, capacity): &(CostTerm, f64)| {
            let sent = (!term.reads_load()).then_some(&tally);
            load_limit(&[(term, 1.0)], capacity, sent)
        };
        limits.iter().map(rule).collect()
    };
    let room = room_holding(sizing(hold), rules, workers);
    room.load_limits.waits(true);
    restated(&room);
    room
}

/// Restate each worker with three queued requests.
fn restated(room: &Room) {
    let now = Instant::now();
    let queues: Vec<_> = (0..room.workers.len()).map(|worker| (worker, 3)).collect();
    room.staffed(&room.loads(&queues, now), now);
}

const TOKENS: &[(CostTerm, f64)] = &[(CostTerm::SentTokens, 1000.0)];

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

#[test]
fn the_measure_reads_the_bands_own_mark() {
    let entry = BandTerms {
        bands: (-10, -1),
        reserved_share: 0.5,
        queue_order: QueueOrder::FirstFit,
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

#[test]
fn the_first_sized_look_uses_the_workers_current_room() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let unwaited = room_holding(sizing(COUNT_ONLY), |_| vec![rule], 1);
    assert_eq!(unwaited.load_limits.measure(0), Measure::FULL, "unasked");
    restated(&unwaited);
    assert!(unwaited.pick(1, 0, of(400)));
    unwaited.load_limits.waits(true);
    assert_eq!(unwaited.load_limits.measure(0).room, 600.0);
    assert!(!unwaited.load_limits.fits(of(999), FIRST));

    let queue = limited(COUNT_ONLY, &[(QUEUED, 4.0)], 1);
    assert_eq!(queue.load_limits.measure(0), Measure::NONE);
    assert!(
        queue.load_limits.fits(of(u32::MAX), FIRST),
        "no load limit sizes"
    );
}

#[test]
fn a_sized_look_follows_the_worker_with_room_between_reports() {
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

    assert!(room.pick(3, 1, of(600)));
    assert_eq!(load_limits.measure(0).room, 600.0, "the first worker's");
    assert!(load_limits.fits(of(500), FIRST));
    assert!(room.pick(4, 0, of(600)));
    assert_eq!(load_limits.measure(0).room, 300.0);
    assert!(!load_limits.fits(of(301), FIRST));
    assert!(load_limits.fits(of(300), FIRST));
}

#[test]
fn one_worker_must_fit_the_ticket_under_all_its_limits() {
    let limits = &[
        (CostTerm::SentRequests, 3.5),
        (CostTerm::SentTokens, 1000.0),
    ];
    let room = limited(COUNT_ONLY, limits, 2);
    for seed in 1..=3 {
        assert!(room.pick(seed, 0, of(1)));
    }
    assert!(room.pick(4, 1, of(700)));
    assert!(room.load_limits.fits(of(300), FIRST));
    assert!(
        !room.load_limits.fits(of(301), FIRST),
        "the first lacks a request, the second a token"
    );
}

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
    let room = room_holding(sizing(hold), rules, 1);
    room.load_limits.waits(true);
    restated(&room);
    room
}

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
