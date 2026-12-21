use std::{cell::Cell, rc::Rc, sync::atomic::Ordering::SeqCst, time::Duration};

use super::*;
use crate::{
    document::spec::QueueOrder,
    engine::framework::admission::{
        at_the_in_flight_read,
        booked::{Measure, Under},
        BandTerms,
    },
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

fn of(tokens: u32) -> Part {
    Part {
        tokens,
        uncached: 0,
        output: 0,
    }
}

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
        ..Measure::NONE
    };
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
        ..Measure::NONE
    };
    assert_eq!(load_limits.measure(0), requests);

    // 9 of 10 requests are left, and 600 of 1,000 tokens.
    assert!(room.pick(1, 0, of(400)));
    assert_eq!(load_limits.measure(0), tokens);
    assert!(load_limits.fits(of(600), FIRST), "a look judges");
    assert_eq!(load_limits.measure(0), tokens, "and no look wrote");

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
        bands: (-100, -11),
        limit_percent: 50,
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
    assert_eq!(level, 1, "one lowered ceiling at the band");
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

#[test]
fn a_part_leaves_the_measures_room_less_what_it_adds_there() {
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
        ..Measure::NONE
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

    let both = Measure {
        room: 100.0,
        request: 2.0,
        token: 0.5,
        ..tokens
    };
    assert_eq!(both.left_by(of(100), FIRST), Some(48.0));

    let left = Measure {
        room: 1000.0,
        token: 0.0,
        uncached: 1.0,
        ..tokens
    };
    let stated = Part {
        tokens: 800,
        uncached: 300,
        output: 0,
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

    let lifted = Measure {
        room: 2000.0,
        ..tokens
    };
    assert_eq!(lifted.left_by(of(900), FIRST), Some(1100.0));
    assert_eq!(lifted.left_by(of(1100), FIRST), Some(0.0), "in the room");
    assert_eq!(lifted.left_by(of(2100), FIRST), Some(0.0), "over it");

    assert_eq!(Measure::NONE.left_by(of(800), FIRST), Some(0.0));
}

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

#[test]
fn fits_rejects_dispatched_sends_drained_mid_restate_and_requests_rejudge() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let room = room_holding(sizing(COUNT_ONLY), |_| vec![rule], 1);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 900, sent);

    assert!(!room.load_limits.fits(of(500), FIRST));
    assert!(!room.load_limits.fits(of(1001), FIRST));
    assert!(room.load_limits.fits(of(100), FIRST));

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker counted by load limit");
    let seen = Rc::new(Cell::new(None));
    let (captured, limits, member_in) = (
        Rc::clone(&seen),
        Arc::clone(&room.load_limits),
        Arc::clone(&member),
    );
    look::at_the_look(move || {
        captured.set(Some((
            limits.fits(of(500), FIRST),
            limits.fits(of(1001), FIRST),
            limits.fits(of(100), FIRST),
            member_in.load.rejudge.load(SeqCst),
        )));
    });
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let woke = room.admitted.restated_of_added(&target, &room.clock, sent);

    let (mid_500, mid_over, mid_100, mid_rejudge) = seen.get().expect("look hook ran");
    assert!(
        !mid_500,
        "500 tokens must not fit behind 900 dispatched mid-restate"
    );
    assert!(
        !mid_over,
        "oversized ticket must not fit above reopen mark mid-restate"
    );
    assert!(
        !mid_100,
        "odd restate turn must defer sized fit until post-restate"
    );
    assert!(
        mid_rejudge,
        "odd-turn rejection must request post-restate rejudge"
    );
    assert!(
        woke,
        "rejudge must wake waiting sized tickets after restate"
    );
    assert!(
        !member.load.rejudge.load(SeqCst),
        "restate consumed rejudge"
    );
    assert!(!room.load_limits.fits(of(500), FIRST));
    assert!(!room.load_limits.fits(of(1001), FIRST));
    assert!(room.load_limits.fits(of(100), FIRST));
}

#[test]
fn fits_preserves_limit_percent_and_reopen_hysteresis_across_restate() {
    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 60,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let room = room_holding(hold, |_| vec![rule], 1);
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let level = room.load_limits.hold().entries.level_of(-100);
    assert_eq!(level, 1);

    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 400, sent);
    let mid = Rc::new(Cell::new(None));
    let (captured, limits) = (Rc::clone(&mid), Arc::clone(&room.load_limits));
    look::at_the_look(move || {
        captured.set(Some((
            limits.fits(
                Under {
                    part: of(250),
                    level,
                },
                FIRST,
            ),
            limits.fits(
                Under {
                    part: of(200),
                    level,
                },
                FIRST,
            ),
        )));
    });
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.admitted.restated_of_added(&target, &room.clock, sent));
    assert_eq!(mid.get(), Some((false, false)));
    assert!(!room.load_limits.fits(
        Under {
            part: of(250),
            level
        },
        FIRST
    ));
    assert!(room.load_limits.fits(
        Under {
            part: of(200),
            level
        },
        FIRST
    ));

    // Cross level-1 ceiling (600) with a pick, then release back to 400 (above level-1 reopen 300).
    assert!(room.pick(1, 0, of(200)));
    room.admitted.unbook(Key::Seed(1), FIRST);
    assert!(
        !room.load_limits.fits(Under { part: of(1), level }, FIRST),
        "level-1 hysteresis keeps band closed at 400 above reopen mark 300"
    );
    assert!(room.load_limits.fits(of(600), FIRST));
    assert!(!room.load_limits.fits(of(601), FIRST));

    // Oversized ticket at top-level reopen mark (500) still fits once restate finishes.
    room.send(&tally, 0, 100, sent);
    let over_mid = Rc::new(Cell::new(None));
    let (captured, limits) = (Rc::clone(&over_mid), Arc::clone(&room.load_limits));
    look::at_the_look(move || {
        captured.set(Some(limits.fits(of(1001), FIRST)));
    });
    assert!(room.admitted.restated_of_added(&target, &room.clock, sent));
    assert_eq!(over_mid.get(), Some(false));
    assert!(room.load_limits.fits(of(1001), FIRST));
}

#[test]
fn fits_retries_when_restate_starts_mid_read() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let in_flight = load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None);
    let tokens = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally))
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(
        sizing(COUNT_ONLY),
        |_| vec![in_flight, tokens],
        1,
    )));
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);
    room.send(&tally, 0, 900, sent);

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker counted by load limit");

    // Restate enters an odd turn and drains sent tokens while `takes` is mid-read.
    let member_odd = Arc::clone(&member);
    at_the_in_flight_read(move || {
        member_odd.load.restating.fetch_add(1, SeqCst);
        member_odd.load.on.less(member_odd.load.sent.take());
    });
    assert!(
        !room.load_limits.fits(of(500), FIRST),
        "mid-read restate must not admit 500 behind 900 drained tokens"
    );
    assert!(
        member.load.rejudge.load(SeqCst),
        "mid-read odd turn must request post-restate rejudge"
    );
    member.load.restating.fetch_add(1, SeqCst);
    member.load.rejudge.store(false, SeqCst);

    // Restate runs to completion mid-read: `fits` retries on the fresh even turn.
    at_the_in_flight_read(move || {
        room.admitted.swept(&room.clock, sent);
    });
    assert!(
        room.load_limits.fits(of(100), FIRST),
        "completed mid-read restate retries and admits valid 100-token ticket"
    );
    at_the_in_flight_read(move || {
        room.admitted.swept(&room.clock, sent);
    });
    assert!(!room.load_limits.fits(of(500), FIRST));
}

#[test]
fn fits_retries_when_completed_restate_updates_earlier_rule() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tokens = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
    let in_flight = LoadLimitRule {
        index: 1,
        ..load_limit(&[(CostTerm::InFlight, 1.0)], 10.0, None)
    };
    let room: &'static Room = Box::leak(Box::new(room_holding(
        sizing(COUNT_ONLY),
        |_| vec![tokens, in_flight],
        1,
    )));
    let start = Instant::now();
    room.load_limits.waits(true);
    room.staffed(&room.loads(&[(0, 0)], start), start);
    let sent = start + Duration::from_secs(1);

    let member = room
        .admitted
        .member_of(&room.load_limits, 0, (room.ids[0], 0))
        .expect("worker counted by load limit");
    let before = member.load.restating.load(SeqCst);

    at_the_in_flight_read(move || {
        room.send(&tally, 0, 900, sent);
        room.admitted.swept(&room.clock, sent);
    });
    assert!(
        !room.load_limits.fits(of(500), FIRST),
        "completed mid-read restate must retry instead of accepting stale SentTokens pass"
    );
    assert_eq!(member.load.restating.load(SeqCst), before + 2);
    assert!(room.load_limits.fits(of(100), FIRST));
}
