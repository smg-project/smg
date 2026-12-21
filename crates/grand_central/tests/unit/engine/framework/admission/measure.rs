use super::*;
use crate::{
    document::spec::QueueOrder,
    engine::framework::admission::{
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
    };
    let tokens = Measure {
        room: 600.0,
        whole: 1000.0,
        request: 0.0,
        token: 1.0,
        uncached: 0.0,
        pool: FIRST,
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
fn sizing_index_tracks_max_room_and_fits_across_512_workers() {
    for workers in [8_usize, 64, 512] {
        let room = limited(COUNT_ONLY, TOKENS, workers);
        let load_limits = &room.load_limits;
        let mut seed = 1_u64;
        for w in 0..workers {
            let used = 500 + u32::try_from(w % 400).unwrap_or(0);
            assert!(room.pick(seed, w, of(used)));
            seed += 1;
        }
        assert_eq!(load_limits.measure(0).room, 500.0, "w={workers}");
        assert!(load_limits.fits(of(500), FIRST), "w={workers}");
        assert!(!load_limits.fits(of(501), FIRST), "w={workers}");

        // Fill every worker that currently has 500 room down to 100 room.
        let mut filled = Vec::new();
        for w in (0..workers).step_by(400) {
            assert!(room.pick(seed, w, of(400)));
            filled.push(seed);
            seed += 1;
        }
        assert_eq!(load_limits.measure(0).room, 499.0, "w={workers}");
        assert!(!load_limits.fits(of(500), FIRST), "w={workers}");
        assert!(load_limits.fits(of(499), FIRST), "w={workers}");

        // Unbook one of the 500-room workers and verify max room returns immediately.
        room.admitted.unbook(Key::Seed(filled[0]), FIRST);
        assert_eq!(load_limits.measure(0).room, 500.0, "w={workers}");
        assert!(load_limits.fits(of(500), FIRST), "w={workers}");
    }
}

#[test]
fn sizing_index_handles_multi_rule_split_and_oversized_across_64_workers() {
    let limits = &[
        (CostTerm::SentRequests, 3.5),
        (CostTerm::SentTokens, 1000.0),
    ];
    let room = limited(COUNT_ONLY, limits, 64);
    let mut seed = 1_u64;
    for w in 0..62 {
        for _ in 0..3 {
            assert!(room.pick(seed, w, of(1)));
            seed += 1;
        }
    }
    assert!(room.pick(seed, 62, of(700)));
    seed += 1;
    assert!(room.pick(seed, 63, of(600)));
    seed += 1;

    assert!(room.load_limits.fits(of(400), FIRST));
    assert!(!room.load_limits.fits(of(401), FIRST));
    assert!(room.pick(seed, 63, of(100)));
    assert!(!room.load_limits.fits(of(301), FIRST));
    assert!(room.load_limits.fits(of(300), FIRST));
}

#[test]
fn sizing_index_tracks_band_reserves_across_levels() {
    let entry = BandTerms {
        bands: (-10, -1),
        reserved_share: 0.4,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let room = limited(hold, TOKENS, 64);
    let load_limits = &room.load_limits;
    let level = load_limits.hold().entries.level_of(-100);
    assert_eq!(level, 1);

    let mut seed = 1_u64;
    for w in 0..63 {
        assert!(room.pick(seed, w, of(700)));
        seed += 1;
    }
    assert!(room.pick(seed, 63, of(250)));
    assert_eq!(load_limits.measure(0).room, 750.0);
    assert_eq!(load_limits.measure(level).room, 350.0);
    assert!(load_limits.fits(
        Under {
            part: of(350),
            level
        },
        FIRST
    ));
    assert!(!load_limits.fits(
        Under {
            part: of(351),
            level
        },
        FIRST
    ));

    // Push worker 63 across level 1 (600) while staying under level 0 (1000).
    assert!(room.pick(seed + 1, 63, of(400)));
    assert_eq!(load_limits.measure(0).room, 350.0);
    assert_eq!(load_limits.measure(level), Measure::FULL);
    room.admitted.unbook(Key::Seed(seed + 1), FIRST);
    assert_eq!(load_limits.measure(level).room, 350.0);
}

#[test]
fn sizing_index_updates_on_send_ended_without_waiters() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_rule = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![load_limit(
                &[(CostTerm::SentTokens, 1.0)],
                1000.0,
                Some(&tally_rule),
            )]
        },
        2,
    );
    restated(&room);
    assert!(!room.load_limits.has_waiters());

    let start = Instant::now();
    let lease = Lease {
        issued_micros: room.clock.micros(start),
        tokens: 400,
        ..Lease::default()
    };
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    assert!(room.pick(1, 0, of(400)));
    tally.dispatched(&lease, &target, Side::Single, 0, || true);
    room.admitted
        .sent_booked(Key::Seed(1), FIRST, (room.ids[0], 0), (of(400), None));
    assert!(room.pick(2, 1, of(600)));
    assert_eq!(room.load_limits.measure(0).room, 600.0);

    // End the 400-token send while no waiters exist: sizing index must reflect freed room.
    tally.send_ended(0, (room.ids[0], 0), &lease, Side::Single, 0);
    room.admitted.ended_on((room.ids[0], 0));
    assert_eq!(room.load_limits.measure(0).room, 1000.0);
    assert!(room.load_limits.fits(of(1000), FIRST));
}

#[test]
fn sizing_index_concurrent_picks_releases_restates_and_fits() {
    let room = Arc::new(limited(COUNT_ONLY, TOKENS, 64));
    thread::scope(|scope| {
        for tid in 0..4_u64 {
            let room = Arc::clone(&room);
            scope.spawn(move || {
                for step in 0..200_u64 {
                    let seed = tid * 1000 + step + 1;
                    let worker = usize::try_from((tid * 13 + step) % 64).unwrap_or(0);
                    if room.pick(seed, worker, of(150)) {
                        let _ = room.load_limits.fits(of(500), FIRST);
                        let _ = room.load_limits.measure(0);
                        room.admitted.unbook(Key::Seed(seed), FIRST);
                    }
                    if step % 25 == 0 {
                        let now = Instant::now();
                        room.admitted.swept(&room.clock, now);
                    }
                }
            });
        }
    });
    assert_eq!(room.load_limits.measure(0).room, 1000.0);
    assert!(room.load_limits.fits(of(1000), FIRST));
}

#[test]
fn sizing_index_clears_double_count_after_equal_size_went() {
    let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let tally_rule = Arc::clone(&tally);
    let room = room_holding(
        sizing(COUNT_ONLY),
        move |_| {
            vec![load_limit(
                &[(CostTerm::SentTokens, 1.0)],
                1000.0,
                Some(&tally_rule),
            )]
        },
        1,
    );
    room.load_limits.waits(true);
    restated(&room);

    let start = Instant::now();
    let target = Target {
        id: room.ids[0],
        ..Target::default()
    };
    let l1 = Lease {
        issued_micros: room.clock.micros(start),
        tokens: 100,
        ..Lease::default()
    };
    assert!(room.pick(1, 0, of(100)));
    tally.dispatched(&l1, &target, Side::Single, 0, || true);
    room.admitted
        .sent_booked(Key::Seed(1), FIRST, (room.ids[0], 0), (of(100), None));
    assert_eq!(room.load_limits.measure(0).room, 900.0);

    let l2 = Lease {
        issued_micros: room.clock.micros(start),
        tokens: 400,
        ..Lease::default()
    };
    assert!(room.pick(2, 0, of(400)));
    tally.dispatched(&l2, &target, Side::Single, 0, || true);
    assert_eq!(room.load_limits.measure(0).room, 100.0);

    room.admitted
        .sent_booked(Key::Seed(2), FIRST, (room.ids[0], 0), (of(400), None));
    assert_eq!(room.load_limits.measure(0).room, 500.0);
}
