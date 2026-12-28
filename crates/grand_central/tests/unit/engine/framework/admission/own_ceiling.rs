use super::*;
use crate::engine::framework::admission::{booked::Under, BandTerms};

fn entry(bands: (i32, i32), limit_percent: u8) -> BandTerms {
    BandTerms {
        bands,
        limit_percent,
        ..BandTerms::default()
    }
}

fn lowered() -> Room {
    let entries = [
        entry((-50, -11), 75),
        entry((-100, -51), 50),
        entry((-10, -1), 100),
    ];
    let hold = Hold {
        entries: BandEntries::of(entries),
        ..COUNT_ONLY
    };
    let rules = |_: &mut Admitted| vec![queued_and_sent(8.0)];
    room_holding(hold, rules, 1)
}

fn passes(load_limits: &LoadLimits, band: i32) -> bool {
    let level = load_limits.hold().entries.level_of(band);
    let part = Under {
        part: Part::of(&request(band)),
        level,
    };
    load_limits.open_at(level) && load_limits.candidate(part)
}

#[test]
fn a_report_over_the_smallest_lowered_ceiling_keeps_the_lower_band_closed() {
    let hold = Hold {
        entries: BandEntries::of([entry((-100, -11), 1)]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        terms: Coefficients::of(&[(QUEUED, 1e-16), (CostTerm::SentRequests, 1.0)]),
        ..queued_and_sent(percent_of(1e-12, 1))
    };
    let room = room_holding(hold, |_| vec![rule], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 2)], start), start);
    let open = || [-5, -100].map(|band| passes(&room.load_limits, band));
    assert_eq!(open(), [true, false]);
    for (second, queued, lower) in [(1, 1, false), (2, 0, true)] {
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
        assert_eq!(open(), [true, lower], "queued {queued}");
    }
}

#[test]
fn a_worker_is_overloaded_and_has_room_again_for_a_band_by_the_bands_own_mark() {
    let room = lowered();
    let start = Instant::now();
    let each = || {
        [-5, -20, -100].map(|band| {
            let open = passes(&room.load_limits, band);
            let verdicts = room.admitted.verdicts(&room.load_limits, Some(band));
            assert_eq!(
                verdicts.overloaded(Role::Single, (room.ids[0], 0)),
                Some(!open)
            );
            open
        })
    };
    let judged = |queued, second| {
        let at = start + Duration::from_secs(second);
        room.admitted
            .reported(&room.loads(&[(0, queued)], at), &room.clock, at);
        each()
    };
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(each(), [true; 3]);
    assert!(!room.load_limits.open(), "an entry states its own ceiling");
    assert_eq!(judged(4, 1), [true, true, false], "the lowest mark");
    assert_eq!(judged(6, 2), [true, false, false], "the second entry's");
    assert_eq!(judged(7, 3), [true, false, false], "over the second's");
    assert_eq!(judged(8, 4), [false; 3], "the whole limit");
    // Each mark reopens at its half: 4, 3 and 2.
    assert_eq!(judged(5, 5), [false; 3]);
    assert_eq!(judged(4, 6), [true, false, false]);
    assert_eq!(judged(3, 7), [true, true, false]);
    assert_eq!(judged(2, 8), [true; 3]);
}

#[test]
fn a_band_reads_its_queues_ceiling_with_no_entry() {
    let entries = BandEntries::NONE.lowering([((-100, -11), 50)]);
    assert!(entries.is_empty());
    assert!(entries.lowers() && entries.banded());
    assert_eq!(entries.level_of(-11), 1);
    assert_eq!(entries.level_of(-10), 0);

    let hold = Hold {
        entries,
        ..COUNT_ONLY
    };
    let room = room_holding(hold, |_| vec![queued_and_sent(10.0)], 1);
    let start = Instant::now();
    room.staffed(&room.loads(&[(0, 5)], start), start);
    assert!(!passes(&room.load_limits, -100), "5 reaches 50% of 10");
    assert!(passes(&room.load_limits, -5), "above queue reads whole 10");
    let low = room.admitted.verdicts(&room.load_limits, Some(-100));
    let high = room.admitted.verdicts(&room.load_limits, Some(-5));
    let whole = room.admitted.verdicts(&room.load_limits, None);
    assert_eq!(low.overloaded(Role::Single, (room.ids[0], 0)), Some(true));
    assert_eq!(high.overloaded(Role::Single, (room.ids[0], 0)), Some(false));
    assert_eq!(
        whole.overloaded(Role::Single, (room.ids[0], 0)),
        Some(false)
    );
}

#[test]
fn the_highest_entry_states_its_own_ceiling_and_no_entry_reads_more_than_one_over_it() {
    let entries = BandEntries::of([
        entry((0, i32::MAX), 75),
        entry((-10, -1), 75),
        entry((-20, -11), 90),
        entry((-30, -21), 50),
    ]);
    assert!(entries.lowers());
    assert_eq!(entries.levels(), 3);
    for band in [i32::MAX, 0, -1, -10, -11, -20] {
        assert_eq!(entries.level_of(band), 1, "band {band}");
    }
    for band in [-21, -30, i32::MIN] {
        assert_eq!(entries.level_of(band), 2, "band {band}");
    }
    for (level, whole) in [(0, 8.0_f64), (1, 6.0), (2, 4.0)] {
        assert_eq!(entries.ceiling_of(level, 8.0).to_bits(), whole.to_bits());
    }
}

#[test]
fn a_percent_that_gives_a_whole_number_of_a_ceiling_holds_that_number() {
    for (percent, ceiling, whole) in [
        (29_u8, 100_u32, 29_u32),
        (57, 100, 57),
        (58, 50, 29),
        (41, 300, 123),
        (5, 100_000, 5_000),
    ] {
        let entries = BandEntries::of([entry((-100, -11), percent)]);
        let read = entries.ceiling_of(1, f64::from(ceiling));
        assert_eq!(
            read.to_bits(),
            f64::from(whole).to_bits(),
            "{percent}% of {ceiling}"
        );
    }
}
