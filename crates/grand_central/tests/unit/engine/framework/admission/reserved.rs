//! A band's own mark on a load limit, under entries of `bands` that
//! reserve a share: a worker is overloaded for a band that a reserve lies
//! over at the band's own part of the limit, and has room for it again at
//! that part's reopen mark.

use super::*;
use crate::engine::framework::admission::{booked::Under, BandTerms};

/// Two quarter shares give the three bands limits of 8, 6 and 4.
fn reserving() -> Room {
    let entry = |bands: (i32, i32)| BandTerms {
        bands,
        reserved_share: 0.25,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry((-50, -11)), entry((-10, -1))]),
        ..COUNT_ONLY
    };
    let rules = |_: &mut Admitted| vec![queued_and_sent(8.0)];
    room_holding(hold, rules, 1)
}

/// Whether a request of `band` passes, as the step judges it under entries
/// that reserve: the band's own word of the latch, then the turn's rule
/// for the band's level, with no turn taken.
fn passes(load_limits: &LoadLimits, band: i32) -> bool {
    let level = load_limits.hold().entries.level_of(band);
    let part = Under {
        part: Part::of(&request(band)),
        level,
    };
    load_limits.open_at(level) && load_limits.candidate(part)
}

#[test]
fn a_report_over_the_smallest_reserved_ceiling_keeps_the_lower_band_closed() {
    let entry = BandTerms {
        bands: (-10, -1),
        reserved_share: 1.0_f64.next_down(),
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    let rule = LoadLimitRule {
        reopen: 90,
        terms: Coefficients::of(&[(QUEUED, 1.15e-30), (CostTerm::SentRequests, 1.0)]),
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
    let room = reserving();
    let start = Instant::now();
    // A band of the first entry, one of the second, and one under both.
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
    // Load limits that pass every band are still not open by the first
    // word, which sends a request on to its band's own.
    assert!(!room.load_limits.open(), "entries that reserve");
    assert_eq!(judged(4, 1), [true, true, false], "the lowest mark");
    assert_eq!(judged(6, 2), [true, false, false], "the second entry's");
    assert_eq!(judged(7, 3), [true, false, false], "in the first reserve");
    assert_eq!(judged(8, 4), [false; 3], "the whole limit");
    // Each mark reopens at its half: 4, 3 and 2.
    assert_eq!(judged(5, 5), [false; 3]);
    assert_eq!(judged(4, 6), [true, false, false]);
    assert_eq!(judged(3, 7), [true, true, false]);
    assert_eq!(judged(2, 8), [true; 3]);
}
