//! A band's own mark on a load limit, under entries of `bands` that
//! reserve a share: a worker is overloaded for a band that a reserve lies
//! over at the band's own part of the limit, and has room for it again at
//! that part's reopen mark.

use super::*;
use crate::engine::framework::admission::{booked::Under, BandTerms};

/// A room of one worker and one load limit, which sums a queue depth of 8
/// at the most and reopens at half. Its admission lists two entries that
/// reserve a quarter of the load limit each: the bands from -10 to -1, and
/// those from -50 to -11. So the first entry's bands read a ceiling of 8,
/// the second's 6, and the bands under both 4.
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
    let rules = |_: &mut Admitted| vec![load_limit(&[(QUEUED, 1.0)], 8.0, None)];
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

/// A worker is overloaded for a band where its load reaches the band's own
/// mark: the limit, less the reserves of the entries over the band. The
/// bands over a reserve pass on into it. Each level has room again at the
/// reopen mark of its own mark, so the worker has room for the highest
/// bands first.
#[test]
fn a_worker_is_overloaded_and_has_room_again_for_a_band_by_the_bands_own_mark() {
    let room = reserving();
    let start = Instant::now();
    // A band of the first entry, one of the second, and one under both.
    let each = || [-5, -20, -100].map(|band| passes(&room.load_limits, band));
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
