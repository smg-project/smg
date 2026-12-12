//! A band's own ceiling on a load limit, under entries of `bands` that
//! reserve a share: the judge of a band that a reserve lies over, and the
//! crossing and the clearing that each level of bands has by its own
//! ceiling.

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
/// that reserve: the band's own word of the latch, then the booking's rule
/// under the band's own ceiling, with nothing booked.
fn passes(load_limits: &LoadLimits, band: i32) -> bool {
    let level = load_limits.hold().entries.level_of(band);
    let part = Under {
        part: Part::of(&request(band)),
        level,
    };
    load_limits.open_at(level) && load_limits.fits(part, FIRST | DECODES)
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
        ..load_limit(&[(QUEUED, 1.15e-30)], percent_of(1e-12, 1), None)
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

/// A load limit is crossed for a band where its use reaches the band's own
/// ceiling: the load limit's, less the reserves of the entries over the
/// band. The bands over a reserve pass on into it. Each level clears at the
/// reopen mark of its own ceiling, so the load limit clears for the highest
/// bands first.
#[test]
fn a_load_limit_is_crossed_and_clears_for_a_band_by_the_bands_own_ceiling() {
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
    assert_eq!(judged(4, 1), [true, true, false], "the lowest ceiling");
    assert_eq!(judged(6, 2), [true, false, false], "the second entry's");
    assert_eq!(judged(7, 3), [true, false, false], "in the first reserve");
    assert_eq!(judged(8, 4), [false; 3], "the whole ceiling");
    // Each ceiling reopens at its half: 4, 3 and 2.
    assert_eq!(judged(5, 5), [false; 3]);
    assert_eq!(judged(4, 6), [true, false, false]);
    assert_eq!(judged(3, 7), [true, true, false]);
    assert_eq!(judged(2, 8), [true; 3]);
}

/// A part over its band's ceiling alone takes no reserved room. The one
/// part that fits a load limit it cannot stay under is a part over the load
/// limit's whole ceiling: it waits for a quiet load limit, under its band's
/// ceiling and at its band's reopen mark. A part between the two ceilings
/// fits nowhere, with it booked and with nothing booked.
#[test]
fn a_part_over_its_bands_ceiling_alone_takes_no_reserved_room() {
    // A load limit of 1000 tokens that reopens at half. One entry, the
    // bands from -10 to -1, reserves half of it: the bands under the entry
    // read 500 and reopen at 250. What was sent ahead, the part's tokens,
    // its band, and whether the part holds.
    let table = [
        (0, 500, -100, true),
        (0, 501, -100, false),
        (0, 600, -100, false),
        (0, 1000, -100, false),
        (0, 1001, -100, true),
        (250, 5000, -100, true),
        (251, 5000, -100, false),
        (0, 600, -5, true),
        (0, 1000, -5, true),
    ];
    for (sent, tokens, band, holds) in table {
        let judged = |booking: bool| {
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let entry = BandTerms {
                bands: (-10, -1),
                reserved_share: 0.5,
                ..BandTerms::default()
            };
            let hold = Hold {
                entries: BandEntries::of([entry]),
                ..COUNT_ONLY
            };
            let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
            let room = room_holding(hold, |_| vec![rule], 1);
            let start = Instant::now();
            room.staffed(&room.loads(&[(0, 0)], start), start);
            if sent != 0 {
                room.send(&tally, 0, sent, start);
            }
            let whole = Part {
                tokens,
                uncached: 0,
            };
            let level = room.load_limits.hold().entries.level_of(band);
            let part = Under { part: whole, level };
            if booking {
                let booked = room.load_limits.book(part, FIRST);
                if booked {
                    room.load_limits.unbook(whole, FIRST);
                }
                booked
            } else {
                room.load_limits.fits(part, FIRST)
            }
        };
        let asked = format!("{sent} sent, {tokens} asked in the band {band}");
        assert_eq!(judged(true), holds, "booked: {asked}");
        assert_eq!(judged(false), holds, "nothing booked: {asked}");
    }
}
