//! A band's own ceiling on a load limit, under entries that state a
//! ceiling of their own (a queue's `limit_percent`): the judge of a band
//! of such an entry, and the crossing and the clearing that each level of
//! bands has by its own ceiling.

use super::*;
use crate::engine::framework::admission::{booked::Under, BandTerms};

/// One entry for `bands`, which reads `limit_percent` of every load limit.
fn entry(bands: (i32, i32), limit_percent: f64) -> BandTerms {
    BandTerms {
        bands,
        limit_percent,
        ..BandTerms::default()
    }
}

/// A room of one worker and one load limit, which sums a queue depth of 8
/// at the most and reopens at half. Its admission lists three entries: the
/// bands from -10 to -1 read the load limit whole, those from -50 to -11
/// three quarters of it, and those from -100 to -51 half. So the first
/// entry's bands read a ceiling of 8, the second's 6, and the third's 4.
fn lowered() -> Room {
    let entries = [
        entry((-50, -11), 75.0),
        entry((-100, -51), 50.0),
        entry((-10, -1), 100.0),
    ];
    let hold = Hold {
        entries: BandEntries::of(entries),
        ..COUNT_ONLY
    };
    let rules = |_: &mut Admitted| vec![load_limit(&[(QUEUED, 1.0)], 8.0, None)];
    room_holding(hold, rules, 1)
}

/// Whether a request of `band` passes, as the step judges it under entries
/// that state a ceiling of their own: the band's own word of the latch,
/// then the booking's rule under the band's own ceiling, with nothing
/// booked.
fn passes(load_limits: &LoadLimits, band: i32) -> bool {
    let level = load_limits.hold().entries.level_of(band);
    let part = Under {
        part: Part::of(&request(band)),
        level,
    };
    load_limits.open_at(level) && load_limits.fits(part, FIRST | DECODES)
}

/// A load limit is crossed for a band where its use reaches the band's own
/// ceiling: the percent of the load limit's that the band's entry states.
/// The bands over an entry pass on into the room over its ceiling. Each
/// level clears at the reopen mark of its own ceiling, so the load limit
/// clears for the highest bands first.
#[test]
fn a_load_limit_is_crossed_and_clears_for_a_band_by_the_bands_own_ceiling() {
    let room = lowered();
    let start = Instant::now();
    // A band of the first entry, one of the second, and one of the third.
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
    assert!(!room.load_limits.open(), "an entry states its own ceiling");
    assert_eq!(judged(4, 1), [true, true, false], "the lowest ceiling");
    assert_eq!(judged(6, 2), [true, false, false], "the second entry's");
    assert_eq!(judged(7, 3), [true, false, false], "over the second's");
    assert_eq!(judged(8, 4), [false; 3], "the whole ceiling");
    // Each ceiling reopens at its half: 4, 3 and 2.
    assert_eq!(judged(5, 5), [false; 3]);
    assert_eq!(judged(4, 6), [true, false, false]);
    assert_eq!(judged(3, 7), [true, true, false]);
    assert_eq!(judged(2, 8), [true; 3]);
}

/// A part over its band's ceiling alone takes no room over that ceiling.
/// The one part that fits a load limit it cannot stay under is a part over
/// the load limit's whole ceiling: it waits for a quiet load limit, under
/// its band's ceiling and at its band's reopen mark. A part between the two
/// ceilings fits nowhere, with it booked and with nothing booked.
#[test]
fn a_part_over_its_bands_ceiling_alone_takes_no_room_over_it() {
    // A load limit of 1000 tokens that reopens at half. One entry, the
    // bands from -100 to -11, reads half of it: 500, and reopens at 250.
    // The bands over the entry read it whole. What was sent ahead, the
    // part's tokens, its band, and whether the part holds.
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
            let hold = Hold {
                entries: BandEntries::of([entry((-100, -11), 50.0)]),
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

/// A percent that gives a whole number of a load limit's ceiling gives
/// exactly that number, with decimal places too: it is read as the decimal
/// number that the spec wrote, in lowest terms. So a part of that many
/// tokens of the entry's band books on an idle load limit, and one token
/// more does not. As floats each of the first three rows reads a hair
/// under its whole number one way: 29 percent of 100 by the percent
/// divided first, the next two by the product first. The last ceiling is
/// no whole number: 3,125 over 10,000 of it reads a hair under 23, and 5
/// over 16 reads 23.
#[test]
fn a_percent_that_gives_a_whole_number_of_a_ceiling_holds_that_number() {
    // The entry's percent, the load limit's tokens, and the band's.
    let rows = [
        (29.0, 100.0, 29),
        (5.1, 100_000.0, 5_100),
        (4.6, 1_500.0, 69),
        (31.25, 73.6, 23),
    ];
    for (percent, ceiling, whole) in rows {
        let entries = BandEntries::of([entry((-100, -11), percent)]);
        let read = entries.ceiling_of(1, ceiling);
        assert_eq!(read.to_bits(), f64::from(whole).to_bits(), "{percent}");
        let books = |tokens| {
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let hold = Hold {
                entries,
                ..COUNT_ONLY
            };
            let terms = [(CostTerm::SentTokens, 1.0)];
            let rule = load_limit(&terms, ceiling, Some(&tally));
            let room = room_holding(hold, |_| vec![rule], 1);
            let start = Instant::now();
            room.staffed(&room.loads(&[(0, 0)], start), start);
            let level = room.load_limits.hold().entries.level_of(-100);
            let part = Under {
                part: Part {
                    tokens,
                    uncached: 0,
                },
                level,
            };
            room.load_limits.book(part, FIRST)
        };
        assert!(books(whole), "{percent} percent of {ceiling}: {whole}");
        assert!(!books(whole + 1), "one token over {whole}");
    }
    // A float that no decimal number of few places gives is taken as it
    // is: a third of 100.
    let third = 100.0 / 3.0;
    let entries = BandEntries::of([entry((-100, -11), third)]);
    let read = entries.ceiling_of(1, 3.0);
    assert_eq!(read.to_bits(), (3.0 * third / 100.0).to_bits());
}

/// Every percent of one decimal place, from 0.1 to 100, gives each whole
/// number that it makes of a ceiling from 1 to 2,000 exactly: 17,000
/// pairs. The float's own product gives 268 of them a hair off.
#[test]
fn every_percent_of_one_decimal_place_holds_its_whole_numbers() {
    let mut pairs = 0;
    for tenths in 1..=1000_u32 {
        let percent = f64::from(tenths) / 10.0;
        let entries = BandEntries::of([entry((-100, -11), percent)]);
        for ceiling in 1..=2000_u32 {
            let thousandths = ceiling * tenths;
            if !thousandths.is_multiple_of(1000) {
                continue;
            }
            pairs += 1;
            let whole = f64::from(thousandths / 1000);
            let read = entries.ceiling_of(1, f64::from(ceiling));
            assert_eq!(read.to_bits(), whole.to_bits(), "{percent} of {ceiling}");
        }
    }
    assert_eq!(pairs, 17_000);
}

/// A ceiling too large to multiply by a percent is divided first: the
/// band's ceiling stays finite, and the host's share still bounds what it
/// books. The entry reads half of the load limit, one over two. Of 1e307
/// tokens the host's share of that half is 27.5 tokens: 28 parts of one
/// token book, the last beside 27 others, and no more. Of 5e293 tokens
/// the host's share of the half is one token: two parts book, the second
/// beside one other, and the third does not. Fifty times that ceiling
/// over a hundred would read a hair under the half, and hold the second.
/// An infinite ceiling would hold nobody.
#[test]
fn a_ceiling_too_large_to_multiply_still_holds_the_hosts_share() {
    let entries = BandEntries::of([entry((-100, -11), 50.0)]);
    assert_eq!(entries.ceiling_of(1, 1e307).to_bits(), 5e306_f64.to_bits());
    let half = entries.ceiling_of(1, 5e293);
    assert_eq!(half.to_bits(), 2.5e293_f64.to_bits());
    // The load limit's tokens, the host's share, and the parts that book.
    for (ceiling, share, books) in [(1e307, 5.5e-306, 28), (5e293, 4e-294, 2)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            enforce: true,
            share,
            entries,
            ..COUNT_ONLY
        };
        let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], ceiling, Some(&tally));
        let room = room_holding(hold, |_| vec![rule], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let level = room.load_limits.hold().entries.level_of(-100);
        let part = Under {
            part: Part {
                tokens: 1,
                uncached: 0,
            },
            level,
        };
        let booked = (0..40).filter(|_| room.load_limits.book(part, FIRST));
        assert_eq!(booked.count(), books, "{ceiling} tokens, share {share}");
    }
}

/// The highest entry may state a ceiling of its own too: its bands then
/// read that percent, the entries under it no more, and no band reads the
/// load limit whole. An entry that states more than one over it reads that
/// one's ceiling.
#[test]
fn the_highest_entry_states_its_own_ceiling_and_no_entry_reads_more_than_one_over_it() {
    let entries = BandEntries::of([
        entry((0, i32::MAX), 75.0),
        entry((-10, -1), 75.0),
        entry((-20, -11), 90.0),
        entry((-30, -21), 50.0),
    ]);
    assert!(entries.lowers());
    assert_eq!(entries.levels(), 3, "the whole, three quarters and half");
    for band in [i32::MAX, 0, -1, -10, -11, -20] {
        assert_eq!(entries.level_of(band), 1, "band {band}");
    }
    for band in [-21, -30, i32::MIN] {
        assert_eq!(entries.level_of(band), 2, "band {band}");
    }
    assert_eq!(entries.ceiling_of(0, 8.0).to_bits(), 8.0_f64.to_bits());
    assert_eq!(entries.ceiling_of(1, 8.0).to_bits(), 6.0_f64.to_bits());
    assert_eq!(entries.ceiling_of(2, 8.0).to_bits(), 4.0_f64.to_bits());
    // The log names a level by the highest band of the entry that starts
    // it, and the highest level by none.
    assert_eq!(entries.top_of(0), None);
    assert_eq!(entries.top_of(1), Some(i32::MAX));
    assert_eq!(entries.top_of(2), Some(-21));
}
