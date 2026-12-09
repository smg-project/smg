//! A band's own ceiling on a load limit, under entries that state a
//! ceiling of their own (a queue's `limit_percent`): the judge of a band
//! of such an entry, and the crossing and the clearing that each level of
//! bands has by its own ceiling.

use super::*;
use crate::engine::framework::admission::{booked::Under, BandTerms};

/// One entry for `bands`, which reads `limit_percent` of every load limit.
fn entry(bands: (i32, i32), limit_percent: u8) -> BandTerms {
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
        entry((-50, -11), 75),
        entry((-100, -51), 50),
        entry((-10, -1), 100),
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

/// Whether the ceiling of a band of `level` on a load limit of `ceiling`
/// is `whole`, by the plain compares of the number itself: that many
/// stands at or under it and one more does not, and that many stands at
/// or over it and one less does not. The booking and the crossing read
/// the one ceiling from those opposite sides, each with its slack
/// ([`crate::engine::framework::admission::fits`]): the number that they
/// read is exact here.
fn turns_at(entries: &BandEntries, level: usize, ceiling: f64, whole: u32) -> bool {
    let read = entries.ceiling_of(level, ceiling);
    let holds = |part: f64| part <= read;
    let crossed = |used: f64| used >= read;
    let at = f64::from(whole);
    holds(at) && !holds(at + 1.0) && crossed(at) && !crossed(at - 1.0)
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
                entries: BandEntries::of([entry((-100, -11), 50)]),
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

/// A whole percent that makes a whole number of a load limit's ceiling
/// gives exactly that number: the ceiling is multiplied by the percent
/// ahead of the division. So a part of that many tokens of the entry's
/// band books on an idle load limit, and one token more does not. The
/// percent divided first reads each of the first four rows a hair under
/// its whole number.
#[test]
fn a_percent_that_gives_a_whole_number_of_a_ceiling_holds_that_number() {
    // The entry's percent, the load limit's tokens, and the band's.
    let rows = [
        (29, 100, 29),
        (57, 100, 57),
        (58, 50, 29),
        (41, 300, 123),
        (5, 100_000, 5_000),
    ];
    for (percent, ceiling, whole) in rows {
        let entries = BandEntries::of([entry((-100, -11), percent)]);
        let books = |tokens| {
            let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
            let hold = Hold {
                entries,
                ..COUNT_ONLY
            };
            let terms = [(CostTerm::SentTokens, 1.0)];
            let rule = load_limit(&terms, f64::from(ceiling), Some(&tally));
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
}

/// Every whole percent turns at each whole number that it makes of a
/// ceiling ([`turns_at`]): 104,000 pairs with the whole ceilings from 1 to
/// 20,000, and 12,000 with the ceilings of one decimal place from 0.1 to
/// 2,000. A ceiling that is no exact float makes no whole number with a
/// whole percent, so each ceiling of the 12,000 is a whole number or ends
/// on a half.
#[test]
fn every_whole_percent_holds_its_whole_numbers() {
    let (mut wholes, mut tenths) = (0, 0);
    for percent in 1..=100_u8 {
        let entries = BandEntries::of([entry((-100, -11), percent)]);
        for ceiling in 1..=20_000_u32 {
            let hundredths = ceiling * u32::from(percent);
            if hundredths.is_multiple_of(100) {
                wholes += 1;
                let turns = turns_at(&entries, 1, f64::from(ceiling), hundredths / 100);
                assert!(turns, "{percent} of {ceiling}");
            }
            // The same number as tenths: a ceiling of one decimal place.
            if hundredths.is_multiple_of(1000) {
                tenths += 1;
                assert!(ceiling.is_multiple_of(5), "{ceiling} tenths");
                let ceiling = f64::from(ceiling) / 10.0;
                let turns = turns_at(&entries, 1, ceiling, hundredths / 1000);
                assert!(turns, "{percent} of {ceiling}");
            }
        }
    }
    assert_eq!((wholes, tenths), (104_000, 12_000));
}

/// A queue's own ceiling is a level by band and asks no entry. Under a
/// hold with no entry, the bands at or under the queue's highest read its
/// percent: a part at that ceiling books, and one over it does not. A
/// band over the queue reads the load limit whole.
#[test]
fn a_band_reads_its_queues_ceiling_with_no_entry() {
    let entries = BandEntries::NONE.lowering([((-100, -11), 50)]);
    assert!(entries.is_empty(), "no entry");
    assert!(
        entries.lowers() && entries.banded(),
        "one level under the whole"
    );
    assert_eq!(entries.level_of(-11), 1);
    assert_eq!(entries.level_of(-10), 0);
    assert_eq!(entries.top_of(1), Some(-11));
    // The part's tokens of a load limit of 1,000, its band, and whether
    // it books.
    for (tokens, band, holds) in [(500, -100, true), (501, -100, false), (1000, -5, true)] {
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            entries,
            ..COUNT_ONLY
        };
        let rule = load_limit(&[(CostTerm::SentTokens, 1.0)], 1000.0, Some(&tally));
        let room = room_holding(hold, |_| vec![rule], 1);
        let start = Instant::now();
        room.staffed(&room.loads(&[(0, 0)], start), start);
        let level = room.load_limits.hold().entries.level_of(band);
        let part = Under {
            part: Part {
                tokens,
                uncached: 0,
            },
            level,
        };
        let booked = room.load_limits.book(part, FIRST);
        assert_eq!(booked, holds, "{tokens} tokens in the band {band}");
    }
}

/// A ceiling whose product with its band's percent passes two to the 53rd
/// is divided first, by the percent in lowest terms: the band's ceiling
/// stays finite, half of it is exactly half, and the host's share still
/// bounds what it books. The entry reads half of the load limit. Of 1e307
/// tokens the host's share of that half is 27.5 tokens: 28 parts of one
/// token book, the last beside 27 others, and no more. Of 5e293 tokens the
/// host's share of the half is one token: two parts book, the second
/// beside one other, and the third does not. The product first would read
/// the one half infinite and the other a hair under itself, which holds
/// the second part.
#[test]
fn a_ceiling_too_large_to_multiply_still_holds_the_hosts_share() {
    let entries = BandEntries::of([entry((-100, -11), 50)]);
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

/// A ceiling with a fraction is right to one step of a double, and a use
/// within the slack of a bound is at it. 70 percent of a load limit of 1.3
/// is 0.91. Where the load limit counts each sent request as 0.91, the
/// band's first request books on an idle load limit, at its ceiling, and
/// the second does not. Where each counts as 0.92, none books: a part over
/// its band's ceiling takes no room over it. 45 percent of a load limit of
/// 0.7 reads a step under 0.315, and a request that counts as 0.315 books
/// there all the same.
#[test]
fn a_whole_percent_of_a_ceiling_with_a_fraction_holds_what_fits_under_it() {
    // The load limit, the entry's percent, what one sent request counts
    // as, and how many of two requests book.
    let rows = [(1.3, 70, 0.91, 1), (1.3, 70, 0.92, 0), (0.7, 45, 0.315, 1)];
    for (limit, percent, weight, books) in rows {
        let entries = BandEntries::of([entry((-100, -11), percent)]);
        let tally = Arc::new(DispatchCredit::new(SentSettings::default()));
        let hold = Hold {
            entries,
            ..COUNT_ONLY
        };
        let rule = load_limit(&[(CostTerm::SentRequests, weight)], limit, Some(&tally));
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
        let booked = (0..2).filter(|_| room.load_limits.book(part, FIRST));
        assert_eq!(booked.count(), books, "a request that counts as {weight}");
    }
}

/// A queue closes where the load stands at its ceiling as written: 60
/// percent of a load limit of 0.31 reads a step over 0.186. Where the load
/// limit counts each queued request as 0.186, one queued request stands
/// at the ceiling of the entry's bands, within the slack of a bound, and
/// the load limit is crossed for them. A band over the entry reads the
/// load limit whole, and passes on.
#[test]
fn a_queue_closes_where_the_load_reaches_its_ceiling_as_written() {
    let hold = Hold {
        entries: BandEntries::of([entry((-100, -11), 60)]),
        ..COUNT_ONLY
    };
    let rules = |_: &mut Admitted| vec![load_limit(&[(QUEUED, 0.186)], 0.31, None)];
    let room = room_holding(hold, rules, 1);
    let start = Instant::now();
    // A band over the entry, and one of its own.
    let each = || [-5, -100].map(|band| passes(&room.load_limits, band));
    room.staffed(&room.loads(&[(0, 0)], start), start);
    assert_eq!(each(), [true; 2], "nothing queued");
    let at = start + Duration::from_secs(1);
    room.admitted
        .reported(&room.loads(&[(0, 1)], at), &room.clock, at);
    assert_eq!(each(), [true, false], "0.186 queued under 0.186");
}

/// A use within one part in two to the 40th of a bound is at it, from
/// either side: it fits, it reaches the bound, and it is not under it. A
/// use one part in ten to the ninth off a bound is not at it. Three
/// requests weighted 0.99 read a step under 2.97 and stand at that bound,
/// and 24 fits the sum of ten bounds of 2.4, which reads a step under 24.
/// At a bound of 0 the three are the plain compares. A size beside a bound
/// takes no slack: with two to the 41st on each side, a bound of 1 stays
/// whole.
#[test]
fn a_use_is_at_a_bound_within_the_slack_and_no_further() {
    use crate::engine::framework::admission::{fits, reaches, under};
    let bound = 2_000_000.0;
    let near = bound * (1.0 - 1e-9);
    assert!(fits(near, bound, 0.0) && !reaches(near, bound, 0.0) && under(near, bound, 0.0));
    let over = bound * (1.0 + 1e-9);
    assert!(!fits(over, bound, 0.0) && reaches(over, bound, 0.0) && !under(over, bound, 0.0));

    let three = 0.99 + 0.99 + 0.99;
    assert!(three < 2.97, "a step under: {three}");
    assert!(fits(three, 2.97, 0.0) && reaches(three, 2.97, 0.0) && !under(three, 2.97, 0.0));
    let ten: f64 = (0..10).map(|_| 2.4).sum();
    assert!(ten < 24.0, "a step under: {ten}");
    assert!(fits(24.0, ten, 0.0) && reaches(24.0, ten, 0.0) && !under(24.0, ten, 0.0));

    assert!(fits(0.0, 0.0, 0.0) && reaches(0.0, 0.0, 0.0) && !under(0.0, 0.0, 0.0));
    assert!(!fits(f64::MIN_POSITIVE, 0.0, 0.0), "over a bound of 0");

    let large = 2.0_f64.powi(41);
    assert!(!reaches(large, 1.0, large) && under(large, 1.0, large));
    assert!(fits(large + 1.0, 1.0, large) && !fits(large + 2.0, 1.0, large));
}

/// Each test of a bound answers as whole numbers do. A bound is the sum of
/// one worker's limit of two decimal places over a count of workers, and a
/// use is a count of requests times a weight of two places, so both are
/// whole in hundredths: 28,800 pairs, 235 of them equal. The use stands
/// one request under the bound's count, at it and one over it.
#[test]
fn every_test_of_a_bound_answers_as_whole_numbers_do() {
    use crate::engine::framework::admission::{fits, reaches, under};
    let (mut pairs, mut equal) = (0, 0);
    for limit in 1..=400_u32 {
        for workers in [1_u32, 2, 3, 7, 10, 64] {
            let bound: f64 = (0..workers).map(|_| f64::from(limit) / 100.0).sum();
            let whole = limit * workers;
            for weight in [33_u32, 99, 100, 125] {
                let at = whole / weight;
                for requests in [at.saturating_sub(1), at, at + 1] {
                    let used = f64::from(requests) * (f64::from(weight) / 100.0);
                    let truth = requests * weight;
                    pairs += 1;
                    equal += u32::from(truth == whole);
                    let read = (
                        fits(used, bound, 0.0),
                        reaches(used, bound, 0.0),
                        under(used, bound, 0.0),
                    );
                    let wholes = (truth <= whole, truth >= whole, truth < whole);
                    assert_eq!(read, wholes, "{truth} against {whole} hundredths");
                }
            }
        }
    }
    assert_eq!((pairs, equal), (28_800, 235));
}

/// The highest entry may state a ceiling of its own too: its bands then
/// read that percent, the entries under it no more, and no band reads the
/// load limit whole. An entry that states more than one over it reads that
/// one's ceiling.
#[test]
fn the_highest_entry_states_its_own_ceiling_and_no_entry_reads_more_than_one_over_it() {
    let entries = BandEntries::of([
        entry((0, i32::MAX), 75),
        entry((-10, -1), 75),
        entry((-20, -11), 90),
        entry((-30, -21), 50),
    ]);
    assert!(entries.lowers());
    assert_eq!(entries.levels(), 3, "the whole, three quarters and half");
    for band in [i32::MAX, 0, -1, -10, -11, -20] {
        assert_eq!(entries.level_of(band), 1, "band {band}");
    }
    for band in [-21, -30, i32::MIN] {
        assert_eq!(entries.level_of(band), 2, "band {band}");
    }
    // Of a load limit of 8 the three levels turn at 8, 6 and 4.
    for (level, whole) in [(0, 8), (1, 6), (2, 4)] {
        assert!(turns_at(&entries, level, 8.0, whole), "level {level}");
    }
    // The log names a level by the highest band of the entry that starts
    // it, and the highest level by none.
    assert_eq!(entries.top_of(0), None);
    assert_eq!(entries.top_of(1), Some(i32::MAX));
    assert_eq!(entries.top_of(2), Some(-21));
}
