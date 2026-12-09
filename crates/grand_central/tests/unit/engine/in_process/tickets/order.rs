//! The order inside a band, in the file of tickets: under a queue's entry
//! that says `first-fit`, the earliest ticket of the order's first band
//! that fits takes its turn where the first one does not. The walk ends
//! at the first ticket that waited half its queue's longest wait. It
//! stays within the band.
//!
//! Where an entry says an order other than `fifo`, each filing takes one
//! look at its own part ([`File::fits_behind`]). A case that counts the
//! looks of a turn sets the count to nothing behind its filings.

use super::*;
use crate::engine::{framework::admission::BandTerms, in_process::tickets::order::Waited};

/// Half the one-second wait. From this age no ticket of the band passes
/// one that waited it.
const AGE: Duration = Duration::from_millis(500);

/// A part too large for the cases' rooms, which take one of eight tokens
/// at the most ([`fitting`]).
const LARGE: Part = Part {
    tokens: 64,
    uncached: 0,
};

/// A `fifo` entry for `bands` that reads the room whole. Its longest
/// wait is one second and it states no starvation threshold. The band's
/// order reads [`AGE`] as half that wait.
fn entry(bands: (i32, i32)) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    }
}

/// [`entry`] with the order `first-fit`. A ticket that waited half a
/// second ends the walk.
fn first_fit(bands: (i32, i32)) -> BandTerms {
    BandTerms {
        queue_order: QueueOrder::FirstFit,
        ..entry(bands)
    }
}

/// A document whose one room has no free place, takes a part of eight
/// tokens at the most and holds 64 tickets. It lists an entry for each
/// range of `entries`, using [`first_fit`] or the `fifo` [`entry`].
fn fitting(entries: &[((i32, i32), bool)]) -> Spec {
    let listed = entries.iter().map(|&(bands, chooses)| {
        if chooses {
            first_fit(bands)
        } else {
            entry(bands)
        }
    });
    let pool = Pool {
        entries: BandEntries::of(listed),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// A new arrival of `band` whose part is too large for the room.
fn large(band: i32, seed: u64) -> Asked<'static> {
    Asked {
        part: LARGE,
        ..asked(band, seed)
    }
}

/// The request of `band` that was issued the ticket `id`, asking again
/// with it.
fn again(band: i32, id: u64) -> Asked<'static> {
    Asked {
        ticket: Some(id),
        ..asked(band, id)
    }
}

/// A document whose one room counts tokens and holds 64 tickets, under one
/// [`first_fit`] entry for band -100. A part fits by its size, and the
/// room's measure states the tokens that are left.
fn sized() -> Spec {
    let pool = Pool {
        by_tokens: Cell::new(true),
        entries: BandEntries::of([first_fit((-100, -100))]),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// The tickets of new arrivals of band -100 under `spec`, filed at `now`
/// in the order of `sizes`: each one's part states its tokens.
fn of_sizes<const N: usize>(
    tickets: &Tickets,
    spec: &Spec,
    now: Instant,
    sizes: [u32; N],
) -> [u64; N] {
    let mut seed = 0;
    sizes.map(|tokens| {
        seed += 1;
        let part = Part {
            tokens,
            uncached: 0,
        };
        let asked = Asked {
            part,
            ..asked(-100, seed)
        };
        held(tickets.admit(&asked, spec.pool(), spec, now))
    })
}

/// Where room opens that the band's first ticket does not fit, the
/// earliest ticket behind it that fits takes its turn, and the first one
/// waits on. The turn books the ticket's part as any turn does, and its
/// request takes it up on that booking, counted as a turn.
#[test]
fn the_earliest_ticket_that_fits_goes_where_the_first_does_not() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let next = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, first), None, "the first one waits on");
    assert_eq!(stands(&tickets, next), None, "the room went once");
    assert_eq!(spec.pool().booked.get(), 1, "the turn books its part");
    assert!(spec.pool().waits.get(), "tickets wait still");

    let passed = tickets.admit(&again(-100, small), spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(
        ended(spec.pool()),
        [(-100, TicketEnd::Turn, Duration::ZERO)]
    );
}

/// An entry that states no order is `fifo`, whatever another entry says
/// of its own bands: no ticket passes the band's first one, and no look is
/// taken at any.
#[test]
fn under_fifo_no_ticket_passes_the_first() {
    let spec = fitting(&[((-100, -100), false), ((-50, -50), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "it waits behind the first");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 0, "`fifo` takes no look");
}

/// A pass reads the band's first 32 tickets and no more: a ticket that
/// fits stands behind 32 that do not, and waits. Once one of them leaves,
/// it stands inside the reach, and the room is its own.
#[test]
fn a_pass_reads_the_first_32_tickets_of_the_band_and_no_more() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let ahead: Vec<u64> = (1..=32)
        .map(|seed| held(tickets.admit(&large(-100, seed), spec.pool(), &spec, now)))
        .collect();
    let small = held(tickets.admit(&asked(-100, 33), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "the 33rd is not read");
    assert_eq!(spec.pool().looks.get(), 32, "one look a ticket");

    tickets.give_up(ahead[0], &spec, now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the 32nd is");
    assert_eq!(spec.pool().looks.get(), 64);
}

/// Behind its first look a pass sets each part against the room's measure.
/// A part that asks more than the measure's room fits nowhere, so its
/// ticket gets no look, and the next one that can fit takes its turn.
#[test]
fn a_part_over_the_measures_room_gets_no_look() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, over, small] = of_sizes(&tickets, &spec, now, [64, 32, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, over), None, "it asks 32 of the 8 left");
    assert_eq!(stands(&tickets, first), None);
    let looks = spec.pool().looks.get();
    assert_eq!(looks, 2, "the first ticket's, and the one that fits");
}

/// A measure that stands at its ceiling holds no part of the band: behind
/// its first look the pass ends there, and reads no ticket more. A part
/// over the load limit's whole ceiling is left to the look by the
/// measure's room, and gets none here either.
#[test]
fn a_pass_ends_at_a_full_measure() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waiting = of_sizes(&tickets, &spec, now, [8, 128, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(64);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    for id in waiting {
        assert_eq!(stands(&tickets, id), None, "no room is left");
    }
    assert_eq!(spec.pool().looks.get(), 1, "the first ticket's alone");
}

/// An order of one ticket runs no pass: there is nothing to choose among.
/// Where its ticket does not fit, the turns try it by arrival alone, and no
/// look is taken. Once room opens, it takes its turn by arrival.
#[test]
fn an_order_of_one_ticket_runs_no_pass() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [lone] = of_sizes(&tickets, &spec, now, [64]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), None, "it asks 64 of the 8 left");
    assert_eq!(spec.pool().looks.get(), 0, "nothing to choose among");

    spec.pool().booked.set(0);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now), "by arrival");
    assert_eq!(
        spec.pool().looks.get(),
        0,
        "a turn by arrival looks at none"
    );
}

/// The pass reads the measure again behind each ticket it gave: that
/// ticket's turn booked its part. Of 16 tokens left, the second ticket
/// takes 8. The third asks 16 and gets no look, and the fourth takes the
/// 8 that are left.
#[test]
fn the_measure_is_read_again_behind_a_turn() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, over, last] = of_sizes(&tickets, &spec, now, [64, 8, 16, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(48);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(stands(&tickets, last), Some(Wait::Now), "8 were left");
    assert_eq!(stands(&tickets, over), None, "it asks 16 of the 8 left");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 3, "the first's, and one a turn");
    assert_eq!(spec.pool().booked.get(), 64);
}

/// A look that meets a full load limit marks it crossed, and the measure
/// marks nothing. Where a turn of the pass fills the room, the next ticket
/// still takes its look, the first to meet that room, and the pass ends
/// there: the ticket behind it gets none.
#[test]
fn a_turn_that_fills_the_room_leaves_one_look_behind_it() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, third, last] = of_sizes(&tickets, &spec, now, [64, 8, 8, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now), "8 were left");
    for id in [first, third, last] {
        assert_eq!(stands(&tickets, id), None, "the turn filled the room");
    }
    let looks = spec.pool().looks.get();
    assert_eq!(
        looks, 3,
        "the first's, the turn's, and one at the full room"
    );
    assert_eq!(spec.pool().booked.get(), 64);
}

/// A fitting ticket passes the first one a millisecond before half its
/// longest wait. At half the wait the first ticket ends the walk.
#[test]
fn nobody_passes_a_ticket_that_waited_half_its_wait() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "half the wait");
    assert_eq!(stands(&tickets, first), None, "and it does not fit");
    assert_eq!(spec.pool().looks.get(), 0, "no look is taken behind it");

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(
        stands(&tickets, small),
        Some(Wait::Now),
        "under half the wait"
    );
}

/// The first ticket is starved at 100 ms and does not fit the whole room.
/// A fitting ticket passes it at 100 and 4,999 ms. At half the ten-second
/// wait the first ticket ends the walk.
#[test]
fn a_threshold_ends_no_pass() {
    let entry = BandTerms {
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 100,
        queue_size: TERMS.queue_size,
        ..first_fit((-100, -100))
    };
    for (ms, passes) in [(100, true), (4_999, true), (5_000, false)] {
        let pool = Pool {
            entries: BandEntries::of([entry]),
            largest: Cell::new(PART.tokens),
            ..Pool::with_room(0)
        };
        let spec = Spec::default().with(ADMISSION, MODEL, pool);
        let (tickets, now) = (Tickets::default(), Instant::now());
        let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
        let at = now + Duration::from_millis(ms);
        let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, at));

        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), at);
        assert_eq!(stands(&tickets, first), None, "it does not fit");
        assert_eq!(
            stands(&tickets, small),
            passes.then_some(Wait::Now),
            "{ms} ms"
        );
    }
}

/// The second ticket waited half its longest wait. The walk looks at
/// the ticket ahead of it and stops before the fitting ticket behind it.
#[test]
fn a_ticket_that_waited_half_its_wait_ends_the_walk_inside_the_reach() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    // The first ticket was filed half a second behind the second one's
    // clock: an older leader's number stands so in a new leader's file.
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now + AGE));
    let second = held(tickets.admit(&large(-100, 2), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now + AGE));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(spec.pool().looks.get(), 1, "the first alone is read");
    for id in [first, second, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes ticket 2");
    }
}

/// The walk checks the ticket's age before measuring its part. A ticket
/// that waited half its longest wait ends the walk even when its part
/// asks more than the room left on the measure.
#[test]
fn a_ticket_that_waited_half_its_wait_ends_the_walk_before_its_part_is_measured() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let file = |tokens, seed, at| {
        let part = Part {
            tokens,
            uncached: 0,
        };
        let asked = Asked {
            part,
            ..asked(-100, seed)
        };
        held(tickets.admit(&asked, spec.pool(), &spec, at))
    };
    // The first ticket was filed half a second behind the second one's
    // clock, as in the case above.
    let first = file(64, 1, now + AGE);
    let second = file(32, 2, now);
    let small = file(8, 3, now + AGE);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(spec.pool().looks.get(), 1, "the first alone is read");
    for id in [first, second, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes ticket 2");
    }
}

/// What says that a ticket waited an age answers as the clock's own
/// subtraction does: at the age and a step on both sides of it, with no
/// age at all, with one that the clock holds no time for, and for a
/// ticket issued behind the pass's instant.
#[test]
fn a_tickets_age_is_one_compare_of_two_times() {
    let now = Instant::now() + Duration::from_secs(3600);
    let step = Duration::from_nanos(1);
    let ages = [Duration::ZERO, step, AGE - step, AGE, AGE + step];
    for age in [Duration::ZERO, AGE, Duration::MAX] {
        let waited = Waited::of((-100, now, age));
        let issues = ages
            .map(|offset| now - offset)
            .into_iter()
            .chain([now + AGE]);
        for issued in issues {
            let elapsed = now.saturating_duration_since(issued);
            assert_eq!(
                waited.at(issued),
                elapsed >= age,
                "waited {elapsed:?}, age {age:?}"
            );
        }
    }
}

/// Bands stay strict. Where no ticket of the order's first band fits, no
/// ticket of a lower band goes, whatever fits there. And the order that
/// counts is the first band's own: a lower band's `first-fit` lets nobody
/// pass while a ticket of a `fifo` band stands first.
#[test]
fn no_lower_band_goes_where_no_ticket_of_the_first_band_fits() {
    let spec = fitting(&[((-50, -50), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-50, 1), spec.pool(), &spec, now));
    let lower = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lower), None, "a lower band waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 1, "the first band alone is read");

    let spec = fitting(&[((-100, -100), true)]);
    let tickets = Tickets::default();
    let first = held(tickets.admit(&large(-50, 1), spec.pool(), &spec, now));
    let _large = held(tickets.admit(&large(-100, 2), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "the first band is `fifo`");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 0);
}

/// The pass is the band's where the order stops, whichever band stood
/// first as the turn began. The tickets of a higher band go first, each
/// while it fits, and the pass then reads the band whose first ticket does
/// not fit.
#[test]
fn a_pass_reads_the_band_where_the_order_stops() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = held(tickets.admit(&asked(-50, 1), spec.pool(), &spec, now));
    let first = held(tickets.admit(&large(-100, 2), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, higher), Some(Wait::Now), "its band's turn");
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it passes");
    assert_eq!(stands(&tickets, first), None, "the first one waits on");
    assert_eq!(spec.pool().looks.get(), 2, "the lower band alone is read");
}

/// An arrival passes no waiting ticket of its band: it takes a ticket.
/// Where its part would fit, the order's pass runs behind its filing, and
/// its turn comes at once: its request reads the ticket, then the turn, on
/// the turn's booking.
#[test]
fn an_arrival_that_fits_is_chosen_behind_its_filing() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "at its filing");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 3, "its own, then the pass's two");
    assert!(spec.pool().waits.get(), "the first one waits still");

    let passed = tickets.admit(&again(-100, small), spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
}

/// The pass behind a filing is the order's own. It passes no ticket that
/// waited half its wait, reaches no further, reads no band but the order's
/// first, and runs on the room of the document in force alone. Each line
/// states what became of the ticket filed, and the looks its filing took:
/// its own comes first.
#[test]
fn the_pass_behind_a_filing_keeps_the_rules_of_a_pass() {
    let now = Instant::now();
    let filed = |spec: &Spec, tickets: &Tickets, seed: u64, at: Instant| {
        spec.pool().looks.set(0);
        let id = held(tickets.admit(&asked(-100, seed), spec.pool(), spec, at));
        (stands(tickets, id), spec.pool().looks.get())
    };

    // The first ticket waited half its longest wait, so the pass ends there.
    let (spec, tickets) = (fitting(&[((-100, -100), true)]), Tickets::default());
    let _first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    assert_eq!(filed(&spec, &tickets, 2, now + AGE), (None, 1));

    // Behind 32 tickets of its band: each of them is read, and no more.
    let (spec, tickets) = (fitting(&[((-100, -100), true)]), Tickets::default());
    for seed in 1..=32 {
        let _ahead = held(tickets.admit(&large(-100, seed), spec.pool(), &spec, now));
    }
    spec.pool().free.set(1);
    assert_eq!(filed(&spec, &tickets, 33, now), (None, 33));

    // Behind a ticket of a higher band, which is `fifo`.
    let (spec, tickets) = (fitting(&[((-100, -100), true)]), Tickets::default());
    let _higher = held(tickets.admit(&large(-50, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    assert_eq!(filed(&spec, &tickets, 2, now), (None, 1));

    // Under a document that the file has not heard put in force.
    let later = fitting(&[((-100, -100), true)]).later();
    let tickets = Tickets::default();
    let _first = held(tickets.admit(&large(-100, 1), later.pool(), &later, now));
    later.pool().free.set(1);
    assert_eq!(filed(&later, &tickets, 2, now), (None, 0));
}

/// The pass behind a filing gives the earliest ticket that fits its turn,
/// whichever one was filed. Room opened, and the new ticket's filing came
/// ahead of the order's own pass: the ticket that waited ahead of it goes,
/// and the new one waits where the room went.
#[test]
fn the_pass_behind_a_filing_takes_the_earliest_ticket_that_fits() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let earlier = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    let new = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, earlier), Some(Wait::Now), "the earliest");
    assert_eq!(stands(&tickets, new), None, "the room went");
    assert_eq!(stands(&tickets, first), None);
}

/// A ticket whose part would not fit asks no pass: one look, at its own
/// part, and no ticket on file is read, whatever fits there.
#[test]
fn a_filing_that_would_not_fit_asks_no_pass() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let _first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    let _new = held(tickets.admit(&large(-100, 3), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, small), None, "no pass ran");
    assert_eq!(spec.pool().looks.get(), 1);
}

/// A look judges a part under its band's own ceiling, as the booking
/// does. The band's entry states half of the room, so the band reads two
/// of the room's four places, and two requests hold them. A small ticket's
/// filing takes its look: two places stand free, and none under its band's
/// ceiling, so no pass runs. A place of the band frees, and the order's
/// pass takes that ticket past the large one.
#[test]
fn a_look_judges_a_part_under_its_bands_ceiling() {
    let half = BandTerms {
        limit_percent: 50,
        ..first_fit((-100, -100))
    };
    let pool = Pool {
        entries: BandEntries::of([half]),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().booked.set(2);
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    spec.pool().looks.set(0);
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, small), None, "none under its ceiling");
    assert_eq!(spec.pool().looks.get(), 1, "its own look, and no pass");

    spec.pool().booked.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits now");
    assert_eq!(stands(&tickets, first), None, "the large one waits on");
}

/// The pass behind a filing is a filing's alone: an ask that states its
/// waiting ticket again files nothing, and runs none.
#[test]
fn an_ask_that_states_its_waiting_ticket_runs_no_pass() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let _first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    let stated = tickets.admit(&again(-100, small), spec.pool(), &spec, now);
    assert!(matches!(stated, Admitted::Held { filed: false, .. }));
    assert_eq!(stands(&tickets, small), None, "it waits for its turn");
    assert_eq!(spec.pool().looks.get(), 0);
}

/// The entries say `first-fit` where one of them does: the one word that
/// an order and a filing read of them. A turn runs its pass where an entry
/// ages or says an order other than `fifo`. A band reads its own entry's
/// order, with half the entry's wait, rounded up, and a band that no entry
/// names is `fifo`.
#[test]
fn the_entries_say_first_fit_where_one_of_them_does() {
    let (low, high) = ((-100, -100), (-50, -50));
    assert!(!BandEntries::NONE.chooses());
    assert!(!BandEntries::NONE.passes());
    let plain = BandEntries::of([entry(low), entry(high)]);
    assert!(!plain.chooses() && !plain.walks());
    assert!(!plain.passes());

    let second = BandEntries::of([entry(low), first_fit(high)]);
    assert!(second.chooses());
    assert!(second.passes() && !second.ages());
    assert!(second.walks(), "its first tickets go by arrival");
    assert!(!second.every_turn());
    assert_eq!(second.order_of(-50), (QueueOrder::FirstFit, 500));
    assert_eq!(second.order_of(-100), (QueueOrder::Fifo, 500));
    assert_eq!(second.order_of(0), (QueueOrder::Fifo, 0), "no entry");

    let ageing = BandEntries::of([BandTerms {
        queue_timeout_ms: 1_001,
        starvation_threshold_ms: 500,
        ..entry(low)
    }]);
    assert!(ageing.passes() && ageing.ages());
    assert_eq!(ageing.order_of(-100), (QueueOrder::Fifo, 501));
}

/// Half the entry's longest wait is rounded up even at the shortest and
/// longest waits a queue may state.
#[test]
fn half_a_wait_is_rounded_up_to_a_whole_millisecond() {
    for (wait, half) in [(1, 1), (2, 1), (3, 2), (3_599_999, 1_800_000)] {
        let terms = BandTerms {
            queue_timeout_ms: wait,
            ..BandTerms::NOTHING
        };
        assert_eq!(terms.passed_until_ms(), half, "{wait} ms");
    }
}

/// A look writes no sum, so its room may go to another request ahead of
/// the booking. That booking judges again and books nothing, and the pass
/// goes on to the next ticket that fits. Two bookings fail here: the first
/// ticket's own try, and the one behind the look.
#[test]
fn a_look_whose_room_went_books_nothing_and_the_pass_goes_on() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let lost = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let next = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    spec.pool().loses.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lost), None, "its booking found no room");
    assert_eq!(stands(&tickets, next), Some(Wait::Now), "the pass went on");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().booked.get(), 1);
}

/// A pushed document that says `fifo` again puts no ticket out: each one
/// stays on file, and the next pass reads the later word. A later document
/// that says `first-fit` lets the ticket that fits pass.
#[test]
fn a_pushed_spec_changes_the_order_and_puts_no_ticket_out() {
    let before = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), before.pool(), &before, now));
    let small = held(tickets.admit(&asked(-100, 2), before.pool(), &before, now));

    let fifo = fitting(&[((-100, -100), false)]).later();
    fifo.pool().free.set(1);
    tickets.applied(&fifo, now);
    assert_eq!(stands(&tickets, small), None, "`fifo`: it waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(tickets.waiting(), [(Arc::from(ADMISSION), 2)]);

    let fits = fitting(&[((-100, -100), true)]).later().later();
    fits.pool().free.set(1);
    tickets.applied(&fits, now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the later word");
    assert_eq!(stands(&tickets, first), None);
}

/// A controller's file runs the same pass: a gateway's ticket that passes
/// the first one is listed for that gateway's session, and the first one
/// is not.
#[test]
fn a_gateways_ticket_that_passes_is_listed_for_its_session() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let north = GatewayId(7);
    let of = |asked: Asked<'static>| Asked {
        gateway: north,
        ..asked
    };
    let _first = held(tickets.admit(&of(large(-100, 1)), spec.pool(), &spec, now));
    let small = held(tickets.admit(&of(asked(-100, 2)), spec.pool(), &spec, now));
    let turns = tickets.turned_of(north);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turns.take(), [small], "the turn of the ticket that fits");
}
