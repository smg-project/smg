//! The order inside a band under an entry that says `best-fit`: at every
//! turn the ticket of the band's first 32 whose part leaves the least room
//! on the measure load limit goes, and a tie goes to the earliest. Each
//! turn reads those tickets again. Nobody passes a starved ticket, and
//! behind a booking that lost its room the pass goes on.
//!
//! Each filing of the cases takes one look at its own part
//! ([`File::fits_behind`]). A case that counts the looks of a turn sets the
//! count to nothing behind its filings.

use super::*;
use crate::engine::framework::admission::BandTerms;

/// The age the cases' entry states: half a second.
const AGE: Duration = Duration::from_millis(500);

/// The band of the cases' tickets.
const BAND: i32 = -100;

/// A document whose one room counts tokens, has none free and holds 64
/// tickets. Its one entry names the cases' band, ages at half a second and
/// says `best-fit`.
fn packing() -> Spec {
    packing_queues(&[(BAND, BAND)])
}

/// [`packing`] whose entry names every band from `lowest` to the cases'
/// band. Requests from all those bands share one `best-fit` queue.
fn packing_over(lowest: i32) -> Spec {
    packing_queues(&[(lowest, BAND)])
}

/// [`packing`] with an entry for each range of `ranges`: each is a queue
/// of its own that ages at half a second and says `best-fit`.
fn packing_queues(ranges: &[(i32, i32)]) -> Spec {
    let entry = |&bands: &(i32, i32)| BandTerms {
        bands,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 64,
        queue_order: QueueOrder::BestFit,
        reserved_share: 0.0,
    };
    let pool = Pool {
        by_tokens: Cell::new(true),
        entries: BandEntries::of(ranges.iter().map(entry)),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// The tickets of new arrivals of the cases' band under `spec`, filed at
/// `now` in the order of `sizes`: each one's part states its tokens.
fn filed<const N: usize>(
    tickets: &Tickets,
    spec: &Spec,
    now: Instant,
    sizes: [u32; N],
) -> [u64; N] {
    let mut seed = 0;
    sizes.map(|tokens| {
        seed += 1;
        filed_at(tickets, spec, tokens, seed, now)
    })
}

/// The ticket of one new arrival of the cases' band under `spec`, whose
/// part states `tokens`, filed at `at` under the seed `seed`.
fn filed_at(tickets: &Tickets, spec: &Spec, tokens: u32, seed: u64, at: Instant) -> u64 {
    let part = Part {
        tokens,
        uncached: 0,
    };
    let asked = Asked {
        part,
        ..asked(BAND, seed)
    };
    held(tickets.admit(&asked, spec.pool(), spec, at))
}

/// Room opens that every waiting ticket fits. The one whose part leaves
/// the least room takes the turn, ahead of the band's earliest ticket,
/// which fits too and waits on.
#[test]
fn the_ticket_that_leaves_the_least_room_goes() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [small, large, middle] = filed(&tickets, &spec, now, [8, 64, 32]);

    spec.pool().free.set(64);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, large), Some(Wait::Now), "it leaves none");
    assert_eq!(stands(&tickets, small), None, "the earliest waits on");
    assert_eq!(stands(&tickets, middle), None);
    assert_eq!(spec.pool().booked.get(), 64, "the turn books its part");
    assert!(spec.pool().waits.get(), "tickets wait still");
}

/// Two tickets leave the same room: the earlier one goes.
#[test]
fn a_tie_goes_to_the_earliest() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [small, earlier, later] = filed(&tickets, &spec, now, [8, 32, 32]);

    spec.pool().free.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, earlier), Some(Wait::Now));
    assert_eq!(stands(&tickets, later), None, "the room went once");
    assert_eq!(stands(&tickets, small), None);
}

/// Each turn reads the reach again, against the room that the turn ahead
/// of it left. Of 64 tokens the first turn takes the ticket of 48. The
/// second one then chooses between 8 and 16 for the 16 that are left, and
/// takes the 16: the band's earliest ticket, of 8, waits behind both.
#[test]
fn each_turn_reads_the_reach_again() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [small, large, middle] = filed(&tickets, &spec, now, [8, 48, 16]);

    spec.pool().free.set(64);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, large), Some(Wait::Now), "the first turn");
    assert_eq!(stands(&tickets, middle), Some(Wait::Now), "the second");
    assert_eq!(stands(&tickets, small), None, "no room is left for it");
    assert_eq!(spec.pool().booked.get(), 64);
}

/// A turn looks only at a ticket that would leave less room than its
/// choice so far: no other can be the choice, since a tie stays with the
/// earlier one. Here the first turn looks at the tickets of 16 and of 32,
/// and at neither of the two that would leave as much or more. The second
/// turn finds the measure at its ceiling: no part fits there, so it ends
/// with no look.
#[test]
fn a_turn_looks_only_at_a_ticket_that_would_leave_less() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, small, large, twin] = filed(&tickets, &spec, now, [16, 8, 32, 32]);

    spec.pool().looks.set(0);
    spec.pool().free.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, large), Some(Wait::Now), "it leaves none");
    for waits in [first, small, twin] {
        assert_eq!(stands(&tickets, waits), None);
    }
    assert_eq!(spec.pool().looks.get(), 2, "two looks, and then none");
}

/// A ticket whose part cannot fit on the measure gets no look: it asks
/// more than the room that is left, and no more than the whole ceiling.
/// Here 32 of 64 tokens are booked. The tickets of 48 and of 40 are not
/// looked at, and the one of 16 goes.
#[test]
fn a_ticket_that_cannot_fit_on_the_measure_gets_no_look() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [large, middle, small] = filed(&tickets, &spec, now, [48, 40, 16]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, large), None);
    assert_eq!(stands(&tickets, middle), None);
    assert_eq!(spec.pool().looks.get(), 1, "one look, at the one that fits");
}

/// An order of one ticket runs no pass: there is nothing to choose among.
/// Its ticket goes by arrival, as the pass would give it, and no look is
/// taken.
#[test]
fn an_order_of_one_ticket_goes_by_arrival() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [lone] = filed(&tickets, &spec, now, [16]);

    spec.pool().looks.set(0);
    spec.pool().free.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now), "by arrival");
    assert_eq!(spec.pool().looks.get(), 0, "nothing to choose among");
    assert_eq!(spec.pool().booked.get(), 16, "the turn books its part");
}

/// A turn that booked reads the band's next ticket into its reach. The
/// ticket that fills the room stands behind 32 smaller ones: the first
/// turn does not read it, and the second one takes it.
#[test]
fn a_turn_that_booked_reads_the_bands_next_ticket_in() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let mut sizes = [8; 33];
    sizes[32] = 24;
    let all = filed(&tickets, &spec, now, sizes);

    spec.pool().free.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, all[0]), Some(Wait::Now), "the first turn");
    assert_eq!(stands(&tickets, all[32]), Some(Wait::Now), "the second");
    assert_eq!(stands(&tickets, all[1]), None, "the room is full");
    assert_eq!(spec.pool().booked.get(), 32);
}

/// A turn reads the band's first 32 tickets and no more. The ticket that
/// would fill the room stands behind 32 smaller ones: the first turn does
/// not read it, and takes the earliest of the 32. The room that is left
/// then fits it no more, and the next of the small ones goes.
#[test]
fn a_turn_reads_the_first_32_tickets_of_the_band_and_no_more() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let mut sizes = [8; 33];
    sizes[32] = 16;
    let all = filed(&tickets, &spec, now, sizes);

    spec.pool().free.set(16);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, all[32]), None, "the 33rd was not read");
    assert_eq!(
        stands(&tickets, all[0]),
        Some(Wait::Now),
        "a tie's earliest"
    );
    assert_eq!(stands(&tickets, all[1]), Some(Wait::Now), "the next turn");
    assert_eq!(spec.pool().booked.get(), 16);
}

/// A fill ends at its queue's last ticket. Here the queue holds 32
/// tickets, so the first fill reads them all and reaches no further. The
/// turn that booked frees a place, and the next fill finds a lower queue's
/// ticket behind the queue's last one: it is not read in, though it would
/// fill the room that is left. The queue's own tickets take the turns.
#[test]
fn a_later_fill_ends_at_the_queues_last_ticket() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let all = filed(&tickets, &spec, now, [8; 32]);
    // A band that no entry names stands in a queue of its own, under the
    // cases' queue.
    let lower = Asked {
        part: Part {
            tokens: 16,
            uncached: 0,
        },
        ..asked(BAND - 100, 40)
    };
    let lower = held(tickets.admit(&lower, spec.pool(), &spec, now));

    spec.pool().free.set(24);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    for id in &all[..3] {
        assert_eq!(stands(&tickets, *id), Some(Wait::Now), "its queue's turn");
    }
    assert_eq!(stands(&tickets, all[3]), None, "the room is full");
    assert_eq!(
        stands(&tickets, lower),
        None,
        "its queue's turn has not come"
    );
    assert_eq!(spec.pool().booked.get(), 24);
}

/// One fill reads the tickets of its queue whatever bands their requests
/// state: a request's number picks its queue and plays no part inside it.
/// Here one queue holds bands -200 to -100. The first two requests state
/// -100. The third states -200 and fills the room, so its ticket takes
/// the turn while the first two wait.
#[test]
fn a_fill_reads_its_queues_tickets_of_every_band() {
    let spec = packing_over(BAND - 100);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second] = filed(&tickets, &spec, now, [8, 8]);
    let lowest = Asked {
        part: Part {
            tokens: 16,
            uncached: 0,
        },
        ..asked(BAND - 100, 40)
    };
    let lowest = held(tickets.admit(&lowest, spec.pool(), &spec, now));

    spec.pool().free.set(16);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&tickets, lowest),
        Some(Wait::Now),
        "it fills the room"
    );
    assert_eq!(stands(&tickets, first), None, "the queue's earliest waits");
    assert_eq!(stands(&tickets, second), None);
    assert_eq!(spec.pool().booked.get(), 16);
}

/// Nobody passes a starved ticket. At its threshold the band's earliest
/// ticket is starved: it is tried first, and where it does not fit the
/// band is `fifo` again, and no look is taken. A millisecond under that
/// age the order chooses behind it.
#[test]
fn nobody_passes_a_starved_ticket() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, small] = filed(&tickets, &spec, now, [64, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "the first one is starved");
    assert_eq!(stands(&tickets, first), None, "and it does not fit");
    assert_eq!(spec.pool().looks.get(), 0, "no look is taken behind it");

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "not starved yet");
}

/// The reach ends at a starved ticket wherever it stands in the band: the
/// tickets ahead of it are read, and none behind it. Here the band's
/// second ticket is starved and fits no room, and the third would fill
/// the room. It waits behind the starved one, and the first takes the
/// turn.
#[test]
fn the_reach_ends_at_a_starved_ticket_inside_it() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    // The first ticket was filed half a second behind the second one's
    // clock: an older leader's number stands so in a new leader's file.
    let first = filed_at(&tickets, &spec, 8, 1, now + AGE);
    let starved = filed_at(&tickets, &spec, 64, 2, now);
    let third = filed_at(&tickets, &spec, 32, 3, now + AGE);

    spec.pool().looks.set(0);
    spec.pool().free.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, third), None, "nobody passes ticket 2");
    assert_eq!(stands(&tickets, starved), None, "and it does not fit");
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "it stands ahead");
    assert_eq!(spec.pool().looks.get(), 1, "the first alone is read");
    assert_eq!(spec.pool().booked.get(), 8);
}

/// A ticket a millisecond under its entry's threshold ends no reach: the
/// pass reads on behind it. Here the same three tickets wait, and the
/// third fills the room: it takes the turn ahead of the two earlier ones.
#[test]
fn a_ticket_under_its_threshold_ends_no_reach() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed_at(&tickets, &spec, 8, 1, now + AGE);
    let older = filed_at(&tickets, &spec, 64, 2, now);
    let third = filed_at(&tickets, &spec, 32, 3, now + AGE);

    spec.pool().free.set(32);
    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(
        stands(&tickets, third),
        Some(Wait::Now),
        "it fills the room"
    );
    assert_eq!(stands(&tickets, older), None, "it does not fit");
    assert_eq!(stands(&tickets, first), None, "the room went");
    assert_eq!(spec.pool().booked.get(), 32);
}

/// The booking judges again: a look whose room went to another request
/// books nothing, and the pass goes on. It passes the ticket that lost its
/// room and chooses again among the others: here the next best one goes,
/// and the ticket that lost its room waits on.
#[test]
fn behind_a_booking_that_lost_its_room_the_pass_chooses_again() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [small, large, middle] = filed(&tickets, &spec, now, [8, 64, 32]);

    spec.pool().free.set(64);
    spec.pool().loses.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, large), None, "its room went");
    assert_eq!(stands(&tickets, middle), Some(Wait::Now), "the next best");
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "and the next");
    assert_eq!(spec.pool().booked.get(), 40);
}

/// A ticket that lost its room is tried no more in that pass, in whatever
/// order the bookings were lost. Here the best ticket loses its room, and
/// then the next best, which is the band's earliest: the third turn reads
/// neither again, and the last ticket goes. Behind it the earliest one
/// does not fit.
#[test]
fn the_pass_tries_no_ticket_again_that_lost_its_room() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [second, first, third] = filed(&tickets, &spec, now, [60, 64, 8]);

    spec.pool().free.set(64);
    spec.pool().loses.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().loses.get(), 0, "two bookings were lost");
    assert_eq!(stands(&tickets, first), None, "its room went");
    assert_eq!(stands(&tickets, second), None, "and it is tried once");
    assert_eq!(stands(&tickets, third), Some(Wait::Now), "the third choice");
    assert_eq!(spec.pool().booked.get(), 8);
}

/// The pass ends once 32 bookings lost their room, whatever still fits:
/// each lost booking costs one more reading of the reach, and a pass reads
/// it 33 times at the most. Here every booking is lost. The 32 tickets of
/// the reach are each tried once, and none twice.
#[test]
fn thirty_two_lost_bookings_end_the_pass() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let all = filed(&tickets, &spec, now, [8; 40]);

    spec.pool().free.set(8);
    // The turn by arrival behind the pass loses one booking more.
    spec.pool().loses.set(64);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().loses.get(), 64 - 33, "32 of the pass, and one");
    for id in all {
        assert_eq!(stands(&tickets, id), None, "every booking was lost");
    }
}

/// Bands stay strict. Where no ticket of the order's first band fits, no
/// ticket of a lower band goes, whatever fits there.
#[test]
fn no_lower_band_goes_where_no_ticket_of_the_first_band_fits() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [large] = filed(&tickets, &spec, now, [64]);
    let lower = Asked {
        part: Part {
            tokens: 8,
            uncached: 0,
        },
        ..asked(BAND - 100, 9)
    };
    let lower = held(tickets.admit(&lower, spec.pool(), &spec, now));

    spec.pool().free.set(32);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, large), None, "it does not fit");
    assert_eq!(stands(&tickets, lower), None, "and nobody passes its band");
}

/// A lower queue takes its turns by its own order behind the turns of the
/// queue over it. Here the upper queue's one ticket loses the booking of
/// its pass, and takes its turn by arrival behind that pass. The lower
/// queue's pass then gives the turn to the ticket that fills the room. Its
/// two earlier tickets wait: by arrival they would have gone ahead of it.
#[test]
fn behind_a_turn_by_arrival_the_next_queue_goes_by_its_own_order() {
    let spec = packing_queues(&[(BAND, BAND), (BAND - 100, BAND - 100)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [upper] = filed(&tickets, &spec, now, [64]);
    let mut seed = 8;
    let mut lower = |tokens: u32| {
        seed += 1;
        let part = Part {
            tokens,
            uncached: 0,
        };
        let asked = Asked {
            part,
            ..asked(BAND - 100, seed)
        };
        held(tickets.admit(&asked, spec.pool(), &spec, now))
    };
    let (first, second, filling) = (lower(8), lower(8), lower(40));

    spec.pool().free.set(104);
    spec.pool().loses.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, upper), Some(Wait::Now), "by arrival");
    assert_eq!(stands(&tickets, filling), Some(Wait::Now), "it fills");
    assert_eq!(stands(&tickets, first), None, "the order passed it");
    assert_eq!(stands(&tickets, second), None);
    assert_eq!(spec.pool().booked.get(), 104);
}

/// A request that arrives passes no waiting ticket of its band: it takes
/// a ticket, and the order may then choose it. Behind the filing of a part
/// that would fit, the band's pass runs: the new ticket goes where it
/// leaves the least room.
#[test]
fn an_arrival_that_fits_is_chosen_behind_its_filing() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second] = filed(&tickets, &spec, now, [64, 8]);

    // Room for 40 tokens opens with no wake: the arrival's own pass finds
    // it. Its part of 32 leaves 8, and the ticket of 8 then leaves none.
    spec.pool().free.set(40);
    let arrival = Asked {
        part: Part {
            tokens: 32,
            uncached: 0,
        },
        ..asked(BAND, 3)
    };
    let third = held(tickets.admit(&arrival, spec.pool(), &spec, now));
    assert_eq!(
        stands(&tickets, third),
        Some(Wait::Now),
        "it leaves the least"
    );
    assert_eq!(stands(&tickets, second), Some(Wait::Now), "the next turn");
    assert_eq!(stands(&tickets, first), None, "it does not fit");
    assert_eq!(spec.pool().booked.get(), 40);
}
