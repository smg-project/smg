//! Each filing takes one look at its own part ([`File::fits_behind`]); a case that counts the looks
//! of a turn sets the count to 0 after its filings.

use super::*;
use crate::engine::framework::admission::BandTerms;

const AGE: Duration = Duration::from_millis(500);

const BAND: i32 = -100;

fn packing() -> Spec {
    packing_queues(&[(BAND, BAND)])
}

fn packing_over(lowest: i32) -> Spec {
    packing_queues(&[(lowest, BAND)])
}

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

#[test]
fn a_later_fill_ends_at_the_queues_last_ticket() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let all = filed(&tickets, &spec, now, [8; 32]);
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

#[test]
fn an_arrival_that_fits_is_chosen_behind_its_filing() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second] = filed(&tickets, &spec, now, [64, 8]);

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

#[test]
fn list_ask_rearm_does_not_repeat_book_scan_after_staffed() {
    let spec = packing();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [id] = filed(&tickets, &spec, now, [50]);

    spec.pool().free.set(80);
    spec.pool().largest.set(40);
    spec.pool().unlisted.set(true);
    tickets.sweep(&spec, now);
    assert_eq!(stands(&tickets, id), Some(Wait::Now));

    tickets.staffed(&spec, now);
    assert!(spec.pool().books.get() > 0);
    spec.pool().books.set(0);

    assert!(matches!(
        tickets.inspect_ticket(
            (id, GatewayId::LOCAL, LeaseId::OWN),
            (ADMISSION, MODEL, 1),
            spec.pool(),
            &spec,
            now,
        ),
        TicketState::Held(got, _) if got == id
    ));
    assert_eq!(
        spec.pool().books.get(),
        0,
        "inspect_ticket list-ask rearm must not repeat book scan after staffed"
    );

    spec.pool().unlisted.set(true);
    tickets.sweep(&spec, now);
    assert_eq!(stands(&tickets, id), Some(Wait::Now));
    tickets.staffed(&spec, now);
    assert!(spec.pool().books.get() > 0);
    spec.pool().books.set(0);

    let again = Asked {
        ticket: Some(id),
        part: Part {
            tokens: 50,
            uncached: 0,
        },
        ..asked(BAND, 1)
    };
    assert!(matches!(
        tickets.admit(&again, spec.pool(), &spec, now),
        Admitted::Held { id: got, filed: false, .. } if got == id
    ));
    assert_eq!(
        spec.pool().books.get(),
        0,
        "admit list-ask rearm must not repeat book scan after staffed"
    );
}
