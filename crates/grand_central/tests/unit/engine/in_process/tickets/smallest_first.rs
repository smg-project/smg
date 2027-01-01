use super::*;
use crate::engine::framework::admission::BandTerms;

const AGE: Duration = Duration::from_millis(500);

const FITS: u32 = 8;

fn entry(bands: (i32, i32), queue_order: QueueOrder) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        limit_percent: 100,
        queue_order,
    }
}

fn ordering(entries: &[((i32, i32), QueueOrder)]) -> Spec {
    let listed = entries.iter().map(|&(bands, order)| entry(bands, order));
    let pool = Pool {
        entries: BandEntries::of(listed),
        largest: Cell::new(FITS),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn smallest_first() -> Spec {
    ordering(&[((-100, -100), QueueOrder::SmallestFirst)])
}

fn of_size(band: i32, seed: u64, tokens: u32) -> Asked<'static> {
    let part = Part {
        tokens,
        uncached: 0,
        output: 0,
    };
    Asked {
        part,
        ..asked(band, seed)
    }
}

fn large(band: i32, seed: u64) -> Asked<'static> {
    of_size(band, seed, 8 * FITS)
}

const OLDER: u64 = (2 << LeaseId::MINTED_UNDER) | 9;

fn under_a_term(arrival: Asked<'static>) -> Asked<'static> {
    Asked {
        minted_under: 3 << LeaseId::MINTED_UNDER,
        ..arrival
    }
}

fn filed(tickets: &Tickets, spec: &Spec, asked: &Asked<'_>, now: Instant) -> u64 {
    held(tickets.admit(asked, spec.pool(), spec, now))
}

fn looks(spec: &Spec) -> u32 {
    spec.pool().looks.get()
}

fn none_by_size(tickets: &Tickets) -> bool {
    let file = tickets.file.lock();
    let held = file.held.get(ADMISSION);
    let order = held.and_then(|held| held.orders.get(MODEL));
    order.is_none_or(|order| order.by_size().is_none_or(|by_size| by_size.is_empty()))
}

#[test]
fn the_smallest_ticket_that_fits_goes_and_a_tie_goes_to_the_earliest() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let six = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let two = filed(&tickets, &spec, &of_size(-100, 3, 2), now);
    let later = filed(&tickets, &spec, &of_size(-100, 4, 2), now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, later), None, "the tie went to the earlier");
    assert_eq!(stands(&tickets, six), None, "a larger one waits on");
    assert_eq!(stands(&tickets, first), None, "the first one does not fit");
    assert_eq!(spec.pool().booked.get(), 1, "the turn books its part");
    assert!(spec.pool().waits.get(), "tickets wait still");

    let again = Asked {
        ticket: Some(two),
        ..of_size(-100, two, 2)
    };
    let part = again.part;
    let passed = tickets.admit(&again, spec.pool(), &spec, now);
    let booked = Some((part, 1));
    assert_eq!(passed, Admitted::Passed { booked });
    assert_eq!(
        ended(spec.pool()),
        [(-100, TicketEnd::Turn, Duration::ZERO)]
    );
}

#[test]
fn the_earliest_ticket_that_fits_waits_behind_a_smaller_one() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let six = filed(&tickets, &spec, &of_size(-100, 1, 6), now);
    let two = filed(&tickets, &spec, &of_size(-100, 2, 2), now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smaller one");
    assert_eq!(stands(&tickets, six), None, "the earliest waits on");

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&tickets, six),
        Some(Wait::Now),
        "nothing smaller waits"
    );
}

#[test]
fn a_pass_gives_turns_from_the_smallest_up_while_room_lasts() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let six = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let two = filed(&tickets, &spec, &of_size(-100, 3, 2), now);
    let four = filed(&tickets, &spec, &of_size(-100, 4, 4), now);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now));
    assert_eq!(stands(&tickets, four), Some(Wait::Now));
    assert_eq!(stands(&tickets, six), None, "the room went twice");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().booked.get(), 2);
}

#[test]
fn an_order_of_one_ticket_goes_by_arrival_and_leaves_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let lone = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    assert!(!none_by_size(&tickets), "it waits by size");

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now), "by arrival");
    assert_eq!(looks(&spec), 0, "nothing to choose among");
    assert!(none_by_size(&tickets), "it left the order by size");
}

#[test]
fn a_tickets_size_is_its_tokens_left_to_prefill_where_its_part_states_them() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let left = |seed, tokens, uncached| Asked {
        part: Part {
            tokens,
            uncached,
            output: 0,
        },
        ..asked(-100, seed)
    };
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let whole = filed(&tickets, &spec, &of_size(-100, 2, 3), now);
    let long = filed(&tickets, &spec, &left(3, 8, 2), now);
    let short = filed(&tickets, &spec, &left(4, 4, 3), now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, long), Some(Wait::Now), "two left");
    assert_eq!(stands(&tickets, whole), None);
    assert_eq!(stands(&tickets, short), None);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&tickets, whole),
        Some(Wait::Now),
        "three, and earlier"
    );
    assert_eq!(stands(&tickets, short), None, "three left, and later");
    assert_eq!(stands(&tickets, first), None);
}

#[test]
fn a_pass_reads_the_32_smallest_tickets_of_the_band_and_no_more() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    for seed in 1..=40_u32 {
        let unlike = of_size(-100, seed.into(), 8 * FITS + seed);
        filed(&tickets, &spec, &unlike, now);
    }
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(looks(&spec) - looked, 32, "one look a ticket");
    assert_eq!(spec.pool().booked.get(), 0, "none of them fits");
}

#[test]
fn a_ticket_that_states_a_part_found_too_large_gets_no_look() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let small = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    let alike: Vec<u64> = (2..=6)
        .map(|seed| filed(&tickets, &spec, &large(-100, seed), now))
        .collect();
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    for id in alike {
        assert_eq!(stands(&tickets, id), None, "it does not fit");
    }
    // The small one, and the first of the five: the four behind it state
    // its part. The read held six tickets, so no second read follows.
    assert_eq!(looks(&spec) - looked, 2);
}

#[test]
fn a_ticket_of_another_part_is_looked_at_behind_one_found_too_large() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let left = |seed, tokens, uncached| Asked {
        part: Part {
            tokens,
            uncached,
            output: 0,
        },
        ..asked(-100, seed)
    };
    let long = filed(&tickets, &spec, &left(1, 8 * FITS, 1), now);
    let short = filed(&tickets, &spec, &left(2, 4, 3), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, long), None, "its prompt does not fit");
    assert_eq!(stands(&tickets, short), Some(Wait::Now), "it fits");
    assert_eq!(looks(&spec) - looked, 2, "one look each");
}

#[test]
fn a_pass_is_read_again_while_a_ticket_took_its_turn() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small: Vec<u64> = (2..=35)
        .map(|seed| filed(&tickets, &spec, &of_size(-100, seed, 2), now))
        .collect();
    let looked = looks(&spec);

    spec.pool().free.set(34);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    for id in small {
        assert_eq!(stands(&tickets, id), Some(Wait::Now), "it fits");
    }
    assert_eq!(stands(&tickets, first), None, "it does not fit");
    // 32 looks, then the two behind them and the large one. That second read held three tickets,
    // every one that waited: no third read follows.
    assert_eq!(looks(&spec) - looked, 35);
}

#[test]
fn a_read_behind_a_turn_looks_at_the_tickets_that_came_into_reach_alone() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let small = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    for seed in 2..=33_u32 {
        let unlike = of_size(-100, seed.into(), 8 * FITS + seed);
        filed(&tickets, &spec, &unlike, now);
    }
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(spec.pool().booked.get(), 1, "no other one fits");
    assert_eq!(looks(&spec) - looked, 33, "32, and the one that came");
}

#[test]
fn beyond_its_32_smallest_the_bands_earliest_ticket_is_tried() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let earliest = filed(&tickets, &spec, &of_size(-100, 1, FITS), now);
    let smaller: Vec<u64> = (2..=33)
        .map(|seed| {
            let part = Part {
                tokens: 8 * FITS,
                uncached: 1,
                output: 0,
            };
            let arrival = Asked {
                part,
                ..asked(-100, seed)
            };
            filed(&tickets, &spec, &arrival, now)
        })
        .collect();
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(looks(&spec) - looked, 1, "the 32 smallest state one part");
    assert_eq!(stands(&tickets, earliest), Some(Wait::Now), "by arrival");
    for id in smaller {
        assert_eq!(stands(&tickets, id), None, "its prompt does not fit");
    }
    assert_eq!(spec.pool().booked.get(), 1, "the earliest one's part");
}

#[test]
fn nobody_passes_a_starved_ticket() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "the first one is starved");
    assert_eq!(stands(&tickets, first), None, "and it does not fit");
    assert_eq!(looks(&spec), looked, "no look is taken behind it");

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "not starved yet");
}

#[test]
fn no_lower_band_goes_where_no_ticket_of_the_first_band_fits() {
    let both = [
        ((-50, -50), QueueOrder::SmallestFirst),
        ((-100, -100), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&both);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = filed(&tickets, &spec, &large(-50, 1), now);
    let lower = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lower), None, "the higher band waits");
    assert_eq!(stands(&tickets, higher), None);
    assert_eq!(looks(&spec) - looked, 1, "the first band's one ticket");
}

#[test]
fn behind_a_turn_by_arrival_the_next_band_goes_by_size() {
    let both = [
        ((-50, -50), QueueOrder::SmallestFirst),
        ((-100, -100), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&both);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = filed(&tickets, &spec, &of_size(-50, 1, 2), now);
    let first = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let second = filed(&tickets, &spec, &of_size(-100, 3, 6), now);
    let small = filed(&tickets, &spec, &of_size(-100, 4, 2), now);

    spec.pool().free.set(3);
    spec.pool().loses.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, higher), Some(Wait::Now), "by arrival");
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "the next one");
    assert_eq!(stands(&tickets, second), None, "no room is left for it");
}

#[test]
fn a_booking_lost_behind_a_pass_is_not_tried_again_by_arrival() {
    let both = [
        ((-50, -50), QueueOrder::SmallestFirst),
        ((-100, -100), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&both);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = filed(&tickets, &spec, &of_size(-50, 1, 2), now);
    let first = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let second = filed(&tickets, &spec, &of_size(-100, 3, 6), now);
    let small = filed(&tickets, &spec, &of_size(-100, 4, 2), now);
    let waiting = [higher, first, second, small];
    let turned = || waiting.map(|id| stands(&tickets, id) == Some(Wait::Now));

    spec.pool().loses.set(2);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turned(), [false; 4], "no turn by arrival behind it");
    assert_eq!(spec.pool().booked.get(), 0);

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turned(), [true, true, false, true], "each band by size");
    assert_eq!(spec.pool().booked.get(), 3);
}

#[test]
fn nobody_passes_a_starved_ticket_behind_an_older_leaders_number() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let half = AGE / 2;
    let starved = filed(&tickets, &spec, &under_a_term(large(-100, 1)), now);
    let came_back = Asked {
        ticket: Some(OLDER),
        ..under_a_term(large(-100, 2))
    };
    let first = filed(&tickets, &spec, &came_back, now + half);
    assert_eq!(first, OLDER, "it keeps its number, ahead of the other");
    let small = under_a_term(of_size(-100, 3, 2));
    let small = filed(&tickets, &spec, &small, now + half);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    for id in [first, starved, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes the second");
    }
    assert_eq!(looks(&spec), looked, "no pass by size runs");

    spec.pool().free.set(0);
    tickets.give_up(first, &spec, now + half);
    spec.pool().free.set(1);
    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "by size again");
    assert_eq!(stands(&tickets, starved), None, "it does not fit");
}

#[test]
fn an_older_leaders_number_with_no_ticket_behind_it_is_filed_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let came_back = Asked {
        ticket: Some(OLDER),
        ..under_a_term(large(-100, 1))
    };
    let first = filed(&tickets, &spec, &came_back, now);
    let small = under_a_term(of_size(-100, 2, 2));
    let small = filed(&tickets, &spec, &small, now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, first), None, "it does not fit");
}

#[test]
fn nobody_passes_a_starved_ticket_behind_a_number_past_the_wrap() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let half = AGE / 2;
    // The next number that the file mints is its term's last.
    tickets.file.lock().issued = (1 << LeaseId::MINTED_UNDER) - 2;
    let starved = filed(&tickets, &spec, &under_a_term(large(-100, 1)), now);
    let first = under_a_term(large(-100, 2));
    let first = filed(&tickets, &spec, &first, now + half);
    assert!(first < starved, "the count wrapped: it stands ahead");
    let small = under_a_term(of_size(-100, 3, 2));
    let small = filed(&tickets, &spec, &small, now + half);
    assert!(small < starved, "it stands ahead of it too");
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    for id in [first, starved, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes the last");
    }
    assert_eq!(looks(&spec), looked, "no pass by size runs");
}

#[test]
fn a_ticket_that_leaves_is_read_by_no_later_pass() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let gone: Vec<u64> = (2..=33)
        .map(|seed| filed(&tickets, &spec, &of_size(-100, seed, 1), now))
        .collect();
    let two = filed(&tickets, &spec, &of_size(-100, 34, 2), now);
    for id in gone {
        tickets.give_up(id, &spec, now);
    }

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "it waits still");
    assert_eq!(stands(&tickets, first), None, "it does not fit");
}

#[test]
fn the_close_takes_every_ticket_out_of_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    filed(&tickets, &spec, &large(-100, 1), now);
    filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    assert!(!none_by_size(&tickets), "two wait by size");

    assert_eq!(tickets.close(&spec, now), Some(2));
    assert!(none_by_size(&tickets), "none waits behind the close");
}

#[test]
fn an_unstaffed_pools_turns_take_every_ticket_out_of_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);

    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, small), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 0, "nothing is booked");
    assert!(none_by_size(&tickets), "both left the order by size");
}

#[test]
fn an_unlisted_pools_one_turn_takes_its_ticket_out_of_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);

    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "by arrival");
    assert_eq!(stands(&tickets, small), None, "one turn a pass");
    assert!(!none_by_size(&tickets), "the small one waits by size");

    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now));
    assert!(none_by_size(&tickets), "both left the order by size");
}

#[test]
fn a_ticket_with_no_record_leaves_the_order_by_size_by_its_number() {
    let mut order = Order::default();
    for (id, tokens) in [(1, 6), (2, 2)] {
        let arrival = of_size(-100, id, tokens);
        let key = (Reverse(-100), id);
        order.join(key, &arrival);
        order.sized(key, arrival.part, &mut None);
    }

    order.leave_first(None);
    let waits = |order: &Order| order.by_size().is_some_and(|by_size| !by_size.is_empty());
    assert!(waits(&order), "the second one waits by size");
    order.leave_first(None);
    assert!(!waits(&order), "both left by their numbers");
}

#[test]
fn an_arrival_is_chosen_by_its_size_behind_its_filing() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let six = filed(&tickets, &spec, &of_size(-100, 2, 6), now);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, six), Some(Wait::Now));

    let small = filed(&tickets, &spec, &of_size(-100, 3, 2), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, first), None, "the first one waits on");
    assert_eq!(spec.pool().booked.get(), 2);
}

#[test]
fn a_look_whose_room_went_books_nothing_and_the_pass_goes_on() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let two = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let four = filed(&tickets, &spec, &of_size(-100, 3, 4), now);

    spec.pool().free.set(1);
    spec.pool().loses.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), None, "its booking found no room");
    assert_eq!(stands(&tickets, four), Some(Wait::Now), "the next one");
    assert_eq!(stands(&tickets, first), None);
}

#[test]
fn a_band_of_another_order_is_not_read_by_size() {
    let mixed = [
        ((-100, -100), QueueOrder::Fifo),
        ((-50, -50), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&mixed);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "it waits behind the first");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(looks(&spec), looked, "`fifo` takes no look at a turn");
}

#[test]
fn a_band_by_tenant_stands_beside_a_band_by_size() {
    let mixed = [
        ((-100, -100), QueueOrder::TenantFair),
        ((-50, -50), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&mixed);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let lined = filed(&tickets, &spec, &large(-100, 1), now);
    assert!(none_by_size(&tickets), "the tenants' band files by no size");
    let first = filed(&tickets, &spec, &large(-50, 2), now);
    let small = filed(&tickets, &spec, &of_size(-50, 3, 2), now);
    {
        let file = tickets.file.lock();
        let held = file.held.get(ADMISSION).expect("the admission's tickets");
        let order = held.orders.get(MODEL).expect("the model's order");
        let by_size = order.by_size().map(|by_size| by_size.len());
        assert_eq!(by_size, Some(2), "the band by size alone");
        assert!(order.tenants.is_some(), "the tenants' ticket joined a line");
    }

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, first), None, "its prompt does not fit");
    assert_eq!(stands(&tickets, lined), None, "the lower band waits");
}

#[test]
fn a_pushed_spec_that_says_the_word_orders_the_tickets_on_file() {
    let fifo = ordering(&[((-100, -100), QueueOrder::Fifo)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), fifo.pool(), &fifo, now));
    let six = held(tickets.admit(&of_size(-100, 2, 6), fifo.pool(), &fifo, now));
    let two = held(tickets.admit(&of_size(-100, 3, 2), fifo.pool(), &fifo, now));

    let spec = smallest_first().later();
    tickets.pushing().applied(&spec, now);
    for id in [first, six, two] {
        assert_eq!(stands(&tickets, id), None, "it keeps its place");
    }

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, six), None);
    assert_eq!(stands(&tickets, first), None);
}

#[test]
fn a_pushed_spec_files_no_ticket_by_size_ahead_of_one_that_waited_longer() {
    for behind in [AGE / 2, Duration::from_micros(500)] {
        let fifo = ordering(&[((-100, -100), QueueOrder::Fifo)]);
        let (tickets, now) = (Tickets::default(), Instant::now());
        let first = large(-100, 1);
        let first = held(tickets.admit(&first, fifo.pool(), &fifo, now + behind));
        let starved = held(tickets.admit(&large(-100, 2), fifo.pool(), &fifo, now));
        let small = of_size(-100, 3, 2);
        let small = held(tickets.admit(&small, fifo.pool(), &fifo, now + behind));

        let spec = smallest_first().later();
        tickets.pushing().applied(&spec, now + behind);
        let looked = looks(&spec);

        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
        for id in [first, starved, small] {
            assert_eq!(stands(&tickets, id), None, "nobody passes the second");
        }
        assert_eq!(looks(&spec), looked, "no pass by size runs");
    }
}

#[test]
fn a_filing_counts_its_wait_from_no_earlier_than_the_ticket_ahead() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let later = Duration::from_millis(2);
    let first = filed(&tickets, &spec, &large(-100, 1), now + later);
    let second = filed(&tickets, &spec, &large(-100, 2), now);
    let small = filed(&tickets, &spec, &of_size(-100, 3, 2), now + later);
    let ordered = |id| {
        let file = tickets.file.lock();
        file.tickets.get(&id).map(|ticket| ticket.ordered)
    };
    let issued = |id| {
        let file = tickets.file.lock();
        file.tickets.get(&id).map(|ticket| ticket.issued)
    };
    assert_eq!(ordered(first), Some(now + later));
    assert_eq!(ordered(second), ordered(first), "raised to the one ahead");
    assert_eq!(issued(second), Some(now), "original issue preserved");
    tickets.give_up(first, &spec, now + later);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + later + AGE);
    for id in [second, small] {
        assert_eq!(
            stands(&tickets, id),
            None,
            "head reached half timeout from its raised ordering instant"
        );
    }
    assert_eq!(looks(&spec), looked, "no pass by size runs");

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, small),
        Some(Wait::Now),
        "head has 498 ms of ordering age so small passes"
    );
}

#[test]
fn nobody_passes_a_ticket_that_waited_half_its_wait_with_no_threshold() {
    let own = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::SmallestFirst,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([own]),
        largest: Cell::new(FITS),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let half = Duration::from_millis(500);

    spec.pool().free.set(1);
    tickets.reported(&spec, now + half);
    assert_eq!(stands(&tickets, small), None, "at half timeout no passing");
    assert_eq!(stands(&tickets, first), None, "head does not fit");

    tickets.reported(&spec, now + half - Duration::from_millis(1));
    assert_eq!(
        stands(&tickets, small),
        Some(Wait::Now),
        "under half timeout small passes even without starvation_threshold_ms"
    );
}

#[test]
fn a_turn_of_the_pass_that_leaves_a_ticket_not_filed_by_size_first_ends_it() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first_id = (2 << LeaseId::MINTED_UNDER) | 1;
    let mid_id = (2 << LeaseId::MINTED_UNDER) | 5;
    let first = filed(
        &tickets,
        &spec,
        &Asked {
            ticket: Some(first_id),
            ..under_a_term(of_size(-100, 1, 2))
        },
        now,
    );
    let small_tail = filed(&tickets, &spec, &under_a_term(of_size(-100, 2, 3)), now);
    let unfiled = filed(
        &tickets,
        &spec,
        &Asked {
            ticket: Some(mid_id),
            ..under_a_term(of_size(-100, 3, 8))
        },
        now,
    );
    assert_eq!((first, unfiled), (first_id, mid_id));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "smallest goes");
    assert_eq!(
        stands(&tickets, unfiled),
        Some(Wait::Now),
        "pass stops when unfiled ticket becomes first, so it goes by arrival"
    );
    assert_eq!(stands(&tickets, small_tail), None, "waits behind unfiled");
}

#[test]
fn a_reversed_clock_keeps_original_start_for_starvation_and_wait() {
    let upper = BandTerms {
        bands: (-50, -50),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    };
    let lower = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 999,
        queue_size: 64,
        queue_order: QueueOrder::SmallestFirst,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([upper, lower]),
        largest: Cell::new(FITS),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let skew = Duration::from_millis(2);
    let first = filed(&tickets, &spec, &large(-100, 1), now + skew);
    let second = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    tickets.give_up(first, &spec, now + skew);
    let high = filed(
        &tickets,
        &spec,
        &of_size(-50, 3, 2),
        now + Duration::from_millis(10),
    );

    spec.pool().free.set(1);
    tickets.reported(&spec, now + Duration::from_millis(999));
    assert_eq!(
        stands(&tickets, second),
        Some(Wait::Now),
        "999 ms threshold must fire before 1000 ms deadline despite 2 ms clock skew"
    );
    assert_eq!(stands(&tickets, high), None);

    let spec = smallest_first();
    spec.pool().sought.set((true, false));
    let tickets = Tickets::default();
    let first = filed(&tickets, &spec, &large(-100, 1), now + skew);
    let second = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    tickets.sought(second, spec.pool(), -100, now);
    tickets.give_up(first, &spec, now + skew);
    let waited = Duration::from_millis(300);
    let at_turn = now + waited;
    spec.pool().free.set(1);
    tickets.reported(&spec, at_turn);
    let passed = tickets.admit(
        &Asked {
            ticket: Some(second),
            ..asked(-100, second)
        },
        spec.pool(),
        &spec,
        at_turn,
    );
    assert!(matches!(passed, Admitted::Passed { .. }));
    assert_eq!(
        spec.pool().carried.borrow().first().map(|c| c.waited),
        Some(waited),
        "smallest-first preemption wait budget uses original arrival"
    );
}

fn aged_entry(bands: (i32, i32), queue_order: QueueOrder) -> BandTerms {
    BandTerms {
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        ..entry(bands, queue_order)
    }
}

fn aged_smallest_first() -> Spec {
    let pool = Pool {
        entries: BandEntries::of([aged_entry((-100, -100), QueueOrder::SmallestFirst)]),
        largest: Cell::new(u32::MAX),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn next_turned(tickets: &Tickets, ids: &[u64], seen: &mut Vec<u64>) -> u64 {
    let found: Vec<u64> = ids
        .iter()
        .copied()
        .filter(|id| !seen.contains(id) && stands(tickets, *id) == Some(Wait::Now))
        .collect();
    assert_eq!(found.len(), 1, "expected one new turn, got {found:?}");
    seen.push(found[0]);
    found[0]
}

#[test]
fn aged_smallest_first_interleaves_short_requests_instead_of_fifo_collapse() {
    let spec = aged_smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let young = now + Duration::from_millis(400);
    let e1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), now);
    let e2 = filed(&tickets, &spec, &of_size(-100, 2, 20_000), now);
    let e3 = filed(&tickets, &spec, &of_size(-100, 3, 20_000), now);
    let m_aged1 = filed(&tickets, &spec, &of_size(-100, 4, 500), now);
    let e4 = filed(&tickets, &spec, &of_size(-100, 5, 20_000), now);
    let m_aged2 = filed(&tickets, &spec, &of_size(-100, 6, 600), now);
    let m_young1 = filed(&tickets, &spec, &of_size(-100, 7, 400), young);
    let m_young2 = filed(&tickets, &spec, &of_size(-100, 8, 450), young);
    let m_young3 = filed(&tickets, &spec, &of_size(-100, 9, 500), young);
    let m_young4 = filed(&tickets, &spec, &of_size(-100, 10, 550), young);
    let all = [
        e1, e2, e3, m_aged1, e4, m_aged2, m_young1, m_young2, m_young3, m_young4,
    ];

    let mut seen = Vec::new();
    let mut order = Vec::new();
    let mut aged_flags = Vec::new();
    for slot in 1..=all.len() as u32 {
        spec.pool().free.set(slot);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
        let turned = next_turned(&tickets, &all, &mut seen);
        order.push(turned);
        assert_eq!(tickets.reserved_room(turned, GatewayId::LOCAL), None);
        aged_flags.push(tickets.file.lock().tickets[&turned].counts == Counts::Aged);
    }
    assert_eq!(
        order,
        vec![e1, m_young1, m_young2, m_aged1, e2, m_young3, m_young4, m_aged2, e3, e4],
        "aged tickets interleave 1:3 with smallest-first instead of collapsing to FIFO"
    );
    assert_eq!(
        aged_flags,
        vec![true, false, false, false, true, false, false, false, true, true]
    );

    let batch = aged_smallest_first();
    let tickets = Tickets::default();
    let b_e1 = filed(&tickets, &batch, &of_size(-100, 11, 20_000), now);
    let b_e2 = filed(&tickets, &batch, &of_size(-100, 12, 20_000), now);
    let b_e3 = filed(&tickets, &batch, &of_size(-100, 13, 20_000), now);
    let b_m1 = filed(&tickets, &batch, &of_size(-100, 14, 400), young);
    let b_m2 = filed(&tickets, &batch, &of_size(-100, 15, 450), young);
    let b_m3 = filed(&tickets, &batch, &of_size(-100, 16, 500), young);
    let b_m4 = filed(&tickets, &batch, &of_size(-100, 17, 550), young);
    batch.pool().free.set(5);
    wake(&tickets, ADMISSION, MODEL, batch.pool(), now + AGE);
    for id in [b_e1, b_m1, b_m2, b_m3, b_e2] {
        assert_eq!(stands(&tickets, id), Some(Wait::Now));
    }
    for id in [b_e3, b_m4] {
        assert_eq!(stands(&tickets, id), None);
    }
}

#[test]
fn half_timeout_without_threshold_also_interleaves_instead_of_fifo_collapse() {
    let spec = smallest_first();
    spec.pool().largest.set(u32::MAX);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let young = now + Duration::from_millis(400);
    let e1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), now);
    let e2 = filed(&tickets, &spec, &of_size(-100, 2, 20_000), now);
    let m1 = filed(&tickets, &spec, &of_size(-100, 3, 400), young);
    let m2 = filed(&tickets, &spec, &of_size(-100, 4, 450), young);
    let m3 = filed(&tickets, &spec, &of_size(-100, 5, 500), young);
    let m4 = filed(&tickets, &spec, &of_size(-100, 6, 550), young);
    let all = [e1, e2, m1, m2, m3, m4];

    let mut seen = Vec::new();
    let mut order = Vec::new();
    for slot in 1..=all.len() as u32 {
        spec.pool().free.set(slot);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
        order.push(next_turned(&tickets, &all, &mut seen));
    }
    assert_eq!(
        order,
        vec![e1, m1, m2, m3, e2, m4],
        "half-timeout bound without starvation_threshold_ms interleaves 1:3"
    );
}

#[test]
fn aged_large_request_is_never_starved_under_continuous_small_stream() {
    let spec = aged_smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let e1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), now);
    let e2 = filed(&tickets, &spec, &of_size(-100, 2, 20_000), now);
    let e3 = filed(&tickets, &spec, &of_size(-100, 3, 20_000), now);

    let mut all = vec![e1, e2, e3];
    let mut seen = Vec::new();
    let mut elephant_turns = Vec::new();
    for step in 1..=12_u32 {
        let at = now + AGE + Duration::from_millis(u64::from(step));
        let mouse = filed(
            &tickets,
            &spec,
            &of_size(-100, u64::from(100 + step), 100),
            at,
        );
        all.push(mouse);
        spec.pool().free.set(step);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), at);
        let turned = next_turned(&tickets, &all, &mut seen);
        if [e1, e2, e3].contains(&turned) {
            elephant_turns.push((step, turned));
        }
    }
    assert_eq!(
        elephant_turns,
        vec![(1, e1), (5, e2), (9, e3)],
        "aged elephants must advance every 4 turns under an unbounded stream of small requests"
    );
    for (id, step) in [(e1, 1), (e2, 5), (e3, 9)] {
        let at = now + AGE + Duration::from_millis(step);
        let take = Asked {
            ticket: Some(id),
            ..of_size(-100, id, 20_000)
        };
        let passed = tickets.admit(&take, spec.pool(), &spec, at);
        assert!(matches!(passed, Admitted::Passed { booked: Some(_) }));
    }
    let aged_ends: Vec<_> = ended(spec.pool())
        .into_iter()
        .map(|(_, end, _)| end)
        .collect();
    assert_eq!(aged_ends, vec![TicketEnd::Aged; 3]);
}

#[test]
fn normal_load_below_threshold_is_unchanged_and_resets_interleave_budget() {
    let spec = aged_smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let e1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), now);
    let m1 = filed(&tickets, &spec, &of_size(-100, 2, 400), now);
    let m2 = filed(&tickets, &spec, &of_size(-100, 3, 500), now);
    let under = now + AGE - Duration::from_millis(1);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, m1), Some(Wait::Now));
    assert_eq!(stands(&tickets, m2), Some(Wait::Now));
    assert_eq!(
        stands(&tickets, e1),
        None,
        "strict smallest-first before age"
    );

    let later = now + Duration::from_millis(400);
    let e2 = filed(&tickets, &spec, &of_size(-100, 4, 20_000), later);
    let m3 = filed(&tickets, &spec, &of_size(-100, 5, 300), later);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, e1), Some(Wait::Now), "e1 ages first");
    assert_eq!(stands(&tickets, m3), None);

    spec.pool().free.set(4);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, m3), Some(Wait::Now), "e2 not aged yet");
    assert_eq!(stands(&tickets, e2), None);

    let m4 = filed(&tickets, &spec, &of_size(-100, 6, 300), later + AGE);
    spec.pool().free.set(5);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), later + AGE);
    assert_eq!(
        stands(&tickets, e2),
        Some(Wait::Now),
        "budget reset during non-starved interval so e2 promotes immediately"
    );
    assert_eq!(stands(&tickets, m4), None);
}

#[test]
fn interleave_respects_limit_percent_and_falls_back_to_aged_head() {
    let entry = BandTerms {
        limit_percent: 50,
        ..aged_entry((-100, -100), QueueOrder::SmallestFirst)
    };
    let pool = Pool {
        entries: BandEntries::of([entry]),
        largest: Cell::new(u32::MAX),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().booked.set(2);
    let e1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), now);
    let e2 = filed(&tickets, &spec, &of_size(-100, 2, 20_000), now);
    let m1 = filed(&tickets, &spec, &of_size(-100, 3, 200), now);

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, e1), Some(Wait::Now), "whole ceiling");
    assert_eq!(
        stands(&tickets, e2),
        None,
        "second aged head waits for next starvation interval"
    );
    assert_eq!(stands(&tickets, m1), None, "cannot exceed limit_percent");
    assert_eq!(spec.pool().booked.get(), 3);

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(
        stands(&tickets, e2),
        Some(Wait::Now),
        "fallback whole ceiling in next interval"
    );
    assert_eq!(stands(&tickets, m1), None, "cannot exceed limit_percent");
    assert_eq!(spec.pool().booked.get(), 4);
}

#[test]
fn interleave_never_lets_young_lower_band_jump_ahead_of_higher_band() {
    let entries = [
        aged_entry((-100, -100), QueueOrder::SmallestFirst),
        BandTerms {
            starvation_threshold_ms: 0,
            ..aged_entry((-10, -10), QueueOrder::Fifo)
        },
    ];
    let make_spec = || {
        let pool = Pool {
            entries: BandEntries::of(entries),
            largest: Cell::new(u32::MAX),
            terms: Terms {
                queue_size: 64,
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };

    let spec = make_spec();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let young = now + Duration::from_millis(400);
    let younger = now + AGE + Duration::from_millis(400);
    let e1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), now);
    let e2 = filed(&tickets, &spec, &of_size(-100, 2, 20_000), now);
    let m_young = filed(&tickets, &spec, &of_size(-100, 3, 200), younger);
    let h1 = filed(&tickets, &spec, &of_size(-10, 4, 200), young);
    let h2 = filed(&tickets, &spec, &of_size(-10, 5, 200), young);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, e1), Some(Wait::Now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, h1),
        Some(Wait::Now),
        "higher band goes during aged cooldown"
    );
    assert_eq!(stands(&tickets, e2), None);
    assert_eq!(stands(&tickets, m_young), None);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(
        stands(&tickets, e2),
        Some(Wait::Now),
        "young mouse waits behind h2 while aged e2 promotes in next interval"
    );
    assert_eq!(stands(&tickets, m_young), None);
    spec.pool().free.set(4);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(
        stands(&tickets, h2),
        Some(Wait::Now),
        "higher band goes before young mouse"
    );
    assert_eq!(stands(&tickets, m_young), None);

    let spec = make_spec();
    let tickets = Tickets::default();
    let e1 = filed(&tickets, &spec, &of_size(-100, 11, 20_000), now);
    let e2 = filed(&tickets, &spec, &of_size(-100, 12, 20_000), now);
    let m_young = filed(&tickets, &spec, &of_size(-100, 13, 200), younger);
    let h0 = filed(&tickets, &spec, &of_size(-10, 10, 200), young);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, e1), Some(Wait::Now));
    assert_eq!(stands(&tickets, h0), None);
    assert!(tickets.give_up(h0, &spec, now + AGE));
    spec.pool().free.set(2);
    let h_arr = tickets.admit(&of_size(-10, 14, 200), spec.pool(), &spec, now + AGE);
    assert!(
        matches!(
            h_arr,
            Admitted::Arrived {
                booked: Some(_),
                ..
            }
        ),
        "higher arrival passes during aged cooldown: {h_arr:?}"
    );
    spec.pool().free.set(3);
    let h_arr2 = tickets.admit(&of_size(-10, 15, 200), spec.pool(), &spec, now + AGE + AGE);
    assert!(matches!(h_arr2, Admitted::Held { .. }));
    assert_eq!(
        stands(&tickets, e2),
        Some(Wait::Now),
        "aged e2 goes ahead of h_arr2 in next interval"
    );
    assert_eq!(
        stands(&tickets, m_young),
        None,
        "young mouse must not steal from higher arrival"
    );

    let spec = make_spec();
    let tickets = Tickets::default();
    let e1 = filed(&tickets, &spec, &of_size(-100, 21, 20_000), now);
    let e2 = filed(&tickets, &spec, &of_size(-100, 22, 20_000), now);
    let m_aged = filed(&tickets, &spec, &of_size(-100, 23, 200), now);
    let h1 = filed(&tickets, &spec, &of_size(-10, 24, 200), young);
    let h2 = filed(&tickets, &spec, &of_size(-10, 25, 200), young);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, e1), Some(Wait::Now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, h1),
        Some(Wait::Now),
        "higher band goes while aged cooldown is active"
    );
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(
        stands(&tickets, m_aged),
        Some(Wait::Now),
        "aged smaller ticket interleaves in next interval"
    );
    assert!(tickets.reserved_room(m_aged, GatewayId::LOCAL).is_some());
    spec.pool().free.set(4);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(
        stands(&tickets, h2),
        Some(Wait::Now),
        "aged smaller interleave also starts cooldown so higher band goes next"
    );
    spec.pool().free.set(5);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        now + AGE + AGE + AGE,
    );
    assert_eq!(stands(&tickets, e2), Some(Wait::Now));
}

#[test]
fn fits_behind_caps_interleaved_arrivals_behind_an_unfitting_aged_head() {
    let aged = aged_smallest_first();
    aged.pool().largest.set(FITS);
    for (label, spec) in [
        ("half-timeout", smallest_first()),
        ("starvation-threshold", aged),
    ] {
        let (tickets, now) = (Tickets::default(), Instant::now());
        let e0 = filed(&tickets, &spec, &of_size(-100, 1, 4), now);
        let e1 = filed(&tickets, &spec, &large(-100, 2), now);

        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
        assert_eq!(stands(&tickets, e0), Some(Wait::Now), "{label}: e0");
        assert_eq!(stands(&tickets, e1), None, "{label}: e1");

        let mut arrivals = Vec::new();
        for step in 1..=4_u32 {
            spec.pool().free.set(1 + step);
            let id = filed(
                &tickets,
                &spec,
                &of_size(-100, u64::from(10 + step), 2),
                now + AGE,
            );
            arrivals.push(stands(&tickets, id));
        }
        assert_eq!(
            arrivals,
            vec![Some(Wait::Now), Some(Wait::Now), Some(Wait::Now), None],
            "{label}: at most 3 small arrivals pass before waiting on the unfitting aged head"
        );
    }
}

#[test]
fn half_timeout_turn_resets_interleave_credits_for_young_successor() {
    let make_spec = || {
        let entry = BandTerms {
            queue_timeout_ms: 1_000,
            starvation_threshold_ms: 900,
            ..entry((-100, -100), QueueOrder::SmallestFirst)
        };
        let pool = Pool {
            entries: BandEntries::of([entry]),
            largest: Cell::new(u32::MAX),
            terms: Terms {
                queue_size: 64,
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };
    let t0 = Instant::now();
    let t300 = t0 + Duration::from_millis(300);
    let t500 = t0 + Duration::from_millis(500);
    let t800 = t0 + Duration::from_millis(800);

    let spec = make_spec();
    let tickets = Tickets::default();
    let a = filed(&tickets, &spec, &of_size(-100, 1, 20_000), t0);
    let b = filed(&tickets, &spec, &of_size(-100, 2, 20_000), t300);
    let s = filed(&tickets, &spec, &of_size(-100, 3, 400), t300);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t500);
    assert_eq!(stands(&tickets, a), Some(Wait::Now));
    assert_eq!(stands(&tickets, b), None);
    assert_eq!(stands(&tickets, s), None);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t800);
    assert_eq!(
        stands(&tickets, b),
        Some(Wait::Now),
        "young successor reset credits at t500 so b goes ahead of s at t800"
    );
    assert_eq!(stands(&tickets, s), None);

    let spec = make_spec();
    let tickets = Tickets::default();
    let a = filed(&tickets, &spec, &of_size(-100, 11, 20_000), t0);
    let b = filed(&tickets, &spec, &of_size(-100, 12, 20_000), t300);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t500);
    assert_eq!(stands(&tickets, a), Some(Wait::Now));
    assert_eq!(stands(&tickets, b), None);
    let s = filed(&tickets, &spec, &of_size(-100, 13, 400), t800);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t800);
    assert_eq!(
        stands(&tickets, b),
        Some(Wait::Now),
        "singleton young successor also reset credits at t500"
    );
    assert_eq!(stands(&tickets, s), None);
}

#[test]
fn drained_smallest_first_band_clears_interleave_credits_while_other_band_waits() {
    let t0 = Instant::now();
    let t1 = t0 + AGE;
    let t2 = t1 + AGE;

    let spec = ordering(&[
        ((-100, -100), QueueOrder::SmallestFirst),
        ((-10, -10), QueueOrder::SmallestFirst),
    ]);
    spec.pool().largest.set(u32::MAX);
    let tickets = Tickets::default();
    let a1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), t0);
    let a2 = filed(&tickets, &spec, &of_size(-100, 2, 20_000), t0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t1);
    assert_eq!(stands(&tickets, a1), Some(Wait::Now));
    assert_eq!(stands(&tickets, a2), None);
    let h1 = filed(&tickets, &spec, &of_size(-10, 3, 20_000), t1);
    tickets.give_up(a2, &spec, t1);
    let b1 = filed(&tickets, &spec, &of_size(-100, 4, 20_000), t1);
    let s1 = filed(&tickets, &spec, &of_size(-100, 5, 400), t1);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t2);
    assert_eq!(stands(&tickets, h1), Some(Wait::Now));
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t2);
    assert_eq!(
        stands(&tickets, b1),
        Some(Wait::Now),
        "cancelling last waiter in lower band cleared leftover credits"
    );
    assert_eq!(stands(&tickets, s1), None);

    let spec = ordering(&[
        ((-200, -200), QueueOrder::SmallestFirst),
        ((-100, -100), QueueOrder::SmallestFirst),
        ((-10, -10), QueueOrder::SmallestFirst),
    ]);
    spec.pool().largest.set(u32::MAX);
    let tickets = Tickets::default();
    let a1 = filed(&tickets, &spec, &of_size(-100, 11, 20_000), t0);
    let a2 = filed(&tickets, &spec, &of_size(-100, 12, 20_000), t0);
    let _low = filed(&tickets, &spec, &of_size(-200, 13, 20_000), t0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t1);
    assert_eq!(stands(&tickets, a1), Some(Wait::Now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t1);
    assert_eq!(stands(&tickets, a2), Some(Wait::Now));
    let h1 = filed(&tickets, &spec, &of_size(-10, 14, 20_000), t1);
    let b1 = filed(&tickets, &spec, &of_size(-100, 15, 20_000), t1);
    let s1 = filed(&tickets, &spec, &of_size(-100, 16, 400), t1);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t2);
    assert_eq!(stands(&tickets, h1), Some(Wait::Now));
    spec.pool().free.set(4);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t2);
    assert_eq!(
        stands(&tickets, b1),
        Some(Wait::Now),
        "draining a band by turn cleared leftover credits"
    );
    assert_eq!(stands(&tickets, s1), None);
}

#[test]
fn aged_cooldown_resets_stale_interleave_credits_for_young_successor_behind_higher_band() {
    let make = || {
        let entries = [
            BandTerms {
                bands: (0, 100),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 16,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -100),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 500,
                queue_size: 16,
                queue_order: QueueOrder::SmallestFirst,
                limit_percent: 100,
            },
        ];
        let pool = Pool {
            entries: BandEntries::of(entries).over([100, -100]),
            top: 100,
            largest: Cell::new(u32::MAX),
            terms: Terms {
                queue_size: 64,
                queue_timeout: Duration::from_secs(30),
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };

    let t0 = Instant::now();
    let t300 = t0 + Duration::from_millis(300);
    let t500 = t0 + AGE;
    let t1000 = t500 + AGE;

    let spec = make();
    let tickets = Tickets::default();
    let l1 = filed(&tickets, &spec, &of_size(-100, 1, 20_000), t0);
    let h1 = filed(&tickets, &spec, &of_size(100, 2, 100), t0);
    let l2 = filed(&tickets, &spec, &of_size(-100, 3, 20_000), t300);
    let s1 = filed(&tickets, &spec, &of_size(-100, 4, 400), t300);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t500);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));
    assert_eq!(stands(&tickets, h1), None);
    assert_eq!(stands(&tickets, l2), None);
    assert_eq!(stands(&tickets, s1), None);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t1000);
    assert_eq!(
        stands(&tickets, l2),
        Some(Wait::Now),
        "young successor reset interleave credits during cooldown so l2 goes ahead of smaller s1"
    );
    assert_eq!(stands(&tickets, s1), None);
    assert_eq!(stands(&tickets, h1), None);

    let spec = make();
    let tickets = Tickets::default();
    let l1 = filed(&tickets, &spec, &of_size(-100, 11, 20_000), t0);
    let l_aged = filed(&tickets, &spec, &of_size(-100, 12, 20_000), t0);
    let h1 = filed(&tickets, &spec, &of_size(100, 13, 100), t0);
    let l3 = filed(&tickets, &spec, &of_size(-100, 14, 20_000), t300);
    let s2 = filed(&tickets, &spec, &of_size(-100, 15, 400), t300);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t500);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));
    assert!(tickets.give_up(l_aged, &spec, t500 + Duration::from_millis(50)));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t1000);
    assert_eq!(
        stands(&tickets, l3),
        Some(Wait::Now),
        "exposing a young head mid-cooldown must also reset interleave credits before rejecting bypass"
    );
    assert_eq!(stands(&tickets, s2), None);
    assert_eq!(stands(&tickets, h1), None);
}
