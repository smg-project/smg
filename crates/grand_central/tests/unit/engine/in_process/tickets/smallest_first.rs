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
        order.sized(key, arrival.part, RequestScales::NONE, &mut None);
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

#[test]
fn request_scales_order_and_switch_dynamically_and_update_across_spec_push() {
    use crate::engine::framework::admission::{RequestScales, RequestTerms};

    struct ScaledRoom {
        inner: Pool,
        scales: RequestScales,
        tightest: Cell<RequestTerms>,
        req_room: Cell<f64>,
    }

    impl Room for ScaledRoom {
        fn holds(&self, band: i32) -> bool {
            self.inner.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            if band.is_some()
                && self.tightest.get().load_of(part.tokens, part.output) >= self.req_room.get()
            {
                return false;
            }
            self.inner.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            if self.tightest.get().load_of(part.tokens, part.output) >= self.req_room.get() {
                return false;
            }
            self.inner.candidate(part, pools, band)
        }
        fn measure(&self, _: i32) -> Measure {
            Measure {
                room: f64::INFINITY,
                request_room: self.req_room.get(),
                request_terms: self.tightest.get(),
                pool: 1,
                ..Measure::NONE
            }
        }
        fn request_scales(&self) -> RequestScales {
            self.scales
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.book(part, pools, Some(band))
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.inner.unbook(part, pools);
        }
        fn unstaffed(&self) -> bool {
            self.inner.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.inner.unlisted()
        }
        fn number(&self) -> u64 {
            self.inner.number()
        }
        fn waits(&self, any: bool) {
            self.inner.waits(any);
        }
        fn terms(&self) -> Terms {
            self.inner.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.inner.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.inner.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            self.inner.put_out(part, pools, band)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.inner.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.inner.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            None
        }
    }

    struct ScaledRooms {
        room: ScaledRoom,
        under: u64,
    }

    impl Rooms for ScaledRooms {
        type Room<'a> = &'a ScaledRoom;
        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == ADMISSION && model == MODEL).then_some(&self.room)
        }
        fn number(&self) -> u64 {
            self.under
        }
        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let prompt_only = RequestTerms {
        prompt: 1.0,
        output: 0.0,
    };
    let output_only = RequestTerms {
        prompt: 0.0,
        output: 1.0,
    };
    let mut both = RequestScales::NONE;
    both.push(prompt_only);
    both.push(output_only);

    let make = |scales, tightest, under| ScaledRooms {
        room: ScaledRoom {
            inner: Pool {
                entries: BandEntries::of([entry((-100, -100), QueueOrder::SmallestFirst)]),
                largest: Cell::new(u32::MAX),
                terms: Terms {
                    queue_size: 64,
                    ..TERMS
                },
                ..Pool::with_room(0)
            },
            scales,
            tightest: Cell::new(tightest),
            req_room: Cell::new(50.0),
        },
        under,
    };

    let spec = make(both, output_only, 0);
    let (tickets, now) = (Tickets::under(&spec), Instant::now());
    let ask = |seed, tokens, output| Asked {
        part: Part {
            tokens,
            uncached: 0,
            output,
        },
        ..asked(-100, seed)
    };
    let t_small_out = held(tickets.admit(&ask(1, 40, 10), &spec.room, &spec, now));
    let t_small_prompt = held(tickets.admit(&ask(2, 5, 30), &spec.room, &spec, now));
    let t_too_big = held(tickets.admit(&ask(3, 1, 60), &spec.room, &spec, now));

    // Output scale is tightest: t_small_out (output 10) goes first despite prompt 40.
    spec.room.inner.free.set(1);
    wake(&tickets, ADMISSION, MODEL, &spec.room, now);
    assert_eq!(stands(&tickets, t_small_out), Some(Wait::Now));
    assert_eq!(stands(&tickets, t_small_prompt), None);
    assert_eq!(stands(&tickets, t_too_big), None);

    // Switch tightest scale to prompt (room 50): t_too_big (prompt 1) now fits and beats prompt 5.
    spec.room.tightest.set(prompt_only);
    spec.room.inner.free.set(2);
    wake(&tickets, ADMISSION, MODEL, &spec.room, now);
    assert_eq!(stands(&tickets, t_too_big), Some(Wait::Now));
    assert_eq!(stands(&tickets, t_small_prompt), None);

    // Push a new spec with weighted scale 1*prompt + 4*output: re-indexes remaining waiters cleanly.
    let weighted = RequestTerms {
        prompt: 1.0,
        output: 4.0,
    };
    let mut next_scales = RequestScales::NONE;
    next_scales.push(weighted);
    let next = make(next_scales, weighted, 1);
    next.room.req_room.set(200.0);
    tickets.pushing().applied(&next, now);
    let t_cheaper = held(tickets.admit(&ask(4, 20, 5), &next.room, &next, now));
    next.room.inner.free.set(1);
    wake(&tickets, ADMISSION, MODEL, &next.room, now);
    assert_eq!(
        stands(&tickets, t_cheaper),
        Some(Wait::Now),
        "weighted 20+20=40 beats existing ticket 5+120=125 after spec push"
    );
    assert_eq!(stands(&tickets, t_small_prompt), None);
}

#[test]
fn smallest_first_clears_too_large_on_scale_switch_and_re_measure() {
    use crate::engine::framework::admission::{RequestScales, RequestTerms};

    struct SwitchingRoom {
        inner: Pool,
        scales: RequestScales,
        prompt_room: Cell<f64>,
        output_room: Cell<f64>,
        bumped: Cell<bool>,
    }

    impl SwitchingRoom {
        const PROMPT: RequestTerms = RequestTerms {
            prompt: 1.0,
            output: 0.0,
        };
        const OUTPUT: RequestTerms = RequestTerms {
            prompt: 0.0,
            output: 1.0,
        };

        fn fits_both(&self, part: Part) -> bool {
            f64::from(part.tokens) < self.prompt_room.get()
                && f64::from(part.output) < self.output_room.get()
        }
    }

    impl Room for SwitchingRoom {
        fn holds(&self, band: i32) -> bool {
            self.inner.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            if band.is_some() && !self.fits_both(part) {
                return false;
            }
            let ok = self.inner.book(part, pools, band);
            if ok && !self.bumped.replace(true) {
                self.prompt_room.set(80.0);
                self.output_room.set(60.0);
            }
            ok
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.fits_both(part) && self.inner.candidate(part, pools, band)
        }
        fn measure(&self, _: i32) -> Measure {
            let (p, o) = (self.prompt_room.get(), self.output_room.get());
            let (request_room, request_terms) = if p <= o {
                (p, Self::PROMPT)
            } else {
                (o, Self::OUTPUT)
            };
            Measure {
                room: f64::INFINITY,
                request_room,
                request_terms,
                pool: 1,
                ..Measure::NONE
            }
        }
        fn request_scales(&self) -> RequestScales {
            self.scales
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.book(part, pools, Some(band))
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.inner.unbook(part, pools);
        }
        fn unstaffed(&self) -> bool {
            self.inner.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.inner.unlisted()
        }
        fn number(&self) -> u64 {
            self.inner.number()
        }
        fn waits(&self, any: bool) {
            self.inner.waits(any);
        }
        fn terms(&self) -> Terms {
            self.inner.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.inner.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.inner.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            self.inner.put_out(part, pools, band)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.inner.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.inner.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            None
        }
    }

    struct SwitchingRooms(SwitchingRoom);

    impl Rooms for SwitchingRooms {
        type Room<'a> = &'a SwitchingRoom;
        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == ADMISSION && model == MODEL).then_some(&self.0)
        }
        fn number(&self) -> u64 {
            0
        }
        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let mut scales = RequestScales::NONE;
    scales.push(SwitchingRoom::PROMPT);
    scales.push(SwitchingRoom::OUTPUT);
    let spec = SwitchingRooms(SwitchingRoom {
        inner: Pool {
            entries: BandEntries::of([entry((-100, -100), QueueOrder::SmallestFirst)]),
            largest: Cell::new(u32::MAX),
            terms: Terms {
                queue_size: 64,
                ..TERMS
            },
            ..Pool::with_room(0)
        },
        scales,
        prompt_room: Cell::new(20.0),
        output_room: Cell::new(40.0),
        bumped: Cell::new(false),
    });
    let (tickets, now) = (Tickets::under(&spec), Instant::now());
    let ask = |seed, tokens, output| Asked {
        part: Part {
            tokens,
            uncached: 0,
            output,
        },
        ..asked(-100, seed)
    };
    let t1 = held(tickets.admit(&ask(1, 1, 45), &spec.0, &spec, now));
    let t2 = held(tickets.admit(&ask(2, 2, 1), &spec.0, &spec, now));
    let t3 = held(tickets.admit(&ask(3, 3, 55), &spec.0, &spec, now));

    spec.0.inner.free.set(2);
    wake(&tickets, ADMISSION, MODEL, &spec.0, now);
    assert_eq!(stands(&tickets, t2), Some(Wait::Now), "(2, 1) takes turn 1");
    assert_eq!(
        stands(&tickets, t1),
        Some(Wait::Now),
        "(1, 45) must take turn 2 after scale switch raises output room to 60"
    );
    assert_eq!(
        stands(&tickets, t3),
        None,
        "(3, 55) must wait behind now-fitting (1, 45)"
    );
}
