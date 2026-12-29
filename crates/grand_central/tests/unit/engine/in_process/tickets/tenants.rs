use super::*;
use crate::{document::spec::QueuePreemptible, engine::framework::admission::BandTerms};

const AGE: Duration = Duration::from_millis(500);

/// A part too large for the cases' rooms, which take eight tokens at most ([`fair`]).
const LARGE: Part = Part {
    tokens: 64,
    uncached: 0,
    output: 0,
};

const A: u64 = 0xA;
const B: u64 = 0xB;
const NONE: u64 = 0;

const BAND: i32 = -100;

fn ordered(entries: &[((i32, i32), QueueOrder)]) -> Spec {
    putting_out(entries, &[])
}

fn putting_out(entries: &[((i32, i32), QueueOrder)], rights: &[bool]) -> Spec {
    let listed = entries.iter().map(|&(bands, queue_order)| BandTerms {
        bands,
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order,
        limit_percent: 100,
    });
    let tops = entries.iter().map(|&((_, top), _)| top);
    let pool = Pool {
        entries: BandEntries::of(listed)
            .over(tops)
            .putting_out(rights.iter().map(|&right| (right, QueuePreemptible::Never))),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn fair() -> Spec {
    ordered(&[((BAND, BAND), QueueOrder::TenantFair)])
}

fn of_tenant(seed: u64, tenant: u64) -> Asked<'static> {
    Asked {
        tenant,
        ..asked(BAND, seed)
    }
}

fn large(seed: u64, tenant: u64) -> Asked<'static> {
    Asked {
        part: LARGE,
        ..of_tenant(seed, tenant)
    }
}

fn file_one(tickets: &Tickets, spec: &Spec, now: Instant, asked: Asked<'static>) -> u64 {
    held(tickets.admit(&asked, spec.pool(), spec, now))
}

/// Files a ticket at `now` for each arrival, in order, and answers their numbers. The looks of
/// those filings are counted off: a case counts the looks of the turns behind them.
fn filed<const N: usize>(
    tickets: &Tickets,
    spec: &Spec,
    now: Instant,
    arrivals: [Asked<'static>; N],
) -> [u64; N] {
    let ids = arrivals.map(|asked| file_one(tickets, spec, now, asked));
    spec.pool().looks.set(0);
    ids
}

fn filed_in_no_line(tickets: &Tickets, now: Instant, band: i32, seed: u64) -> u64 {
    let plain = ordered(&[]);
    held(tickets.admit(&asked(band, seed), plain.pool(), &plain, now))
}

/// `None` where the order keeps no rings.
fn lined(tickets: &Tickets) -> Option<usize> {
    let file = tickets.file.lock();
    let held = file.held.get(ADMISSION);
    let order = held.and_then(|held| held.orders.get(MODEL));
    let rings = order.and_then(|order| order.tenants.as_deref())?;
    Some(rings.len())
}

/// Opens room for one request and wakes the order: answers the ticket of `waiting` whose turn
/// came. The room is closed again and that ticket given up, which ends its booking.
fn next_turn(tickets: &Tickets, spec: &Spec, waiting: &[u64], now: Instant) -> Option<u64> {
    let pool = spec.pool();
    pool.free.set(1);
    wake(tickets, ADMISSION, MODEL, pool, now);
    pool.free.set(0);
    let turned = |id: &&u64| stands(tickets, **id) == Some(Wait::Now);
    let came: Vec<u64> = waiting.iter().filter(turned).copied().collect();
    assert!(came.len() <= 1, "room for one gave {came:?} their turns");
    let came = came.first().copied();
    if let Some(id) = came {
        tickets.give_up(id, spec, now);
    }
    came
}

fn ring(tickets: &Tickets) -> Option<Vec<u64>> {
    let file = tickets.file.lock();
    let held = file.held.get(ADMISSION);
    let order = held.and_then(|held| held.orders.get(MODEL));
    let rings = order.and_then(|order| order.tenants.as_deref())?;
    let mut ahead = [(0, 0); 64];
    let read = rings.read(BAND, 0, &mut ahead);
    Some(ahead.iter().take(read).map(|&(_, first)| first).collect())
}

#[test]
fn tenants_take_turns_one_ticket_a_turn() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [
        of_tenant(1, A),
        of_tenant(2, A),
        of_tenant(3, A),
        of_tenant(4, B),
    ];
    let [a1, a2, a3, b1] = filed(&tickets, &spec, now, asked);
    let mut waiting = vec![a1, a2, a3, b1];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &spec, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [a1, b1, a2, a3]);
}

#[test]
fn a_lone_ticket_takes_its_turn_by_arrival_and_leaves_its_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [lone] = filed(&tickets, &spec, now, [of_tenant(1, A)]);
    assert_eq!(lined(&tickets), Some(1), "it stands in its tenant's line");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now));
    assert_eq!(spec.pool().looks.get(), 0, "no pass for a lone ticket");
    assert_eq!(lined(&tickets).unwrap_or(0), 0, "it left its line");
}

#[test]
fn beside_an_order_that_gives_every_turn_a_lone_ticket_of_first_fit_runs_no_pass() {
    const OTHER: i32 = BAND + 50;
    let entries = [
        ((OTHER, OTHER), QueueOrder::FirstFit),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let [lone] = filed(&tickets, &spec, now, [asked(OTHER, 1)]);

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), None, "no room is free");
    assert_eq!(spec.pool().looks.get(), 0, "nothing to choose among");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now), "by arrival");
    assert_eq!(
        spec.pool().looks.get(),
        0,
        "a turn by arrival looks at none"
    );
}

#[test]
fn a_ticket_filed_under_entries_that_put_out_joins_its_tenants_line() {
    let spec = putting_out(&[((BAND, BAND), QueueOrder::TenantFair)], &[true]);
    assert!(spec.pool().entries.puts_out());
    let (tickets, now) = (Tickets::default(), Instant::now());
    let asked = [of_tenant(1, A), of_tenant(2, A), of_tenant(3, B)];
    let [a1, a2, b1] = filed(&tickets, &spec, now, asked);
    assert_eq!(lined(&tickets), Some(3), "each joined its line");
    let mut waiting = vec![a1, a2, b1];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &spec, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [a1, b1, a2]);
}

#[test]
fn a_tenant_whose_earliest_ticket_does_not_fit_keeps_its_place() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [large(1, A), of_tenant(2, A), of_tenant(3, B)];
    let [big, behind, other] = filed(&tickets, &spec, now, asked);
    let turned = |id: u64| stands(&tickets, id) == Some(Wait::Now);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!([big, behind, other].map(turned), [false, false, true]);
    assert_eq!(spec.pool().looks.get(), 2, "one look a tenant");
    assert_eq!(spec.pool().booked.get(), 1, "a place stands free");

    spec.pool().largest.set(LARGE.tokens);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!([big, behind].map(turned), [true, false], "the room is full");
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(turned(behind));
}

#[test]
fn the_requests_of_no_tenant_take_turns_as_one_tenant() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [of_tenant(1, NONE), of_tenant(2, NONE), of_tenant(3, A)];
    let [first, second, theirs] = filed(&tickets, &spec, now, asked);
    let mut waiting = vec![first, second, theirs];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &spec, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [first, theirs, second]);
}

#[test]
fn a_lone_tenant_takes_each_turn_that_its_tickets_fit() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [1, 2, 3, 4, 5].map(|seed| of_tenant(seed, A));
    let ids = filed(&tickets, &spec, now, asked);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let turned = ids.map(|id| stands(&tickets, id) == Some(Wait::Now));
    assert_eq!(turned, [true, true, true, false, false]);
    assert_eq!(spec.pool().looks.get(), 4, "three turns, and one look more");
    assert!(spec.pool().waits.get(), "tickets wait still");
}

#[test]
fn a_ticket_that_does_not_fit_is_looked_at_once_a_pass() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [
        large(1, A),
        of_tenant(2, B),
        of_tenant(3, B),
        of_tenant(4, B),
    ];
    let ids = filed(&tickets, &spec, now, asked);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let turned = ids.map(|id| stands(&tickets, id) == Some(Wait::Now));
    assert_eq!(turned, [false, true, true, true]);
    assert_eq!(spec.pool().looks.get(), 4, "three turns, and one look more");
}

#[test]
fn a_pass_ends_once_32_tenants_gave_no_turn() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let ahead: Vec<u64> = (1..=32)
        .map(|tenant| file_one(&tickets, &spec, now, large(tenant, tenant)))
        .collect();
    let small = file_one(&tickets, &spec, now, of_tenant(33, 33));
    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "the 33rd tenant is not read");
    assert_eq!(spec.pool().looks.get(), 32, "one look a tenant");

    tickets.give_up(ahead[0], &spec, now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the 32nd is");
    assert_eq!(spec.pool().looks.get(), 64, "no ticket is looked at twice");
}

#[test]
fn every_tenant_takes_its_turn_where_room_lasts() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let ids: Vec<u64> = (1..=40)
        .map(|tenant| file_one(&tickets, &spec, now, of_tenant(tenant, tenant)))
        .collect();
    spec.pool().looks.set(0);
    spec.pool().free.set(40);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(ids
        .iter()
        .all(|id| stands(&tickets, *id) == Some(Wait::Now)));
    assert_eq!(spec.pool().booked.get(), 40);
    assert_eq!(spec.pool().looks.get(), 40, "one look a turn");
    assert!(!spec.pool().waits.get(), "no ticket waits");
}

#[test]
fn behind_a_pass_the_bands_earliest_ticket_is_tried_by_its_arrival() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, second] = filed(&tickets, &spec, now, [of_tenant(1, A), of_tenant(2, A)]);
    let others: Vec<u64> = (1..=32)
        .map(|tenant| file_one(&tickets, &spec, now, large(2 + tenant, 100 + tenant)))
        .collect();
    assert_eq!(
        next_turn(&tickets, &spec, &[first, second], now),
        Some(first)
    );
    let behind: Vec<u64> = others.iter().copied().chain([second]).collect();
    let back = Some(behind);
    assert_eq!(ring(&tickets), back, "its tenant went to the back");
    let looked = spec.pool().looks.get();
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().looks.get() - looked, 32, "the 32, and not it");
    assert_eq!(stands(&tickets, second), Some(Wait::Now), "by its arrival");
    assert_eq!(spec.pool().booked.get(), 1);
    assert_eq!(ring(&tickets), Some(others), "its turn took it out");
}

#[test]
fn behind_a_turn_by_arrival_the_next_band_goes_by_its_own_order() {
    const HIGHER: i32 = BAND + 50;
    let entries = [
        ((HIGHER, HIGHER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let higher = Asked {
        tenant: A,
        ..asked(HIGHER, 1)
    };
    let arrivals = [higher, of_tenant(2, A), of_tenant(3, A), of_tenant(4, B)];
    let [high, first, second, other] = filed(&tickets, &spec, now, arrivals);
    spec.pool().loses.set(1);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let turned = [high, first, second, other].map(|id| stands(&tickets, id) == Some(Wait::Now));
    assert_eq!(turned, [true, true, false, true], "the ring's turns");
    assert_eq!(spec.pool().booked.get(), 3);
}

#[test]
fn a_booking_lost_behind_a_pass_is_not_tried_again_by_arrival() {
    const HIGHER: i32 = BAND + 50;
    let entries = [
        ((HIGHER, HIGHER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let higher = Asked {
        tenant: A,
        ..asked(HIGHER, 1)
    };
    let arrivals = [higher, of_tenant(2, A), of_tenant(3, A), of_tenant(4, B)];
    let waiting = filed(&tickets, &spec, now, arrivals);
    let turned = || waiting.map(|id| stands(&tickets, id) == Some(Wait::Now));
    spec.pool().loses.set(2);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turned(), [false; 4], "no turn by arrival behind it");
    assert_eq!(spec.pool().booked.get(), 0);

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turned(), [true, true, false, true], "the ring's turns");
    assert_eq!(spec.pool().booked.get(), 3);
}

#[test]
fn a_key_with_no_record_leaves_the_order_in_the_turns_by_arrival() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [gone] = filed(&tickets, &spec, now, [of_tenant(1, A)]);
    let behind = filed_in_no_line(&tickets, now, BAND, 2);
    tickets.file.lock().tickets.remove(&gone);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, behind), Some(Wait::Now), "by its arrival");
    assert_eq!(lined(&tickets), None, "the pass dropped the key's line");
}

#[test]
fn no_tenant_takes_a_turn_while_the_bands_earliest_ticket_is_starved() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, small] = filed(&tickets, &spec, now, [large(1, A), of_tenant(2, B)]);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "the first one is starved");
    assert_eq!(stands(&tickets, first), None, "and it does not fit");
    assert_eq!(spec.pool().looks.get(), 0, "no look is taken behind it");

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "not starved yet");
}

#[test]
fn a_starved_turn_keeps_its_tenants_place() {
    let aged = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 64,
        queue_order: QueueOrder::TenantFair,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([aged]).over([BAND]),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [old] = filed(&tickets, &spec, now, [of_tenant(1, A)]);
    let later = now + AGE / 2;
    let [next, other] = filed(&tickets, &spec, later, [of_tenant(2, A), of_tenant(3, B)]);
    assert_eq!(
        next_turn(&tickets, &spec, &[old, next, other], now + AGE),
        Some(old)
    );
    assert_eq!(
        next_turn(&tickets, &spec, &[next, other], now + AGE),
        Some(next)
    );
    assert_eq!(next_turn(&tickets, &spec, &[other], now + AGE), Some(other));
}

#[test]
fn no_lower_band_goes_where_no_tenant_of_the_first_band_fits() {
    let mut spec = ordered(&[((-50, -50), QueueOrder::TenantFair)]);
    spec.0
        .values_mut()
        .for_each(|pool| pool.entries = pool.entries.over([-50, BAND]));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = Asked {
        part: LARGE,
        tenant: A,
        ..asked(-50, 1)
    };
    let [first, low] = filed(&tickets, &spec, now, [higher, asked(BAND, 2)]);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, low), None, "a lower band waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 1, "the first band alone is read");

    let (tickets, spec) = (Tickets::default(), fair());
    let higher = Asked {
        part: LARGE,
        ..asked(-50, 1)
    };
    let [first, small] = filed(&tickets, &spec, now, [higher, of_tenant(2, A)]);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "the first band is `fifo`");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 0);
}

#[test]
fn a_ticket_given_up_leaves_its_tenants_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [gone, kept, other] = filed(
        &tickets,
        &spec,
        now,
        [of_tenant(1, A), of_tenant(2, A), of_tenant(3, B)],
    );
    tickets.give_up(gone, &spec, now);
    assert_eq!(next_turn(&tickets, &spec, &[kept, other], now), Some(kept));

    let (tickets, spec) = (Tickets::default(), fair());
    let [gone, other] = filed(&tickets, &spec, now, [of_tenant(1, A), of_tenant(2, B)]);
    tickets.give_up(gone, &spec, now);
    let [back] = filed(&tickets, &spec, now, [of_tenant(3, A)]);
    assert_eq!(next_turn(&tickets, &spec, &[other, back], now), Some(other));
    assert_eq!(next_turn(&tickets, &spec, &[back], now), Some(back));
}

#[test]
fn a_look_whose_room_went_keeps_its_tenants_place() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, second] = filed(&tickets, &spec, now, [of_tenant(1, A), of_tenant(2, B)]);
    spec.pool().loses.set(1);
    assert_eq!(
        next_turn(&tickets, &spec, &[first, second], now),
        Some(second)
    );
    assert_eq!(next_turn(&tickets, &spec, &[first], now), Some(first));
}

#[test]
fn a_ticket_filed_under_another_order_goes_by_its_arrival() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let before = filed_in_no_line(&tickets, now, BAND, 1);
    let [theirs] = filed(&tickets, &spec, now, [of_tenant(2, A)]);
    assert_eq!(
        next_turn(&tickets, &spec, &[before, theirs], now),
        Some(before),
        "by its arrival, ahead of the ring"
    );
    assert_eq!(next_turn(&tickets, &spec, &[theirs], now), Some(theirs));
}

#[test]
fn an_older_leaders_ticket_joins_no_line_and_no_tenant_passes_behind_it() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let under = |asked: Asked<'static>| Asked {
        minted_under: term,
        ..asked
    };
    let arrivals = [under(large(1, A)), under(of_tenant(2, B))];
    let [second, third] = filed(&tickets, &spec, now, arrivals);
    let kept = Asked {
        ticket: Some(older | 9),
        ..under(large(3, A))
    };
    let first = file_one(&tickets, &spec, now + AGE, kept);
    assert_eq!(first, older | 9, "under its own number, ahead of the two");
    assert_eq!(lined(&tickets), Some(2), "it joins no line");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    let waits = [first, second, third].map(|id| stands(&tickets, id));
    assert_eq!(waits, [None; 3], "the second is starved: nobody passes it");
}

#[test]
fn an_order_keeps_rings_from_the_first_ticket_that_joins_a_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let plain = filed_in_no_line(&tickets, now, BAND, 1);
    assert_eq!(ring(&tickets), None, "no ticket joined a line");
    let [theirs] = filed(&tickets, &spec, now, [of_tenant(2, A)]);
    assert_eq!(ring(&tickets), Some(vec![theirs]));
    tickets.give_up(theirs, &spec, now);
    assert_eq!(ring(&tickets), Some(vec![]), "behind their last ticket");
    tickets.pushing().applied(&spec, now);
    assert_eq!(ring(&tickets), None, "the pushed document drops them");
    assert_eq!(stands(&tickets, plain), None, "the other ticket waits on");
}

#[test]
fn a_ticket_joins_its_line_at_its_filing_under_tenant_fair_alone() {
    let entries = [
        ((BAND, BAND), QueueOrder::TenantFair),
        ((-50, -50), QueueOrder::FirstFit),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let other = Asked {
        tenant: A,
        ..asked(-50, 1)
    };
    let [_] = filed(&tickets, &spec, now, [other]);
    assert_eq!(ring(&tickets), None, "another order's ticket joins no line");
    let [theirs] = filed(&tickets, &spec, now, [of_tenant(2, A)]);
    assert_eq!(ring(&tickets), Some(vec![theirs]), "at its filing");
    assert_eq!(
        lined(&tickets),
        Some(1),
        "the other band's ticket is in none"
    );
}

#[test]
fn where_no_request_states_a_tenant_the_band_is_fifo() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, small] = filed(&tickets, &spec, now, [large(1, NONE), of_tenant(2, NONE)]);
    assert_eq!(next_turn(&tickets, &spec, &[first, small], now), None);
    assert_eq!(spec.pool().looks.get(), 1, "the line's earliest alone");
}

#[test]
fn a_filing_gives_the_new_ticket_its_turn_where_its_tenant_is_reached() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [big] = filed(&tickets, &spec, now, [large(1, A)]);
    spec.pool().free.set(1);
    let small = file_one(&tickets, &spec, now, of_tenant(2, B));
    assert_eq!(stands(&tickets, small), Some(Wait::Now));
    assert_eq!(stands(&tickets, big), None);
    assert_eq!(spec.pool().booked.get(), 1);
    assert_eq!(ring(&tickets), Some(vec![big]), "its turn took it out");

    // The room opens again: the new ticket fits, yet waits behind its tenant's first ticket.
    spec.pool().booked.set(0);
    let behind = file_one(&tickets, &spec, now, of_tenant(3, A));
    assert_eq!(stands(&tickets, behind), None);
}

#[test]
fn a_ticket_that_went_in_the_orders_own_turns_leaves_its_line_at_once() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let arrivals = [of_tenant(1, A), of_tenant(2, A), of_tenant(3, B)];
    let [first, second, other] = filed(&tickets, &spec, now, arrivals);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, other), Some(Wait::Now), "one turn a word");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(
        ring(&tickets),
        Some(vec![first]),
        "the turn took it out of its line"
    );

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let turned = [first, second].map(|id| stands(&tickets, id) == Some(Wait::Now));
    assert_eq!(turned, [true, true], "each ticket that waits");
    assert_eq!(spec.pool().looks.get(), 2, "no look at the one that went");
    assert_eq!(ring(&tickets), None, "no line is left");
}

#[test]
fn an_unstaffed_pool_drains_every_ticket_out_of_its_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, second] = filed(&tickets, &spec, now, [of_tenant(1, A), of_tenant(2, B)]);
    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().unstaffed.set(false);
    let went = [first, second].map(|id| stands(&tickets, id) == Some(Wait::Now));
    assert_eq!(went, [true, true], "a pool with no worker");
    assert_eq!(ring(&tickets), None, "drained lines are empty");
    let [next] = filed(&tickets, &spec, now, [of_tenant(3, B)]);
    assert_eq!(ring(&tickets), Some(vec![next]), "the one that waits");
}

#[test]
fn the_rings_hold_only_the_tickets_that_wait() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [1, 2, 3, 4].map(|seed| of_tenant(seed, A));
    let [first, second, third, fourth] = filed(&tickets, &spec, now, asked);
    let by_arrival = |id: u64| {
        spec.pool().unlisted.set(true);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, id), Some(Wait::Now), "one turn a word");
    };
    by_arrival(fourth);
    by_arrival(third);
    assert_eq!(lined(&tickets), Some(2), "only the two that wait");
    let [fifth] = filed(&tickets, &spec, now, [of_tenant(5, A)]);
    assert_eq!(lined(&tickets), Some(3));
    by_arrival(fifth);
    assert_eq!(lined(&tickets), Some(2));
    let [sixth] = filed(&tickets, &spec, now, [of_tenant(6, A)]);
    assert_eq!(lined(&tickets), Some(3), "the three that wait");
    assert_eq!(ring(&tickets), Some(vec![first]), "one line, its front");
    let mut waiting = vec![first, second, sixth];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &spec, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [first, second, sixth]);
}

#[test]
fn a_pushed_document_drops_rings_in_which_no_ticket_waits() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let _plain = filed_in_no_line(&tickets, now, BAND, 1);
    let [first, second] = filed(&tickets, &spec, now, [of_tenant(2, A), of_tenant(3, A)]);
    let below = filed_in_no_line(&tickets, now, BAND - 1, 4);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, below), Some(Wait::Now), "the lowest");
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(ring(&tickets), Some(vec![first]), "the one that waits");
    assert_eq!(lined(&tickets), Some(1));

    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(ring(&tickets), Some(vec![]), "empty behind the last ticket");
    tickets.pushing().applied(&spec, now);
    assert_eq!(ring(&tickets), None, "no ticket waits in a line");
}

#[test]
fn a_pushed_document_that_moves_a_queue_keeps_its_tickets_in_their_lines() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [blocked, fits] = filed(&tickets, &spec, now, [large(1, A), of_tenant(2, B)]);
    let moved = ordered(&[((BAND, BAND + 10), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&moved, now);
    assert_eq!(lined(&tickets), Some(2), "each in its tenant's line");
    let turned = next_turn(&tickets, &moved, &[blocked, fits], now);
    assert_eq!(turned, Some(fits), "the ring passes the large ticket");
}

#[test]
fn a_pushed_document_that_moves_a_queue_keeps_the_order_of_its_tenants_turns() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [
        of_tenant(1, A),
        of_tenant(2, B),
        of_tenant(3, A),
        of_tenant(4, B),
    ];
    let [a1, b1, a2, b2] = filed(&tickets, &spec, now, asked);
    let went = next_turn(&tickets, &spec, &[a1, b1, a2, b2], now);
    assert_eq!(went, Some(a1), "the first tenant's turn");
    let moved = ordered(&[((BAND, BAND + 10), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&moved, now);
    let mut waiting = vec![b1, a2, b2];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &moved, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [b1, a2, b2]);
}

#[test]
fn a_pushed_document_that_joins_two_queues_lines_no_ticket_ahead_of_a_longer_wait() {
    const UPPER: i32 = BAND + 50;
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let entries = [
        ((UPPER, UPPER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let under = |asked: Asked<'static>| Asked {
        minted_under: term,
        ..asked
    };
    let arrivals = [under(large(1, A)), under(of_tenant(2, B))];
    let [second, third] = filed(&tickets, &spec, now, arrivals);
    let kept = Asked {
        ticket: Some(older | 9),
        band: UPPER,
        ..under(large(3, A))
    };
    let first = file_one(&tickets, &spec, now + AGE, kept);
    assert_eq!(first, older | 9, "under its own number");
    assert_eq!(lined(&tickets), Some(3), "each in a line of its queue");

    let joined = ordered(&[((BAND, UPPER), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&joined, now + AGE);
    assert_eq!(lined(&tickets), Some(2), "the older number left its line");

    joined.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, joined.pool(), now + AGE);
    let waits = [first, second, third].map(|id| stands(&tickets, id));
    assert_eq!(waits, [None; 3], "the second is starved: nobody passes it");
}

#[test]
fn a_pushed_document_that_moves_a_ticket_of_no_line_lines_no_ticket_ahead_of_a_longer_wait() {
    const UPPER: i32 = BAND + 50;
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let entries = [
        ((UPPER, UPPER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::Fifo),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let under = |asked: Asked<'static>| Asked {
        minted_under: term,
        ..asked
    };
    let [starved] = filed(&tickets, &spec, now, [under(large(1, A))]);
    assert_eq!(lined(&tickets), None, "a `fifo` queue keeps no line");
    let upper = |asked: Asked<'static>| Asked {
        band: UPPER,
        ..under(asked)
    };
    let kept = Asked {
        ticket: Some(older | 9),
        ..upper(large(2, A))
    };
    let first = file_one(&tickets, &spec, now + AGE, kept);
    assert_eq!(first, older | 9, "under its own number");
    let fits = file_one(&tickets, &spec, now + AGE, upper(of_tenant(3, B)));
    assert_eq!(lined(&tickets), Some(2), "the upper queue's two");

    let joined = ordered(&[((BAND, UPPER), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&joined, now + AGE);
    assert_eq!(lined(&tickets), Some(1), "the older number left its line");

    joined.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, joined.pool(), now + AGE);
    let waits = [first, starved, fits].map(|id| stands(&tickets, id));
    assert_eq!(waits, [None; 3], "nobody passes the starved ticket");
}

#[test]
fn a_pushed_document_that_joins_two_queues_gives_a_tenant_the_earlier_of_its_places() {
    const UPPER: i32 = BAND + 50;
    let entries = [
        ((UPPER, UPPER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let upper = |asked: Asked<'static>| Asked {
        band: UPPER,
        ..asked
    };
    let asked = [
        of_tenant(1, A),
        of_tenant(2, B),
        upper(of_tenant(3, A)),
        upper(of_tenant(4, B)),
    ];
    let [a1, b1, a2, b2] = filed(&tickets, &spec, now, asked);
    let joined = ordered(&[((BAND, UPPER + 10), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&joined, now);
    let mut waiting = vec![a1, b1, a2, b2];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &joined, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [a1, b1, a2, b2]);
}

#[test]
fn a_push_reads_no_place_of_a_line_whose_tickets_wait_no_more() {
    const UPPER: i32 = BAND + 50;
    let entries = [
        ((UPPER, UPPER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    for under in [UPPER, UPPER + 10] {
        let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
        let upper = Asked {
            band: UPPER,
            ..of_tenant(1, A)
        };
        let [a_up, b_low, a_low] = filed(
            &tickets,
            &spec,
            now,
            [upper, of_tenant(2, B), of_tenant(3, A)],
        );
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, a_up), Some(Wait::Now), "the upper band");
        let joined = ordered(&[((BAND, under), QueueOrder::TenantFair)]).later();
        tickets.pushing().applied(&joined, now);
        let (mut waiting, mut turns) = (vec![b_low, a_low], Vec::new());
        while let Some(id) = next_turn(&tickets, &joined, &waiting, now) {
            waiting.retain(|waits| *waits != id);
            turns.push(id);
        }
        assert_eq!(turns, [b_low, a_low], "joined under {under}");
    }
}

#[test]
fn a_push_that_moves_queues_gives_each_waiting_ticket_one_turn() {
    const TF: QueueOrder = QueueOrder::TenantFair;
    let (low, mid, top) = (BAND - 20, BAND - 10, BAND);
    let three = [((low, low), TF), ((mid, mid), TF), ((top, top), TF)];
    let one = [((low, top), TF)];
    let renumbered = [
        ((low, low + 1), TF),
        ((mid, mid + 1), TF),
        ((top, top + 1), TF),
    ];
    let removed = |entries: &[((i32, i32), QueueOrder)]| {
        let mut spec = ordered(entries);
        spec.0.values_mut().for_each(|pool| pool.top = mid);
        spec
    };
    let pushes = [
        (ordered(&three), ordered(&one)),
        (ordered(&one), ordered(&three)),
        (ordered(&three), ordered(&renumbered)),
        (ordered(&three), removed(&three[..2])),
    ];
    for (case, (before, after)) in pushes.into_iter().enumerate() {
        let (tickets, now) = (Tickets::default(), Instant::now());
        let mut ids = Vec::new();
        for (seed, (band, tenant)) in [low, mid, top]
            .into_iter()
            .flat_map(|band| [A, B, NONE].map(|tenant| (band, tenant)))
            .enumerate()
        {
            let asked = Asked {
                band,
                ..of_tenant(seed as u64, tenant)
            };
            ids.push(file_one(&tickets, &before, now, asked));
        }
        let after = after.later();
        tickets.pushing().applied(&after, now);
        let mut turns: Vec<u64> = ids
            .iter()
            .copied()
            .filter(|&id| stands(&tickets, id) == Some(Wait::Now))
            .collect();
        let released = if case == 3 { &ids[6..] } else { &[] };
        assert_eq!(turns, released, "case {case}: the turns at the push");
        for &id in &turns {
            tickets.give_up(id, &after, now);
        }
        let mut waiting: Vec<u64> = ids
            .iter()
            .copied()
            .filter(|id| !turns.contains(id))
            .collect();
        while let Some(id) = next_turn(&tickets, &after, &waiting, now) {
            waiting.retain(|waits| *waits != id);
            turns.push(id);
        }
        turns.sort_unstable();
        assert_eq!(turns, ids, "case {case}: one turn each");
    }
}

#[test]
fn under_a_controller_one_tenants_line_holds_every_gateways_tickets() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let (north, south) = (GatewayId(7), GatewayId(8));
    let through = |gateway, seed, tenant| Asked {
        gateway,
        ..of_tenant(seed, tenant)
    };
    let arrivals = [
        through(north, 1, A),
        through(south, 2, A),
        through(south, 3, B),
    ];
    let [first, second, other] = filed(&tickets, &spec, now, arrivals);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(tickets.turned_of(north).take(), [first]);
    assert_eq!(
        tickets.turned_of(south).take(),
        [other],
        "the other tenant's"
    );
    assert_eq!(stands(&tickets, second), None, "its tenant took a turn");
}

#[test]
fn the_close_takes_every_ticket_out_of_its_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [of_tenant(1, A), of_tenant(2, A), of_tenant(3, B)];
    let [a1, _, b1] = filed(&tickets, &spec, now, asked);
    let emptied = || {
        let file = tickets.file.lock();
        let held = file.held.get(ADMISSION);
        let order = held.and_then(|held| held.orders.get(MODEL));
        order.is_none_or(|order| order.is_empty() && order.tenants.is_none())
    };
    assert!(!emptied());
    assert_eq!(
        ring(&tickets),
        Some(vec![a1, b1]),
        "three tickets, two lines"
    );
    tickets.close(&spec, now);
    assert!(emptied(), "no ticket stands in a line behind the close");
}

#[test]
fn a_take_of_the_lead_leaves_no_line_of_a_ticket_it_dropped_at_its_turn() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [_, last] = filed(&tickets, &spec, now, [of_tenant(1, A), of_tenant(2, A)]);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, last), Some(Wait::Now));
    assert_eq!(
        lined(&tickets),
        Some(1),
        "only the waiting ticket stays lined"
    );

    assert!(tickets.lead_taken(&spec, 3 << LeaseId::MINTED_UNDER, now));
    assert_eq!(lined(&tickets), None);
}

#[test]
fn a_ticket_back_from_its_ask_of_the_next_list_stands_in_its_tenants_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let arrivals = [of_tenant(1, A), of_tenant(2, A), of_tenant(3, B)];
    let [a1, a2, b1] = filed(&tickets, &spec, now, arrivals);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, b1), Some(Wait::Now));
    let back = Asked {
        ticket: Some(b1),
        ..of_tenant(3, B)
    };
    assert_eq!(held(tickets.admit(&back, spec.pool(), &spec, now)), b1);
    let mut waiting = vec![a1, a2, b1];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &spec, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [a1, b1, a2], "each tenant in turn");
}

#[test]
fn a_tenant_served_by_arrival_behind_a_pass_gives_up_its_ring_place() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [a1, b1] = filed(&tickets, &spec, now, [of_tenant(1, A), large(2, B)]);
    spec.pool().loses.set(1);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&tickets, a1),
        Some(Wait::Now),
        "by arrival behind pass"
    );
    spec.pool().free.set(0);
    spec.pool().booked.set(0);
    spec.pool().largest.set(LARGE.tokens);
    let [a2] = filed(&tickets, &spec, now, [of_tenant(3, A)]);
    assert_eq!(next_turn(&tickets, &spec, &[b1, a2], now), Some(b1));
    assert_eq!(next_turn(&tickets, &spec, &[a2], now), Some(a2));
}

#[test]
fn a_tenant_served_by_arrival_beside_smallest_first_gives_up_its_ring_place() {
    const LOWER: i32 = BAND - 50;
    let entries = [
        ((BAND, BAND), QueueOrder::TenantFair),
        ((LOWER, LOWER), QueueOrder::SmallestFirst),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let low = Asked {
        part: LARGE,
        ..asked(LOWER, 1)
    };
    let [_, a1, b1] = filed(&tickets, &spec, now, [low, of_tenant(2, A), large(3, B)]);
    spec.pool().loses.set(1);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, a1), Some(Wait::Now), "served by arrival");
    spec.pool().free.set(0);
    spec.pool().booked.set(0);
    spec.pool().largest.set(LARGE.tokens);
    let [a2] = filed(&tickets, &spec, now, [of_tenant(4, A)]);
    assert_eq!(next_turn(&tickets, &spec, &[b1, a2], now), Some(b1));
    assert_eq!(next_turn(&tickets, &spec, &[a2], now), Some(a2));
}

#[test]
fn a_push_that_lowers_a_queue_releases_higher_tickets_and_keeps_surviving_ring_places() {
    const UPPER: i32 = BAND + 50;
    let spec = ordered(&[((BAND, UPPER), QueueOrder::TenantFair)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let high = Asked {
        band: UPPER,
        ..of_tenant(1, A)
    };
    let [a_high, b_low, a_low] = filed(
        &tickets,
        &spec,
        now,
        [high, of_tenant(2, B), of_tenant(3, A)],
    );
    let mut lowered = ordered(&[((BAND, BAND), QueueOrder::TenantFair)]).later();
    lowered.0.values_mut().for_each(|pool| pool.top = BAND);
    tickets.pushing().applied(&lowered, now);
    assert_eq!(
        stands(&tickets, a_high),
        Some(Wait::Now),
        "released by push"
    );
    assert_eq!(
        lined(&tickets),
        Some(2),
        "only the two survivors stay lined"
    );
    assert_eq!(
        next_turn(&tickets, &lowered, &[b_low, a_low], now),
        Some(a_low),
        "A keeps its ring place ahead of B despite arriving later"
    );
    assert_eq!(next_turn(&tickets, &lowered, &[b_low], now), Some(b_low));
}

#[test]
fn a_partial_queue_release_of_alternating_priorities_keeps_surviving_order() {
    const UPPER: i32 = BAND + 50;
    const PAIRS: usize = 30;
    let spec = ordered(&[((BAND, UPPER), QueueOrder::TenantFair)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let mut released = Vec::with_capacity(PAIRS);
    let mut kept = Vec::with_capacity(PAIRS);
    for i in 0..PAIRS {
        let seed = (i as u64) * 2 + 1;
        let high = Asked {
            band: UPPER,
            ..of_tenant(seed, A)
        };
        released.push(file_one(&tickets, &spec, now, high));
        kept.push(file_one(&tickets, &spec, now, of_tenant(seed + 1, A)));
    }
    let b_low = file_one(&tickets, &spec, now, of_tenant((PAIRS as u64) * 2 + 1, B));
    let mut lowered = ordered(&[((BAND, BAND), QueueOrder::TenantFair)]).later();
    lowered.0.values_mut().for_each(|pool| pool.top = BAND);
    tickets.pushing().applied(&lowered, now);
    for id in released {
        assert_eq!(stands(&tickets, id), Some(Wait::Now), "released by push");
    }
    assert_eq!(lined(&tickets), Some(PAIRS + 1));
    assert_eq!(ring(&tickets), Some(vec![kept[0], b_low]));
    let mut waiting = kept.clone();
    waiting.push(b_low);
    let mut turns = Vec::with_capacity(PAIRS + 1);
    while let Some(id) = next_turn(&tickets, &lowered, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    let mut expected = Vec::with_capacity(PAIRS + 1);
    expected.push(kept[0]);
    expected.push(b_low);
    expected.extend_from_slice(&kept[1..]);
    assert_eq!(turns, expected);
}

#[test]
fn a_turn_by_arrival_in_fits_ahead_removes_the_ticket_from_the_rings() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [a1, b1] = filed(&tickets, &spec, now, [of_tenant(1, A), of_tenant(2, B)]);
    let walks = ordered(&[((BAND, BAND), QueueOrder::FirstFit)]).later();
    tickets.pushing().applied(&walks, now);
    assert_eq!(next_turn(&tickets, &walks, &[a1, b1], now), Some(a1));
    assert_eq!(
        lined(&tickets),
        Some(1),
        "only the waiting ticket stays lined"
    );
    assert_eq!(ring(&tickets), Some(vec![b1]));
}

#[test]
fn nobody_passes_a_ticket_that_waited_half_its_wait_with_no_threshold() {
    let own = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::TenantFair,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([own]).over([BAND]),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, other] = filed(&tickets, &spec, now, [large(1, A), of_tenant(2, B)]);
    let half = Duration::from_millis(500);

    spec.pool().free.set(1);
    tickets.reported(&spec, now + half);
    assert_eq!(stands(&tickets, other), None, "at half timeout no passing");
    assert_eq!(stands(&tickets, first), None);

    tickets.reported(&spec, now + half - Duration::from_millis(1));
    assert_eq!(
        stands(&tickets, other),
        Some(Wait::Now),
        "under half timeout tenant B passes even without starvation_threshold_ms"
    );
}

#[test]
fn a_filing_counts_its_wait_from_no_earlier_than_the_lined_ticket_ahead() {
    let own = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::TenantFair,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([own]).over([BAND]),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let skew = Duration::from_millis(2);
    let first = file_one(&tickets, &spec, now + skew, large(1, A));
    let second = file_one(&tickets, &spec, now, large(2, A));
    let other = file_one(&tickets, &spec, now + skew, of_tenant(3, B));
    let ordered = |id| tickets.file.lock().tickets.get(&id).map(|t| t.ordered);
    let issued = |id| tickets.file.lock().tickets.get(&id).map(|t| t.issued);
    assert_eq!(ordered(first), Some(now + skew));
    assert_eq!(
        ordered(second),
        ordered(first),
        "ordering instant raised to lined ticket ahead"
    );
    assert_eq!(
        issued(second),
        Some(now),
        "original arrival instant preserved for ageing and wait accounting"
    );

    tickets.give_up(first, &spec, now + skew);
    spec.pool().free.set(1);
    tickets.reported(&spec, now + skew + Duration::from_millis(500));
    assert_eq!(
        stands(&tickets, other),
        None,
        "head reached half timeout from its raised ordering instant"
    );
    assert_eq!(stands(&tickets, second), None, "head does not fit");
    tickets.reported(&spec, now + Duration::from_millis(500));
    assert_eq!(
        stands(&tickets, other),
        Some(Wait::Now),
        "head has 498 ms of ordering age so tenant B passes"
    );
}

#[test]
fn a_turn_of_the_ring_that_leaves_a_ticket_in_no_line_first_ends_the_pass() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let term = 3 << LeaseId::MINTED_UNDER;
    let first_id = (2 << LeaseId::MINTED_UNDER) | 1;
    let mid_id = (2 << LeaseId::MINTED_UNDER) | 5;
    let first = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            ticket: Some(first_id),
            minted_under: term,
            ..of_tenant(1, A)
        },
    );
    let tail = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            minted_under: term,
            ..of_tenant(2, B)
        },
    );
    let unlined = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            ticket: Some(mid_id),
            minted_under: term,
            ..of_tenant(3, A)
        },
    );
    assert_eq!((first, unlined), (first_id, mid_id));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "first lined");
    assert_eq!(
        stands(&tickets, unlined),
        Some(Wait::Now),
        "unlined ticket goes by arrival ahead of tail"
    );
    assert_eq!(stands(&tickets, tail), None, "tail waits behind unlined");
}

#[test]
fn another_bands_line_raises_no_issue() {
    let spec = ordered(&[
        ((BAND, BAND), QueueOrder::TenantFair),
        ((-50, -50), QueueOrder::TenantFair),
    ]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let skew = Duration::from_millis(2);
    let _low = file_one(&tickets, &spec, now + skew, of_tenant(1, A));
    let high_first = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            band: -50,
            ..large(2, A)
        },
    );
    let high_other = file_one(
        &tickets,
        &spec,
        now + skew,
        Asked {
            band: -50,
            ..of_tenant(3, B)
        },
    );
    let times = tickets
        .file
        .lock()
        .tickets
        .get(&high_first)
        .map(|t| (t.issued, t.ordered));
    assert_eq!(
        times,
        Some((now, now)),
        "another band's line leaves timestamps alone"
    );

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, high_other),
        None,
        "high_first reached half timeout by its own clock"
    );
}

#[test]
fn a_reversed_clock_does_not_delay_starvation_promotion_past_deadline() {
    const UPPER: i32 = -50;
    let upper = BandTerms {
        bands: (UPPER, UPPER),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    };
    let lower = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 999,
        queue_size: 64,
        queue_order: QueueOrder::TenantFair,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([upper, lower]).over([UPPER, BAND]),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let skew = Duration::from_millis(2);
    let first = file_one(&tickets, &spec, now + skew, large(1, A));
    let second = file_one(&tickets, &spec, now, of_tenant(2, A));
    tickets.give_up(first, &spec, now + skew);
    let high = file_one(
        &tickets,
        &spec,
        now + Duration::from_millis(10),
        asked(UPPER, 3),
    );

    spec.pool().free.set(1);
    tickets.reported(&spec, now + Duration::from_millis(999));
    assert_eq!(
        stands(&tickets, second),
        Some(Wait::Now),
        "999 ms threshold must fire before 1000 ms deadline despite 2 ms clock skew"
    );
    assert_eq!(
        stands(&tickets, high),
        None,
        "starved lower ticket goes first"
    );
}

#[test]
fn a_reversed_clock_does_not_undercount_wait_for_preemption() {
    let spec = fair();
    spec.pool().sought.set((true, false));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let skew = Duration::from_millis(2);
    let first = file_one(&tickets, &spec, now + skew, large(1, A));
    let second = file_one(&tickets, &spec, now, of_tenant(2, A));
    tickets.sought(second, spec.pool(), BAND, now);
    tickets.give_up(first, &spec, now + skew);

    let waited = Duration::from_millis(300);
    let at_turn = now + waited;
    spec.pool().free.set(1);
    tickets.reported(&spec, at_turn);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    let passed = tickets.admit(
        &Asked {
            ticket: Some(second),
            ..asked(BAND, second)
        },
        spec.pool(),
        &spec,
        at_turn,
    );
    assert!(matches!(passed, Admitted::Passed { .. }));

    let carried = spec.pool().carried.borrow();
    assert_eq!(carried.len(), 1, "listed ticket reports carried wait");
    assert_eq!(
        carried[0].waited, waited,
        "preemption wait budget must count from original arrival, not raised ordering instant"
    );
    let ended = ended(spec.pool());
    assert_eq!(
        ended.last().map(|&(_, end, d)| (end, d)),
        Some((TicketEnd::Turn, waited))
    );
}

#[test]
fn a_tenant_fair_filing_continuation_does_not_measure_a_lower_best_fit_band() {
    const UPPER: i32 = -50;
    const C: u64 = 0xC;
    let spec = ordered(&[
        ((UPPER, UPPER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::BestFit),
    ]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let term = 3 << LeaseId::MINTED_UNDER;
    let first_id = (2 << LeaseId::MINTED_UNDER) | 1;
    let mid_id = (2 << LeaseId::MINTED_UNDER) | 5;
    let first = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            band: UPPER,
            ticket: Some(first_id),
            minted_under: term,
            ..of_tenant(1, A)
        },
    );
    let tail = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            band: UPPER,
            minted_under: term,
            ..of_tenant(2, B)
        },
    );
    let unlined = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            band: UPPER,
            ticket: Some(mid_id),
            minted_under: term,
            ..of_tenant(3, A)
        },
    );
    let b1 = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            minted_under: term,
            ..asked(BAND, 4)
        },
    );
    let b2 = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            minted_under: term,
            ..asked(BAND, 5)
        },
    );

    let wake_orders = tickets.orders_wake();
    spec.pool().free.set(10);
    spec.pool().measures.set(0);
    let arrival = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            band: UPPER,
            minted_under: term,
            ..of_tenant(6, C)
        },
    );
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, unlined), Some(Wait::Now));
    assert_eq!(stands(&tickets, tail), Some(Wait::Now));
    assert_eq!(stands(&tickets, arrival), Some(Wait::Now));
    assert_eq!(
        stands(&tickets, b1),
        None,
        "lower best-fit band deferred to wake"
    );
    assert_eq!(
        stands(&tickets, b2),
        None,
        "lower best-fit band deferred to wake"
    );
    assert_eq!(
        spec.pool().measures.get(),
        0,
        "unsized tenant-fair filing must not call measure on a lower best-fit band"
    );
    assert!(spec.pool().waits.get(), "lower band still awaits next wake");
    assert!(
        take_wake(&wake_orders),
        "a filing that empties its queue wakes the lower queue off the request path"
    );

    tickets.wake_deferred_orders(&spec, now);
    assert_eq!(stands(&tickets, b1), Some(Wait::Now));
    assert_eq!(stands(&tickets, b2), Some(Wait::Now));
    assert!(spec.pool().measures.get() > 0, "wake runs best-fit pass");

    // A filing whose pass leaves its own queue non-empty must owe no wake.
    let partial = ordered(&[
        ((UPPER, UPPER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::BestFit),
    ]);
    let tickets = Tickets::default();
    let wake_orders = tickets.orders_wake();
    let p_first = file_one(
        &tickets,
        &partial,
        now,
        Asked {
            band: UPPER,
            ..of_tenant(1, A)
        },
    );
    let p_second = file_one(
        &tickets,
        &partial,
        now,
        Asked {
            band: UPPER,
            ..of_tenant(2, A)
        },
    );
    let p_low = file_one(&tickets, &partial, now, asked(BAND, 3));
    partial.pool().free.set(2);
    partial.pool().measures.set(0);
    let p_arrival = file_one(
        &tickets,
        &partial,
        now,
        Asked {
            band: UPPER,
            ..of_tenant(4, B)
        },
    );
    assert_eq!(stands(&tickets, p_first), Some(Wait::Now));
    assert_eq!(stands(&tickets, p_arrival), Some(Wait::Now));
    assert_eq!(
        stands(&tickets, p_second),
        None,
        "own queue stays non-empty"
    );
    assert_eq!(stands(&tickets, p_low), None, "lower band stays waiting");
    assert!(
        !take_wake(&wake_orders),
        "a filing whose pass leaves its own queue non-empty owes no wake"
    );
    assert_eq!(
        partial.pool().measures.get(),
        0,
        "partial own-queue filing pass must not measure lower best-fit band"
    );

    // Also verify a lower unsized tenant-fair arrival does not measure a higher best-fit band.
    let rev = ordered(&[
        ((UPPER, UPPER), QueueOrder::BestFit),
        ((BAND, BAND), QueueOrder::TenantFair),
    ]);
    let tickets = Tickets::default();
    let _h1 = file_one(&tickets, &rev, now, asked(UPPER, 1));
    let _h2 = file_one(&tickets, &rev, now, asked(UPPER, 2));
    rev.pool().free.set(2);
    rev.pool().measures.set(0);
    let _low = file_one(&tickets, &rev, now, of_tenant(3, A));
    assert_eq!(
        rev.pool().measures.get(),
        0,
        "unsized lower arrival must not measure a higher best-fit band"
    );
}

#[test]
fn a_filing_pass_that_stops_on_an_unlined_head_gives_it_a_turn_by_arrival() {
    const C: u64 = 0xC;
    let term = 3 << LeaseId::MINTED_UNDER;
    let first_id = (2 << LeaseId::MINTED_UNDER) | 1;
    let mid_id = (2 << LeaseId::MINTED_UNDER) | 5;

    // When an unlined ticket is already first, chosen books nothing and fits_behind does not resume.
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let _tail = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            minted_under: term,
            ..of_tenant(1, B)
        },
    );
    let unlined = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            ticket: Some(mid_id),
            minted_under: term,
            ..of_tenant(2, A)
        },
    );
    spec.pool().free.set(1);
    let arrival = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            minted_under: term,
            ..of_tenant(3, C)
        },
    );
    assert_eq!(stands(&tickets, unlined), None, "no pass booked a turn");
    assert_eq!(stands(&tickets, arrival), None);

    // When the filing's pass grants first and exposes unlined, fits_behind resumes in-band.
    let (tickets, spec) = (Tickets::default(), fair());
    let first = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            ticket: Some(first_id),
            minted_under: term,
            ..of_tenant(1, A)
        },
    );
    let tail = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            minted_under: term,
            ..of_tenant(2, B)
        },
    );
    let unlined = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            ticket: Some(mid_id),
            minted_under: term,
            ..of_tenant(3, A)
        },
    );
    spec.pool().free.set(2);
    let arrival = file_one(
        &tickets,
        &spec,
        now,
        Asked {
            minted_under: term,
            ..of_tenant(4, C)
        },
    );
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "first lined");
    assert_eq!(
        stands(&tickets, unlined),
        Some(Wait::Now),
        "unlined ticket goes by arrival in the same filing"
    );
    assert_eq!(stands(&tickets, tail), None, "tail waits behind unlined");
    assert_eq!(stands(&tickets, arrival), None, "arrival waits behind tail");
}

#[test]
fn a_refiled_ticket_takes_its_ordering_instant_from_the_lined_ticket_ahead() {
    let make_spec = || {
        let own = BandTerms {
            bands: (BAND, BAND),
            queue_timeout_ms: 1_000,
            starvation_threshold_ms: 0,
            queue_size: 2_048,
            queue_order: QueueOrder::TenantFair,
            limit_percent: 100,
        };
        let pool = Pool {
            entries: BandEntries::of([own]).over([BAND]),
            largest: Cell::new(PART.tokens),
            terms: Terms {
                queue_size: 2_048,
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };
    let (now, skew) = (Instant::now(), Duration::from_millis(2));
    let term = 3 << LeaseId::MINTED_UNDER;

    // Case 1: newer-term lined ticket behind 1024 older-term unlined tickets refiled in order.
    let (tickets, spec) = (Tickets::default(), make_spec());
    let _new_tail = file_one(
        &tickets,
        &spec,
        now + skew,
        Asked {
            minted_under: term,
            ..of_tenant(1, B)
        },
    );
    let mut last_old = 0;
    for seq in 1..=1_024u64 {
        let old_id = (2 << LeaseId::MINTED_UNDER) | seq;
        last_old = file_one(
            &tickets,
            &spec,
            now,
            Asked {
                ticket: Some(old_id),
                minted_under: term,
                ..of_tenant(seq + 1, A)
            },
        );
    }
    {
        let file = tickets.file.lock();
        let order = &file.held[ADMISSION].orders[MODEL];
        assert_eq!(order.len(), 1_025);
        assert_eq!(order.tenants.as_deref().map(|r| r.len()), Some(1));
        assert_eq!(order.lined_ahead(&(Reverse(BAND), last_old)), None);
        let t = &file.tickets[&last_old];
        assert_eq!((t.issued, t.ordered), (now, now));
    }

    // Case 2: one lined older-term ticket ahead of 1024 unlined older-term tickets.
    let (tickets, spec) = (Tickets::default(), make_spec());
    let first_id = (2 << LeaseId::MINTED_UNDER) | 1;
    let first_lined = file_one(
        &tickets,
        &spec,
        now + skew,
        Asked {
            ticket: Some(first_id),
            minted_under: term,
            ..of_tenant(1, A)
        },
    );
    let _new_tail = file_one(
        &tickets,
        &spec,
        now + skew,
        Asked {
            minted_under: term,
            ..of_tenant(2, B)
        },
    );
    for seq in 2..=1_025u64 {
        let old_id = (2 << LeaseId::MINTED_UNDER) | seq;
        last_old = file_one(
            &tickets,
            &spec,
            now,
            Asked {
                ticket: Some(old_id),
                minted_under: term,
                ..of_tenant(seq + 2, A)
            },
        );
    }
    {
        let file = tickets.file.lock();
        let order = &file.held[ADMISSION].orders[MODEL];
        assert_eq!(order.len(), 1_026);
        assert_eq!(order.tenants.as_deref().map(|r| r.len()), Some(2));
        assert_eq!(
            order.lined_ahead(&(Reverse(BAND), last_old)),
            Some(first_lined)
        );
        let t = &file.tickets[&last_old];
        assert_eq!(t.issued, now);
        assert_eq!(t.ordered, now + skew);
    }
}
