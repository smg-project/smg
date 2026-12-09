//! The order `tenant-fair` in the file of tickets: under an entry whose
//! queue says it, a band's tenants take turns in a ring, each with its
//! earliest ticket where that ticket fits. Requests of no tenant take
//! turns as one tenant. The band goes by arrival once its earliest ticket
//! has waited half its queue's longest wait. Each ring gives turns within
//! its band. The rings' own cases stand with them
//! (tests/unit/engine/in_process/tickets/tenant_fair/tests.rs).

use super::*;
use crate::engine::framework::admission::BandTerms;

/// Half the one-second wait. From this age no ticket of the band passes
/// one that waited it.
const AGE: Duration = Duration::from_millis(500);

/// A part too large for the cases' rooms, which take one of eight tokens
/// at the most ([`fair`]).
const LARGE: Part = Part {
    tokens: 64,
    uncached: 0,
};

/// Two tenants' fingerprints, and the one of a request that states none.
const A: u64 = 0xA;
const B: u64 = 0xB;
const NONE: u64 = 0;

/// The band of the cases' entry.
const BAND: i32 = -100;

/// A document whose one room has no free place, takes a part of eight
/// tokens at the most and holds 64 tickets. It lists one entry for each
/// range of `entries`. Each states its order and a one-second wait with
/// no starvation threshold. From [`AGE`] a ticket is passed no more.
fn ordered(entries: &[((i32, i32), QueueOrder)]) -> Spec {
    putting_out(entries, &[])
}

/// [`ordered`], where each entry may put a placed request out as `rights`
/// says of it, in the entries' order.
fn putting_out(entries: &[((i32, i32), QueueOrder)], rights: &[bool]) -> Spec {
    let listed = entries.iter().map(|&(bands, queue_order)| BandTerms {
        bands,
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order,
        limit_percent: 100,
    });
    let pool = Pool {
        entries: BandEntries::of(listed).putting_out(rights.iter().copied()),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// The [`ordered`] document for [`BAND`]. Its `tenant-fair` pass runs
/// while the earliest ticket has waited less than half a second.
fn fair() -> Spec {
    ordered(&[((BAND, BAND), QueueOrder::TenantFair)])
}

/// A new arrival of [`BAND`] that states `tenant`: its ticket joins that
/// tenant's line at its filing, where its band's entry says `tenant-fair`.
fn of_tenant(seed: u64, tenant: u64) -> Asked<'static> {
    Asked {
        tenant,
        ..asked(BAND, seed)
    }
}

/// Such an arrival whose part is too large for the room.
fn large(seed: u64, tenant: u64) -> Asked<'static> {
    Asked {
        part: LARGE,
        ..of_tenant(seed, tenant)
    }
}

/// Files a ticket at `now` for `asked` and answers its number: the file's
/// own ask. Under an entry that says `tenant-fair` the ask has the ticket
/// join its tenant's line, and then takes one look at the new part
/// ([`File::fits_behind`]): the cases' rooms have no free place at a
/// filing, so no pass follows that look.
fn file_one(tickets: &Tickets, spec: &Spec, now: Instant, asked: Asked<'static>) -> u64 {
    held(tickets.admit(&asked, spec.pool(), spec, now))
}

/// Files a ticket at `now` for each arrival, in that order, and answers
/// their numbers. The looks of those filings are counted off: a case
/// counts the looks of the turns behind them.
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

/// Files a ticket at `now` for a new arrival of `band` under a document
/// whose entries state no order, and answers its number. The ticket stands
/// in no line, as one filed while its band's entry said another order.
fn filed_in_no_line(tickets: &Tickets, now: Instant, band: i32, seed: u64) -> u64 {
    let plain = ordered(&[]);
    held(tickets.admit(&asked(band, seed), plain.pool(), &plain, now))
}

/// How many tickets the rings of the cases' order hold, those that wait no
/// more among them: `None` where the order keeps no rings.
fn lined(tickets: &Tickets) -> Option<usize> {
    let file = tickets.file.lock();
    let held = file.held.get(ADMISSION);
    let order = held.and_then(|held| held.orders.get(MODEL));
    let rings = order.and_then(|order| order.tenants.as_deref())?;
    Some(rings.len())
}

/// Opens room for one request and wakes the order: the number of the
/// ticket whose turn came, of `waiting`. The room is closed again and the
/// turn's ticket given up, which ends its booking: the next call opens
/// room for one once more.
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

/// The earliest ticket of each line that the ring of [`BAND`] holds, in
/// the ring's order: `None` where the cases' order keeps no rings.
fn ring(tickets: &Tickets) -> Option<Vec<u64>> {
    let file = tickets.file.lock();
    let held = file.held.get(ADMISSION);
    let order = held.and_then(|held| held.orders.get(MODEL));
    let rings = order.and_then(|order| order.tenants.as_deref())?;
    let mut ahead = [(0, 0); 64];
    let read = rings.read(BAND, 0, &mut ahead);
    Some(ahead.iter().take(read).map(|&(_, first)| first).collect())
}

/// Tenants take turns. One tenant's three tickets came first and another's
/// one ticket behind them: where room opens a place at a time, the second
/// tenant goes behind the first one's first ticket, ahead of its other
/// two. The band's earliest ticket is one candidate among the others: it
/// goes where the pass comes to its tenant.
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

/// An order of one ticket keeps its pass under `tenant-fair`: the rings
/// hear a turn from the pass alone. So the lone ticket's turn takes the
/// pass's look, and takes the ticket out of its tenant's line.
#[test]
fn a_lone_ticket_takes_its_turn_from_the_pass() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [lone] = filed(&tickets, &spec, now, [of_tenant(1, A)]);
    assert_eq!(lined(&tickets), Some(1), "it stands in its tenant's line");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now));
    assert_eq!(spec.pool().looks.get(), 1, "the pass's look");
    assert_eq!(lined(&tickets).unwrap_or(0), 0, "it left its line");
}

/// Beside an entry whose order gives every turn, an order of one ticket
/// under `first-fit` runs no pass either. Where that ticket's booking
/// fails there is nothing to choose among, and no look is taken. Once room
/// opens, the ticket takes its turn by arrival.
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

/// Under entries that may put a placed request out, a filing takes its
/// second road ([`Tickets::sought_behind`]), and a ticket filed there
/// joins its tenant's line all the same. One tenant's two tickets came
/// first and another's one behind them: where room opens a place at a
/// time, the second tenant goes behind the first one's first ticket. In
/// no line, the three would go by arrival.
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

/// A tenant whose earliest ticket does not fit keeps its place, and only
/// that ticket of its line is looked at. Room opens for two: the next
/// tenant's ticket takes one place, and the first tenant's second ticket
/// would fit the other and waits, where `first-fit` lets it go. Once the
/// room takes the large part, the first tenant goes, a ticket a turn.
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

/// The requests that state no tenant stand in one line, which takes turns
/// as one tenant: the second of them waits behind a tenant's ticket that
/// came later.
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

/// A tenant that took a turn stands at the ring's back, and the pass
/// comes to it again: room for three gives a lone tenant's first three
/// tickets their turns at one wake, and a fourth look finds no room. A
/// pass that came to each tenant once would leave room unused.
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

/// A ticket that does not fit is looked at once a pass. A tenant's large
/// ticket stands first in the ring, and a second tenant's three tickets
/// take their turns behind it: four looks, where a pass that read the
/// ring again behind each turn would take seven.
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

/// A pass ends once 32 tenants gave no turn: a ticket that fits stands in
/// the line of a 33rd tenant, behind 32 whose tickets do not fit, and
/// waits. Once one of those leaves, its tenant is among the 32.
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

/// More than 32 tenants take their turns at one wake where the room has a
/// place for each: a tenant that takes a turn is not among the 32 that
/// end a pass.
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

/// A pass may end short of the tenant that holds the band's earliest
/// ticket. That tenant took a turn and stands at the ring's back, behind
/// 32 tenants whose tickets do not fit: the pass looks at those 32, and
/// not at it. The ticket fits, and the turn tries it behind the pass by
/// its arrival, as the order's first ticket is tried under every order
/// ([`File::wake`]). That turn is the order's own, and tells the rings
/// nothing: the tenant's line keeps the ticket until a pass meets it.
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
    let back = Some(behind.clone());
    assert_eq!(ring(&tickets), back, "its tenant went to the back");
    let looked = spec.pool().looks.get();
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().looks.get() - looked, 32, "the 32, and not it");
    assert_eq!(stands(&tickets, second), Some(Wait::Now), "by its arrival");
    assert_eq!(spec.pool().booked.get(), 1);
    assert_eq!(ring(&tickets), Some(behind), "its line keeps it for a pass");
}

/// Each band's turns go by its own order, behind a turn by arrival too. A
/// higher band holds one ticket, and its pass loses the room that its look
/// saw: the ticket books nothing there, and goes by its arrival behind the
/// pass. The turns then go on to the lower band, whose tenants take them
/// in their ring. With room for three, the second tenant's ticket goes
/// ahead of the first tenant's second one, which came earlier: by arrival
/// that one went, and the second tenant waited.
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

/// The order's own turns do not follow the turns of an order that gives
/// every turn. A higher band's one ticket loses its room twice: in its
/// pass, and by its arrival behind the pass. Room stands open behind
/// that, as where a request ended in between. No ticket takes a turn at
/// this wake: the order's own turns would book the higher ticket, and go
/// on into the lower band by arrival, the first tenant's two tickets
/// ahead of the second tenant's one. The next wake gives the turns by
/// each band's order.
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

/// A key whose record is gone leaves the order in the turns of an order
/// that gives every turn, as it does in the order's own turns: the ticket
/// behind it goes by its arrival. Left at the order's front, the key kept
/// every ticket that stands in no line from its turn.
#[test]
fn a_key_with_no_record_leaves_the_order_in_the_turns_by_arrival() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [gone] = filed(&tickets, &spec, now, [of_tenant(1, A)]);
    let behind = filed_in_no_line(&tickets, now, BAND, 2);
    tickets.file.lock().tickets.remove(&gone);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, behind), Some(Wait::Now), "by its arrival");
    assert_eq!(lined(&tickets), Some(0), "the pass dropped the key's line");
}

/// At half its longest wait the band's earliest ticket goes by arrival.
/// It does not fit, so the next tenant waits too. A millisecond earlier
/// the next tenant takes the turn by the ring.
#[test]
fn no_tenant_passes_the_bands_earliest_ticket_once_it_has_waited_half_its_wait() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, small] = filed(&tickets, &spec, now, [large(1, A), of_tenant(2, B)]);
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

/// Two requests that file at once read their clocks ahead of the file's
/// lock, so the later number may bear the earlier instant. A ticket filed
/// under the word counts its wait from no earlier than the latest issue of
/// a ticket that joined a line of its band ahead of it, which the rings
/// keep. So a band's earliest ticket that stands in a line answers for
/// every age behind it. Neither of the first two tickets fits. A third
/// tenant passes neither once the first one waited half its wait, and
/// passes both under that: the second one waited no longer.
#[test]
fn a_filing_counts_its_wait_from_no_earlier_than_the_ticket_ahead() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let later = Duration::from_millis(2);
    let first = file_one(&tickets, &spec, now + later, large(1, A));
    let second = file_one(&tickets, &spec, now, large(2, B));
    let third = file_one(&tickets, &spec, now + later, of_tenant(3, 0xC));
    let issued = |id| {
        let file = tickets.file.lock();
        file.tickets.get(&id).map(|ticket| ticket.issued)
    };
    assert_eq!(issued(first), Some(now + later));
    assert_eq!(issued(second), issued(first), "raised to the one ahead");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + later + AGE);
    for id in [first, second, third] {
        assert_eq!(stands(&tickets, id), None, "both waited half their wait");
    }

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, third),
        Some(Wait::Now),
        "under half the wait"
    );
}

/// A request that a later document lends files ahead of that document's
/// push, under its own entries. Here they say `fifo`, so its ticket joins
/// no line: its filing raises its issue to the issue of the ticket just
/// ahead of it, where the order keeps rings. So the band's earliest
/// ticket answers for its age too. Its longest wait still counts from its
/// own filing.
#[test]
fn a_later_documents_filing_counts_its_wait_from_no_earlier_than_the_ticket_ahead() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let fifo = ordered(&[((BAND, BAND), QueueOrder::Fifo)]).later();
    let later = Duration::from_millis(2);
    let first = file_one(&tickets, &spec, now + later, large(1, A));
    let second = file_one(&tickets, &fifo, now, large(2, B));
    let read = |id| {
        let file = tickets.file.lock();
        let ticket = file.tickets.get(&id).expect("the ticket waits");
        (ticket.issued, ticket.waiter.deadline)
    };
    assert_eq!(read(second).0, read(first).0, "raised to the one ahead");
    assert_eq!(read(second).1 + later, read(first).1, "its own deadline");
    assert_eq!(lined(&tickets), Some(1), "it joins no line");
}

/// A ticket that stands in no line holds the ring's pass back while it is
/// the band's earliest, and goes by its arrival. Behind its turn the ring
/// gives its turns again, in the same turn. With room for three, the
/// second tenant's ticket goes ahead of the first tenant's second one,
/// which came earlier: by arrival that one went, and the second tenant
/// waited.
#[test]
fn the_ring_gives_its_turns_again_behind_a_ticket_in_no_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let unlined = filed_in_no_line(&tickets, now, BAND, 1);
    let lines = [of_tenant(2, A), of_tenant(3, A), of_tenant(4, B)];
    let [first, second, other] = filed(&tickets, &spec, now, lines);

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, unlined), Some(Wait::Now), "by its arrival");
    assert_eq!(
        stands(&tickets, first),
        Some(Wait::Now),
        "its tenant's turn"
    );
    assert_eq!(stands(&tickets, other), Some(Wait::Now), "by the ring");
    assert_eq!(stands(&tickets, second), None, "its tenant took a turn");
}

/// A turn of the ring that takes the band's earliest ticket may leave one
/// in no line first. The pass ends there, and that ticket goes by its
/// arrival ahead of the ring's next turn: while a ticket in no line is the
/// band's earliest, the ring gives no turn. Four tickets wait, the first
/// and the third in no line, and room opens for three. The third goes
/// ahead of the fourth, whose tenant the ring had come to.
#[test]
fn a_turn_of_the_ring_that_leaves_a_ticket_in_no_line_first_ends_the_pass() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let first = filed_in_no_line(&tickets, now, BAND, 1);
    let second = file_one(&tickets, &spec, now, of_tenant(2, A));
    let third = filed_in_no_line(&tickets, now, BAND, 3);
    let fourth = file_one(&tickets, &spec, now, of_tenant(4, B));

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "by its arrival");
    assert_eq!(stands(&tickets, second), Some(Wait::Now), "by the ring");
    assert_eq!(stands(&tickets, third), Some(Wait::Now), "by its arrival");
    assert_eq!(stands(&tickets, fourth), None, "behind the third");
}

/// A later document that brings the word to a band is put in force behind
/// filings under both documents. A request that the later document lends
/// joins its tenant's line. One that the document in force lends files
/// behind it on its own clock, here the earlier instant: under `fifo` no
/// filing raises an issue. The push raises it to the issue of the ticket
/// in a line ahead of it, so that ticket answers for its age. A third
/// tenant passes neither once the first one waited half its wait, and
/// passes both under that. The ticket's longest wait still counts from
/// its own filing.
#[test]
fn a_pushed_document_that_says_the_word_raises_an_issue_behind_a_ticket_in_a_line() {
    let fifo = ordered(&[((BAND, BAND), QueueOrder::Fifo)]);
    let (tickets, spec, now) = (Tickets::default(), fair().later(), Instant::now());
    let later = Duration::from_millis(2);
    let first = file_one(&tickets, &spec, now + later, large(1, A));
    let second = file_one(&tickets, &fifo, now, large(2, B));
    let read = |id| {
        let file = tickets.file.lock();
        let ticket = file.tickets.get(&id).expect("the ticket waits");
        (ticket.issued, ticket.waiter.deadline)
    };
    assert_eq!(read(second).0, now, "its own clock, under `fifo`");

    tickets.applied(&spec, now + later);
    assert_eq!(read(second).0, read(first).0, "raised to the one in a line");
    assert_eq!(read(second).1 + later, read(first).1, "its own deadline");

    let third = file_one(&tickets, &spec, now + later, of_tenant(3, 0xC));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + later + AGE);
    for id in [first, second, third] {
        assert_eq!(stands(&tickets, id), None, "both waited half their wait");
    }

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, third),
        Some(Wait::Now),
        "under half the wait"
    );
}

/// A push raises no issue to that of a ticket in no line. An older
/// leader's ticket is filed ahead of the tickets that this leader minted,
/// and counts its age from that filing: it waited less than the ones
/// behind it. The document is put in force again, and the ticket behind
/// keeps its issue.
#[test]
fn a_pushed_document_raises_no_issue_behind_a_ticket_in_no_line() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let under = |asked: Asked<'static>| Asked {
        minted_under: term,
        ..asked
    };
    let second = file_one(&tickets, &spec, now, under(large(1, A)));
    let kept = Asked {
        ticket: Some(older | 9),
        ..under(large(2, B))
    };
    let first = file_one(&tickets, &spec, now + AGE, kept);
    assert_eq!(first, older | 9, "under its own number, ahead of the other");

    tickets.applied(&spec, now + AGE);
    let file = tickets.file.lock();
    let issued = file.tickets.get(&second).map(|ticket| ticket.issued);
    assert_eq!(issued, Some(now), "it waited longer than the one ahead");
}

/// A request that a later document lends files into a band that keeps no
/// line, while another band of its order keeps a ring. Its ticket bears
/// its own clock: the raise is the band's own. Only a band whose pass asks
/// its earliest ticket for the ages behind it raises a filing's issue, and
/// a starved ticket of any other band is found by its own clock.
#[test]
fn a_later_documents_filing_keeps_its_own_clock_in_a_band_with_no_line() {
    const HIGHER: i32 = BAND + 50;
    let entries = [
        ((HIGHER, HIGHER), QueueOrder::Fifo),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let pushed = ordered(&entries).later();
    let later = Duration::from_millis(2);
    let higher = |seed| Asked {
        part: LARGE,
        ..asked(HIGHER, seed)
    };
    file_one(&tickets, &spec, now + later, large(1, A));
    file_one(&tickets, &spec, now + later, higher(2));
    let second = file_one(&tickets, &pushed, now, higher(3));
    assert_eq!(lined(&tickets), Some(1), "the other band keeps its ring");

    let file = tickets.file.lock();
    let issued = file.tickets.get(&second).map(|ticket| ticket.issued);
    assert_eq!(issued, Some(now), "no pass asks its band's earliest ticket");
}

/// A ticket's issue is raised within its band alone: no pass asks one
/// band's ticket for another band's age. Two bands say the word. A request
/// of the lower band files first, on the later clock, and the higher
/// band's first ticket keeps its own, the earlier one. So no tenant passes
/// that ticket once it waited half its wait by its own clock, and the next
/// tenant passes it a millisecond under that.
#[test]
fn another_bands_line_raises_no_issue() {
    const HIGHER: i32 = BAND + 50;
    let entries = [
        ((HIGHER, HIGHER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let later = Duration::from_millis(2);
    let higher = |seed, tenant, part| Asked {
        part,
        tenant,
        ..asked(HIGHER, seed)
    };
    file_one(&tickets, &spec, now + later, large(1, A));
    let first = file_one(&tickets, &spec, now, higher(2, A, LARGE));
    let small = file_one(&tickets, &spec, now, higher(3, B, PART));
    let issued = {
        let file = tickets.file.lock();
        file.tickets.get(&first).map(|ticket| ticket.issued)
    };
    assert_eq!(issued, Some(now), "its own clock");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "half the wait");

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(
        stands(&tickets, small),
        Some(Wait::Now),
        "under half the wait"
    );
}

/// A request that a later document lends files under the word behind a
/// ticket that waits by size, and its filing raises its issue to that
/// ticket's. The rings keep the raised issue as their band's latest. So a
/// ticket that files behind it on an earlier clock, once the document is
/// put in force and the ticket by size went, counts its wait from no
/// earlier, and the band's earliest ticket answers for its age. A third
/// tenant passes neither once the first one waited half its wait, and
/// passes both under that.
#[test]
fn the_rings_keep_an_issue_that_a_later_documents_filing_raised() {
    let by_size = ordered(&[((BAND, BAND), QueueOrder::SmallestFirst)]);
    let (tickets, spec, now) = (Tickets::default(), fair().later(), Instant::now());
    let (two, four) = (Duration::from_millis(2), Duration::from_millis(4));
    let sized = file_one(&tickets, &by_size, now + four, large(1, A));
    let first = file_one(&tickets, &spec, now, large(2, A));
    let issued = |id| {
        let file = tickets.file.lock();
        file.tickets.get(&id).map(|ticket| ticket.issued)
    };
    assert_eq!(issued(first), Some(now + four), "raised to the one by size");

    tickets.applied(&spec, now + four);
    tickets.give_up(sized, &spec, now + four);
    let second = file_one(&tickets, &spec, now + two, large(3, B));
    assert_eq!(issued(second), issued(first), "raised to the one in a line");

    let third = file_one(&tickets, &spec, now + four, of_tenant(4, 0xC));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + four + AGE);
    for id in [first, second, third] {
        assert_eq!(stands(&tickets, id), None, "both waited half their wait");
    }

    let under = now + four + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(
        stands(&tickets, third),
        Some(Wait::Now),
        "under half the wait"
    );
}

/// The first ticket of a band whose lines all left keeps its own clock:
/// the band's latest issue went with its last line. A ticket files on the
/// later clock and is given up. The next one files on the earlier clock,
/// behind no ticket, and no tenant passes it once it waited half its wait
/// by that clock.
#[test]
fn a_ticket_keeps_its_own_clock_behind_no_ticket_in_a_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let later = Duration::from_millis(2);
    let gone = file_one(&tickets, &spec, now + later, large(1, A));
    tickets.give_up(gone, &spec, now + later);
    let first = file_one(&tickets, &spec, now, large(2, B));
    let small = file_one(&tickets, &spec, now, of_tenant(3, 0xC));
    let issued = {
        let file = tickets.file.lock();
        file.tickets.get(&first).map(|ticket| ticket.issued)
    };
    assert_eq!(issued, Some(now), "its own clock");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "half the wait");
}

/// A ticket that went in the order's own turns stands in its line still,
/// and raises nobody: the rings hear nothing of that turn, and a filing is
/// raised by a ticket that waits ahead of it alone. Two bands say the
/// word. The higher band's ticket files on the later clock, and takes its
/// turn between two lists of its host, with nothing booked. The band's
/// next ticket files on the earlier clock and keeps it.
#[test]
fn a_ticket_that_waits_no_more_raises_no_issue() {
    const HIGHER: i32 = BAND + 50;
    let entries = [
        ((HIGHER, HIGHER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let later = Duration::from_millis(2);
    let higher = |seed, tenant| Asked {
        part: LARGE,
        tenant,
        ..asked(HIGHER, seed)
    };
    let went = file_one(&tickets, &spec, now + later, higher(1, A));
    file_one(&tickets, &spec, now, large(2, A));
    file_one(&tickets, &spec, now, large(3, B));
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + later);
    spec.pool().unlisted.set(false);
    assert_eq!(stands(&tickets, went), Some(Wait::Now), "one turn a word");
    assert_eq!(lined(&tickets), Some(3), "its line keeps it");

    let next = file_one(&tickets, &spec, now, higher(4, B));
    let issued = {
        let file = tickets.file.lock();
        file.tickets.get(&next).map(|ticket| ticket.issued)
    };
    assert_eq!(issued, Some(now), "no ticket in a line waits ahead");
}

/// A filing's pass may end at a ticket in no line that its own turn left
/// first. The filing then goes on as a turn does: that ticket goes by its
/// arrival, and the ring gives its turns again behind it. A ticket in a
/// line waits ahead of one in no line, and room for three stands open
/// where a third request files: all three go under that filing.
#[test]
fn a_filings_pass_that_ends_at_a_ticket_in_no_line_goes_on_as_a_turn_does() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let first = file_one(&tickets, &spec, now, of_tenant(1, A));
    let unlined = filed_in_no_line(&tickets, now, BAND, 2);

    spec.pool().free.set(3);
    let third = file_one(&tickets, &spec, now, of_tenant(3, B));
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "by the ring");
    assert_eq!(stands(&tickets, unlined), Some(Wait::Now), "by its arrival");
    assert_eq!(
        stands(&tickets, third),
        Some(Wait::Now),
        "by the ring again"
    );
}

/// The entry's first ticket is starved at 500 ms. It takes the room
/// before the ring gives a turn. Its tenant keeps its place with its next
/// ticket, ahead of the other tenant. Half the wait is five seconds.
#[test]
fn a_starved_turn_keeps_its_tenants_place() {
    let entry = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: TERMS.queue_size,
        queue_order: QueueOrder::TenantFair,
        ..BandTerms::NOTHING
    };
    let pool = Pool {
        entries: BandEntries::of([entry]),
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first] = filed(&tickets, &spec, now, [of_tenant(1, A)]);
    let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
    let later = now + threshold / 2;
    let [next, other] = filed(&tickets, &spec, later, [of_tenant(2, A), of_tenant(3, B)]);
    let at = now + threshold;
    assert_eq!(
        next_turn(&tickets, &spec, &[first, next, other], at),
        Some(first)
    );
    assert_eq!(next_turn(&tickets, &spec, &[next, other], at), Some(next));
    assert_eq!(next_turn(&tickets, &spec, &[other], at), Some(other));
}

/// Bands stay strict. Where no tenant of the order's first band has a
/// ticket that fits, no ticket of a lower band goes. And a higher band's
/// first ticket that does not fit holds a lower band's ring back.
#[test]
fn no_lower_band_goes_where_no_tenant_of_the_first_band_fits() {
    let spec = ordered(&[((-50, -50), QueueOrder::TenantFair)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = Asked {
        part: LARGE,
        tenant: A,
        ..asked(-50, 1)
    };
    // The lower band's entry says no order: its ticket joins no line.
    let [first, low] = filed(&tickets, &spec, now, [higher, asked(BAND, 2)]);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, low), None, "a lower band waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 1, "the first band alone is read");

    // The higher band's entry says no order here, and the band is `fifo`.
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

/// A ticket that its host gives up leaves its tenant's line. Its tenant
/// keeps its place with a ticket left, and leaves the ring with none: it
/// joins the back with its next ticket.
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

/// A look whose room went to another request books nothing, and its
/// tenant keeps its place: the pass goes on with the next tenant, and
/// the first one goes at the next turn.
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

/// A ticket filed while its band's entry said another order stands in no
/// ring: a pushed document that turns the order leaves it so. The ring
/// gives it no turn, and gives none while it is the band's earliest
/// ticket: it goes by its arrival first, where it fits, and the tenants'
/// pass behind it.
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

/// No ticket passes one that waited half its wait behind a leader change.
/// A new leader files an older leader's ticket under its own number,
/// ahead of the tickets it minted itself, and counts its age from that
/// filing: the band's earliest ticket is then younger than the one behind
/// it. Such a ticket joins no line, and the ring gives no turn while it is
/// the band's earliest. Here it does not fit, the second ticket waited
/// half its wait, and the third one, which fits, waits. In a line, the
/// older ticket had the pass ask it its age, and the third ticket took a
/// turn by the ring.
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
    assert_eq!(
        waits, [None; 3],
        "nobody passes the second at half its wait"
    );
}

/// An order keeps rings from the first ticket that joins a line, and none
/// before: a ticket that joins none turns no ring. The rings stay behind
/// their last ticket, and a pushed document drops rings that hold none.
#[test]
fn an_order_keeps_rings_from_the_first_ticket_that_joins_a_line() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let plain = filed_in_no_line(&tickets, now, BAND, 1);
    assert_eq!(ring(&tickets), None, "no ticket joined a line");
    let [theirs] = filed(&tickets, &spec, now, [of_tenant(2, A)]);
    assert_eq!(ring(&tickets), Some(vec![theirs]));
    tickets.give_up(theirs, &spec, now);
    assert_eq!(ring(&tickets), Some(vec![]), "behind their last ticket");
    tickets.applied(&spec, now);
    assert_eq!(ring(&tickets), None, "the pushed document drops them");
    assert_eq!(stands(&tickets, plain), None, "the other ticket waits on");
}

/// A ticket joins its tenant's line at its filing, under the filing's own
/// hold of the file's lock: no turn comes between the two. A ticket of a
/// band whose entry says another order joins none, whatever tenant its
/// request states, and an order that no such ticket joined keeps no rings.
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

/// Requests that state no tenant stand in the one line. Where every request
/// of a band states none, the band is `fifo`: no ticket passes the line's
/// earliest one. The validator refuses the word under a host that states
/// no tenant, so a band comes here by its requests alone.
#[test]
fn where_no_request_states_a_tenant_the_band_is_fifo() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, small] = filed(&tickets, &spec, now, [large(1, NONE), of_tenant(2, NONE)]);
    assert_eq!(next_turn(&tickets, &spec, &[first, small], now), None);
    assert_eq!(spec.pool().looks.get(), 1, "the line's earliest alone");
}

/// The filing of a ticket runs the ring too, under the filing's own hold
/// of the file's lock: a request that fits arrives behind a waiting ticket
/// of its band that does not fit, takes a ticket, and its turn comes at
/// once, as its tenant's earliest ticket. The ask's answer is the ticket
/// all the same.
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

    // A second ticket of the first tenant fits too, and waits: its
    // tenant's earliest ticket is the one that is looked at.
    spec.pool().booked.set(0);
    let behind = file_one(&tickets, &spec, now, of_tenant(3, A));
    assert_eq!(stands(&tickets, behind), None);
}

/// The order's own turns tell the rings nothing: no turn of another order
/// pays for them. Between two lists of its host a pool gives one ticket
/// its turn with nothing booked, by arrival, and the ticket's line keeps
/// it. The next pass meets it at the line's front and drops it there: its
/// tenant's next ticket takes the tenant's turn in that same pass.
#[test]
fn a_ticket_that_went_in_the_orders_own_turns_leaves_its_line_at_a_pass() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let arrivals = [of_tenant(1, A), of_tenant(2, A), of_tenant(3, B)];
    let [first, second, other] = filed(&tickets, &spec, now, arrivals);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "one turn a word");
    assert_eq!(stands(&tickets, second), None);
    assert_eq!(
        ring(&tickets),
        Some(vec![first, other]),
        "its line keeps it"
    );

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let turned = [second, other].map(|id| stands(&tickets, id) == Some(Wait::Now));
    assert_eq!(turned, [true, true], "each tenant's ticket that waits");
    assert_eq!(spec.pool().looks.get(), 2, "no look at the one that went");
    assert_eq!(ring(&tickets), Some(vec![]), "no line is left");
}

/// A ticket that joins a line while no other ticket waits has the rings
/// drop all they hold: it went in the order's own turns. A pool with no
/// worker gives every ticket its turn so.
#[test]
fn a_ticket_that_joins_a_line_alone_has_the_rings_drop_what_went() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [first, second] = filed(&tickets, &spec, now, [of_tenant(1, A), of_tenant(2, B)]);
    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().unstaffed.set(false);
    let went = [first, second].map(|id| stands(&tickets, id) == Some(Wait::Now));
    assert_eq!(went, [true, true], "a pool with no worker");
    assert_eq!(ring(&tickets), Some(vec![first, second]), "their lines");
    let [next] = filed(&tickets, &spec, now, [of_tenant(3, B)]);
    assert_eq!(ring(&tickets), Some(vec![next]), "the one that waits");
}

/// The rings hold fewer than twice the tickets that wait. One tenant's
/// tickets take their turns by arrival, one a wake, between two lists of
/// their host: the line keeps each. A filing that finds as many of those
/// in the rings as tickets wait has the rings drop them first. One that
/// finds fewer drops none.
#[test]
fn the_rings_hold_fewer_than_twice_the_tickets_that_wait() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [1, 2, 3, 4].map(|seed| of_tenant(seed, A));
    let [first, second, third, fourth] = filed(&tickets, &spec, now, asked);
    let by_arrival = |id: u64| {
        spec.pool().unlisted.set(true);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, id), Some(Wait::Now), "one turn a word");
    };
    by_arrival(first);
    by_arrival(second);
    assert_eq!(lined(&tickets), Some(4), "two that wait, two that went");
    // Three tickets wait with the new one: four in the rings are under
    // twice that less one, and stay.
    let [fifth] = filed(&tickets, &spec, now, [of_tenant(5, A)]);
    assert_eq!(lined(&tickets), Some(5));
    by_arrival(third);
    // Three wait again, and the rings hold five: the three that went go.
    let [sixth] = filed(&tickets, &spec, now, [of_tenant(6, A)]);
    assert_eq!(lined(&tickets), Some(3), "the three that wait");
    assert_eq!(ring(&tickets), Some(vec![fourth]), "one line, its front");
    let mut waiting = vec![fourth, fifth, sixth];
    let mut turns = Vec::new();
    while let Some(id) = next_turn(&tickets, &spec, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    assert_eq!(turns, [fourth, fifth, sixth]);
}

/// A pushed document has the rings drop the tickets that wait no more,
/// and drops rings in which no ticket waits then.
#[test]
fn a_pushed_document_drops_rings_in_which_no_ticket_waits() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let plain = filed_in_no_line(&tickets, now, BAND, 1);
    let [first, second] = filed(&tickets, &spec, now, [of_tenant(2, A), of_tenant(3, A)]);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, plain), Some(Wait::Now), "the earliest");
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(ring(&tickets), Some(vec![first]), "its line keeps it");
    tickets.applied(&spec, now);
    assert_eq!(ring(&tickets), Some(vec![second]), "the one that waits");
    assert_eq!(lined(&tickets), Some(1));

    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    tickets.applied(&spec, now);
    assert_eq!(ring(&tickets), None, "no ticket waits in a line");
}

/// Under a controller the ring is the fleet's: one tenant's requests
/// through two gateways stand in one line, and each turn is listed for
/// the gateway that holds its ticket.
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

/// The file's close takes every ticket out of its tenant's line, as it
/// takes it out of the order of arrival, and the order keeps no rings
/// behind the close.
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
