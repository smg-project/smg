//! The order `tenant-fair` in the file of tickets: under an entry whose
//! queue says it, a band's tenants take turns in a ring, each with its
//! earliest ticket where that ticket fits. Requests of no tenant take
//! turns as one tenant, nobody passes a starved ticket, and bands stay
//! strict among themselves. The rings' own cases stand with them
//! (tests/unit/engine/in_process/tickets/tenant_fair/tests.rs).

use super::*;
use crate::engine::framework::admission::BandTerms;

/// The age the cases' entries state: half a second.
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

/// The band of a queue over that one, and the band of a queue under it.
const UPPER: i32 = BAND + 50;
const LOWER: i32 = BAND - 50;

/// A document whose one room has no free place, takes a part of eight
/// tokens at the most and holds 64 tickets. It lists one entry for each
/// range of `entries`, which ages at half a second and states the order.
fn ordered(entries: &[((i32, i32), QueueOrder)]) -> Spec {
    putting_out(entries, &[])
}

/// [`ordered`], where each entry may put a placed request out as `rights`
/// says of it, in the entries' order.
fn putting_out(entries: &[((i32, i32), QueueOrder)], rights: &[bool]) -> Spec {
    let listed = entries.iter().map(|&(bands, queue_order)| BandTerms {
        bands,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 64,
        queue_order,
        reserved_share: 0.0,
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

/// The document of most cases: one entry for [`BAND`] that says
/// `tenant-fair`.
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

/// The turns of `waiting` while room opens for one request at a time
/// ([`next_turn`]): their numbers in the order the turns came.
fn turns_on(tickets: &Tickets, spec: &Spec, mut waiting: Vec<u64>, now: Instant) -> Vec<u64> {
    let mut turns = Vec::new();
    while let Some(id) = next_turn(tickets, spec, &waiting, now) {
        waiting.retain(|waits| *waits != id);
        turns.push(id);
    }
    turns
}

/// A document of three `tenant-fair` queues, one for each of [`UPPER`],
/// [`BAND`] and [`LOWER`], and the later document that joins them in one.
fn three_queues() -> (Spec, Spec) {
    let fair = |bands: (i32, i32)| (bands, QueueOrder::TenantFair);
    let apart = [(UPPER, UPPER), (BAND, BAND), (LOWER, LOWER)].map(fair);
    (ordered(&apart), ordered(&[fair((LOWER, UPPER))]).later())
}

/// `asked`, as an arrival of `band`.
fn of_band(band: i32, asked: Asked<'static>) -> Asked<'static> {
    Asked { band, ..asked }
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

/// Nobody passes a starved ticket. At its threshold the band's earliest
/// ticket is starved: it is tried first, and where it does not fit no
/// tenant takes a turn by the ring. A millisecond under that age the
/// next tenant's ticket goes.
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

/// A starved ticket's turn moves no tenant: its tenant keeps its place in
/// the ring with its next ticket, ahead of a tenant that joined later. A
/// turn by the ring would have sent it behind that tenant.
#[test]
fn a_starved_turn_keeps_its_tenants_place() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [old] = filed(&tickets, &spec, now, [of_tenant(1, A)]);
    let later = now + AGE / 2;
    let [next, other] = filed(&tickets, &spec, later, [of_tenant(2, A), of_tenant(3, B)]);
    // At the first ticket's threshold it alone is starved, and takes the
    // room for one by its arrival.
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

/// No ticket passes a starved one behind a leader change. A new leader
/// files an older leader's ticket under its own number, ahead of the
/// tickets it minted itself, and counts its age from that filing: the
/// band's earliest ticket is then younger than the one behind it. Such a
/// ticket joins no line, and the ring gives no turn while it is the
/// band's earliest. Here it does not fit, the second ticket is starved,
/// and the third one, which fits, waits. In a line, the older ticket had
/// the pass ask it its age, and the third ticket took a turn by the ring.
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
    tickets.pushing().applied(&spec, now);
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
/// their host: the line keeps each. A filing of another tenant that finds
/// as many of those in the rings as tickets wait has the rings drop them
/// first. One that finds fewer drops none. The tenant's own filing would
/// drop them from its line at once ([`Rings::file`]).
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
    let [fifth] = filed(&tickets, &spec, now, [of_tenant(5, B)]);
    assert_eq!(lined(&tickets), Some(5));
    by_arrival(third);
    // Three wait again, and the rings hold five: the three that went go.
    let [sixth] = filed(&tickets, &spec, now, [of_tenant(6, B)]);
    assert_eq!(lined(&tickets), Some(3), "the three that wait");
    let fronts = Some(vec![fourth, fifth]);
    assert_eq!(ring(&tickets), fronts, "two lines, each one's front");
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
    tickets.pushing().applied(&spec, now);
    assert_eq!(ring(&tickets), Some(vec![second]), "the one that waits");
    assert_eq!(lined(&tickets), Some(1));

    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    tickets.pushing().applied(&spec, now);
    assert_eq!(ring(&tickets), None, "no ticket waits in a line");
}

/// A pushed document that gives a `tenant-fair` queue another priority
/// files its waiting tickets under that queue, each in its tenant's line
/// still: the ring gives the turns on. Here one tenant's ticket is too
/// large for the room and stands first, and another tenant's fits. Behind
/// the push the second tenant takes the turn, as it would ahead of it.
#[test]
fn a_pushed_document_that_moves_a_queue_keeps_its_tickets_in_their_lines() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let [blocked, fits] = filed(&tickets, &spec, now, [large(1, A), of_tenant(2, B)]);
    // The later document's queue states a higher priority and holds the
    // tickets' band still: each ticket moves under that priority.
    let moved = ordered(&[((BAND, BAND + 10), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&moved, now);
    assert_eq!(lined(&tickets), Some(2), "each in its tenant's line");
    let turned = next_turn(&tickets, &moved, &[blocked, fits], now);
    assert_eq!(turned, Some(fits), "the ring passes the large ticket");
}

/// The tenants keep the order of their turns across such a push: each
/// moves with its place in the ring. Two tenants wait with two tickets
/// each, and the first takes a turn, so the next turn is the second
/// one's. A pushed document then gives the queue another priority. Behind
/// it the second tenant takes that turn, and the two take turns on.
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
    let turns = turns_on(&tickets, &moved, vec![b1, a2, b2], now);
    assert_eq!(turns, [b1, a2, b2]);
}

/// Two `tenant-fair` queues that a pushed document joins in one keep no
/// ticket in a line ahead of one that waited longer. A new leader files
/// an older leader's ticket under its own number and counts its age from
/// that filing. Alone in its queue it stands in its tenant's line. The
/// pushed document joins that queue with one whose tickets waited longer:
/// the older number stands first among them, and leaves its line. The
/// ring then gives no turn while it is the queue's earliest ticket. Here
/// it does not fit, the second ticket is starved, and the third one,
/// which fits, waits.
#[test]
fn a_pushed_document_that_joins_two_queues_lines_no_ticket_ahead_of_a_longer_wait() {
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
    // The upper queue holds no other ticket: the older number joins its
    // tenant's line there.
    let kept = Asked {
        ticket: Some(older | 9),
        band: UPPER,
        ..under(large(3, A))
    };
    let first = file_one(&tickets, &spec, now + AGE, kept);
    assert_eq!(first, older | 9, "under its own number");
    assert_eq!(lined(&tickets), Some(3), "each in a line of its queue");

    // The later document holds the bands of both queues in one.
    let joined = ordered(&[((BAND, UPPER), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&joined, now + AGE);
    assert_eq!(lined(&tickets), Some(2), "the older number left its line");

    joined.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, joined.pool(), now + AGE);
    let waits = [first, second, third].map(|id| stands(&tickets, id));
    assert_eq!(waits, [None; 3], "the second is starved: nobody passes it");
}

/// A ticket that stands in no line and moves at such a push is held to
/// the same rule: the order holds its lines to their waits behind that
/// move too. Here the lower queue says `fifo`, so its ticket stands in no
/// line. The upper queue holds the older number, in its tenant's line, and
/// behind it another tenant's ticket, which fits. The pushed document
/// joins the two in one `tenant-fair` queue: the older number stands
/// first, ahead of the lower queue's ticket, which waited longer, and
/// leaves its line. The ring gives no turn past that starved ticket.
#[test]
fn a_pushed_document_that_moves_a_ticket_of_no_line_lines_no_ticket_ahead_of_a_longer_wait() {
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

/// Where two `tenant-fair` queues meet in a third, a tenant that stands in
/// both and took no turn keeps the earlier of its two places, whichever
/// of its tickets the push moves first ([`Rings::met`]). Two tenants wait
/// in both queues, and the first one is next in each. Behind the push the
/// first tenant takes the next turn, and the two take turns on.
#[test]
fn a_pushed_document_that_joins_two_queues_gives_a_tenant_the_earlier_of_its_places() {
    let entries = [
        ((UPPER, UPPER), QueueOrder::TenantFair),
        ((BAND, BAND), QueueOrder::TenantFair),
    ];
    let (tickets, spec, now) = (Tickets::default(), ordered(&entries), Instant::now());
    let asked = [
        of_tenant(1, A),
        of_tenant(2, B),
        of_band(UPPER, of_tenant(3, A)),
        of_band(UPPER, of_tenant(4, B)),
    ];
    let [a1, b1, a2, b2] = filed(&tickets, &spec, now, asked);
    // The later document's one queue states a priority over both: every
    // ticket moves, in the order of the file's map.
    let joined = ordered(&[((BAND, UPPER + 10), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&joined, now);
    let turns = turns_on(&tickets, &joined, vec![a1, b1, a2, b2], now);
    assert_eq!(turns, [a1, b1, a2, b2]);
}

/// A tenant that stands alone in its queue's ring takes its turns there
/// with no move, and the rings keep the count at its last one
/// ([`Rings::back`]). A pushed document that joins that queue with
/// others reads it. Here one tenant waits with two tickets in the middle
/// queue and takes a turn there, while another tenant waits in the lower
/// queue. The first one then files a ticket in the upper queue. Behind a
/// push that joins the three queues the second tenant goes first: it
/// waited through the first one's turn.
#[test]
fn a_pushed_document_that_joins_queues_gives_a_lone_tenant_no_second_turn() {
    let ((spec, joined), now) = (three_queues(), Instant::now());
    let tickets = Tickets::default();
    let asked = [
        of_tenant(1, A),
        of_tenant(2, A),
        of_band(LOWER, of_tenant(3, B)),
    ];
    let [a1, a2, b1] = filed(&tickets, &spec, now, asked);
    let went = next_turn(&tickets, &spec, &[a1, a2, b1], now);
    assert_eq!(went, Some(a1), "the middle queue's only tenant");
    let a3 = file_one(&tickets, &spec, now, of_band(UPPER, of_tenant(4, A)));
    tickets.pushing().applied(&joined, now);
    let turns = turns_on(&tickets, &joined, vec![a2, b1, a3], now);
    assert_eq!(turns, [b1, a2, a3]);
}

/// A tenant that stands in two of the queues that a push joins, and took
/// a turn in one, stands where that turn sent it: the place it joined
/// the other queue at gives it no turn ahead of a tenant that waited
/// meanwhile ([`Rings::met`]). Here the first tenant waits
/// in the middle queue, and with two tickets in the upper one, where it
/// takes a turn. The second tenant waits in the lower queue since ahead
/// of that turn, and goes first behind the push.
#[test]
fn a_pushed_document_that_joins_queues_keeps_a_tenant_behind_its_last_turn() {
    let ((spec, joined), now) = (three_queues(), Instant::now());
    let tickets = Tickets::default();
    let asked = [
        of_tenant(1, A),
        of_band(LOWER, of_tenant(2, B)),
        of_band(UPPER, of_tenant(3, A)),
        of_band(UPPER, of_tenant(4, A)),
    ];
    let [middle, b1, top, next] = filed(&tickets, &spec, now, asked);
    let went = next_turn(&tickets, &spec, &[middle, b1, top, next], now);
    assert_eq!(went, Some(top), "the upper queue goes first");
    tickets.pushing().applied(&joined, now);
    let turns = turns_on(&tickets, &joined, vec![middle, b1, next], now);
    assert_eq!(turns, [b1, middle, next]);
}

/// A document of two `tenant-fair` queues, one for [`UPPER`] and one for
/// [`BAND`].
fn two_queues() -> Spec {
    let fair = |band: i32| ((band, band), QueueOrder::TenantFair);
    ordered(&[fair(UPPER), fair(BAND)])
}

/// No tenant gains a turn by the place it holds in the other queue, where
/// the two meet. Here the first tenant is next in both queues. It waits
/// in the lower one ahead of the second tenant. In the upper one it takes
/// a turn, and then the second tenant does, with its only ticket there,
/// and files there again. Behind the push the first tenant takes the next
/// turn, and the two take turns on: the second tenant's place of the
/// lower queue does not put it ahead.
#[test]
fn a_pushed_document_that_joins_two_queues_gives_no_turn_by_a_tenants_other_place() {
    let (tickets, spec, now) = (Tickets::default(), two_queues(), Instant::now());
    let asked = [
        of_tenant(1, A),
        of_tenant(2, B),
        of_band(UPPER, of_tenant(3, A)),
        of_band(UPPER, of_tenant(4, A)),
        of_band(UPPER, of_tenant(5, B)),
    ];
    let [a_low, b_low, a_up, a_next, b_up] = filed(&tickets, &spec, now, asked);
    let mut waiting = vec![a_low, b_low, a_up, a_next, b_up];
    for served in [a_up, b_up] {
        let went = next_turn(&tickets, &spec, &waiting, now);
        assert_eq!(went, Some(served), "a turn of the upper ring");
        waiting.retain(|waits| *waits != served);
    }
    let b_next = file_one(&tickets, &spec, now, of_band(UPPER, of_tenant(6, B)));
    waiting.push(b_next);
    let joined = ordered(&[((BAND, UPPER), QueueOrder::TenantFair)]).later();
    tickets.pushing().applied(&joined, now);
    let turns = turns_on(&tickets, &joined, waiting, now);
    assert_eq!(turns, [a_low, b_low, a_next, b_next]);
}

/// A ticket whose turn came by its arrival stands in its tenant's line
/// until a pass drops it, and a pushed document has the rings drop it
/// ahead of its moves: a line of such tickets alone holds no place. The
/// turn that the line took by the ring stands all the same, as where a
/// ticket is given up ([`Rings::keep_place`]). Here the first tenant
/// waits in the lower queue ahead of the second. In the upper queue it
/// takes a turn of the ring, and its last ticket there takes a turn by
/// its arrival. The push joins the two queues under the upper queue's
/// priority, or under another one: behind either, the second tenant goes
/// first, which took no turn.
#[test]
fn a_pushed_document_reads_no_place_of_a_line_whose_tickets_wait_no_more() {
    for under in [UPPER, UPPER + 10] {
        let (tickets, spec, now) = (Tickets::default(), two_queues(), Instant::now());
        let asked = [
            of_tenant(1, A),
            of_tenant(2, B),
            of_band(UPPER, of_tenant(3, A)),
            of_band(UPPER, of_tenant(4, A)),
        ];
        let [a_low, b_low, first, last] = filed(&tickets, &spec, now, asked);
        let went = next_turn(&tickets, &spec, &[a_low, b_low, first, last], now);
        assert_eq!(went, Some(first), "a turn of the upper ring");
        spec.pool().unlisted.set(true);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, last), Some(Wait::Now), "by its arrival");
        let joined = ordered(&[((BAND, under), QueueOrder::TenantFair)]).later();
        tickets.pushing().applied(&joined, now);
        let turns = turns_on(&tickets, &joined, vec![a_low, b_low], now);
        assert_eq!(turns, [b_low, a_low], "joined under {under}");
    }
}

/// A ticket that a tenant files in a second queue costs it no turn that
/// the first queue owes it, where the two meet. Here the second tenant
/// waits with two tickets in the lower queue ahead of the first tenant
/// and takes a turn, so the next turn there is the first tenant's. The
/// first tenant then files a ticket in the upper queue, which holds no
/// other. The push joins the two queues under the upper queue's
/// priority, or under another one: behind either, the first tenant takes
/// the next turn.
#[test]
fn a_pushed_document_that_joins_two_queues_keeps_the_turn_a_tenant_is_owed() {
    for under in [UPPER, UPPER + 10] {
        let (tickets, spec, now) = (Tickets::default(), two_queues(), Instant::now());
        let asked = [of_tenant(1, B), of_tenant(2, B), of_tenant(3, A)];
        let [b1, b2, a1] = filed(&tickets, &spec, now, asked);
        let went = next_turn(&tickets, &spec, &[b1, b2, a1], now);
        assert_eq!(went, Some(b1), "the second tenant's turn");
        let a2 = file_one(&tickets, &spec, now, of_band(UPPER, of_tenant(4, A)));
        let joined = ordered(&[((BAND, under), QueueOrder::TenantFair)]).later();
        tickets.pushing().applied(&joined, now);
        let turns = turns_on(&tickets, &joined, vec![b2, a1, a2], now);
        assert_eq!(turns, [a1, b2, a2], "joined under {under}");
    }
}

/// A ticket that its host gives up takes no turn off its tenant's record
/// ([`Rings::keep_place`]). Here the second tenant waits in the lower
/// queue ahead of the first, and each holds two tickets in the upper
/// queue, where the second tenant takes a turn and then the first. The
/// first tenant's host gives its other upper ticket up, and the tenant
/// files there again: the second tenant is next in both queues. The push
/// joins the two queues under the upper queue's priority, or under
/// another one: behind either, the second tenant takes the next turn.
#[test]
fn a_pushed_document_that_joins_two_queues_keeps_the_turn_of_a_line_given_up() {
    for under in [UPPER, UPPER + 10] {
        let (tickets, spec, now) = (Tickets::default(), two_queues(), Instant::now());
        let asked = [
            of_tenant(1, B),
            of_tenant(2, A),
            of_band(UPPER, of_tenant(3, B)),
            of_band(UPPER, of_tenant(4, B)),
            of_band(UPPER, of_tenant(5, A)),
            of_band(UPPER, of_tenant(6, A)),
        ];
        let [b_low, a_low, b_up, b_next, a_up, a_gone] = filed(&tickets, &spec, now, asked);
        let mut waiting = vec![b_low, a_low, b_up, b_next, a_up, a_gone];
        for served in [b_up, a_up] {
            let went = next_turn(&tickets, &spec, &waiting, now);
            assert_eq!(went, Some(served), "a turn of the upper ring");
            waiting.retain(|waits| *waits != served);
        }
        tickets.give_up(a_gone, &spec, now);
        let a_next = file_one(&tickets, &spec, now, of_band(UPPER, of_tenant(7, A)));
        let joined = ordered(&[((BAND, under), QueueOrder::TenantFair)]).later();
        tickets.pushing().applied(&joined, now);
        let turns = turns_on(&tickets, &joined, vec![b_low, a_low, b_next, a_next], now);
        assert_eq!(
            turns,
            [b_low, a_low, b_next, a_next],
            "joined under {under}"
        );
    }
}

/// The turn that took a tenant's only ticket of a queue goes with that
/// queue where a push joins it with another one, though no ticket of it
/// moves ([`Rings::met`]). Here the first tenant waits in the lower queue
/// ahead of the second, and a turn of the upper queue takes its only
/// ticket there. The push joins the two queues under the upper queue's
/// priority, or under another one: behind either, the second tenant takes
/// the next turn.
#[test]
fn a_pushed_document_that_joins_an_emptied_queue_keeps_the_turn_it_gave() {
    for under in [UPPER, UPPER + 10] {
        let (tickets, spec, now) = (Tickets::default(), two_queues(), Instant::now());
        let asked = [
            of_tenant(1, A),
            of_tenant(2, B),
            of_band(UPPER, of_tenant(3, A)),
        ];
        let [a_low, b_low, a_up] = filed(&tickets, &spec, now, asked);
        let went = next_turn(&tickets, &spec, &[a_low, b_low, a_up], now);
        assert_eq!(went, Some(a_up), "a turn of the upper ring");
        let joined = ordered(&[((BAND, under), QueueOrder::TenantFair)]).later();
        tickets.pushing().applied(&joined, now);
        let turns = turns_on(&tickets, &joined, vec![a_low, b_low], now);
        assert_eq!(turns, [b_low, a_low], "joined under {under}");
    }
}

/// A tenant keeps no place by a ticket whose turn came by its arrival.
/// Such a ticket stands in its tenant's line until a pass drops it, or
/// until its tenant files again: that filing drops it, and the tenant
/// joins the ring's back, as one that left the ring does. Here the first
/// tenant's only ticket takes its turn by arrival, between two worker
/// lists, and the tenant files again. It stands behind the second
/// tenant, which waited meanwhile, and takes its turn behind it.
#[test]
fn a_tenant_that_files_again_takes_no_place_of_a_ticket_that_had_its_turn() {
    let (tickets, spec, now) = (Tickets::default(), fair(), Instant::now());
    let asked = [of_tenant(1, A), of_tenant(2, B)];
    let [gone, waits] = filed(&tickets, &spec, now, asked);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, gone), Some(Wait::Now), "by its arrival");
    assert_eq!(ring(&tickets), Some(vec![gone, waits]), "its line keeps it");
    let again = file_one(&tickets, &spec, now, of_tenant(3, A));
    assert_eq!(
        ring(&tickets),
        Some(vec![waits, again]),
        "at the ring's back"
    );
    let later = fair().later();
    tickets.pushing().applied(&later, now);
    let turns = turns_on(&tickets, &later, vec![waits, again], now);
    assert_eq!(turns, [waits, again]);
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
