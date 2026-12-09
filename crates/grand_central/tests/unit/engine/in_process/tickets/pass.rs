//! A band's pass under an order of the cases' own: the pass asks the
//! order for the band's next ticket, books the part of each one it is
//! given, and tells the order what became of it. An order that gives its
//! band's every turn chooses before the earliest ticket's turn until
//! that ticket has waited half its longest wait.
//!
//! Each filing of the cases takes one look at its own part
//! ([`File::fits_behind`]). A case that counts the looks of a turn sets the
//! count to nothing behind its filings.

use super::*;
use crate::engine::{
    framework::admission::BandTerms,
    in_process::tickets::{order::Key, Ticket},
};

/// Half the one-second wait. From this age no ticket of the band passes
/// one that waited it.
const AGE: Duration = Duration::from_millis(500);

/// The band of the cases' tickets.
const BAND: i32 = -100;

thread_local! {
    /// What the cases' order heard: each ticket it gave, and whether its
    /// part booked.
    static HEARD: RefCell<Vec<(u64, bool)>> = const { RefCell::new(Vec::new()) };
}

/// An order of the cases' own, which gives its band's every turn: the
/// band's tickets from the latest back, each one that would fit.
struct Latest(Vec<Key>);

impl Chooses for Latest {
    const EVERY_TURN: bool = true;

    fn start(order: &Order, band: i32) -> Self {
        let of_band = (Reverse(band), u64::MIN)..=(Reverse(band), u64::MAX);
        Self(order.range(of_band).copied().collect())
    }

    fn next<'t>(
        &mut self,
        _: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        (band, ..): Asks,
    ) -> Look<'t> {
        let Some(at) = self.0.pop() else {
            return Look::End;
        };
        match tickets.get_mut(&at.1) {
            Some(ticket) if room.candidate(ticket.part, ticket.pools, band) => {
                Look::Take(at, ticket)
            }
            _ => Look::Past,
        }
    }

    fn went(&mut self, _: &mut Order, key: Key, booked: bool) {
        HEARD.with_borrow_mut(|heard| heard.push((key.1, booked)));
    }
}

/// A document whose one room has no free place and holds 64 tickets. Its
/// one entry names the cases' band and states a one-second wait with no
/// starvation threshold. Its `best-fit` pass stops once the earliest
/// ticket has waited [`AGE`]. A blind room gives that order no candidate.
fn every_turn() -> Spec {
    let entry = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::BestFit,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([entry]),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// Three tickets of the cases' band under `spec`, filed at `now`: their
/// numbers, the earliest first.
fn three(tickets: &Tickets, spec: &Spec, now: Instant) -> [u64; 3] {
    [1, 2, 3].map(|seed| held(tickets.admit(&asked(BAND, seed), spec.pool(), spec, now)))
}

/// The starved tickets' pass, as an arrival asks it ([`File::starved`]),
/// then one pass of the cases' own order over their band
/// ([`File::pass`]): the first two steps of a band's turn, as the file
/// takes them under an order with a build ([`File::turns_ahead`]). The
/// turns by arrival behind the pass are that road's own: a case that asks
/// for them wakes the order.
fn turn(tickets: &Tickets, room: &dyn Room, now: Instant) {
    let mut file = tickets.file.lock();
    let file = &mut *file;
    let waits = file.held.get_mut(ADMISSION).expect("tickets wait");
    let order = waits.orders.get_mut(MODEL).expect("tickets wait");
    let (filed, turned) = (&mut file.tickets, &mut file.turned);
    File::starved::<false>(filed, turned, (&mut *order, &mut waits.waiting), room, now);
    let (_, until) = room.entries().order_of(BAND);
    let asks = (BAND, now, Duration::from_millis(until.into()));
    File::pass::<Latest>(filed, turned, (order, &mut waits.waiting), room, asks);
}

/// Room opens that the band's earliest ticket fits. Under an order that
/// gives its band's every turn the band's pass goes first: the order
/// chooses, here the latest ticket, and hears that its part booked. The
/// earliest ticket waits on.
#[test]
fn the_pass_chooses_where_the_bands_earliest_ticket_fits() {
    let spec = every_turn();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, last] = three(&tickets, &spec, now);
    assert!(spec.pool().entries.every_turn());

    spec.pool().free.set(1);
    HEARD.take();
    turn(&tickets, spec.pool(), now);
    assert_eq!(stands(&tickets, last), Some(Wait::Now), "its choice");
    assert_eq!(stands(&tickets, first), None, "the earliest waits on");
    assert_eq!(stands(&tickets, second), None, "the room went once");
    assert_eq!(spec.pool().booked.get(), 1, "the turn books its part");
    assert_eq!(HEARD.take(), [(last, true)]);
}

/// The booking judges again: a look whose room went to another request
/// books nothing. The order hears it, the ticket waits on, and the pass
/// asks for the next one.
#[test]
fn the_order_hears_a_booking_that_lost_its_room() {
    let spec = every_turn();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, last] = three(&tickets, &spec, now);

    spec.pool().free.set(1);
    spec.pool().loses.set(1);
    HEARD.take();
    turn(&tickets, spec.pool(), now);
    assert_eq!(HEARD.take(), [(last, false), (second, true)]);
    assert_eq!(stands(&tickets, last), None, "its room went");
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(stands(&tickets, first), None);
}

/// The earliest ticket waited half its longest wait and does not fit.
/// The pass skips the order that gives every turn. The fitting ticket waits.
#[test]
fn the_pass_skips_the_order_when_the_earliest_ticket_has_waited_half_its_wait() {
    let spec = every_turn();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let large = Asked {
        part: Part {
            tokens: 64,
            uncached: 0,
        },
        ..asked(BAND, 1)
    };
    let first = held(tickets.admit(&large, spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(BAND, 2), spec.pool(), &spec, now + AGE));

    spec.pool().free.set(1);
    spec.pool().largest.set(PART.tokens);
    spec.pool().looks.set(0);
    HEARD.take();
    turn(&tickets, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "it fits, and waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 0, "the order is asked nothing");
    assert!(HEARD.take().is_empty());
}

/// The order goes first, and then the band's earliest ticket, by arrival,
/// where it fits: the file tries that ticket once, behind the band's pass
/// ([`File::turns_ahead`]). Here the next booking is lost, and nothing
/// goes: the turn's own loop does not follow, which would have tried the
/// ticket again and found the room. The room's looks are blind, so the
/// pass of the entry's order gives no turn: at the next turn the earliest
/// ticket goes by arrival, and no look was counted at any.
#[test]
fn behind_the_pass_a_turn_tries_the_earliest_ticket_by_arrival() {
    let spec = every_turn();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, last] = three(&tickets, &spec, now);

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    spec.pool().blind.set(true);
    spec.pool().loses.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().loses.get(), 0, "one try, behind the pass");
    assert_eq!(stands(&tickets, first), None, "its room went");

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "by arrival");
    assert_eq!(stands(&tickets, second), None, "the room went once");
    assert_eq!(stands(&tickets, last), None);
    assert_eq!(spec.pool().looks.get(), 0, "its pass gave no turn");
}
