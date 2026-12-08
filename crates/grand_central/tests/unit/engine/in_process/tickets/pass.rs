//! A band's pass under an order of the cases' own: the pass asks the
//! order for the band's next ticket, books the part of each one it is
//! given, and tells the order what became of it. An order that gives its
//! band's every turn goes ahead of the band's earliest ticket.
//!
//! Each filing of the cases takes one look at its own part
//! ([`File::fits_behind`]). A case that counts the looks of a turn sets the
//! count to nothing behind its filings.

use super::*;
use crate::engine::{
    framework::admission::BandTerms,
    in_process::tickets::{order::Key, Ticket},
};

/// The age the cases' entry states: half a second.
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
/// one entry names the cases' band, ages at half a second, and says
/// `best-fit`: a word whose order gives every turn. Where that order
/// would choose, the cases blind the room's looks, so that it finds no
/// ticket to give and their own order chooses alone.
fn every_turn() -> Spec {
    let entry = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 64,
        queue_order: QueueOrder::BestFit,
        reserved_share: 0.0,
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

/// What goes ahead of the turns of the cases' order, as a turn asks it
/// ([`File::starved`]), then one pass of the cases' own order over their
/// band where `passes` ([`File::pass`]): the two steps of a band's turn,
/// as the file takes them under an order with a build. The first step
/// runs the pass of the entry's own order: the room's looks are blind
/// there, so that pass gives no turn.
fn turn(tickets: &Tickets, room: &Pool, now: Instant, passes: bool) {
    let mut file = tickets.file.lock();
    let file = &mut *file;
    let waits = file.held.get_mut(ADMISSION).expect("tickets wait");
    let order = waits.orders.get_mut(MODEL).expect("tickets wait");
    let (filed, turned) = (&mut file.tickets, &mut file.turned);
    room.blind.set(true);
    File::starved::<true>(filed, turned, (&mut *order, &mut waits.waiting), room, now);
    room.blind.set(false);
    if passes {
        let asks = (BAND, now, AGE);
        File::pass::<Latest>(filed, turned, (order, &mut waits.waiting), room, asks);
    }
}

/// Room opens that the band's earliest ticket fits. Under an order that
/// gives its band's every turn the ticket takes none by arrival: the
/// band's pass goes first. The order then chooses, here the latest
/// ticket, and hears that its part booked.
#[test]
fn the_pass_chooses_where_the_bands_earliest_ticket_fits() {
    let spec = every_turn();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, last] = three(&tickets, &spec, now);
    assert!(spec.pool().entries.every_turn());

    spec.pool().free.set(1);
    turn(&tickets, spec.pool(), now, false);
    assert_eq!(spec.pool().booked.get(), 0, "no turn by arrival");
    assert_eq!(stands(&tickets, first), None, "it fits, and waits");

    HEARD.take();
    turn(&tickets, spec.pool(), now, true);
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
    turn(&tickets, spec.pool(), now, true);
    assert_eq!(HEARD.take(), [(last, false), (second, true)]);
    assert_eq!(stands(&tickets, last), None, "its room went");
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(stands(&tickets, first), None);
}

/// Nobody passes a starved ticket. The band's earliest ticket waited its
/// entry's threshold and does not fit the room: the pass of an order that
/// gives every turn asks that ticket its age first, and asks the order
/// nothing.
#[test]
fn a_starved_earliest_ticket_ends_the_pass_ahead_of_the_order() {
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
    turn(&tickets, spec.pool(), now + AGE, true);
    assert_eq!(stands(&tickets, small), None, "it fits, and waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 0, "the order is asked nothing");
    assert!(HEARD.take().is_empty());
}

/// The order goes first, and then the band's earliest ticket, by arrival,
/// where it fits: a turn's own loop tries that ticket once, behind the
/// band's pass. Here the next booking is lost, and nothing goes: a try
/// ahead of the pass would have taken that loss, and left the room to the
/// turn's loop. The room's looks are blind, so the pass of the entry's
/// order gives no turn: at the next turn the earliest ticket goes by
/// arrival, and no look was counted at any.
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
