use super::*;
use crate::engine::{
    framework::admission::BandTerms,
    in_process::tickets::{order::Key, Ticket},
};

const AGE: Duration = Duration::from_millis(500);

const BAND: i32 = -100;

thread_local! {
    static HEARD: RefCell<Vec<(u64, bool)>> = const { RefCell::new(Vec::new()) };
}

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

fn every_turn() -> Spec {
    let entry = BandTerms {
        bands: (BAND, BAND),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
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

fn three(tickets: &Tickets, spec: &Spec, now: Instant) -> [u64; 3] {
    [1, 2, 3].map(|seed| held(tickets.admit(&asked(BAND, seed), spec.pool(), spec, now)))
}

fn turn(tickets: &Tickets, room: &dyn Room, now: Instant) {
    let mut file = tickets.file.lock();
    let file = &mut *file;
    let waits = file.held.get_mut(ADMISSION).expect("tickets wait");
    let order = waits.orders.get_mut(MODEL).expect("tickets wait");
    let (filed, turned) = (&mut file.tickets, &mut file.turned);
    File::starved::<false>(filed, turned, (&mut *order, &mut waits.waiting), room, now);
    let asks = (BAND, now, AGE);
    File::pass::<Latest>(filed, turned, (order, &mut waits.waiting), room, asks);
}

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

#[test]
fn a_starved_earliest_ticket_ends_the_pass_ahead_of_the_order() {
    let spec = every_turn();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let large = Asked {
        part: Part {
            tokens: 64,
            uncached: 0,
            output: 0,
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
