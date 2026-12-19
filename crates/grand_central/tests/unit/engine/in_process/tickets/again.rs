//! A turn that comes back to full workers, in the file of tickets: the room says that the turn
//! stands no more ([`Room::turn_stands`]), and the ticket waits again as the ticket it was. The
//! file ends no turn there: its caller does, behind the file's lock.

use super::*;

/// The request that was issued the ticket `id`, asking again with it.
fn back(id: u64) -> Asked<'static> {
    Asked {
        ticket: Some(id),
        ..asked(-100, id)
    }
}

/// A document that counts each [`Rooms::refresh_unobservable`]: a read of every sender.
struct Refreshes {
    spec: Spec,
    calls: Cell<u32>,
}

impl Rooms for Refreshes {
    type Room<'a>
        = &'a Pool
    where
        Self: 'a;

    fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<&'a Pool> {
        self.spec.room(admission, model, pools)
    }

    fn refresh_unobservable(&self, _: &Self::Room<'_>) {
        self.calls.set(self.calls.get() + 1);
    }

    fn number(&self) -> u64 {
        self.spec.number()
    }

    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
        self.spec.unheld(admission, band, end, waited);
    }
}

/// A turn that stands no more is not taken up. Its ticket waits again under its number, ahead of
/// the ticket filed behind it, with its issue and the wait left to it, and its host's wait stands
/// open again. No end is counted, and no worker is read under the file's lock: the caller ends
/// the turn. Its next turn is taken up, and its one end counts the whole wait.
#[test]
fn a_turn_that_stands_no_more_waits_again_as_the_ticket_it_was() {
    let rooms = Refreshes {
        spec: Spec::of(0),
        calls: Cell::new(0),
    };
    let (tickets, pool, now) = (Tickets::default(), rooms.spec.pool(), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), pool, &rooms, now));
    let behind = held(tickets.admit(&asked(-100, 2), pool, &rooms, now));
    pool.free.set(1);
    wake(&tickets, ADMISSION, MODEL, pool, now);
    assert_eq!(stands(&tickets, id), Some(Wait::Now));

    // The workers filled again ahead of the request's next ask.
    pool.stands.set(false);
    rooms.calls.set(0);
    let later = now + Duration::from_secs(4);
    let again = tickets.admit(&back(id), pool, &rooms, later);
    assert_eq!(rooms.calls.get(), 0, "no worker is read under the lock");
    let waits = Admitted::Held {
        id,
        max_wait_micros: 6_000_000,
        filed: false,
        again: true,
    };
    assert_eq!(again, waits, "the wait left to it");
    assert_eq!(stands(&tickets, id), None, "its host waits again");
    assert!(pool.waits.get(), "the room is told that a ticket waits");
    assert_eq!(pool.booked.get(), 1, "the caller ends the turn");
    assert_eq!(ended(pool), [], "no end is counted");
    {
        let file = tickets.file.lock();
        assert_eq!(file.tickets[&id].issued, now, "its issue stands");
        let first = file.held[ADMISSION].orders[MODEL].first().copied();
        assert_eq!(first, Some((Reverse(-100), id)), "at its place");
    }

    // Its caller ends the turn, and room opens: the next turn is its own.
    caller_ends_the_turn(pool);
    pool.stands.set(true);
    wake(&tickets, ADMISSION, MODEL, pool, later);
    assert_eq!(stands(&tickets, id), Some(Wait::Now));
    assert_eq!(stands(&tickets, behind), None, "one place opened");
    let passed = tickets.admit(&back(id), pool, &rooms, later);
    let booked = Some((PART, 1));
    assert_eq!(passed, Admitted::Passed { booked });
    let whole = Duration::from_secs(4);
    assert_eq!(ended(pool), [(-100, TicketEnd::Turn, whole)]);
}

/// A ticket whose longest wait has passed does not wait again, so no second turn can come to it.
/// Its turn is taken up, as a turn that came in time is.
#[test]
fn a_ticket_past_its_longest_wait_does_not_wait_again() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let pool = spec.pool();
    let id = held(tickets.admit(&asked(-100, 1), pool, &spec, now));
    pool.free.set(1);
    let in_time = now + TERMS.queue_timeout - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, pool, in_time);
    assert_eq!(stands(&tickets, id), Some(Wait::Now), "in time");

    pool.stands.set(false);
    let late = now + TERMS.queue_timeout;
    let taken = tickets.admit(&back(id), pool, &spec, late);
    let booked = Some((PART, 1));
    assert_eq!(taken, Admitted::Passed { booked }, "its turn is taken up");
    assert!(tickets.waiter(id).is_none(), "the ticket left the file");
}

/// A turn is taken up where no second wait can end: at a pool with no worker, whose decision
/// sheds the request, and for a host that holds no request.
#[test]
fn a_turn_is_taken_up_where_its_request_cannot_wait_again() {
    let booked = Some((PART, 1));
    for holds in [true, false] {
        let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
        let pool = spec.pool();
        let id = held(tickets.admit(&asked(-100, 1), pool, &spec, now));
        pool.free.set(1);
        wake(&tickets, ADMISSION, MODEL, pool, now);
        pool.stands.set(false);
        // A host that holds requests comes back to a pool with no worker.
        pool.unstaffed.set(holds);
        let returns = Asked { holds, ..back(id) };
        let taken = tickets.admit(&returns, pool, &spec, now);
        assert_eq!(taken, Admitted::Passed { booked }, "holds: {holds}");
    }
}
