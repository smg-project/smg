//! The ways out of a model's order beside a ticket's own turn and leave:
//! a pushed document takes out the tickets it turned, and the file's
//! close takes out every one. Each goes by its record, so what an order
//! keeps of its own stands in step.

use super::*;

/// The keys of the cases' order, each by its band and its number, and
/// the count of its admission's waiting tickets.
fn waits(tickets: &Tickets) -> (Vec<(i32, u64)>, u32) {
    let file = tickets.file.lock();
    let held = file.held.get(ADMISSION).expect("the admission's tickets");
    let order = held.orders.get(MODEL).expect("the model's order");
    let keys = order.range(..).map(|&(Reverse(band), id)| (band, id));
    (keys.collect(), held.waiting)
}

/// A pushed document takes the tickets it turned out of their order: the
/// later document holds the one's band no more, and its turn comes with
/// nothing booked. The ticket that waits still keeps its place.
#[test]
fn a_pushed_document_takes_the_tickets_it_turned_out_of_their_order() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let kept = held(tickets.admit(&asked(-10, 1), before.pool(), &before, now));
    let unheld = held(tickets.admit(&asked(-100, 2), before.pool(), &before, now));
    assert_eq!(waits(&tickets), (vec![(-10, kept), (-100, unheld)], 2));

    let later = Pool {
        floor: -50,
        ..Pool::with_room(0)
    };
    let after = Spec::default().later().with(ADMISSION, MODEL, later);
    tickets.pushing().applied(&after, now);
    assert_eq!(stands(&tickets, unheld), Some(Wait::Now), "held no more");
    assert_eq!(stands(&tickets, kept), None, "its band is still held");
    assert_eq!(waits(&tickets), (vec![(-10, kept)], 1));
}

/// The file's close takes every ticket out of its order: none waits
/// behind it.
#[test]
fn the_close_takes_every_ticket_out_of_its_order() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-10, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(waits(&tickets), (vec![(-10, first), (-100, second)], 2));

    assert_eq!(tickets.close(&spec, now), Some(2));
    assert_eq!(waits(&tickets), (vec![], 0));
}
