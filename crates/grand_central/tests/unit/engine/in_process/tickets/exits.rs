use super::*;

fn waits(tickets: &Tickets) -> (Vec<(i32, u64)>, u32) {
    let file = tickets.file.lock();
    let Some(held) = file.held.get(ADMISSION) else {
        return (Vec::new(), 0);
    };
    let Some(order) = held.orders.get(MODEL) else {
        return (Vec::new(), held.waiting);
    };
    let keys = order.range(..).map(|&(Reverse(band), id)| (band, id));
    (keys.collect(), held.waiting)
}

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

#[test]
fn the_close_takes_every_ticket_out_of_its_order() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-10, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(waits(&tickets), (vec![(-10, first), (-100, second)], 2));

    assert_eq!(tickets.close(&spec, now), Some(2));
    assert_eq!(waits(&tickets), (vec![], 0));
}
