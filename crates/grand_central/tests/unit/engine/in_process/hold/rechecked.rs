//! A mark written behind a release is cleared by its own call's recheck. A ticket filed while
//! the mark stood gets its turn in that call, with no other dispatch, release or sweep.

use std::{cell::Cell, rc::Rc};

use super::*;
use crate::engine::framework::admission::booked::tests::{
    at_the_crossing, at_the_rejudge, released,
};

/// Two requests a worker. A second limit, never reached, gives a judgment its second step.
fn two_requests() -> Value {
    json!({ "single": [
        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
    ] })
}

/// Sets the two steps of a case. The worker's one booked part comes off inside the next
/// judgment, between its first rule's tally read and the write of its mark. Inside the recheck
/// of that mark, ahead of its exchange, `arrives` runs: the answer is the ticket it is given.
fn late_mark(
    engine: &'static InProcess,
    arrives: impl FnOnce() -> Option<Ticket> + 'static,
) -> Rc<Cell<Option<Ticket>>> {
    let release = move || {
        let document = engine.in_force();
        released(document.spec.engine().admitted().expect("an admission"));
    };
    at_the_crossing(move || at_the_crossing(release));
    let ticket = Rc::new(Cell::new(None));
    let filed = Rc::clone(&ticket);
    at_the_rejudge(move || filed.set(arrives()));
    ticket
}

#[test]
fn a_ticket_filed_under_a_picks_late_mark_has_its_turn_behind_that_pick() {
    let engine = hosted(&holding(stock("round_robin"), 1, two_requests(), 8));
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    let place = move |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    // Its part comes off under no booking's lock: the placement is never released.
    std::mem::forget(place(None).expect("room"));
    let held = move || match place(None) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, held);
    let second = place(None).expect("room: one request of two");
    let ticket = ticket.take().expect("the mark stood: no worker had room");
    assert_eq!(stood(engine).0, [[1.0], [0.0]], "the second request alone");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "one request of two: the ticket has its turn behind the pick"
    );
    let third = place(Some(ticket)).expect("its turn came");
    drop((second, third));
}

#[test]
fn a_ticket_filed_under_a_sends_late_mark_has_its_turn_behind_that_send() {
    // A binding with no admission: its pick holds no lease and owes a send the load limits count.
    let mut document = holding(stock("round_robin"), 1, two_requests(), 8);
    let mut plain = document.bindings[0].clone();
    plain.admission = None;
    "plain".clone_into(&mut plain.matcher.model);
    document.bindings.insert(0, plain);
    let engine = hosted(&document);
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    let lists = move || WorkerLists::Single(members.lent());
    let place = move |ticket: Option<Ticket>| engine.place(&request(-100, 0, ticket, lists()));
    std::mem::forget(place(None).expect("room"));
    let mut unheld = engine
        .place(&PlaceRequest::of("plain", lists()))
        .expect("a placement");
    assert!(unheld.owes_events(), "a send is owed");
    let held = move || match place(None) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, held);
    unheld.sent(Side::Single);
    let ticket = ticket.take().expect("the mark stood: no worker had room");
    assert_eq!(stood(engine).0, [[1.0], [0.0]], "the send alone");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "one request of two: the ticket has its turn behind the send"
    );
    let third = place(Some(ticket)).expect("its turn came");
    drop((unheld, third));
}
