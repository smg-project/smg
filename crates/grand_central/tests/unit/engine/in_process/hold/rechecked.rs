//! A mark written behind a release is cleared by its own call's recheck. A ticket filed while
//! the mark stood gets its turn in that call, with no other dispatch, release or sweep.

use std::{cell::Cell, rc::Rc};

use super::*;
use crate::engine::framework::admission::booked::{
    tests::{at_the_crossing, at_the_rejudge, released},
    DECODES,
};

/// Two requests a worker. A second limit, never reached, gives a judgment its second step.
fn two_requests() -> Value {
    json!({ "single": [
        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
    ] })
}

/// Sets the two steps of a case. One booked part comes off the worker of `pool` inside the next
/// judgment, between its first rule's tally read and the write of its mark. Inside the recheck
/// of that mark, ahead of its exchange, `arrives` runs: the answer is the ticket it is given.
fn late_mark(
    engine: &'static InProcess,
    pool: usize,
    arrives: impl FnOnce() -> Option<Ticket> + 'static,
) -> Rc<Cell<Option<Ticket>>> {
    let release = move || {
        let document = engine.in_force();
        released(
            document.spec.engine().admitted().expect("an admission"),
            pool,
        );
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
    let ticket = late_mark(engine, 0, held);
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
    let ticket = late_mark(engine, 0, held);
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

#[test]
fn a_ticket_filed_under_a_leased_sends_late_mark_has_its_turn_behind_that_send() {
    let engine = hosted(&holding(stock("round_robin"), 1, two_requests(), 8));
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    let place = move |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };
    std::mem::forget(place(-100, None).expect("room"));
    // A band the admission does not hold: the pick books no part, and its lease's dispatch is
    // counted on the worker.
    let mut unheld = place(0, None).expect("a placement");
    assert!(unheld.leased(), "its send is told under its lease");
    let held = move || match place(-100, None) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 0, held);
    unheld.sent(Side::Single);
    let ticket = ticket.take().expect("the mark stood: no worker had room");
    assert_eq!(stood(engine).0, [[1.0], [0.0]], "the send alone");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "one request of two: the ticket has its turn behind the leased send"
    );
    let third = place(-100, Some(ticket)).expect("its turn came");
    drop((unheld, third));
}

/// One ready decode worker under three requests that reopen at 80 %. A second decode limit, never
/// reached, gives a judgment its second step.
fn one_decode() -> (&'static InProcess, &'static Sides) {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [
            { "limit": 3, "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 80 },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    (hosted(&document), sides)
}

#[test]
fn a_ticket_filed_under_the_late_mark_of_a_decode_that_stands_again_has_its_turn_behind_it() {
    let (engine, sides) = one_decode();
    // Its decode's part comes off under no booking's lock: the pair is never released.
    std::mem::forget(
        engine
            .place(&sides.request(true))
            .expect("room on both pools"),
    );
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    // The call's walk refuses the decode and sets the steps: the part that stands again is the
    // next to reach a ceiling, the third request beside the first pair's and the call's issue.
    let (refuses, filed) = (Cell::new(false), Cell::new(None));
    let admits = |_: &dyn Worker| {
        if refuses.get() {
            filed.set(Some(late_mark(engine, 1, held)));
        }
        !refuses.get()
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };
    let mut pair = engine.place(&request).expect("room on both pools");
    pair.sent(Side::Prefill);
    refuses.set(true);
    assert_eq!(pair.decode_again(&request), Err(Unplaced::NoWorkers));
    refuses.set(false);
    let ticket = filed.take().expect("the walk asked the rule");
    let ticket = ticket.take();
    let ticket = ticket.unwrap_or_else(|| panic!("no decode was marked: {:?}", stood(engine)));
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "two requests of three: the ticket has its turn behind the call"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}
