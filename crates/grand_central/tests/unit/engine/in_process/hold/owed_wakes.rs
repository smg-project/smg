//! Owed wakes behind pair first decisions that book nothing and decode calls that take their decode.

use std::{cell::Cell, rc::Rc};

use super::*;
use crate::engine::{
    framework::admission::booked::{
        tests::{at_the_crossing, at_the_rejudge, released},
        DECODES,
    },
    records::worker_id,
};

fn two_decodes() -> (&'static InProcess, &'static Sides) {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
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
fn a_ticket_filed_under_an_unheld_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    let unheld = request(0, 0, None, WorkerLists::Pair(sides.lists()));
    let pair = engine.place(&unheld).expect("unheld pair passes");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the unheld pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_step_go_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    // Held priority with attempt 1 enters `decided_holding` and takes `Step::Go`.
    let retry = request(-100, 1, None, WorkerLists::Pair(sides.lists()));
    let pair = engine.place(&retry).expect("retry pair passes");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the Step::Go pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_booked_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    let pair = engine.place(&sides.request(false)).expect("booked pair");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the booked pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_decode_calls_issue_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let unheld = PlaceRequest {
        decode_again: true,
        ..request(0, 0, None, WorkerLists::Pair(sides.lists()))
    };
    let mut pair = engine.place(&unheld).expect("unheld pair passes");
    pair.sent(Side::Prefill);
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    pair.decode_again(&unheld).expect("decode call succeeds");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the decode call alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the decode call"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_waiting_on_decodes_has_its_turn_when_a_decode_call_unbooks_its_chosen_decode() {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let mut second = engine.place(&sides.request(true)).expect("second pair");
    second.sent(Side::Prefill);
    assert_eq!(stood(engine).0[1], [1.0, 1.0], "both decodes booked");
    let waits = engine.place(&sides.request(true)).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("both decodes full: {waits:?}");
    };
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "ticket waits for a decode"
    );
    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let tried = [chosen];
    let pick_other = PlaceRequest {
        tried: &tried,
        ..sides.request(true)
    };
    second
        .decode_again(&pick_other)
        .expect("decode call picks the other decode");
    let expected = if first_is_zero {
        vec![2.0, 0.0]
    } else {
        vec![0.0, 2.0]
    };
    assert_eq!(
        stood(engine).0[1],
        expected,
        "chosen decode unbooked to zero"
    );
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "chosen decode reopened: the ticket has its turn behind the decode call"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((first, second, third));
}
