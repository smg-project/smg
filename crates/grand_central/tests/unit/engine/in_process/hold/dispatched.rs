//! A send that states another size than its ticket was issued for.

use super::*;

#[tokio::test]
async fn a_request_that_states_another_size_at_its_turn_counts_as_its_dispatch_states_it() {
    // Two workers, each overloaded at a hundred tokens.
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = [7_u32; 180];
    let place = |tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        engine.place(&PlaceRequest {
            prompt,
            ..request(-100, 0, ticket, lists)
        })
    };
    // A request of 150 tokens takes each worker over its limit: the first
    // stays booked, and the other is sent.
    let first = place(150, None).expect("room");
    let mut other = place(150, None).expect("room");
    other.sent(Side::Single);
    assert_eq!(held(engine), (vec![300.0], 1));
    assert_eq!(stood(engine).0, [[150.0, 150.0]]);
    let waits = place(100, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("no worker has room for it: {waits:?}");
    };
    drop(first);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        (held(engine).0, stood(engine).1),
        (vec![150.0], 1),
        "the turn is out, and no worker holds the ticket's part yet"
    );
    let mut placed = place(180, Some(ticket)).expect("its turn came");
    assert_eq!(
        held(engine),
        (vec![250.0], 1),
        "the pick puts on its worker the part its ticket was issued for"
    );
    assert_eq!(stood(engine), (vec![vec![150.0, 100.0]], 0));
    placed.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![330.0], 0),
        "the send counts the 180 that its dispatch states"
    );
    assert_eq!(stood(engine), (vec![vec![150.0, 180.0]], 0));
}

#[test]
fn a_smaller_dispatch_wakes_the_next_ticket_before_the_next_sweep() {
    let limits = json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, limits, 2));
    let members = PublishedList::new(pool(1));
    let ids = [7_u32; 100];
    let place = |tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        engine.place(&PlaceRequest {
            prompt,
            ..request(-100, 0, ticket, lists)
        })
    };
    let full = place(100, None).expect("the worker has room");
    let waiting = || match place(100, None) {
        Err(Unplaced::Held(ticket)) => ticket,
        _ => panic!("the worker is full"),
    };
    let (first, second) = (waiting(), waiting());
    drop(full);
    let mut placed = place(30, Some(first)).expect("the first ticket has its turn");
    assert_eq!(held(engine), (vec![100.0], 1));
    assert!(!engine.tickets.turned_for(second.id, MODEL, FIRST));
    placed.sent(Side::Single);
    assert_eq!(held(engine), (vec![30.0], 0));
    assert!(engine.tickets.turned_for(second.id, MODEL, FIRST));
    engine.give_up(second, ReleaseReason::ClientGone);
}
