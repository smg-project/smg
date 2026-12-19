//! The order `smallest-first` in a host's own process, from the document
//! to the turn: where a worker has room again, the smallest waiting
//! request of a band takes the turn, ahead of an earlier and larger one.

use super::*;

/// The engine of a document whose admission holds the band -100 in a
/// queue of its own, which ages and states `order`. Its one load limit
/// reads the tokens sent: each of two workers holds a hundred.
fn ordered(order: &str) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    // The queue's own longest wait leaves its threshold far off: no
    // ticket of a case turns starved while the case runs.
    let queues = json!([
        { "priority": -101, "size": 3, "timeout_ms": 1000 },
        {
            "priority": -100,
            "size": 3,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": order,
        },
        { "priority": -1, "size": 3, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 3), queues);
    hosted(&document)
}

#[tokio::test]
async fn the_smaller_waiting_request_takes_the_room_under_smallest_first_alone() {
    let ids = [7_u32; 150];
    for (order, by_size) in [("smallest-first", true), ("first-fit", false)] {
        let engine = ordered(order);
        let members = PublishedList::new(pool(2));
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
        let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("no worker has room for it: {other:?}"),
        };
        // Each worker takes one request of its whole limit.
        let stays = place(100, None).expect("room");
        let ends = place(100, None).expect("room");
        let large = waits(place(130, None));
        let small = waits(place(80, None));
        assert_eq!(held(engine), (vec![200.0], 2), "{order}: both wait");

        // One request is given up: its worker has room again.
        drop(ends);
        engine.sweep(Instant::now());
        let (turned, tokens, placed_on) = if by_size {
            (small, 80, 180.0)
        } else {
            (large, 130, 230.0)
        };
        // Bounded: under another order the other request takes the room,
        // and this one's turn would not come before its longest wait.
        let within = core::time::Duration::from_secs(10);
        let turn = tokio::time::timeout(within, engine.turn(turned)).await;
        assert_eq!(turn.ok(), Some(Turn::Now), "{order}");
        // A turn puts no part on a worker: its request's pick does.
        assert_eq!(held(engine), (vec![100.0], 1), "{order}: one turn out");
        let placed = place(tokens, Some(turned)).expect("its turn came");
        assert_eq!(held(engine), (vec![placed_on], 2), "{order}: its pick");
        assert_eq!(counted(engine, AdmissionResult::Held), 2, "{order}");
        drop((stays, placed));
    }
}

/// A ticket that waits again kept its issue, so it is filed by size again
/// though a ticket was filed behind it while its turn was out: the band's
/// pass by size runs on, and the smaller request takes the room that opens.
#[tokio::test]
async fn a_ticket_that_waits_again_leaves_its_band_ordered_by_size() {
    let ids = [7_u32; 150];
    let engine = ordered("smallest-first");
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        engine.place(&PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, lists)
        })
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no worker has room for it: {other:?}"),
    };
    // Each worker takes one request of its whole limit.
    let stays = place(-100, 100, None).expect("room");
    let ends = place(-100, 100, None).expect("room");
    let large = waits(place(-100, 130, None));
    drop(ends);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(large).await, Turn::Now);
    // A smaller request is filed while the larger one's turn is out.
    let small = waits(place(-100, 80, None));

    // A send of a band that is not held takes the worker that had room.
    let mut sent = place(0, 100, None).expect("no admission holds its band");
    sent.sent(Side::Single);
    let again = waits(place(-100, 130, Some(large)));
    assert_eq!(again.id, large.id, "its own ticket");
    assert_eq!(counted(engine, AdmissionResult::Held), 2, "each held once");

    // The other worker has room again: the smaller request takes it.
    drop(stays);
    engine.sweep(Instant::now());
    let within = core::time::Duration::from_secs(10);
    let turn = tokio::time::timeout(within, engine.turn(small)).await;
    assert_eq!(turn.ok(), Some(Turn::Now), "the smallest first");
    assert!(!engine.tickets.turned_for(again.id, MODEL, FIRST));
    drop(place(-100, 80, Some(small)).expect("its turn came"));
    drop(sent);
}
