//! The order `smallest-first` in a host's own process, from the document
//! to the turn: where room opens, the smallest waiting request of a band
//! that fits takes it, ahead of an earlier and larger one.

use super::*;

/// The engine of a document whose admission holds the band -100 in a
/// queue of its own, which ages and states `order`. Its one load limit
/// reads the tokens sent: two workers of a hundred tokens each.
fn ordered(order: &str) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    // The queue's own longest wait leaves its threshold far off: no
    // ticket of a case turns starved while the case runs.
    let queues = json!([
        { "priority": { "max": -101 }, "size": 3, "timeout_ms": 1000 },
        {
            "priority": { "min": -100, "max": -100 },
            "size": 3,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": order,
        },
        { "priority": { "min": -99, "max": -1 }, "size": 3, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 3), queues);
    hosted(&document)
}

/// Two requests wait where the load limit is full: a larger one, and then
/// a smaller one. Room opens that takes either of them, and not both.
/// Under `smallest-first` the smaller one takes it, with its part booked,
/// and the earlier one waits on. Under `first-fit` the earlier one fits,
/// so it goes, and the smaller one waits.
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
            other => panic!("no room for it: {other:?}"),
        };
        let fitted = place(150, None).expect("room");
        let large = waits(place(130, None));
        let small = waits(place(80, None));
        assert_eq!(held(engine), (vec![150.0], 1), "{order}: both wait");

        drop(fitted);
        engine.sweep(Instant::now());
        let (turned, tokens, booked) = if by_size {
            (small, 80, 80.0)
        } else {
            (large, 130, 130.0)
        };
        // Bounded: under another order the other request takes the room,
        // and this one's turn would not come before its longest wait.
        let within = core::time::Duration::from_secs(10);
        let turn = tokio::time::timeout(within, engine.turn(turned)).await;
        assert_eq!(turn.ok(), Some(Turn::Now), "{order}");
        assert_eq!(held(engine).0, [booked], "{order}: one part is booked");
        let placed = place(tokens, Some(turned)).expect("its turn came");
        assert_eq!(held(engine), (vec![booked], 1), "{order}: on its booking");
        assert_eq!(counted(engine, AdmissionResult::Held), 2, "{order}");
        drop(placed);
    }
}
