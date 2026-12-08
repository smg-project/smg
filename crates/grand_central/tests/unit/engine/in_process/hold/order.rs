//! The order inside a band in a host's own process, from the document to
//! the turn: under a queue that says `first-fit`, a request that fits
//! passes a waiting ticket of its band that does not.

use super::*;

/// The engine of a document whose admission holds the band -100 in a
/// queue of its own, which ages and states `order`, or no order. Its one
/// load limit reads the tokens sent: two workers of a hundred tokens each.
fn ordered(order: Option<&str>) -> &'static InProcess {
    let load_limits = json!([{ "used": { "sent.tokens": 1 }, "capacity_per_worker": 100 }]);
    // The queue's own longest wait leaves its threshold far off: no
    // ticket of a case turns starved while the case runs.
    let mut own = json!({
        "priority": { "min": -100, "max": -100 },
        "size": 3,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
    });
    if let Some(order) = order {
        own["order"] = json!(order);
    }
    let queues = json!([
        { "priority": { "max": -101 }, "size": 3, "timeout_ms": 1000 },
        own,
        { "priority": { "min": -99, "max": -1 }, "size": 3, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 3), queues);
    hosted(&document)
}

/// A request that fits arrives behind a waiting ticket of its band that
/// does not fit. It passes no waiting ticket, so it reads a ticket. Under
/// `first-fit` the order then chooses it: its turn comes at once, with
/// its part booked, and the request placed again with the ticket passes
/// on that booking. The first ticket waits on. Under a queue that states
/// no order the same request waits, and books nothing.
#[tokio::test]
async fn a_request_that_fits_passes_a_waiting_ticket_under_first_fit_alone() {
    let ids = [7_u32; 150];
    for order in [Some("first-fit"), Some("fifo"), None] {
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
        let _large = waits(place(100, None));
        assert_eq!(held(engine), (vec![150.0], 1));

        let small = waits(place(30, None));
        if order != Some("first-fit") {
            assert_eq!(held(engine), (vec![150.0], 1), "{order:?}: it waits");
            continue;
        }
        assert_eq!(held(engine).0, [180.0], "its turn booked its part");
        assert_eq!(engine.turn(small).await, Turn::Now);
        let placed = place(30, Some(small)).expect("its turn came");
        assert_eq!(held(engine), (vec![180.0], 2), "on the turn's booking");
        assert_eq!(counted(engine, AdmissionResult::Held), 2);
        drop((fitted, placed));
    }
}
