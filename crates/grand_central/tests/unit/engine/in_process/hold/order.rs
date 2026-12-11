//! The order inside a queue in a host's own process, from the document to
//! the turn. A waiting ticket's size is set against one worker's own room.
//! Under `first-fit`, a request that fits there passes a waiting ticket of
//! the same queue that does not. Under a queue that says `best-fit`, the
//! waiting ticket that fills that room goes ahead of the queue's earliest
//! one. Under one that says `tenant-fair`, the queue's tenants take turns.

use super::*;

/// The engine of a document whose admission holds the band -100 in a
/// queue of its own, which ages and states `order`, or no order. Its one
/// load limit reads the tokens sent: a worker holds a hundred, and has room
/// again under ninety.
/// Its host states each request's band and its tenant, and holds requests:
/// an order by tenant is taken under a host that states tenants alone.
fn ordered(order: Option<&str>) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    // The queue's own longest wait leaves its threshold far off: no
    // ticket of a case turns starved while the case runs.
    let mut own = json!({
        "priority": -100,
        "size": 3,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
    });
    if let Some(order) = order {
        own["order"] = json!(order);
    }
    let queues = json!([
        { "priority": -101, "size": 3, "timeout_ms": 1000 },
        own,
        { "priority": -1, "size": 3, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 3), queues);
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests()
        .stating_tenants();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// A worker has room again, and the waiting ticket of its band does not
/// fit there. A request that fits arrives behind it: it passes no waiting
/// ticket, so it reads a ticket. Under `first-fit` the order then chooses
/// it: its turn comes at once, and the first ticket waits on. Under a
/// queue that states no order the first ticket took the turn, whatever
/// its size, and the request behind it waits.
#[tokio::test]
async fn a_request_that_fits_passes_a_waiting_ticket_under_first_fit_alone() {
    let ids = [7_u32; 150];
    for order in [Some("first-fit"), Some("fifo"), None] {
        let engine = ordered(order);
        let members = PublishedList::new(pool(1));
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
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
        let stays = place(60, None).expect("room");
        let ends = place(40, None).expect("room");
        let large = waits(place(50, None));
        assert_eq!(held(engine), (vec![100.0], 2));

        // 60 of the worker's 100 stand: 50 more do not fit, and 15 do.
        drop(ends);
        let sized = order == Some("first-fit");
        assert_eq!(turned(large), !sized, "{order:?}: by its size alone");
        let small = waits(place(15, None));
        if !sized {
            assert!(!turned(small), "{order:?}: it waits behind the turn out");
            assert_eq!((held(engine), stood(engine).1), ((vec![60.0], 1), 1));
            continue;
        }
        let turns = [small, large].map(turned);
        assert_eq!(turns, [true, false], "it fits, and the first does not");
        assert_eq!(engine.turn(small).await, Turn::Now);
        let placed = place(15, Some(small)).expect("its turn came");
        assert_eq!(held(engine), (vec![75.0], 2), "its pick put its part on");
        assert_eq!(counted(engine, AdmissionResult::Held), 2);
        drop((stays, placed));
    }
}

/// A worker has room again that two waiting tickets of a band fit, each
/// alone and not both. Under `best-fit` the larger one goes: it fills the
/// room best, and it passes the band's earliest ticket, which fits too. A
/// third request that fits reads a ticket, and takes the room that is left
/// behind the first turn's pick: the one that waited fits there no more.
/// Under `first-fit` the earliest ticket goes, and the larger one waits on.
#[tokio::test]
async fn the_waiting_ticket_that_fills_the_room_goes_first_under_best_fit() {
    let ids = [7_u32; 150];
    for order in ["best-fit", "first-fit"] {
        let engine = ordered(Some(order));
        let members = PublishedList::new(pool(1));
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
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
        // The worker stands at its 100: neither ticket has room.
        let stays = place(30, None).expect("room");
        let ends = place(70, None).expect("room");
        let small = waits(place(25, None));
        let large = waits(place(50, None));
        assert_eq!(held(engine), (vec![100.0], 2));

        // The larger part is given up: 70 tokens are free on the worker.
        drop(ends);
        let last = waits(place(5, None));
        // The ticket of 50 leaves 20, and the one of 25 leaves 45.
        let (goes, stands, tokens, used) = if order == "best-fit" {
            (large, small, 50, 85.0)
        } else {
            (small, large, 25, 60.0)
        };
        let turns = [goes, stands, last].map(turned);
        let one = [true, false, false];
        assert_eq!(turns, one, "{order}: one turn a worker with room");
        assert_eq!(engine.turn(goes).await, Turn::Now, "{order}");
        let first = place(tokens, Some(goes)).expect("its turn came");
        // 5 more fit beside it, and the part of the ticket that waited does not.
        let turns = [last, stands].map(turned);
        assert_eq!(turns, [true, false], "{order}: what is left");
        assert_eq!(engine.turn(last).await, Turn::Now, "{order}");
        let placed = [first, place(5, Some(last)).expect("its turn came")];
        assert_eq!(held(engine), (vec![used], 3), "{order}: on the worker");
        drop((stays, placed));
    }
}

/// A band's tenants take turns from the request to the turn. One tenant's
/// two requests wait ahead of another's one, and two workers have room
/// again. Under `tenant-fair` each tenant's first request goes, and the
/// first tenant's second one waits. Under `fifo` the two that came first
/// go. A request's tenant is its own, as its host states it. The order
/// alone has the document read it: a host that reads a caller's tenant
/// only where the document asks reads it under `tenant-fair`, with no
/// match, limit or cut by tenant beside the order.
#[test]
fn tenants_take_turns_under_tenant_fair_alone() {
    let ids = [7_u32; 150];
    for order in ["tenant-fair", "fifo"] {
        let engine = ordered(Some(order));
        let asks = engine.in_force().spec.engine().asks_of_callers();
        assert_eq!(asks, (order == "tenant-fair", true), "{order}");
        let members = PublishedList::new(pool(2));
        let place = |tokens: usize, tenant: Option<&'static str>| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            engine.place(&PlaceRequest {
                prompt,
                tenant,
                ..request(-100, 0, None, lists)
            })
        };
        let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("no worker has room for it: {other:?}"),
        };
        // Each worker takes one request of its whole limit.
        let fitted = [100, 100].map(|tokens| place(tokens, None).expect("room"));
        let first = waits(place(100, Some("a")));
        let second = waits(place(100, Some("a")));
        let other = waits(place(100, Some("b")));
        drop(fitted);
        engine.sweep(Instant::now());
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
        let by_tenant = order == "tenant-fair";
        assert_eq!(
            [first, second, other].map(turned),
            [true, !by_tenant, by_tenant],
            "{order}"
        );
        // A turn puts no part on a worker: its request's pick does.
        assert_eq!(held(engine), (vec![0.0], 0), "{order}: two turns out");
    }
}
