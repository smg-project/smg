//! The order inside a band in a host's own process, from the document to
//! the turn: under a queue that says `first-fit`, a request that fits
//! passes a waiting ticket of its band that does not. Under one that says
//! `best-fit`, the waiting ticket that fills the room goes ahead of the
//! band's earliest one. Under one that says `tenant-fair`, the band's
//! tenants take turns.

use super::*;

/// The engine of a document whose admission holds the band -100 in a
/// queue of its own, which ages and states `order`, or no order. Its one
/// load limit reads the tokens sent: two workers of a hundred tokens each.
/// Its host states each request's band and its tenant, and holds requests:
/// an order by tenant is taken under a host that states tenants alone.
fn ordered(order: Option<&str>) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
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
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests()
        .stating_tenants();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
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

/// Room opens that two waiting tickets of a band fit, each alone and not
/// both. Under `best-fit` the larger one goes: it fills the room best, and
/// it passes the band's earliest ticket, which fits too. A third request
/// that fits passes no waiting ticket and reads one, and the band's pass
/// runs behind that filing: the new ticket takes the room that is left,
/// and the earliest one fits there no more. Under `first-fit` the earliest
/// ticket goes, and the larger one waits on.
#[tokio::test]
async fn the_waiting_ticket_that_fills_the_room_goes_first_under_best_fit() {
    let ids = [7_u32; 150];
    for order in ["best-fit", "first-fit"] {
        let engine = ordered(Some(order));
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
        // 160 of the 200 tokens are booked: neither ticket fits.
        let stays = place(60, None).expect("room");
        let ends = place(100, None).expect("room");
        let small = waits(place(50, None));
        let large = waits(place(100, None));
        assert_eq!(held(engine), (vec![160.0], 2));

        // The larger booking is given up: 140 tokens are free.
        drop(ends);
        let last = waits(place(10, None));
        // The ticket of 100 leaves 40, and the one of 50 leaves 90.
        let (goes, tokens, used) = if order == "best-fit" {
            (large, 100, 170.0)
        } else {
            (small, 50, 120.0)
        };
        assert_eq!(held(engine).0, [used], "{order}: the turns' parts");
        assert_eq!(engine.turn(goes).await, Turn::Now, "{order}");
        assert_eq!(engine.turn(last).await, Turn::Now, "{order}");
        let placed = [
            place(tokens, Some(goes)).expect("its turn came"),
            place(10, Some(last)).expect("its turn came"),
        ];
        assert_eq!(held(engine), (vec![used], 3), "{order}: on the turns");
        drop((stays, placed));
    }
}

/// A band's tenants take turns from the request to the turn. One tenant's
/// two requests wait ahead of another's one, and room opens for two of the
/// three. Under `tenant-fair` each tenant's first request goes, and the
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
            other => panic!("no room for it: {other:?}"),
        };
        let fitted = place(150, None).expect("room");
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
        assert_eq!(held(engine).0, [200.0], "{order}: two turns booked");
    }
}
