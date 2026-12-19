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
/// Its host states each request's tenant and holds requests: an order by
/// tenant is taken under a host that states tenants alone.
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
        .holding_requests()
        .stating_tenants();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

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

/// Under `tenant-fair` a ticket that waits again goes first when room opens,
/// whether or not tickets were filed behind it while its turn was out, and
/// those tickets take their turns behind it.
#[tokio::test]
async fn a_ticket_that_waits_again_under_tenant_fair_goes_ahead_of_the_tenants_turns() {
    let ids = [7_u32; 100];
    for behind in [true, false] {
        let engine = ordered(Some("tenant-fair"));
        let members = PublishedList::new(pool(2));
        let place = |priority: i32, tenant: Option<&'static str>, ticket: Option<Ticket>| {
            let prompt = Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            engine.place(&PlaceRequest {
                prompt,
                tenant,
                ..request(priority, 0, ticket, lists)
            })
        };
        let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("no worker has room for it: {other:?}"),
        };
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
        // Each worker takes one request of its whole limit.
        let stays = place(-100, None, None).expect("room");
        let ends = place(-100, None, None).expect("room");
        let first = waits(place(-100, Some("a"), None));
        drop(ends);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(first).await, Turn::Now);
        let filed = behind.then(|| {
            let own = waits(place(-100, Some("a"), None));
            (own, waits(place(-100, Some("b"), None)))
        });

        // A send of a band that is not held takes the worker that had room.
        let mut sent = place(0, None, None).expect("no admission holds its band");
        sent.sent(Side::Single);
        let again = waits(place(-100, Some("a"), Some(first)));
        assert_eq!(again.id, first.id, "{behind}: its own ticket");

        drop(stays);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(again).await, Turn::Now, "{behind}");
        let placed = place(-100, Some("a"), Some(again)).expect("its turn came");
        if let Some((own, other)) = filed {
            assert!(!turned(own) && !turned(other), "one worker had room");
            // The tickets filed behind it take the room after it, one at a time.
            drop(placed);
            engine.sweep(Instant::now());
            let (next, tenant, last) = if turned(own) {
                (own, "a", other)
            } else {
                (other, "b", own)
            };
            assert!(turned(next) && !turned(last), "one turn for the one worker");
            drop(place(-100, Some(tenant), Some(next)).expect("its turn came"));
            engine.sweep(Instant::now());
            assert!(turned(last), "no ticket is left behind");
        }
        drop(sent);
    }
}

#[test]
fn the_next_release_can_make_a_ticket_fit_without_crossing_another_mark() {
    let ids = [7_u32; 100];
    for order in ["first-fit", "best-fit"] {
        let engine = ordered(Some(order));
        let members = PublishedList::new(pool(1));
        let place = |tokens: usize| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            engine.place(&PlaceRequest {
                prompt,
                ..request(-100, 0, None, lists)
            })
        };
        let stays = place(40).expect("40 of 100");
        let next = place(30).expect("70 of 100");
        let last = place(30).expect("100 of 100");
        let Err(Unplaced::Held(ticket)) = place(50) else {
            panic!("the worker is at its limit");
        };
        drop(last);
        assert!(
            !engine.tickets.turned_for(ticket.id, MODEL, FIRST),
            "{order}"
        );
        drop(next);
        assert!(
            engine.tickets.turned_for(ticket.id, MODEL, FIRST),
            "{order}"
        );
        engine.give_up(ticket, ReleaseReason::ClientGone);
        drop(stays);
    }
}

#[test]
fn a_first_fit_arrival_puts_nobody_out_whose_end_leaves_no_room_for_its_part() {
    let ids = [7_u32; 8];
    for (tokens, goes) in [(3, false), (2, true)] {
        let load_limits = json!({ "single": [{
            "limit": 10,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 80,
        }] });
        let queues = json!([
            {
                "priority": -1, "size": 4, "timeout_ms": 1000, "can_preempt": true,
                "order": "first-fit", "starvation_threshold_ms": 999,
            },
            { "priority": -11, "size": 4, "timeout_ms": 1000, "preemptible": "before_first_byte" },
        ]);
        let document = holding(stock("round_robin"), 1, load_limits, 4);
        let engine = hosted(&queued(document, queues));
        let members = PublishedList::new(pool(1));
        let place = |priority: i32, tokens: usize| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            let request = PlaceRequest {
                prompt,
                ..request(priority, 0, None, lists)
            };
            engine.preemptible(|| engine.place(&request))
        };
        let stays = place(-5, 8).0.expect("8 of 10");
        let (listed, wait) = place(-100, 2);
        let (listed, wait) = (listed.expect("10 of 10"), wait.expect("listed"));
        let (arrival, _) = place(-5, tokens);
        assert!(
            matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
            "{tokens}: the worker is at its limit"
        );
        // Its end brings the worker to its reopen mark of 8 either way.
        let out = put_out::put_out(&wait).is_some();
        assert_eq!(out, goes, "{tokens} tokens beside the 8 that stay");
        drop((stays, listed, wait));
    }
}

#[test]
fn a_first_fit_pair_puts_nobody_out_where_no_decode_takes_its_part_behind_the_end() {
    let ids = [7_u32; 8];
    for (tokens, goes) in [(3, false), (2, true)] {
        let load_limits = json!({
            "prefill": [{
                "limit": 1, "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 100,
            }],
            "decode": [{
                "limit": 10, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 100,
            }],
        });
        let queues = json!([
            {
                "priority": -1, "size": 4, "timeout_ms": 1000, "can_preempt": true,
                "order": "first-fit", "starvation_threshold_ms": 999,
            },
            { "priority": -11, "size": 4, "timeout_ms": 1000, "preemptible": "before_first_byte" },
        ]);
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let engine = hosted(&queued(holding(presets, 1, load_limits, 4), queues));
        let sides = Sides::two();
        sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
        let place = |priority: i32, tokens: usize| {
            let request = PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(priority, 0, None, WorkerLists::Pair(sides.lists()))
            };
            engine.preemptible(|| engine.place(&request))
        };
        let (listed, wait) = place(-100, 1);
        let (listed, wait) = (listed.expect("room on both pools"), wait.expect("listed"));
        let stays = place(-5, 8)
            .0
            .expect("the other prefill, 9 of 10 on the decode");
        let (arrival, _) = place(-5, tokens);
        assert!(
            matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
            "{tokens}: both prefills are at their limit"
        );
        // The decode has room, and the listed pair's end takes 1 of its 9 tokens off.
        let out = put_out::put_out(&wait).is_some();
        assert_eq!(out, goes, "{tokens} tokens beside the 8 that stay");
        drop((stays, listed, wait));
    }
}
