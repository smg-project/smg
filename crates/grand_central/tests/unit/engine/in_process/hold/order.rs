use std::{cell::Cell, rc::Rc, time::Duration};

use super::*;
use crate::engine::framework::admission::at_the_put_out_look;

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

#[tokio::test(start_paused = true)]
async fn a_lower_fifo_arrival_promoting_a_first_fit_head_wakes_the_fitting_follower_off_request() {
    use std::time::Duration;

    use crate::engine::in_process::task::tests::{settle, spawned};

    let ids = [7_u32; 16];
    let load_limits = json!({
        "single": [{
            "limit": 10,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([
        {
            "priority": -10,
            "size": 8,
            "timeout_ms": 100,
            "starvation_threshold_ms": 60,
            "order": "first-fit",
        },
        { "priority": -100, "size": 8, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let task = spawned(engine.run()).await;

    let place = |priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        engine.place(&PlaceRequest {
            prompt,
            ..request(priority, 0, None, lists)
        })
    };
    let decide_held = |priority: i32, tokens: u32, seed: u64| {
        let mut req = stated();
        req.facts.priority = priority;
        req.facts.prompt_tokens = tokens;
        req.facts.seed = seed;
        let asks = Asks::of(req, Some(&members));
        let now = tokio::time::Instant::now().into_std();
        let answer = engine.decide_at(&asks, || now).expect("a decision");
        let (outcome, _) = answer.whole().expect("a held decision");
        match outcome.decision {
            Decision::Queue(queue) => Ticket {
                id: queue.ticket,
                max_wait_micros: queue.max_wait_micros,
            },
            other => panic!("expected queued ticket, got {other:?}"),
        }
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);

    let w0_stay = place(-10, 5).expect("w0 5/10");
    let w1_stay = place(-10, 5).expect("w1 5/10");
    let w0_free = place(-10, 5).expect("w0 10/10");
    let w1_free = place(-10, 5).expect("w1 10/10");
    assert_eq!(stood(engine).0, vec![vec![10.0, 10.0]]);

    let head_8 = decide_held(-10, 8, 1);
    assert!(!turned(head_8));

    tokio::time::advance(Duration::from_millis(40)).await;
    let follower_2 = decide_held(-10, 2, 2);
    assert!(!turned(follower_2));

    tokio::time::advance(Duration::from_millis(15)).await;
    drop((w0_free, w1_free));
    assert_eq!(stood(engine).0, vec![vec![5.0, 5.0]]);
    assert!(!turned(head_8), "8 tokens does not fit on 5-token workers");
    assert!(
        !turned(follower_2),
        "passing stopped at half timeout (50 ms)"
    );

    tokio::time::advance(Duration::from_millis(5)).await;
    let low = decide_held(-100, 2, 3);
    assert!(turned(head_8), "head promoted at 60 ms threshold");
    assert!(!turned(low), "lower FIFO arrival waits");

    settle().await;
    assert!(
        turned(follower_2),
        "runnable 2-token follower must wake off-request without waiting for the 1 s sweep"
    );
    assert_eq!(engine.turn(follower_2).await, Turn::Now);
    assert!(
        !turned(low),
        "both worker rooms went to head_8 and follower_2"
    );

    task.abort();
    drop((w0_stay, w1_stay));
}

#[tokio::test(start_paused = true)]
async fn an_in_line_woken_preserves_deferred_unobservable_refresh_for_wake_tickets() {
    use std::time::Duration;

    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::{
        engine::in_process::tickets::tests::take_wake,
        tracking::{Placed, Placement},
    };

    const OTHER: &str = "other";
    let load_limits = json!({
        "single": [{
            "limit": 2,
            "metrics": [{ "name": "candidate.in_flight" }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([
        { "priority": -10, "size": 8, "timeout_ms": 60_000, "limit_percent": 100 },
        {
            "priority": -100,
            "size": 8,
            "timeout_ms": 100,
            "starvation_threshold_ms": 60,
            "limit_percent": 50,
        },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = in_flight::counting_hosted(&document);

    let raw_a = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_a[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw_a[1]));
    let members_a = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let wb = smg_worker::test_support::without_runtime_state(ready_worker(&url(2), OTHER));
    let members_b = PublishedList::new(Arc::from([Arc::clone(&wb)]));

    let placed_guard = |placement: Placement<'_>| {
        let worker = Arc::clone(&placement.worker);
        let side = Box::new(placement.kept().sides().0);
        Placed::by_engine(worker, Some(side), None).guard(None)
    };
    let place_a = |priority: i32| {
        engine.place(&request(
            priority,
            0,
            None,
            WorkerLists::Single(members_a.lent()),
        ))
    };
    let place_b = |priority: i32| {
        engine.place(&PlaceRequest {
            priority,
            ..PlaceRequest::of(OTHER, WorkerLists::Single(members_b.lent()))
        })
    };
    let decide_held_a = |priority: i32, seed: u64| {
        let mut req = stated();
        req.facts.priority = priority;
        req.facts.seed = seed;
        let asks = Asks::of(req, Some(&members_a));
        let now = tokio::time::Instant::now().into_std();
        let answer = engine.decide_at(&asks, || now).expect("a decision");
        let (outcome, _) = answer.whole().expect("a held decision");
        match outcome.decision {
            Decision::Queue(queue) => Ticket {
                id: queue.ticket,
                max_wait_micros: queue.max_wait_micros,
            },
            other => panic!("expected queued ticket, got {other:?}"),
        }
    };

    drop(placed_guard(place_a(-10).expect("staffs model-a")));
    let g0 = WorkerLoadGuard::with_key(Arc::clone(&w0), None);
    let g1 = WorkerLoadGuard::with_key(Arc::clone(&w1), None);

    let b1 = placed_guard(place_b(-10).expect("b1 1/2"));
    let b2 = placed_guard(place_b(-10).expect("b2 2/2"));
    let Err(Unplaced::Held(b_wait)) = place_b(-10) else {
        panic!("b_wait must hold on saturated model-b");
    };

    let wake_orders = engine.ticket_wake();
    let head = decide_held_a(-100, 1);
    assert!(!engine.tickets.turned_for(head.id, MODEL, 1));

    tokio::time::advance(Duration::from_millis(40)).await;
    let follower = decide_held_a(-100, 2);
    assert!(!engine.tickets.turned_for(follower.id, MODEL, 1));

    tokio::time::advance(Duration::from_millis(20)).await;
    let third = decide_held_a(-100, 3);
    assert!(
        engine.tickets.turned_for(head.id, MODEL, 1),
        "head promoted at 60 ms threshold"
    );
    assert!(!engine.tickets.turned_for(follower.id, MODEL, 1));
    assert!(!engine.tickets.turned_for(third.id, MODEL, 1));
    assert!(take_wake(&wake_orders));

    drop((g0, g1));
    drop(b1);
    assert!(
        engine.tickets.turned_for(b_wait.id, OTHER, 1),
        "other model's completion ran in-line woken"
    );
    assert!(
        !engine.tickets.turned_for(follower.id, MODEL, 1),
        "in-line woken skips unobservable candidate.in_flight refresh"
    );

    engine.wake_tickets(tokio::time::Instant::now().into_std());
    assert!(
        engine.tickets.turned_for(follower.id, MODEL, 1),
        "wake_tickets must still refresh unobservable workers and wake the runnable follower after an intervening woken"
    );
    assert_eq!(engine.turn(follower).await, Turn::Now);
    drop(b2);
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
        let stays = place(30, None).expect("room");
        let ends = place(70, None).expect("room");
        let small = waits(place(25, None));
        let large = waits(place(50, None));
        assert_eq!(held(engine), (vec![100.0], 2));

        drop(ends);
        let last = waits(place(5, None));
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
        let turns = [last, stands].map(turned);
        assert_eq!(turns, [true, false], "{order}: what is left");
        assert_eq!(engine.turn(last).await, Turn::Now, "{order}");
        let placed = [first, place(5, Some(last)).expect("its turn came")];
        assert_eq!(held(engine), (vec![used], 3), "{order}: on the worker");
        drop((stays, placed));
    }
}

#[test]
fn a_sized_turn_that_returns_after_its_worker_filled_up_waits_again() {
    let ids = [7_u32; 150];
    for order in ["first-fit", "best-fit"] {
        let engine = ordered(Some(order));
        let members = PublishedList::new(pool(1));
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
            other => panic!("{order}: no room for it: {other:?}"),
        };
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
        let stays = place(-100, 60, None).expect("room");
        let ends = place(-100, 40, None).expect("room");
        let ticket = waits(place(-100, 40, None));
        drop(ends);
        assert!(turned(ticket), "{order}: 40 fit beside 60");

        let mut unheld = place(0, 20, None).expect("no queue holds it");
        unheld.sent(Side::Single);
        assert_eq!(held(engine).0, [80.0]);
        let again = waits(place(-100, 40, Some(ticket)));
        assert_eq!(again.id, ticket.id, "{order}: it keeps its place");
        assert!(!turned(ticket), "{order}: 40 do not fit beside 80");
        let one_booked = ((vec![80.0], 1), 0);
        assert_eq!(
            (held(engine), stood(engine).1),
            one_booked,
            "no turn is out"
        );
        drop(unheld);
        assert!(turned(ticket), "{order}: they fit again");
        let placed = place(-100, 40, Some(ticket)).expect("its turn came");

        let aged = waits(place(-100, 50, None));
        drop(placed);
        assert!(!turned(aged), "{order}: 50 do not fit beside 60");
        engine.sweep(Instant::now() + Duration::from_millis(599_999));
        assert!(turned(aged), "{order}: it waited out its threshold");
        let placed = place(-100, 50, Some(aged)).expect("an aged turn skips the size test");
        drop((stays, placed));
    }
}

#[test]
fn a_sized_turn_whose_worker_filled_up_gets_another_worker_off_path() {
    use crate::tracking::Placement;

    let ids = [7_u32; 150];
    for order in ["first-fit", "best-fit"] {
        let engine = ordered(Some(order));
        let members = PublishedList::new(pool(2));
        let place = |at: usize, priority: i32, tokens: usize| {
            let on_one = |worker: &dyn Worker| worker.url() == url(at);
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            let asked = PlaceRequest {
                prompt,
                admits: Some(&on_one),
                ..request(priority, 0, None, lists)
            };
            let mut placed = engine.place(&asked).map(Placement::kept).expect("room");
            placed.sent(Side::Single);
            placed
        };
        let asks = |tokens: usize, ticket: Option<Ticket>| {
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
        let waits = |tokens, ticket| match asks(tokens, ticket).map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("{order}: it must wait: {other:?}"),
        };
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);
        let (stays, half) = (place(0, -100, 60), place(1, -100, 50));
        let (ends, goes) = (place(0, -100, 40), place(1, -100, 50));
        let ticket = waits(40, None);
        drop(ends);
        assert!(turned(ticket), "{order}: 40 fit beside 60 on the first");

        let unheld = place(0, 0, 20);
        drop(goes);
        assert_eq!(waits(40, Some(ticket)).id, ticket.id, "{order}");
        assert!(!turned(ticket), "{order}: rebooking is deferred off path");
        engine.wake_tickets(Instant::now());
        assert!(
            turned(ticket),
            "{order}: the deferred pass books the second"
        );
        let placed = asks(40, Some(ticket)).map(Placement::kept).expect("turn");
        drop((stays, half, unheld, placed));
    }
}

#[test]
fn a_sized_turn_behind_a_full_queue_is_refused_and_its_ticket_ends() {
    use crate::tracking::Placement;

    let ids = [7_u32; 150];
    let cases = ["first-fit", "best-fit"].map(|order| [(order, false), (order, true)]);
    for (order, both_full) in cases.into_iter().flatten() {
        let engine = ordered(Some(order));
        let members = PublishedList::new(pool(2));
        let place = |at: usize, priority: i32, tokens: usize| {
            let on_one = |worker: &dyn Worker| worker.url() == url(at);
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            let asked = PlaceRequest {
                prompt,
                admits: Some(&on_one),
                ..request(priority, 0, None, lists)
            };
            let mut placed = engine.place(&asked).map(Placement::kept).expect("room");
            placed.sent(Side::Single);
            placed
        };
        let asks = |tokens: usize, ticket: Option<Ticket>| {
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
        let waits = |tokens| match asks(tokens, None).map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("{order}: it must wait: {other:?}"),
        };
        let (stays, half) = (place(0, -100, 60), place(1, -100, 50));
        let (ends, goes) = (place(0, -100, 40), place(1, -100, 50));
        let ticket = waits(40);
        drop(ends);
        assert!(engine.tickets.turned_for(ticket.id, MODEL, 1), "{order}");

        let full = [60; 3].map(waits);
        let unheld = place(0, 0, 20);
        let second = if both_full {
            Some(goes)
        } else {
            drop(goes);
            None
        };
        let answer = asks(40, Some(ticket)).map(Placement::kept);
        assert!(
            matches!(
                answer,
                Err(Unplaced::Shed {
                    reason: ShedReason::FlowLimit,
                    emptied_by: ADMISSION,
                    ..
                })
            ),
            "{order}, both full {both_full}: expected full-queue shed, got {:?}",
            answer.err()
        );
        assert!(
            engine.tickets.waiter(ticket.id).is_none(),
            "{order}: its ticket ended"
        );
        assert_eq!(stood(engine).1, 0, "{order}: no turn stands");
        drop((stays, half, unheld, full, second));
    }
}

#[test]
fn a_returning_sized_turn_reads_only_its_booked_worker_on_the_request_path() {
    use std::cell::RefCell;

    use crate::{engine::framework::admission::on_worker_load, tracking::Placement};

    let ids = [7_u32; 100];
    let cases = ["first-fit", "best-fit"].map(|order| [(order, false), (order, true)]);
    for (order, none_fits) in cases.into_iter().flatten() {
        let load_limits = json!({
            "single": [{
                "limit": 100,
                "metrics": [
                    { "name": "sent.tokens", "multiplier": 1.0 },
                    { "name": "candidate.in_flight", "multiplier": 10.0 },
                ],
            }]
        });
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
        let catalog = StageRegistry::builtin()
            .holding_requests()
            .counting_worker_load()
            .stating_tenants();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
            applied.expect("the document validates"),
        )));
        let members = PublishedList::new(pool(4));
        let place = |at: usize, priority: i32, tokens: usize| {
            let on_one = |worker: &dyn Worker| worker.url() == url(at);
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            let asked = PlaceRequest {
                prompt,
                admits: Some(&on_one),
                ..request(priority, 0, None, lists)
            };
            let mut placed = engine.place(&asked).map(Placement::kept).expect("room");
            placed.sent(Side::Single);
            placed
        };
        let asks = |tokens: usize, ticket: Option<Ticket>| {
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
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);

        let full = [0, 1, 2, 3].map(|at| Some(place(at, -100, 100)));
        let Err(Unplaced::Held(ticket)) = asks(50, None).map(|_| ()) else {
            panic!("{order}: must wait while all four workers are full");
        };
        let [w0, w1, w2, w3] = full;
        drop(w0);
        assert!(turned(ticket), "{order}: booked for worker 0 alone");
        drop((w1, w2, w3));

        // 50 sent tokens + 10 in_flight = 60 < 100: open, so a scan reads each worker's load.
        let busy_count = if none_fits { 4 } else { 3 };
        let busy: Vec<_> = (0..busy_count).map(|at| place(at, 0, 50)).collect();

        let read = Rc::new(RefCell::new(Vec::new()));
        let seen = Rc::clone(&read);
        let hook = on_worker_load(move |worker| seen.borrow_mut().push(worker.url().to_owned()));
        let Err(Unplaced::Held(again)) = asks(50, Some(ticket)).map(|_| ()) else {
            panic!("{order}, none_fits={none_fits}: worker 0 no longer takes 50");
        };
        assert_eq!(again.id, ticket.id, "{order}: keeps its ticket");
        assert_eq!(
            read.take(),
            [url(0)],
            "{order}, none_fits={none_fits}: only the saved worker is read on return"
        );
        assert!(
            !turned(ticket),
            "{order}: rebooking stays off the request path"
        );
        drop(hook);

        engine.wake_tickets(Instant::now());
        if none_fits {
            assert!(!turned(ticket), "{order}: no worker takes 50");
            assert_eq!(stood(engine).1, 0, "{order}: no turn stands");
        } else {
            assert!(turned(ticket), "{order}: deferred pass books worker 3");
            let placed = asks(50, Some(ticket)).map(Placement::kept).expect("turn");
            drop(placed);
        }
        drop(busy);
    }
}

#[test]
fn a_sized_turn_shed_behind_a_full_queue_reads_only_its_booked_worker() {
    use std::cell::RefCell;

    use crate::{engine::framework::admission::on_worker_load, tracking::Placement};

    let ids = [7_u32; 100];
    let cases = ["first-fit", "best-fit"].map(|order| [(order, false), (order, true)]);
    for (order, none_fits) in cases.into_iter().flatten() {
        let load_limits = json!({
            "single": [{
                "limit": 100,
                "metrics": [
                    { "name": "sent.tokens", "multiplier": 1.0 },
                    { "name": "candidate.in_flight", "multiplier": 10.0 },
                ],
            }]
        });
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
        let catalog = StageRegistry::builtin()
            .holding_requests()
            .counting_worker_load()
            .stating_tenants();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
            applied.expect("the document validates"),
        )));
        let members = PublishedList::new(pool(4));
        let place = |at: usize, priority: i32, tokens: usize| {
            let on_one = |worker: &dyn Worker| worker.url() == url(at);
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            let asked = PlaceRequest {
                prompt,
                admits: Some(&on_one),
                ..request(priority, 0, None, lists)
            };
            let mut placed = engine.place(&asked).map(Placement::kept).expect("room");
            placed.sent(Side::Single);
            placed
        };
        let asks = |tokens: usize, ticket: Option<Ticket>| {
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
        let waits = |tokens| match asks(tokens, None).map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("{order}: must wait: {other:?}"),
        };
        let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, 1);

        let full = [0, 1, 2, 3].map(|at| Some(place(at, -100, 100)));
        let ticket = waits(50);
        let [w0, w1, w2, w3] = full;
        drop(w0);
        assert!(turned(ticket), "{order}: booked for worker 0 alone");
        let other_turns = [50; 3].map(waits);
        drop((w1, w2, w3));
        for other in other_turns {
            assert!(turned(other), "{order}: fills turns_out to four");
        }
        // With turns_out == free == 4, three 50-token arrivals fill the size-3 queue.
        let queued_waiters = [50; 3].map(waits);

        // 50 sent tokens + 10 in_flight = 60 < 100: open, so a scan reads each worker's load.
        let busy_count = if none_fits { 4 } else { 3 };
        let busy: Vec<_> = (0..busy_count).map(|at| place(at, 0, 50)).collect();
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let _ = admitted.takes_owed();

        let read = Rc::new(RefCell::new(Vec::new()));
        let seen = Rc::clone(&read);
        let hook = on_worker_load(move |worker| seen.borrow_mut().push(worker.url().to_owned()));
        let answer = asks(50, Some(ticket)).map(Placement::kept);
        assert!(
            matches!(
                answer,
                Err(Unplaced::Shed {
                    reason: ShedReason::FlowLimit,
                    emptied_by: ADMISSION,
                    ..
                })
            ),
            "{order}, none_fits={none_fits}: expected full-queue shed, got {:?}",
            answer.err()
        );
        assert!(
            engine.tickets.waiter(ticket.id).is_none(),
            "{order}: refused ticket ended"
        );
        assert_eq!(
            read.take(),
            [url(0)],
            "{order}, none_fits={none_fits}: shed return reads only the booked worker"
        );
        assert_eq!(stood(engine).1, 3, "{order}: refused turn released");
        assert!(
            !turned(queued_waiters[0]),
            "{order}: waking waiting tickets stays off the request path"
        );
        assert!(
            !admitted.takes_owed(),
            "{order}: quiet release must not set shared Admitted::owes"
        );
        drop(hook);

        engine.wake_tickets(Instant::now());
        if none_fits {
            assert!(!turned(queued_waiters[0]), "{order}: no worker fits 50");
            assert_eq!(stood(engine).1, 3, "{order}: no new turn stands");
        } else {
            assert!(
                turned(queued_waiters[0]),
                "{order}: deferred pass books waiting head on worker 3"
            );
            let placed = asks(50, Some(queued_waiters[0]))
                .map(Placement::kept)
                .expect("turn");
            drop(placed);
        }
        for other in other_turns {
            engine.give_up(other, ReleaseReason::ClientGone);
        }
        drop((busy, queued_waiters));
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
        let out = put_out::put_out(&wait).is_some();
        assert_eq!(out, goes, "{tokens} tokens beside the 8 that stay");
        drop((stays, listed, wait));
    }
}

fn sized_pd_engine(order: &str, limits: Value) -> &'static InProcess {
    let queues = json!([
        {
            "priority": -1, "size": 4, "timeout_ms": 60000, "can_preempt": true,
            "order": order, "starvation_threshold_ms": 59000,
        },
        { "priority": -11, "size": 4, "timeout_ms": 60000, "preemptible": "before_first_byte" },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    hosted(&queued(holding(presets, 1, limits, 4), queues))
}

fn sized_pair(sides: &Sides, priority: i32, tokens: usize) -> PlaceRequest<'_> {
    PlaceRequest {
        prompt: Prompt {
            tokens: Some(&[7; 9][..tokens]),
            ..Prompt::NONE
        },
        ..request(priority, 0, None, WorkerLists::Pair(sides.lists()))
    }
}

fn two_prefills_one_decode(order: &str) -> (&'static InProcess, Sides) {
    let load_limits = json!({
        "prefill": [{
            "limit": 1, "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 100,
        }],
        "decode": [{
            "limit": 10, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 100,
        }],
    });
    let engine = sized_pd_engine(order, load_limits);
    let sides = Sides::two();
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    (engine, sides)
}

#[test]
fn a_first_fit_pair_puts_nobody_out_where_no_decode_takes_its_part_behind_the_end() {
    for (tokens, goes) in [(3, false), (2, true)] {
        let (engine, sides) = two_prefills_one_decode("first-fit");
        let place = |priority, tokens| {
            engine.preemptible(|| engine.place(&sized_pair(&sides, priority, tokens)))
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
        assert!(
            put_out::put_out(&wait).is_none(),
            "wait for the open decode check"
        );
        engine.wake_tickets(Instant::now());
        assert_eq!(engine.upkeep_faults(), 0);
        let out = put_out::put_out(&wait).is_some();
        assert_eq!(out, goes, "{tokens} tokens beside the 8 that stay");
        drop((stays, listed, wait));
    }
}

#[test]
fn a_deferred_seek_cannot_rearm_a_ticket_restated_under_a_new_leader() {
    use crate::engine::{
        framework::admission::{Part, DECODES},
        in_process::tickets::{tests::at_the_seek_deferred, Admitted, Asked, Rooms},
    };

    let (engine, sides) = two_prefills_one_decode("first-fit");
    let place = |priority| engine.place(&sized_pair(&sides, priority, 1));
    let (pair, wait) = engine.preemptible(|| place(-100));
    let (_pair, wait) = (pair.expect("room"), wait.expect("listed"));
    let _other = place(-5).expect("second prefill");
    let now = Instant::now();
    let ask = move |ticket, term: u64| {
        let doc = engine.in_force();
        let pools = FIRST | DECODES;
        let room = doc.room("batch", MODEL, pools).expect("pair");
        let ask = Asked {
            admission: "batch",
            model: MODEL,
            band: -5,
            part: Part {
                tokens: 9,
                ..Part::default()
            },
            pools,
            seed: 1,
            tenant: 0,
            ticket,
            wait_left: None,
            minted_under: term << LeaseId::MINTED_UNDER,
            holds: true,
            gateway: GatewayId(21),
            held_tokens: 0,
        };
        let Admitted::Held { id, .. } = engine.tickets.admit(&ask, &*room, &*doc, now) else {
            panic!("both prefills are full");
        };
        id
    };
    let id = ask(None, 1);
    let restated = Rc::new(Cell::new(false));
    let seen = Rc::clone(&restated);
    at_the_seek_deferred(move || {
        assert!(engine
            .tickets
            .lead_taken(&*engine.in_force(), 3 << LeaseId::MINTED_UNDER, now));
        assert_eq!(ask(Some(id), 3), id);
        seen.set(true);
    });
    engine.tickets.reported(&*engine.in_force(), now);
    assert!(restated.get());
    engine
        .tickets
        .wake_deferred_orders(&*engine.in_force(), now);
    assert!(
        put_out::put_out(&wait).is_none(),
        "a restated ticket cannot preempt"
    );
    assert!(engine.tickets.give_up(id, &*engine.in_force(), now));
}

#[test]
fn sized_pd_preemption_rearms_a_racing_wake_and_evicts_only_once() {
    use crate::engine::in_process::tickets::tests::{at_the_seek_deferred, take_wake};

    for order in ["first-fit", "best-fit"] {
        let (engine, sides) = two_prefills_one_decode(order);
        let place = |priority, tokens| engine.place(&sized_pair(&sides, priority, tokens));
        // Either pair frees a prefill and leaves room for nine tokens on the decode.
        let pairs = [(); 2].map(|()| {
            let (pair, wait) = engine.preemptible(|| place(-100, 1));
            (pair.expect("room"), wait.expect("listed"))
        });
        let wake = engine.tickets.orders_wake();
        let Err(Unplaced::Held(ticket)) = place(-5, 9) else {
            panic!("both prefills are full");
        };
        assert!(take_wake(&wake));
        // Consume the owed order while the report owns the seek, before it can defer again.
        at_the_seek_deferred(move || engine.wake_tickets(Instant::now()));
        engine.tickets.reported(&*engine.in_force(), Instant::now());
        assert!(pairs
            .iter()
            .all(|(_, wait)| put_out::put_out(wait).is_none()));
        assert!(take_wake(&wake), "{order}: rearm upkeep after the race");

        let start = std::sync::Barrier::new(3);
        std::thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                engine.tickets.woken(&*engine.in_force(), Instant::now());
            });
            s.spawn(|| {
                start.wait();
                engine.tickets.reported(&*engine.in_force(), Instant::now());
            });
            start.wait();
            engine.wake_tickets(Instant::now());
        });
        if take_wake(&wake) {
            engine.wake_tickets(Instant::now());
        }
        assert_eq!(engine.upkeep_faults(), 0);
        let evicted = pairs
            .iter()
            .filter(|(_, wait)| put_out::put_out(wait).is_some())
            .count();
        assert_eq!(
            evicted, 1,
            "{order}: a single eviction for the waiting head"
        );
        assert!(engine
            .tickets
            .give_up(ticket.id, &*engine.in_force(), Instant::now()));
    }
}

#[test]
fn sized_pd_preemption_scans_the_open_pool_only_on_the_deferred_wake() {
    use crate::engine::{
        framework::admission::{booked::tests::preemption_visits, DECODES},
        in_process::tickets::{tests::take_wake, Rooms},
    };

    for order in ["first-fit", "best-fit"] {
        let workers = 8;
        let limits = json!({
            "prefill": [{ "limit": 10, "metrics": [{ "name": "sent.tokens" }] }],
            "decode": [{ "limit": workers + 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let engine = sized_pd_engine(order, limits);
        let sides = Sides {
            published: [
                PublishedList::new(side("p", WorkerType::Prefill, workers)),
                PublishedList::new(side("d", WorkerType::Decode, 1)),
            ],
            classes: PartnerClasses::number(1, std::iter::repeat_n(&[0_u32][..], workers)),
        };
        let place = |at: Option<usize>, priority, tokens: usize| {
            let rule = |w: &dyn Worker| {
                at.is_none_or(|i| {
                    w.url() == sides.published[0].workers()[i].url()
                        || w.url() == sides.published[1].workers()[0].url()
                })
            };
            engine
                .place(&PlaceRequest {
                    admits: Some(&rule),
                    ..sized_pair(&sides, priority, tokens)
                })
                .map(crate::tracking::Placement::kept)
        };

        // All prefills hold 9 of 10. Ending the listed pair frees decode but only one more token.
        let (victim, wait) = engine.preemptible(|| place(Some(0), -100, 1));
        let (_victim, wait) = (victim.expect("listed pair"), wait.expect("preemptible"));
        let _fills: Vec<_> = (0..workers)
            .map(|i| place(Some(i), -5, if i == 0 { 8 } else { 9 }).expect("fill"))
            .collect();
        let wake = engine.tickets.orders_wake();
        let before = preemption_visits();
        let Err(Unplaced::Held(ticket)) = place(None, -5, 3).map(|_| ()) else {
            panic!("decode is full");
        };
        assert_eq!(preemption_visits() - before, 0, "{order}: arrival");
        assert!(take_wake(&wake), "notify upkeep");
        let doc = engine.in_force();
        engine.tickets.reported(&*doc, Instant::now());
        engine.tickets.woken(&*doc, Instant::now());
        let room = doc.room("batch", MODEL, FIRST | DECODES).expect("pair");
        engine
            .tickets
            .wake_one((&room, MODEL), &*doc, Instant::now());
        assert_eq!(preemption_visits() - before, 0, "{order}: inline wakes");
        engine.wake_tickets(Instant::now());
        assert_eq!(preemption_visits() - before, workers, "{order}: upkeep");
        assert!(put_out::put_out(&wait).is_none(), "no prefill fits three");
        engine.wake_tickets(Instant::now());
        assert_eq!(preemption_visits() - before, workers, "no repeat scan");
        assert!(engine.tickets.give_up(ticket.id, &*doc, Instant::now()));

        // Two tokens would fit after the eviction. A cancellation must retire that attempt.
        let ask_two = || {
            let Err(Unplaced::Held(ticket)) = place(None, -5, 2).map(|_| ()) else {
                panic!("decode is still full");
            };
            assert!(put_out::put_out(&wait).is_none(), "no inline eviction");
            ticket
        };
        let canceled = ask_two();
        assert!(engine.tickets.give_up(canceled.id, &*doc, Instant::now()));
        engine.wake_tickets(Instant::now());
        assert_eq!(preemption_visits() - before, workers, "skip canceled head");
        assert!(put_out::put_out(&wait).is_none());
        let live = ask_two();
        engine.wake_tickets(Instant::now());
        assert!(
            put_out::put_out(&wait).is_some(),
            "two tokens fit after eviction"
        );
        assert_eq!(engine.upkeep_faults(), 0);
        assert!(engine.tickets.give_up(live.id, &*doc, Instant::now()));
    }
}

#[test]
fn first_fit_does_not_admit_against_dispatched_sends_drained_mid_restate() {
    let ids = [7_u32; 150];
    let engine = ordered(Some("first-fit"));
    let members = Arc::new(PublishedList::new(pool(1)));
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

    // 90 tokens dispatched plus 10 booked fill the 100-token limit, then 10 release.
    let mut stays = place(90, None).expect("room").kept();
    stays.sent(Side::Single);
    let ends = place(10, None).expect("room");
    let large = waits(place(50, None));
    drop(ends);
    assert!(!turned(large), "50 tokens do not fit behind 90 dispatched");

    // During restate's mid-drain window, 50- and 10-token arrivals enter `fits_behind` -> `fits`.
    let arrived = Rc::new(Cell::new(None));
    let (captured, members_in) = (Rc::clone(&arrived), Arc::clone(&members));
    at_the_put_out_look(move || {
        let ask = |tokens: usize| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members_in.lent());
            match engine
                .place(&PlaceRequest {
                    prompt,
                    ..request(-100, 0, None, lists)
                })
                .map(|_| ())
            {
                Err(Unplaced::Held(ticket)) => ticket,
                other => panic!("expected held ticket for {tokens}: {other:?}"),
            }
        };
        let second = ask(50);
        let small = ask(10);
        captured.set(Some((
            second,
            small,
            engine.tickets.turned_for(large.id, MODEL, 1),
            engine.tickets.turned_for(second.id, MODEL, 1),
            engine.tickets.turned_for(small.id, MODEL, 1),
        )));
    });
    engine.sweep(Instant::now() + Duration::from_secs(1));

    let (second, small, large_mid, second_mid, small_mid) = arrived.get().expect("look hook ran");
    assert!(!large_mid, "large ticket must not turn mid-restate");
    assert!(
        !second_mid,
        "second 50-token ticket must not turn mid-restate"
    );
    assert!(!small_mid, "10-token ticket defers during odd restate turn");
    assert!(!turned(large), "large ticket stays waiting after restate");
    assert!(!turned(second), "second ticket stays waiting after restate");
    assert!(turned(small), "10-token ticket turns once restate finishes");
    drop(stays);
}

#[tokio::test]
async fn partial_clear_on_banded_first_fit_wakes_waiting_upper_band_ticket_immediately() {
    let ids = [7_u32; 100];
    let load_limits = json!({
        "single": [
            { "limit": 4, "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 100 },
            { "limit": 100, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 100 },
        ],
    });
    let queues = json!([
        {
            "priority": -11,
            "size": 8,
            "timeout_ms": 60_000,
            "limit_percent": 50,
            "order": "fifo",
        },
        {
            "priority": -1,
            "size": 8,
            "timeout_ms": 60_000,
            "limit_percent": 100,
            "order": "first-fit",
        },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(1));
    let place = |tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        engine.place(&PlaceRequest {
            prompt,
            ..request(-1, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };

    let big = place(60, None).expect("60-token booking fits").kept();
    let small_a = place(10, None).expect("10-token booking fits").kept();
    let small_b = place(10, None)
        .expect("second 10-token booking fits")
        .kept();
    let fill = place(20, None)
        .expect("20-token booking fills worker")
        .kept();

    let Err(Unplaced::Held(ticket)) = place(40, None) else {
        panic!("40-token upper-band ticket must wait while worker is full");
    };
    drop(fill);
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "at 3 requests / 80 tokens, 40-token ticket still does not fit"
    );

    drop(big);
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST),
        "clearing lower token mark at 2 requests / 20 tokens must wake 40-token upper-band ticket"
    );
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let woken = place(40, Some(ticket))
        .expect("woken 40-token ticket fits at 2 requests / 20 tokens")
        .kept();
    drop((woken, small_a, small_b));
}
