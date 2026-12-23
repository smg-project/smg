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
        let out = put_out::put_out(&wait).is_some();
        assert_eq!(out, goes, "{tokens} tokens beside the 8 that stay");
        drop((stays, listed, wait));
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

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn returning_first_fit_and_best_fit_turns_revalidate_size_while_aged_skips_sizing() {
    let ids = [7_u32; 100];
    let make = |order: &str, starvation_ms: u32| {
        let load_limits = json!({ "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }] });
        let queues = json!([
            {
                "priority": -100,
                "size": 4,
                "timeout_ms": 600_000,
                "starvation_threshold_ms": starvation_ms,
                "order": order,
            },
        ]);
        hosted(&queued(
            holding(stock("round_robin"), 1, load_limits, 4),
            queues,
        ))
    };

    // Non-aged sized turns must revalidate their original size against remaining capacity.
    for order in ["first-fit", "best-fit"] {
        let engine = make(order, 599_999);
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

        let stays = place(-100, 40, None).expect("40 of 100");
        let filler = place(-100, 60, None).expect("100 of 100");
        let Err(Unplaced::Held(t50)) = place(-100, 50, None) else {
            panic!("{order}: 50-token arrival must wait at 100/100");
        };
        drop(filler);
        assert_eq!(engine.turn(t50).await, Turn::Now);

        // Unheld priority 0 raises worker usage from 40 to 70 (still open under 100).
        let mut extra = place(0, 30, None).expect("unheld 30 takes worker to 70/100");
        extra.sent(Side::Single);
        let Err(Unplaced::Held(t50_again)) = place(-100, 50, Some(t50)) else {
            panic!("{order}: returning 50-token turn must not over-admit to 120/100");
        };
        assert_eq!(t50_again.id, t50.id);

        // Dropping the 30-token work returns usage to 40/100 and wakes the 50-token turn.
        drop(extra);
        assert_eq!(engine.turn(t50_again).await, Turn::Now);
        let placed = place(-100, 50, Some(t50_again)).expect("50 fits at 40/100");
        drop((placed, stays));
    }

    // Aged (starved) sized turns skip sizing and pass at 70/100 while the worker is open.
    for order in ["first-fit", "best-fit"] {
        let engine = make(order, 500);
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

        let stays = place(-100, 40, None).expect("40 of 100");
        let filler = place(-100, 60, None).expect("100 of 100");
        let Err(Unplaced::Held(t_aged)) = place(-100, 50, None) else {
            panic!("{order}: 50-token arrival must wait");
        };
        tokio::time::advance(Duration::from_secs(60)).await;
        let mut extra = place(0, 30, None).expect("unheld 30 takes worker to 130/100");
        extra.sent(Side::Single);
        drop(filler);
        assert_eq!(engine.turn(t_aged).await, Turn::Now);
        let aged_placed =
            place(-100, 50, Some(t_aged)).expect("aged sized turn skips size constraint");
        drop((aged_placed, extra, stays));
    }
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
