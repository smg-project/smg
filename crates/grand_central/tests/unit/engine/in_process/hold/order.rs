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

#[tokio::test]
async fn returning_first_fit_and_best_fit_turns_revalidate_size_while_aged_skips_sizing() {
    let ids = [7_u32; 150];
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
    });
    for order in ["first-fit", "best-fit"] {
        let queues = json!([{
            "priority": -100,
            "size": 2,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": order,
        }]);
        let engine = hosted(&queued(
            holding(stock("round_robin"), 1, load_limits.clone(), 2),
            queues,
        ));
        let members = PublishedList::new(pool(1));
        let place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            engine.place(&PlaceRequest {
                prompt,
                ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
            })
        };
        let waits = |res: Result<_, Unplaced>| match res.map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("{order}: expected held ticket, got {other:?}"),
        };

        let base = place(-100, 40, None).expect("40/100");
        let fill = place(-100, 60, None).expect("100/100");
        let big = waits(place(-100, 50, None));
        drop(fill);
        assert_eq!(engine.turn(big).await, Turn::Now);
        let small = waits(place(-100, 20, None));

        let mut bump = place(0, 30, None).expect("unqueued bump");
        bump.sent(Side::Single);
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let _ = admitted.takes_owed();
        let again = waits(place(-100, 50, Some(big)));
        assert_eq!(again.id, big.id, "{order}: returning turn must wait again");
        assert_eq!(
            held(engine).0,
            vec![70.0],
            "{order}: returning turn must not place past ceiling"
        );
        assert!(
            !admitted.takes_owed(),
            "{order}: refused sized return must unbook quietly"
        );
        assert!(
            !engine.tickets.turned_for(small.id, MODEL, FIRST),
            "{order}: waits_again must defer waking smaller waiter off request path"
        );

        engine.wake_tickets(Instant::now());
        assert!(
            engine.tickets.turned_for(small.id, MODEL, FIRST),
            "{order}: deferred wake must turn fitting smaller waiter"
        );
        assert!(
            !engine.tickets.turned_for(big.id, MODEL, FIRST),
            "{order}: non-fitting big waiter stays queued at 70/100"
        );
        let small_placed = place(-100, 20, Some(small)).expect("20 fits at 70/100");
        drop((small_placed, base));
        engine.wake_tickets(Instant::now());
        assert_eq!(engine.turn(big).await, Turn::Now);
        let placed = place(-100, 50, Some(big)).expect("50 fits at 30/100");
        assert_eq!(held(engine).0, vec![80.0]);
        drop((placed, bump));

        let full_queues = json!([{
            "priority": -100,
            "size": 1,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 599_999,
            "order": order,
        }]);
        let full_engine = hosted(&queued(
            holding(stock("round_robin"), 1, load_limits.clone(), 1),
            full_queues,
        ));
        let full_members = PublishedList::new(pool(1));
        let full_place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            full_engine.place(&PlaceRequest {
                prompt,
                ..request(
                    priority,
                    0,
                    ticket,
                    WorkerLists::Single(full_members.lent()),
                )
            })
        };
        let fbase = full_place(-100, 40, None).expect("40/100");
        let ffill = full_place(-100, 60, None).expect("100/100");
        let fbig = waits(full_place(-100, 50, None));
        drop(ffill);
        assert_eq!(full_engine.turn(fbig).await, Turn::Now);
        let fsmall = waits(full_place(-100, 20, None));
        let mut fbump = full_place(0, 30, None).expect("unqueued bump");
        fbump.sent(Side::Single);
        let fdoc = full_engine.in_force();
        let fadm = fdoc.spec.engine().admitted().expect("admitted");
        let _ = fadm.takes_owed();
        let fbig_again = waits(full_place(-100, 50, Some(fbig)));
        assert_eq!(
            fbig_again.id, fbig.id,
            "{order}: returning sized turn must wait past full queue"
        );
        assert_eq!(
            full_engine.tickets.waiting(),
            vec![(Arc::from("batch"), 2)],
            "{order}: returning sized turn waits past size-1 queue"
        );
        assert!(
            !fadm.takes_owed(),
            "{order}: requeued sized return must unbook quietly"
        );
        assert!(
            !full_engine.tickets.turned_for(fsmall.id, MODEL, FIRST),
            "{order}: smaller waiter must wait for deferred wake"
        );
        match full_place(-100, 10, None).map(|_| ()) {
            Err(Unplaced::Shed { reason, .. }) => assert_eq!(reason, ShedReason::FlowLimit),
            other => {
                panic!("{order}: brand-new arrival must shed while queue is full, got {other:?}")
            }
        }
        full_engine.wake_tickets(Instant::now());
        assert!(
            full_engine.tickets.turned_for(fsmall.id, MODEL, FIRST),
            "{order}: deferred wake must turn smaller waiter"
        );
        assert!(
            !full_engine.tickets.turned_for(fbig_again.id, MODEL, FIRST),
            "{order}: non-fitting big waiter stays queued at 70/100"
        );
        let fplaced = full_place(-100, 20, Some(fsmall)).expect("20 fits at 70/100");
        drop((fplaced, fbase));
        full_engine.wake_tickets(Instant::now());
        assert_eq!(full_engine.turn(fbig_again).await, Turn::Now);
        let fbig_placed = full_place(-100, 50, Some(fbig_again)).expect("50 fits at 30/100");
        assert!(full_engine.tickets.waiting().is_empty());
        drop((fbig_placed, fbump));

        let aged_queues = json!([{
            "priority": -100,
            "size": 2,
            "timeout_ms": 60_000,
            "starvation_threshold_ms": 1_000,
            "order": order,
        }]);
        let aged_engine = hosted(&queued(
            holding(stock("round_robin"), 1, load_limits.clone(), 2),
            aged_queues,
        ));
        let aged_members = PublishedList::new(pool(1));
        let aged_place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            aged_engine.place(&PlaceRequest {
                prompt,
                ..request(
                    priority,
                    0,
                    ticket,
                    WorkerLists::Single(aged_members.lent()),
                )
            })
        };
        let mut abase = aged_place(0, 70, None).expect("70/100");
        abase.sent(Side::Single);
        let afill = aged_place(-100, 30, None).expect("100/100");
        let abig = waits(aged_place(-100, 50, None));
        drop(afill);
        aged_engine.sweep(Instant::now() + Duration::from_secs(2));
        assert_eq!(aged_engine.turn(abig).await, Turn::Now);
        let aplaced =
            aged_place(-100, 50, Some(abig)).expect("aged returning turn must bypass size recheck");
        drop((aplaced, abase));
    }
}

#[tokio::test]
async fn returning_sized_sibling_turns_place_on_other_open_worker_without_waiting() {
    let ids = [7_u32; 100];
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([{
        "priority": -100,
        "size": 4,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    }]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 4),
        queues,
    ));
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        engine.place(&PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };
    let waits = |res: Result<_, Unplaced>| match res.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected held ticket, got {other:?}"),
    };

    let b0 = place(-100, 50, None).expect("w0 50/100");
    let b1 = place(-100, 50, None).expect("w1 50/100");
    let f0 = place(-100, 50, None).expect("w0 100/100");
    let f1 = place(-100, 50, None).expect("w1 100/100");
    let t1 = waits(place(-100, 50, None));
    let t2 = waits(place(-100, 50, None));
    drop((f0, f1));
    assert_eq!(engine.turn(t1).await, Turn::Now);
    assert_eq!(engine.turn(t2).await, Turn::Now);

    let p1 = place(-100, 50, Some(t1)).expect("first sibling fills one worker");
    let p2 = place(-100, 50, Some(t2)).expect("second sibling lands on remaining open worker");
    assert_eq!(held(engine).0, vec![200.0]);
    drop((p1, p2, b0, b1));
}

#[tokio::test]
async fn returning_sized_turn_summary_check_is_constant_time_on_large_pool() {
    use crate::engine::{
        framework::admission::sizing::tests as sizing_tests, in_process::tickets::Rooms,
    };

    const WORKERS: usize = 512;
    let ids = [7_u32; 100];
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([{
        "priority": -100,
        "size": 4,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    }]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 4),
        queues,
    ));
    let members = PublishedList::new(pool(WORKERS));
    let place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        engine.place(&PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };

    let mut fills: Vec<_> = (0..WORKERS)
        .map(|_| place(-100, 100, None).expect("fill worker"))
        .collect();
    let Err(Unplaced::Held(turn)) = place(-100, 50, None) else {
        panic!("512 full workers must hold 50-token request");
    };
    let _ = fills.pop();
    assert_eq!(engine.turn(turn).await, Turn::Now);
    engine.sweep(Instant::now());

    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
    assert!(sizing_tests::dirty_slots(&room, 0).is_empty());
    let before_dirty = sizing_tests::summary_evals(&room, 0);

    let mut bump = place(0, 70, None).expect("unqueued bump lands on the single open worker");
    bump.sent(Side::Single);
    assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), 1);

    let Err(Unplaced::Held(again)) = place(-100, 50, Some(turn)) else {
        panic!("returning 50-token turn must wait again behind 70 tokens");
    };
    assert_eq!(again.id, turn.id);
    assert_eq!(
        sizing_tests::summary_evals(&room, 0) - before_dirty,
        1,
        "summary check must evaluate only the 1 dirty slot out of {WORKERS}"
    );

    let _ = fills.pop();
    engine.wake_tickets(Instant::now());
    assert_eq!(engine.turn(turn).await, Turn::Now);
    engine.sweep(Instant::now());
    assert!(sizing_tests::dirty_slots(&room, 0).is_empty());
    let before_clean = sizing_tests::summary_evals(&room, 0);
    let placed = place(-100, 50, Some(turn)).expect("returning turn passes on clean summary");
    assert_eq!(
        sizing_tests::summary_evals(&room, 0),
        before_clean,
        "clean returning turn must read summary without evaluating any worker"
    );
    drop((placed, bump, fills));
}

#[tokio::test]
async fn returning_sized_turn_exactness_fallbacks_and_edge_cases() {
    use crate::engine::{
        framework::admission::sizing::tests as sizing_tests, in_process::tickets::Rooms,
    };

    let ids = [7_u32; 150];
    let queues = json!([{
        "priority": -100,
        "size": 4,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    }]);

    let non_exact = [
        json!({ "single": [
            { "limit": 100, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 100 },
            { "limit": 10, "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 100 },
        ]}),
        json!({ "single": [{
            "limit": 140,
            "metrics": [{ "name": "sent.tokens" }, { "name": "request.prompt_tokens" }],
            "reopen_at_percent": 100,
        }]}),
        json!({ "single": [{
            "limit": 2,
            "metrics": [{ "name": "candidate.in_flight" }],
            "reopen_at_percent": 100,
        }]}),
        json!({ "single": [{
            "limit": "load.max_running",
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 100,
        }]}),
    ];
    for (idx, limits) in non_exact.into_iter().enumerate() {
        let doc_spec = queued(holding(stock("round_robin"), 1, limits, 4), queues.clone());
        let engine = in_flight::counting_hosted(&doc_spec);
        let members = PublishedList::new(pool(1));
        let p = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..10]),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        });
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        assert_eq!(
            sizing_tests::summary_levels(&room, 0),
            0,
            "non-exact case {idx} must disable exact summary"
        );
        assert_eq!(
            sizing_tests::summary_evals(&room, 0),
            0,
            "non-exact case {idx} must not evaluate a summary"
        );
        drop(p);
    }

    let exact_reopen = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 50,
        }],
    });
    let over_engine = hosted(&queued(
        holding(stock("round_robin"), 1, exact_reopen, 4),
        queues.clone(),
    ));
    let over_members = PublishedList::new(pool(1));
    let over_place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        over_engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(
                priority,
                0,
                ticket,
                WorkerLists::Single(over_members.lent()),
            )
        })
    };
    let obase = over_place(-100, 40, None).expect("40/100");
    {
        let over_doc = over_engine.in_force();
        let over_room = Rooms::room(&*over_doc, "batch", MODEL, FIRST).expect("over room");
        assert!(
            sizing_tests::summary_levels(&over_room, 0) > 0,
            "exact single-rule pool must enable summary levels"
        );
    }
    let ofill = over_place(-100, 60, None).expect("100/100");
    let Err(Unplaced::Held(huge)) = over_place(-100, 120, None) else {
        panic!("oversized 120-token request must wait");
    };
    drop(ofill);
    assert_eq!(over_engine.turn(huge).await, Turn::Now);
    let mut obump = over_place(0, 20, None).expect("60/100 crosses 50% reopen mark");
    obump.sent(Side::Single);
    let Err(Unplaced::Held(again)) = over_place(-100, 120, Some(huge)) else {
        panic!("exact share=1.0 oversized turn must wait again above reopen mark");
    };
    assert_eq!(again.id, huge.id);
    drop(obase);
    over_engine.wake_tickets(Instant::now());
    assert_eq!(over_engine.turn(huge).await, Turn::Now);
    let oplaced = over_place(-100, 120, Some(huge)).expect("fits back at 20/100 <= 50");
    drop((oplaced, obump));

    let shared_reopen = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 25,
        }],
    });
    let shared_doc = queued(
        logging(stock("round_robin"), 1, shared_reopen, 0.5),
        queues.clone(),
    );
    let shared_engine = log_hosted(&shared_doc);
    let shared_members = PublishedList::new(pool(1));
    let shared_place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        shared_engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(
                priority,
                0,
                ticket,
                WorkerLists::Single(shared_members.lent()),
            )
        })
    };
    let sfill = shared_place(-100, 60, None).expect("closes 50% share");
    let Err(Unplaced::Held(shuge)) = shared_place(-100, 120, None) else {
        panic!("oversized share<1.0 request must wait");
    };
    drop(sfill);
    assert_eq!(shared_engine.turn(shuge).await, Turn::Now);
    let mut sbump = shared_place(0, 30, None).expect("bump under share<1.0");
    sbump.sent(Side::Single);
    let splaced = shared_place(-100, 120, Some(shuge))
        .expect("oversized share<1.0 fallback keeps main turn_stands behavior");
    drop((splaced, sbump));

    let exact_100 = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
    });
    let mut_engine = hosted(&queued(
        holding(stock("round_robin"), 1, exact_100, 4),
        queues.clone(),
    ));
    let workers = pool(2);
    let list_two = PublishedList::new(Arc::clone(&workers));
    let w0_placed = mut_engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..70]),
                ..Prompt::NONE
            },
            ..request(0, 0, None, WorkerLists::Single(list_two.lent()))
        })
        .expect("busy worker 70/100");
    let busy = Arc::clone(&w0_placed.worker);
    let idle = if Arc::ptr_eq(&busy, &workers[0]) {
        Arc::clone(&workers[1])
    } else {
        Arc::clone(&workers[0])
    };
    let mut w0_load = w0_placed.kept();
    w0_load.sent(Side::Single);
    let w1_fill = mut_engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..100]),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(list_two.lent()))
        })
        .expect("idle worker 100/100");
    let w0_cap = mut_engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..30]),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(list_two.lent()))
        })
        .expect("busy worker 100/100");
    let Err(Unplaced::Held(turn)) = mut_engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..50]),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, WorkerLists::Single(list_two.lent()))
    }) else {
        panic!("both workers full");
    };
    drop((w1_fill, w0_cap));
    assert_eq!(mut_engine.turn(turn).await, Turn::Now);

    idle.set_status(WorkerStatus::NotReady);
    mut_engine.sweep(Instant::now());
    let Err(Unplaced::Held(requeued)) = mut_engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..50]),
            ..Prompt::NONE
        },
        ..request(-100, 0, Some(turn), WorkerLists::Single(list_two.lent()))
    }) else {
        panic!("not-ready idle worker must leave summary at 70 so 50-token turn waits again");
    };
    assert_eq!(requeued.id, turn.id);

    idle.set_status(WorkerStatus::Ready);
    mut_engine.sweep(Instant::now());
    mut_engine.wake_tickets(Instant::now());
    assert_eq!(mut_engine.turn(turn).await, Turn::Now);

    let list_one = PublishedList::new(Arc::from([busy]));
    drop(list_two);
    match mut_engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..1]),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, WorkerLists::Single(list_one.lent()))
    }) {
        Ok(p) => drop(p),
        Err(Unplaced::Held(j)) => mut_engine.give_up(j, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected result joining list_one: {other:?}"),
    }
    mut_engine.sweep(Instant::now());
    let Err(Unplaced::Held(retired)) = mut_engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..50]),
            ..Prompt::NONE
        },
        ..request(-100, 0, Some(turn), WorkerLists::Single(list_one.lent()))
    }) else {
        panic!("retiring idle worker must update summary to 70 so 50-token turn waits again");
    };
    assert_eq!(retired.id, turn.id);
    drop(w0_load);

    let pd_limits = json!({
        "prefill": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
        "decode": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
    });
    let pd_presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let pd_engine = hosted(&queued(holding(pd_presets, 1, pd_limits, 4), queues));
    let sides = Sides::two();
    sides.published[0].workers()[1].set_status(WorkerStatus::NotReady);
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    let place_pair = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        pd_engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(priority, 0, ticket, WorkerLists::Pair(sides.lists()))
        })
    };
    let pbase = place_pair(-100, 40, None).expect("pair 40/100");
    let pfill = place_pair(-100, 60, None).expect("pair 100/100");
    let Err(Unplaced::Held(pturn)) = place_pair(-100, 50, None) else {
        panic!("pair full");
    };
    drop(pfill);
    assert_eq!(pd_engine.turn(pturn).await, Turn::Now);
    let mut pbump = place_pair(0, 30, None).expect("unqueued pair bump");
    pbump.sent(Side::Decode);
    let Err(Unplaced::Held(pagain)) = place_pair(-100, 50, Some(pturn)) else {
        panic!("decode at 70/100 must rehold returning 50-token pair turn");
    };
    assert_eq!(pagain.id, pturn.id);
    drop((pbase, pbump));

    const MID_IDS: [u32; 100] = [7_u32; 100];
    let mid_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 100,
        }],
    });
    let mid_queues = json!([{
        "priority": -100,
        "size": 4,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 599_999,
        "order": "first-fit",
    }]);
    let mid_engine = hosted(&queued(
        holding(stock("round_robin"), 1, mid_limits, 4),
        mid_queues,
    ));
    let mid_members = Arc::new(PublishedList::new(pool(1)));
    let mid_place = |tokens: usize, ticket: Option<Ticket>| {
        mid_engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&MID_IDS[..tokens]),
                ..Prompt::NONE
            },
            ..request(-100, 0, ticket, WorkerLists::Single(mid_members.lent()))
        })
    };
    let mbase = mid_place(40, None).expect("40/100");
    let mfill = mid_place(60, None).expect("100/100");
    let Err(Unplaced::Held(mturn)) = mid_place(50, None) else {
        panic!("100/100 must hold 50-token request");
    };
    drop(mfill);
    assert_eq!(mid_engine.turn(mturn).await, Turn::Now);
    mid_engine.sweep(Instant::now());

    let seen_mid = Rc::new(Cell::new(None));
    let (captured, members_in) = (Rc::clone(&seen_mid), Arc::clone(&mid_members));
    at_the_put_out_look(move || {
        let res = mid_engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&MID_IDS[..50]),
                ..Prompt::NONE
            },
            ..request(-100, 0, Some(mturn), WorkerLists::Single(members_in.lent()))
        });
        let Err(Unplaced::Held(reheld)) = res.map(|_| ()) else {
            panic!("mid-restate returning turn must re-queue when restating turn is odd");
        };
        captured.set(Some(reheld.id));
    });
    mid_engine.sweep(Instant::now() + Duration::from_secs(1));
    assert_eq!(
        seen_mid.get(),
        Some(mturn.id),
        "mid-restate look hook must re-queue the returning turn"
    );
    assert_eq!(
        mid_engine.turn(mturn).await,
        Turn::Now,
        "restate exit must re-open and wake the mid-restate returning turn"
    );
    let mplaced = mid_place(50, Some(mturn)).expect("50 fits once restate finishes");
    drop((mplaced, mbase));
}

#[test]
fn starved_ahead_defers_unsummarized_sized_arrival_without_scanning_workers() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    use crate::engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::{Admitted, Asked, Rooms},
    };

    const WORKERS: usize = 32;
    let ids = [7_u32; 100];

    for order in ["first-fit", "best-fit"] {
        let reads = Arc::new(AtomicUsize::new(0));
        let workers: Arc<[Arc<dyn Worker>]> = (0..WORKERS)
            .map(|i| count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads)))
            .collect();
        let members = PublishedList::new(workers);
        let load_limits = json!({
            "single": [{
                "limit": 100,
                "metrics": [
                    { "name": "sent.tokens", "multiplier": 1.0 },
                    { "name": "candidate.in_flight", "multiplier": 10.0 }
                ],
                "reopen_at_percent": 100,
            }],
        });
        let queues = json!([{
            "priority": -100,
            "size": 8,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 500,
            "order": order,
        }]);
        let engine = in_flight::counting_hosted(&queued(
            holding(stock("round_robin"), 1, load_limits, 8),
            queues,
        ));
        let place = |priority: i32, tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let partials: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, 70).expect("load worker to 80/100"))
            .collect();
        let caps: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, 20).expect("fill worker to 100/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        let ask = |band: i32, tokens: u32, seed: u64| Asked {
            admission: "batch",
            model: MODEL,
            band,
            part: Part {
                tokens,
                ..Part::default()
            },
            pools: FIRST,
            seed,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: 0,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        let t0 = Instant::now();
        let Admitted::Held { id: l1, .. } =
            engine.tickets.admit(&ask(-100, 50, 1), &*room, &*doc, t0)
        else {
            panic!("{order}: full pool must hold l1");
        };
        let Admitted::Held { id: l2, .. } =
            engine.tickets.admit(&ask(-100, 50, 2), &*room, &*doc, t0)
        else {
            panic!("{order}: full pool must hold l2");
        };
        drop(caps);
        assert!(
            !engine.tickets.turned_for(l1, MODEL, FIRST),
            "{order}: l1 must still wait before arrival"
        );
        reads.store(0, Ordering::SeqCst);

        let t_age = t0 + Duration::from_millis(500);
        let admitted = engine
            .tickets
            .admit(&ask(-100, 10, 3), &*room, &*doc, t_age);
        assert_eq!(
            reads.load(Ordering::SeqCst),
            0,
            "{order}: same-band arrival must not scan unsummarized workers under file lock"
        );
        let Admitted::Held { id: arrival, .. } = admitted else {
            panic!("{order}: same-band arrival must wait behind starved head");
        };
        assert!(
            !engine.tickets.turned_for(l1, MODEL, FIRST),
            "{order}: unsummarized sizing defers starved head to off-path wake"
        );
        assert!(
            !engine.tickets.turned_for(arrival, MODEL, FIRST),
            "{order}: young arrival must not jump ahead of deferred starved head"
        );

        engine.tickets.wake_deferred_orders(&*doc, t_age);
        assert!(
            reads.load(Ordering::SeqCst) >= WORKERS,
            "{order}: off-path wake performs the unsummarized sizing scan"
        );
        assert!(
            engine.tickets.turned_for(l1, MODEL, FIRST),
            "{order}: off-path deferred wake promotes starved head"
        );
        assert_eq!(
            engine.tickets.reserved_room(l1, GatewayId::LOCAL),
            Some(room.number()),
            "{order}: unfitting aged head bypasses sizing on off-path wake"
        );
        assert!(
            !engine.tickets.turned_for(l2, MODEL, FIRST),
            "{order}: second aged ticket waits in cooldown after l1 bypassed sizing"
        );
        assert!(engine.tickets.give_up(l1, &*doc, t_age));
        assert!(engine.tickets.give_up(l2, &*doc, t_age));
        assert!(engine.tickets.give_up(arrival, &*doc, t_age));
        drop(partials);
    }

    let reads = Arc::new(AtomicUsize::new(0));
    let workers: Arc<[Arc<dyn Worker>]> = (0..WORKERS)
        .map(|i| count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads)))
        .collect();
    let members = PublishedList::new(workers);
    let exact_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens", "multiplier": 1.0 }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([{
        "priority": -100,
        "size": 8,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 500,
        "order": "first-fit",
    }]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, exact_limits, 8),
        queues,
    ));
    let place = |priority: i32, tokens: usize| {
        engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(priority, 0, None, WorkerLists::Single(members.lent()))
        })
    };
    let partials: Vec<_> = (0..WORKERS)
        .map(|_| place(-100, 70).expect("load exact worker to 70/100"))
        .collect();
    let caps: Vec<_> = (0..WORKERS)
        .map(|_| place(-100, 30).expect("fill exact worker to 100/100"))
        .collect();
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
    let ask = |band: i32, tokens: u32, seed: u64| Asked {
        admission: "batch",
        model: MODEL,
        band,
        part: Part {
            tokens,
            ..Part::default()
        },
        pools: FIRST,
        seed,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: 0,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    };
    let t0 = Instant::now();
    let Admitted::Held { id: l1, .. } = engine.tickets.admit(&ask(-100, 50, 1), &*room, &*doc, t0)
    else {
        panic!("exact full pool must hold l1");
    };
    let Admitted::Held { id: l2, .. } = engine.tickets.admit(&ask(-100, 50, 2), &*room, &*doc, t0)
    else {
        panic!("exact full pool must hold l2");
    };
    drop(caps);
    assert!(!engine.tickets.turned_for(l1, MODEL, FIRST));
    let _ = room.fits(
        Part {
            tokens: 50,
            ..Part::default()
        },
        FIRST,
    );
    let evals_before = sizing_tests::summary_evals(&room, 0);
    reads.store(0, Ordering::SeqCst);

    let t_age = t0 + Duration::from_millis(500);
    let Admitted::Held { id: arrival, .. } =
        engine
            .tickets
            .admit(&ask(-100, 10, 3), &*room, &*doc, t_age)
    else {
        panic!("exact arrival waits behind aged head");
    };
    assert_eq!(reads.load(Ordering::SeqCst), 0);
    assert_eq!(
        sizing_tests::summary_evals(&room, 0),
        evals_before,
        "exact summary answers O(1) on clean pool without scanning workers"
    );
    assert!(engine.tickets.turned_for(l1, MODEL, FIRST));
    assert_eq!(
        engine.tickets.reserved_room(l1, GatewayId::LOCAL),
        Some(room.number())
    );
    assert!(!engine.tickets.turned_for(l2, MODEL, FIRST));
    assert!(engine.tickets.give_up(l1, &*doc, t_age));
    assert!(engine.tickets.give_up(l2, &*doc, t_age));
    assert!(engine.tickets.give_up(arrival, &*doc, t_age));
    drop(partials);
}

#[test]
fn starved_arrival_dirty_exact_summary_does_not_drain_under_file_lock() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    use crate::engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::{Admitted, Asked, Rooms},
    };

    const WORKERS: usize = 32;
    let ids = [7_u32; 100];

    for order in ["first-fit", "best-fit"] {
        let reads = Arc::new(AtomicUsize::new(0));
        let workers: Arc<[Arc<dyn Worker>]> = (0..WORKERS)
            .map(|i| count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads)))
            .collect();
        let members = PublishedList::new(workers);
        let exact_limits = json!({
            "single": [{
                "limit": 100,
                "metrics": [{ "name": "sent.tokens", "multiplier": 1.0 }],
                "reopen_at_percent": 100,
            }],
        });
        let queues = json!([{
            "priority": -100,
            "size": 8,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 500,
            "order": order,
        }]);
        let engine = hosted(&queued(
            holding(stock("round_robin"), 1, exact_limits, 8),
            queues,
        ));
        let place = |priority: i32, tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, 70).expect("load exact worker to 70/100"))
            .collect();
        let caps: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, 30).expect("fill exact worker to 100/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        let ask = |band: i32, tokens: u32, seed: u64| Asked {
            admission: "batch",
            model: MODEL,
            band,
            part: Part {
                tokens,
                ..Part::default()
            },
            pools: FIRST,
            seed,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: 0,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        let t0 = Instant::now();
        let Admitted::Held { id: l1, .. } =
            engine.tickets.admit(&ask(-100, 50, 1), &*room, &*doc, t0)
        else {
            panic!("{order}: full pool must hold l1");
        };
        let Admitted::Held { id: l2, .. } =
            engine.tickets.admit(&ask(-100, 50, 2), &*room, &*doc, t0)
        else {
            panic!("{order}: full pool must hold l2");
        };
        drop(caps);
        for partial in &mut partials {
            partial.sent(Side::Single);
        }
        assert_eq!(
            sizing_tests::dirty_slots(&room, 0).len(),
            WORKERS,
            "{order}: sends leave every exact-summary slot dirty"
        );
        let evals_before = sizing_tests::summary_evals(&room, 0);
        reads.store(0, Ordering::SeqCst);

        let t_age = t0 + Duration::from_millis(500);
        let Admitted::Held { id: arrival, .. } =
            engine
                .tickets
                .admit(&ask(-100, 10, 3), &*room, &*doc, t_age)
        else {
            panic!("{order}: dirty exact-summary arrival must wait behind starved head");
        };
        assert_eq!(
            sizing_tests::summary_evals(&room, 0),
            evals_before,
            "{order}: arrival must not drain dirty exact-summary slots under file lock"
        );
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        assert_eq!(
            sizing_tests::dirty_slots(&room, 0).len(),
            WORKERS,
            "{order}: dirty slots stay queued for the off-path wake"
        );
        assert!(!engine.tickets.turned_for(l1, MODEL, FIRST));
        assert!(!engine.tickets.turned_for(arrival, MODEL, FIRST));

        engine.tickets.wake_deferred_orders(&*doc, t_age);
        assert!(
            sizing_tests::dirty_slots(&room, 0).is_empty(),
            "{order}: off-path wake drains dirty exact-summary slots"
        );
        assert!(
            sizing_tests::summary_evals(&room, 0) >= evals_before + WORKERS as u64,
            "{order}: off-path wake evaluates the dirty slots"
        );
        assert!(engine.tickets.turned_for(l1, MODEL, FIRST));
        assert_eq!(
            engine.tickets.reserved_room(l1, GatewayId::LOCAL),
            Some(room.number())
        );
        assert!(!engine.tickets.turned_for(l2, MODEL, FIRST));
        assert!(engine.tickets.give_up(l1, &*doc, t_age));
        assert!(engine.tickets.give_up(l2, &*doc, t_age));
        assert!(engine.tickets.give_up(arrival, &*doc, t_age));
        drop(partials);
    }
}

#[test]
fn starved_arrival_at_full_cap_resolves_eligible_head_without_worker_scan() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    use crate::engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::{Admitted, Asked, Rooms},
    };

    const WORKERS: usize = 32;
    let ids = [7_u32; 100];

    for (order, adm_cap, band_cap, unsummarized) in [
        ("first-fit", 2, 2, true),
        ("best-fit", 2, 2, true),
        ("first-fit", 8, 2, true),
        ("first-fit", 2, 2, false),
    ] {
        let reads = Arc::new(AtomicUsize::new(0));
        let workers: Arc<[Arc<dyn Worker>]> = (0..WORKERS)
            .map(|i| count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads)))
            .collect();
        let members = PublishedList::new(workers);
        let load_limits = if unsummarized {
            json!({
                "single": [{
                    "limit": 100,
                    "metrics": [
                        { "name": "sent.tokens", "multiplier": 1.0 },
                        { "name": "candidate.in_flight", "multiplier": 10.0 }
                    ],
                    "reopen_at_percent": 100,
                }],
            })
        } else {
            json!({
                "single": [{
                    "limit": 100,
                    "metrics": [{ "name": "sent.tokens", "multiplier": 1.0 }],
                    "reopen_at_percent": 100,
                }],
            })
        };
        let queues = json!([{
            "priority": -100,
            "size": band_cap,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 500,
            "order": order,
        }]);
        let spec = queued(
            holding(stock("round_robin"), 1, load_limits, adm_cap),
            queues,
        );
        let engine = if unsummarized {
            in_flight::counting_hosted(&spec)
        } else {
            hosted(&spec)
        };
        let place = |priority: i32, tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let cap_tokens = if unsummarized { 20 } else { 30 };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, 70).expect("load worker partial"))
            .collect();
        let caps: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, cap_tokens).expect("fill worker to 100/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        let ask = |band: i32, tokens: u32, seed: u64| Asked {
            admission: "batch",
            model: MODEL,
            band,
            part: Part {
                tokens,
                ..Part::default()
            },
            pools: FIRST,
            seed,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: 0,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        let t0 = Instant::now();
        let Admitted::Held { id: l1, .. } =
            engine.tickets.admit(&ask(-100, 50, 1), &*room, &*doc, t0)
        else {
            panic!("{order}: full pool must hold l1");
        };
        let Admitted::Held { id: l2, .. } =
            engine.tickets.admit(&ask(-100, 50, 2), &*room, &*doc, t0)
        else {
            panic!("{order}: full pool must hold l2");
        };
        drop(caps);
        if !unsummarized {
            for partial in &mut partials {
                partial.sent(Side::Single);
            }
            assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), WORKERS);
        }
        let drained_under_lock = Arc::new(AtomicBool::new(false));
        let lock_flag = Arc::clone(&drained_under_lock);
        let _hook = sizing_tests::on_drain_dirty(move || {
            if engine.tickets.file_is_locked() {
                lock_flag.store(true, Ordering::SeqCst);
            }
        });
        reads.store(0, Ordering::SeqCst);

        let t_age = t0 + Duration::from_millis(500);
        let admitted = engine
            .tickets
            .admit(&ask(-100, 10, 3), &*room, &*doc, t_age);
        assert_eq!(
            reads.load(Ordering::SeqCst),
            0,
            "{order}: full-cap arrival must not scan workers under file lock"
        );
        assert!(
            !drained_under_lock.load(Ordering::SeqCst),
            "{order}: full-cap arrival must not drain dirty summary under file lock"
        );
        let Admitted::Held { id: arrival, .. } = admitted else {
            panic!(
                "{order} ({adm_cap}/{band_cap}, unsummarized={unsummarized}): eligible aged head must free a slot before cap decision, got {admitted:?}"
            );
        };
        assert!(
            engine.tickets.turned_for(l1, MODEL, FIRST),
            "{order}: eligible aged head must promote to free the slot"
        );
        assert_eq!(
            engine.tickets.reserved_room(l1, GatewayId::LOCAL),
            Some(room.number())
        );
        assert!(
            !engine.tickets.turned_for(l2, MODEL, FIRST),
            "{order}: second starved waiter stays in cooldown"
        );
        assert!(
            !engine.tickets.turned_for(arrival, MODEL, FIRST),
            "{order}: young arrival waits behind deferred l2"
        );

        let shed = engine
            .tickets
            .admit(&ask(-100, 10, 4), &*room, &*doc, t_age);
        assert!(
            matches!(shed, Admitted::Full { .. }),
            "{order}: once l1 consumed cooldown, full queue must shed next arrival, got {shed:?}"
        );
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        assert!(engine.tickets.give_up(l1, &*doc, t_age));
        assert!(engine.tickets.give_up(l2, &*doc, t_age));
        assert!(engine.tickets.give_up(arrival, &*doc, t_age));
        drop(partials);
    }
}

#[test]
fn starved_full_cap_retry_keeps_deferred_when_second_waiter_is_young() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    use crate::engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::{Admitted, Asked, Rooms},
    };

    const WORKERS: usize = 32;
    let ids = [7_u32; 100];

    for (order, unsummarized) in [
        ("first-fit", true),
        ("best-fit", true),
        ("first-fit", false),
        ("best-fit", false),
    ] {
        let reads = Arc::new(AtomicUsize::new(0));
        let workers: Arc<[Arc<dyn Worker>]> = (0..WORKERS)
            .map(|i| count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads)))
            .collect();
        let members = PublishedList::new(workers);
        let load_limits = if unsummarized {
            json!({
                "single": [{
                    "limit": 100,
                    "metrics": [
                        { "name": "sent.tokens", "multiplier": 1.0 },
                        { "name": "candidate.in_flight", "multiplier": 10.0 }
                    ],
                    "reopen_at_percent": 100,
                }],
            })
        } else {
            json!({
                "single": [{
                    "limit": 100,
                    "metrics": [{ "name": "sent.tokens", "multiplier": 1.0 }],
                    "reopen_at_percent": 100,
                }],
            })
        };
        let queues = json!([{
            "priority": -100,
            "size": 2,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 500,
            "order": order,
        }]);
        let spec = queued(holding(stock("round_robin"), 1, load_limits, 2), queues);
        let engine = if unsummarized {
            in_flight::counting_hosted(&spec)
        } else {
            hosted(&spec)
        };
        let place = |priority: i32, tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let cap_tokens = if unsummarized { 20 } else { 30 };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, 70).expect("load worker partial"))
            .collect();
        let caps: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, cap_tokens).expect("fill worker to 100/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        let ask = |band: i32, tokens: u32, seed: u64| Asked {
            admission: "batch",
            model: MODEL,
            band,
            part: Part {
                tokens,
                ..Part::default()
            },
            pools: FIRST,
            seed,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: 0,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        let t0 = Instant::now();
        let Admitted::Held { id: l1, .. } =
            engine.tickets.admit(&ask(-100, 50, 1), &*room, &*doc, t0)
        else {
            panic!("{order}: full pool must hold l1");
        };
        let Admitted::Held { id: l2, .. } = engine.tickets.admit(
            &ask(-100, 50, 2),
            &*room,
            &*doc,
            t0 + Duration::from_millis(1),
        ) else {
            panic!("{order}: full pool must hold young l2");
        };
        drop(caps);
        if !unsummarized {
            for partial in &mut partials {
                partial.sent(Side::Single);
            }
            assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), WORKERS);
        }
        let drained_under_lock = Arc::new(AtomicBool::new(false));
        let lock_flag = Arc::clone(&drained_under_lock);
        let _hook = sizing_tests::on_drain_dirty(move || {
            if engine.tickets.file_is_locked() {
                lock_flag.store(true, Ordering::SeqCst);
            }
        });
        reads.store(0, Ordering::SeqCst);

        let t_age = t0 + Duration::from_millis(500);
        let Admitted::Held { id: arrival, .. } =
            engine
                .tickets
                .admit(&ask(-100, 50, 3), &*room, &*doc, t_age)
        else {
            panic!("{order} (unsummarized={unsummarized}): arrival must be held after l1 bypasses");
        };
        assert_eq!(
            reads.load(Ordering::SeqCst),
            0,
            "{order} (unsummarized={unsummarized}): full-cap retry with young l2 must keep deferred and skip fits_behind worker scan"
        );
        assert!(
            !drained_under_lock.load(Ordering::SeqCst),
            "{order} (unsummarized={unsummarized}): drain_dirty must never run under Tickets::file lock during admit"
        );
        assert!(engine.tickets.turned_for(l1, MODEL, FIRST));
        assert!(!engine.tickets.turned_for(l2, MODEL, FIRST));
        assert!(!engine.tickets.turned_for(arrival, MODEL, FIRST));
        assert!(engine.tickets.give_up(l1, &*doc, t_age));
        assert!(engine.tickets.give_up(l2, &*doc, t_age));
        assert!(engine.tickets.give_up(arrival, &*doc, t_age));
        drop(partials);
    }
}

#[test]
fn starved_full_cap_non_holding_arrival_skips_bypass() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    use crate::engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::{Admitted, Asked, Rooms},
    };

    const WORKERS: usize = 32;
    let ids = [7_u32; 100];

    for (order, unsummarized) in [("first-fit", true), ("first-fit", false)] {
        let reads = Arc::new(AtomicUsize::new(0));
        let workers: Arc<[Arc<dyn Worker>]> = (0..WORKERS)
            .map(|i| count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads)))
            .collect();
        let members = PublishedList::new(workers);
        let load_limits = if unsummarized {
            json!({
                "single": [{
                    "limit": 100,
                    "metrics": [
                        { "name": "sent.tokens", "multiplier": 1.0 },
                        { "name": "candidate.in_flight", "multiplier": 10.0 }
                    ],
                    "reopen_at_percent": 100,
                }],
            })
        } else {
            json!({
                "single": [{
                    "limit": 100,
                    "metrics": [{ "name": "sent.tokens", "multiplier": 1.0 }],
                    "reopen_at_percent": 100,
                }],
            })
        };
        let queues = json!([{
            "priority": -100,
            "size": 2,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 500,
            "order": order,
        }]);
        let spec = queued(holding(stock("round_robin"), 1, load_limits, 2), queues);
        let engine = if unsummarized {
            in_flight::counting_hosted(&spec)
        } else {
            hosted(&spec)
        };
        let place = |priority: i32, tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(priority, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let cap_tokens = if unsummarized { 20 } else { 30 };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, 70).expect("load worker partial"))
            .collect();
        let caps: Vec<_> = (0..WORKERS)
            .map(|_| place(-100, cap_tokens).expect("fill worker to 100/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        let ask = |tokens: u32, seed: u64, holds: bool| Asked {
            admission: "batch",
            model: MODEL,
            band: -100,
            part: Part {
                tokens,
                ..Part::default()
            },
            pools: FIRST,
            seed,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: 0,
            holds,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        let t0 = Instant::now();
        let Admitted::Held { id: l1, .. } =
            engine.tickets.admit(&ask(50, 1, true), &*room, &*doc, t0)
        else {
            panic!("must hold l1");
        };
        let Admitted::Held { id: l2, .. } =
            engine.tickets.admit(&ask(50, 2, true), &*room, &*doc, t0)
        else {
            panic!("must hold l2");
        };
        drop(caps);
        let evals_before = (!unsummarized).then(|| {
            for partial in &mut partials {
                partial.sent(Side::Single);
            }
            sizing_tests::summary_evals(&room, 0)
        });
        reads.store(0, Ordering::SeqCst);

        let t_age = t0 + Duration::from_millis(500);
        let rejected = engine
            .tickets
            .admit(&ask(10, 3, false), &*room, &*doc, t_age);
        assert!(
            matches!(rejected, Admitted::Full { .. }),
            "non-holding arrival behind same-band waiter must be rejected"
        );
        assert!(
            !engine.tickets.turned_for(l1, MODEL, FIRST),
            "unsummarized={unsummarized}: non-holding arrival must not trigger pass-2 bypass on l1"
        );
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        if let Some(before) = evals_before {
            assert_eq!(
                sizing_tests::summary_evals(&room, 0),
                before,
                "non-holding arrival must not drain dirty exact summary"
            );
        }

        let Admitted::Held { id: arrival, .. } =
            engine
                .tickets
                .admit(&ask(10, 4, true), &*room, &*doc, t_age)
        else {
            panic!("subsequent holding arrival must still use the unspent bypass");
        };
        assert!(engine.tickets.turned_for(l1, MODEL, FIRST));
        assert!(engine.tickets.give_up(l1, &*doc, t_age));
        assert!(engine.tickets.give_up(l2, &*doc, t_age));
        assert!(engine.tickets.give_up(arrival, &*doc, t_age));
        drop(partials);
    }
}

#[test]
fn starved_full_cap_dirty_exact_summary_resolves_ordinary_fit_during_cooldown() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use smg_worker::test_support::count_worker_reads;

    use crate::engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::{Admitted, Asked, Room, Rooms},
    };

    const WORKERS: usize = 2;
    let ids = [7_u32; 100];

    for order in ["first-fit", "best-fit"] {
        let reads = Arc::new(AtomicUsize::new(0));
        let workers: Arc<[Arc<dyn Worker>]> = (0..WORKERS)
            .map(|i| count_worker_reads(ready_worker(&url(i), MODEL), Arc::clone(&reads)))
            .collect();
        let members = PublishedList::new(workers);
        let exact_limits = json!({
            "single": [{
                "limit": 100,
                "metrics": [{ "name": "sent.tokens", "multiplier": 1.0 }],
                "reopen_at_percent": 100,
            }],
        });
        let queues = json!([{
            "priority": -100,
            "size": 2,
            "timeout_ms": 600_000,
            "starvation_threshold_ms": 500,
            "order": order,
        }]);
        let engine = hosted(&queued(
            holding(stock("round_robin"), 1, exact_limits, 2),
            queues,
        ));
        let place = |tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(70).expect("load worker to 70/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        let ask = |tokens: u32, seed: u64| Asked {
            admission: "batch",
            model: MODEL,
            band: -100,
            part: Part {
                tokens,
                ..Part::default()
            },
            pools: FIRST,
            seed,
            tenant: 0,
            ticket: None,
            wait_left: None,
            minted_under: 0,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_tokens: 0,
        };
        for _ in 0..WORKERS {
            assert!(room.book(Part::default(), FIRST, None));
        }
        let t0 = Instant::now();
        let Admitted::Held { id: l0, .. } = engine.tickets.admit(&ask(50, 1), &*room, &*doc, t0)
        else {
            panic!("must hold l0");
        };
        let Admitted::Held { id: l1, .. } =
            engine
                .tickets
                .admit(&ask(10, 2), &*room, &*doc, t0 + Duration::from_millis(1))
        else {
            panic!("must hold l1");
        };
        for _ in 0..WORKERS {
            room.unbook_quiet(Part::default(), FIRST);
        }
        assert!(!engine.tickets.turned_for(l0, MODEL, FIRST));
        assert!(!engine.tickets.turned_for(l1, MODEL, FIRST));
        let t_age = t0 + Duration::from_millis(500);

        let Admitted::Held { id: l2, .. } = engine.tickets.admit(&ask(50, 3), &*room, &*doc, t_age)
        else {
            panic!("{order}: l0 bypass must free a slot for l2");
        };
        assert_eq!(
            engine.tickets.turn_is_aged(l0),
            Some(true),
            "{order}: l0 consumed the interval bypass (cooldown active, 1 turn out)"
        );
        assert!(
            !engine.tickets.turned_for(l1, MODEL, FIRST),
            "{order}: l1 must still be waiting at head before the dirty-summary arrival"
        );

        for partial in &mut partials {
            partial.sent(Side::Single);
        }
        assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), WORKERS);

        let drained_under_lock = Arc::new(AtomicBool::new(false));
        let lock_flag = Arc::clone(&drained_under_lock);
        let _hook = sizing_tests::on_drain_dirty(move || {
            if engine.tickets.file_is_locked() {
                lock_flag.store(true, Ordering::SeqCst);
            }
        });
        reads.store(0, Ordering::SeqCst);

        let t_l1_age = t0 + Duration::from_millis(501);
        let admitted = engine.tickets.admit(&ask(10, 4), &*room, &*doc, t_l1_age);
        let Admitted::Held { id: arrival, .. } = admitted else {
            panic!(
                "{order}: dirty exact summary must resolve normally fitting 10-token aged head l1 during cooldown, got {admitted:?}"
            );
        };
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        assert!(
            !drained_under_lock.load(Ordering::SeqCst),
            "{order}: off-lock exact summary refresh must not hold Tickets::file"
        );
        assert_eq!(
            engine.tickets.turn_is_aged(l1),
            Some(false),
            "{order}: l1 fits normally and must book TurnBooking::Room, not a second bypass"
        );
        assert!(!engine.tickets.turned_for(l2, MODEL, FIRST));

        let evals_clean = sizing_tests::summary_evals(&room, 0);
        let shed = engine.tickets.admit(&ask(10, 5), &*room, &*doc, t_l1_age);
        assert!(
            matches!(shed, Admitted::Full { .. }),
            "{order}: both workers now have turns out so full queue must shed, got {shed:?}"
        );
        assert_eq!(
            sizing_tests::summary_evals(&room, 0),
            evals_clean,
            "{order}: cleaned summary stays O(1) without draining again"
        );

        assert!(engine.tickets.give_up(l0, &*doc, t_l1_age));
        assert!(engine.tickets.give_up(l1, &*doc, t_l1_age));
        assert!(engine.tickets.give_up(l2, &*doc, t_l1_age));
        assert!(engine.tickets.give_up(arrival, &*doc, t_l1_age));
        drop(partials);
    }
}

#[test]
fn starved_full_cap_dirty_exact_summary_saves_bypass_when_head_fits_and_unbooks_on_race() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::engine::{
        framework::admission::{sizing::tests as sizing_tests, Part},
        in_process::tickets::{Admitted, Asked, Room, Rooms},
    };

    const WORKERS: usize = 2;
    let ids = [7_u32; 100];
    let exact_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens", "multiplier": 1.0 }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([{
        "priority": -100,
        "size": 2,
        "timeout_ms": 600_000,
        "starvation_threshold_ms": 500,
        "order": "first-fit",
    }]);
    let make_engine = || {
        let spec = queued(
            holding(stock("round_robin"), 1, exact_limits.clone(), 2),
            queues.clone(),
        );
        let engine = hosted(&spec);
        let workers: Arc<[Arc<dyn Worker>]> =
            (0..WORKERS).map(|i| ready_worker(&url(i), MODEL)).collect();
        let members = PublishedList::new(workers);
        (engine, members)
    };
    let ask = |tokens: u32, seed: u64| Asked {
        admission: "batch",
        model: MODEL,
        band: -100,
        part: Part {
            tokens,
            ..Part::default()
        },
        pools: FIRST,
        seed,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: 0,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    };

    {
        let (engine, members) = make_engine();
        let place = |tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(70).expect("load worker to 70/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        for _ in 0..WORKERS {
            assert!(room.book(Part::default(), FIRST, None));
        }
        let t0 = Instant::now();
        let Admitted::Held { id: l1, .. } = engine.tickets.admit(&ask(10, 1), &*room, &*doc, t0)
        else {
            panic!("must hold l1");
        };
        let Admitted::Held { id: l2, .. } = engine.tickets.admit(&ask(50, 2), &*room, &*doc, t0)
        else {
            panic!("must hold l2");
        };
        for _ in 0..WORKERS {
            room.unbook_quiet(Part::default(), FIRST);
        }
        for partial in &mut partials {
            partial.sent(Side::Single);
        }
        assert!(!engine.tickets.turned_for(l1, MODEL, FIRST));
        assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), WORKERS);

        let t_age = t0 + Duration::from_millis(500);
        let Admitted::Held { id: a1, .. } = engine.tickets.admit(&ask(10, 3), &*room, &*doc, t_age)
        else {
            panic!("l1 fitting normally must admit a1");
        };
        assert_eq!(
            engine.tickets.turn_is_aged(l1),
            Some(false),
            "10-token head fits normally and must not spend the interval bypass"
        );
        let Admitted::Held { id: a2, .. } = engine.tickets.admit(&ask(10, 4), &*room, &*doc, t_age)
        else {
            panic!("unspent interval bypass must still promote 50-token aged head l2 for a2");
        };
        assert_eq!(engine.tickets.turn_is_aged(l2), Some(true));
        assert!(engine.tickets.give_up(l1, &*doc, t_age));
        assert!(engine.tickets.give_up(l2, &*doc, t_age));
        assert!(engine.tickets.give_up(a1, &*doc, t_age));
        assert!(engine.tickets.give_up(a2, &*doc, t_age));
        drop(partials);
    }

    {
        let (engine, members) = make_engine();
        let place = |tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(70).expect("load worker to 70/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        for _ in 0..WORKERS {
            assert!(room.book(Part::default(), FIRST, None));
        }
        let t0 = Instant::now();
        let Admitted::Held { id: r1, .. } = engine.tickets.admit(&ask(10, 5), &*room, &*doc, t0)
        else {
            panic!("must hold r1");
        };
        let Admitted::Held { id: r2, .. } =
            engine
                .tickets
                .admit(&ask(50, 6), &*room, &*doc, t0 + Duration::from_millis(1))
        else {
            panic!("must hold r2");
        };
        for _ in 0..WORKERS {
            room.unbook_quiet(Part::default(), FIRST);
        }
        for partial in &mut partials {
            partial.sent(Side::Single);
        }
        assert!(!engine.tickets.turned_for(r1, MODEL, FIRST));
        assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), WORKERS);

        let fired = Arc::new(AtomicBool::new(false));
        let fired_hook = Arc::clone(&fired);
        let t_race = t0 + Duration::from_millis(500);
        let _hook = sizing_tests::on_drain_dirty(move || {
            if !fired_hook.swap(true, Ordering::SeqCst) {
                assert!(
                    !engine.tickets.file_is_locked(),
                    "Tickets::file must be unlocked during off-lock exact drain"
                );
                let hook_doc = engine.in_force();
                assert!(engine.tickets.give_up(r1, &*hook_doc, t_race));
            }
        });
        let Admitted::Held { id: r3, .. } =
            engine.tickets.admit(&ask(10, 7), &*room, &*doc, t_race)
        else {
            panic!("r1 cancelled while unlocked must still admit r3");
        };
        assert!(
            fired.load(Ordering::SeqCst),
            "off-lock drain hook must fire"
        );
        drop(_hook);
        let p = Part {
            tokens: 10,
            ..Part::default()
        };
        assert!(
            room.book(p, FIRST, Some(-100)) && room.book(p, FIRST, Some(-100)),
            "unused off-lock booking must be released so both workers remain bookable"
        );
        room.unbook(p, FIRST);
        room.unbook(p, FIRST);
        assert!(engine.tickets.give_up(r2, &*doc, t_race));
        assert!(engine.tickets.give_up(r3, &*doc, t_race));
        drop(partials);
    }

    {
        let (engine, members) = make_engine();
        let place = |tokens: usize| {
            engine.place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            })
        };
        let mut partials: Vec<_> = (0..WORKERS)
            .map(|_| place(70).expect("load worker to 70/100"))
            .collect();
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("room");
        for _ in 0..WORKERS {
            assert!(room.book(Part::default(), FIRST, None));
        }
        let t0 = Instant::now();
        let Admitted::Held { id: s1, .. } = engine.tickets.admit(&ask(10, 8), &*room, &*doc, t0)
        else {
            panic!("must hold s1");
        };
        let Admitted::Held { id: s2, .. } = engine.tickets.admit(&ask(10, 9), &*room, &*doc, t0)
        else {
            panic!("must hold s2");
        };
        for _ in 0..WORKERS {
            room.unbook_quiet(Part::default(), FIRST);
        }
        for partial in &mut partials {
            partial.sent(Side::Single);
        }
        assert!(!engine.tickets.turned_for(s1, MODEL, FIRST));
        assert_eq!(sizing_tests::dirty_slots(&room, 0).len(), WORKERS);

        let next_spec = queued(holding(stock("round_robin"), 2, exact_limits, 2), queues);
        let reloaded = Arc::new(AtomicBool::new(false));
        let reloaded_hook = Arc::clone(&reloaded);
        let t_reload = t0 + Duration::from_millis(500);
        let _hook = sizing_tests::on_drain_dirty(move || {
            if !reloaded_hook.swap(true, Ordering::SeqCst) {
                engine
                    .apply(validated(&next_spec))
                    .expect("reload generation 2");
            }
        });
        let res = engine.tickets.admit(&ask(10, 10), &*room, &*doc, t_reload);
        assert!(
            matches!(res, Admitted::Passed { booked: None }),
            "concurrent spec reload while unlocked must answer Passed(None), got {res:?}"
        );
        assert!(reloaded.load(Ordering::SeqCst));
        drop(_hook);
        let p = Part {
            tokens: 10,
            ..Part::default()
        };
        assert!(
            room.book(p, FIRST, Some(-100)) && room.book(p, FIRST, Some(-100)),
            "stale-room off-lock booking must be unbooked cleanly on reload race"
        );
        room.unbook(p, FIRST);
        room.unbook(p, FIRST);
        let new_doc = engine.in_force();
        assert!(engine.tickets.give_up(s1, &*new_doc, t_reload));
        assert!(engine.tickets.give_up(s2, &*new_doc, t_reload));
        drop(partials);
    }
}
