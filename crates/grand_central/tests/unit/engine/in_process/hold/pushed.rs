//! The cases of a load limit that reads a reported value across a pushed
//! spec, fed by the engine's own task.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
    time::Duration,
};

use smg_worker::{
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    worker::WorkerLoadResponse,
};
use tokio::{task::yield_now, time::advance};

use super::*;
use crate::{
    engine::{
        in_process::task::tests::{monitor, spawned},
        RequestHold,
    },
    tracking::Placement,
};

/// One report a worker of the list, sampled now: the worker at each place
/// states that many running requests.
fn stating(runs: &[i32]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let report = |&runs: &i32| {
        let mut report = WorkerLoadResponse {
            sampled_at,
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].num_running_reqs = runs;
        report
    };
    let stated = runs.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

/// The cases' load limit: what each worker reports as running, and what
/// this host sent it since. `limit` requests a worker.
fn running_and_sent_of(limit: u32) -> Value {
    let metrics = json!([{ "name": "sent.requests" }, { "name": "load.running" }]);
    json!({ "single": [{ "limit": limit, "metrics": metrics }] })
}

/// The cases' load limit: what each worker reports as running, and what
/// this host sent it since. Two requests a worker.
fn running_and_sent() -> Value {
    running_and_sent_of(2)
}

/// `document` whose reports stay fresh for a minute.
fn fresh(mut document: PolicySpec) -> PolicySpec {
    document.view.max_report_age_ms = Some(60_000);
    document
}

fn holding_limit(number: u64, limit: u32) -> PolicySpec {
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
    fresh(queued(
        holding(stock("round_robin"), number, running_and_sent_of(limit), 8),
        queues,
    ))
}

async fn settle() {
    for _ in 0..8 {
        yield_now().await;
    }
}

/// Drives one request through `RequestHold` until it places, as a gateway route does.
async fn place_with_hold(
    engine: &'static InProcess,
    lists: Arc<Mutex<Arc<PublishedList>>>,
    placed: Arc<AtomicUsize>,
) -> Placement<'static> {
    let mut hold = RequestHold::default();
    loop {
        let attempt = {
            let members = Arc::clone(&lists.lock().expect("list lock"));
            let req = request(-100, 0, hold.stated(), WorkerLists::Single(members.lent()));
            engine.place(&req).map(Placement::kept)
        };
        match attempt {
            Ok(placement) => {
                placed.fetch_add(1, Ordering::SeqCst);
                return placement;
            }
            Err(miss) => RequestHold::keep(Some(&hold), engine, &miss),
        }
        let turn = hold.turn().expect("held on ticket");
        hold = turn.await.expect("ticket did not time out or close");
    }
}
/// A request right behind a pushed spec is judged on the last report. Live worker lists
/// carry over at apply and are staffed immediately on the latest snapshot and prior sends,
/// with no report and no upkeep between the push and the request.
#[tokio::test(start_paused = true)]
async fn a_request_right_behind_a_pushed_spec_is_judged_on_the_last_report() {
    // Two workers of two requests each: the load limit's ceiling is four.
    let document = |number| fresh(holding(stock("round_robin"), number, running_and_sent(), 8));
    let engine = hosted(&document(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // The last report before the push: one request runs, on the first worker.
    let (feed, channel) = monitor(&stating(&[1, 0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let mut before = place().expect("room beside the one that runs");
    before.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 0), "the report's one and a send");

    engine
        .apply(validated(&document(2)))
        .expect("a number above the standing");
    assert_eq!(
        held(engine),
        (vec![2.0], 0),
        "live worker list is inherited and staffed at apply"
    );
    let mut behind = place().expect("judged on the report from before the push");
    behind.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![3.0], 0),
        "the report's one, the send from before the push and this one"
    );
    // The ceiling is that report's workers': one more fits, and the next waits.
    let last = place().expect("the fourth part");
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the load limit is full: {waits:?}"
    );
    drop((before, behind, last, feed));
    task.abort();
}

/// Behind a spec that read no load report the same holds. The task kept
/// the newest snapshot of the host's channel under that spec too, though
/// no decision of it read one. So a request right behind the push that
/// turns a load limit on finds the report published before the push, with
/// no upkeep between the two. The load limit reads the report's figure
/// beside the request's own send, and hands out the room that report
/// leaves.
#[tokio::test(start_paused = true)]
async fn behind_a_spec_that_read_no_report_a_request_is_judged_on_the_last_report() {
    let mut plain = stock("round_robin");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // The last report before the push: one request runs, on the first worker.
    let (feed, channel) = monitor(&stating(&[1, 0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };

    // Two workers of two requests each: the load limit's ceiling is four.
    let later = fresh(holding(stock("round_robin"), 2, running_and_sent(), 8));
    engine
        .apply(validated(&later))
        .expect("a number above the standing");
    let mut behind = place().expect("judged on the report from before the push");
    behind.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![2.0], 0),
        "the report's one and this send"
    );
    // The ceiling is that report's workers': two more fit, and the next waits.
    let more = [place(), place()].map(|placed| placed.expect("a part the report leaves"));
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the load limit is full: {waits:?}"
    );
    drop((behind, more, feed));
    task.abort();
}

/// Lowering a load limit in a pushed spec releases no held request past the new limit.
#[tokio::test(start_paused = true)]
async fn a_lowered_load_limit_in_a_pushed_spec_releases_no_held_request() {
    let engine = hosted(&holding_limit(1, 2));
    let list = pool(1);
    let lists = Arc::new(Mutex::new(Arc::new(PublishedList::new(Arc::clone(&list)))));
    let (feed, channel) = monitor(&stating(&[0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    {
        let members = Arc::clone(&lists.lock().expect("list lock"));
        let prime = request(-100, 0, None, WorkerLists::Single(members.lent()));
        drop(engine.place(&prime).expect("prime places"));
    }

    feed.publish(&stating(&[2]));
    settle().await;

    let placed = Arc::new(AtomicUsize::new(0));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and joins or aborts it"
    )]
    let first = tokio::spawn(place_with_hold(
        engine,
        Arc::clone(&lists),
        Arc::clone(&placed),
    ));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and joins or aborts it"
    )]
    let second = tokio::spawn(place_with_hold(
        engine,
        Arc::clone(&lists),
        Arc::clone(&placed),
    ));
    settle().await;
    assert_eq!(placed.load(Ordering::SeqCst), 0);
    assert_eq!(counted(engine, AdmissionResult::Held), 2);

    // Lower the limit from 2 to 1 while 2 requests are running.
    engine
        .apply(validated(&holding_limit(2, 1)))
        .expect("a number above the standing");
    for _ in 0..2 {
        advance(Duration::from_secs(1)).await;
        settle().await;
    }
    assert_eq!(
        placed.load(Ordering::SeqCst),
        0,
        "lowering the limit must not release a held request"
    );
    assert_eq!(
        counted(engine, AdmissionResult::Held),
        2,
        "keeping waiting tickets across reload must not double-count"
    );

    // Dropping load from 2 to 1 still meets the new limit of 1.
    feed.publish(&stating(&[1]));
    advance(Duration::from_secs(1)).await;
    settle().await;
    assert_eq!(
        placed.load(Ordering::SeqCst),
        0,
        "load 1 still meets lowered limit 1"
    );

    // Dropping load to 0 opens one place under limit 1.
    feed.publish(&stating(&[0]));
    settle().await;
    let one = first.await.expect("first places at load 0");
    settle().await;
    assert_eq!(placed.load(Ordering::SeqCst), 1);
    assert!(
        !second.is_finished(),
        "second waits while first holds the one place"
    );

    drop(one);
    settle().await;
    let two = second.await.expect("second places after first ends");
    drop((two, feed));
    task.abort();
}

/// Raising a load limit in a pushed spec releases held requests only up to the new limit.
#[tokio::test(start_paused = true)]
async fn a_raised_load_limit_in_a_pushed_spec_releases_only_up_to_the_new_limit() {
    let engine = hosted(&holding_limit(1, 2));
    let list = pool(1);
    let lists = Arc::new(Mutex::new(Arc::new(PublishedList::new(Arc::clone(&list)))));
    let (feed, channel) = monitor(&stating(&[0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    {
        let members = Arc::clone(&lists.lock().expect("list lock"));
        let prime = request(-100, 0, None, WorkerLists::Single(members.lent()));
        drop(engine.place(&prime).expect("prime places"));
    }

    feed.publish(&stating(&[2]));
    settle().await;

    let placed = Arc::new(AtomicUsize::new(0));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and joins or aborts it"
    )]
    let first = tokio::spawn(place_with_hold(
        engine,
        Arc::clone(&lists),
        Arc::clone(&placed),
    ));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and joins or aborts it"
    )]
    let second = tokio::spawn(place_with_hold(
        engine,
        Arc::clone(&lists),
        Arc::clone(&placed),
    ));
    settle().await;
    assert_eq!(placed.load(Ordering::SeqCst), 0);

    // Raise the limit from 2 to 3: one place opens immediately at apply, without waiting for sweep.
    engine
        .apply(validated(&holding_limit(2, 3)))
        .expect("a number above the standing");
    settle().await;
    let one = first.await.expect("first takes the one opened place");
    settle().await;
    assert_eq!(
        placed.load(Ordering::SeqCst),
        1,
        "only one held request fits under limit 3 with 2 running"
    );
    assert!(!second.is_finished(), "second stays held at limit 3");

    drop(one);
    settle().await;
    let two = second.await.expect("second places after first ends");
    drop((two, feed));
    task.abort();
}

/// Staffing an empty replacement worker list wakes waiting tickets unbooked so they shed.
#[tokio::test]
async fn staffing_an_empty_replacement_list_wakes_waiting_tickets_to_shed() {
    use crate::engine::{decision::ShedReason, Unplaced};

    let engine = hosted(&holding_limit(1, 1));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    engine.reported(&snapshot_at(&[1], t0), t0);

    let first = {
        let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        let Err(Unplaced::Held(ticket)) = engine.place(&req).map(|_| ()) else {
            panic!("first request must be held at limit 1 with 1 running");
        };
        ticket
    };
    let second = {
        let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        let Err(Unplaced::Held(ticket)) = engine.place(&req).map(|_| ()) else {
            panic!("second request must be held");
        };
        ticket
    };

    drop(members);
    let empty = PublishedList::new(pool(0));
    engine.sweep(t0 + Duration::from_secs(1));
    assert_eq!(engine.turn(first).await, Turn::Now);

    let req1 = request(-100, 0, Some(first), WorkerLists::Single(empty.lent()));
    assert!(matches!(
        engine.place(&req1).map(|_| ()),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    assert_eq!(
        engine.turn(second).await,
        Turn::Now,
        "staffing an empty list must wake the remaining waiting ticket"
    );
    let req2 = request(-100, 0, Some(second), WorkerLists::Single(empty.lent()));
    assert!(matches!(
        engine.place(&req2).map(|_| ()),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
}

/// A waiting ticket that turns aged during a sweep before the admission file lock must pick
/// reserved headroom on both regular and sized single roads rather than shedding.
#[test]
fn a_waiting_ticket_swept_aged_at_the_file_takes_reserved_headroom() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{decision::Decision, in_process::tickets::tests::at_the_file};

    let snapshot = |runs: &[i32], at: Instant| {
        let mut map = HashMap::new();
        for (i, &r) in runs.iter().enumerate() {
            let mut report = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = r;
            map.insert(url(i), report);
        }
        LoadSnapshot::from_loads_for_test(map.into_iter().collect())
    };

    let spec_for = |sized: bool| {
        let load_limits = if sized {
            json!({
                "single": [{
                    "limit": 200,
                    "metrics": [
                        { "name": "load.running", "multiplier": 100.0 },
                        { "name": "sent.uncached_tokens" }
                    ]
                }]
            })
        } else {
            json!({
                "single": [{
                    "limit": 2,
                    "metrics": [
                        { "name": "load.running" },
                        { "name": "sent.requests" }
                    ]
                }]
            })
        };
        let queues = json!([
            { "priority": -100, "size": 4, "timeout_ms": 60_000, "starvation_threshold_ms": 50 },
            { "priority": -1, "size": 4, "timeout_ms": 60_000, "reserved_share": 0.75 },
        ]);
        let mut doc = fresh(queued(
            holding(stock("round_robin"), 1, load_limits, 4),
            queues,
        ));
        doc.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;
        doc
    };

    for sized in [false, true] {
        let engine = hosted(&spec_for(sized));
        let members = PublishedList::new(pool(1));
        let t0 = Instant::now();
        let loads = snapshot(&[1], t0);
        engine.reported(&loads, t0);

        let ask = |ticket: Option<u64>, at: Instant| {
            let mut asks = Asks::of(stated(), Some(&members));
            asks.request.facts.priority = -100;
            asks.request.facts.prompt_tokens = 10;
            asks.loads = Some(Arc::clone(&loads));
            let asker = Asker {
                ticket,
                wait_left: None,
                minted_under: LeaseId::OWN,
                holds: true,
                gateway: GatewayId::LOCAL,
                body_tokens: 0,
            };
            let doc = engine.in_force();
            let own = engine.under(&doc).for_ticket(ticket, GatewayId::LOCAL);
            own.decide_without_lease_beside(&asks, Some(&asker), at, None)
                .expect("decision succeeds")
                .0
        };

        let Decision::Queue(queued) = ask(None, t0) else {
            panic!("sized={sized}: band -100 must be held at load 1");
        };
        let id = queued.ticket;
        let t49 = t0 + Duration::from_millis(49);
        let t51 = t0 + Duration::from_millis(51);

        let swept = Arc::new(AtomicBool::new(false));
        let swept_cb = Arc::clone(&swept);
        at_the_file(move || {
            swept_cb.store(true, Ordering::SeqCst);
            engine.sweep(t51);
        });
        let decision = ask(Some(id), t49);
        assert!(swept.load(Ordering::SeqCst));
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: waiting ticket swept aged before file lock must pick reserved headroom, got {decision:?}"
        );
    }
}

/// A local cancellation racing a policy push must retry under the new spec instead of
/// stranding the departed ticket in order.
#[test]
fn a_local_give_up_racing_a_policy_push_removes_the_ticket_under_the_new_spec() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        engine::{in_process::tickets::tests::at_the_file, Unplaced},
        tracking::ReleaseReason,
    };

    let snapshot = |runs: &[i32], at: Instant| {
        let mut map = HashMap::new();
        for (i, &r) in runs.iter().enumerate() {
            let mut report = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = r;
            map.insert(url(i), report);
        }
        LoadSnapshot::from_loads_for_test(map.into_iter().collect())
    };

    let engine = hosted(&holding_limit(1, 1));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    engine.reported(&snapshot(&[1], t0), t0);

    let first_req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(canceled)) = engine.place(&first_req).map(|_| ()) else {
        panic!("first request must be held at limit 1 with 1 running");
    };

    at_the_file(move || {
        engine
            .apply(validated(&holding_limit(2, 1)))
            .expect("gen 2 applies");
    });
    engine.give_up(canceled, ReleaseReason::ClientGone);

    assert!(
        engine.tickets.waiter(canceled.id).is_none(),
        "canceled ticket must be removed under the new spec"
    );
    let t1 = t0 + Duration::from_secs(1);
    engine.reported(&snapshot(&[0], t1), t1);
    let second_req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let placed = engine.place(&second_req).map(|_| ());
    assert!(
        placed.is_ok(),
        "live request must place immediately rather than losing the slot to a canceled ticket: {placed:?}"
    );
}

/// Closing admission between `for_ticket` and `admit` preserves the pre-close aged reservation.
#[test]
fn closing_admission_after_for_ticket_preserves_an_aged_turns_reserved_headroom() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{decision::Decision, in_process::tickets::tests::at_the_file};

    let snapshot = |runs: &[i32], at: Instant| {
        let mut map = HashMap::new();
        for (i, &r) in runs.iter().enumerate() {
            let mut report = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = r;
            map.insert(url(i), report);
        }
        LoadSnapshot::from_loads_for_test(map.into_iter().collect())
    };

    let spec_for = |sized: bool| {
        let load_limits = if sized {
            json!({
                "single": [{
                    "limit": 200,
                    "metrics": [
                        { "name": "load.running", "multiplier": 100.0 },
                        { "name": "sent.uncached_tokens" }
                    ]
                }]
            })
        } else {
            json!({
                "single": [{
                    "limit": 2,
                    "metrics": [
                        { "name": "load.running" },
                        { "name": "sent.requests" }
                    ]
                }]
            })
        };
        let queues = json!([
            { "priority": -100, "size": 4, "timeout_ms": 60_000, "starvation_threshold_ms": 50 },
            { "priority": -1, "size": 4, "timeout_ms": 60_000, "reserved_share": 0.75 },
        ]);
        let mut doc = fresh(queued(
            holding(stock("round_robin"), 1, load_limits, 4),
            queues,
        ));
        doc.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;
        doc
    };

    for sized in [false, true] {
        let engine = hosted(&spec_for(sized));
        let members = PublishedList::new(pool(1));
        let t0 = Instant::now();
        let loads = snapshot(&[1], t0);
        engine.reported(&loads, t0);

        let ask = |ticket: Option<u64>, at: Instant| {
            let mut asks = Asks::of(stated(), Some(&members));
            asks.request.facts.priority = -100;
            asks.request.facts.prompt_tokens = 10;
            asks.loads = Some(Arc::clone(&loads));
            let asker = Asker {
                ticket,
                wait_left: None,
                minted_under: LeaseId::OWN,
                holds: true,
                gateway: GatewayId::LOCAL,
                body_tokens: 0,
            };
            let doc = engine.in_force();
            let own = engine.under(&doc).for_ticket(ticket, GatewayId::LOCAL);
            own.decide_without_lease_beside(&asks, Some(&asker), at, None)
                .expect("decision succeeds")
                .0
        };

        let Decision::Queue(queued) = ask(None, t0) else {
            panic!("sized={sized}: band -100 must be held at load 1");
        };
        let id = queued.ticket;

        let t51 = t0 + Duration::from_millis(51);
        engine.sweep(t51);

        at_the_file(move || {
            let doc = engine.in_force();
            engine.tickets.close(&*doc, t51);
        });
        let decision = ask(Some(id), t51);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: aged turn must keep pre-close reserved headroom across close, got {decision:?}"
        );
    }
}

/// A sized single retry inspects its returning ticket ahead of holder filtering and verdicts
/// so a late aged turn runs one decision pass instead of repeating candidate scans.
#[test]
fn a_sized_single_with_late_aged_turn_runs_one_decision_pass() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{
        decision::Decision,
        in_process::{single::tests::lending, tickets::tests::at_the_file},
    };

    let snapshot = |runs: &[i32], at: Instant| {
        let mut map = HashMap::new();
        for (i, &r) in runs.iter().enumerate() {
            let mut report = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = r;
            map.insert(url(i), report);
        }
        LoadSnapshot::from_loads_for_test(map.into_iter().collect())
    };

    let load_limits = json!({
        "single": [{
            "limit": 200,
            "metrics": [
                { "name": "load.running", "multiplier": 100.0 },
                { "name": "sent.uncached_tokens" }
            ]
        }]
    });
    let queues = json!([
        { "priority": -100, "size": 4, "timeout_ms": 60_000, "starvation_threshold_ms": 50 },
        { "priority": -1, "size": 4, "timeout_ms": 60_000, "reserved_share": 0.75 },
    ]);
    let mut doc = fresh(queued(
        holding(stock("cache_aware"), 1, load_limits, 4),
        queues,
    ));
    doc.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let (engine, _tree) = lending(validated(&doc));
    let engine: &'static InProcess = Box::leak(Box::new(engine));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    let loads = snapshot(&[1], t0);
    engine.reported(&loads, t0);

    let tokens = [1_u32; 64];
    let places = [0_u32];
    let make_asks = || {
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        asks.request.facts.prompt_tokens = 10;
        asks.request.constraints.places = Some(&places);
        asks.key = Some(&tokens);
        asks.loads = Some(Arc::clone(&loads));
        asks
    };
    let asker_of = |ticket: Option<u64>| Asker {
        ticket,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        body_tokens: 0,
    };

    let first = make_asks();
    let doc = engine.in_force();
    let Decision::Queue(queued) = engine
        .under(&doc)
        .for_ticket(None, GatewayId::LOCAL)
        .decide_without_lease_beside(&first, Some(&asker_of(None)), t0, None)
        .expect("decision succeeds")
        .0
    else {
        panic!("band -100 must be held at load 1");
    };
    let id = queued.ticket;

    let t49 = t0 + Duration::from_millis(49);
    let t51 = t0 + Duration::from_millis(51);
    at_the_file(move || {
        engine.sweep(t51);
    });

    let retry = make_asks();
    let doc = engine.in_force();
    let decision = engine
        .under(&doc)
        .for_ticket(Some(id), GatewayId::LOCAL)
        .decide_without_lease_beside(&retry, Some(&asker_of(Some(id))), t49, None)
        .expect("decision succeeds")
        .0;
    assert!(
        matches!(decision, Decision::Pick(_)),
        "sized ticket swept aged at the file must pick reserved headroom, got {decision:?}"
    );
    assert_eq!(
        retry.keyed.get(),
        1,
        "sized single with late aged turn must run one decision pass, not repeat candidate work"
    );
}

/// A sized single retry swept aged ahead of holder filtering preserves its placement-map head
/// so `sent.uncached_tokens` credits the cached prefix in one decision pass.
#[test]
fn a_sized_single_with_late_aged_turn_credits_its_placement_map_head() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{
        decision::{Decision, Overlap},
        framework::admission::{booked::Key, Part, FIRST},
        in_process::{
            single::tests::{hashed_document, lending_map_of},
            tickets::tests::at_the_file,
        },
    };

    const PROMPT: u32 = 4_096;
    const HEAD: u32 = 256;
    const EXPECTED_UNCACHED: u32 = PROMPT - HEAD;

    let snapshot = |runs: &[i32], at: Instant| {
        let mut map = HashMap::new();
        for (i, &r) in runs.iter().enumerate() {
            let mut report = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = r;
            map.insert(url(i), report);
        }
        LoadSnapshot::from_loads_for_test(map.into_iter().collect())
    };

    let load_limits = json!({
        "single": [{
            "limit": 10_000,
            "metrics": [
                { "name": "load.running", "multiplier": 5_000.0 },
                { "name": "sent.uncached_tokens" }
            ]
        }]
    });
    let queues = json!([
        { "priority": -100, "size": 4, "timeout_ms": 60_000, "starvation_threshold_ms": 50 },
        { "priority": -1, "size": 4, "timeout_ms": 60_000, "reserved_share": 0.75 },
    ]);
    let mut doc = fresh(queued(
        holding(hashed_document(None), 1, load_limits, 4),
        queues,
    ));
    doc.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;

    let (engine, map) = lending_map_of(validated(&doc));
    let engine: &'static InProcess = Box::leak(Box::new(engine));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(1);
    let loads_idle = snapshot(&[0], t0);
    let loads_busy = snapshot(&[1], t1);
    let tokens: Vec<u32> = (0..PROMPT).collect();

    let ask = |priority: i32,
               ticket: Option<u64>,
               loads: &Arc<LoadSnapshot>,
               at: Instant|
     -> (Decision, u32) {
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = priority;
        asks.request.facts.prompt_tokens = PROMPT;
        asks.key = Some(&tokens);
        asks.loads = Some(Arc::clone(loads));
        let asker = Asker {
            ticket,
            wait_left: None,
            minted_under: LeaseId::OWN,
            holds: true,
            gateway: GatewayId::LOCAL,
            body_tokens: 0,
        };
        let doc = engine.in_force();
        let own = engine.under(&doc).for_ticket(ticket, GatewayId::LOCAL);
        let decision = own
            .decide_without_lease_beside(&asks, Some(&asker), at, None)
            .expect("decision succeeds")
            .0;
        (decision, asks.keyed.get())
    };

    engine.reported(&loads_idle, t0);
    let (warmup, _) = ask(0, None, &loads_idle, t0);
    assert!(matches!(warmup, Decision::Pick(_)));
    assert!(!map.is_empty());

    engine.reported(&loads_busy, t1);
    let (Decision::Queue(queued), _) = ask(-100, None, &loads_busy, t1) else {
        panic!("band -100 must be held at load 1");
    };
    let id = queued.ticket;

    let t49 = t1 + Duration::from_millis(49);
    let t51 = t1 + Duration::from_millis(51);
    at_the_file(move || {
        engine.sweep(t51);
    });

    let (decision, passes) = ask(-100, Some(id), &loads_busy, t49);
    assert_eq!(passes, 1, "sized single retry must run one decision pass");
    let Decision::Pick(pick) = decision else {
        panic!("sized ticket swept aged at the file must pick reserved headroom, got {decision:?}");
    };
    let overlap = pick.overlap();
    assert_eq!(
        overlap,
        Overlap::in_map(HEAD, PROMPT),
        "holder filtering must run at the reserved level so the 256-token head survives"
    );

    let target = pick.targets.first().expect("pick names worker 0");
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admission active");
    let part = Part {
        tokens: PROMPT,
        uncached: 0,
    };
    let held_tokens = overlap.share().held_of(PROMPT);
    assert!(admitted.sent_booked(
        (doc.spec.generation(), Key::Seed(pick.trace.seed)),
        FIRST,
        (target.id, target.dp_rank),
        (part, Some(held_tokens)),
    ));
    let (loads_after, _) = stood(engine);
    assert_eq!(
        loads_after[0],
        vec![5_000.0 + f64::from(EXPECTED_UNCACHED)],
        "sent.uncached_tokens must count 3,840 uncached tokens (4,096 - 256 head)"
    );
}

/// Because `prepare_ticket` leaves granted turns on file until the admission step, a row-wise
/// filter panic during full KV sample testing (`overlap.rs:name_kept`, ahead of `SteppedBy`)
/// preserves the ticket and its paid status across unwind without extra unwind bookkeeping,
/// and unretried tickets still expire at `DISPATCH_TTL`.
#[test]
fn a_panicking_filter_on_a_full_kv_sample_preserves_the_tickets_paid_status() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use kv_index::{ChainBlockMap, ChainIndex, ContentHash, StoredBlock};
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        document::{
            spec::{BestParams, FilterSpec, PickStage},
            AppliedSpec,
        },
        engine::{
            decision::Decision,
            framework::Filter,
            in_process::{overlap, single::tests::hashed_document, HashSeeds, InProcess},
            view::{Candidate, Constraints, RequestFacts},
        },
        stages::StageRegistry,
        store::GatewayId,
        tracking::lease::DISPATCH_TTL,
    };

    #[derive(Debug)]
    struct PanicOnce(Arc<AtomicBool>);

    impl Filter for PanicOnce {
        fn name(&self) -> &'static str {
            "panic_once"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            assert!(
                !self.0.swap(false, Ordering::SeqCst),
                "simulated row-wise filter panic on full KV sample"
            );
            true
        }

        fn row_wise(&self) -> bool {
            true
        }
    }

    struct Hands(Arc<ChainIndex>);

    impl overlap::CacheIndexes for Hands {
        fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
            Some(Arc::clone(&self.0) as Arc<dyn overlap::CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
    }

    let snapshot = |runs: &[i32], at: Instant| {
        let mut map = HashMap::new();
        for (i, &r) in runs.iter().enumerate() {
            let mut report = WorkerLoadResponse {
                sampled_at: Some(at),
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = r;
            map.insert(url(i), report);
        }
        LoadSnapshot::from_loads_for_test(map.into_iter().collect())
    };

    let armed = Arc::new(AtomicBool::new(false));
    let mut stages = StageRegistry::builtin().holding_requests();
    let armed_for_stage = Arc::clone(&armed);
    stages
        .filter("panic_once", move || {
            Box::new(PanicOnce(Arc::clone(&armed_for_stage)))
        })
        .expect("free filter name");

    let load_limits = json!({
        "single": [{
            "limit": 10_000,
            "metrics": [
                { "name": "load.running", "multiplier": 10_000.0 },
                { "name": "sent.uncached_tokens" }
            ]
        }]
    });
    let mut doc = holding(hashed_document(None), 1, load_limits, 4);
    let profile = doc
        .profiles
        .get_mut("cache_aware")
        .expect("cache_aware profile");
    profile.pick = PickStage::Best(BestParams { sample: 1 }).into();
    profile
        .filter
        .push(FilterSpec::Name("panic_once".to_owned()));
    doc.admissions
        .get_mut("batch")
        .expect("batch admission")
        .rate_limits = serde_json::from_value(json!([{
        "by": "admission",
        "requests_per_minute": 1,
        "mode": "enforce"
    }]))
    .expect("valid request rate limit");

    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("spec validates");
    assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 1);
    let engine = InProcess::new(spec);
    let list = pool(2);
    let index = Arc::new(ChainIndex::new());
    engine
        .affinity()
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));
    let tokens: Vec<u32> = (0..64).collect();
    let worker_num = index.intern_worker(list[0].url()).expect("worker number");
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let mut hash_facts = RequestFacts::default();
    hashes.write_to(&mut hash_facts);
    let blocks: Vec<StoredBlock> = hash_facts
        .block_hashes
        .iter()
        .map(|&h| StoredBlock {
            seq_hash: h.into(),
            content_hash: ContentHash(h),
        })
        .collect();
    index
        .apply_stored(worker_num, &blocks, None, &mut ChainBlockMap::new())
        .expect("stored blocks");

    let members = PublishedList::new(list);
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(1);
    let loads_busy = snapshot(&[1, 1], t0);
    let loads_idle = snapshot(&[0, 0], t1);
    let gw = GatewayId(7);
    let places = [0_u32, 1];

    let try_ask = |ticket: Option<u64>, loads: &Arc<LoadSnapshot>, at: Instant| {
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        asks.request.facts.prompt_tokens = 64;
        asks.request.constraints.places = Some(&places);
        hashes.write_to(&mut asks.request.facts);
        asks.key = Some(&tokens);
        asks.loads = Some(Arc::clone(loads));
        let asker = Asker {
            ticket,
            wait_left: None,
            minted_under: LeaseId::OWN,
            holds: true,
            gateway: gw,
            body_tokens: 0,
        };
        let in_force = engine.in_force();
        let own = engine.under(&in_force).for_ticket(ticket, gw);
        own.decide_without_lease_beside(&asks, Some(&asker), at, None)
            .map(|(decision, _)| decision)
    };
    let ask = |ticket: Option<u64>, loads: &Arc<LoadSnapshot>, at: Instant| -> Decision {
        try_ask(ticket, loads, at).expect("decision succeeds")
    };

    engine.reported(&loads_busy, t0);
    let Decision::Queue(queued) = ask(None, &loads_busy, t0) else {
        panic!("arrival must queue while workers are busy");
    };
    let id = queued.ticket;

    engine.reported(&loads_idle, t1);
    engine.sweep(t1);
    assert_eq!(stood(&engine).1, 1, "ticket must hold a granted turn");

    armed.store(true, Ordering::SeqCst);
    assert!(
        try_ask(Some(id), &loads_idle, t1).is_err(),
        "one-shot filter must fault the decision on full sample"
    );
    assert!(!armed.load(Ordering::SeqCst), "panic must have fired");
    assert_eq!(
        stood(&engine).1,
        1,
        "granted turn must remain on file when name_kept unwinds ahead of SteppedBy"
    );

    let retry = ask(Some(id), &loads_idle, t1 + Duration::from_millis(1));
    assert!(
        matches!(retry, Decision::Pick(_)),
        "retry after unwind must reuse original payment instead of shedding on exhausted budget, got {retry:?}"
    );

    let t_next = t1 + Duration::from_secs(61);
    let loads_busy2 = snapshot(&[1, 1], t_next);
    let loads_idle2 = snapshot(&[0, 0], t_next + Duration::from_millis(1));
    engine.reported(&loads_busy2, t_next);
    let Decision::Queue(queued2) = ask(None, &loads_busy2, t_next) else {
        panic!("second arrival after budget refill must queue while busy");
    };
    let id2 = queued2.ticket;
    let t_turn2 = t_next + Duration::from_millis(1);
    engine.reported(&loads_idle2, t_turn2);
    engine.sweep(t_turn2);
    armed.store(true, Ordering::SeqCst);
    assert!(try_ask(Some(id2), &loads_idle2, t_turn2).is_err());
    assert!(
        engine.tickets.own_for(id2, gw, "batch", MODEL, 1),
        "paid status must be preserved right after unwind"
    );
    engine.sweep(t_turn2 + DISPATCH_TTL);
    assert!(
        !engine.tickets.own_for(id2, gw, "batch", MODEL, 1),
        "preserved paid status must expire after DISPATCH_TTL"
    );
}

/// Builds a fresh load snapshot stating `runs[i]` running requests on worker `i`.
fn snapshot_at(runs: &[i32], at: Instant) -> Arc<LoadSnapshot> {
    let mut map = HashMap::new();
    for (i, &r) in runs.iter().enumerate() {
        let mut report = WorkerLoadResponse {
            sampled_at: Some(at),
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].num_running_reqs = r;
        map.insert(url(i), report);
    }
    LoadSnapshot::from_loads_for_test(map.into_iter().collect())
}

/// An admission with a `load.running` + `sent.requests` limit of 1 and an enforcing request budget.
fn holding_with_request_limit(generation: u64, requests_per_minute: u32) -> PolicySpec {
    let mut document = holding_limit(generation, 1);
    let limits = json!([
        { "by": "admission", "requests_per_minute": requests_per_minute, "mode": "enforce" },
    ]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

/// Reads the single active rate limit's (passed, refused) counts.
fn limit_judged(engine: &InProcess) -> (u64, u64) {
    let document = engine.in_force();
    let mut counts = (0, 0);
    document
        .spec
        .engine()
        .admitted()
        .expect("an admission is on")
        .limit_counts(|_, _, by| counts = (by.results[0], by.results[1]));
    counts
}

/// Builds a banded aging spec with 75% reserve on band -1 and `shed_when_all_vetoed`.
fn reserved_aging_spec(generation: u64, sized: bool) -> PolicySpec {
    let load_limits = if sized {
        json!({
            "single": [{
                "limit": 200,
                "metrics": [
                    { "name": "load.running", "multiplier": 100.0 },
                    { "name": "sent.uncached_tokens" }
                ]
            }]
        })
    } else {
        json!({
            "single": [{
                "limit": 2,
                "metrics": [
                    { "name": "load.running" },
                    { "name": "sent.requests" }
                ]
            }]
        })
    };
    let queues = json!([
        { "priority": -100, "size": 4, "timeout_ms": 60_000, "starvation_threshold_ms": 50 },
        { "priority": -1, "size": 4, "timeout_ms": 60_000, "reserved_share": 0.75 },
    ]);
    let mut doc = fresh(queued(
        holding(stock("round_robin"), generation, load_limits, 4),
        queues,
    ));
    doc.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    doc
}

/// Lowering a load limit keeps a waiting ticket's original deadline armed; it never wakes
/// early and times out as `Turn::Waited` at its deadline.
#[tokio::test(start_paused = true)]
async fn a_pushed_spec_keeps_held_ticket_deadline_armed_until_timeout() {
    let spec_with_timeout = |generation: u64, limit: u32| {
        let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 500 }]);
        fresh(queued(
            holding(
                stock("round_robin"),
                generation,
                running_and_sent_of(limit),
                8,
            ),
            queues,
        ))
    };
    let engine = hosted(&spec_with_timeout(1, 2));
    let members = PublishedList::new(pool(1));
    let (feed, channel) = monitor(&stating(&[2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    settle().await;

    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req).map(|_| ()) else {
        panic!("request must be held at load 2 under limit 2");
    };

    engine
        .apply(validated(&spec_with_timeout(2, 1)))
        .expect("apply gen 2");
    engine.sweep(tokio::time::Instant::now().into_std());

    let turn = engine.turn(ticket);
    tokio::pin!(turn);
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut turn)
            .await
            .is_err(),
        "ticket must stay waiting with its deadline armed across reload and sweep"
    );

    advance(Duration::from_millis(400)).await;
    assert!(
        matches!(turn.await, Turn::Waited { .. }),
        "ticket must expire at its original deadline"
    );
    drop(feed);
    task.abort();
}

/// Lowering a load limit under an exhausted enforcing request limit never wakes or recharges
/// the held ticket, and passes it once room opens.
#[tokio::test]
async fn a_pushed_spec_under_exhausted_request_limit_never_wakes_or_recharges() {
    let engine = hosted(&holding_with_request_limit(1, 1));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    engine.reported(&snapshot_at(&[1], t0), t0);
    let place = |ticket| {
        let req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&req)
    };

    let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
        panic!("request must be held at load limit 1 with 1 running");
    };
    assert_eq!(limit_judged(engine), (1, 0));

    engine
        .apply(validated(&holding_with_request_limit(2, 1)))
        .expect("apply gen 2");
    engine.sweep(t0);
    let waiter = engine.tickets.waiter(ticket.id).expect("ticket waiter");
    assert!(
        tokio::time::timeout(Duration::from_millis(5), waiter.ended())
            .await
            .is_err(),
        "held ticket must stay waiting at limit 1 with 1 running"
    );
    assert_eq!(limit_judged(engine), (1, 0));

    let t1 = t0 + Duration::from_secs(1);
    engine.reported(&snapshot_at(&[0], t1), t1);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(Some(ticket)).expect("request passes once load drops to 0");
    assert_eq!(limit_judged(engine), (1, 0));
    drop(placed);
}

/// Back-to-back spec reloads without an intervening request keep inheriting live worker lists.
#[tokio::test(start_paused = true)]
async fn back_to_back_pushed_specs_inherit_live_lists_without_intervening_requests() {
    let engine = hosted(&holding_limit(1, 2));
    let members = PublishedList::new(pool(1));
    let (feed, channel) = monitor(&stating(&[2]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    settle().await;

    let place = |ticket| {
        let req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&req)
    };
    let Err(Unplaced::Held(first)) = place(None).map(|_| ()) else {
        panic!("first request must be held");
    };
    let Err(Unplaced::Held(second)) = place(None).map(|_| ()) else {
        panic!("second request must be held");
    };

    engine
        .apply(validated(&holding_limit(2, 1)))
        .expect("apply gen 2");
    engine
        .apply(validated(&holding_limit(3, 1)))
        .expect("apply gen 3");
    advance(Duration::from_secs(1)).await;
    settle().await;
    let first_waiter = engine.tickets.waiter(first.id).expect("first waiter");
    assert!(
        tokio::time::timeout(Duration::from_millis(5), first_waiter.ended())
            .await
            .is_err(),
        "both tickets stay held across back-to-back lowered reloads"
    );

    // Raise to 3 with 2 running: first wakes immediately at apply, second stays held.
    engine
        .apply(validated(&holding_limit(4, 3)))
        .expect("apply gen 4");
    assert_eq!(engine.turn(first).await, Turn::Now);
    let one = place(Some(first)).expect("first takes the opened place");
    let second_waiter = engine.tickets.waiter(second.id).expect("second waiter");
    assert!(
        tokio::time::timeout(Duration::from_millis(5), second_waiter.ended())
            .await
            .is_err(),
        "second stays held at limit 3"
    );
    drop((one, feed));
    task.abort();
}

/// A waiting ticket kept across a pushed spec stays waiting until starved, then takes reserved
/// headroom on both regular and sized roads.
#[tokio::test]
async fn a_starved_ticket_across_a_pushed_spec_takes_reserved_headroom() {
    use crate::engine::decision::Decision;

    for sized in [false, true] {
        let engine = hosted(&reserved_aging_spec(1, sized));
        let members = PublishedList::new(pool(1));
        let t0 = Instant::now();
        let loads = snapshot_at(&[1], t0);
        engine.reported(&loads, t0);

        let ask = |ticket: Option<u64>, at: Instant| {
            let mut asks = Asks::of(stated(), Some(&members));
            asks.request.facts.priority = -100;
            asks.request.facts.prompt_tokens = 10;
            asks.loads = Some(Arc::clone(&loads));
            let asker = Asker {
                ticket,
                wait_left: None,
                minted_under: LeaseId::OWN,
                holds: true,
                gateway: GatewayId::LOCAL,
                body_tokens: 0,
            };
            let doc = engine.in_force();
            let own = engine.under(&doc).for_ticket(ticket, GatewayId::LOCAL);
            own.decide_without_lease_beside(&asks, Some(&asker), at, None)
                .expect("decision succeeds")
                .0
        };

        let Decision::Queue(queued) = ask(None, t0) else {
            panic!("sized={sized}: band -100 must be held at load 1");
        };
        let id = queued.ticket;

        engine
            .apply(validated(&reserved_aging_spec(2, sized)))
            .expect("apply gen 2");
        let t10 = t0 + Duration::from_millis(10);
        engine.sweep(t10);
        let waiter = engine.tickets.waiter(id).expect("ticket waiter");
        assert!(
            tokio::time::timeout(Duration::from_millis(5), waiter.ended())
                .await
                .is_err(),
            "sized={sized}: unstarved ticket must stay waiting after reload"
        );

        let t51 = t0 + Duration::from_millis(51);
        engine.sweep(t51);
        let decision = ask(Some(id), t51);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: starved ticket after reload must pick reserved headroom, got {decision:?}"
        );
    }
}

/// Lowering a pair's decode load limit in a pushed spec inherits both live pools and releases
/// no held pair request past the new limit.
#[tokio::test(start_paused = true)]
async fn a_pair_load_limit_lowered_in_a_pushed_spec_releases_no_held_pair() {
    let pair_spec = |generation: u64, decode_limit: u32| {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let load_limits = json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] }],
            "decode": [{ "limit": decode_limit, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] }],
        });
        let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
        fresh(queued(holding(presets, generation, load_limits, 8), queues))
    };
    let pair_loads = |sides: &Sides, prefill_runs: i32, decode_runs: i32| {
        let sampled_at = Some(tokio::time::Instant::now().into_std());
        let report = |runs: i32| {
            let mut report = WorkerLoadResponse {
                sampled_at,
                ..one_rank_load_reqs_only(0, 0.0, 0.0)
            };
            report.loads[0].num_running_reqs = runs;
            report
        };
        let mut map = HashMap::new();
        for w in sides.published[0].workers().iter() {
            map.insert(w.url().to_owned(), report(prefill_runs));
        }
        for w in sides.published[1].workers().iter() {
            map.insert(w.url().to_owned(), report(decode_runs));
        }
        map
    };
    let engine = hosted(&pair_spec(1, 2));
    let sides = Sides::two();
    let (feed, channel) = monitor(&pair_loads(&sides, 0, 2));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    settle().await;

    let place = |ticket| {
        let req = request(-100, 0, ticket, WorkerLists::Pair(sides.lists()));
        engine.place(&req)
    };
    let Err(Unplaced::Held(first)) = place(None).map(|_| ()) else {
        panic!("first pair must be held at decode load 2 under limit 2");
    };
    let Err(Unplaced::Held(second)) = place(None).map(|_| ()) else {
        panic!("second pair must be held");
    };

    engine
        .apply(validated(&pair_spec(2, 1)))
        .expect("apply gen 2");
    advance(Duration::from_secs(1)).await;
    settle().await;
    let first_waiter = engine.tickets.waiter(first.id).expect("first waiter");
    assert!(
        tokio::time::timeout(Duration::from_millis(5), first_waiter.ended())
            .await
            .is_err(),
        "lowered decode limit must release no held pair"
    );

    feed.publish(&pair_loads(&sides, 0, 1));
    advance(Duration::from_secs(1)).await;
    settle().await;
    assert!(
        tokio::time::timeout(Duration::from_millis(5), first_waiter.ended())
            .await
            .is_err(),
        "decode load 1 still meets lowered limit 1"
    );

    feed.publish(&pair_loads(&sides, 0, 0));
    settle().await;
    assert_eq!(engine.turn(first).await, Turn::Now);
    let one = place(Some(first)).expect("first pair places at decode load 0");
    assert_eq!(engine.turn(second).await, Turn::Now);
    let two = place(Some(second)).expect("second pair takes the second decode worker");
    drop((one, two, feed));
    task.abort();
}

/// A live worker list inherits when label selectors are unchanged (even reordered in
/// `view.labels`), and is not inherited when the binding's label selector changes.
#[test]
fn a_changed_label_selector_in_a_pushed_spec_does_not_inherit_the_old_cut() {
    let validate_labels = |doc: &PolicySpec| {
        let catalog = StageRegistry::builtin()
            .holding_requests()
            .holding_labels()
            .reading_no_share();
        AppliedSpec::validate_in(doc, &catalog, &[]).expect("labelled spec validates")
    };
    let spec_with_labels = |generation: u64, view_labels: &[&str], binding_label: &str| {
        let mut doc = holding_limit(generation, 2);
        doc.view.labels = view_labels.iter().map(|s| (*s).to_owned()).collect();
        doc.bindings[0].labels = vec![binding_label.to_owned()];
        doc
    };
    let labelled = |at: usize, tier: &str| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(url(at))
            .health_config(no_health_check())
            .labels(HashMap::from([("tier".to_owned(), tier.to_owned())]))
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([labelled(0, "a"), labelled(1, "b")]);
    let members = PublishedList::new(workers);

    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(validate_labels(
        &spec_with_labels(1, &["tier=a", "tier=b"], "tier=a"),
    ))));
    let t0 = Instant::now();
    engine.reported(&snapshot_at(&[1, 0], t0), t0);
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&req).expect("room on tier=a worker"));
    assert_eq!(held(engine).0, vec![1.0]);

    // Same selector with reordered view.labels: cut inherits immediately.
    engine
        .apply(validate_labels(&spec_with_labels(
            2,
            &["tier=b", "tier=a"],
            "tier=a",
        )))
        .expect("apply gen 2");
    assert_eq!(
        held(engine).0,
        vec![1.0],
        "reordered view.labels with identical binding selector inherits the live cut"
    );

    // Changed binding selector (tier=a -> tier=b): old tier=a cut must not be inherited.
    engine
        .apply(validate_labels(&spec_with_labels(
            3,
            &["tier=b", "tier=a"],
            "tier=b",
        )))
        .expect("apply gen 3");
    assert_eq!(
        held(engine).0,
        Vec::<f64>::new(),
        "changed binding label selector must not inherit the previous cut"
    );
}

/// A reload preserves a newer request-supplied load snapshot already observed on a worker
/// even when the engine's reported snapshot (`kept.latest`) is still behind it.
#[tokio::test(start_paused = true)]
async fn a_pushed_spec_preserves_a_newer_request_supplied_busy_report() {
    let engine = hosted(&holding_limit(1, 2));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    // Reported task is at an older idle publication (load 0).
    let idle = snapshot_at(&[0], t0);
    engine.reported(&idle, t0);
    // A request supplies a newer busy publication (load 2) ahead of the reporting task.
    let busy = snapshot_at(&[2], t0);
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    asks.loads = Some(Arc::clone(&busy));
    let asker = Asker {
        ticket: None,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        body_tokens: 0,
    };
    let doc = engine.in_force();
    let own = engine.under(&doc).for_ticket(None, GatewayId::LOCAL);
    let Decision::Queue(queued) = own
        .decide_without_lease_beside(&asks, Some(&asker), t0, None)
        .expect("decision succeeds")
        .0
    else {
        panic!("request seeing newer busy snapshot (load 2 >= limit 2) must be held");
    };
    let waiter = engine.tickets.waiter(queued.ticket).expect("waiter");

    // Lower limit from 2 to 1 while kept.latest still has the older idle report (load 0).
    engine
        .apply(validated(&holding_limit(2, 1)))
        .expect("apply gen 2");
    assert!(
        tokio::time::timeout(Duration::from_millis(5), waiter.ended())
            .await
            .is_err(),
        "reload must keep the newer busy report (load 2) and must not wake the held ticket on older idle pub"
    );
    assert_eq!(held(engine).0, vec![2.0]);
}

/// Changing a model's binding from `pd-pair` to `single` must not inherit the old prefill
/// worker list into the single admission's pool 0.
#[test]
fn changing_a_binding_from_pd_pair_to_single_does_not_inherit_prefill_workers() {
    let pair_spec = {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        });
        let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
        fresh(queued(holding(presets, 1, load_limits, 8), queues))
    };
    let single_spec = {
        let load_limits = json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
        fresh(queued(
            holding(stock("round_robin"), 2, load_limits, 8),
            queues,
        ))
    };
    let engine = hosted(&pair_spec);
    // Two prefill workers and two decode workers; keep `sides` live across apply.
    let sides = Sides::two();
    let req = request(-100, 0, None, WorkerLists::Pair(sides.lists()));
    let _in_flight_pair = engine.place(&req).expect("first pair fits on one prefill");

    // Reload binding from pd-pair to single under the same admission name ("gate").
    engine
        .apply(validated(&single_spec))
        .expect("apply single spec");

    // A single pool with one worker: first single request fills it (limit 1); second must hold,
    // not pass by counting the idle prefill worker from the old pd-pair list.
    let singles = PublishedList::new(pool(1));
    let place_single = || {
        let r = request(-100, 0, None, WorkerLists::Single(singles.lent()));
        engine.place(&r)
    };
    let _first = place_single().expect("first single fills the one single worker");
    assert!(
        matches!(place_single(), Err(Unplaced::Held(_))),
        "second single must be held when the one single worker is saturated, not opened by inherited prefill workers"
    );
    drop(sides);
}

/// If a pair's decode list drops before apply while the prefill list stays alive, `succeed_lists`
/// skips inheriting the partial pair so sweep still falls back to `UNLISTED` rather than stalling.
#[tokio::test(start_paused = true)]
async fn a_partial_pair_with_dropped_decode_list_falls_back_to_unlisted_on_apply() {
    let pair_spec = |generation: u64| {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let load_limits = json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
        fresh(queued(holding(presets, generation, load_limits, 8), queues))
    };
    let engine = hosted(&pair_spec(1));
    let prefills = PublishedList::new(side("prefill", WorkerType::Prefill, 1));
    let decodes = PublishedList::new(side("decode", WorkerType::Decode, 1));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let place = |d: &PublishedList| {
        let lists = PairLists {
            prefill: prefills.lent(),
            decode: d.lent(),
            classes: &classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let req = request(-100, 0, None, WorkerLists::Pair(lists));
        engine.place(&req).map(Placement::kept)
    };
    let _in_flight = place(&decodes).expect("fills the one decode slot");
    let Err(Unplaced::Held(first)) = place(&decodes).map(|_| ()) else {
        panic!("first waiting pair must be held");
    };
    let Err(Unplaced::Held(second)) = place(&decodes).map(|_| ()) else {
        panic!("second waiting pair must be held");
    };
    // Drop the decode list before apply while keeping the prefill list alive.
    drop(decodes);

    engine.apply(validated(&pair_spec(2))).expect("apply gen 2");
    engine.sweep(Instant::now());
    let first_waiter = engine.tickets.waiter(first.id).expect("first waiter");
    let second_waiter = engine.tickets.waiter(second.id).expect("second waiter");
    assert!(
        tokio::time::timeout(Duration::from_millis(5), first_waiter.ended())
            .await
            .is_ok(),
        "one pair ticket must wake via UNLISTED fallback when decode list dropped before apply"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(5), second_waiter.ended())
            .await
            .is_err(),
        "second pair ticket must stay waiting"
    );
    drop(prefills);
}

/// When a model's binding moves from admission A to admission B (while admission A stays active
/// on another model), admission A must not inherit the old list for the rebound model (`oa != own_adm`).
#[test]
fn a_binding_moved_to_another_admission_does_not_inherit_its_old_list() {
    let spec_with_two_admissions = |generation: u64, bound_to: &str| {
        let mut doc = holding_limit(generation, 2);
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        // Keep "batch" active on an unrelated model so `own_adm` resolves while `oa != own_adm`.
        let mut keep = doc.bindings[0].clone();
        keep.matcher.model = "unrelated-model".to_owned();
        keep.admission = Some("batch".to_owned());
        doc.bindings[0].admission = Some(bound_to.to_owned());
        doc.bindings.insert(0, keep);
        doc
    };
    let engine = hosted(&spec_with_two_admissions(1, "batch"));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    engine.reported(&snapshot_at(&[1], t0), t0);
    let req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&req).expect("room on batch"));
    assert_eq!(held(engine).0, vec![1.0]);

    // Move the binding from "batch" to "other" while keeping "batch" active on another model.
    engine
        .apply(validated(&spec_with_two_admissions(2, "other")))
        .expect("apply gen 2");
    assert_eq!(
        held(engine).0,
        Vec::<f64>::new(),
        "rebound model must not inherit its old list into the old admission"
    );
}
