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

use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};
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

/// A request right behind a pushed spec is judged on the last report. The
/// later spec's load limits count no worker until a request asks a list of
/// the model, and that ask reads each worker its report of the snapshot the
/// engine's task keeps at hand: the one its host published before the push.
/// So the request has room where that report leaves room, with no report
/// and no upkeep between the push and the request. The load limit then
/// reads the report's figure and the sends behind it, the one sent before
/// the push among them.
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
        held(engine).0,
        Vec::<f64>::new(),
        "no request asked the later load limits yet"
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
        "re-holding after lending the worker list must not double-count"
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

    // Raise the limit from 2 to 3: only one place opens beside the 2 running.
    engine
        .apply(validated(&holding_limit(2, 3)))
        .expect("a number above the standing");
    advance(Duration::from_secs(1)).await;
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

/// Replacing the host's worker list while at capacity releases no held request past the limit.
#[tokio::test(start_paused = true)]
async fn a_replaced_worker_list_releases_no_held_request_past_the_limit() {
    let engine = hosted(&holding_limit(1, 2));
    let first_list = pool(1);
    let next_list: Arc<[Arc<dyn Worker>]> = first_list.iter().cloned().collect();
    let lists = Arc::new(Mutex::new(Arc::new(PublishedList::new(first_list))));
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

    // Drop the old list and publish a new one while load stays at limit 2.
    *lists.lock().expect("list lock") = Arc::new(PublishedList::new(next_list));
    for _ in 0..2 {
        advance(Duration::from_secs(1)).await;
        settle().await;
    }
    assert_eq!(
        placed.load(Ordering::SeqCst),
        0,
        "replacing the worker list must not release a held request"
    );

    feed.publish(&stating(&[1]));
    settle().await;
    let one = first.await.expect("first places once load falls below 2");
    settle().await;
    assert_eq!(placed.load(Ordering::SeqCst), 1);
    assert!(!second.is_finished(), "second waits at limit 2");

    drop(one);
    settle().await;
    let two = second.await.expect("second places after first ends");
    drop((two, feed));
    task.abort();
}

/// A starved low-band ticket woken across a pushed spec takes reserved headroom.
#[test]
fn a_starved_ticket_woken_across_a_pushed_spec_takes_reserved_headroom() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::decision::Decision;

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

    let spec_for = |generation: u64, sized: bool| {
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
                    "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }]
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
    };

    for (sized, pushed) in [(false, true), (true, true), (false, false), (true, false)] {
        let engine = hosted(&spec_for(1, sized));
        let first_list = pool(1);
        let next_list: Arc<[Arc<dyn Worker>]> = first_list.iter().cloned().collect();
        let mut members = PublishedList::new(first_list);
        let t0 = Instant::now();
        let loads = snapshot(&[1], t0);
        engine.reported(&loads, t0);

        let ask = |members: &PublishedList, ticket: Option<u64>, at: Instant| {
            let mut asks = Asks::of(stated(), Some(members));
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

        // Load 1 exceeds band -100's 0.5 ceiling (100 of 200 for sized), so it takes a ticket.
        let Decision::Queue(queued) = ask(&members, None, t0) else {
            panic!("sized={sized} pushed={pushed}: band -100 must be held at load 1");
        };
        let id = queued.ticket;

        // Pushed spec or worker-list replacement drops the room's list; sweep sets `Stands::Asked`.
        if pushed {
            engine
                .apply(validated(&spec_for(2, sized)))
                .expect("gen 2 applies");
        } else {
            members = PublishedList::new(next_list);
        }
        let t1 = t0 + Duration::from_millis(100);
        engine.sweep(t1);

        // Returning past starvation_threshold_ms must take reserved headroom and pick worker 0.
        let decision = ask(&members, Some(id), t1);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized} pushed={pushed}: starved asked ticket must pick reserved headroom, got {decision:?}"
        );
    }
}

/// A sized retry whose ticket receives an aged turn during a sweep between worker-verdict
/// setup and the file lock must still pick reserved headroom rather than shed.
#[test]
fn a_sized_asked_ticket_swept_aged_at_the_file_takes_reserved_headroom() {
    use std::sync::atomic::AtomicBool;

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

    let spec_for = |generation: u64| {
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
            holding(stock("round_robin"), generation, load_limits, 4),
            queues,
        ));
        doc.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;
        doc
    };

    for pushed in [true, false] {
        let engine = hosted(&spec_for(1));
        let first_list = pool(1);
        let next_list: Arc<[Arc<dyn Worker>]> = first_list.iter().cloned().collect();
        let mut members = PublishedList::new(first_list);
        let t0 = Instant::now();
        let loads = snapshot(&[1], t0);
        engine.reported(&loads, t0);

        let ask = |members: &PublishedList, ticket: Option<u64>, at: Instant| {
            let mut asks = Asks::of(stated(), Some(members));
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

        let Decision::Queue(queued) = ask(&members, None, t0) else {
            panic!("pushed={pushed}: band -100 must be held at load 1");
        };
        let id = queued.ticket;

        if pushed {
            engine
                .apply(validated(&spec_for(2)))
                .expect("gen 2 applies");
        } else {
            members = PublishedList::new(next_list);
        }
        let t49 = t0 + Duration::from_millis(49);
        let t51 = t0 + Duration::from_millis(51);
        engine.sweep(t49);

        // First file lock is staffing's `reported`; second is `take_ticket` ahead of
        // `worker_verdicts` and holder filtering.
        let swept = Arc::new(AtomicBool::new(false));
        let swept_cb = Arc::clone(&swept);
        at_the_file(move || {
            at_the_file(move || {
                swept_cb.store(true, Ordering::SeqCst);
                engine.sweep(t51);
            });
        });
        let decision = ask(&members, Some(id), t49);
        assert!(
            swept.load(Ordering::SeqCst),
            "pushed={pushed}: sweep must fire before take_ticket locks the file"
        );
        assert!(
            matches!(decision, Decision::Pick(_)),
            "pushed={pushed}: sized ticket swept aged before file lock must pick reserved headroom, got {decision:?}"
        );
    }
}

/// A local cancellation racing a policy push must retry under the new spec instead of
/// stranding the departed ticket in order where it can steal the next open slot.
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

    // Push gen 2 between `given_up` reading `in_force` and `give_up` locking the file.
    at_the_file(move || {
        engine
            .apply(validated(&holding_limit(2, 1)))
            .expect("gen 2 applies");
    });
    engine.give_up(canceled, ReleaseReason::ClientGone);

    // Next report opens capacity and sweep runs; a new request must take the slot immediately
    // rather than being blocked behind the departed ticket.
    let t1 = t0 + Duration::from_secs(1);
    engine.reported(&snapshot(&[0], t1), t1);
    engine.sweep(t1);
    let second_req = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let placed = engine.place(&second_req).map(|_| ());
    assert!(
        placed.is_ok(),
        "live request must place immediately rather than losing the slot to a canceled ticket: {placed:?}"
    );
    assert!(
        engine.tickets.waiter(canceled.id).is_none(),
        "canceled ticket must be removed under the new spec"
    );
}

/// Staffing an empty replacement worker list wakes waiting tickets unbooked so they shed.
#[test]
fn staffing_an_empty_replacement_list_wakes_asked_tickets_to_shed() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{decision::ShedReason, Unplaced};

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

    // Drop the old list and sweep so `first` wakes to lend the next list (now empty).
    drop(members);
    let empty = PublishedList::new(pool(0));
    engine.sweep(t0 + Duration::from_secs(1));

    let req1 = request(-100, 0, Some(first), WorkerLists::Single(empty.lent()));
    assert!(matches!(
        engine.place(&req1).map(|_| ()),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    let req2 = request(-100, 0, Some(second), WorkerLists::Single(empty.lent()));
    assert!(matches!(
        engine.place(&req2).map(|_| ()),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
}

/// Closing admission after an aged turn was granted must not strip that booking's
/// reserved-headroom entitlement when the request takes it up.
#[test]
fn closing_admission_preserves_an_aged_turns_reserved_headroom() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{
        decision::Decision,
        framework::admission::Part,
        in_process::tickets::{tests::at_the_file, Asked, Rooms},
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

        // Close races between `for_ticket` and taking the ticket up at the file lock.
        at_the_file(move || {
            let doc = engine.in_force();
            engine.tickets.close(&*doc, t51);
            assert!(
                engine.tickets.reserved_room(id, GatewayId::LOCAL).is_some(),
                "sized={sized}: reserved_room must preserve aged booking after close"
            );
        });
        let decision = ask(Some(id), t51);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: aged turn must keep reserved headroom across close, got {decision:?}"
        );
    }

    // Also verify `take_ticket` (used by sized pair and encode roads) preserves `aged = true`
    // after `close` resets `ticket.counts` to `Nothing`.
    let engine = hosted(&spec_for(true));
    let members = PublishedList::new(pool(1));
    let t0 = Instant::now();
    let loads = snapshot(&[1], t0);
    engine.reported(&loads, t0);
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    asks.request.facts.prompt_tokens = 10;
    asks.loads = Some(Arc::clone(&loads));
    let asker = Asker {
        ticket: None,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        body_tokens: 0,
    };
    let doc = engine.in_force();
    let Decision::Queue(queued) = engine
        .under(&doc)
        .for_ticket(None, GatewayId::LOCAL)
        .decide_without_lease_beside(&asks, Some(&asker), t0, None)
        .expect("decision succeeds")
        .0
    else {
        panic!("band -100 must be held at load 1");
    };
    let t51 = t0 + Duration::from_millis(51);
    engine.sweep(t51);
    engine.tickets.close(&*doc, t51);
    let room =
        Rooms::room(&*doc, "batch", asks.request.facts.model, FIRST).expect("holding limits");
    let asked = Asked {
        admission: room.name(),
        model: asks.request.facts.model,
        band: asks.request.facts.priority,
        part: Part::of(&asks.request.facts),
        pools: FIRST,
        seed: asks.request.facts.seed,
        tenant: asks.request.facts.tenant.hash,
        ticket: Some(queued.ticket),
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_blocks: 0,
    };
    let (_, aged) = engine
        .tickets
        .take_ticket(&asked, &*room, &*doc, t51)
        .expect("closed aged turn still takes up its booking");
    assert!(aged, "take_ticket must preserve aged=true across close");
}

/// A sized single retry resolves its returning ticket ahead of holder filtering and verdicts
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
    let spec_for = |generation: u64| {
        let mut doc = fresh(queued(
            holding(stock("cache_aware"), generation, load_limits.clone(), 4),
            queues.clone(),
        ));
        doc.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;
        doc
    };

    let (engine, _tree) = lending(validated(&spec_for(1)));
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

    engine
        .apply(validated(&spec_for(2)))
        .expect("gen 2 applies");
    let t49 = t0 + Duration::from_millis(49);
    let t51 = t0 + Duration::from_millis(51);
    engine.sweep(t49);

    at_the_file(move || {
        at_the_file(move || {
            engine.sweep(t51);
        });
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

/// A sized single retry swept aged at the file lock must resolve its ticket before holder
/// filtering so a placement-map head whose only holder needs reserved headroom is kept and
/// `sent.uncached_tokens` credits the cached prefix.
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
    let spec_for = |generation: u64| {
        let mut doc = fresh(queued(
            holding(hashed_document(None), generation, load_limits.clone(), 4),
            queues.clone(),
        ));
        doc.bindings[0]
            .overload
            .get_or_insert_default()
            .shed_when_all_vetoed = true;
        doc
    };

    let (engine, map) = lending_map_of(validated(&spec_for(1)));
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

    // Populate the placement map with a 256-token head on worker 0 while idle.
    engine.reported(&loads_idle, t0);
    let (warmup, _) = ask(0, None, &loads_idle, t0);
    assert!(
        matches!(warmup, Decision::Pick(_)),
        "idle warmup must pick worker 0 to populate the placement map, got {warmup:?}"
    );
    assert!(!map.is_empty(), "warmup must populate the placement map");

    // Raise load to 5,000 (>= band -100 ceiling 2,500, < whole limit 10,000) so band -100 waits.
    engine.reported(&loads_busy, t1);
    let (Decision::Queue(queued), _) = ask(-100, None, &loads_busy, t1) else {
        panic!("band -100 must be held at load 1");
    };
    let id = queued.ticket;

    engine
        .apply(validated(&spec_for(2)))
        .expect("gen 2 applies");
    let t49 = t1 + Duration::from_millis(49);
    let t51 = t1 + Duration::from_millis(51);
    engine.sweep(t49);

    at_the_file(move || {
        at_the_file(move || {
            engine.sweep(t51);
        });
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
    assert!(
        admitted.sent_booked(
            Key::Seed(pick.trace.seed),
            FIRST,
            (target.id, target.dp_rank),
            (part, Some(held_tokens)),
        ),
        "booking must transfer to the dispatched send"
    );
    let (loads_after, _) = stood(engine);
    assert_eq!(
        loads_after[0],
        vec![5_000.0 + f64::from(EXPECTED_UNCACHED)],
        "sent.uncached_tokens must count 3,840 uncached tokens (4,096 - 256 head)"
    );
}
