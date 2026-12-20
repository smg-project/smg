//! The cases of a load limit that reads a reported value across a pushed
//! spec, fed by the engine's own task.

use std::{collections::HashMap, time::Duration};

use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};

use super::*;
use crate::engine::in_process::task::tests::{monitor, spawned};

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

fn running_and_sent_of(limit: u32) -> Value {
    let metrics = json!([{ "name": "sent.requests" }, { "name": "load.running" }]);
    json!({ "single": [{ "limit": limit, "metrics": metrics }] })
}

fn running_and_sent() -> Value {
    running_and_sent_of(2)
}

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
    let document = |number| fresh(holding(stock("round_robin"), number, running_and_sent(), 8));
    let engine = hosted(&document(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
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
    let last = place().expect("the fourth part");
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the load limit is full: {waits:?}"
    );
    drop((before, behind, last, feed));
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn behind_a_spec_that_read_no_report_a_request_is_judged_on_the_last_report() {
    let mut plain = stock("round_robin");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating(&[1, 0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };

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
    let more = [place(), place()].map(|placed| placed.expect("a part the report leaves"));
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the load limit is full: {waits:?}"
    );
    drop((behind, more, feed));
    task.abort();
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

#[test]
fn closing_admission_before_place_preserves_an_aged_turns_reserved_headroom() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{
        decision::Decision,
        in_process::{request::Prompt, tickets::tests::at_the_file},
        Unplaced,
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

    let tokens = [1u32; 10];
    for sized in [false, true] {
        let engine = hosted(&spec_for(sized));
        let members = PublishedList::new(pool(1));
        let t0 = Instant::now();
        let loads = snapshot(&[1], t0);
        engine.reported(&loads, t0);

        let place_req = |ticket: Option<Ticket>| PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        };
        let Err(Unplaced::Held(ticket)) = engine.place(&place_req(None)).map(|_| ()) else {
            panic!("sized={sized}: band -100 must be held at load 1");
        };
        let after_hold = Instant::now();
        engine.sweep(after_hold + Duration::from_millis(51));
        engine.close_admission();
        let placed = engine.place(&place_req(Some(ticket)));
        assert!(
            placed.is_ok(),
            "sized={sized}: in-process place must keep reserved headroom after close_admission, got {:?}",
            placed.err()
        );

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
        let t51 = t0 + Duration::from_millis(51);
        engine.sweep(t51);
        engine.tickets.close(&*engine.in_force(), t51);
        let decision = ask(Some(queued.ticket), t51);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: for_ticket after close must keep reserved headroom, got {decision:?}"
        );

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
        let t49 = t0 + Duration::from_millis(49);
        let t51 = t0 + Duration::from_millis(51);
        at_the_file(move || {
            engine.sweep(t51);
            let doc = engine.in_force();
            engine.tickets.close(&*doc, t51);
        });
        let decision = ask(Some(queued.ticket), t49);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "sized={sized}: turn swept aged and closed before file lock must keep reserved headroom, got {decision:?}"
        );
    }
}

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

#[test]
fn a_sized_single_with_late_aged_turn_credits_its_placement_map_head() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::engine::{
        decision::{Decision, Overlap},
        framework::admission::{booked::Key, Part, FIRST},
        in_process::{
            single::tests::placement_map::{hashed_document, lending_map_of},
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
        Key::Seed(pick.trace.seed),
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
            in_process::{
                overlap, single::tests::placement_map::hashed_document, HashSeeds, InProcess,
            },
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
