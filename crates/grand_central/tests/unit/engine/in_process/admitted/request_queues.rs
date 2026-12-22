use std::{
    collections::HashMap,
    future::Future,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Waker},
    time::Duration,
};

use serde_json::{json, Value};
use smg_worker::{
    load::state::one_rank_load_reqs_only,
    worker::{NamedValue, WorkerLoadResponse, WorkerType},
};

use super::{paired, pool, side};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        framework::admission::{at_the_put_out_look, at_the_room_stored},
        in_process::{
            lists::PublishedList,
            task::tests::{publish_reports, MODEL},
            InProcess, WorkerLists,
        },
        PartnerClasses, PlaceRequest, Preemptible, Prompt, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, Side, TransportClass},
        Placement,
    },
};

fn queue_spec(load_limits: Value, order: &str, starvation_ms: Option<u32>) -> PolicySpec {
    let mut queue = json!({
        "priority": -1,
        "size": 16,
        "timeout_ms": 5000,
        "order": order,
    });
    if let Some(ms) = starvation_ms {
        queue["starvation_threshold_ms"] = json!(ms);
    }
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": { "single": load_limits },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [queue]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid queue spec")
}

fn hosted_enforcing(doc: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(doc, &catalog, &[]).expect("spec validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn report_with(running: i32, waiting: i32) -> WorkerLoadResponse {
    let mut report = one_rank_load_reqs_only(waiting, 0.0, 0.0);
    report.loads[0].num_running_reqs = running;
    report
}

fn place_req(
    engine: &'static InProcess,
    members: &PublishedList,
    tokens: &[u32],
    max_output_tokens: u32,
    ticket: Option<Ticket>,
) -> Result<Placement<'static>, Unplaced> {
    engine
        .place(&PlaceRequest {
            priority: -100,
            ticket,
            prompt: Prompt {
                tokens: (!tokens.is_empty()).then_some(tokens),
                ..Prompt::NONE
            },
            max_output_tokens,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .map(Placement::kept)
}

fn held_ticket(res: Result<Placement<'static>, Unplaced>, msg: &str) -> Ticket {
    match res {
        Err(Unplaced::Held(t)) => t,
        other => panic!("{msg}: got {other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn design_example_first_fit_best_fit_and_smallest_first_under_request_prompt_tokens() {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t60 = vec![1_u32; 60];
    let t30 = vec![1_u32; 30];
    let t50 = vec![1_u32; 50];
    let t80 = vec![1_u32; 80];
    let t1 = vec![1_u32; 1];

    // Rule 0 (sent.requests) has 50% room (1/2) while Rule 1 (request.prompt_tokens) has 55% room (55/100).
    // Best-fit and smallest-first must still size by Rule 1 (the tightest request.* rule).
    let limits = json!([
        { "limit": 2, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] },
        { "limit": 100, "metrics": [{ "name": "load.running", "multiplier": 15 }, { "name": "request.prompt_tokens" }] }
    ]);

    for (order, expect_idx) in [("first-fit", 1), ("best-fit", 2), ("smallest-first", 1)] {
        let engine = hosted_enforcing(&queue_spec(limits.clone(), order, Some(4000)));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        publish_reports(engine, &HashMap::from([(url.clone(), report_with(3, 1))]));

        let mut blocker = place_req(engine, &members, &t1, 0, None).expect("fills 2/2 requests");
        blocker.sent(Side::Single);

        let q0 = held_ticket(place_req(engine, &members, &t60, 0, None), "60 waits");
        let q1 = held_ticket(place_req(engine, &members, &t30, 0, None), "30 waits");
        let q2 = held_ticket(place_req(engine, &members, &t50, 0, None), "50 waits");
        let mut w0 = pin!(engine.turn(q0));
        let mut w1 = pin!(engine.turn(q1));
        let mut w2 = pin!(engine.turn(q2));
        assert!(w0.as_mut().poll(&mut cx).is_pending());
        assert!(w1.as_mut().poll(&mut cx).is_pending());
        assert!(w2.as_mut().poll(&mut cx).is_pending());

        blocker.ended(Side::Single, ok);
        let ready = [
            w0.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w1.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w2.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
        ];
        let want = [expect_idx == 0, expect_idx == 1, expect_idx == 2];
        assert_eq!(
            ready, want,
            "{order}: expected ticket index {expect_idx} to wake when room is 55"
        );
    }

    // Under smallest-first, when no queued request fits room 55, neither 60 nor 80 may wake.
    let engine = hosted_enforcing(&queue_spec(limits, "smallest-first", Some(4000)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let url = list[0].url().to_owned();
    publish_reports(engine, &HashMap::from([(url.clone(), report_with(3, 1))]));

    let mut blocker = place_req(engine, &members, &t1, 0, None).expect("fills 2/2 requests");
    blocker.sent(Side::Single);
    let q60 = held_ticket(place_req(engine, &members, &t60, 0, None), "60 waits");
    let q80 = held_ticket(place_req(engine, &members, &t80, 0, None), "80 waits");
    let mut w60 = pin!(engine.turn(q60));
    let mut w80 = pin!(engine.turn(q80));

    blocker.ended(Side::Single, ok);
    assert!(
        w60.as_mut().poll(&mut cx).is_pending() && w80.as_mut().poll(&mut cx).is_pending(),
        "smallest-first must not wake oversized 60/80 tickets when room is 55"
    );

    publish_reports(engine, &HashMap::from([(url, report_with(2, 1))]));
    assert_eq!(
        w60.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "60 wakes once room opens to 70"
    );
    assert!(w80.as_mut().poll(&mut cx).is_pending());
}

#[tokio::test(flavor = "current_thread")]
async fn arrival_over_request_room_on_standing_open_worker_waits_and_smaller_overtakes() {
    let mut cx = Context::from_waker(Waker::noop());
    let t60 = vec![1_u32; 60];
    let t30 = vec![1_u32; 30];
    let limits = json!([
        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 100, "metrics": [{ "name": "load.running", "multiplier": 15 }, { "name": "request.prompt_tokens" }] }
    ]);

    for (order, starvation, overtakes) in [
        ("first-fit", Some(4000), true),
        ("best-fit", Some(4000), true),
        ("smallest-first", Some(4000), true),
        ("fifo", None, false),
    ] {
        let engine = hosted_enforcing(&queue_spec(limits.clone(), order, starvation));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        // Worker is standing-open (45 < 100, 0 < 4) with room 55.
        publish_reports(engine, &HashMap::from([(url.clone(), report_with(3, 0))]));

        let q60 = held_ticket(
            place_req(engine, &members, &t60, 0, None),
            &format!("{order}: 60-token arrival must wait on standing-open worker with room 55"),
        );
        let q30 = held_ticket(
            place_req(engine, &members, &t30, 0, None),
            &format!("{order}: 30-token arrival files behind waiting 60"),
        );
        let mut w60 = pin!(engine.turn(q60));
        let mut w30 = pin!(engine.turn(q30));
        assert!(w60.as_mut().poll(&mut cx).is_pending());
        if overtakes {
            assert_eq!(
                w30.as_mut().poll(&mut cx),
                Poll::Ready(Turn::Now),
                "{order}: fitting 30-token arrival must overtake blocked 60"
            );
            let mut p30 = place_req(engine, &members, &t30, 0, Some(q30))
                .expect("turned 30-token request places");
            p30.sent(Side::Single);
            drop(p30);
        } else {
            assert!(
                w30.as_mut().poll(&mut cx).is_pending(),
                "fifo: 30-token arrival must wait behind blocked 60"
            );
        }

        // Dropping load to 30 raises room to 70, waking blocked 60.
        publish_reports(engine, &HashMap::from([(url, report_with(2, 0))]));
        assert_eq!(
            w60.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: 60 wakes once room reaches 70"
        );
        let mut p60 = place_req(engine, &members, &t60, 0, Some(q60)).expect("60 places");
        p60.sent(Side::Single);
        drop(p60);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn smallest_first_orders_and_filters_by_request_max_output_tokens_and_weighted_metrics() {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t5 = vec![1_u32; 5];
    let t10 = vec![1_u32; 10];
    let t25 = vec![1_u32; 25];
    let t50 = vec![1_u32; 50];

    // Part A: request.max_output_tokens alone; prompt lengths are inverted vs output lengths.
    let output_limits = json!([{
        "limit": 100,
        "metrics": [
            { "name": "sent.requests", "multiplier": 10 },
            { "name": "request.max_output_tokens" }
        ]
    }]);
    let engine = hosted_enforcing(&queue_spec(output_limits, "smallest-first", Some(4000)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let mut active = Vec::new();
    for _ in 0..10 {
        let mut p = place_req(engine, &members, &t5, 0, None).expect("fills 100/100");
        p.sent(Side::Single);
        active.push(p);
    }

    let q_out20 = held_ticket(place_req(engine, &members, &t50, 20, None), "out20 waits");
    let q_out60 = held_ticket(place_req(engine, &members, &t5, 60, None), "out60 waits");
    let q_out40 = held_ticket(place_req(engine, &members, &t10, 40, None), "out40 waits");
    let mut w20 = pin!(engine.turn(q_out20));
    let mut w60 = pin!(engine.turn(q_out60));
    let mut w40 = pin!(engine.turn(q_out40));

    // Free 50 room: out20 (largest prompt, smallest output) must go first, out60 must wait.
    for mut p in active.drain(..5) {
        p.ended(Side::Single, ok);
    }
    assert_eq!(
        w20.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "smallest-first must pick smallest max_output_tokens (20) despite largest prompt (50)"
    );
    assert!(w40.as_mut().poll(&mut cx).is_pending());
    assert!(w60.as_mut().poll(&mut cx).is_pending());
    let mut p20 = place_req(engine, &members, &t50, 20, Some(q_out20)).expect("out20 places");
    p20.sent(Side::Single);
    // Load is now 60 -> room 40 (out40 is 40 >= 40, does not fit yet). Free one more to get room 50.
    active.pop().expect("active").ended(Side::Single, ok);
    assert_eq!(
        w40.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "out40 wakes once room reaches 50"
    );
    assert!(
        w60.as_mut().poll(&mut cx).is_pending(),
        "out60 stays queued while room is 50"
    );
    drop((active, p20));

    // Part B: weighted prompt + 3 * max_output_tokens (T1 = 25+15 = 40, T2 = 10+45 = 55).
    let weighted = json!([
        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        {
            "limit": 100,
            "metrics": [
                { "name": "load.running", "multiplier": 10 },
                { "name": "request.prompt_tokens", "multiplier": 1 },
                { "name": "request.max_output_tokens", "multiplier": 3 }
            ]
        }
    ]);
    for (order, expect_t1) in [("smallest-first", true), ("best-fit", false)] {
        let engine = hosted_enforcing(&queue_spec(weighted.clone(), order, Some(4000)));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        // load.running = 4 -> load 40, room 60 once single blocker ends.
        publish_reports(engine, &HashMap::from([(url, report_with(4, 0))]));
        let mut blocker = place_req(engine, &members, &t5, 0, None).expect("fills 1/1 request");
        blocker.sent(Side::Single);
        let q1 = held_ticket(place_req(engine, &members, &t25, 5, None), "w=40 waits");
        let q2 = held_ticket(place_req(engine, &members, &t10, 15, None), "w=55 waits");
        let mut w1 = pin!(engine.turn(q1));
        let mut w2 = pin!(engine.turn(q2));

        // Single end opens room 60 atomically: smallest-first picks w=40 (T1), best-fit picks w=55 (T2).
        blocker.ended(Side::Single, ok);
        assert_eq!(
            w1.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            expect_t1,
            "{order}: T1 (weighted 40)"
        );
        assert_eq!(
            w2.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            !expect_t1,
            "{order}: T2 (weighted 55)"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn multiple_request_rules_select_tightest_rule_dynamically_for_best_fit_and_smallest_first() {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t5 = vec![1_u32; 5];
    let t10 = vec![1_u32; 10];
    let t25 = vec![1_u32; 25];
    let t50 = vec![1_u32; 50];
    let t90 = vec![1_u32; 90];

    let limits = json!([
        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 100, "metrics": [{ "name": "load.queued", "multiplier": 10 }, { "name": "request.prompt_tokens" }] },
        { "limit": 100, "metrics": [{ "name": "load.running", "multiplier": 10 }, { "name": "request.max_output_tokens" }] }
    ]);

    // Case 1: output rule tighter (30% room vs 80% prompt room).
    // T1=(50,10), T2=(90,5, fails prompt!), T3=(10,25): smallest-first -> T1, best-fit -> T3.
    for (order, expect_idx) in [("smallest-first", 0), ("best-fit", 2)] {
        let engine = hosted_enforcing(&queue_spec(limits.clone(), order, Some(4000)));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        publish_reports(engine, &HashMap::from([(url, report_with(7, 2))]));

        let mut blocker = place_req(engine, &members, &t5, 0, None).expect("fills 1/1 request");
        blocker.sent(Side::Single);
        let q0 = held_ticket(place_req(engine, &members, &t50, 10, None), "T1 waits");
        let q1 = held_ticket(place_req(engine, &members, &t90, 5, None), "T2 waits");
        let q2 = held_ticket(place_req(engine, &members, &t10, 25, None), "T3 waits");
        let mut w0 = pin!(engine.turn(q0));
        let mut w1 = pin!(engine.turn(q1));
        let mut w2 = pin!(engine.turn(q2));

        blocker.ended(Side::Single, ok);
        let ready = [
            w0.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w1.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w2.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
        ];
        assert_eq!(
            ready,
            [expect_idx == 0, expect_idx == 1, expect_idx == 2],
            "{order}: output rule is tighter (30% vs 80%) and T2 fails prompt rule"
        );
    }

    // Case 2: prompt rule tighter (30% room vs 80% output room).
    // T1=(25,10), T2=(5,90, fails output!), T3=(10,50): smallest-first -> T3, best-fit -> T1.
    for (order, expect_idx) in [("smallest-first", 2), ("best-fit", 0)] {
        let engine = hosted_enforcing(&queue_spec(limits.clone(), order, Some(4000)));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        publish_reports(engine, &HashMap::from([(url, report_with(2, 7))]));

        let mut blocker = place_req(engine, &members, &t5, 0, None).expect("fills 1/1 request");
        blocker.sent(Side::Single);
        let q0 = held_ticket(place_req(engine, &members, &t25, 10, None), "T1 waits");
        let q1 = held_ticket(place_req(engine, &members, &t5, 90, None), "T2 waits");
        let q2 = held_ticket(place_req(engine, &members, &t10, 50, None), "T3 waits");
        let mut w0 = pin!(engine.turn(q0));
        let mut w1 = pin!(engine.turn(q1));
        let mut w2 = pin!(engine.turn(q2));

        blocker.ended(Side::Single, ok);
        let ready = [
            w0.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w1.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w2.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
        ];
        assert_eq!(
            ready,
            [expect_idx == 0, expect_idx == 1, expect_idx == 2],
            "{order}: prompt rule is tighter (30% vs 80%) and T2 fails output rule"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn best_fit_ranks_by_request_room_when_mixed_with_heavy_sent_requests_multiplier() {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t1 = vec![1_u32; 1];
    let t5 = vec![1_u32; 5];
    let t15 = vec![1_u32; 15];

    let limits = json!([{
        "limit": 100,
        "metrics": [
            { "name": "sent.requests", "multiplier": 20 },
            { "name": "request.prompt_tokens" }
        ]
    }]);
    let engine = hosted_enforcing(&queue_spec(limits, "best-fit", Some(4000)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let mut active = Vec::new();
    for _ in 0..5 {
        let mut p = place_req(engine, &members, &t1, 0, None).expect("fills 100/100");
        p.sent(Side::Single);
        active.push(p);
    }
    let q5 = held_ticket(place_req(engine, &members, &t5, 0, None), "5 waits");
    let q15 = held_ticket(place_req(engine, &members, &t15, 0, None), "15 waits");
    let mut w5 = pin!(engine.turn(q5));
    let mut w15 = pin!(engine.turn(q15));

    // Free 2 requests -> load 60, room 40: prompt 15 leaves 25 < prompt 5 leaving 35.
    for mut p in active.drain(..2) {
        p.ended(Side::Single, ok);
    }
    assert_eq!(
        w15.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "best-fit must pick prompt 15 (leaves 25) over prompt 5 (leaves 35)"
    );
    assert!(w5.as_mut().poll(&mut cx).is_pending());
    drop(active);
}

#[tokio::test(flavor = "current_thread")]
async fn report_only_request_rule_reopen_hysteresis_blocks_sized_queue_until_reopen() {
    let mut cx = Context::from_waker(Waker::noop());
    let t10 = vec![1_u32; 10];
    let limits = json!([
        { "limit": 10, "metrics": [{ "name": "sent.requests" }] },
        {
            "limit": 100,
            "reopen_at_percent": 50,
            "metrics": [
                { "name": "load.running", "multiplier": 10 },
                { "name": "request.prompt_tokens" }
            ]
        }
    ]);

    for order in ["first-fit", "best-fit", "smallest-first"] {
        let engine = hosted_enforcing(&queue_spec(limits.clone(), order, Some(4000)));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        // Cross ceiling (100) then drop to 80, still above reopen mark 50.
        publish_reports(engine, &HashMap::from([(url.clone(), report_with(10, 0))]));
        let q10 = held_ticket(
            place_req(engine, &members, &t10, 0, None),
            &format!("{order}: 10-token request waits while report rule is overloaded"),
        );
        let mut w10 = pin!(engine.turn(q10));
        publish_reports(engine, &HashMap::from([(url.clone(), report_with(8, 0))]));
        assert!(
            w10.as_mut().poll(&mut cx).is_pending(),
            "{order}: must stay queued at load 80 above reopen mark 50"
        );
        // Drop to 50 (at reopen mark): worker reopens with room 50 > 10.
        publish_reports(engine, &HashMap::from([(url, report_with(5, 0))]));
        assert_eq!(
            w10.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: wakes once load falls to reopen mark 50"
        );
        let p = place_req(engine, &members, &t10, 0, Some(q10))
            .expect("woken ticket places cleanly after reopen");
        drop(p);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn starvation_cap_preserved_across_all_three_orders_under_request_metrics() {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t60 = vec![1_u32; 60];
    let t30 = vec![1_u32; 30];
    let t1 = vec![1_u32; 1];

    let limits = json!([
        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 100, "metrics": [{ "name": "load.running", "multiplier": 15 }, { "name": "request.prompt_tokens" }] }
    ]);

    for order in ["first-fit", "best-fit", "smallest-first"] {
        let engine = hosted_enforcing(&queue_spec(limits.clone(), order, Some(30)));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        publish_reports(engine, &HashMap::from([(url, report_with(3, 0))]));

        let mut blocker = place_req(engine, &members, &t1, 0, None).expect("fills 1/1 request");
        blocker.sent(Side::Single);

        let q60 = held_ticket(place_req(engine, &members, &t60, 0, None), "head 60 waits");
        tokio::time::sleep(Duration::from_millis(45)).await;
        let q30 = held_ticket(place_req(engine, &members, &t30, 0, None), "tail 30 waits");
        let mut w60 = pin!(engine.turn(q60));
        let mut w30 = pin!(engine.turn(q30));

        blocker.ended(Side::Single, ok);
        assert_eq!(
            w60.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: starved head 60 must take the turn ahead of fitting 30"
        );
        assert!(
            w30.as_mut().poll(&mut cx).is_pending(),
            "{order}: smaller 30 must not overtake starved head 60"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn fifo_fallback_when_no_request_metric_or_token_metric_is_written() {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t60 = vec![1_u32; 60];
    let t30 = vec![1_u32; 30];
    let t50 = vec![1_u32; 50];
    let t1 = vec![1_u32; 1];

    let limits = json!([{
        "limit": 1,
        "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }]
    }]);

    // Without request.* or token metrics, first-fit and best-fit fall back to fifo (60 first),
    // while smallest-first falls back to prompt_tokens (30 first).
    for (order, expect_idx) in [("first-fit", 0), ("best-fit", 0), ("smallest-first", 1)] {
        let engine = hosted_enforcing(&queue_spec(limits.clone(), order, Some(4000)));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        publish_reports(engine, &HashMap::from([(url, report_with(0, 0))]));

        let mut blocker = place_req(engine, &members, &t1, 0, None).expect("fills 1/1 request");
        blocker.sent(Side::Single);

        let q0 = held_ticket(place_req(engine, &members, &t60, 0, None), "60 waits");
        let q1 = held_ticket(place_req(engine, &members, &t30, 0, None), "30 waits");
        let q2 = held_ticket(place_req(engine, &members, &t50, 0, None), "50 waits");
        let mut w0 = pin!(engine.turn(q0));
        let mut w1 = pin!(engine.turn(q1));
        let mut w2 = pin!(engine.turn(q2));

        blocker.ended(Side::Single, ok);
        let ready = [
            w0.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w1.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
            w2.as_mut().poll(&mut cx) == Poll::Ready(Turn::Now),
        ];
        assert_eq!(
            ready,
            [expect_idx == 0, expect_idx == 1, expect_idx == 2],
            "{order}: expected fallback ticket index {expect_idx}"
        );
    }
}

fn preempted_now(wait: &Preemptible) -> bool {
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = pin!(wait.preempted());
    matches!(fut.as_mut().poll(&mut cx), Poll::Ready(_))
}

fn preempt_spec(load_limits: Value, order: &str, sent_ttl_ms: Option<u32>) -> PolicySpec {
    let mut high = json!({
        "priority": -1,
        "size": 16,
        "timeout_ms": 5000,
        "can_preempt": true,
        "order": order,
    });
    if order != "fifo" {
        high["starvation_threshold_ms"] = json!(4000);
    }
    let low = json!({
        "priority": -11,
        "size": 16,
        "timeout_ms": 5000,
        "preemptible": "before_first_byte",
    });
    let mut profile = json!({
        "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
        "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
        "pick": "best"
    });
    if let Some(ttl) = sent_ttl_ms {
        profile["sent_ttl_ms"] = json!(ttl);
    }
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "default": profile },
        "admissions": {
            "batch": {
                "load_limits": { "single": load_limits },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [high, low]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid preempt spec")
}

#[tokio::test(flavor = "current_thread")]
async fn unusable_signal_capacity_excludes_worker_from_request_fit_and_measure_while_preserving_no_report_bypass(
) {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t10 = vec![1_u32; 10];
    let t50 = vec![1_u32; 50];

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "signals": { "cap": { "unit": "tokens", "max_age_ms": 60_000 } },
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": "signal.cap", "metrics": [{ "name": "request.prompt_tokens" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 16, "timeout_ms": 5000, "order": "fifo" }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid signal spec");

    let engine = hosted_enforcing(&doc);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let url = list[0].url().to_owned();

    // No-report bypass: before any report arrives, a 50-token request places cleanly.
    let mut blocker =
        place_req(engine, &members, &t50, 0, None).expect("unreported worker passes bypass");
    blocker.sent(Side::Single);

    let q = held_ticket(place_req(engine, &members, &t10, 0, None), "queued at 1/1");
    let mut w = pin!(engine.turn(q));
    assert!(w.as_mut().poll(&mut cx).is_pending());

    let report_cap = |cap: f64| {
        let mut r = report_with(0, 0);
        r.loads[0].values.push(NamedValue {
            name: "cap".into(),
            unit: "tokens".into(),
            value: cap,
            age_ms: None,
        });
        r
    };
    publish_reports(engine, &HashMap::from([(url.clone(), report_cap(0.0))]));
    blocker.ended(Side::Single, ok);

    assert!(
        w.as_mut().poll(&mut cx).is_pending(),
        "FIFO ticket must not wake when signal.cap == 0 excludes the only worker"
    );

    publish_reports(engine, &HashMap::from([(url, report_cap(100.0))]));
    assert_eq!(
        w.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "FIFO ticket wakes once signal.cap rises to 100"
    );
    let p = place_req(engine, &members, &t10, 0, Some(q)).expect("places after signal.cap > 0");
    drop(p);
}

#[tokio::test(flavor = "current_thread")]
async fn request_only_held_arrival_can_preempt_and_revalidates_before_evicting() {
    let ok = Outcome::reported(200, TransportClass::Ok);
    let t60 = vec![1_u32; 60];
    let t50 = vec![1_u32; 50];
    let limits = json!([{
        "limit": 100,
        "metrics": [{ "name": "sent.tokens" }, { "name": "request.prompt_tokens" }]
    }]);

    let place_band =
        |engine: &'static InProcess, members: &PublishedList, priority: i32, tokens: &[u32]| {
            engine.preemptible(|| {
                engine
                    .place(&PlaceRequest {
                        priority,
                        prompt: Prompt {
                            tokens: Some(tokens),
                            ..Prompt::NONE
                        },
                        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
                    })
                    .map(Placement::kept)
            })
        };

    // Case A: arrival held solely by request.prompt_tokens (lacking == 0) evicts preemptible 60-token booking.
    let engine = hosted_enforcing(&preempt_spec(limits.clone(), "fifo", None));
    let members = PublishedList::new(pool(1));
    let (low, wait) = place_band(engine, &members, -100, &t60);
    let (low, wait) = (low.expect("low 60 places"), wait.expect("listed"));
    let (high, _) = place_band(engine, &members, -5, &t50);
    assert!(matches!(high, Err(Unplaced::Held(_))), "50 held by room 40");
    assert!(
        preempted_now(&wait),
        "request-only deficit with lacking == 0 must preempt releasable 60-token booking"
    );
    drop((low, wait));

    // Case B: concurrent room release between serves and holds cancels eviction on revalidation.
    let engine = hosted_enforcing(&preempt_spec(limits.clone(), "fifo", None));
    let members = PublishedList::new(pool(2));
    let (low0, wait0) = place_band(engine, &members, -100, &t60);
    let (low0, wait0) = (low0.expect("w0 60 places"), wait0.expect("listed"));
    let (other, _) = place_band(engine, &members, -5, &t60);
    let mut other = other.expect("w1 60 places");
    other.sent(Side::Single);
    at_the_put_out_look(move || {
        other.ended(Side::Single, ok);
    });
    let (high, _) = place_band(engine, &members, -5, &t50);
    assert!(matches!(high, Err(Unplaced::Held(_))), "initially held");
    assert!(
        !preempted_now(&wait0),
        "revalidation must not evict once another worker freed room for the request charge"
    );
    drop((low0, wait0));

    // Case C: finite sent_ttl_ms after dispatch is non-releasable, so eviction must not fire.
    let engine = hosted_enforcing(&preempt_spec(limits, "fifo", Some(60_000)));
    let members = PublishedList::new(pool(1));
    let (low, wait) = place_band(engine, &members, -100, &t60);
    let (mut low, wait) = (low.expect("low 60 places"), wait.expect("listed"));
    low.sent(Side::Single);
    let (high, _) = place_band(engine, &members, -5, &t50);
    assert!(matches!(high, Err(Unplaced::Held(_))), "50 held by room 40");
    assert!(
        !preempted_now(&wait),
        "non-releasable dispatched TTL booking must not be evicted for a request-only deficit"
    );
    drop((low, wait));
}

#[tokio::test(flavor = "current_thread")]
async fn non_sized_request_orders_preempt_by_request_charge_without_send_fit() {
    let t40 = vec![1_u32; 40];
    let t50 = vec![1_u32; 50];
    let t60 = vec![1_u32; 60];
    let limits = json!([{
        "limit": 100,
        "reopen_at_percent": 100,
        "metrics": [{ "name": "sent.tokens" }, { "name": "request.max_output_tokens" }]
    }]);

    // Part A: reopens path — eviction leaves 60 tokens; (prompt=50, output=5) fits request charge
    // (60 + 5 < 100) even though 60 + 50 > 100 fails prospective send-size.
    for (order, expect_evict) in [
        ("fifo", true),
        ("smallest-first", true),
        ("tenant-fair", true),
        ("first-fit", false),
    ] {
        let doc = preempt_spec(limits.clone(), order, None);
        let catalog = StageRegistry::builtin()
            .holding_requests()
            .stating_tenants();
        let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let members = PublishedList::new(pool(1));
        let ask = |priority: i32, tokens: &[u32], output: u32, tenant: Option<&str>| {
            engine.preemptible(|| {
                engine
                    .place(&PlaceRequest {
                        priority,
                        tenant,
                        prompt: Prompt {
                            tokens: Some(tokens),
                            ..Prompt::NONE
                        },
                        max_output_tokens: output,
                        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
                    })
                    .map(Placement::kept)
            })
        };
        let stays = ask(-5, &t60, 0, Some("a")).0.expect("60 stays");
        let (victim, wait) = ask(-100, &t40, 0, Some("b"));
        let (victim, wait) = (victim.expect("40 fills 100/100"), wait.expect("listed"));
        let (arrival, _) = ask(-5, &t50, 5, Some("c"));
        assert!(matches!(arrival, Err(Unplaced::Held(_))), "{order}: held");
        assert_eq!(
            preempted_now(&wait),
            expect_evict,
            "{order}: expected eviction={expect_evict} for prompt=50, output=5 with 60 remaining"
        );
        drop((stays, victim, wait));
    }

    // Part B: untaken() path on a pair with FIFO — prefill is full (lacking), decode is open at
    // 60/100 on sent.tokens + request.max_output_tokens. Decode already fits output=5 (< 40),
    // so untaken() must not reject 60 + 50 > 100 and preemption of the prefill victim must succeed.
    let mut pair_doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
    let mut v = serde_json::to_value(&pair_doc).expect("value");
    v["admissions"] = json!({
        "batch": {
            "load_limits": {
                "prefill": [{ "limit": 1, "reopen_at_percent": 100, "metrics": [{ "name": "sent.requests" }] }],
                "decode": [{ "limit": 100, "reopen_at_percent": 100, "metrics": [{ "name": "sent.tokens" }, { "name": "request.max_output_tokens" }] }]
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [
                    { "priority": -1, "size": 16, "timeout_ms": 5000, "can_preempt": true, "order": "fifo" },
                    { "priority": -11, "size": 16, "timeout_ms": 5000, "preemptible": "before_first_byte" }
                ]
            }
        }
    });
    v["bindings"][0]["admission"] = json!("batch");
    pair_doc = serde_json::from_value(v).expect("pair spec");
    let engine = hosted_enforcing(&pair_doc);
    let published = [
        PublishedList::new(side("prefill", WorkerType::Prefill, 2)),
        PublishedList::new(side("decode", WorkerType::Decode, 1)),
    ];
    let classes = PartnerClasses::number(1, [[0_u32].as_slice(); 2]);
    let ask_pair = |priority: i32, tokens: &[u32], output: u32| {
        engine.preemptible(|| {
            engine
                .place(&PlaceRequest {
                    priority,
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    max_output_tokens: output,
                    ..PlaceRequest::of(MODEL, WorkerLists::Pair(paired(&published, &classes)))
                })
                .map(Placement::kept)
        })
    };
    let stays = ask_pair(-5, &t50, 0)
        .0
        .expect("fills prefill 0 + 50 decode");
    let (victim, wait) = ask_pair(-100, &[1_u32; 10], 0);
    let (victim, wait) = (
        victim.expect("fills prefill 1 + 10 decode (60/100)"),
        wait.expect("listed"),
    );
    let (arrival, _) = ask_pair(-5, &t50, 5);
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "prefills full");
    assert!(
        preempted_now(&wait),
        "FIFO pair preemption must check only output=5 < 40 on open decode, not 60 + 50 > 100"
    );
    drop((stays, victim, wait));
}

#[tokio::test(flavor = "current_thread")]
async fn fifo_ticket_does_not_strand_when_restated_of_added_overlaps_release_room_publish() {
    use std::sync::Barrier;

    let mut cx = Context::from_waker(Waker::noop());
    let t60 = vec![1_u32; 60];
    let t50 = vec![1_u32; 50];
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [{ "name": "sent.tokens" }, { "name": "request.prompt_tokens" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 16, "timeout_ms": 5000, "order": "fifo" }]
                }
            },
            "other": {
                "load_limits": {
                    "single": [{ "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "other-model" }, "profile": "default", "admission": "other" },
            { "match": { "model": "*" }, "profile": "default", "admission": "batch" }
        ]
    }))
    .expect("valid two-admission spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let members = PublishedList::new(pool(1));

    let blocker = place_req(engine, &members, &t60, 0, None).expect("60 tokens places (room 40)");
    let worker_id = blocker.id();

    let q = held_ticket(
        place_req(engine, &members, &t50, 0, None),
        "50 waits in FIFO when room is 40",
    );
    let mut w = pin!(engine.turn(q));
    assert!(w.as_mut().poll(&mut cx).is_pending());

    let start_restate = Arc::new(Barrier::new(2));
    let in_look = Arc::new(Barrier::new(2));
    let go_look = Arc::new(Barrier::new(2));
    let (start_bg, in_bg, go_bg) = (
        Arc::clone(&start_restate),
        Arc::clone(&in_look),
        Arc::clone(&go_look),
    );
    let handle = std::thread::spawn(move || {
        at_the_put_out_look(move || {
            in_bg.wait();
            go_bg.wait();
        });
        start_bg.wait();
        let _guard = InProcess::in_flight_guard_added(engine, worker_id, 0, None);
    });

    at_the_room_stored(move || {
        start_restate.wait();
        in_look.wait();
    });

    // Release 60 tokens: store_rooms raises room 40 -> 100, then restated_of_added opens an odd
    // turn before mark_sizing_dirty / resized, so release wake consumes owes during the odd turn.
    drop(blocker);
    assert!(
        w.as_mut().poll(&mut cx).is_pending(),
        "ticket stays pending while concurrent restated_of_added holds odd turn"
    );

    go_look.wait();
    handle.join().expect("restated_of_added thread");

    assert_eq!(
        w.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "FIFO ticket must wake once restated_of_added finishes instead of stranding until timeout"
    );
    let placed = place_req(engine, &members, &t50, 0, Some(q))
        .expect("woken FIFO ticket must place after room restored");
    drop(placed);
}

#[tokio::test(flavor = "current_thread")]
async fn fifo_does_not_wake_infeasible_ticket_on_large_pool_frontier_overflow() {
    let mut cx = Context::from_waker(Waker::noop());
    let doc = queue_spec(
        json!([
            { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 100, "metrics": [{ "name": "load.queued", "multiplier": 5 }, { "name": "request.prompt_tokens" }] },
            { "limit": 100, "metrics": [{ "name": "load.running", "multiplier": 5 }, { "name": "request.max_output_tokens" }] }
        ]),
        "fifo",
        None,
    );
    let engine = hosted_enforcing(&doc);
    let workers = pool(80);
    let members = PublishedList::new(Arc::clone(&workers));
    // 12 distinct Pareto points (90 - 5*i, 10 + 5*i) overflow FRONTIER_CAP (8); max sum is 100.
    let mut loads = HashMap::with_capacity(80);
    for (i, w) in workers.iter().enumerate() {
        let (q, run) = if i < 12 {
            (2 + i as i32, 18 - i as i32)
        } else {
            (18, 18)
        };
        loads.insert(w.url().to_owned(), report_with(run, q));
    }
    publish_reports(engine, &loads);
    let prime = place_req(engine, &members, &[1_u32], 1, None).expect("small prime staffs pool");
    drop(prime);

    let t55 = vec![1_u32; 55];
    let q = held_ticket(
        place_req(engine, &members, &t55, 55, None),
        "(55, 55) must wait in FIFO when no single worker has >55 on both rules",
    );
    let mut w = pin!(engine.turn(q));
    assert!(
        w.as_mut().poll(&mut cx).is_pending(),
        "FIFO must not wake (55, 55) across frontier overflow"
    );

    // Raise worker 12 from (10, 10) to (15, 15) to trigger a FIFO wake pass while still infeasible.
    loads.insert(workers[12].url().to_owned(), report_with(17, 17));
    publish_reports(engine, &loads);
    assert!(
        w.as_mut().poll(&mut cx).is_pending(),
        "FIFO ticket stays pending on wake pass while no single worker fits (55, 55)"
    );

    // Give worker 15 (70, 70) room: FIFO wakes and places cleanly.
    loads.insert(workers[15].url().to_owned(), report_with(6, 6));
    publish_reports(engine, &loads);
    assert_eq!(
        w.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "FIFO must wake once a single worker can serve (55, 55)"
    );
    let placed = place_req(engine, &members, &t55, 55, Some(q))
        .expect("woken FIFO ticket must place on worker 15");
    drop(placed);
}
