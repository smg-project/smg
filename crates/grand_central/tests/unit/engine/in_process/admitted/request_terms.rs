use std::{collections::HashMap, num::NonZeroU32, sync::Arc, time::Instant};

use serde_json::{json, Value};
use smg_worker::{
    load::state::one_rank_load_reqs_only,
    worker::{NamedValue, WorkerLoadResponse, WorkerType},
};

use super::{paired, pool, request, side};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::ShedReason,
        decision_engine::DecisionEngine,
        in_process::{
            lists::PublishedList,
            task::tests::{publish_reports, MODEL},
            InProcess, WorkerLists,
        },
        PartnerClasses, PlaceRequest, Prompt, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::lease::Side,
};

fn cap_spec(admission: Value, signals: Value) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "signals": signals,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": { "batch": admission },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid policy spec")
}

fn hosted_with(document: &PolicySpec, catalog: &StageRegistry) -> &'static InProcess {
    let applied = AppliedSpec::validate_in(document, catalog, &[]).expect("spec validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn report_with(running: i32, waiting: i32) -> WorkerLoadResponse {
    let mut report = one_rank_load_reqs_only(waiting, 0.0, 0.0);
    report.loads[0].num_running_reqs = running;
    report
}

fn sized_req<'a>(
    members: &'a PublishedList,
    tokens: &'a [u32],
    max_output_tokens: u32,
    priority: i32,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens: (!tokens.is_empty()).then_some(tokens),
            ..Prompt::NONE
        },
        max_output_tokens,
        ..request(priority, 0, WorkerLists::Single(members.lent()))
    }
}

#[test]
fn request_prompt_and_output_tokens_divert_and_refuse_without_latching_worker_overload() {
    let doc = cap_spec(
        json!({
            "load_limits": {
                "single": [{
                    "limit": 1000,
                    "metrics": [
                        { "name": "load.running", "multiplier": 100 },
                        { "name": "request.prompt_tokens" },
                        { "name": "request.max_output_tokens" }
                    ]
                }]
            }
        }),
        json!({}),
    );
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let reports = HashMap::from([
        (list[0].url().to_owned(), report_with(5, 0)),
        (list[1].url().to_owned(), report_with(0, 3)),
    ]);
    publish_reports(engine, &reports);

    let small_tokens = vec![1_u32; 100];
    let exact_edge_tokens = vec![1_u32; 490];
    let just_under_tokens = vec![1_u32; 489];
    let too_big_tokens = vec![1_u32; 1100];

    let p = engine
        .place(&sized_req(&members, &small_tokens, 10, 0))
        .expect("500 + 100 + 10 < 1000 fits worker 0");
    assert!(Arc::ptr_eq(&p.worker, &list[0]));

    let p = engine
        .place(&sized_req(&members, &just_under_tokens, 10, 0))
        .expect("500 + 489 + 10 = 999 < 1000 still fits worker 0");
    assert!(Arc::ptr_eq(&p.worker, &list[0]));

    let p = engine
        .place(&sized_req(&members, &exact_edge_tokens, 10, 0))
        .expect("500 + 490 + 10 == 1000 reaches worker 0 ceiling and diverts to worker 1");
    assert!(Arc::ptr_eq(&p.worker, &list[1]));

    let p = engine
        .place(&sized_req(&members, &small_tokens, 400, 0))
        .expect("500 + 100 + 400 == 1000 diverts by max_output_tokens to worker 1");
    assert!(Arc::ptr_eq(&p.worker, &list[1]));

    let p = engine
        .place(&sized_req(&members, &small_tokens, 0, 0))
        .expect("unstated max_output_tokens reads zero and fits worker 0");
    assert!(Arc::ptr_eq(&p.worker, &list[0]));

    let refused = engine.place(&sized_req(&members, &too_big_tokens, 0, 0));
    assert!(
        matches!(
            refused,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "request exceeding every worker must shed: {refused:?}"
    );

    let p = engine
        .place(&sized_req(&members, &small_tokens, 10, 0))
        .expect("oversized refusal must not latch worker 0 overloaded");
    assert!(Arc::ptr_eq(&p.worker, &list[0]));
}

#[test]
fn request_prompt_tokens_combines_with_live_sent_tokens_and_reopens_on_end() {
    let doc = cap_spec(
        json!({
            "load_limits": {
                "single": [{
                    "limit": 1000,
                    "metrics": [
                        { "name": "sent.tokens" },
                        { "name": "request.prompt_tokens" }
                    ]
                }]
            }
        }),
        json!({}),
    );
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens_600 = vec![1_u32; 600];
    let tokens_500 = vec![1_u32; 500];
    let tokens_300 = vec![1_u32; 300];

    let mut first = engine
        .place(&sized_req(&members, &tokens_600, 0, 0))
        .expect("600 < 1000");
    first.sent(Side::Single);

    let over = engine.place(&sized_req(&members, &tokens_500, 0, 0));
    assert!(
        matches!(
            over,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "600 live sent + 500 request >= 1000 must shed: {over:?}"
    );

    let mut fits = engine
        .place(&sized_req(&members, &tokens_300, 0, 0))
        .expect("600 live sent + 300 request = 900 < 1000 fits");
    fits.sent(Side::Single);

    drop(first);
    let mut after_end = engine
        .place(&sized_req(&members, &tokens_500, 0, 0))
        .expect("after 600 completes, 300 live + 500 request = 800 < 1000 fits");
    after_end.sent(Side::Single);
    drop((fits, after_end));
}

#[test]
fn request_prompt_tokens_honors_headroom_multiplier_and_per_worker_signal_limit() {
    let doc = cap_spec(
        json!({
            "load_limits": {
                "single": [{
                    "limit": "signal.kv_cap",
                    "headroom_percent": 10,
                    "metrics": [
                        { "name": "request.prompt_tokens", "multiplier": 2 }
                    ]
                }]
            }
        }),
        json!({
            "kv_cap": { "unit": "tokens", "max_age_ms": 60_000 }
        }),
    );
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let with_cap = |cap: f64, waiting: i32| {
        let mut r = report_with(0, waiting);
        r.loads[0].values = vec![NamedValue {
            name: "kv_cap".into(),
            unit: "tokens".into(),
            value: cap,
            age_ms: None,
        }];
        r
    };
    let reports = HashMap::from([
        (list[0].url().to_owned(), with_cap(1000.0, 0)),
        (list[1].url().to_owned(), with_cap(2000.0, 3)),
    ]);
    publish_reports(engine, &reports);

    let tokens_400 = vec![1_u32; 400];
    let tokens_450 = vec![1_u32; 450];
    let tokens_900 = vec![1_u32; 900];

    let p = engine
        .place(&sized_req(&members, &tokens_400, 0, 0))
        .expect("400 * 2 = 800 < 900 fits worker 0");
    assert!(Arc::ptr_eq(&p.worker, &list[0]));

    let p = engine
        .place(&sized_req(&members, &tokens_450, 0, 0))
        .expect("450 * 2 = 900 reaches worker 0 ceiling (900) and diverts to worker 1 (1800)");
    assert!(Arc::ptr_eq(&p.worker, &list[1]));

    let refused = engine.place(&sized_req(&members, &tokens_900, 0, 0));
    assert!(
        matches!(
            refused,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "900 * 2 = 1800 reaches worker 1 ceiling (1800): {refused:?}"
    );
}

#[test]
fn request_prompt_and_output_tokens_evaluate_independently_per_pair_role() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            },
            "d": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": {
            "pair_cap": {
                "load_limits": {
                    "prefill": [{
                        "limit": 1000,
                        "metrics": [
                            { "name": "load.running", "multiplier": 100 },
                            { "name": "request.prompt_tokens" }
                        ]
                    }],
                    "decode": [{
                        "limit": 1000,
                        "metrics": [
                            { "name": "load.running", "multiplier": 100 },
                            { "name": "request.max_output_tokens" }
                        ]
                    }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "d" },
            "admission": "pair_cap"
        }]
    }))
    .expect("valid pair spec");
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let reports = HashMap::from([
        (prefills[0].url().to_owned(), report_with(6, 0)),
        (prefills[1].url().to_owned(), report_with(0, 3)),
        (decodes[0].url().to_owned(), report_with(6, 0)),
        (decodes[1].url().to_owned(), report_with(0, 3)),
    ]);
    publish_reports(engine, &reports);

    let place_pair = |text: &str, max_output_tokens: u32| {
        let req = PlaceRequest {
            prompt: Prompt {
                text: Some(text),
                ..Prompt::NONE
            },
            max_output_tokens,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(paired(&published, &classes)))
        };
        let placed = engine.place(&req)?;
        Ok::<_, Unplaced>((
            Arc::clone(&placed.worker),
            Arc::clone(placed.decode.as_ref().expect("decode")),
        ))
    };

    let long_text = "abcd".repeat(500);
    let (pre, dec) = place_pair(&long_text, 100).expect("prefill diverts to 1, decode stays on 0");
    assert!(Arc::ptr_eq(&pre, &prefills[1]));
    assert!(Arc::ptr_eq(&dec, &decodes[0]));

    let (pre, dec) = place_pair("abcd", 500).expect("prefill stays on 0, decode diverts to 1");
    assert!(Arc::ptr_eq(&pre, &prefills[0]));
    assert!(Arc::ptr_eq(&dec, &decodes[1]));
}

#[test]
fn request_prompt_tokens_honors_band_reserved_share_and_unreported_and_share_under_one() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 1 } },
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": {
            "batch": {
                "share": 0.5,
                "load_limits": {
                    "single": [{
                        "limit": 1000,
                        "metrics": [
                            { "name": "load.running", "multiplier": 100 },
                            { "name": "sent.tokens" },
                            { "name": "request.prompt_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 1000 },
                        { "priority": -100, "size": 4, "timeout_ms": 1000, "limit_percent": 70 }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid spec");
    let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens_600 = vec![1_u32; 600];

    let unreported = engine
        .place(&sized_req(&members, &tokens_600, 0, 1))
        .expect("unreported worker passes report-reading rule");
    drop(unreported);

    let reports = HashMap::from([
        (list[0].url().to_owned(), report_with(2, 0)),
        (list[1].url().to_owned(), report_with(0, 3)),
    ]);
    publish_reports(engine, &reports);

    let p_high = engine
        .place(&sized_req(&members, &tokens_600, 0, 0))
        .expect("high band: 200 + 600 = 800 < 1000 fits worker 0 even with share 0.5");
    assert!(Arc::ptr_eq(&p_high.worker, &list[0]));

    let p_low = engine
        .place(&sized_req(&members, &tokens_600, 0, -100))
        .expect(
        "low band ceiling is 700: worker 0 (200 + 600 >= 700) diverts to worker 1 (0 + 600 < 700)",
    );
    assert!(Arc::ptr_eq(&p_low.worker, &list[1]));

    let auto_doc = cap_spec(
        json!({
            "load_limits": {
                "single": [{
                    "limit": 1000,
                    "metrics": [
                        { "name": "sent.tokens" },
                        { "name": "request.prompt_tokens" }
                    ]
                }]
            }
        }),
        json!({}),
    );
    let stating = StageRegistry::builtin().stating_hosts();
    let auto_engine = hosted_with(&auto_doc, &stating);
    auto_engine.set_hosts(NonZeroU32::new(4).expect("4 hosts"));
    auto_engine.sweep(Instant::now());
    assert!(!auto_engine.awaits_hosts());
    let auto_list = pool(1);
    let auto_members = PublishedList::new(Arc::clone(&auto_list));
    let p_idle = auto_engine
        .place(&sized_req(&auto_members, &tokens_600, 0, 0))
        .expect("idle worker under 4 gateways still fits 600 < 1000");
    assert!(Arc::ptr_eq(&p_idle.worker, &auto_list[0]));
}

#[test]
fn request_room_respects_gateway_share_for_existing_sends_and_leaves_request_unscaled() {
    let fixed_doc = cap_spec(
        json!({
            "share": 0.5,
            "load_limits": {
                "single": [{
                    "limit": 1000,
                    "metrics": [
                        { "name": "sent.tokens" },
                        { "name": "request.prompt_tokens" }
                    ]
                }]
            }
        }),
        json!({}),
    );
    let engine = hosted_with(&fixed_doc, &StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let reports = HashMap::from([
        (list[0].url().to_owned(), report_with(0, 0)),
        (list[1].url().to_owned(), report_with(0, 3)),
    ]);
    publish_reports(engine, &reports);

    let tokens_400 = vec![1_u32; 400];
    let tokens_250 = vec![1_u32; 250];
    let tokens_150 = vec![1_u32; 150];

    let mut held = engine
        .place(&sized_req(&members, &tokens_400, 0, 0))
        .expect("400 local tokens fit empty worker 0");
    assert!(Arc::ptr_eq(&held.worker, &list[0]));
    held.sent(Side::Single);

    let diverted = engine
        .place(&sized_req(&members, &tokens_250, 0, 0))
        .expect("share 0.5 makes 400 local tokens effective 800; 800 + 250 >= 1000 diverts");
    assert!(
        Arc::ptr_eq(&diverted.worker, &list[1]),
        "share 0.5 with 400 sent tokens must divert 250-token request to worker 1"
    );

    let fits = engine
        .place(&sized_req(&members, &tokens_150, 0, 0))
        .expect("800 + 150 = 950 < 1000 still fits worker 0");
    assert!(Arc::ptr_eq(&fits.worker, &list[0]));
    drop((held, diverted, fits));

    let auto_doc = cap_spec(
        json!({
            "load_limits": {
                "single": [{
                    "limit": 1000,
                    "metrics": [
                        { "name": "sent.tokens" },
                        { "name": "request.prompt_tokens" }
                    ]
                }]
            }
        }),
        json!({}),
    );
    let stating = StageRegistry::builtin().stating_hosts();
    let auto_engine = hosted_with(&auto_doc, &stating);
    auto_engine.set_hosts(NonZeroU32::new(2).expect("2 hosts"));
    auto_engine.sweep(Instant::now());
    assert!(!auto_engine.awaits_hosts());
    let auto_list = pool(2);
    let auto_members = PublishedList::new(Arc::clone(&auto_list));
    let auto_reports = HashMap::from([
        (auto_list[0].url().to_owned(), report_with(0, 0)),
        (auto_list[1].url().to_owned(), report_with(0, 3)),
    ]);
    publish_reports(auto_engine, &auto_reports);

    let mut held = auto_engine
        .place(&sized_req(&auto_members, &tokens_400, 0, 0))
        .expect("400 local tokens fit empty worker 0");
    assert!(Arc::ptr_eq(&held.worker, &auto_list[0]));
    held.sent(Side::Single);

    let diverted = auto_engine
        .place(&sized_req(&auto_members, &tokens_250, 0, 0))
        .expect(
            "auto share 2 hosts makes 400 local tokens effective 800; 800 + 250 >= 1000 diverts",
        );
    assert!(
        Arc::ptr_eq(&diverted.worker, &auto_list[1]),
        "auto share 2 hosts with 400 sent tokens must divert 250-token request to worker 1"
    );
    drop((held, diverted));
}

#[tokio::test(flavor = "current_thread")]
async fn enforced_first_fit_and_best_fit_queues_honor_request_metrics() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{Ticket, Turn},
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let make_engine = |order: &str| {
        let doc = cap_spec(
            json!({
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [
                            { "name": "sent.requests", "multiplier": 10 },
                            { "name": "request.max_output_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 4000,
                        "order": order
                    }]
                }
            }),
            json!({}),
        );
        let catalog = StageRegistry::builtin().holding_requests();
        hosted_with(&doc, &catalog)
    };
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());

    let first_fit = make_engine("first-fit");
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |engine: &'static InProcess,
                 members: &PublishedList,
                 max_out: u32,
                 ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                ticket,
                max_output_tokens: max_out,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    let mut active = Vec::new();
    for _ in 0..10 {
        let mut p = place(first_fit, &members, 0, None).expect("fills worker to 100/100");
        p.sent(Side::Single);
        active.push(p);
    }
    let Err(Unplaced::Held(t60)) = place(first_fit, &members, 60, None) else {
        panic!("60-token answer must wait while full");
    };
    let Err(Unplaced::Held(t30)) = place(first_fit, &members, 30, None) else {
        panic!("30-token answer must wait while full");
    };
    let mut placed30 = {
        let mut wait60 = pin!(first_fit.turn(t60));
        let mut wait30 = pin!(first_fit.turn(t30));
        assert!(wait60.as_mut().poll(&mut cx).is_pending());
        assert!(wait30.as_mut().poll(&mut cx).is_pending());

        for mut p in active.drain(..5) {
            p.ended(Side::Single, ok);
        }
        assert!(
            wait60.as_mut().poll(&mut cx).is_pending(),
            "first-fit must not wake 60-token answer when only 50 room is free"
        );
        assert_eq!(
            wait30.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "first-fit must wake fitting 30-token answer"
        );
        place(first_fit, &members, 30, Some(t30)).expect("30-token answer places")
    };
    placed30.sent(Side::Single);
    let mut persistent_check = place(first_fit, &members, 30, None)
        .expect("output cap does not add to persistent load: 60 + 30 < 100 fits");
    persistent_check.sent(Side::Single);
    assert!(matches!(
        place(first_fit, &members, 30, None),
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
    drop((active, placed30, persistent_check));

    let best_fit_doc = cap_spec(
        json!({
            "load_limits": {
                "single": [{
                    "limit": 100,
                    "metrics": [
                        { "name": "sent.tokens" },
                        { "name": "request.max_output_tokens" }
                    ]
                }]
            },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{
                    "priority": -1,
                    "size": 8,
                    "timeout_ms": 5000,
                    "starvation_threshold_ms": 4000,
                    "order": "best-fit"
                }]
            }
        }),
        json!({}),
    );
    let best_fit = hosted_with(&best_fit_doc, &StageRegistry::builtin().holding_requests());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens50 = vec![1_u32; 50];
    let tokens5 = vec![1_u32; 5];
    let place_tok = |tokens: &[u32], max_out: u32, ticket: Option<Ticket>| {
        best_fit
            .place(&PlaceRequest {
                priority: -100,
                ticket,
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                max_output_tokens: max_out,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    let mut a = place_tok(&tokens50, 0, None).expect("first 50 tokens");
    a.sent(Side::Single);
    let mut b = place_tok(&tokens50, 0, None).expect("second 50 tokens fill 100/100");
    b.sent(Side::Single);
    let Err(Unplaced::Held(t60)) = place_tok(&tokens5, 60, None) else {
        panic!("60-token answer must wait while full");
    };
    let Err(Unplaced::Held(t20)) = place_tok(&tokens5, 20, None) else {
        panic!("20-token answer must wait while full");
    };
    let Err(Unplaced::Held(t40)) = place_tok(&tokens5, 40, None) else {
        panic!("40-token answer must wait while full");
    };
    let mut wait60 = pin!(best_fit.turn(t60));
    let mut wait20 = pin!(best_fit.turn(t20));
    let mut wait40 = pin!(best_fit.turn(t40));
    assert!(wait60.as_mut().poll(&mut cx).is_pending());
    assert!(wait20.as_mut().poll(&mut cx).is_pending());
    assert!(wait40.as_mut().poll(&mut cx).is_pending());

    a.ended(Side::Single, ok);
    assert!(
        wait60.as_mut().poll(&mut cx).is_pending(),
        "best-fit must not wake 60-token answer when only 50 room is free"
    );
    assert!(
        wait20.as_mut().poll(&mut cx).is_pending(),
        "best-fit must prefer tighter 40-token answer over 20-token answer"
    );
    assert_eq!(
        wait40.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "best-fit must wake 40-token answer first"
    );
    let mut placed40 = place_tok(&tokens5, 40, Some(t40)).expect("40-token answer places");
    placed40.sent(Side::Single);
    drop((a, b, placed40));
}

#[tokio::test(flavor = "current_thread")]
async fn fractional_share_mixed_send_and_request_rule_admits_fitting_ticket_in_first_fit_and_best_fit(
) {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{Ticket, Turn},
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let tokens40 = vec![1_u32; 40];
    let tokens30 = vec![1_u32; 30];
    let tokens10 = vec![1_u32; 10];
    let tokens5 = vec![1_u32; 5];

    for order in ["first-fit", "best-fit"] {
        let doc = cap_spec(
            json!({
                "share": 0.5,
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "request.max_output_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 4000,
                        "order": order
                    }]
                }
            }),
            json!({}),
        );
        let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place_tok = |tokens: &[u32], max_out: u32, ticket: Option<Ticket>| {
            engine
                .place(&PlaceRequest {
                    priority: -100,
                    ticket,
                    prompt: Prompt {
                        tokens: Some(tokens),
                        ..Prompt::NONE
                    },
                    max_output_tokens: max_out,
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
                })
                .map(Placement::kept)
        };

        let mut a = place_tok(&tokens40, 0, None).expect("40 tokens fit under share 0.5 (80/100)");
        a.sent(Side::Single);
        let mut b = place_tok(&tokens10, 0, None).expect("10 more tokens fill 50/50 share ceiling");
        b.sent(Side::Single);

        let Err(Unplaced::Held(t_over)) = place_tok(&tokens5, 25, None) else {
            panic!("{order}: 25-token output head must wait while full");
        };
        let Err(Unplaced::Held(t_fit)) = place_tok(&tokens30, 5, None) else {
            panic!("{order}: fitting 30-prompt/5-output ticket must wait while full");
        };
        let mut placed_fit = {
            let mut wait_over = pin!(engine.turn(t_over));
            let mut wait_fit = pin!(engine.turn(t_fit));
            assert!(wait_over.as_mut().poll(&mut cx).is_pending());
            assert!(wait_fit.as_mut().poll(&mut cx).is_pending());

            b.ended(Side::Single, ok);
            assert!(
                wait_over.as_mut().poll(&mut cx).is_pending(),
                "{order}: 25-token output exceeds share-adjusted room 20"
            );
            assert_eq!(
                wait_fit.as_mut().poll(&mut cx),
                Poll::Ready(Turn::Now),
                "{order}: 30-prompt/5-output ticket satisfies 80+5<100 and 40+30<=100"
            );
            place_tok(&tokens30, 5, Some(t_fit)).expect("fitting ticket places after turn")
        };
        placed_fit.sent(Side::Single);
        drop((a, b, placed_fit));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn best_fit_selects_tightest_rule_from_roomiest_member_mark_with_different_worker_caps() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{Ticket, Turn},
        tracking::Placement,
    };

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "signals": {
            "tok_cap": { "unit": "tokens", "max_age_ms": 60_000 }
        },
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best",
                "sent_report_delay_ms": 60_000
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": "signal.tok_cap", "metrics": [{ "name": "sent.tokens" }] }
                    ]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 4000,
                        "order": "best-fit"
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid policy spec");
    let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let with_cap = |cap: f64, waiting: i32| {
        let mut r = report_with(0, waiting);
        r.loads[0].values = vec![NamedValue {
            name: "tok_cap".into(),
            unit: "tokens".into(),
            value: cap,
            age_ms: None,
        }];
        r
    };
    publish_reports(
        engine,
        &HashMap::from([
            (list[0].url().to_owned(), with_cap(60.0, 0)),
            (list[1].url().to_owned(), with_cap(1.0, 1)),
        ]),
    );

    let place_tok = |tokens: &[u32], ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                ticket,
                prompt: Prompt {
                    tokens: (!tokens.is_empty()).then_some(tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    let mut cx = Context::from_waker(Waker::noop());

    // Fill w0 to 60/60 tokens (1/2 reqs) and w1 to 1/1 tokens (1/2 reqs).
    let mut p0 = place_tok(&vec![1_u32; 60], None).expect("w0 fills initial 60-token cap");
    assert!(Arc::ptr_eq(&p0.worker, &list[0]));
    p0.sent(Side::Single);
    let mut p1 = place_tok(&[1_u32; 1], None).expect("w1 fills initial 1-token cap");
    assert!(Arc::ptr_eq(&p1.worker, &list[1]));
    p1.sent(Side::Single);

    let Err(Unplaced::Held(t1)) = place_tok(&[1_u32; 2], None) else {
        panic!("2-token prompt must wait while full");
    };
    let Err(Unplaced::Held(t2)) = place_tok(&[1_u32; 4], None) else {
        panic!("4-token prompt must wait while full");
    };
    let Err(Unplaced::Held(t3)) = place_tok(&[1_u32; 8], None) else {
        panic!("8-token prompt must wait while full");
    };

    let mut wait1 = pin!(engine.turn(t1));
    let mut wait2 = pin!(engine.turn(t2));
    let mut wait3 = pin!(engine.turn(t3));
    assert!(wait1.as_mut().poll(&mut cx).is_pending());
    assert!(wait2.as_mut().poll(&mut cx).is_pending());
    assert!(wait3.as_mut().poll(&mut cx).is_pending());

    // Raise caps to 100 (40/100 = 40% free) and 10 (9/10 = 90% free); both have 1/2 = 50% reqs free.
    // Tokens rule (40%) is tighter than requests (50%), so best-fit must wake 8- and 4-token prompts.
    publish_reports(
        engine,
        &HashMap::from([
            (list[0].url().to_owned(), with_cap(100.0, 0)),
            (list[1].url().to_owned(), with_cap(10.0, 1)),
        ]),
    );
    assert_eq!(
        wait3.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "tokens rule (40/100 = 40%) is tighter than requests (1/2 = 50%), so best-fit picks 8-token prompt first"
    );
    assert_eq!(
        wait2.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "second turn goes to 4-token prompt over 2-token prompt"
    );
    assert!(
        wait1.as_mut().poll(&mut cx).is_pending(),
        "smallest 2-token prompt stays queued once both request slots are taken"
    );
    drop((p0, p1));
}

#[tokio::test(flavor = "current_thread")]
async fn first_fit_uncapped_ticket_waits_while_mixed_rule_room_invalidated_between_turn_and_rejudged(
) {
    use std::{
        future::Future,
        pin::pin,
        sync::Barrier,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{
            framework::admission::{at_the_put_out_look, at_the_room_step},
            Ticket, Turn,
        },
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let doc = cap_spec(
        json!({
            "load_limits": {
                "single": [{
                    "limit": 1000,
                    "metrics": [
                        { "name": "sent.tokens" },
                        { "name": "request.max_output_tokens" }
                    ]
                }]
            },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{
                    "priority": -1,
                    "size": 8,
                    "timeout_ms": 5000,
                    "starvation_threshold_ms": 4000,
                    "order": "first-fit"
                }]
            }
        }),
        json!({}),
    );
    let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let url = list[0].url().to_owned();
    let place_tok = |tokens: &[u32], max_out: u32, priority: i32, ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                priority,
                ticket,
                prompt: Prompt {
                    tokens: (!tokens.is_empty()).then_some(tokens),
                    ..Prompt::NONE
                },
                max_output_tokens: max_out,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    let ok = Outcome::reported(200, TransportClass::Ok);
    let tokens700 = vec![1_u32; 700];
    let tokens300 = vec![1_u32; 300];
    let tokens100 = vec![1_u32; 100];
    let tokens1 = vec![1_u32; 1];
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    let mut a = place_tok(&tokens700, 0, -100, None).expect("700 tokens fit");
    a.sent(Side::Single);
    let mut c = place_tok(&tokens1, 0, -100, None).expect("1 token fits");
    c.sent(Side::Single);
    let mut b = place_tok(&tokens300, 0, -100, None).expect("300 tokens reach ceiling 1000");
    b.sent(Side::Single);

    let Err(Unplaced::Held(t1)) = place_tok(&tokens100, 0, -100, None) else {
        panic!("first ticket must wait while overloaded");
    };
    let Err(Unplaced::Held(t2)) = place_tok(&tokens100, 0, -100, None) else {
        panic!("second uncapped ticket must wait while overloaded");
    };
    let mut wait1 = pin!(engine.turn(t1));
    let mut wait2 = pin!(engine.turn(t2));
    assert!(wait1.as_mut().poll(&mut cx).is_pending());
    assert!(wait2.as_mut().poll(&mut cx).is_pending());

    // Ending b frees 300 tokens: t1 takes the single turn while t2 waits at the head of first-fit.
    b.ended(Side::Single, ok);
    assert_eq!(wait1.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert!(wait2.as_mut().poll(&mut cx).is_pending());

    let in_look = Arc::new(Barrier::new(2));
    let go_look = Arc::new(Barrier::new(2));
    let in_rejudge = Arc::new(Barrier::new(2));
    let go_rejudge = Arc::new(Barrier::new(2));
    let (in_look_bg, go_look_bg) = (Arc::clone(&in_look), Arc::clone(&go_look));
    let (in_rejudge_bg, go_rejudge_bg) = (Arc::clone(&in_rejudge), Arc::clone(&go_rejudge));
    let handle = std::thread::spawn(move || {
        at_the_put_out_look(move || {
            in_look_bg.wait();
            go_look_bg.wait();
        });
        at_the_room_step(move || {
            in_rejudge_bg.wait();
            go_rejudge_bg.wait();
        });
        publish_reports(engine, &HashMap::from([(url, report_with(0, 0))]));
    });

    // Pause restate inside its odd turn and end c (lock-free w.r.t. `kept`) to set `rejudge` and
    // invalidate published room to -inf while leaving 700 of 1000 sent tokens active.
    in_look.wait();
    c.ended(Side::Single, ok);
    go_look.wait();

    // Restate dropped `turn` with room still at -inf, paused before `rejudged()`. The return
    // defers the wake without acquiring `Admitted::kept`; `wake_tickets` exercises that pass
    // while the room is still invalidated.
    in_rejudge.wait();
    let returned = place_tok(&tokens100, 0, -100, Some(t1));
    engine.wake_tickets(Instant::now());
    let t1_turned_while_invalidated = engine.tickets.turned_for(t1.id, MODEL, 1);
    let turned_while_invalidated = wait2.as_mut().poll(&mut cx);
    let placed_while_invalidated = if turned_while_invalidated == Poll::Ready(Turn::Now) {
        Some(place_tok(&tokens100, 0, -100, Some(t2)).is_ok())
    } else {
        None
    };

    go_rejudge.wait();
    handle.join().expect("restate thread");

    let Err(Unplaced::Held(again)) = returned else {
        panic!("turned request t1 must wait again while published room is -inf");
    };
    assert_eq!(again.id, t1.id);
    assert!(
        !t1_turned_while_invalidated,
        "deferred pass must not rebook t1 while published room is invalidated"
    );
    assert_eq!(
        turned_while_invalidated,
        Poll::Pending,
        "uncapped first-fit ticket must not receive a turn while published room is invalidated (placed_while_invalidated={placed_while_invalidated:?})"
    );
    let mut first = place_tok(&tokens100, 0, -100, Some(t1))
        .expect("rejudged republishing valid room 300 must give t1 its turn again");
    first.sent(Side::Single);
    assert_eq!(
        wait2.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "t1's pick leaves room 200 and must wake the waiting ticket"
    );
    let mut placed = place_tok(&tokens100, 0, -100, Some(t2))
        .expect("ticket granted after valid room republish must place without being shed");
    placed.sent(Side::Single);
    drop((a, b, c, first, placed));
}

fn report_cap(cap: f64) -> WorkerLoadResponse {
    let mut r = report_with(0, 0);
    r.loads[0].values.push(NamedValue {
        name: "cap".into(),
        unit: "tokens".into(),
        value: cap,
        age_ms: None,
    });
    r
}

fn delayed_cap_spec(admission: Value, signals: Value) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "signals": signals,
        "profiles": {
            "default": {
                "sent_report_delay_ms": 60_000,
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                "pick": "best"
            }
        },
        "admissions": { "batch": admission },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid policy spec")
}

fn preempt_spec_with(load_limits: Value, signals: Value, order: &str) -> PolicySpec {
    delayed_cap_spec(
        json!({
            "load_limits": { "single": load_limits },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [
                    {
                        "priority": -1,
                        "size": 16,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 4000,
                        "can_preempt": true,
                        "order": order
                    },
                    {
                        "priority": -11,
                        "size": 16,
                        "timeout_ms": 5000,
                        "preemptible": "before_first_byte"
                    }
                ]
            }
        }),
        signals,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn report_only_request_rule_reopen_hysteresis_holds_sized_queue_until_reopen() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{Ticket, Turn},
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t10 = vec![1_u32; 10];
    let limits = json!([
        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        {
            "limit": 100,
            "reopen_at_percent": 50,
            "metrics": [
                { "name": "load.running", "multiplier": 10 },
                { "name": "request.prompt_tokens" }
            ]
        }
    ]);

    for order in ["first-fit", "best-fit"] {
        let doc = delayed_cap_spec(
            json!({
                "load_limits": { "single": limits },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 16,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 4000,
                        "order": order
                    }]
                }
            }),
            json!({}),
        );
        let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        let place = |tokens: &[u32], ticket: Option<Ticket>| {
            engine
                .place(&PlaceRequest {
                    ticket,
                    ..sized_req(&members, tokens, 0, -100)
                })
                .map(Placement::kept)
        };

        let mut blocker = place(&t10, None).expect("initial blocker fills sent.requests 1/1");
        blocker.sent(Side::Single);
        publish_reports(engine, &HashMap::from([(url.clone(), report_with(10, 0))]));

        let Err(Unplaced::Held(q10)) = place(&t10, None) else {
            panic!("{order}: 10-token arrival must wait while sent.requests is 1/1");
        };
        let mut w10 = pin!(engine.turn(q10));
        assert!(w10.as_mut().poll(&mut cx).is_pending());

        // Drop to 80: above reopen mark 50, so over_bit stays set even though room is 20 > 10.
        publish_reports(engine, &HashMap::from([(url.clone(), report_with(8, 0))]));
        blocker.ended(Side::Single, ok);
        assert!(
            w10.as_mut().poll(&mut cx).is_pending(),
            "{order}: must stay queued at load 80 above reopen mark 50"
        );

        publish_reports(engine, &HashMap::from([(url, report_with(5, 0))]));
        assert_eq!(
            w10.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: wakes once load falls to reopen mark 50"
        );
        let placed = place(&t10, Some(q10)).expect("woken ticket places cleanly after reopen");
        drop(placed);
    }
}

#[test]
fn two_sized_tickets_get_one_turn_for_one_usable_worker_beside_a_refused_one() {
    use crate::{
        engine::Ticket,
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    // At 80 % after it was full, a worker stays refused under the first mark alone.
    let marks = [
        (50, [false, false], [true, false]),
        (100, [true, false], [true, true]),
    ];
    let cases = ["first-fit", "best-fit"].map(|order| marks.map(|mark| (order, mark)));
    for (order, (reopen_at, one_slot, two_slots)) in cases.into_iter().flatten() {
        let limits = json!([
            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
            {
                "limit": 100,
                "reopen_at_percent": reopen_at,
                "metrics": [
                    { "name": "load.running", "multiplier": 10 },
                    { "name": "request.prompt_tokens" }
                ]
            }
        ]);
        let doc = delayed_cap_spec(
            json!({
                "load_limits": { "single": limits },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 16, "timeout_ms": 600_000, "order": order }]
                }
            }),
            json!({}),
        );
        let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |ticket: Option<Ticket>| {
            engine
                .place(&PlaceRequest {
                    ticket,
                    ..sized_req(&members, &[1_u32; 10], 0, -100)
                })
                .map(Placement::kept)
        };
        let report = |running: [i32; 2]| {
            let of = |at: usize| (list[at].url().to_owned(), report_with(running[at], 0));
            publish_reports(engine, &HashMap::from([of(0), of(1)]));
        };
        let mut running = [(); 2].map(|()| {
            let mut placed = place(None).expect("one request a worker");
            placed.sent(Side::Single);
            placed
        });
        running.sort_by_key(|placed| placed.worker.url() != list[0].url());
        let [mut on_loaded, mut on_idle] = running;
        let tickets = [(); 2].map(|()| {
            let Err(Unplaced::Held(ticket)) = place(None) else {
                panic!("{order}: both workers are full");
            };
            ticket
        });
        let turned = || tickets.map(|at| engine.tickets.turned_for(at.id, MODEL, 1));

        report([10, 0]);
        report([8, 0]);
        on_loaded.ended(Side::Single, ok);
        assert_eq!(turned(), one_slot, "{order}, {reopen_at} %: the loaded one");
        on_idle.ended(Side::Single, ok);
        assert_eq!(turned(), two_slots, "{order}, {reopen_at} %: both slots");
        if reopen_at == 100 {
            continue;
        }
        let mut first = place(Some(tickets[0])).expect("the usable worker");
        assert_eq!(first.worker.url(), list[1].url());
        first.sent(Side::Single);
        assert!(!turned()[1], "{order}: the usable worker is full again");
        report([5, 0]);
        assert!(turned()[1], "{order}: the refused worker reopened");
        let second = place(Some(tickets[1])).expect("the reopened worker");
        assert_eq!(second.worker.url(), list[0].url());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn unusable_signal_capacity_excludes_worker_from_sized_queue_until_positive() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{Ticket, Turn},
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let t10 = vec![1_u32; 10];
    let t50 = vec![1_u32; 50];
    let signals = json!({ "cap": { "unit": "tokens", "max_age_ms": 60_000 } });
    let limits = json!([
        { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        { "limit": "signal.cap", "metrics": [{ "name": "request.prompt_tokens" }] }
    ]);

    for order in ["first-fit", "best-fit"] {
        let doc = delayed_cap_spec(
            json!({
                "load_limits": { "single": limits },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 16,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 4000,
                        "order": order
                    }]
                }
            }),
            signals.clone(),
        );
        let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let url = list[0].url().to_owned();
        let place = |tokens: &[u32], ticket: Option<Ticket>| {
            engine
                .place(&PlaceRequest {
                    ticket,
                    ..sized_req(&members, tokens, 0, -100)
                })
                .map(Placement::kept)
        };

        let mut blocker = place(&t50, None).expect("unreported worker passes no-report bypass");
        blocker.sent(Side::Single);
        let Err(Unplaced::Held(q10)) = place(&t10, None) else {
            panic!("{order}: queued at 1/1");
        };
        let mut w10 = pin!(engine.turn(q10));
        assert!(w10.as_mut().poll(&mut cx).is_pending());

        publish_reports(engine, &HashMap::from([(url.clone(), report_cap(0.0))]));
        blocker.ended(Side::Single, ok);
        assert!(
            w10.as_mut().poll(&mut cx).is_pending(),
            "{order}: must not wake while signal.cap == 0 excludes the only worker"
        );

        publish_reports(engine, &HashMap::from([(url, report_cap(100.0))]));
        assert_eq!(
            w10.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: wakes once signal.cap rises to 100"
        );
        let placed = place(&t10, Some(q10)).expect("places after signal.cap > 0");
        drop(placed);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn preemption_skips_worker_refused_by_report_only_request_hysteresis_or_zero_signal_cap() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::engine::Preemptible;

    let preempted = |wait: &Preemptible| {
        let mut cx = Context::from_waker(Waker::noop());
        let mut fut = pin!(wait.preempted());
        matches!(fut.as_mut().poll(&mut cx), Poll::Ready(_))
    };
    let t10 = vec![1_u32; 10];

    // Subcase A: report-only request rule in hysteresis (over_bit set, room 20 > 10).
    let hyst_doc = preempt_spec_with(
        json!([
            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
            {
                "limit": 100,
                "reopen_at_percent": 50,
                "metrics": [
                    { "name": "load.running", "multiplier": 10 },
                    { "name": "request.prompt_tokens" }
                ]
            }
        ]),
        json!({}),
        "first-fit",
    );
    let hyst_engine = hosted_with(&hyst_doc, &StageRegistry::builtin().holding_requests());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let url = list[0].url().to_owned();
    let (low, wait_low) =
        hyst_engine.preemptible(|| hyst_engine.place(&sized_req(&members, &t10, 0, -100)));
    let mut low = low.expect("low-priority victim places").kept();
    let wait_low = wait_low.expect("low-priority victim is preemptible");
    low.sent(Side::Single);

    publish_reports(
        hyst_engine,
        &HashMap::from([(url.clone(), report_with(10, 0))]),
    );
    publish_reports(
        hyst_engine,
        &HashMap::from([(url.clone(), report_with(8, 0))]),
    );
    let Err(Unplaced::Held(high)) = hyst_engine.place(&sized_req(&members, &t10, 0, -5)) else {
        panic!("high-priority arrival must hold while sent.requests is 1/1");
    };
    assert!(
        !preempted(&wait_low),
        "hysteresis on report-only request rule must block eviction of victim"
    );
    // An already-filed ticket stays Claimed across reopen; a fresh arrival after reopen preempts.
    publish_reports(hyst_engine, &HashMap::from([(url, report_with(5, 0))]));
    assert!(
        !preempted(&wait_low),
        "already-waiting ticket does not re-seek when report-only rule reopens"
    );
    drop(hyst_engine.turn(high));
    let high2 = hyst_engine.place(&sized_req(&members, &t10, 0, -5));
    assert!(matches!(high2, Err(Unplaced::Held(_))));
    assert!(
        preempted(&wait_low),
        "once report-only request rule reopens, a fresh arrival preempts"
    );
    drop(low);

    // Subcase B: report-only signal.cap == 0 (uncounted_bit set, room infinite).
    let sig_doc = preempt_spec_with(
        json!([
            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
            { "limit": "signal.cap", "metrics": [{ "name": "request.prompt_tokens" }] }
        ]),
        json!({ "cap": { "unit": "tokens", "max_age_ms": 60_000 } }),
        "first-fit",
    );
    let sig_engine = hosted_with(&sig_doc, &StageRegistry::builtin().holding_requests());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let url = list[0].url().to_owned();
    let (low, wait_low) =
        sig_engine.preemptible(|| sig_engine.place(&sized_req(&members, &t10, 0, -100)));
    let mut low = low.expect("low-priority victim places").kept();
    let wait_low = wait_low.expect("low-priority victim is preemptible");
    low.sent(Side::Single);

    publish_reports(sig_engine, &HashMap::from([(url.clone(), report_cap(0.0))]));
    let Err(Unplaced::Held(high)) = sig_engine.place(&sized_req(&members, &t10, 0, -5)) else {
        panic!("high-priority arrival must hold while sent.requests is 1/1");
    };
    assert!(
        !preempted(&wait_low),
        "signal.cap == 0 must block eviction of victim on that worker"
    );
    publish_reports(sig_engine, &HashMap::from([(url, report_cap(100.0))]));
    assert!(
        !preempted(&wait_low),
        "already-waiting ticket does not re-seek when signal.cap becomes positive"
    );
    drop(sig_engine.turn(high));
    let high2 = sig_engine.place(&sized_req(&members, &t10, 0, -5));
    assert!(matches!(high2, Err(Unplaced::Held(_))));
    assert!(
        preempted(&wait_low),
        "once signal.cap is positive, a fresh arrival preempts"
    );
    drop(low);
}

/// Whether a higher arrival puts out the request in the only slot of a worker that the report-only
/// `limit` refuses after `reports`.
fn puts_out_beside(
    limit: &Value,
    signals: &Value,
    order: &str,
    reports: &[WorkerLoadResponse],
) -> bool {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Waker},
    };

    let limits = json!([{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }, limit]);
    let doc = preempt_spec_with(limits, signals.clone(), order);
    let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let t10 = [1_u32; 10];
    let (low, wait_low) = engine.preemptible(|| engine.place(&sized_req(&members, &t10, 0, -100)));
    let mut low = low.expect("low-priority request places").kept();
    let wait_low = wait_low.expect("low-priority request is preemptible");
    low.sent(Side::Single);
    for report in reports {
        let url = list[0].url().to_owned();
        publish_reports(engine, &HashMap::from([(url, report.clone())]));
    }
    let high = engine.place(&sized_req(&members, &t10, 0, -5));
    assert!(
        matches!(high, Err(Unplaced::Held(_))),
        "{order}: slot is taken"
    );
    let mut cx = Context::from_waker(Waker::noop());
    let put_out = pin!(wait_low.preempted()).as_mut().poll(&mut cx).is_ready();
    drop(low);
    put_out
}

#[tokio::test(flavor = "current_thread")]
async fn orders_that_do_not_size_put_out_beside_a_request_limit_in_hysteresis() {
    let limit = json!({
        "limit": 100,
        "reopen_at_percent": 50,
        "metrics": [
            { "name": "load.running", "multiplier": 10 },
            { "name": "request.prompt_tokens" }
        ]
    });
    let reports = [report_with(10, 0), report_with(8, 0)];
    for order in ["fifo", "smallest-first"] {
        assert!(
            puts_out_beside(&limit, &json!({}), order, &reports),
            "{order}: a request limit in hysteresis must not stop preemption"
        );
    }
    assert!(!puts_out_beside(&limit, &json!({}), "first-fit", &reports));
}

#[tokio::test(flavor = "current_thread")]
async fn orders_that_do_not_size_put_out_beside_a_zero_signal_request_limit() {
    let limit = json!({
        "limit": "signal.cap",
        "metrics": [{ "name": "request.prompt_tokens" }]
    });
    let signals = json!({ "cap": { "unit": "tokens", "max_age_ms": 60_000 } });
    let reports = [report_cap(0.0)];
    for order in ["fifo", "smallest-first"] {
        assert!(
            puts_out_beside(&limit, &signals, order, &reports),
            "{order}: a zero signal.cap must not stop preemption"
        );
    }
    assert!(!puts_out_beside(&limit, &signals, "first-fit", &reports));
}

/// Default `reopen_at_percent` and `refuse_when_all_overloaded`: a full worker back at 95 % has
/// room for the prompt, and the ticket waits until the worker is at 90 %.
#[tokio::test(flavor = "current_thread")]
async fn default_reopen_band_holds_a_sized_ticket_that_its_worker_has_room_for() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{Ticket, Turn},
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let mut cx = Context::from_waker(Waker::noop());
    for order in ["first-fit", "best-fit"] {
        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "default": {
                    "sent_report_delay_ms": 60_000,
                    "filter": ["healthy", "has-capacity"],
                    "pick": "round-robin"
                }
            },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [
                            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
                            {
                                "limit": 100,
                                "metrics": [
                                    { "name": "load.running", "multiplier": 5 },
                                    { "name": "request.prompt_tokens" }
                                ]
                            }
                        ]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 16, "timeout_ms": 5000, "order": order }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
        }))
        .expect("valid policy spec");
        let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let place = |ticket: Option<Ticket>| {
            engine
                .place(&PlaceRequest {
                    ticket,
                    ..sized_req(&members, &[1, 2, 3], 0, -100)
                })
                .map(Placement::kept)
        };
        let report = |running: i32| {
            let url = list[0].url().to_owned();
            publish_reports(engine, &HashMap::from([(url, report_with(running, 0))]));
        };

        let mut blocker = place(None).expect("first request takes the slot");
        blocker.sent(Side::Single);
        report(20);
        let Err(Unplaced::Held(ticket)) = place(None) else {
            panic!("{order}: second request must wait for the slot");
        };
        let mut wait = pin!(engine.turn(ticket));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        report(19);
        blocker.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        assert!(
            wait.as_mut().poll(&mut cx).is_pending(),
            "{order}: must wait at 95 % after the worker was full"
        );
        report(18);
        assert_eq!(
            wait.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{order}: must wake at 90 %"
        );
        drop(place(Some(ticket)).expect("woken ticket places"));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn unreported_worker_keeps_no_report_bypass_under_report_only_request_rule() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use crate::{
        engine::{Preemptible, Ticket, Turn},
        tracking::{
            lease::{Outcome, TransportClass},
            Placement,
        },
    };

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut cx = Context::from_waker(Waker::noop());
    let preempted = |wait: &Preemptible| {
        let mut cx = Context::from_waker(Waker::noop());
        let mut fut = pin!(wait.preempted());
        matches!(fut.as_mut().poll(&mut cx), Poll::Ready(_))
    };
    let t10 = vec![1_u32; 10];

    let doc = preempt_spec_with(
        json!([
            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
            {
                "limit": 100,
                "reopen_at_percent": 50,
                "metrics": [
                    { "name": "load.running", "multiplier": 10 },
                    { "name": "request.prompt_tokens" }
                ]
            }
        ]),
        json!({}),
        "first-fit",
    );
    let engine = hosted_with(&doc, &StageRegistry::builtin().holding_requests());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                ticket,
                ..sized_req(&members, &t10, 0, priority)
            })
            .map(Placement::kept)
    };

    // Never publish a report: worker has UNREPORTED | uncounted_bit(1).
    let mut blocker = place(-100, None).expect("unreported worker places");
    blocker.sent(Side::Single);
    let Err(Unplaced::Held(q)) = place(-5, None) else {
        panic!("held behind 1/1 blocker");
    };
    let mut w = pin!(engine.turn(q));
    blocker.ended(Side::Single, ok);
    assert_eq!(
        w.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "unreported worker must wake waiting first-fit ticket under no-report bypass"
    );
    let turned = place(-5, Some(q)).expect("woken ticket places on unreported worker");
    drop(turned);

    // Preemption on an unreported worker must also keep working.
    let (low, wait_low) = engine.preemptible(|| engine.place(&sized_req(&members, &t10, 0, -100)));
    let mut low = low.expect("low victim places").kept();
    let wait_low = wait_low.expect("preemptible");
    low.sent(Side::Single);
    assert!(matches!(place(-5, None), Err(Unplaced::Held(_))));
    assert!(
        preempted(&wait_low),
        "unreported worker must allow preemption under no-report bypass"
    );
    drop(low);
}
