use std::{collections::HashMap, num::NonZeroU32, sync::Arc};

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
                    "mode": "count-only",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 1000, "reserved_share": 0.3 },
                        { "priority": -100, "size": 4, "timeout_ms": 1000 }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid spec");
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens_600 = vec![1_u32; 600];

    let unreported = engine
        .place(&sized_req(&members, &tokens_600, 0, 0))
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
    let auto_list = pool(1);
    let auto_members = PublishedList::new(Arc::clone(&auto_list));
    let p_idle = auto_engine
        .place(&sized_req(&auto_members, &tokens_600, 0, 0))
        .expect("idle worker under 4 gateways still fits 600 < 1000");
    assert!(Arc::ptr_eq(&p_idle.worker, &auto_list[0]));
}
