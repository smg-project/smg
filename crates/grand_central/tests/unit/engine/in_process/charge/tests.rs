use std::{
    cell::Cell,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{atomic::Ordering, Arc},
};

use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{LimitAmount, ShedReason, ADMISSION_LIMIT},
        decision_engine::DecisionRefused,
        in_process::{request::HeaderRead, WorkerLists},
        view::{fingerprint, WorkerId},
    },
    stages::StageRegistry,
};

const MODEL: &str = "gpt-4o";

/// The first binding takes `batch-` models, the second every other one.
fn spec_of(generation: u64, limits: Value) -> Value {
    json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "limited": { "rate_limits": limits } },
        "bindings": [
            { "match": { "model": "batch-*" }, "profile": "p" },
            { "match": { "model": "*" }, "profile": "p", "admission": "limited" },
        ],
    })
}

fn applied(spec: Value) -> AppliedSpec {
    let spec: PolicySpec = serde_json::from_value(spec).expect("a well-formed spec");
    let stages = StageRegistry::builtin()
        .stating_tenants()
        .answering_refusal_blocks();
    AppliedSpec::validate_in(&spec, &stages, &[]).expect("a valid spec")
}

fn engine(limits: Value) -> InProcess {
    InProcess::new(applied(spec_of(1, limits)))
}

fn request_of<'a>(tenant: &str) -> PlaceRequest<'a> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::None);
    request.tenant_hash = fingerprint(tenant.as_bytes());
    request
}

fn unread<'a>() -> Prompt<'a> {
    panic!("nothing reads the prompt's size")
}

fn charge(engine: &InProcess, tenant: &str, body_tokens: u32) -> Result<(), Unplaced> {
    engine.charge(&mut request_of(tenant), unread, || body_tokens)
}

/// Told from an engine fault, which refuses a request too.
fn shed_by_a_limit(refused: &Unplaced) -> bool {
    matches!(
        *refused,
        Unplaced::Shed { reason: ShedReason::FlowLimit, emptied_by: ADMISSION_LIMIT, retry_after_secs, .. }
            if retry_after_secs > 0
    )
}

#[test]
fn a_limit_refuses_the_request_that_is_over_its_budget() {
    let engine = engine(json!([{
        "requests_per_minute": 3,
        "tokens_per_minute": 100,
        "mode": "enforce",
        "refusal": { "status": 503, "headers": { "x-rule": "limited" } },
    }]));
    assert!(engine.limits_rates());
    assert_eq!(charge(&engine, "alice", 60), Ok(()));

    let (amount, block) = (Cell::new(None), Cell::new(None));
    let mut over = request_of("alice");
    over.refusal_amount_kept = Some(&amount);
    over.refusal_block_kept = Some(&block);
    let refused = engine.charge(&mut over, unread, || 60);
    let refused = refused.expect_err("40 of 100 tokens are left");
    assert!(shed_by_a_limit(&refused), "{refused:?}");
    assert_eq!(amount.get(), Some(LimitAmount::Tokens));
    let block = block.into_inner().expect("the limit's own answer");
    assert_eq!(block.status().as_u16(), 503);
    let mut series = String::new();
    engine.render_series(&mut series);
    let shed = r#"smg_policy_sheds_total{reason="flow-limit",name="admission-limit"} 1"#;
    assert!(series.contains(shed), "{series}");

    for _ in 0..3 {
        assert_eq!(charge(&engine, "bob", 1), Ok(()), "a budget of his own");
    }
    assert!(charge(&engine, "bob", 1).is_err(), "the fourth of three");
}

/// A limit of tokens on one model costs the requests of another no look at their prompt or body.
#[test]
fn a_body_is_sized_only_where_its_own_binding_counts_tokens() {
    let mut spec = spec_of(1, json!([{ "tokens_per_minute": 100, "mode": "enforce" }]));
    spec["admissions"]["counted"] =
        json!({ "rate_limits": [{ "requests_per_minute": 1, "mode": "enforce" }] });
    let counted =
        json!({ "match": { "model": "small-*" }, "profile": "p", "admission": "counted" });
    let bindings = spec["bindings"].as_array_mut().expect("the bindings");
    bindings.insert(0, counted);
    let engine = InProcess::new(applied(spec));
    let ask = |model| {
        let mut request = PlaceRequest::of(model, WorkerLists::None);
        engine.charge(&mut request, unread, || {
            panic!("no limit of `{model}` counts tokens")
        })
    };
    for _ in 0..2 {
        assert_eq!(ask("batch-1"), Ok(()), "its binding names no admission");
    }
    assert_eq!(ask("small-1"), Ok(()));
    let over = ask("small-1").expect_err("a limit of requests alone");
    assert!(shed_by_a_limit(&over), "{over:?}");
    assert_eq!(charge(&engine, "alice", 60), Ok(()));
    assert!(
        charge(&engine, "alice", 60).is_err(),
        "40 of 100 tokens are left"
    );
}

/// The output is unknown ahead of the call, and the whole input counts as uncached.
#[test]
fn a_budget_of_output_or_cached_tokens_is_charged_nothing() {
    for (kind, charged) in [
        ("tokens", true),
        ("input_tokens", true),
        ("uncached_tokens", true),
        ("cached_tokens", false),
        ("output_tokens", false),
    ] {
        let mut limit = json!({ "mode": "enforce" });
        limit[format!("{kind}_per_minute")] = json!(100);
        let engine = engine(json!([limit]));
        assert_eq!(charge(&engine, "alice", 60), Ok(()), "{kind}");
        assert_eq!(charge(&engine, "alice", 60).is_err(), charged, "{kind}");
    }
}

#[test]
fn a_count_only_limit_refuses_nothing() {
    let engine = engine(json!([{ "requests_per_minute": 1 }]));
    for _ in 0..3 {
        assert_eq!(charge(&engine, "alice", 0), Ok(()));
    }
    let mut series = String::new();
    engine.render_series(&mut series);
    let would = r#"result="would-refuse",amount="requests"} 2"#;
    assert!(series.contains(would), "{series}");
}

#[test]
fn a_request_that_paid_its_admission_already_is_not_charged_again() {
    let engine = engine(json!([{ "requests_per_minute": 1, "mode": "enforce" }]));
    assert_eq!(charge(&engine, "alice", 1), Ok(()));
    for (named, passes) in [("limited", true), ("another", false)] {
        let paid = Cell::new(Some(Arc::from(named)));
        let mut handed = request_of("alice");
        handed.paid_admission = Some(&paid);
        let charged = engine.charge(&mut handed, unread, || 1);
        assert_eq!(charged.is_ok(), passes, "it paid `{named}`");
    }
}

#[test]
fn a_declared_retry_is_not_charged_again() {
    let engine = engine(json!([{ "requests_per_minute": 2, "mode": "enforce" }]));
    assert_eq!(charge(&engine, "alice", 1), Ok(()));
    let tried = [WorkerId::default()];
    for tried in [&[], &tried[..]] {
        let mut retry = request_of("alice");
        (retry.attempt, retry.tried) = (1, tried);
        for _ in 0..3 {
            let charged = engine.charge(&mut retry, unread, || 1);
            assert_eq!(charged, Ok(()), "tried {}", tried.len());
        }
    }
    let second = charge(&engine, "alice", 1);
    assert_eq!(second, Ok(()), "the retries left the second request's room");
    assert!(charge(&engine, "alice", 1).is_err(), "the third of two");
}

/// The spec that asks for the prompt binds and charges the request too, though a later spec that
/// limits nobody is applied in between.
#[test]
fn one_spec_answers_a_whole_charge() {
    let limits = json!([{ "requests_per_minute": 1, "mode": "enforce" }]);
    let mut sized = spec_of(1, limits.clone());
    sized["bindings"] = json!([
        { "match": { "model": "*", "prompt_tokens": { "min": 4 } }, "profile": "p", "admission": "limited" },
        { "match": { "model": "*" }, "profile": "p" },
    ]);
    let engine = InProcess::new(applied(sized));
    let mut long = Prompt::NONE;
    long.tokens = Some(&[7; 8]);
    let first = engine.charge(&mut request_of("alice"), || long, || 8);
    assert_eq!(first, Ok(()));
    let reloading = || {
        let mut open = spec_of(2, limits);
        open["bindings"] = json!([{ "match": { "model": "*" }, "profile": "p" }]);
        engine.apply(applied(open)).expect("a later spec");
        long
    };
    let over = engine.charge(&mut request_of("alice"), reloading, || 8);
    assert!(over.is_err(), "the first spec's budget is spent");
    let again = engine.charge(&mut request_of("alice"), || long, || 8);
    assert_eq!(again, Ok(()), "the later spec limits nobody");
}

#[test]
fn a_fault_in_the_engine_is_answered_and_not_raised() {
    struct Faulty;
    impl HeaderRead for Faulty {
        fn header(&self, _: &str) -> Option<&[u8]> {
            panic!("a fault inside the decision")
        }
    }
    let mut spec = spec_of(1, json!([{ "requests_per_minute": 1, "mode": "enforce" }]));
    spec["view"] = json!({ "headers": ["x-tier"] });
    spec["bindings"][0]["match"]["header"] = json!({ "name": "x-tier" });
    spec["bindings"][0]["match"]["model"] = json!("*");
    let engine = InProcess::new(applied(spec));
    let mut request = request_of("alice");
    request.headers = &Faulty;
    let faulted = engine.charge(&mut request, unread, || 1);
    assert_eq!(faulted, Err(Unplaced::Refused(DecisionRefused::Faulted)));
    assert_eq!(engine.held.decisions.load(Ordering::Relaxed), 1);
    assert_eq!(charge(&engine, "alice", 1), Ok(()), "nothing was charged");
}

#[test]
fn a_panic_of_the_host_while_it_sizes_a_body_is_its_own() {
    let engine = engine(json!([{ "tokens_per_minute": 100, "mode": "enforce" }]));
    let sizing = || engine.charge(&mut request_of("alice"), unread, || panic!("the host's"));
    let raised = catch_unwind(AssertUnwindSafe(sizing)).expect_err("it reaches the host");
    assert_eq!(raised.downcast_ref::<&str>(), Some(&"the host's"));
    let faults = engine.held.decisions.load(Ordering::Relaxed);
    assert_eq!(faults, 0, "no fault of the engine");
    assert_eq!(charge(&engine, "alice", 100), Ok(()), "nothing was charged");
}
