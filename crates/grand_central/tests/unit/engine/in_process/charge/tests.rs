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
    let charged = engine.charge(&mut request_of(tenant), unread, || body_tokens);
    charged.map(drop)
}

fn charged(engine: &InProcess, body_tokens: u32) -> TokenCharge {
    let charged = engine.charge(&mut request_of("alice"), unread, || body_tokens);
    let charged = charged.expect("room");
    charged.expect("a limit of tokens keeps what it charged")
}

/// Whether `alice` has room for `passes` tokens and none for `over`. Her room lies 500 tokens from
/// each: 3 seconds of refill in a budget of 10,000 a minute.
fn assert_room(engine: &InProcess, passes: u32, over: u32) {
    let refused = charge(engine, "alice", over).expect_err("no room for more");
    assert!(shed_by_a_limit(&refused), "{refused:?}");
    assert_eq!(charge(engine, "alice", passes), Ok(()));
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
        engine
            .charge(&mut request, unread, || {
                panic!("no limit of `{model}` counts tokens")
            })
            .map(drop)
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
            assert!(charged.is_ok(), "tried {}", tried.len());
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
    assert!(first.is_ok());
    let reloading = || {
        let mut open = spec_of(2, limits);
        open["bindings"] = json!([{ "match": { "model": "*" }, "profile": "p" }]);
        engine.apply(applied(open)).expect("a later spec");
        long
    };
    let over = engine.charge(&mut request_of("alice"), reloading, || 8);
    assert!(over.is_err(), "the first spec's budget is spent");
    let again = engine.charge(&mut request_of("alice"), || long, || 8);
    assert_eq!(again, Ok(None), "the later spec limits nobody");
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

#[test]
fn the_first_call_takes_the_place_of_the_estimate_and_a_further_one_is_added() {
    let limits = json!([{ "tokens_per_minute": 10_000, "mode": "enforce" }]);
    for (estimate, calls, (passes, over)) in [
        // Over the first call, and under it.
        (9_000, &[(1_000, 500, 0)][..], (8_000, 9_000)),
        (10, &[(1_000, 500, 0)], (8_000, 9_000)),
        // A further call gives nothing back, though it is under the estimate too.
        (9_000, &[(1_000, 500, 0), (2_000, 1_000, 0)], (5_000, 6_000)),
        (
            9_000,
            &[(1_000, 0, 0), (1_000, 0, 0), (1_000, 0, 0)],
            (6_500, 7_500),
        ),
        // A call that states no usage keeps the estimate, and the next one is added.
        (5_000, &[(0, 0, 0), (1_000, 500, 0)], (3_000, 4_000)),
        // No input is stated: the estimate of it stands, the output is added.
        (5_000, &[(0, 2_000, 0)], (2_500, 3_500)),
        (5_000, &[], (4_500, 5_500)),
    ] {
        let engine = engine(limits.clone());
        let mut kept = charged(&engine, estimate);
        for (tokens_in, tokens_out, tokens_cached) in calls {
            engine.correct(&mut kept, *tokens_in, *tokens_out, *tokens_cached);
        }
        assert_room(&engine, passes, over);
    }
}

#[test]
fn a_call_is_counted_in_the_budget_of_each_kind() {
    let limit =
        |kind: &str| json!([{ format!("{kind}_tokens_per_minute"): 10_000, "mode": "enforce" }]);
    // The cached and the output budget take no estimate: they refuse only when in debt.
    for (kind, calls, debt) in [
        ("cached", &[(9_000, 9_000, 6_000)][..], false),
        ("cached", &[(9_000, 0, 6_000), (9_000, 0, 6_000)], true),
        ("output", &[(9_000, 6_000, 0)], false),
        ("output", &[(9_000, 6_000, 0), (9_000, 6_000, 0)], true),
    ] {
        let engine = engine(limit(kind));
        let mut kept = charged(&engine, 9_000);
        for (tokens_in, tokens_out, tokens_cached) in calls {
            engine.correct(&mut kept, *tokens_in, *tokens_out, *tokens_cached);
        }
        let refused = charge(&engine, "alice", 1).is_err();
        assert_eq!(refused, debt, "{kind}, {} calls", calls.len());
    }
    let engine = engine(limit("uncached"));
    let mut kept = charged(&engine, 9_000);
    engine.correct(&mut kept, 9_000, 9_000, 8_000);
    engine.correct(&mut kept, 9_000, 9_000, 8_000);
    assert_room(&engine, 7_500, 8_500);
}

/// As for a worker's request sent under an earlier spec.
#[test]
fn a_charge_under_an_earlier_spec_stands_as_it_was_made() {
    let limits = json!([{ "tokens_per_minute": 10_000, "mode": "enforce" }]);
    for ahead in [false, true] {
        let engine = engine(limits.clone());
        let mut kept = charged(&engine, 5_000);
        if ahead {
            engine.correct(&mut kept, 1_000, 0, 0);
        }
        let later = applied(spec_of(2, limits.clone()));
        engine.apply(later).expect("a later spec");
        engine.correct(&mut kept, 1, 9_000, 0);
        let (passes, over) = if ahead {
            (8_500, 9_500)
        } else {
            (4_500, 5_500)
        };
        assert_room(&engine, passes, over);
    }
}

/// Its first road charged it an estimate that this one cannot know, so nothing is given back.
#[test]
fn a_request_that_paid_already_is_corrected_upward_alone() {
    let engine = engine(json!([{ "tokens_per_minute": 10_000, "mode": "enforce" }]));
    assert_eq!(charge(&engine, "alice", 4_000), Ok(()));
    let paid = Cell::new(Some(Arc::from("limited")));
    let mut handed = request_of("alice");
    handed.paid_admission = Some(&paid);
    let kept = engine.charge(&mut handed, unread, || 4_000);
    let mut kept = kept.expect("it paid").expect("a limit of tokens");
    engine.correct(&mut kept, 1_000, 0, 0);
    engine.correct(&mut kept, 1_000, 1_000, 0);
    assert_room(&engine, 3_500, 4_500);
}

#[test]
fn only_a_limit_of_tokens_keeps_a_charge() {
    let engine = engine(json!([{ "requests_per_minute": 9, "mode": "enforce" }]));
    let charged = engine.charge(&mut request_of("alice"), unread, || 1);
    assert_eq!(charged, Ok(None));
    let mut unlimited = PlaceRequest::of("batch-1", WorkerLists::None);
    assert_eq!(engine.charge(&mut unlimited, unread, || 1), Ok(None));
}
