use std::{cell::Cell, sync::Arc};

use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{LimitAmount, ShedReason, ADMISSION_LIMIT},
        in_process::WorkerLists,
        view::fingerprint,
    },
    stages::StageRegistry,
};

const MODEL: &str = "gpt-4o";

/// The first binding takes `batch-` models, the second every other one.
fn applied(generation: u64, limits: Value) -> AppliedSpec {
    let spec = json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "limited": { "rate_limits": limits } },
        "bindings": [
            { "match": { "model": "batch-*" }, "profile": "p" },
            { "match": { "model": "*" }, "profile": "p", "admission": "limited" },
        ],
    });
    let spec: PolicySpec = serde_json::from_value(spec).expect("a well-formed spec");
    let stages = StageRegistry::builtin()
        .stating_tenants()
        .answering_refusal_blocks();
    AppliedSpec::validate_in(&spec, &stages, &[]).expect("a valid spec")
}

fn engine(limits: Value) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(applied(1, limits))))
}

fn request_of(tenant: &str) -> PlaceRequest<'static> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::None);
    request.tenant_hash = fingerprint(tenant.as_bytes());
    request
}

fn charged(engine: &'static InProcess, body_tokens: u32) -> TokenCharge {
    let charge = engine.charge(&request_of("alice"), || body_tokens);
    let charge = charge.expect("room");
    charge.expect("a limit of tokens keeps what it charged")
}

fn lacks(engine: &'static InProcess, body_tokens: u32) -> Option<LimitAmount> {
    let amount = Cell::new(None);
    let mut request = request_of("alice");
    request.refusal_amount_kept = Some(&amount);
    let _answer = engine.charge(&request, || body_tokens);
    amount.get()
}

#[test]
fn request_and_token_rate_limits_refuse_and_true_up_without_workers() {
    let engine = engine(json!([{
        "requests_per_minute": 3,
        "tokens_per_minute": 100,
        "mode": "enforce",
        "refusal": { "status": 503, "headers": { "x-rule": "limited" } },
    }]));
    assert!(engine.limits_rates());
    charged(engine, 20).correct(20, 120, 0);

    let (amount, block) = (Cell::new(None), Cell::new(None));
    let mut over = request_of("alice");
    over.refusal_amount_kept = Some(&amount);
    over.refusal_block_kept = Some(&block);
    let refused = engine.charge(&over, || 1).expect_err("40 tokens in debt");
    assert!(
        matches!(
            refused,
            Unplaced::Shed { reason: ShedReason::FlowLimit, emptied_by: ADMISSION_LIMIT, retry_after_secs, .. }
                if retry_after_secs > 0
        ),
        "{refused:?}"
    );
    assert_eq!(amount.get(), Some(LimitAmount::Tokens));
    let block = block.into_inner().expect("the limit's own answer");
    assert_eq!(block.status().as_u16(), 503);
    let mut series = String::new();
    engine.render_series(&mut series);
    let shed = r#"smg_policy_sheds_total{reason="flow-limit",name="admission-limit"} 1"#;
    assert!(series.contains(shed), "{series}");

    let bob = request_of("bob");
    for _ in 0..3 {
        let charge = engine.charge(&bob, || 1);
        assert!(charge.is_ok(), "another tenant's budget");
    }
    assert!(engine.charge(&bob, || 1).is_err(), "the fourth of three");
}

/// An end gives back what the estimate took too much; a charge that is dropped gives back nothing.
#[test]
fn a_charge_is_corrected_by_its_end_alone() {
    let limits = json!([{ "tokens_per_minute": 100, "mode": "enforce" }]);
    let ended = engine(limits.clone());
    charged(ended, 90).correct(10, 5, 0);
    assert_eq!(lacks(ended, 80), None, "15 of 100 stand spent");

    let dropped = engine(limits);
    let _uncorrected = charged(dropped, 90);
    assert_eq!(lacks(dropped, 20), Some(LimitAmount::Tokens));
}

#[test]
fn a_cached_part_is_charged_to_its_own_budget() {
    let limits = json!([{
        "uncached_tokens_per_minute": 100,
        "cached_tokens_per_minute": 100,
        "mode": "enforce",
    }]);
    let engine = engine(limits);
    charged(engine, 90).correct(90, 0, 80);
    assert_eq!(lacks(engine, 80), None, "10 of 100 uncached stand spent");
}

#[test]
fn a_body_is_sized_only_where_a_limit_counts_its_tokens() {
    let engine = engine(json!([{ "tokens_per_minute": 100, "mode": "enforce" }]));
    let unlimited = PlaceRequest::of("batch-1", WorkerLists::None);
    let passed = engine.charge(&unlimited, || panic!("nothing reads this size"));
    assert!(passed.expect("no admission").is_none());
}

#[test]
fn a_count_only_limit_refuses_nothing() {
    let engine = engine(json!([{ "requests_per_minute": 1 }]));
    for _ in 0..3 {
        let charge = engine.charge(&request_of("alice"), || panic!("a limit of requests alone"));
        let charge = charge.expect("nothing is refused");
        assert!(charge.is_none(), "a limit of requests has no correction");
    }
    let mut series = String::new();
    engine.render_series(&mut series);
    let would = r#"result="would-refuse",amount="requests"} 2"#;
    assert!(series.contains(would), "{series}");
}

#[test]
fn a_request_that_paid_its_admission_already_is_not_charged_again() {
    let limits = json!([{ "requests_per_minute": 1, "mode": "enforce" }]);
    let engine = engine(limits);
    let mut handed = request_of("alice");
    assert!(engine.charge(&handed, || 1).is_ok());
    let paid = Cell::new(Some(Arc::from("limited")));
    handed.paid_admission = Some(&paid);
    assert!(engine.charge(&handed, || 1).is_ok());
    let elsewhere = Cell::new(Some(Arc::from("another")));
    handed.paid_admission = Some(&elsewhere);
    assert!(engine.charge(&handed, || 1).is_err());
}

/// As for a worker's request sent under an earlier spec.
#[test]
fn a_charge_under_an_earlier_spec_stands_as_it_was_made() {
    let limits = json!([{ "tokens_per_minute": 100, "mode": "enforce" }]);
    let engine = engine(limits.clone());
    let short = charged(engine, 50);
    engine.apply(applied(2, limits)).expect("a later spec");
    short.correct(1, 0, 0);
    assert_eq!(lacks(engine, 60), Some(LimitAmount::Tokens));
    assert_eq!(lacks(engine, 40), None, "the 50 tokens stand, and no more");
}
