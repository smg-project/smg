use smg_grand_central::document::{AppliedSpec, PolicySpec};

use super::{
    hold::limited_spec,
    limit_refusal::{hint, refusal, single_asked, single_under},
    tests::{engine_on, pd_registry},
    *,
};
use crate::config::types::PolicyConfig;

fn bursting(unit: &str, amount: u32, seconds: u32) -> serde_json::Value {
    serde_json::json!([{ "by": "admission", unit: amount, "burst_s": seconds, "mode": "enforce" }])
}

fn refused_for(gateway: &(WorkerRegistry, PolicyRegistry), tokens: u32) -> Option<String> {
    let Err(verdict) = single_asked(gateway, || Stated::nothing().sized(tokens)) else {
        panic!("a body of {tokens} tokens is past the bucket");
    };
    hint(&refusal(*verdict)).map(str::to_owned)
}

#[test]
fn a_request_past_a_limits_bucket_is_answered_429_with_the_buckets_hint() {
    let gateway = single_under(bursting("requests_per_minute", 60, 2));
    for request in 1..=2 {
        let placed = single_asked(&gateway, Stated::nothing);
        assert!(placed.is_ok(), "request {request} fits the bucket of two");
    }
    assert_eq!(refused_for(&gateway, 0).as_deref(), Some("1"));

    let gateway = single_under(bursting("tokens_per_minute", 60, 2));
    assert_eq!(
        refused_for(&gateway, 61),
        None,
        "over a minute's amount: no wait gives room"
    );
    let larger = single_asked(&gateway, || Stated::nothing().sized(4));
    assert!(larger.is_ok(), "a full bucket takes a body of two buckets");
    assert_eq!(refused_for(&gateway, 1).as_deref(), Some("3"));
}

#[test]
fn a_request_over_a_gateways_share_is_placed_from_a_full_counter() {
    let limits = serde_json::json!([
        { "by": "admission", "tokens_per_minute": 60_000, "mode": "enforce" }
    ]);
    let registry = pd_registry(&[("http://w:1", WorkerType::Regular, None)]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let stock = PolicySpec::preset("round_robin").expect("a stock preset");
    let mut document = limited_spec(stock, limits);
    for admission in document.admissions.values_mut() {
        admission.share = 0.125;
    }
    let applied = AppliedSpec::validate(&document).expect("a valid document");
    engine_on(&policies, applied);
    let gateway = (registry, policies);

    assert_eq!(
        refused_for(&gateway, 60_001),
        None,
        "over the limit's amount: no wait gives room"
    );
    let larger = single_asked(&gateway, || Stated::nothing().sized(8_000));
    assert!(larger.is_ok(), "a full counter takes a body over its part");
    assert_eq!(refused_for(&gateway, 500).as_deref(), Some("8"));
}
