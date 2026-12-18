//! What the gateway answers under a limit of the policy spec in force that
//! states its seconds of burst (`burst_s`). The limit's bucket holds that
//! part of a minute's amount. A wave of requests passes what the bucket
//! holds, and the route answers the next the limit's 429, with the seconds
//! until the bucket has room as its `Retry-After`. A request larger than
//! the bucket is placed from a full bucket, and the one behind it waits its
//! debt out. One over a minute's amount is refused with no `Retry-After`.
//!
//! A gateway that reads a `share` holds that part of each amount. A request
//! that asks more than the gateway's part, and no more than the limit
//! states, is placed from a full counter as well.

use smg_grand_central::document::{AppliedSpec, PolicySpec};

use super::{
    hold::limited_spec,
    limit_refusal::{hint, refusal, single_asked, single_under},
    tests::{engine_on, pd_registry},
    *,
};
use crate::config::types::PolicyConfig;

/// One limit by admission in `enforce`, as a spec writes it: `amount` of
/// `unit` a minute, in a bucket of `seconds` of them.
fn bursting(unit: &str, amount: u32, seconds: u32) -> serde_json::Value {
    serde_json::json!([{ "by": "admission", unit: amount, "burst_s": seconds, "mode": "enforce" }])
}

/// The `Retry-After` of the limit's 429 that a single route answers one
/// request of `gateway` with a body of `tokens` tokens: `None` where the
/// answer sends none. The request must be refused.
fn refused_for(gateway: &(WorkerRegistry, PolicyRegistry), tokens: u32) -> Option<String> {
    let Err(verdict) = single_asked(gateway, || Stated::nothing().sized(tokens)) else {
        panic!("a body of {tokens} tokens is past the bucket");
    };
    hint(&refusal(*verdict)).map(str::to_owned)
}

/// A limit that states two seconds of burst keeps a bucket of two seconds
/// of its rate. Sixty requests a minute pass two at once, and the third is
/// answered the limit's 429 with the second that fills one. Sixty tokens a
/// minute hold two: a body of four is placed from the full bucket, the
/// next request waits until the four are paid and the bucket has room, and
/// a body over the minute's sixty is refused with no `Retry-After`.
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

/// A gateway that holds an eighth of a limit of 60,000 tokens a minute
/// keeps 7,500 of them. A body of 8,000 asks more than that part and no
/// more than the limit states: it is placed from the full counter. The
/// request behind it is answered the limit's 429 with the seconds until
/// the refill has paid, and a body over the limit's 60,000 is refused with
/// no `Retry-After`.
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
