//! What the gateway answers under a limit of the policy spec in force that
//! states its seconds of burst (`burst_s`). The limit's bucket holds that
//! part of a minute's amount. A wave of requests passes what the bucket
//! holds, and the route answers the next the limit's 429, with the seconds
//! until the bucket has room as its `Retry-After`. A request larger than
//! the bucket is placed from a full bucket, and the one behind it waits its
//! debt out. One over a minute's amount is refused with no `Retry-After`.

use super::{
    limit_refusal::{hint, refusal, single_asked, single_under},
    *,
};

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
