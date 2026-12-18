//! A pair that its second ask places, under a rate limit of its admission:
//! the limit counts the request once. The case stands the family's fleet
//! and its filter under a limit ([`limited_under_keeps`]).

use super::*;
use crate::routers::common::placement::limit_refusal::counted;

/// A pair that its second ask places is charged once. The pair's admission
/// counts two requests a minute, and the first prefill's veto lifts inside
/// the call, as in the family's first case. The first ask is charged ahead
/// of its decision, and a request that is shed keeps its charge. The second
/// ask says that it is asked again, so no limit counts it: the limit passed
/// one request behind the placed call. A call that follows is a new
/// request's, and is counted.
#[test]
fn a_pair_placed_by_its_second_ask_is_charged_once() {
    let limits = serde_json::json!([{ "by": "admission", "requests_per_minute": 2 }]);
    let (registry, policies) = limited_under_keeps(Stands::Down, Some(0), true, Some(limits));
    let asked = || ask(&registry, &policies, PlacementInputs::default(), None);
    assert!(asked().is_ok(), "the second ask places the pair");
    assert_eq!(counted(&policies), [1, 0], "two asks, one charge");
    assert!(asked().is_ok(), "the prefill stands ready");
    assert_eq!(counted(&policies), [2, 0], "a new request is counted");
}
