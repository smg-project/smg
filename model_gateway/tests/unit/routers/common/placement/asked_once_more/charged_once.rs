use super::*;
use crate::routers::common::placement::limit_refusal::counted;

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
