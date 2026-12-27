use super::*;
use crate::engine::IssuedSession;

const OWN: &str = "x-request-id";

fn asked<'a>(
    lists: &'a Lists,
    classes: &'a PartnerClasses,
    (headers, issued): (&'a dyn HeaderRead, &'a IssuedSession<'a>),
    again: bool,
) -> PlaceRequest<'a> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(classes, &Open)));
    request.headers = headers;
    request.issued_session = Some(issued);
    request.decode_again = again;
    request
}

#[test]
fn one_own_id_is_one_session_id_at_a_pairs_two_decisions() {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers = vec!["x-session-id".to_owned()];
    document.view.routing_key = Some(
        serde_json::from_str(r#"{"sources":[{"header":"x-session-id"}]}"#).expect("a routing key"),
    );
    let rule = serde_json::from_str(r#"{"inflight_cap":65535,"issue_session_id":true}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let own = [(OWN, "request-1")];
    let (named, other) = (&lists.decodes[0], &lists.decodes[1]);
    other.increment_load();
    let issued = IssuedSession::over(&own, OWN);
    let mut first = engine
        .place(&asked(&lists, &classes, (&own, &issued), false))
        .expect("a placement");
    assert_eq!(lists.places(&first), (0, 0));
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    other.decrement_load();
    let id = issued.id().expect("an issued id").to_owned();
    assert_eq!(first.routing_key, Some(id.as_str()));
    other.increment_load();
    let (at_first, at_decode) = (
        IssuedSession::over(&own, OWN),
        IssuedSession::over(&own, OWN),
    );
    let request = asked(&lists, &classes, (&own, &at_first), true);
    let later = asked(&lists, &classes, (&own, &at_decode), true);
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (0, 0));
    placement.sent(Side::Prefill);
    other.decrement_load();
    named.increment_load();
    assert_eq!(at_decode.id(), None, "no call has asked this value yet");
    assert_eq!(placement.decode_again(&later), Ok(()));
    assert_eq!(lists.places(&placement), (0, 0), "the pin answers the call");
    named.decrement_load();
    assert_eq!(at_first.id(), Some(id.as_str()));
    assert_eq!(at_decode.id(), Some(id.as_str()), "a new value, one id");
    other.increment_load();
    let bare = IssuedSession::over(&(), OWN);
    let request = asked(&lists, &classes, (&(), &bare), true);
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (0, 0));
    placement.sent(Side::Prefill);
    other.decrement_load();
    named.increment_load();
    assert_eq!(placement.decode_again(&request), Ok(()));
    assert_eq!(lists.places(&placement), (0, 1), "no key, no pin");
    named.decrement_load();
    assert_eq!(bare.id(), None);
}
