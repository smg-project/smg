//! The case of a session id issued to a pair ([`IssuedSession`]).

use super::*;
use crate::engine::IssuedSession;

/// The header that holds the host's own id of a request.
const OWN: &str = "x-request-id";

/// A pair's request of the model over `lists` with `headers`, lent
/// `issued`. `again` says that its decode is asked again behind its
/// prefill.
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

/// One own id is one session id at a pair's two decisions. The host lends
/// the request a new value at each call: where the pair is placed, and
/// where its decode is decided again behind its prefill. Both values
/// answer one id. So the decode call reads the key the session's first
/// request pinned, and the pin answers it: the decode stays where a
/// decision by the fewest requests would move it. A request that bears no
/// own id is issued nothing, and its decode call takes the decode that
/// holds the fewest requests.
#[test]
fn one_own_id_is_one_session_id_at_a_pairs_two_decisions() {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers = vec!["x-session-id".to_owned()];
    let rule = serde_json::from_str(
        r#"{"sticky_header":"x-session-id","inflight_cap":65535,"issue_session_id":true}"#,
    );
    document.bindings[0].sessions = Some(rule.expect("a sessions rule"));
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let own = [(OWN, "request-1")];
    let (named, other) = (&lists.decodes[0], &lists.decodes[1]);
    // The session's first request: the second decode holds a request, so
    // the first is picked, and each side's send pins the issued id.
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
    // A request of the same own id, lent a new value at each of its two
    // calls. Behind the prefill's send the two decodes change places, and
    // the pin holds the decode.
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
    // A request that bears no own id: no id, no pin, and the decode call
    // goes by the fewest requests.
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
