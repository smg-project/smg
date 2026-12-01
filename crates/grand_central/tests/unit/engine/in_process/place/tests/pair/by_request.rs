//! The cases of a pair placed under a document whose pair bindings ask a
//! fact of the request. The call makes the request, and the binding the
//! request takes decides the pair's first decision and names its kept
//! record. A decode decided again on the placement asks no fact of the
//! request it is handed.

use super::*;
use crate::document::spec::Bounds;

/// A prompt the document's first binding takes, and one it leaves to the
/// second.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The stock pair document, round robin for its prefills and the fewest
/// requests for its decodes, stated by two bindings. A prompt of eight
/// token ids or more pairs under the prefill profile `long`, a copy of the
/// preset's, and every other request under `prefill`. Both bindings name
/// the one decode profile. A pair's decode is picked after its prefill,
/// and every decision is kept as a sample.
fn sized_pairs() -> PolicySpec {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.explain.sample = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let long = document.profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), long);
    let mut first = document.bindings[0].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    first
        .profiles
        .insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, first);
    document
}

/// [`sized_pairs`] in a host's engine.
fn pairs_by_size() -> &'static InProcess {
    hosted(engine_of(&sized_pairs()))
}

/// A pair is placed by the binding its prompt's size names among its
/// model's pair bindings. The placement names that binding's prefill
/// profile by its label, beside the one decode profile the model's pair
/// bindings name, and the record kept of the decision names the binding.
/// A request that states no prompt has the size zero.
#[test]
fn a_pair_is_placed_by_the_binding_its_prompt_size_names() {
    let engine = pairs_by_size();
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let placed_by = |tokens: Option<&'static [u32]>, id: &'static str| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = tokens;
        request.request_id = Some(id);
        let placement = engine.place(&request).expect("a placement");
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        let names = record.names(engine.standing_spec().engine());
        assert_eq!(names.expect("its names").plan, "pd-pair", "{id}");
        (placement.profile, placement.decode_profile, record.binding)
    };
    let decode = Some("decode");
    assert_eq!(placed_by(Some(LONG), "eight"), ("long", decode, Some(0)));
    assert_eq!(
        placed_by(Some(SHORT), "seven"),
        ("prefill", decode, Some(1))
    );
    assert_eq!(placed_by(None, "none"), ("prefill", decode, Some(1)));
}

/// A pair's request that names a profile is placed as one that names none,
/// under a document whose pair bindings ask a fact of the request. A pair's
/// binding cannot say `override: allowed` there, so the binding that takes
/// the request ignores the name, whatever another binding says. Here a
/// binding of one profile, of another model, says the word. The call finds
/// the pair's binding by the request, and the pair is placed by the binding
/// its prompt's size names.
#[test]
fn a_pairs_name_is_ignored_beside_a_match_on_the_request() {
    let mut document = sized_pairs();
    let allowed = r#"{"match":{"model":"other-*"},"profile":"decode","override":"allowed"}"#;
    let allowed = serde_json::from_str(allowed).expect("a binding");
    document.bindings.insert(0, allowed);
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    for (tokens, id, prefill, binding) in
        [(LONG, "eight", "long", 1), (SHORT, "seven", "prefill", 2)]
    {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.request_id = Some(id);
        let placement = engine.place_overriding(&request, b"decode");
        let placement = placement.expect("a placement");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")), "{id}");
        let record = engine.explained(id.as_bytes());
        let record = record.expect("the decision is kept");
        assert_eq!(record.binding, Some(binding), "{id}");
    }
}

/// A pair's decode decided again on its placement asks no fact of the
/// request its call is handed. The model's pair bindings name one decode
/// profile, so a call that states a size of the other binding runs it: the
/// decode that holds the fewest requests at the call is taken, whatever the
/// first decision named, and the placement names its two profiles as it
/// did.
#[test]
fn a_decode_decided_again_runs_the_one_decode_profile_whatever_size_its_call_states() {
    let engine = pairs_by_size();
    let lists = Lists::of(1, 2);
    let classes = lists.every();
    let sized = |tokens: &'static [u32]| {
        let pair = lists.under(&classes, &Open);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
        request.prompt.tokens = Some(tokens);
        request.decode_again = true;
        request
    };
    let (named, other) = (&lists.decodes[0], &lists.decodes[1]);
    for (first, again, prefill) in [(LONG, SHORT, "long"), (SHORT, LONG, "prefill")] {
        let (asked, called) = (sized(first), sized(again));
        // At the first call the second decode holds a request. Behind the
        // prefill's send the two change places.
        other.increment_load();
        let mut placement = engine.place(&asked).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0), "{prefill}");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")));
        placement.sent(Side::Prefill);
        other.decrement_load();
        named.increment_load();
        assert_eq!(placement.decode_again(&called), Ok(()), "{prefill}");
        assert_eq!(lists.places(&placement), (0, 1), "{prefill}");
        let labels = (placement.profile, placement.decode_profile);
        assert_eq!(labels, (prefill, Some("decode")));
        named.decrement_load();
    }
}
