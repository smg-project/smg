//! A fact of the request chooses a pair's decode profile, in a gateway: a
//! spec whose `pd-pair` bindings name a decode profile each, taken by the
//! gateway's own check and placed by its one pair selection.

use smg_grand_central::document::{DecodePick, PolicySpec, ProfileNames};
use smg_worker::identity::basic::WorkerType;

use super::{
    tests::{engine_on, pairs_of, pd_registry, supplied_with, MODEL},
    *,
};
use crate::config::RouterConfig;

fn inputs_of(tokens: &[u32]) -> PlacementInputs<'_> {
    PlacementInputs {
        tokens: Some(tokens),
        ..Default::default()
    }
}

/// A gateway takes a spec whose `pd-pair` bindings name a decode profile
/// each: a fact of the request chooses the profile. Here a prompt of eight
/// tokens or more picks its decode by `turned`, a copy of the prefill's
/// round robin, and every other request by `decode`, the fewest requests.
/// While the first decode holds a request, two short pairs take the second
/// decode, and two long pairs take a decode each, in turn. A long pair's
/// decode asked again with a short prompt is decided by the short prompts'
/// binding: it moves off the decode that holds a request, to the one that
/// holds none.
#[test]
fn a_fact_of_the_request_chooses_a_pairs_decode_profile() {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let turned = document.profiles["prefill"].clone();
    document.profiles.insert("turned".to_owned(), turned);
    let mut long = document.bindings[0].clone();
    let sized = serde_json::json!({"min": 8});
    long.matcher.prompt_tokens = serde_json::from_value(sized).expect("a size's bounds");
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("a pair binding names its profiles by side");
    };
    sides.insert("decode".to_owned(), "turned".to_owned());
    document.bindings.insert(0, long);
    let policies = supplied_with(&document, true);
    let settings = RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(None));
    engine_on(
        &policies,
        spec.expect("the gateway's check takes a decode profile for each binding"),
    );

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let worker = |url: &str| registry.get_by_url(url).expect("registered");
    let named = worker("grpc://d:1");
    let (long, short): (Vec<u32>, Vec<u32>) = ((0..8).collect(), (0..4).collect());
    let placed = |tokens: &[u32]| {
        let pairs = pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            inputs_of(tokens),
            Stated::nothing,
            None,
        );
        pair.expect("the engine places the pair")
    };
    let again = |tokens: &[u32], pair: &PlacedPair, ahead: WorkerLoadGuard| {
        let pairs = || pairs_of(&registry, &policies);
        decode_again(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            inputs_of(tokens),
            &pair.decode,
            ahead,
            false,
        )
    };

    // The first decision. The first decode holds a request: the fewest
    // requests take the second decode twice, and a rotation takes each
    // decode once.
    named.increment_load();
    let decodes = |tokens: &[u32]| {
        let mut urls = [0, 1].map(|_| placed(tokens).decode.url().to_owned());
        urls.sort();
        urls
    };
    assert_eq!(decodes(&short), ["grpc://d:2", "grpc://d:2"]);
    assert_eq!(decodes(&long), ["grpc://d:1", "grpc://d:2"]);
    named.decrement_load();

    // The decode asked again, with a short prompt behind a long pair's
    // prefill: the decode the first decision named holds a request, and
    // the short prompts' profile takes the other.
    let pair = placed(&long);
    let first = pair.decode.url().to_owned();
    let held = worker(&first);
    drop(pair.prefill.guard(None));
    let ahead = pair.decode.ahead(None);
    held.increment_load();
    let (moved, guard) = again(&short, &pair, ahead);
    let moved_to = moved.as_ref().map(|decode| decode.url().to_owned());
    let other = ["grpc://d:1", "grpc://d:2"]
        .into_iter()
        .find(|url| *url != first);
    assert_eq!(moved_to.as_deref(), other, "from {first}");
    let decode = moved.as_ref().unwrap_or(&pair.decode);
    drop(decode.sent(guard));
    held.decrement_load();
}
