//! The case of the warning a document gets at its start for a hash ring
//! that no request of its binding can key
//! ([`InForce::warn_of_keyless_rings`]).

use std::collections::BTreeMap;

use super::*;
use crate::{
    document::spec::{CanarySpec, ConsistentHashParams, ScoreStage, ShadowSpec},
    engine::{framework::admission::edges::tests::logged, view::Phase},
    store::MemoryStore,
};

/// A document is warned of once at its start where a binding names no
/// source of a routing key and a profile it names scores by a
/// `consistent-hash` stage with no `prefix_tokens`: no request of that
/// binding carries a key, and the stage scores every worker 0 for a request
/// with none. The warning names each such binding by its place. A document
/// put in force is warned of as the first is, and so is one a store
/// applies: a store's engine takes it by the same call.
///
/// Each arm of the rule has its row. A binding of the encode phase alone
/// counts: under one profile its request stands alone, keyed by the
/// binding's own sources. So does a pair's side, and a ring that a shadow
/// or a canary alone names: a shadow by name and by side, a canary by its
/// `profile` and by its `profiles`.
///
/// Other documents get none. The presets name their sources as they
/// stand, a pair of them too. A ring with `prefix_tokens` keys a request
/// with no key by its prefix. And the ring on the encode side of an `epd`
/// binding places an item by the item's content, whatever keys the
/// request.
#[test]
fn a_ring_whose_binding_names_no_key_source_is_warned_of_at_its_start() {
    let warned = |said: &str| {
        let of_ring = |line: &&str| line.contains("names no source of a routing key");
        said.lines().filter(of_ring).count()
    };
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    let checked = |mut document: PolicySpec, number: u64| {
        document.generation = number;
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let started = |document: PolicySpec| logged(|| _ = InProcess::new(checked(document, 1)));
    let keyless = || {
        let mut document = preset("consistent_hashing");
        document.bindings[0].routing_key = None;
        document
    };

    let mut engine = None;
    let said = logged(|| engine = Some(InProcess::new(checked(keyless(), 1))));
    assert_eq!(warned(&said), 1, "once: {said}");
    for stated in ["WARN", "generation=1", "bindings=0"] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    let engine = engine.expect("the engine started");
    let said = logged(|| {
        let applied = engine.apply(checked(keyless(), 2));
        applied.expect("a number above the standing one");
    });
    assert_eq!(warned(&said), 1, "a document put in force: {said}");
    let store = MemoryStore::new();
    let said = logged(|| {
        let applied = store.apply(checked(keyless(), 1));
        applied.expect("a number above the standing one");
    });
    assert_eq!(warned(&said), 1, "a document a store applies: {said}");
    let mut encodes = keyless();
    encodes.bindings[0].matcher.phase = vec![Phase::Encode];
    assert_eq!(warned(&started(encodes)), 1, "a lone encode request");
    let pair = |prefill| PolicySpec::pair_presets(prefill, "round_robin").expect("two presets");
    let mut sided = pair("consistent_hashing");
    assert_eq!(warned(&started(sided.clone())), 0, "a pair's own sources");
    sided.bindings[0].routing_key = None;
    assert_eq!(warned(&started(sided)), 1, "a pair's prefill side");

    // A ring that a shadow or a canary alone names.
    let ringed = |mut document: PolicySpec| {
        let ring = preset("consistent_hashing").profiles.into_values().next();
        let ring = ring.expect("the preset's profile");
        document.profiles.insert("ring".into(), ring);
        document
    };
    let under = |side: &str| BTreeMap::from([(side.to_owned(), "ring".to_owned())]);
    let canary = |profile: &str, profiles| CanarySpec {
        profile: profile.to_owned(),
        profiles,
        percent: Some(10),
        tenants: Vec::new(),
        header: None,
    };
    let mut shadowed = ringed(preset("round_robin"));
    shadowed.bindings[0].shadow = Some(ShadowSpec::Profile("ring".into()));
    assert_eq!(warned(&started(shadowed)), 1, "a shadow's ring");
    let mut shadowed = ringed(pair("round_robin"));
    shadowed.bindings[0].shadow = Some(ShadowSpec::Sides(under("prefill")));
    assert_eq!(warned(&started(shadowed)), 1, "the ring of a side's shadow");
    let mut drawn = ringed(preset("round_robin"));
    drawn.bindings[0].canary = Some(canary("ring", BTreeMap::new()));
    assert_eq!(warned(&started(drawn)), 1, "a canary's ring");
    let mut drawn = ringed(preset("round_robin"));
    drawn.bindings[0].canary = Some(canary("", under("single")));
    assert_eq!(
        warned(&started(drawn)),
        1,
        "the ring a canary's profiles name"
    );

    for stock in ["consistent_hashing", "prefix_hash", "round_robin"] {
        assert_eq!(warned(&started(preset(stock))), 0, "{stock} as it stands");
    }
    let mut by_prefix = keyless();
    let stage = ConsistentHashParams {
        prefix_tokens: Some(128),
        ..ConsistentHashParams::default()
    };
    let profile = by_prefix.profiles.get_mut("consistent_hashing");
    profile.expect("the preset's profile").score = vec![ScoreStage::ConsistentHash(stage).into()];
    assert_eq!(warned(&started(by_prefix)), 0, "a ring keyed by a prefix");
    let encode_side = PolicySpec::epd_presets("consistent_hashing", "round_robin", "round_robin");
    let encode_side = encode_side.expect("three presets");
    assert!(encode_side.bindings[0].routing_key.is_none(), "no source");
    assert_eq!(warned(&started(encode_side)), 0, "an encode side's ring");
}
