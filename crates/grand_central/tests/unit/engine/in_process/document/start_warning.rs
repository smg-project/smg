//! The cases of the two warnings a document gets at its start: for a hash
//! ring that no request of its binding can key
//! ([`InForce::warn_of_keyless_rings`]), and for an estimate of a request's
//! uncached tokens that its view reads at 256 block hashes or fewer
//! ([`InForce::warn_of_estimate_depth`]). The engine says each where it
//! takes the document, and a document that is checked and not taken says
//! none. The rule of the second has its rows beside the load limit that
//! reads the estimate.

use std::{collections::BTreeMap, fmt};

use super::*;
use crate::{
    document::spec::{Bounds, CanarySpec, ConsistentHashParams, ScoreStage, ShadowSpec},
    engine::{
        framework::admission::edges::tests::logged,
        in_process::policy_labels::{PolicyLabelHost, PolicyLabels},
        view::Phase,
    },
    stages::registry::StageRegistry,
    store::MemoryStore,
};

/// A document under the generation `number` that gets both warnings: its
/// one binding names no source of a key for its ring, and matches by a
/// request's estimated uncached tokens under a view of the default depth.
fn both(number: u64) -> PolicySpec {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = number;
    document.bindings[0].routing_key = None;
    document.bindings[0].matcher.uncached_tokens = Some(Bounds {
        min: Some(1),
        max: None,
    });
    document
}

/// The catalog of a host whose placing calls take a request's estimate:
/// under it a binding may match by that estimate.
fn estimating() -> StageRegistry {
    StageRegistry::builtin().asking_by_placing_calls()
}

/// How many lines of `said` hold each warning: the ring's, then the
/// estimate's.
fn each_warned(said: &str) -> [usize; 2] {
    let lines = |words: &str| said.lines().filter(|line| line.contains(words)).count();
    [
        lines("names no source of a routing key"),
        lines("estimated uncached tokens"),
    ]
}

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

/// The document of both warnings as a host checks it, under the generation
/// `number`.
fn checked(number: u64) -> AppliedSpec {
    let applied = AppliedSpec::validate_in(&both(number), &estimating(), &[]);
    applied.expect("the document validates")
}

/// A host's start says each warning of its document once. The document's
/// check says none: the engine says both where it takes the checked
/// document. A document put in force says each once the same way.
#[test]
fn a_start_says_each_warning_of_its_document_once() {
    let mut taken = None;
    let said = logged(|| taken = Some(checked(1)));
    assert_eq!(each_warned(&said), [0, 0], "the check: {said}");
    let mut engine = None;
    let taken = taken.expect("the document validates");
    let said = logged(|| engine = Some(InProcess::new(taken)));
    assert_eq!(each_warned(&said), [1, 1], "a start: {said}");
    let of_ring = ["generation=1", "bindings=0"];
    let of_depth = ["depth_blocks=256", "by_match=true", "by_line=false"];
    for stated in ["WARN"].into_iter().chain(of_ring).chain(of_depth) {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    let engine = engine.expect("the engine started");
    let said = logged(|| _ = engine.apply(checked(2)));
    assert_eq!(each_warned(&said), [1, 1], "put in force: {said}");
}

/// The rows of `said` that hold one of the two warnings, each behind its
/// clock.
fn warning_rows(said: &str) -> Vec<&str> {
    let ours = said.lines().filter(|line| each_warned(line) != [0, 0]);
    ours.map(|line| line.split_once(" WARN ").map_or(line, |(_, row)| row))
        .collect()
}

/// The engine's own door says each warning for a host that checks a
/// document and starts no engine, once where the document earns it
/// ([`InProcess::warn_of_start`]). It reads a checked document as a start
/// reads the one it takes: for each stock preset and for the documents of
/// these cases, the door's rows are the start's, word for word.
#[test]
fn the_engines_door_says_of_a_checked_document_what_a_start_says() {
    let earned = checked(1);
    let said = logged(|| InProcess::warn_of_start(&earned));
    assert_eq!(each_warned(&said), [1, 1], "each once: {said}");

    let (stock, estimating) = (StageRegistry::builtin(), estimating());
    let preset = |name| PolicySpec::preset(name).expect("a built-in preset");
    let presets = crate::document::PRESETS.map(preset);
    let mut keyless = preset("consistent_hashing");
    keyless.bindings[0].routing_key = None;
    let both = both(1);
    let held = presets.iter().chain([&keyless]).map(|held| (held, &stock));
    let mut rows = 0;
    for (document, catalog) in held.chain([(&both, &estimating)]) {
        let checked = AppliedSpec::validate_in(document, catalog, &[]);
        let checked = checked.expect("the document validates");
        let at_door = logged(|| InProcess::warn_of_start(&checked));
        let at_start = logged(|| _ = InProcess::new(checked));
        assert_eq!(warning_rows(&at_door), warning_rows(&at_start));
        rows += warning_rows(&at_door).len();
    }
    assert_eq!(rows, 3, "the keyless ring's row and the two of both");
}

/// A spec that a controller pushes says no warning at its pass. A
/// controller pushes its standing spec at every session: the pass finds the
/// document that the engine runs, nothing is put in force, and the log holds
/// neither warning. The pass of a spec that differs says none either: the
/// engine says each once where it takes that spec.
#[cfg(feature = "follower")]
#[test]
fn a_pushed_spec_says_no_warning_at_its_pass() {
    use crate::document::operator::{pushed_against, Format};

    let catalog = estimating();
    let engine = InProcess::new(checked(1));
    let pass = |document: &PolicySpec| {
        let bytes = serde_json::to_vec(document).expect("the document as JSON");
        pushed_against(&engine.spec(), &catalog, &[], &bytes, Format::Json)
    };
    let mut passed = None;
    let said = logged(|| passed = pass(&both(1)).ok());
    let (next, _) = passed.expect("the pass takes the standing document");
    assert!(next.is_none(), "the engine runs it already");
    assert_eq!(each_warned(&said), [0, 0], "the standing spec: {said}");

    let mut other = both(1);
    other.explain.sample = 1;
    let mut passed = None;
    let said = logged(|| passed = pass(&other).ok());
    let (next, _) = passed.expect("the pass takes a spec that differs");
    assert_eq!(each_warned(&said), [0, 0], "another spec's pass: {said}");
    let next = next.expect("a document the engine does not run");
    let said = logged(|| _ = engine.apply(next));
    assert_eq!(each_warned(&said), [1, 1], "where it is taken: {said}");
}

/// A host of policy labels whose every build is the document of both
/// warnings, under the number asked.
struct Unchanged;

impl PolicyLabelHost for Unchanged {
    fn respec(
        &self,
        _: &BTreeMap<String, String>,
        generation: u64,
        _: Option<(&str, &str)>,
    ) -> Option<(PolicySpec, AppliedSpec)> {
        Some((both(generation), checked(generation)))
    }

    fn before_apply(&self, _: PolicySpec, _: &AppliedSpec) -> Option<PolicySpec> {
        None
    }

    fn applied(&self, _: u64, _: usize) {}

    fn stale(&self, _: Option<PolicySpec>, _: &dyn fmt::Display) {}
}

/// A spec built for a worker's policy label that says what the standing
/// one says is checked by its host and dropped: nothing is put in force,
/// and the log holds neither warning.
#[test]
fn a_labels_spec_that_says_what_stands_says_no_warning() {
    let engine = InProcess::new(checked(1));
    let labels = PolicyLabels::new(Unchanged);
    let mut put = true;
    let said = logged(|| put = labels.registered(&engine, "m-a", Some("random")));
    assert!(!put, "nothing is put in force");
    assert_eq!(engine.spec().generation(), 1, "the standing one stays");
    assert_eq!(each_warned(&said), [0, 0], "a spec that stands: {said}");
}
