//! These cases cover four warnings at the start of a document, for a
//! hash ring that no request of its binding can key
//! ([`InForce::warn_of_keyless_rings`]), for an estimate of a request's
//! uncached tokens that its view reads at 256 block hashes or fewer
//! ([`InForce::warn_of_estimate_depth`]), for a pair's binding that
//! stands behind a binding of the `single` plan
//! ([`InForce::warn_of_pairs_behind_singles`]), and for the values of its
//! priority table that no request can claim
//! ([`InForce::warn_of_unclaimed_priorities`]). The engine says each where
//! it takes the document, and a document that is checked and not taken
//! says none. The rule of the second has its rows beside the load limit
//! that reads the estimate. The warning for a queue's `preemptible` that
//! no higher queue acts on is tested in `hold::tests::put_out`.

use std::{collections::BTreeMap, fmt};

use super::*;
use crate::{
    document::spec::{Bounds, CanarySpec, ConsistentHashParams, ScoreStage, ShadowSpec},
    engine::{
        framework::admission::edges::tests::logged,
        in_process::policy_labels::{PolicyLabelHost, PolicyLabels},
    },
    stages::registry::StageRegistry,
    store::MemoryStore,
};

/// A document under the generation `number` that gets both warnings: its
/// view names no source of a key for its ring, and its binding matches by a
/// request's estimated uncached tokens under a view of the default depth.
fn both(number: u64) -> PolicySpec {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = number;
    document.view.routing_key = None;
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
        lines("reads no source of a routing key"),
        lines("estimated uncached tokens"),
    ]
}

/// A document is warned of once at its start where a binding's requests have no
/// source of a routing key and a profile it names scores by a
/// `consistent-hash` stage with no `prefix_tokens`: no request of that
/// binding carries a key, and the stage scores every worker 0 for a request
/// with none. The warning names each such binding by its place. A document
/// put in force is warned of as the first is, and so is one a store
/// applies: a store's engine takes it by the same call.
///
/// The warning includes a pair's side and a ring named only by a shadow or canary.
///
/// Other documents get none. The presets name their sources as they
/// stand, a pair of them too. A ring with `prefix_tokens` keys a request
/// with no key by its prefix. And the ring on the encode side of an `epd`
/// binding places an item by the item's content, whatever keys the
/// request.
#[test]
fn a_ring_whose_requests_have_no_key_source_is_warned_of_at_its_start() {
    let warned = |said: &str| {
        let of_ring = |line: &&str| line.contains("reads no source of a routing key");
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
        document.view.routing_key = None;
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
    let pair = |prefill| PolicySpec::pair_presets(prefill, "round_robin").expect("two presets");
    let mut sided = pair("consistent_hashing");
    assert_eq!(
        warned(&started(sided.clone())),
        0,
        "the pair preset's sources"
    );
    sided.view.routing_key = None;
    assert_eq!(warned(&started(sided)), 1, "a pair's prefill side");

    // A ring that a shadow or a canary alone names.
    let ringed = |mut document: PolicySpec| {
        let ring = preset("consistent_hashing").profiles.into_values().next();
        let ring = ring.expect("the preset's profile");
        document.profiles.insert("ring".into(), ring);
        document
    };
    let under = |side: &str| BTreeMap::from([(side.to_owned(), "ring".to_owned())]);
    let canary = |profile: &str| CanarySpec {
        profile: profile.into(),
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
    drawn.bindings[0].canary = Some(canary("ring"));
    assert_eq!(warned(&started(drawn)), 1, "a canary's ring");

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
    assert!(encode_side.view.routing_key.is_none(), "no source");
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
    keyless.view.routing_key = None;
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

/// The warning names each pair's binding with the first `single` one ahead that shares a model.
#[test]
fn a_pairs_binding_behind_a_single_one_is_warned_of_at_its_start() {
    let warned = |said: &str| {
        let of_order = |line: &&str| line.contains("stands behind a binding of the single plan");
        said.lines().filter(of_order).count()
    };
    let started = |document: &PolicySpec| {
        let checked = AppliedSpec::validate(document).expect("the document validates");
        logged(|| _ = InProcess::new(checked))
    };
    // The binding of `sided`, a preset of several sides, for the models
    // under `pd/`, and a binding of the `random` preset for `model`: the
    // single one stands ahead of the other where `ahead` says so.
    let ordered = |mut sided: PolicySpec, model: &str, ahead: bool| {
        let one = PolicySpec::preset("random").expect("a built-in preset");
        sided.profiles.extend(one.profiles);
        let mut single = one.bindings.into_iter().next().expect("its binding");
        model.clone_into(&mut single.matcher.model);
        "pd/*".clone_into(&mut sided.bindings[0].matcher.model);
        sided.bindings.insert(usize::from(!ahead), single);
        sided
    };
    let pair = || PolicySpec::pair_presets("round_robin", "round_robin").expect("two presets");
    let epd = || {
        let sided = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
        sided.expect("three presets")
    };

    let said = started(&ordered(pair(), "*", true));
    assert_eq!(warned(&said), 1, "once: {said}");
    let cure = "write the pair's bindings first";
    for stated in ["WARN", "generation=1", "bindings=1 behind 0", cure] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    let said = started(&ordered(epd(), "pd/small", true));
    assert_eq!(warned(&said), 1, "an epd binding, one model shared: {said}");

    // Each such binding is named with the first single binding ahead of
    // it that shares a model with it.
    let mut two = ordered(pair(), "chat-*", true);
    let mut every = two.bindings[0].clone();
    "*".clone_into(&mut every.matcher.model);
    two.bindings.insert(1, every);
    let mut second = two.bindings[2].clone();
    "pe/*".clone_into(&mut second.matcher.model);
    two.bindings.push(second);
    let said = started(&two);
    assert_eq!(warned(&said), 1, "one row for the document: {said}");
    assert!(said.contains("bindings=2 behind 1, 3 behind 1"), "{said}");

    let said = started(&ordered(pair(), "*", false));
    assert_eq!(warned(&said), 0, "the pair's binding first: {said}");
    let said = started(&ordered(pair(), "chat-*", true));
    assert_eq!(warned(&said), 0, "no model shared: {said}");
    assert_eq!(warned(&started(&pair())), 0, "a pair's binding alone");
}

/// A `single` binding that a binding ahead shields from the pairs behind is not named.
#[test]
fn a_single_binding_that_no_pair_reaches_first_is_not_warned_of() {
    const PAIR: bool = true;
    const SINGLE: bool = false;
    // The warning's row of a document's start: empty where none is said.
    let row = |document: &PolicySpec| {
        let checked = AppliedSpec::validate(document).expect("the document validates");
        let said = logged(|| _ = InProcess::new(checked));
        let of_order = |line: &&str| line.contains("stands behind a binding of the single plan");
        let rows: Vec<&str> = said.lines().filter(of_order).collect();
        assert!(rows.len() <= 1, "one row at the most: {said}");
        rows.concat()
    };
    // A document of bindings in the order given, each for the models it
    // names: a pair's binding of the presets (`true`), or a single one.
    let ordered = |order: &[(bool, &str)]| {
        let mut document =
            PolicySpec::pair_presets("round_robin", "round_robin").expect("two presets");
        let one = PolicySpec::preset("random").expect("a built-in preset");
        document.profiles.extend(one.profiles);
        let pair = document.bindings.remove(0);
        let single = one.bindings.into_iter().next().expect("its binding");
        for &(sided, model) in order {
            let mut binding = if sided { pair.clone() } else { single.clone() };
            model.clone_into(&mut binding.matcher.model);
            document.bindings.push(binding);
        }
        document
    };

    // The first binding takes every pair of `m`, and the last every other
    // model's: the single binding declines none.
    let said = row(&ordered(&[(PAIR, "m"), (SINGLE, "m"), (PAIR, "*")]));
    assert_eq!(said, "", "every pair of the shared model is taken ahead");
    // Every model of the pair's binding behind is taken ahead of the
    // single binding, which names more.
    let said = row(&ordered(&[
        (PAIR, "pd/*"),
        (SINGLE, "*"),
        (PAIR, "pd/small"),
    ]));
    assert_eq!(said, "", "every pair of the binding behind is taken ahead");

    // No pair's binding stands behind a single one.
    let said = row(&ordered(&[(SINGLE, "a"), (SINGLE, "*")]));
    assert_eq!(said, "", "single bindings alone");
    let said = row(&ordered(&[(PAIR, "m"), (SINGLE, "m"), (SINGLE, "*")]));
    assert_eq!(said, "", "every pair's binding first");

    // Nothing stands ahead of the single binding.
    let said = row(&ordered(&[(SINGLE, "m"), (PAIR, "m")]));
    assert!(said.contains("bindings=1 behind 0"), "{said}");
    // The binding ahead names fewer models than the two share: a pair of
    // a model outside `a*` meets the single binding first.
    let said = row(&ordered(&[(PAIR, "a*"), (SINGLE, "*"), (PAIR, "*")]));
    assert!(said.contains("bindings=2 behind 1"), "{said}");
    // A single binding that an earlier one keeps every request from is
    // not the one named: the first that can decline the pair is.
    let said = row(&ordered(&[(SINGLE, "*"), (SINGLE, "m"), (PAIR, "m")]));
    assert!(said.contains("bindings=2 behind 0"), "{said}");
    // The single binding stands behind the taker of the third binding and
    // is the taker of the fourth: the fourth alone is named.
    let said = row(&ordered(&[
        (PAIR, "ab*"),
        (SINGLE, "a*"),
        (PAIR, "abc"),
        (PAIR, "ax"),
    ]));
    assert!(said.contains("bindings=3 behind 1"), "{said}");
    // Each single binding stands behind a pair's binding of its own
    // models, which shields it from the pairs' bindings of other patterns
    // behind.
    let said = row(&ordered(&[
        (PAIR, "*-a"),
        (PAIR, "*-b"),
        (SINGLE, "*-a"),
        (SINGLE, "*-b"),
        (PAIR, "x-*"),
        (PAIR, "y-*"),
    ]));
    assert_eq!(said, "", "each single binding is shielded");

    // A pair's binding that asks a fact of the request takes not every
    // pair of `m`: the check refuses the single binding behind it.
    let mut asking = ordered(&[(PAIR, "m"), (SINGLE, "m"), (PAIR, "*")]);
    asking.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(4_096),
        max: None,
    });
    let refused = AppliedSpec::validate(&asking).expect_err("a single binding behind it");
    assert!(
        refused.to_string().contains("bindings[1].plan"),
        "{refused}"
    );
}

/// A document is warned of once at its start where values of its priority
/// table stand above every cap that it holds: no request can claim them.
/// The warning names each such value with its number, and no other. A
/// document whose caps reach every value gets none. Neither does one that
/// neither states a priority nor reads one: its engine holds no table.
#[test]
fn the_values_above_every_cap_are_warned_of_at_the_start() {
    let warned = |said: &str| {
        let of_values = |line: &&str| line.contains("no request can claim these values");
        said.lines().filter(of_values).count()
    };
    let started = |more: &str| {
        let written = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"pick":"random"}}}}{more}}}"#
        );
        let document: PolicySpec = serde_json::from_str(&written).expect("a well-formed document");
        let host = StageRegistry::builtin().stating_tenants();
        let checked = AppliedSpec::validate_in(&document, &host, &[]);
        let checked = checked.expect("the document validates");
        logged(|| _ = InProcess::new(checked))
    };
    let table =
        r#","view":{"priority":{"default":4,"values":{"base":4,"team":5,"rush":6,"top":7}}}"#;
    let capped = r#","tenants":{"*":{"max_priority":5},"acme":{"max_priority":-1}}"#;
    let said = started(&format!("{table}{capped}"));
    assert_eq!(warned(&said), 1, "once: {said}");
    for stated in ["WARN", "generation=1", "rush (6), top (7)"] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    assert!(
        !said.contains("team (5)") && !said.contains("base (4)"),
        "{said}"
    );
    // One cap that reaches the highest value: each value can be claimed.
    let reached = r#","tenants":{"acme":{"max_priority":7}}"#;
    assert_eq!(warned(&started(&format!("{table}{reached}"))), 0);
    // The unwritten table: a cap of 100 leaves `system` to nobody, and a
    // section that states a priority and no cap leaves `interactive` too.
    let said = started(r#","tenants":{"acme":{"max_priority":100}}"#);
    assert!(said.contains("values=system (200)"), "{said}");
    let said = started(r#","tenants":{"acme":{"priority":-5}}"#);
    assert!(
        said.contains("values=interactive (100), system (200)"),
        "{said}"
    );
    // A document that neither states a priority nor reads one: its
    // section only lists a tenant, or it writes none.
    assert_eq!(warned(&started(r#","tenants":{"acme":{}}"#)), 0);
    assert_eq!(warned(&started("")), 0);
}
