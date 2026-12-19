//! The engine emits each applicable warning once when it takes a spec, including through
//! the store. Validation alone is silent. Hosts that start no engine can explicitly call
//! `InProcess::warn_of_start`.
//! The ring warning lists binding positions, including rings used only by a pair side,
//! shadow or canary. The depth warning requires a match or load limit that uses the
//! uncached-token estimate and a depth of at most 256 block hashes. The load limit tests
//! cover the boundary. See `hold::tests::put_out` for `preemptible` queues with no higher
//! queue acting on them.

use std::{collections::BTreeMap, fmt};

use super::*;
use crate::{
    document::spec::{
        Bounds, CanarySpec, ConsistentHashParams, Match, ScoreStage, ShadowSpec, ViewSpec,
    },
    engine::{
        framework::admission::edges::tests::logged,
        in_process::policy_labels::{PolicyLabelHost, PolicyLabels},
    },
    stages::registry::StageRegistry,
    store::MemoryStore,
};

/// The keyless ring and the uncached-token match at shallow depth trigger both warnings.
fn both(number: u64) -> PolicySpec {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = number;
    document.view.routing_key = None;
    document.view.max_block_hashes = 256;
    document.bindings[0].matcher.uncached_tokens = Some(Bounds {
        min: Some(1),
        max: None,
    });
    document
}

/// Placing calls supply the estimate, so bindings may match on it.
fn estimating() -> StageRegistry {
    StageRegistry::builtin().asking_by_placing_calls()
}

fn each_warned(said: &str) -> [usize; 2] {
    let lines = |words: &str| said.lines().filter(|line| line.contains(words)).count();
    [
        lines("reads no source of a routing key"),
        lines("estimated uncached tokens"),
    ]
}

/// A ring with neither a routing key source nor `prefix_tokens` scores every worker zero.
/// An `epd` encoder keys by item content instead and gets no warning.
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

fn checked(number: u64) -> AppliedSpec {
    let applied = AppliedSpec::validate_in(&both(number), &estimating(), &[]);
    applied.expect("the document validates")
}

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
    let mut default_depth = both(3);
    default_depth.view.max_block_hashes = ViewSpec::default().max_block_hashes;
    let default_depth = AppliedSpec::validate_in(&default_depth, &estimating(), &[])
        .expect("the document validates");
    let said = logged(|| _ = engine.apply(default_depth));
    assert_eq!(
        each_warned(&said),
        [1, 0],
        "default depth does not warn: {said}"
    );
}

fn warning_rows(said: &str) -> Vec<&str> {
    let ours = said.lines().filter(|line| each_warned(line) != [0, 0]);
    ours.map(|line| line.split_once(" WARN ").map_or(line, |(_, row)| row))
        .collect()
}

/// After stripping timestamps, the ring and estimate warnings must match startup verbatim.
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

/// The controller resends its current spec each session. Checking a push emits neither warning.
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

/// The warning names the first earlier `single` that can decline a pair for a shared model.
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

const PAIR: bool = true;
const SINGLE: bool = false;

/// A `pd-pair` binding where `order` says `PAIR`, else a `single` one, each of its model.
fn ordered(order: &[(bool, &str)]) -> PolicySpec {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("two presets");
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
}

/// The one row the engine says at its start of the warning whose line holds `words`.
fn row_of(document: &PolicySpec, words: &str) -> String {
    let checked = AppliedSpec::validate(document).expect("the document validates");
    let said = logged(|| _ = InProcess::new(checked));
    let rows: Vec<&str> = said.lines().filter(|line| line.contains(words)).collect();
    assert!(rows.len() <= 1, "one row at the most: {said}");
    rows.concat()
}

#[test]
fn a_single_binding_that_no_pair_reaches_first_is_not_warned_of() {
    let row =
        |document: &PolicySpec| row_of(document, "stands behind a binding of the single plan");

    let said = row(&ordered(&[(PAIR, "m"), (SINGLE, "m"), (PAIR, "*")]));
    assert_eq!(said, "", "every pair of the shared model is taken ahead");
    let said = row(&ordered(&[
        (PAIR, "pd/*"),
        (SINGLE, "*"),
        (PAIR, "pd/small"),
    ]));
    assert_eq!(said, "", "every pair of the binding behind is taken ahead");

    let said = row(&ordered(&[(SINGLE, "a"), (SINGLE, "*")]));
    assert_eq!(said, "", "single bindings alone");
    let said = row(&ordered(&[(PAIR, "m"), (SINGLE, "m"), (SINGLE, "*")]));
    assert_eq!(said, "", "every pair's binding first");

    let said = row(&ordered(&[(SINGLE, "m"), (PAIR, "m")]));
    assert!(said.contains("bindings=1 behind 0"), "{said}");
    // Models outside `a*` still reach the single binding first.
    let said = row(&ordered(&[(PAIR, "a*"), (SINGLE, "*"), (PAIR, "*")]));
    assert!(said.contains("bindings=2 behind 1"), "{said}");
    let said = row(&ordered(&[(SINGLE, "*"), (SINGLE, "m"), (PAIR, "m")]));
    assert!(said.contains("bindings=2 behind 0"), "{said}");
    // `ab*` shields `abc` but leaves `ax` exposed to the single binding.
    let said = row(&ordered(&[
        (PAIR, "ab*"),
        (SINGLE, "a*"),
        (PAIR, "abc"),
        (PAIR, "ax"),
    ]));
    assert!(said.contains("bindings=3 behind 1"), "{said}");
    let said = row(&ordered(&[
        (PAIR, "*-a"),
        (PAIR, "*-b"),
        (SINGLE, "*-a"),
        (SINGLE, "*-b"),
        (PAIR, "x-*"),
        (PAIR, "y-*"),
    ]));
    assert_eq!(said, "", "each single binding is shielded");

    // Matching on a request fact leaves some pairs of `m` uncovered, so validation fails here.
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

/// The warning names the first binding of the plan ahead that asks nothing of a request and names
/// every model of the binding behind.
#[test]
fn a_binding_an_earlier_one_hides_is_warned_of_at_its_start() {
    let row = |document: &PolicySpec| row_of(document, "stands behind one of its plan");

    let said = row(&ordered(&[(SINGLE, "*"), (SINGLE, "m")]));
    let cure = "write it first or remove it";
    for stated in ["WARN", "generation=1", "bindings=1 behind 0", cure] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    let said = row(&ordered(&[
        (SINGLE, "*-b"),
        (SINGLE, "a*"),
        (SINGLE, "*"),
        (SINGLE, "abc"),
        (SINGLE, "x-b"),
    ]));
    assert!(said.contains("bindings=3 behind 1, 4 behind 0"), "{said}");
    let said = row(&ordered(&[
        (SINGLE, "m"),
        (PAIR, "pd/*"),
        (PAIR, "pd/small"),
    ]));
    assert!(
        said.contains("bindings=2 behind 1"),
        "a pair's binding: {said}"
    );
    let mut every = ordered(&[(SINGLE, "m"), (SINGLE, "a*")]);
    let mut empty = every.bindings[0].clone();
    empty.matcher = Match::default();
    every.bindings.insert(0, empty);
    let said = row(&every);
    assert!(
        said.contains("bindings=1 behind 0, 2 behind 0"),
        "behind `match: {{}}`: {said}"
    );

    let said = row(&ordered(&[
        (SINGLE, "m"),
        (SINGLE, "ab*"),
        (SINGLE, "a*"),
        (SINGLE, "*-b"),
        (SINGLE, "*"),
    ]));
    assert_eq!(said, "", "each takes a model no binding ahead names");
    let said = row(&ordered(&[(PAIR, "*"), (SINGLE, "*")]));
    assert_eq!(said, "", "a single request passes over a pair's binding");
    let mut asking = ordered(&[(SINGLE, "*"), (SINGLE, "m")]);
    asking.bindings[0].matcher.prompt_tokens = Some(Bounds {
        min: Some(4_096),
        max: None,
    });
    assert_eq!(
        row(&asking),
        "",
        "the smaller prompts of `m` reach the binding behind"
    );
}

/// The warning lists only priorities above every cap. A spec that neither sets nor reads
/// priorities has no priority table.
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
    let reached = r#","tenants":{"acme":{"max_priority":7}}"#;
    assert_eq!(warned(&started(&format!("{table}{reached}"))), 0);
    // On the default table, a priority without a cap leaves `interactive` unreachable too.
    let said = started(r#","tenants":{"acme":{"max_priority":100}}"#);
    assert!(said.contains("values=system (200)"), "{said}");
    let said = started(r#","tenants":{"acme":{"priority":-5}}"#);
    assert!(
        said.contains("values=interactive (100), system (200)"),
        "{said}"
    );
    assert_eq!(warned(&started(r#","tenants":{"acme":{}}"#)), 0);
    assert_eq!(warned(&started("")), 0);
}
