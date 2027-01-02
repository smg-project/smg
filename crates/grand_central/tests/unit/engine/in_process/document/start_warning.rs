//! The engine emits each applicable warning once when it takes a spec, including through the store.
//! Validation alone is silent.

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
    shadowed.bindings[0].compare = Some(ShadowSpec::Profile("ring".into()));
    assert_eq!(warned(&started(shadowed)), 1, "a shadow's ring");
    let mut shadowed = ringed(pair("round_robin"));
    shadowed.bindings[0].compare = Some(ShadowSpec::Sides(under("prefill")));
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
    let reached = r#","tenants":{"*":{"max_priority":4},"acme":{"max_priority":7}}"#;
    assert_eq!(warned(&started(&format!("{table}{reached}"))), 0);
    let said = started(r#","tenants":{"*":{"max_priority":0},"acme":{"max_priority":100}}"#);
    assert!(said.contains("values=system (200)"), "{said}");
    let said = started(r#","tenants":{"*":{"max_priority":0},"acme":{"priority":-5}}"#);
    assert!(
        said.contains("values=interactive (100), system (200)"),
        "{said}"
    );
    assert_eq!(
        warned(&started(r#","tenants":{"acme":{"max_priority":100}}"#)),
        0
    );
    assert_eq!(
        warned(&started(r#","tenants":{"acme":{"priority":-5}}"#)),
        0
    );
    assert_eq!(warned(&started(r#","tenants":{"acme":{}}"#)), 0);
    assert_eq!(warned(&started("")), 0);
}

#[test]
fn a_scheduler_queue_above_every_reachable_priority_is_warned_of_at_the_start() {
    let warned = |said: &str| {
        said.lines()
            .filter(|line| line.contains("sits above the highest priority reachable"))
            .count()
    };
    let checked = |more: &str, queues: &str| {
        let written = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"pick":"random"}}}},
                "admissions":{{"sla":{{
                    "load_limits":{{"single":[{{"limit":10,"metrics":[{{"name":"sent.requests"}}]}}]}},
                    "scheduler":{{"retry_after_s":{{"min":1,"max":5}},"queues":[{queues}]}}}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"sla"}}]{more}}}"#
        );
        let document: PolicySpec = serde_json::from_str(&written).expect("well-formed document");
        let host = StageRegistry::builtin()
            .stating_tenants()
            .holding_requests();
        AppliedSpec::validate_in(&document, &host, &[]).expect("document validates")
    };
    let three_bands = r#"{"priority":100,"size":10,"timeout_ms":1000},
        {"priority":0,"size":10,"timeout_ms":1000},
        {"priority":-100,"size":10,"timeout_ms":1000}"#;

    let capped = checked(r#","tenants":{"*":{"max_priority":0}}"#, three_bands);
    let at_door = logged(|| InProcess::warn_of_start(&capped));
    assert_eq!(warned(&at_door), 1, "warn_of_start: {at_door}");
    for expected in [
        "WARN",
        "generation=1",
        "highest=0",
        "admissions=sla",
        "lower the priority of the queue that takes band 0",
    ] {
        assert!(at_door.contains(expected), "{expected}: {at_door}");
    }
    let at_start = logged(|| _ = InProcess::new(capped));
    assert_eq!(warned(&at_start), 1, "InProcess::new: {at_start}");

    let low_table = checked(
        r#","view":{"priority":{"values":{"default":0,"bulk":-100}}}"#,
        three_bands,
    );
    let said = logged(|| InProcess::warn_of_start(&low_table));
    assert_eq!(warned(&said), 1, "low view.priority table: {said}");

    let reachable_open = checked("", three_bands);
    assert_eq!(
        warned(&logged(|| InProcess::warn_of_start(&reachable_open))),
        0
    );

    let reachable_vip = checked(
        r#","tenants":{"*":{"max_priority":0},"vip":{"max_priority":100}}"#,
        three_bands,
    );
    assert_eq!(
        warned(&logged(|| InProcess::warn_of_start(&reachable_vip))),
        0
    );

    let two_bands = r#"{"priority":100,"size":10,"timeout_ms":1000},
        {"priority":-100,"size":10,"timeout_ms":1000}"#;
    let zero_reaches_top = checked(r#","tenants":{"*":{"max_priority":0}}"#, two_bands);
    assert_eq!(
        warned(&logged(|| InProcess::warn_of_start(&zero_reaches_top))),
        0
    );

    use crate::stages::registry::Callers;
    struct HostWarns(bool);
    impl Callers for HostWarns {
        fn warns_of_unreached_queues(&self) -> bool {
            self.0
        }
    }
    let written = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":2,
            "tenants":{{"*":{{"max_priority":0}}}},
            "profiles":{{"p":{{"pick":"random"}}}},
            "admissions":{{"sla":{{
                "load_limits":{{"single":[{{"limit":10,"metrics":[{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":1,"max":5}},"queues":[{three_bands}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"sla"}}]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&written).expect("well-formed document");
    let host_quiet = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests()
        .resolving_callers(HostWarns(true));
    let quiet = AppliedSpec::validate_in(&doc, &host_quiet, &[]).expect("validates");
    assert_eq!(warned(&logged(|| InProcess::warn_of_start(&quiet))), 0);
    let host_delegates = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests()
        .resolving_callers(HostWarns(false));
    let loud = AppliedSpec::validate_in(&doc, &host_delegates, &[]).expect("validates");
    assert_eq!(warned(&logged(|| InProcess::warn_of_start(&loud))), 1);
}

#[test]
fn an_unreferenced_priority_header_in_view_headers_is_warned_of_at_the_start() {
    use crate::{
        document::spec::Needs,
        engine::{
            framework::{Scorer, TieBand},
            view::{Candidate, RequestFacts},
        },
        stages::Lifecycle,
    };

    #[derive(Debug)]
    struct CustomScorer {
        name: &'static str,
        reads_headers: bool,
    }

    impl Lifecycle for CustomScorer {}

    impl Scorer for CustomScorer {
        fn name(&self) -> &'static str {
            self.name
        }

        fn needs(&self) -> Needs {
            if self.reads_headers {
                Needs::NONE.with_headers()
            } else {
                Needs::NONE.with_loads()
            }
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let warned = |said: &str| {
        said.lines()
            .filter(|line| line.contains("has no effect on priority"))
            .count()
    };
    let check = |json: &str, catalog: &StageRegistry| {
        let document: PolicySpec = serde_json::from_str(json).expect("well-formed document");
        AppliedSpec::validate_in(&document, catalog, &[]).expect("document validates")
    };
    let stock = StageRegistry::builtin();

    let bare = check(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"headers":["x-smg-priority"]},
            "profiles":{"p":{"pick":"random"}}}"#,
        &stock,
    );
    let said = logged(|| InProcess::warn_of_start(&bare));
    assert_eq!(warned(&said), 1, "bare: {said}");
    for expected in [
        "WARN",
        "generation=1",
        "path=view.headers[0]",
        "header=x-smg-priority",
    ] {
        assert!(said.contains(expected), "{expected}: {said}");
    }

    let second = check(
        r#"{"apiVersion":"smg.policy/v1","generation":2,
            "view":{"headers":["x-session-id","x-smg-priority"]},
            "profiles":{"p":{"pick":"random"}}}"#,
        &stock,
    );
    let said = logged(|| InProcess::warn_of_start(&second));
    assert_eq!(warned(&said), 1, "index 1: {said}");
    assert!(said.contains("path=view.headers[1]"), "{said}");

    let explicit_stock = check(
        r#"{"apiVersion":"smg.policy/v1","generation":3,
            "view":{"headers":["x-smg-priority"],
                    "priority":{"header":"x-smg-priority",
                                "values":{"system":200,"interactive":100,"default":0,"bulk":-100},
                                "default":0}},
            "profiles":{"p":{"pick":"random"}}}"#,
        &stock,
    );
    let said = logged(|| InProcess::warn_of_start(&explicit_stock));
    assert_eq!(warned(&said), 1, "explicit stock table: {said}");

    let custom_priority = check(
        r#"{"apiVersion":"smg.policy/v1","generation":4,
            "view":{"headers":["x-tier"],
                    "priority":{"header":"x-tier","values":{"high":100,"low":-100},"default":0}},
            "profiles":{"p":{"pick":"random"}}}"#,
        &stock,
    );
    let said = logged(|| InProcess::warn_of_start(&custom_priority));
    assert_eq!(warned(&said), 1, "custom priority header: {said}");
    assert!(said.contains("header=x-tier"), "{said}");

    let holding = StageRegistry::builtin().holding_requests();
    let queued = check(
        r#"{"apiVersion":"smg.policy/v1","generation":5,
            "view":{"headers":["x-smg-priority"]},
            "profiles":{"p":{"pick":"random"}},
            "admissions":{"sla":{
                "load_limits":{"single":[{"limit":10,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"priority":100,"size":10,"timeout_ms":1000},
                              {"priority":0,"size":10,"timeout_ms":1000}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"sla"}]}"#,
        &holding,
    );
    assert_eq!(warned(&logged(|| _ = InProcess::new(queued))), 1);

    for (label, json) in [
        (
            "match.header",
            r#"{"apiVersion":"smg.policy/v1","generation":6,
                "view":{"headers":["x-smg-priority"]},
                "profiles":{"p":{"pick":"random"}},
                "bindings":[{"match":{"model":"*","header":{"name":"x-smg-priority","values":["fast"]}},"profile":"p"}]}"#,
        ),
        (
            "canary.header",
            r#"{"apiVersion":"smg.policy/v1","generation":7,
                "view":{"headers":["x-smg-priority"]},
                "profiles":{"p":{"pick":"random"},"c":{"pick":"random"}},
                "bindings":[{"match":{"model":"*"},"profile":"p","canary":{"profile":"c","header":{"name":"x-smg-priority","values":["fast"]}}}]}"#,
        ),
        (
            "routing_key",
            r#"{"apiVersion":"smg.policy/v1","generation":8,
                "view":{"headers":["x-smg-priority"],"routing_key":{"sources":[{"header":"x-smg-priority"}]}},
                "profiles":{"p":{"pick":"random"}}}"#,
        ),
        (
            "absent",
            r#"{"apiVersion":"smg.policy/v1","generation":9,
                "profiles":{"p":{"pick":"random"}}}"#,
        ),
    ] {
        let spec = check(json, &stock);
        let said = logged(|| InProcess::warn_of_start(&spec));
        assert_eq!(warned(&said), 0, "{label}: {said}");
    }

    let mut with_stages = StageRegistry::builtin();
    with_stages
        .scorer("pack", || {
            Box::new(CustomScorer {
                name: "pack",
                reads_headers: false,
            })
        })
        .expect("free scorer name");
    with_stages
        .scorer("header-reader", || {
            Box::new(CustomScorer {
                name: "header-reader",
                reads_headers: true,
            })
        })
        .expect("free scorer name");
    let non_reader = check(
        r#"{"apiVersion":"smg.policy/v1","generation":10,
            "view":{"headers":["x-smg-priority"]},
            "profiles":{"p":{"score":["pack"],"pick":"best"}}}"#,
        &with_stages,
    );
    let said = logged(|| InProcess::warn_of_start(&non_reader));
    assert_eq!(warned(&said), 1, "load-only custom stage: {said}");

    let reader = check(
        r#"{"apiVersion":"smg.policy/v1","generation":11,
            "view":{"headers":["x-smg-priority"]},
            "profiles":{"p":{"score":["header-reader"],"pick":"best"}}}"#,
        &with_stages,
    );
    let said = logged(|| InProcess::warn_of_start(&reader));
    assert_eq!(warned(&said), 0, "header-reading custom stage: {said}");
}

#[test]
fn a_bucket_scorer_on_a_non_prefill_side_is_warned_of_at_its_start() {
    fn bucket_rows(said: &str) -> Vec<&str> {
        said.lines()
            .filter(|line| line.contains("only scores `prefill`"))
            .map(|line| line.split_once(" WARN ").map_or(line, |(_, row)| row))
            .collect()
    }
    fn one_bucket_row<'a>(said: &'a str, label: &str) -> &'a str {
        let rows = bucket_rows(said);
        assert_eq!(rows.len(), 1, "{label}: {said}");
        rows[0]
    }
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    let parse = |json: &str| serde_json::from_str::<PolicySpec>(json).expect("a valid document");
    let validated = |mut document: PolicySpec, number: u64| {
        document.generation = number;
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let started = |document: PolicySpec| logged(|| _ = InProcess::new(validated(document, 1)));

    let mut spec = None;
    let said = logged(|| spec = Some(validated(preset("bucket"), 1)));
    assert!(
        bucket_rows(&said).is_empty(),
        "validation is silent: {said}"
    );
    let spec = spec.expect("validated bucket preset");
    let at_door = logged(|| InProcess::warn_of_start(&spec));
    let door_row = one_bucket_row(&at_door, "warn_of_start");
    for expected in ["outside `prefill`", "0.0", "random routing", "generation=1"] {
        assert!(door_row.contains(expected), "{expected}: {door_row}");
    }
    assert!(
        door_row.ends_with("bindings=0 (single, profile bucket)"),
        "exact bindings: {door_row}"
    );
    let mut engine = None;
    let at_start = logged(|| engine = Some(InProcess::new(spec)));
    assert_eq!(bucket_rows(&at_door), bucket_rows(&at_start));
    let engine = engine.expect("engine started");
    let on_apply = logged(|| {
        engine
            .apply(validated(preset("bucket"), 2))
            .expect("higher generation applies");
    });
    let apply_row = one_bucket_row(&on_apply, "apply");
    assert!(apply_row.contains("generation=2"), "{apply_row}");
    assert!(
        apply_row.ends_with("bindings=0 (single, profile bucket)"),
        "{apply_row}"
    );
    let store = MemoryStore::new();
    let on_store = logged(|| {
        store
            .apply(validated(preset("bucket"), 1))
            .expect("store applies generation 1");
    });
    let store_row = one_bucket_row(&on_store, "store apply");
    assert!(
        store_row.ends_with("bindings=0 (single, profile bucket)"),
        "{store_row}"
    );

    for implicit in [
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"b":{"filter":["healthy"],"score":["bucket"],"pick":"best"}}}"#,
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"b":{"filter":["healthy"],
              "score":[{"bucket":{"abs_threshold":32,"rel_threshold":2.0,"adjust_interval_s":10}}],
              "pick":"best"}}}"#,
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"b":{"filter":["healthy"],"score":["bucket","least-load"],"pick":"best"}}}"#,
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"b":{"filter":["healthy"],"score":["bucket","bucket","bucket"],"pick":"best"}}}"#,
    ] {
        let said = started(parse(implicit));
        let row = one_bucket_row(&said, implicit);
        assert!(row.ends_with("bindings=0 (single, profile b)"), "{row}");
    }

    let with_bucket = |mut document: PolicySpec| {
        let profile = preset("bucket")
            .profiles
            .into_values()
            .next()
            .expect("bucket profile");
        document.profiles.insert("b".into(), profile);
        document
    };
    let canary = |profile: &str| CanarySpec {
        profile: profile.into(),
        percent: Some(10),
        tenants: Vec::new(),
        header: None,
    };
    let mut compare_single = with_bucket(preset("round_robin"));
    compare_single.bindings[0].compare = Some(ShadowSpec::Profile("b".into()));
    let said = started(compare_single);
    assert!(one_bucket_row(&said, "single compare").ends_with("bindings=0 (single, profile b)"));

    let mut canary_single = with_bucket(preset("round_robin"));
    canary_single.bindings[0].canary = Some(canary("b"));
    let said = started(canary_single);
    assert!(one_bucket_row(&said, "single canary").ends_with("bindings=0 (single, profile b)"));

    let mut same_twice = preset("bucket");
    same_twice.bindings[0].canary = Some(canary("bucket"));
    let said = started(same_twice);
    let row = one_bucket_row(&said, "dedup same profile on single");
    assert!(
        row.ends_with("bindings=0 (single, profile bucket)"),
        "{row}"
    );

    let mut all_three = with_bucket(preset("bucket"));
    let cmp_profile = all_three.profiles["b"].clone();
    all_three.profiles.insert("b_cmp".into(), cmp_profile);
    all_three.bindings[0].compare = Some(ShadowSpec::Profile("b_cmp".into()));
    all_three.bindings[0].canary = Some(canary("b"));
    let said = started(all_three);
    let row = one_bucket_row(&said, "distinct profiles on single");
    assert!(
        row.ends_with(
            "bindings=0 (single, profile b), 0 (single, profile b_cmp), 0 (single, profile bucket)"
        ),
        "{row}"
    );

    let pair = |p, d| PolicySpec::pair_presets(p, d).expect("pair presets");
    let epd = |e, p, d| PolicySpec::epd_presets(e, p, d).expect("epd presets");
    let prefill_pair = validated(pair("bucket", "round_robin"), 1);
    assert!(
        bucket_rows(&logged(|| InProcess::warn_of_start(&prefill_pair))).is_empty(),
        "pd-pair prefill emits zero warnings via warn_of_start"
    );
    assert!(
        bucket_rows(&logged(|| _ = InProcess::new(prefill_pair))).is_empty(),
        "pd-pair prefill emits zero warnings at start"
    );
    assert!(
        bucket_rows(&started(epd("round_robin", "bucket", "round_robin"))).is_empty(),
        "epd prefill emits zero warnings"
    );

    let said = started(pair("round_robin", "bucket"));
    assert!(
        one_bucket_row(&said, "pd-pair decode").ends_with("bindings=0 (decode, profile decode)")
    );

    let said = started(pair("bucket", "bucket"));
    assert!(one_bucket_row(&said, "pd-pair both sides")
        .ends_with("bindings=0 (decode, profile decode)"));

    let side_map = |side: &str| BTreeMap::from([(side.to_owned(), "b".to_owned())]);
    let mut compare_prefill = with_bucket(pair("round_robin", "round_robin"));
    compare_prefill.bindings[0].compare = Some(ShadowSpec::Sides(side_map("prefill")));
    assert!(
        bucket_rows(&started(compare_prefill)).is_empty(),
        "pd-pair compare prefill emits zero warnings"
    );
    let mut compare_decode = with_bucket(pair("round_robin", "round_robin"));
    compare_decode.bindings[0].compare = Some(ShadowSpec::Sides(side_map("decode")));
    let said = started(compare_decode);
    assert!(
        one_bucket_row(&said, "pd-pair compare decode").ends_with("bindings=0 (decode, profile b)")
    );

    let follow = StageRegistry::builtin().following_first_decisions();
    let mut canary_prefill = with_bucket(pair("round_robin", "round_robin"));
    canary_prefill.bindings[0].canary = Some(
        serde_json::from_str(r#"{"profile":{"prefill":"b"},"percent":10}"#)
            .expect("prefill canary"),
    );
    let applied = AppliedSpec::validate_in(&canary_prefill, &follow, &[]).expect("valid");
    assert!(
        bucket_rows(&logged(|| InProcess::warn_of_start(&applied))).is_empty(),
        "pd-pair canary prefill emits zero warnings"
    );
    let mut canary_decode = with_bucket(pair("round_robin", "round_robin"));
    canary_decode.bindings[0].canary = Some(
        serde_json::from_str(r#"{"profile":{"decode":"b"},"percent":10}"#).expect("decode canary"),
    );
    let applied = AppliedSpec::validate_in(&canary_decode, &follow, &[]).expect("valid");
    let said = logged(|| InProcess::warn_of_start(&applied));
    assert!(
        one_bucket_row(&said, "pd-pair canary decode").ends_with("bindings=0 (decode, profile b)")
    );

    let said = started(epd("bucket", "round_robin", "round_robin"));
    assert!(one_bucket_row(&said, "epd encode").ends_with("bindings=0 (encode, profile encode)"));
    let said = started(epd("round_robin", "round_robin", "bucket"));
    assert!(one_bucket_row(&said, "epd decode").ends_with("bindings=0 (decode, profile decode)"));
    let said = started(epd("bucket", "bucket", "bucket"));
    assert!(one_bucket_row(&said, "epd encode+decode")
        .ends_with("bindings=0 (decode, profile decode), 0 (encode, profile encode)"));

    let mixed = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
              "rr":{"filter":["healthy"],"pick":"round-robin"}
            },
            "bindings":[
              {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"b","decode":"rr"}},
              {"match":{"model":"*"},"profile":"b"}
            ]}"#,
    );
    let said = started(mixed);
    let row = one_bucket_row(&said, "mixed bindings");
    assert!(row.ends_with("bindings=1 (single, profile b)"), "{row}");

    let both_warn = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
              "rr":{"filter":["healthy"],"pick":"round-robin"}
            },
            "bindings":[
              {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"b","decode":"b"}},
              {"match":{"model":"*"},"profile":"b"}
            ]}"#,
    );
    let said = started(both_warn);
    let row = one_bucket_row(&said, "two bindings both warn");
    assert!(
        row.ends_with("bindings=0 (decode, profile b), 1 (single, profile b)"),
        "{row}"
    );

    let unreferenced = with_bucket(preset("round_robin"));
    assert!(
        bucket_rows(&started(unreferenced)).is_empty(),
        "unreferenced bucket profile under override: locked emits zero warnings"
    );

    let naming = StageRegistry::builtin().naming_profiles();
    for (label, json, expected) in [
        (
            "override allowed on single",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{
                  "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
                  "rr":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[{"match":{"model":"*"},"profile":"rr","override":"allowed"}]}"#,
            "bindings=0 (single, override, profile b)",
        ),
        (
            "override allowed on single beside valid pd-pair prefill bucket",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{
                  "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
                  "rr":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[
                  {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"b","decode":"rr"}},
                  {"match":{"model":"*"},"profile":"rr","override":"allowed"}
                ]}"#,
            "bindings=1 (single, override, profile b)",
        ),
        (
            "override allowed on pd-pair",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{
                  "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
                  "rr":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                             "profile":{"prefill":"rr","decode":"rr"},"override":"allowed"}]}"#,
            "bindings=0 (decode, override, profile b)",
        ),
        (
            "override allowed on pd-pair already naming decode directly deduplicates to direct",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{
                  "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
                  "rr":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                             "profile":{"prefill":"rr","decode":"b"},"override":"allowed"}]}"#,
            "bindings=0 (decode, profile b)",
        ),
        (
            "override allowed on epd leaves encode alone",
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{
                  "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
                  "rr":{"filter":["healthy"],"pick":"round-robin"}
                },
                "bindings":[{"match":{"model":"*"},"plan":"epd",
                             "profile":{"encode":"rr","prefill":"rr","decode":"rr"},
                             "override":"allowed"}]}"#,
            "bindings=0 (decode, override, profile b)",
        ),
    ] {
        let doc = parse(json);
        let applied = AppliedSpec::validate_in(&doc, &naming, &[]).expect("valid override spec");
        let said = logged(|| InProcess::warn_of_start(&applied));
        let row = one_bucket_row(&said, label);
        assert!(row.ends_with(expected), "{label}: {row}");
    }

    let full_canary = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":2,
            "profiles":{
              "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"},
              "rr":{"filter":["healthy"],"pick":"round-robin"}
            },
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                         "profile":{"prefill":"rr","decode":"b"},
                         "canary":{"profile":{"decode":"rr"},"percent":100},
                         "override":"allowed"}]}"#,
    );
    let mut before_canary = full_canary.clone();
    before_canary.generation = 1;
    before_canary.bindings[0].canary = None;
    let follow_and_name = StageRegistry::builtin()
        .following_first_decisions()
        .naming_profiles();
    let before =
        AppliedSpec::validate_in(&before_canary, &follow_and_name, &[]).expect("valid base spec");
    let after =
        AppliedSpec::validate_in(&full_canary, &follow_and_name, &[]).expect("valid 100% canary");
    let names: Vec<String> = after
        .engine()
        .profiles()
        .iter()
        .map(|p| p.name.clone())
        .collect();
    {
        use smg_worker::{
            identity::{basic::Worker, builder::BasicWorkerBuilder},
            runtime::PoolRoutingSummary,
            test_support::no_health_check,
            worker::{WorkerSpec, WorkerStatus, WorkerType},
        };

        use crate::engine::{
            framework::pair_classes::PartnerClasses,
            in_process::pair::{PairAdmission, PairLists},
            records::worker_id,
            Constraints,
        };

        #[derive(Debug)]
        struct Open;
        impl PairAdmission for Open {
            fn has_capacity(&self, _: usize) -> bool {
                true
            }
            fn has_room(&self, _: usize) -> bool {
                true
            }
        }

        let worker = |url: &str, worker_type| -> Arc<dyn Worker> {
            let w = <BasicWorkerBuilder>::from_spec(WorkerSpec {
                worker_type,
                ..WorkerSpec::new(url.to_owned())
            })
            .health_config(no_health_check())
            .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };
        let prefills: Arc<[Arc<dyn Worker>]> =
            Arc::from([worker("grpc://p-0:9000", WorkerType::Prefill)]);
        let decodes: Arc<[Arc<dyn Worker>]> =
            Arc::from([worker("grpc://d-0:9000", WorkerType::Decode)]);
        let [prefill_list, decode_list] = [&prefills, &decodes].map(|list| {
            PublishedList::with_summary(Arc::clone(list), PoolRoutingSummary::from_workers(list))
        });
        let classes = PartnerClasses::number(1, [&[0u32][..]]);
        let lists = PairLists::of(prefill_list.lent(), decode_list.lent(), &classes, &Open);
        let req = || Request {
            id: b"",
            facts: RequestFacts {
                model: "m",
                ..RequestFacts::default()
            },
            constraints: Constraints {
                decode_later: true,
                ..Constraints::default()
            },
        };
        let target =
            |d: &Decision, label: &str| *d.pick().expect(label).targets.first().expect("a target");
        let now = Instant::now();
        let engine = InProcess::new(before);
        let first = lists.decide(&engine, None, now, &mut req(), None);
        let held = target(&first, "first pair pick");
        assert!(
            !held.pair.expect("first pair").decode_placing.under_canary(),
            "first pair predates the canary"
        );
        let said = logged(|| engine.apply(after).expect("apply 100% canary"));
        let row = one_bucket_row(&said, "100% canary pd-pair decode still directly reachable");
        assert!(row.ends_with("bindings=0 (decode, profile b)"), "{row}");
        let later = lists.decide(&engine, None, now, &mut req(), Some(&held));
        let picked = target(&later, "held non-canary pair succeeds on decode");
        let pair = picked.pair.expect("decode pick carries pair");
        assert_eq!(pair.decode_id, worker_id(decodes[0].as_ref()));
        assert!(!pair.decode_placing.under_canary());
        assert_eq!(
            names[usize::from(later.trace().profile)],
            "b",
            "held non-canary pair runs binding's own decode across 100%-canary apply"
        );
        let fresh = lists.decide(&engine, None, now, &mut req(), None);
        let fresh_held = target(&fresh, "fresh pair pick");
        assert!(fresh_held
            .pair
            .expect("fresh pair")
            .decode_placing
            .under_canary());
        let fresh_decode = lists.decide(&engine, None, now, &mut req(), Some(&fresh_held));
        assert!(fresh_decode.pick().is_some());
        assert_eq!(
            names[usize::from(fresh_decode.trace().profile)],
            "rr",
            "new pair after apply takes the 100% canary decode"
        );
    }

    let shadowed = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"labels":["lane=live","lane=trial"]},
            "profiles":{"b":{"filter":["healthy"],"score":["bucket"],"pick":"best"}},
            "bindings":[{"labels":["lane=live"],"profile":"b",
                         "shadow":{"labels":["lane=trial"]}}]}"#,
    );
    let copy_catalog = StageRegistry::builtin().holding_labels().sending_copies();
    let live = AppliedSpec::validate_in(&shadowed, &copy_catalog, &[]).expect("live shadow spec");
    assert!(
        one_bucket_row(&logged(|| InProcess::warn_of_start(&live)), "live shadow")
            .ends_with("bindings=0 (single, profile b)")
    );
    let copies = shadowed.for_copies().expect("derived copy spec");
    let copies = AppliedSpec::validate_in(&copies, &copy_catalog, &[]).expect("copy spec");
    assert!(
        bucket_rows(&logged(|| InProcess::warn_of_start(&copies))).is_empty(),
        "derived copy spec suppresses duplicate warning"
    );
}

#[test]
fn a_host_scorer_that_does_not_order_a_phase_is_warned_of_at_its_start() {
    use crate::{
        engine::{
            framework::{Scorer, TieBand},
            view::{Candidate, Phase, RequestFacts},
        },
        stages::Lifecycle,
    };

    #[derive(Debug)]
    struct DecodeInert;

    impl Lifecycle for DecodeInert {}

    impl Scorer for DecodeInert {
        fn name(&self) -> &'static str {
            "decode-inert"
        }

        fn orders_at(&self, phase: Phase) -> bool {
            phase != Phase::Decode
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let mut catalog = StageRegistry::builtin().naming_profiles();
    catalog
        .scorer("decode-inert", || Box::new(DecodeInert))
        .expect("free scorer name");
    let warn_rows = |json: &str| {
        let doc: PolicySpec = serde_json::from_str(json).expect("valid spec");
        let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates");
        let said = logged(|| InProcess::warn_of_start(&applied));
        said.lines()
            .filter(|line| line.contains("orders_at"))
            .map(|line| {
                line.split_once(" WARN ")
                    .map_or(line, |(_, row)| row)
                    .to_owned()
            })
            .collect::<Vec<_>>()
    };

    let single = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"score":["decode-inert"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#;
    assert!(warn_rows(single).is_empty(), "single orders cleanly");

    let prefill = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "p":{"filter":["healthy"],"score":["decode-inert"],"pick":"best"},
          "rr":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                     "profile":{"prefill":"p","decode":"rr"}}]}"#;
    assert!(warn_rows(prefill).is_empty(), "prefill orders cleanly");

    let decode = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "p":{"filter":["healthy"],"score":["decode-inert"],"pick":"best"},
          "rr":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                     "profile":{"prefill":"rr","decode":"p"}}]}"#;
    let rows = warn_rows(decode);
    assert_eq!(rows.len(), 1, "decode warns once: {rows:?}");
    assert!(
        rows[0].ends_with("bindings=0 (decode, profile p, scorer decode-inert)"),
        "{}",
        rows[0]
    );

    let decode_override = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "p":{"filter":["healthy"],"score":["decode-inert"],"pick":"best"},
          "rr":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                     "profile":{"prefill":"rr","decode":"rr"},
                     "override":"allowed"}]}"#;
    let rows = warn_rows(decode_override);
    assert_eq!(rows.len(), 1, "decode override warns once: {rows:?}");
    assert!(
        rows[0].ends_with("bindings=0 (decode, override, profile p, scorer decode-inert)"),
        "{}",
        rows[0]
    );
}
