use std::{collections::BTreeSet, sync::Arc};

use sha2::{Digest as _, Sha256};

use super::*;
use crate::{
    engine::{
        Binding, Candidate, Constraints, Engine, Filter, Picker, Plan, PoolFacts, RequestFacts,
        Scorer, Targets, TieBand,
    },
    stages::Lifecycle,
    tracking::dispatch_credit::DispatchCredit,
};

#[test]
fn a_parameter_key_written_twice_is_refused_inside_maps_and_lists() {
    let score_yaml = |score: &str| {
        format!("apiVersion: {API_VERSION}\nprofiles:\n  default:\n    score: {score}\n    pick: best\n")
    };
    for score in [
        "[{ queue-price: { costs: { unit: 17, unit: 31 } } }]",
        "[{ queue-price: { costs: [[{ unit: 17, unit: 31 }]] } }]",
    ] {
        let error =
            serde_yaml::from_str::<PolicySpec>(&score_yaml(score)).expect_err("duplicate key");
        assert!(
            error.to_string().contains("duplicate field `unit`"),
            "{error}"
        );
    }
    let json = format!(
        r#"{{"apiVersion":"{API_VERSION}","profiles":{{"default":{{"score":[{{"queue-price":{{"costs":[{{"unit":17,"unit":31}}]}}}}],"pick":"best"}}}}}}"#
    );
    let error = serde_json::from_str::<PolicySpec>(&json).expect_err("duplicate key");
    assert!(
        error.to_string().contains("duplicate field `unit`"),
        "{error}"
    );

    let read: PolicySpec = serde_yaml::from_str(&score_yaml(
        "[{ queue-price: { costs: [[{ unit: 17 }]], weight: 3.5 } }]",
    ))
    .expect("a well-formed document");
    let value = serde_json::to_value(&read).expect("serializes");
    assert_eq!(
        value["profiles"]["default"]["score"],
        serde_json::json!([{ "queue-price": { "costs": [[{ "unit": 17 }]], "weight": 3.5 } }])
    );
    let again: PolicySpec = serde_json::from_value(value).expect("parses again");
    assert_eq!(
        read.digest().expect("digests"),
        again.digest().expect("digests")
    );
}

/// The order a file writes a registered scorer's parameter keys in is
/// in no digest, at any depth: two files that write one map in two
/// orders are one document. A value that differs is another.
#[test]
fn the_order_of_a_scorers_parameter_keys_is_in_no_digest() {
    let document = |score: &str| -> PolicySpec {
        serde_yaml::from_str(&format!(
            "apiVersion: {API_VERSION}\nprofiles:\n  default:\n    score: {score}\n    pick: best\n"
        ))
        .expect("a well-formed document")
    };
    let one = document(
        "[{ queue-price: { weight: 2, per_request: 500, costs: [{ unit: 17, flat: 3 }] } }]",
    );
    let other = document(
        "[{ queue-price: { costs: [{ flat: 3, unit: 17 }], per_request: 500, weight: 2 } }]",
    );
    assert_eq!(
        one.digest().expect("digests"),
        other.digest().expect("digests"),
        "two orders of one map"
    );
    assert_eq!(
        serde_json::to_string(&one).expect("serializes"),
        serde_json::to_string(&other).expect("serializes")
    );
    let moved = document(
        "[{ queue-price: { weight: 2, per_request: 501, costs: [{ unit: 17, flat: 3 }] } }]",
    );
    assert_ne!(
        one.digest().expect("digests"),
        moved.digest().expect("digests")
    );
}

/// A registered scorer that reads the affinity column and says nothing
/// of a gate of its own.
#[derive(Debug)]
struct ReadsColumn;

impl Lifecycle for ReadsColumn {}

impl Scorer for ReadsColumn {
    fn name(&self) -> &'static str {
        "reads-column"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            affinity: true,
            ..Needs::default()
        }
    }
}

/// A profile weighs load against affinity where one of its scorers says
/// so of itself, and by nothing a stage is fed. Each of the two
/// affinity stages says so, behind the view's report age limit too. A
/// registered scorer that reads the column and says nothing leaves its
/// profile's need standing and its profile unmarked, and beside one of
/// the two it changes nothing.
#[test]
fn a_profile_weighs_by_a_scorers_own_word_and_by_no_need() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("reads-column", || Box::new(ReadsColumn))
        .expect("a free name");
    // The profile's need for the column, then its word.
    let said = |score: &str, view: &str| {
        let document = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{view},"profiles":{{"p":{{"score":[{score}],"pick":"best"}}}}}}"#
        ));
        let (engine, ..) = document
            .built(&catalog, &[])
            .expect("the document validates");
        (engine.profiles()[0].needs().affinity, engine.weighs(0))
    };
    for view in ["{}", r#"{"max_report_age_ms":500}"#] {
        assert_eq!(said(r#""prefix-affinity""#, view), (true, true), "{view}");
        assert_eq!(said(r#""warmup-slice""#, view), (true, true), "{view}");
        assert_eq!(said(r#""reads-column""#, view), (true, false), "{view}");
        let both = r#""reads-column","warmup-slice""#;
        assert_eq!(said(both, view), (true, true), "{view}");
        assert_eq!(said(r#""least-load""#, view), (false, false), "{view}");
    }
}

pub(in crate::document) fn doc(text: &str) -> PolicySpec {
    serde_json::from_str(text).expect("a well-formed document")
}

/// An admission that writes its required fields alone: one line, the
/// longest wait, the cap and the retry range.
pub(in crate::document) fn least_admission() -> Admission {
    let written = r#"{"lines":[{"used":{"sent.requests":1},"capacity":4}],
        "queue_timeout_ms":1000,"queue_size":8,"retry_after_s":{"min":1,"max":2}}"#;
    serde_json::from_str(written).expect("a well-formed admission")
}

fn parse_error(text: &str) -> String {
    serde_json::from_str::<PolicySpec>(text)
        .expect_err("a refused document")
        .to_string()
}

pub(in crate::document) fn spec_with_score(score: &str) -> PolicySpec {
    doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"filter":["healthy"],"score":[{score}],"pick":"best"}}}}}}"#
    ))
}

fn spec_with_pick(pick: &str) -> PolicySpec {
    doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"score":["least-load"],"pick":{pick}}}}}}}"#
    ))
}

/// Two profiles and an allow-listed header, for the binding tests.
pub(super) fn spec_with_binding(binding: &str) -> PolicySpec {
    doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"]}},"profiles":{{"p":{{"pick":"best"}},"q":{{"pick":"random"}}}},"bindings":[{binding}]}}"#
    ))
}

#[test]
fn shadow_absent_keeps_every_preset_digest() {
    let expected = [
        (
            "random",
            "sha256:12f28a338634ac96fb8d5883f9e354341329ffb8cf23417c4b6ace700d03d3ec",
        ),
        (
            "round_robin",
            "sha256:62e5652e4940b185ed50b247c68b27c4a3f7ac43683f66b97404d449669720fc",
        ),
        (
            "passthrough",
            "sha256:3defa376775031aa71f5d87b1dd2c7dbdaf7eaf42f7f0f0616ac345cdddd6f1d",
        ),
        (
            "power_of_two",
            "sha256:4c4b153064585f5e23a4b62e1fd4cf2d6b07c0dea6340c24834260d2e4281f66",
        ),
        (
            "least_load",
            "sha256:80d7fcef3d2df7ee25aa79c1ccfa784cad0dbc91785194d48e108e660e8cda88",
        ),
        (
            "consistent_hashing",
            "sha256:c9bb5fdc96f68381ac99700d79a793499cdf915ab2ce590ffb82942b398e6745",
        ),
        (
            "prefix_hash",
            "sha256:f5bc21e35bb782d5ee2a559ece6b18c0905cebcd20c354b294ecf1c1e1c5d871",
        ),
        (
            "manual",
            "sha256:d12dd3db8aa8ece3fbb62bd354c3db14d97d92e57079dc191ac3546ccd04593e",
        ),
        (
            "cache_aware",
            "sha256:864958791685f8894b437e698f0bcee6ad48a81b56d248b230c93dd75b9b0513",
        ),
        (
            "bucket",
            "sha256:168a1e9a62410e6bba35226e96c40715392d7fe5e73b88cf242e2c48a0686f3c",
        ),
    ];
    assert_eq!(expected.map(|(name, _)| name), PRESETS);
    for (name, digest) in expected {
        let spec = PolicySpec::preset(name).expect("a preset");
        assert_eq!(
            spec.digest().expect("a digest").to_string(),
            digest,
            "{name}"
        );
    }
}

#[test]
fn shadow_round_trips_as_a_profile_name() {
    let spec = spec_with_binding(r#"{"profile":"p","shadow":"q"}"#);
    let json = serde_json::to_value(&spec).expect("writes JSON");
    assert_eq!(json["bindings"][0]["shadow"], "q");
    assert_eq!(
        serde_json::from_value::<PolicySpec>(json).expect("reads JSON"),
        spec
    );
    let yaml = serde_yaml::to_string(&spec).expect("writes YAML");
    assert_eq!(
        serde_yaml::from_str::<PolicySpec>(&yaml).expect("reads YAML"),
        spec
    );
    let engine = spec.validate().expect("a separate shadow profile is valid");
    let binding = engine.binding("m", Phase::Single).expect("the binding");
    assert_eq!(binding.shadow, Some(1));
    assert_eq!(binding.decode_shadow, None);
    assert_eq!(engine.profiles()[1].name, "q");
}

#[test]
fn shadow_refuses_an_unknown_profile_at_the_field() {
    let spec = spec_with_binding(r#"{"profile":"p","shadow":"absent"}"#);
    assert_eq!(
        spec.validate().expect_err("the profile is absent"),
        SpecError::UnknownProfileAt {
            path: "bindings[0].shadow".into(),
            name: "absent".into(),
        }
    );
}

#[test]
fn shadow_refuses_a_profile_named_live_anywhere() {
    for (bindings, name) in [
        (r#"{"profile":"p","shadow":"p"}"#, "p"),
        (r#"{"profiles":{"single":"p"},"shadow":"p"}"#, "p"),
        (r#"{"profile":"p","shadow":"q"},{"profile":"q"}"#, "q"),
        (
            r#"{"profile":"p","shadow":"q"},{"plan":"pd-pair","profiles":{"prefill":"p","decode":"q"}}"#,
            "q",
        ),
        (
            r#"{"profile":"p","shadow":"q"},{"profile":"p","canary":{"profile":"q","percent":19}}"#,
            "q",
        ),
    ] {
        let error = spec_with_binding(bindings)
            .validate()
            .expect_err("the shadow is also named live");
        assert!(
            matches!(
                error,
                SpecError::BadField { ref path, ref value, .. }
                    if path == "bindings[0].shadow" && value == name
            ),
            "{error} for {bindings}"
        );
    }
}

#[test]
fn shadow_on_a_pair_refuses_a_single_name_at_the_field() {
    let spec = spec_with_binding(
        r#"{"plan":"pd-pair","profiles":{"prefill":"p","decode":"p"},"shadow":"q"}"#,
    );
    let error = spec.validate().expect_err("a pair names its sides");
    assert!(
        matches!(
            error,
            SpecError::BadField { ref path, .. } if path == "bindings[0].shadow"
        ),
        "{error}"
    );
}

/// A pair names its shadows by side: the map's keys are `prefill` and
/// `decode`, and a side it leaves out is not shadowed. Each value is a
/// profile no binding decides by live. Any other key, and a map on a
/// binding of one profile, are refused by path.
#[test]
fn a_pairs_shadow_map_names_a_profile_a_side() {
    let pair = |shadow: &str| {
        spec_with_binding(&format!(
            r#"{{"plan":"pd-pair","profiles":{{"prefill":"p","decode":"p"}},"shadow":{shadow}}}"#,
        ))
    };
    let sides = |shadow: &str| {
        let engine = pair(shadow).validate().expect("a pair's shadow map");
        let binding = engine.binding("m", Phase::Prefill);
        let binding = binding.expect("the pair's binding");
        (binding.shadow, binding.decode_shadow)
    };
    // `q` is the document's second profile.
    assert_eq!(sides(r#"{"decode":"q"}"#), (None, Some(1)));
    assert_eq!(sides(r#"{"prefill":"q"}"#), (Some(1), None));
    assert_eq!(sides(r#"{"prefill":"q","decode":"q"}"#), (Some(1), Some(1)));
    assert_eq!(
        bad_field(&pair(r#"{"encode":"q"}"#)),
        "bindings[0].shadow.encode"
    );
    // A binding of one profile takes no map, and no plan an empty
    // one: either would load as a document that shadows nothing.
    let single = spec_with_binding(r#"{"profile":"p","shadow":{"decode":"q"}}"#);
    assert_eq!(bad_field(&single), "bindings[0].shadow");
    let empty = spec_with_binding(r#"{"profile":"p","shadow":{}}"#);
    assert_eq!(bad_field(&empty), "bindings[0].shadow");
    assert_eq!(bad_field(&pair("{}")), "bindings[0].shadow");
    assert_eq!(
        pair(r#"{"decode":"absent"}"#)
            .validate()
            .expect_err("unknown profile"),
        SpecError::UnknownProfileAt {
            path: "bindings[0].shadow.decode".into(),
            name: "absent".into(),
        }
    );
    assert_eq!(
        bad_field(&pair(r#"{"decode":"p"}"#)),
        "bindings[0].shadow.decode"
    );
    let doubled = r#"{"profile":"p","shadow":{"single":"q","single":"q"}}"#;
    assert!(serde_json::from_str::<BindingSpec>(doubled).is_err());
}

/// A bad `shadow` value is refused by what is wrong with it: a side
/// written twice by its key, and a value of neither form by the forms
/// the field takes.
#[test]
fn shadow_refuses_a_bad_value_by_its_key_or_its_form() {
    let doubled = r#"{"profile":"p","shadow":{"single":"q","single":"q"}}"#;
    let refusal = serde_json::from_str::<BindingSpec>(doubled)
        .expect_err("a side written twice")
        .to_string();
    assert!(
        refusal.contains("the key `single` is written twice"),
        "{refusal}"
    );
    let number = r#"{"profile":"p","shadow":5}"#;
    let refusal = serde_json::from_str::<BindingSpec>(number)
        .expect_err("a number in the field")
        .to_string();
    assert!(
        refusal.contains("expected a profile name, or a map of sides to profile names"),
        "{refusal}"
    );
}

/// A shadow profile may hold a stage that opens a plugin's scope, at any
/// of its three places: under a binding of one profile, and on either
/// side of a pair.
#[test]
fn a_shadow_takes_a_stage_that_opens_a_plugin_scope_under_a_single_and_on_a_pairs_side() {
    #[derive(Debug)]
    struct Scoped;

    impl crate::engine::DecisionScope for Scoped {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl Lifecycle for Scoped {}

    impl Filter for Scoped {
        fn name(&self) -> &'static str {
            "scoped-filter"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
        fn scope(&self) -> Option<&dyn crate::engine::DecisionScope> {
            Some(self)
        }
    }

    impl Scorer for Scoped {
        fn name(&self) -> &'static str {
            "scoped-scorer"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &mut [f32],
        ) -> TieBand {
            TieBand::NORMALIZED
        }
        fn scope(&self) -> Option<&dyn crate::engine::DecisionScope> {
            Some(self)
        }
    }

    impl Picker for Scoped {
        fn name(&self) -> &'static str {
            "scoped-picker"
        }
        fn pick(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            _: &mut Targets,
        ) {
        }
        fn scope(&self) -> Option<&dyn crate::engine::DecisionScope> {
            Some(self)
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("scoped-filter", || Box::new(Scoped))
        .and_then(|catalog| catalog.scorer("scoped-scorer", || Box::new(Scoped)))
        .and_then(|catalog| catalog.picker("scoped-picker", || Box::new(Scoped)))
        .expect("the stage names are available");
    let pair = r#"{"plan":"pd-pair","profiles":{"prefill":"p","decode":"p"},"shadow":"#;
    for profile in [
        r#"{"filter":["scoped-filter"],"pick":"best"}"#,
        r#"{"score":["scoped-scorer"],"pick":"best"}"#,
        r#"{"pick":"scoped-picker"}"#,
    ] {
        let with = |binding: &str| {
            let mut spec = spec_with_binding(binding);
            let scoped = serde_json::from_str(profile).expect("a profile");
            spec.profiles.insert("q".into(), scoped);
            spec.validate_in(&catalog, &[])
        };
        // Under a binding of one profile the engine opens the scope for
        // the shadow's run.
        let single = with(r#"{"profile":"p","shadow":"q"}"#);
        let single = single.expect("a single's shadow may hold such a stage");
        let binding = single.binding("m", Phase::Single);
        assert_eq!(binding.expect("the binding").shadow, Some(1));
        // A side of a pair takes one too: the engine opens the scope for
        // that side's run.
        for (side, shadows) in [("prefill", [Some(1), None]), ("decode", [None, Some(1)])] {
            let pair = with(&format!(r#"{pair}{{"{side}":"q"}}}}"#));
            let pair = pair.expect("a side's shadow may hold such a stage");
            let binding = pair.binding("m", Phase::Prefill).expect("the binding");
            assert_eq!([binding.shadow, binding.decode_shadow], shadows, "{side}");
        }
    }
}

pub(in crate::document) fn spec_with_view(view: &str) -> PolicySpec {
    doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","view":{view},"profiles":{{"p":{{"pick":"best"}}}}}}"#
    ))
}

fn not_in_build(spec: &PolicySpec) -> (String, &'static str) {
    match spec.validate() {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("validated as {other:?}"),
    }
}

fn bad_field(spec: &PolicySpec) -> String {
    match spec.validate() {
        Err(SpecError::BadField { path, .. }) => path,
        other => panic!("validated as {other:?}"),
    }
}

#[test]
fn explain_sample_is_an_unsigned_count_that_defaults_to_off() {
    let base = PolicySpec::preset("random").expect("a preset");
    let serde_json::Value::Object(mut json) = serde_json::to_value(&base).expect("a document")
    else {
        panic!("a document is an object");
    };
    assert!(!json.contains_key("explain"));
    for sample in [0, 1, 3, u32::MAX] {
        json.insert("explain".into(), serde_json::json!({ "sample": sample }));
        let read =
            serde_json::from_value::<PolicySpec>(json.clone().into()).expect("an unsigned count");
        assert_eq!(read.explain.sample, sample);
        assert_eq!(
            read.validate().expect("a valid document").explain_sample(),
            sample
        );
        assert_eq!(read.digest().ok() == base.digest().ok(), sample == 0);
    }
    for invalid in [
        serde_json::json!({ "sample": -1 }),
        serde_json::json!({ "sample": 1.5 }),
        serde_json::json!({ "sample": "1" }),
        serde_json::json!({ "sample": u64::from(u32::MAX) + 1 }),
        serde_json::json!({ "slots": 1_024 }),
    ] {
        json.insert("explain".into(), invalid);
        assert!(serde_json::from_value::<PolicySpec>(json.clone().into()).is_err());
    }
    json.insert("explain".into(), serde_json::json!({}));
    let empty = serde_json::from_value::<PolicySpec>(json.into()).expect("an empty section");
    assert_eq!(empty, base);
}

#[test]
fn every_preset_validates_and_declares_its_needs() {
    for name in PRESETS {
        let spec = PolicySpec::preset(name).expect(name);
        let engine = spec.validate().expect(name);
        let load_aware = ["least_load", "power_of_two", "cache_aware"].contains(&name);
        assert_eq!(engine.needs().loads, load_aware, "{name}");
        let ring = ["consistent_hashing", "prefix_hash"].contains(&name);
        assert_eq!(engine.needs().ring, ring, "{name}");
        // A request's block hashes are fed where a stage reads them: the
        // affinity stage and the ring's prefix form.
        let hashes = ["cache_aware", "prefix_hash"].contains(&name);
        assert_eq!(engine.needs().token_hashes, hashes, "{name}");
        assert_eq!(engine.needs().text_hashes, hashes, "{name}");
        assert!(!engine.needs().text, "{name}");
        // The request's size is counted where a stage places by it or
        // takes a share of it: a host that sends a request on unread
        // reads it for that stage.
        let sized = ["bucket", "cache_aware"].contains(&name);
        assert_eq!(engine.needs().prompt_size, sized, "{name}");
        // The affinity stage's source is left out: it reads each worker
        // by what it has, its cache events or the prefixes sent to it.
        assert_eq!(engine.needs().events, name == "cache_aware", "{name}");
        assert_eq!(
            engine.needs().sent_prefixes,
            name == "cache_aware",
            "{name}"
        );
        // The affinity column is fed where an affinity stage reads it
        // and nowhere else: a preset without one declares no column.
        assert_eq!(engine.needs().affinity, name == "cache_aware", "{name}");
        // The same preset alone weighs load against affinity: its two
        // affinity stages say so of themselves, and no other stage does.
        assert_eq!(engine.weighs(0), name == "cache_aware", "{name}");
        assert_eq!(engine.needs().headers, name == "manual", "{name}");
        assert!(!engine.needs().active_sessions, "{name}");
        assert!(!engine.needs().session_in_flight, "{name}");
        assert!(engine.profile_for("any", Phase::Single).is_some(), "{name}");
        // One profile bound to every model and phase: the per-phase and
        // per-binding reads are the summary.
        for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
            assert_eq!(engine.needs_for_phase(phase), engine.needs(), "{name}");
            assert_eq!(engine.needs_for("any", phase), engine.needs(), "{name}");
        }
    }
    assert_eq!(
        PolicySpec::preset("no_such_policy").err(),
        Some(SpecError::UnknownPreset("no_such_policy".into()))
    );
}

/// The needs are read per binding and per phase: a pd-pair binding's
/// prefill side reads what the prefill profile's stages read, its decode
/// side the decode profile's, and a phase's fold spans every binding
/// that covers it.
#[test]
fn the_needs_are_read_per_binding_and_per_phase() {
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" },
            "prefill": { "filter": ["healthy", "has-capacity"], "score": ["least-load"], "pick": "best" },
            "decode": { "filter": ["healthy", "has-room"], "score": ["session-affinity"], "pick": "best" }
          },
          "bindings": [
            { "match": { "model": "pd/*", "phase": ["prefill", "decode"] }, "plan": "pd-pair", "profiles": { "prefill": "prefill", "decode": "decode" } },
            { "match": { "model": "*" }, "profile": "default" }
          ]
        }"#;
    let engine = doc(text).validate().expect("validates");
    let loads = Needs {
        loads: true,
        ..Needs::default()
    };
    let headers = Needs {
        headers: true,
        ..Needs::default()
    };
    assert_eq!(engine.needs(), loads.or(headers));
    assert_eq!(engine.needs_for("pd/x", Phase::Prefill), loads);
    assert_eq!(engine.needs_for("pd/x", Phase::Decode), headers);
    // The pair binding covers neither phase; the catch-all's profile
    // reads nothing.
    assert_eq!(engine.needs_for("pd/x", Phase::Single), Needs::default());
    assert_eq!(engine.needs_for("other", Phase::Prefill), Needs::default());
    // Per phase: the pair binding and the catch-all, whose empty phase
    // list covers every phase.
    assert_eq!(engine.needs_for_phase(Phase::Prefill), loads);
    assert_eq!(engine.needs_for_phase(Phase::Decode), headers);
    assert_eq!(engine.needs_for_phase(Phase::Single), Needs::default());
    assert_eq!(engine.needs_for_phase(Phase::Encode), Needs::default());

    // The shape the gateway's configuration produces: every model's pair
    // phases bound first, the catch-all behind it. The catch-all decides
    // no pair request, so its stages add nothing to the pair phases.
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "default": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "prefill": { "filter": ["healthy", "has-capacity"], "score": ["session-affinity"], "pick": "best" },
            "decode": { "filter": ["healthy", "has-room"], "pick": "round-robin" }
          },
          "bindings": [
            { "match": { "model": "*", "phase": ["prefill", "decode"] }, "plan": "pd-pair", "profiles": { "prefill": "prefill", "decode": "decode" } },
            { "match": { "model": "*" }, "profile": "default" }
          ]
        }"#;
    let engine = doc(text).validate().expect("validates");
    assert_eq!(engine.needs_for_phase(Phase::Prefill), headers);
    assert_eq!(engine.needs_for_phase(Phase::Decode), Needs::default());
    assert_eq!(engine.needs_for_phase(Phase::Single), loads);
    assert_eq!(engine.needs_for_phase(Phase::Encode), loads);

    // A decode-phase binding before the pair binding decides the decode
    // requests that come alone; a pair's decode side is decided by the
    // binding its prefill lookup resolves to, with that pair's decode
    // profile. The decode needs carry both. The pair's decode profile
    // is not the first profile in name order, the order the engine
    // holds them in: a decode slot that read the first profile would
    // find the decode-only one and lose the pair's needs.
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "decode-only": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "prefill": { "filter": ["healthy"], "pick": "round-robin" },
            "pair-decode": { "filter": ["healthy"], "score": ["session-affinity"], "pick": "best" },
            "default": { "filter": ["healthy"], "pick": "round-robin" }
          },
          "bindings": [
            { "match": { "model": "*", "phase": ["decode"] }, "profile": "decode-only" },
            { "match": { "model": "pd/*", "phase": ["prefill", "decode"] }, "plan": "pd-pair", "profiles": { "prefill": "prefill", "decode": "pair-decode" } },
            { "match": { "model": "*" }, "profile": "default" }
          ]
        }"#;
    let engine = doc(text).validate().expect("validates");
    assert_eq!(engine.needs_for("pd/x", Phase::Decode), loads.or(headers));
    assert_eq!(engine.needs_for("other", Phase::Decode), loads);
    assert_eq!(engine.needs_for("pd/x", Phase::Prefill), Needs::default());
    assert_eq!(engine.needs_for_phase(Phase::Decode), loads.or(headers));
    assert_eq!(engine.needs_for_phase(Phase::Prefill), Needs::default());

    // An encode-phase binding before an `epd` binding decides the
    // encode items that come alone. The encode side of an encode
    // request decided in one call is decided by the binding its
    // prefill lookup resolves to, with that pair's encode profile. The
    // encode needs carry both, for the model and for the phase.
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "encode-only": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "side": { "filter": ["healthy"], "pick": "round-robin" },
            "pair-encode": { "filter": ["healthy"], "score": ["session-affinity"], "pick": "best" },
            "default": { "filter": ["healthy"], "pick": "round-robin" }
          },
          "bindings": [
            { "match": { "model": "*", "phase": ["encode"] }, "profile": "encode-only" },
            { "match": { "model": "epd/*" }, "plan": "epd", "profiles": { "encode": "pair-encode", "prefill": "side", "decode": "side" } },
            { "match": { "model": "*" }, "profile": "default" }
          ]
        }"#;
    let engine = doc(text).validate().expect("validates");
    assert_eq!(engine.needs_for("epd/x", Phase::Encode), loads.or(headers));
    assert_eq!(engine.needs_for("other", Phase::Encode), loads);
    assert_eq!(engine.needs_for("epd/x", Phase::Prefill), Needs::default());
    assert_eq!(engine.needs_for_phase(Phase::Encode), loads.or(headers));
    assert_eq!(engine.needs_for_phase(Phase::Prefill), Needs::default());
}

/// The needs rows are what a host must feed: a host that feeds, for a
/// model and a phase, every row whose glob matches the model feeds what
/// the decision of that model and phase reads, with no copy of the
/// bindings' order or of the pair's rule. A pair's decode profile is a
/// decode row of the pair binding's glob, two bindings of one glob write
/// one row a phase, and nothing to feed is no row.
#[test]
fn the_needs_rows_feed_what_every_decision_reads() {
    /// What a host feeds for `model` and `phase`: the union of the rows
    /// whose glob matches.
    fn fed(engine: &Engine, model: &str, phase: Phase) -> Needs {
        engine
            .needs_rows()
            .into_iter()
            .filter(|(glob, at, _)| {
                let matches = match (glob.strip_prefix('*'), glob.strip_suffix('*')) {
                    _ if *glob == "*" => true,
                    (Some(suffix), _) => model.ends_with(suffix),
                    (_, Some(prefix)) => model.starts_with(prefix),
                    _ => *glob == model,
                };
                matches && *at == phase
            })
            .fold(Needs::default(), |fed, (_, _, needs)| fed.or(needs))
    }
    let loads = Needs {
        loads: true,
        ..Needs::default()
    };
    let headers = Needs {
        headers: true,
        ..Needs::default()
    };
    let phases = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];

    // A decode-phase binding before a pair binding, and a catch-all that
    // reads nothing: the pair's decode profile is a row of the pair's
    // glob, and the catch-all writes none.
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "decode-only": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "prefill": { "filter": ["healthy"], "pick": "round-robin" },
            "pair-decode": { "filter": ["healthy"], "score": ["session-affinity"], "pick": "best" },
            "default": { "filter": ["healthy"], "pick": "round-robin" }
          },
          "bindings": [
            { "match": { "model": "*", "phase": ["decode"] }, "profile": "decode-only" },
            { "match": { "model": "pd/*", "phase": ["prefill", "decode"] }, "plan": "pd-pair", "profiles": { "prefill": "prefill", "decode": "pair-decode" } },
            { "match": { "model": "*" }, "profile": "default" }
          ]
        }"#;
    let engine = doc(text).validate().expect("validates");
    assert_eq!(
        engine.needs_rows(),
        [
            ("*", Phase::Decode, loads),
            ("pd/*", Phase::Decode, headers)
        ]
    );
    for model in ["pd/x", "other"] {
        for phase in phases {
            assert_eq!(
                fed(&engine, model, phase),
                engine.needs_for(model, phase),
                "{model} {phase:?}"
            );
        }
    }

    // Two bindings of one glob write one row a phase. The first decides
    // the single phase and reads the headers there: the union feeds the
    // loads over its word, and never under it.
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "keyed": { "filter": ["healthy"], "score": ["session-affinity"], "pick": "best" },
            "loaded": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
          },
          "bindings": [
            { "match": { "model": "m", "phase": ["single"] }, "profile": "keyed" },
            { "match": { "model": "m" }, "profile": "loaded" }
          ]
        }"#;
    let engine = doc(text).validate().expect("validates");
    assert_eq!(engine.needs_for("m", Phase::Single), headers);
    assert_eq!(
        engine.needs_rows(),
        phases.map(|phase| match phase {
            Phase::Single => ("m", phase, headers.or(loads)),
            _ => ("m", phase, loads),
        })
    );
}

#[test]
fn a_document_round_trips_and_names_its_mistakes() {
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 3,
          "profiles": {
            "default": { "filter": ["healthy", "not-overloaded"], "score": [{"least-load": {"weight": 0.3}}, "session-affinity"], "pick": "best" },
            "prefill": { "filter": ["healthy", "has-capacity"], "pick": "round-robin" },
            "decode": { "filter": ["healthy", "has-room"], "score": ["least-requests"], "pick": "best" }
          },
          "bindings": [
            { "match": { "model": "pd/*", "phase": ["prefill", "decode"] }, "plan": "pd-pair", "profiles": { "prefill": "prefill", "decode": "decode" } },
            { "match": { "model": "*" }, "profile": "default" }
          ]
        }"#;
    let spec = doc(text);
    let engine = spec.validate().expect("validates");
    assert_eq!(engine.generation(), 3);
    assert!(engine.needs().loads && engine.needs().headers);
    let (_, prefill) = engine
        .profile_for("pd/x", Phase::Prefill)
        .expect("pd binding");
    assert_eq!(prefill.name, "prefill");
    let (_, decode) = engine
        .profile_for("pd/x", Phase::Decode)
        .expect("pd binding");
    assert_eq!(decode.name, "decode");
    let (_, single) = engine.profile_for("chat", Phase::Single).expect("default");
    assert_eq!(single.name, "default");
    let again: PolicySpec =
        serde_json::from_str(&serde_json::to_string(&spec).expect("serializes"))
            .expect("round trip");
    assert_eq!(again, spec);

    let mut bad = spec.clone();
    bad.profiles.get_mut("default").expect("default").pick = "best-of-all".into();
    assert_eq!(
        bad.validate().err(),
        Some(SpecError::UnknownPicker {
            profile: "default".into(),
            name: "best-of-all".into()
        })
    );
    let mut unknown_filter = spec.clone();
    unknown_filter
        .profiles
        .get_mut("default")
        .expect("default")
        .filter
        .push("wire-compatible".into());
    // The catalog names no filter of a gateway's wires: the deciders
    // read them before any profile runs, and a profile that lists one
    // is refused by its name.
    assert_eq!(
        unknown_filter.validate().err(),
        Some(SpecError::UnknownFilter {
            profile: "default".into(),
            name: "wire-compatible".into()
        })
    );
    let mut unbound = spec.clone();
    unbound.bindings[1].profile = Some("missing".into());
    assert_eq!(
        unbound.validate().err(),
        Some(SpecError::UnknownProfile {
            index: 1,
            name: "missing".into()
        })
    );
    let mut wrong = spec;
    wrong.api_version = "smg.policy/v0".into();
    assert!(matches!(wrong.validate(), Err(SpecError::ApiVersion(_))));
}

#[test]
fn a_kind_line_is_refused_naming_the_decision_and_an_unknown_field_by_name() {
    let with_kind = doc(r#"{ "apiVersion": "smg.policy/v1", "kind": "PolicySpec",
          "profiles": { "p": { "pick": "random" } } }"#);
    let err = with_kind.validate().expect_err("a kind line is refused");
    assert_eq!(err, SpecError::Kind("PolicySpec".into()));
    assert!(err.to_string().contains("no kind field"), "{err}");
    let serialized = serde_json::to_string(&with_kind).expect("serializes");
    assert!(!serialized.contains("kind"), "{serialized}");

    let err = parse_error(
        r#"{ "apiVersion": "smg.policy/v1", "stages": [],
          "profiles": { "p": { "pick": "random" } } }"#,
    );
    assert!(err.contains("unknown field `stages`"), "{err}");
    let err = parse_error(
        r#"{ "apiVersion": "smg.policy/v1",
          "profiles": { "p": { "pick": "random" } },
          "bindings": [ { "profile": "p", "fallback": "p" } ] }"#,
    );
    assert!(err.contains("unknown field `fallback`"), "{err}");
    let err = parse_error(
        r#"{ "apiVersion": "smg.policy/v1",
          "profiles": { "p": { "pick": "random" } },
          "bindings": [ { "profile": "p", "sessions": { "ttl": 600 } } ] }"#,
    );
    assert!(err.contains("unknown field `ttl`"), "{err}");
}

/// A `kind` with no value reads as left out: the document is the one
/// without the line, and it validates.
#[test]
fn a_kind_with_no_value_reads_as_left_out() {
    let no_value = doc(r#"{ "apiVersion": "smg.policy/v1", "kind": null,
          "profiles": { "p": { "pick": "random" } } }"#);
    let left_out = doc(r#"{ "apiVersion": "smg.policy/v1",
          "profiles": { "p": { "pick": "random" } } }"#);
    assert_eq!(no_value, left_out);
    no_value
        .validate()
        .expect("a kind with no value reads as left out");
}

/// A key written twice in one of the document's maps is refused by name
/// where it is read: the profiles, the index and a binding's profiles.
/// A JSON document ran the last of the two before.
#[test]
fn a_map_key_written_twice_is_refused_by_name() {
    let documents = [
        (
            r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"random"},"p":{"pick":"round-robin"}}}"#,
            "p",
        ),
        (
            r#"{"apiVersion":"smg.policy/v1","index":{"a*":{},"a*":{"ttl_s":1}},"profiles":{"p":{"pick":"random"}}}"#,
            "a*",
        ),
        (
            r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"random"}},"bindings":[{"match":{"model":"*"},"profiles":{"single":"p","single":"p"}}]}"#,
            "single",
        ),
    ];
    for (document, key) in documents {
        let refused = parse_error(document);
        assert!(
            refused.contains(&format!("the key `{key}` is written twice")),
            "{refused}"
        );
    }
    // Each key once reads as before.
    let read = doc(
        r#"{"apiVersion":"smg.policy/v1","index":{"a*":{}},"profiles":{"p":{"pick":"random"},"q":{"pick":"round-robin"}},"bindings":[{"match":{"model":"*"},"profiles":{"single":"p"}}]}"#,
    );
    assert_eq!(read.profiles.len(), 2);
    assert_eq!(read.index.len(), 1);
    assert_eq!(read.bindings[0].profiles["single"], "p");
}

/// The YAML form of the three maps is refused in the same words: its
/// reader hands a key written twice to the map's own read, which kept
/// the last of the two before.
#[test]
fn a_map_key_written_twice_in_yaml_is_refused_by_name() {
    let documents = [
        (
            "apiVersion: smg.policy/v1\nprofiles:\n  p: {pick: random}\n  p: {pick: round-robin}\n",
            "p",
        ),
        (
            "apiVersion: smg.policy/v1\nindex:\n  \"a*\": {}\n  \"a*\": {ttl_s: 1}\nprofiles:\n  p: {pick: random}\n",
            "a*",
        ),
        (
            "apiVersion: smg.policy/v1\nprofiles:\n  p: {pick: random}\nbindings:\n  - match: {model: \"*\"}\n    profiles: {single: p, single: p}\n",
            "single",
        ),
    ];
    for (document, key) in documents {
        let refused = serde_yaml::from_str::<PolicySpec>(document)
            .expect_err("a key written twice")
            .to_string();
        assert!(
            refused.contains(&format!("the key `{key}` is written twice")),
            "{refused}"
        );
    }
}

#[test]
fn the_pair_presets_put_the_admission_filters_in_front_of_each_side() {
    let spec = PolicySpec::pair_presets("least_load", "power_of_two").expect("pair");
    assert!(spec.profiles["prefill"]
        .filter
        .contains(&"has-capacity".into()));
    assert!(spec.profiles["decode"].filter.contains(&"has-room".into()));
    let engine = spec.validate().expect("validates");
    let binding = engine.binding("m", Phase::Prefill).expect("bound");
    assert_eq!(binding.plan, Plan::PdPair);
    assert!(binding.decode_profile.is_some());
}

#[test]
fn a_plan_names_every_side_and_refuses_a_side_outside_it() {
    let mut spec = PolicySpec::pair_presets("least_load", "least_load").expect("pair");
    spec.bindings[0].profiles.remove("decode");
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::SideUnnamed {
            index: 0,
            plan: "pd-pair",
            side: "decode"
        })
    );
    let mut one_profile = PolicySpec::pair_presets("least_load", "least_load").expect("pair");
    one_profile.bindings[0].profile = Some("prefill".into());
    assert_eq!(
        one_profile.validate().err(),
        Some(SpecError::ProfileUnderPlan {
            index: 0,
            plan: "pd-pair"
        })
    );
    let mut encode_under_pair = PolicySpec::pair_presets("least_load", "least_load").expect("pair");
    encode_under_pair.bindings[0]
        .profiles
        .insert("encode".into(), "prefill".into());
    assert_eq!(
        encode_under_pair.validate().err(),
        Some(SpecError::SideNotInPlan {
            index: 0,
            plan: "pd-pair",
            side: "encode".into()
        })
    );
    let mut odd_side = PolicySpec::pair_presets("least_load", "least_load").expect("pair");
    odd_side.bindings[0]
        .profiles
        .insert("tail".into(), "prefill".into());
    assert_eq!(
        odd_side.validate().err(),
        Some(SpecError::UnknownSide {
            index: 0,
            side: "tail".into()
        })
    );
    // A side under the single plan was read and ignored before; it is
    // refused now.
    let under_single = spec_with_binding(r#"{"profile":"p","profiles":{"decode":"q"}}"#);
    assert_eq!(
        under_single.validate().err(),
        Some(SpecError::SideNotInPlan {
            index: 0,
            plan: "single",
            side: "decode".into()
        })
    );
    let twice = spec_with_binding(r#"{"profile":"p","profiles":{"single":"q"}}"#);
    assert_eq!(
        twice.validate().err(),
        Some(SpecError::ProfileTwice { index: 0 })
    );
    let via_single_side = spec_with_binding(r#"{"profiles":{"single":"q"}}"#);
    let mut two_profiles_no_bindings = spec_with_binding(r#"{"profile":"p"}"#);
    two_profiles_no_bindings.bindings.clear();
    assert_eq!(
        two_profiles_no_bindings.validate().err(),
        Some(SpecError::NoBindings { profiles: 2 })
    );
    let mut with_deferred_stage = two_profiles_no_bindings.clone();
    with_deferred_stage
        .profiles
        .get_mut("q")
        .expect("profile q")
        .score
        .push(ScoreSpec::from("kv-pressure"));
    assert_eq!(
        with_deferred_stage.validate().err(),
        Some(SpecError::NoBindings { profiles: 2 }),
        "a shape refusal outranks what the build lacks"
    );
    two_profiles_no_bindings.profiles.remove("q");
    assert!(two_profiles_no_bindings.validate().is_ok());
    let engine = via_single_side
        .validate()
        .expect("the single side names the profile");
    assert_eq!(
        engine
            .profile_for("m", Phase::Single)
            .expect("bound")
            .1
            .name,
        "q"
    );
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}},"bindings":[{"plan":"triple","profile":"p"}]}"#,
    );
    assert!(err.contains("unknown variant `triple`"), "{err}");
}

/// The document's `bounded_load` reaches the scorer: a decision through
/// the validated engine passes a loaded owner on, where the plain ring
/// would keep it.
#[test]
fn the_document_s_bounded_load_reaches_the_consistent_hash_scorer() {
    use crate::engine::{
        framework::Scratch,
        view::{Candidate, Constraints, Health, Identity, PoolFacts, RequestFacts, WorkerId},
    };
    let engine = doc(
        r#"{"apiVersion": "smg.policy/v1", "profiles": {"p": {"filter": ["healthy"],
                "score": [{"consistent-hash": {"bounded_load": {"factor": 1.0, "abs_margin": 0}}}],
                "pick": "best"}}}"#,
    )
    .validate()
    .expect("a bounded consistent-hash profile validates");
    let pool: Vec<Candidate> = (0..4u32)
        .map(|i| Candidate {
            position: i,
            id: WorkerId(100 + u64::from(i)),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        })
        .collect();
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(5),
        seed: 1,
        ..RequestFacts::default()
    };
    let pool_facts = PoolFacts {
        pool_size: 4,
        generation: 1,
        ..PoolFacts::default()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let first = |decision: &crate::engine::Decision| {
        decision
            .pick()
            .expect("a pick")
            .targets
            .as_slice()
            .first()
            .expect("a target")
            .position
    };
    let plain = engine.decide(&facts, &pool_facts, &pool, &cx, &mut scratch);
    let owner = first(&plain);
    let mut loaded = pool.clone();
    loaded[owner as usize].in_flight = 8;
    let bounded = engine.decide(&facts, &pool_facts, &loaded, &cx, &mut scratch);
    assert_ne!(
        first(&bounded),
        owner,
        "the document's rule passes the loaded owner on"
    );
}

/// The `epd` plan binds its three sides: the encode phase resolves to
/// the encode profile, the pair phases to theirs, and a single request
/// to none; a side left unnamed or a phase list leaving one out is
/// refused by name.
#[test]
fn the_epd_plan_binds_its_three_sides() {
    let epd =
        spec_with_binding(r#"{"plan":"epd","profiles":{"encode":"q","prefill":"p","decode":"p"}}"#);
    let engine = epd.validate().expect("the epd plan is in this build");
    let binding = engine.binding("m", Phase::Encode).expect("bound");
    assert_eq!(binding.plan, Plan::Epd { encode: 1 });
    assert_eq!((binding.profile, binding.decode_profile), (0, Some(0)));
    let side = |phase: Phase| engine.profile_for("m", phase).map(|(_, p)| p.name.clone());
    assert_eq!(side(Phase::Encode), Some("q".to_string()));
    assert_eq!(side(Phase::Prefill), Some("p".to_string()));
    assert_eq!(side(Phase::Decode), Some("p".to_string()));
    assert_eq!(side(Phase::Single), None, "no side of the plan");
    let presets = PolicySpec::epd_presets("consistent_hashing", "least_load", "round_robin")
        .expect("the epd presets");
    assert_eq!(presets.bindings[0].plan, Some(PlanName::Epd));
    assert_eq!(presets.profiles["encode"].score.len(), 1);
    assert!(presets.profiles["prefill"]
        .filter
        .contains(&"has-capacity".into()));
    let engine = presets.validate().expect("validates");
    assert!(engine.needs().ring && engine.needs().loads);
    assert!(matches!(
        engine.binding("m", Phase::Prefill).map(|b| b.plan),
        Some(Plan::Epd { .. })
    ));
    let no_encode = spec_with_binding(r#"{"plan":"epd","profiles":{"prefill":"p","decode":"p"}}"#);
    assert_eq!(
        no_encode.validate().err(),
        Some(SpecError::SideUnnamed {
            index: 0,
            plan: "epd",
            side: "encode"
        })
    );
    let two_phases = spec_with_binding(
        r#"{"match":{"phase":["prefill","decode"]},"plan":"epd","profiles":{"encode":"q","prefill":"p","decode":"p"}}"#,
    );
    assert_eq!(
        two_phases.validate().err(),
        Some(SpecError::PlanPhases {
            index: 0,
            plan: "epd",
            side: "encode"
        })
    );
}

#[test]
fn a_sampling_picker_without_a_scorer_is_refused() {
    let mut spec = PolicySpec::preset("power_of_two").expect("preset");
    spec.profiles
        .get_mut("power_of_two")
        .expect("profile")
        .score
        .clear();
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::PickerNeedsScorer {
            profile: "power_of_two".into(),
            picker: "power-of-two".into()
        })
    );
    let count_first_form = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"power-of-two-count-first"}}}"#,
    );
    assert_eq!(
        count_first_form.validate().err(),
        Some(SpecError::PickerNeedsScorer {
            profile: "p".into(),
            picker: "power-of-two-count-first".into()
        })
    );
    let requests_form = doc(r#"{ "apiVersion": "smg.policy/v1",
          "profiles": { "p2": { "score": ["least-requests"], "pick": "power-of-two" } } }"#);
    let engine = requests_form
        .validate()
        .expect("the requests form validates");
    assert!(!engine.needs().loads);
}

#[test]
fn a_spec_without_bindings_binds_its_first_profile_to_everything() {
    let spec = doc(r#"{ "apiVersion": "smg.policy/v1",
          "profiles": { "only": { "filter": ["healthy"], "pick": "passthrough" } } }"#);
    let engine = spec.validate().expect("validates");
    let (_, profile) = engine
        .profile_for("anything", Phase::Decode)
        .expect("bound");
    assert_eq!(profile.name, "only");
    assert_eq!(
        PolicySpec {
            profiles: BTreeMap::new(),
            ..spec
        }
        .validate()
        .err(),
        Some(SpecError::Empty)
    );
}

#[test]
fn a_weight_or_parameter_out_of_range_is_refused_by_its_path() {
    let cases = [
        (r#"{"least-load":{"weight":-1}}"#, "weight"),
        (r#"{"least-load":{"weight":0}}"#, "weight"),
        (
            r#"{"least-load":{"kv_pressure_weight":-0.5}}"#,
            "kv_pressure_weight",
        ),
        (
            r#"{"least-load":{"mean_prefill_tokens":0}}"#,
            "mean_prefill_tokens",
        ),
        (
            r#"{"least-load":{"default_throughput":0}}"#,
            "default_throughput",
        ),
    ];
    for (score, name) in cases {
        assert_eq!(
            bad_field(&spec_with_score(score)),
            format!("profiles.p.score[0].least-load.{name}"),
            "{score}"
        );
    }
}

/// The scores combine by each weight's share of the weights' sum. A
/// profile whose sum is not finite, or has no finite reciprocal, is
/// refused at its score list: its shares would lose the order of every
/// row. A weight under the normal range beside one that is not passes.
#[test]
fn weights_whose_sum_gives_no_finite_share_are_refused_at_the_score_list() {
    for score in [
        r#"{"least-load":{"weight":1e-40}}"#,
        r#"{"least-load":{"weight":3e38}},{"least-requests":{"weight":3e38}}"#,
    ] {
        assert_eq!(
            bad_field(&spec_with_score(score)),
            "profiles.p.score",
            "{score}"
        );
    }
    spec_with_score(r#"{"least-load":{"weight":1e-40}},"least-requests""#)
        .validate()
        .expect("a sum in the normal range");
}

/// The uncached credit validates beside a hash index, as it does beside a
/// tree index and beside none: the validator refuses the word nowhere. A
/// single request under a hash index may be decided inside a placement
/// map its host lends, and its pick of a worker the request's head names
/// states the head, which the profile's count of sends reads. The classic
/// policy credits a holder of its map the boundary it holds
/// (`select_worker_hash`, model_gateway/src/policies/cache_aware.rs). So
/// beside each index the profile's count credits a send's remainder where
/// the profile writes the word, and counts every send whole where it
/// unsets the word or leaves it out.
#[test]
fn the_uncached_credit_validates_beside_a_hash_index() {
    let with = |index: &str, spill: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"boundaries":[512,2048]}},"index":{index},"profiles":{{"p":{{"score":["least-load",{{"prefix-affinity":{{"spill":{spill}}}}}],"pick":"best"}}}}}}"#
        ))
    };
    let words = [
        (r#"{"uncached_credit":true}"#, true),
        (r#"{"uncached_credit":false}"#, false),
        ("{}", false),
    ];
    for index in [r#"{"chat-*":{"kind":"hash"}}"#, r#"{"chat-*":{}}"#, "{}"] {
        for (spill, credits) in words {
            let engine = with(index, spill).validate();
            let engine = engine.unwrap_or_else(|refusal| panic!("{index} {spill}: {refusal:?}"));
            let counts = engine.sent_credits.iter();
            let credited = counts.filter(|count| count.credits_remainder()).count();
            assert_eq!(credited, usize::from(credits), "{index} {spill}");
        }
    }
}

#[test]
fn a_misspelt_or_unknown_scorer_is_refused_by_name() {
    // A key that is no built-in's parses, since a catalog may add the
    // name; the validator refuses it by name, whatever is written under
    // it.
    match spec_with_score(r#"{"least_load":{"kv_pressure_weight":5}}"#).validate() {
        Err(SpecError::UnknownScorer { name, .. }) => assert_eq!(name, "least_load"),
        other => panic!("validated as {other:?}"),
    }
    // With parameters, a built-in's one-key map goes to its parameter
    // struct whole, so the message names the key instead of "no variant
    // matched".
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":[{"least-requests":{"kv_pressure_weight":5}}],"pick":"best"}}}"#,
    );
    assert!(err.contains("unknown field `kv_pressure_weight`"), "{err}");
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":[{"least-load":{"weight":1},"least-requests":{}}],"pick":"best"}}}"#,
    );
    assert!(err.contains("single key"), "{err}");
    match spec_with_score(r#""least_load""#).validate() {
        Err(SpecError::UnknownScorer { name, .. }) => assert_eq!(name, "least_load"),
        other => panic!("validated as {other:?}"),
    }
}

#[test]
fn a_model_glob_is_a_single_leading_or_trailing_star() {
    for model in ["llama*-chat", "*-7b*", "", "**"] {
        let spec = spec_with_binding(&format!(
            r#"{{"match":{{"model":{model:?}}},"profile":"p"}}"#
        ));
        assert!(
            matches!(
                spec.validate(),
                Err(SpecError::BadModelGlob { index: 0, .. })
            ),
            "{model:?}"
        );
    }
    for model in ["*", "llama*", "*-chat", "llama-3"] {
        let spec = spec_with_binding(&format!(
            r#"{{"match":{{"model":{model:?}}},"profile":"p"}}"#
        ));
        assert!(spec.validate().is_ok(), "{model:?}");
    }
}

#[test]
fn a_pair_binding_names_both_phases_or_none() {
    let spec = spec_with_binding(
        r#"{"match":{"phase":["prefill"]},"plan":"pd-pair","profiles":{"prefill":"p","decode":"p"}}"#,
    );
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::PlanPhases {
            index: 0,
            plan: "pd-pair",
            side: "decode"
        })
    );
    let both = spec_with_binding(
        r#"{"match":{"phase":["prefill","decode"]},"plan":"pd-pair","profiles":{"prefill":"p","decode":"p"}}"#,
    );
    assert!(both.validate().is_ok());
}

#[test]
fn the_view_refuses_denied_duplicate_and_malformed_headers() {
    assert_eq!(
        bad_field(&spec_with_view(r#"{"headers":["Authorization"]}"#)),
        "view.headers[0]"
    );
    assert_eq!(
        spec_with_view(r#"{"headers":["x-a","cookie"]}"#)
            .validate()
            .err(),
        Some(SpecError::DeniedHeader {
            path: "view.headers[1]".into(),
            name: "cookie".into()
        })
    );
    assert_eq!(
        spec_with_view(r#"{"headers":["x-a","x-a"]}"#)
            .validate()
            .err(),
        Some(SpecError::Duplicate {
            path: "view.headers".into(),
            name: "x-a".into()
        })
    );
    let tenant = spec_with_view(r#"{"headers":["x-smg-tenant-id"]}"#);
    assert!(tenant.validate().is_ok());
    assert_eq!(
        tenant.validate_with(&["X-SMG-Tenant-Id"]).err(),
        Some(SpecError::DeniedHeader {
            path: "view.headers[0]".into(),
            name: "x-smg-tenant-id".into()
        })
    );
    let engine = spec_with_view(r#"{"headers":["x-session-id"]}"#)
        .validate()
        .expect("an allow-listed header");
    assert!(engine.needs().headers);
}

#[test]
fn the_view_lists_at_most_256_headers() {
    let with_headers = |count: usize| {
        let names: Vec<String> = (0..count).map(|i| format!("\"x-h{i}\"")).collect();
        spec_with_view(&format!(r#"{{"headers":[{}]}}"#, names.join(",")))
    };
    let engine = with_headers(MAX_HEADERS)
        .validate()
        .expect("256 headers fill the byte of positions");
    assert!(engine.needs().headers);
    assert_eq!(
        with_headers(MAX_HEADERS + 1).validate().err(),
        Some(SpecError::TooManyHeaders {
            count: 257,
            max: 256
        })
    );
}

#[test]
fn the_view_checks_block_size_boundaries_and_the_hash_cap() {
    assert_eq!(
        bad_field(&spec_with_view(r#"{"block_size":0}"#)),
        "view.block_size"
    );
    assert_eq!(
        bad_field(&spec_with_view(r#"{"boundaries":[0,16]}"#)),
        "view.boundaries[0]"
    );
    for boundaries in ["[256,128]", "[256,256]", "[16,0]"] {
        assert_eq!(
            bad_field(&spec_with_view(&format!(
                r#"{{"boundaries":{boundaries}}}"#
            ))),
            "view.boundaries[1]",
            "{boundaries}"
        );
    }
    assert_eq!(
        bad_field(&spec_with_view(r#"{"max_block_hashes":0}"#)),
        "view.max_block_hashes"
    );
    // One frame of the Decide call carries 8,190 hashes: that cap is
    // taken, and one above it is refused by the field's name.
    let cap = |hashes: u32| spec_with_view(&format!(r#"{{"max_block_hashes":{hashes}}}"#));
    assert!(cap(MAX_BLOCK_HASHES).validate().is_ok());
    let refused = cap(MAX_BLOCK_HASHES + 1)
        .validate()
        .expect_err("a cap one frame cannot carry");
    assert_eq!(
        refused.to_string(),
        "view.max_block_hashes = 8191 is not at most 8190, the hashes one Decide frame carries"
    );
    let spec = spec_with_view(r#"{"block_size":128,"boundaries":[256,1024,4096]}"#);
    assert!(spec.validate().is_ok());
    assert_eq!(spec.view.max_block_hashes, 256);
}

#[test]
fn the_view_lists_are_capped_named_and_listed_once() {
    let list = |count: usize| {
        let names: Vec<String> = (0..count).map(|n| format!("\"n{n}\"")).collect();
        format!("[{}]", names.join(","))
    };
    let caps = [
        ("labels", MAX_LABELS),
        ("zones", MAX_ZONES),
        ("engines", MAX_ENGINES),
    ];
    for (field, max) in caps {
        let at_cap = spec_with_view(&format!(r#"{{"{field}":{}}}"#, list(max)));
        assert!(at_cap.validate().is_ok(), "{field}");
        let over = spec_with_view(&format!(r#"{{"{field}":{}}}"#, list(max + 1)));
        assert!(
            matches!(
                over.validate(),
                Err(SpecError::TooManyListed { path, count, max: cap })
                    if path == format!("view.{field}") && count == max + 1 && cap == max
            ),
            "{field}"
        );
        let unnamed = spec_with_view(&format!(r#"{{"{field}":["a",""]}}"#));
        assert_eq!(bad_field(&unnamed), format!("view.{field}[1]"));
        let twice = spec_with_view(&format!(r#"{{"{field}":["a","b","a"]}}"#));
        assert!(
            matches!(
                twice.validate(),
                Err(SpecError::Duplicate { path, name })
                    if path == format!("view.{field}") && name == "a"
            ),
            "{field}"
        );
    }
    // A label is a key, or a key and a value split at the first `=`:
    // neither side is empty, and the value may hold a `=` of its own.
    for label in ["=gold", "tier="] {
        let empty = spec_with_view(&format!(r#"{{"labels":["tier","{label}"]}}"#));
        assert_eq!(bad_field(&empty), "view.labels[1]", "{label}");
    }
    let spec = spec_with_view(r#"{"labels":["tier","tier=gold","note=a=b"]}"#);
    assert!(spec.validate().is_ok());
}

#[test]
fn a_view_that_declares_no_list_is_written_as_before() {
    let written = serde_json::to_string(&ViewSpec::default()).expect("the view serializes");
    for field in ["labels", "zones", "engines"] {
        assert!(!written.contains(field), "{written}");
    }
    let spec = spec_with_view(r#"{"labels":["tier=gold"],"zones":["east"],"engines":["alpha"]}"#);
    let written = serde_json::to_string(&spec.view).expect("the view serializes");
    let read: ViewSpec = serde_json::from_str(&written).expect("the view reads back");
    assert_eq!(read, spec.view);
    assert_eq!(
        (read.labels.len(), read.zones.len(), read.engines.len()),
        (1, 1, 1)
    );
}

#[test]
fn the_index_map_is_per_model_glob_and_a_hash_index_needs_boundaries() {
    let with_index = |index: &str, view: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{view},"index":{index},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        ))
    };
    assert_eq!(bad_field(&with_index(r#"{"a*b":{}}"#, "{}")), "index.a*b");
    // Each count is above zero, refused by its own name, the first
    // written in the type's order where two are zero.
    for count in ["ttl_s", "max_size", "sweep_s"] {
        let index = format!(r#"{{"*":{{"{count}":0}}}}"#);
        assert_eq!(
            bad_field(&with_index(&index, "{}")),
            format!("index.*.{count}")
        );
    }
    assert_eq!(
        bad_field(&with_index(r#"{"*":{"sweep_s":0,"ttl_s":0}}"#, "{}")),
        "index.*.ttl_s"
    );
    assert_eq!(
        with_index(r#"{"*":{"kind":"hash"}}"#, "{}")
            .validate()
            .err(),
        Some(SpecError::HashIndexNeedsBoundaries { model: "*".into() })
    );
    let hashed = with_index(
        r#"{"*":{"kind":"hash","ttl_s":300},"chat-*":{"max_size":1024}}"#,
        r#"{"boundaries":[512,2048]}"#,
    );
    assert!(hashed.validate().is_ok());
    assert_eq!(hashed.index["chat-*"].sweep_s, 120);
}

/// A zero count of an index key is refused whole: by its path, its
/// value and its reason.
#[test]
fn a_zero_count_of_an_index_key_is_refused_by_path_value_and_reason() {
    for count in ["ttl_s", "max_size", "sweep_s"] {
        let spec = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","index":{{"*":{{"{count}":0}}}},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        ));
        assert_eq!(
            spec.validate().err(),
            Some(SpecError::BadField {
                path: format!("index.*.{count}"),
                value: "0".to_owned(),
                reason: "above zero",
            })
        );
    }
}

/// A document that names no source reads each worker by what it has:
/// its stage asks a host for cache events and for the prefixes sent.
#[test]
fn a_source_left_out_reads_cache_events_and_sent_prefixes() {
    let needs = |score: &str| spec_with_score(score).validate().expect(score).needs();
    let left_out = needs(r#"{"prefix-affinity":{}}"#);
    assert_eq!(
        left_out,
        needs(r#"{"prefix-affinity":{"source":"merged"}}"#)
    );
    assert!(left_out.events && left_out.sent_prefixes);
    let index = needs(r#"{"prefix-affinity":{"source":"index"}}"#);
    assert!(index.events && !index.sent_prefixes);
}

/// Only a `sent.` term makes the profile's count of sends, and a time
/// limit on the sends needs one where `least-cost` is the only scorer.
#[test]
fn least_cost_keeps_a_count_of_sends_only_for_a_sent_term() {
    for (term, limit, want) in [
        ("candidate.in_flight", None, Ok(0)),
        ("sent.tokens", None, Ok(1)),
        ("sent.requests", Some(43), Ok(1)),
        (
            "candidate.in_flight",
            Some(43),
            Err("profiles.p.sent_ttl_ms"),
        ),
    ] {
        let mut spec = spec_with_score(&format!(r#"{{"least-cost":{{"terms":{{"{term}":7}}}}}}"#));
        spec.profiles.get_mut("p").expect("the profile").sent_ttl_ms = limit;
        let counts = match spec.validate() {
            Ok(engine) => Ok(engine.sent_credits.len()),
            Err(SpecError::BadField { path, .. }) => Err(path),
            Err(other) => panic!("{term} under {limit:?}: {other:?}"),
        };
        assert_eq!(
            counts,
            want.map_err(str::to_owned),
            "{term} under {limit:?}"
        );
    }
}

/// Profiles under one time limit and one report delay read one count
/// of sends. A profile under another limit or another delay keeps a
/// count of its own.
#[test]
fn profiles_under_one_sent_setting_read_one_count_of_sends() {
    for (sent, want) in [
        ((None, None), 1),
        ((Some(43), None), 2),
        ((None, Some(5)), 2),
    ] {
        let mut spec = doc(
            r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#,
        );
        let q = spec.profiles.get_mut("q").expect("the profile");
        (q.sent_ttl_ms, q.sent_report_delay_ms) = sent;
        let engine = spec.validate().expect("a valid document");
        assert_eq!(engine.sent_credits.len(), want, "q under {sent:?}");
        // Both scorers hold a count of the list, the ones the engine
        // feeds: the list holds each count once beside its readers.
        let readers = engine
            .sent_credits
            .iter()
            .map(|count| Arc::strong_count(count) - 1);
        assert_eq!(readers.sum::<usize>(), 2, "q under {sent:?}");
    }
}

/// A later document's count takes over the standing count under its
/// two settings, whichever profile reads that one, and shares its
/// entries. Where none stands under them it takes a copy of the sends
/// the standing counts hold, and shares no entry.
#[test]
fn a_later_count_shares_the_standing_one_under_its_settings_or_takes_a_copy() {
    let both = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#;
    let q_alone = r#"{"apiVersion":"smg.policy/v1","profiles":{"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"*"},"profile":"q"}]}"#;
    let worker = crate::engine::WorkerId(7);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    // A document with the limits its `p` and its `q` set.
    let built = |document: &str, limits: [Option<u32>; 2]| {
        let mut spec = doc(document);
        for (name, limit) in ["p", "q"].into_iter().zip(limits) {
            if let Some(profile) = spec.profiles.get_mut(name) {
                profile.sent_ttl_ms = limit;
            }
        }
        spec.validate().expect("a valid document")
    };
    // The entries a count holds: the map itself, told by its address.
    let entries = |count: &Arc<DispatchCredit>| count.credits().tally.load_full();
    // The limits of the standing `p` and `q`, the later document and
    // its limits, and of each later count, in the order its engine
    // holds them, the sends it holds and whether it shares a standing
    // count's entries. The send is in every standing count.
    let (shared, copied) = ((1, true), (1, false));
    for (was, later, limits, want) in [
        // The same document again.
        ([None, None], both, [None, None], vec![shared]),
        // `p` read the shared count first and leaves: `q` keeps it.
        ([None, None], q_alone, [None, None], vec![shared]),
        // Both under a new limit: their one count takes a copy.
        ([None, None], both, [Some(43), Some(43)], vec![copied]),
        // `p` leaves the shared count for a limit of its own: `q`
        // keeps the count, and `p` takes a copy of its send.
        ([None, None], both, [Some(43), None], vec![copied, shared]),
        // `p` takes the limit `q` had and `q` a new one: `p` shares
        // the count under its limit, and `q` takes a copy.
        (
            [Some(1), Some(9)],
            both,
            [Some(9), Some(43)],
            vec![shared, copied],
        ),
    ] {
        let standing = built(both, was);
        standing.on_dispatched(
            &crate::tracking::Lease::default(),
            &target,
            crate::tracking::Side::Single,
            0,
        );
        let next = built(later, limits);
        next.succeed(&standing);
        let stood: Vec<_> = standing.sent_credits.iter().map(entries).collect();
        let of = |count: &Arc<DispatchCredit>| {
            let own = entries(count);
            let shares = stood.iter().any(|stood| Arc::ptr_eq(stood, &own));
            (count.credits().held(worker), shares)
        };
        let held: Vec<_> = next.sent_credits.iter().map(of).collect();
        assert_eq!(held, want, "{was:?}, then {later} under {limits:?}");
    }
}

/// A later count holds the sends its own time limit still counts,
/// whichever standing count let them go. A standing count under a
/// shorter limit has let go what one under a longer limit still
/// holds. So where `p` takes the limit `q` had and `q` a longer one,
/// both later counts hold a send that is inside both limits, though
/// the count `p` made has let it go.
#[test]
fn a_later_count_keeps_the_sends_its_own_limit_still_counts() {
    const SENT: u64 = 91_300;
    let both = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#;
    let worker = crate::engine::WorkerId(7);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    let row = Candidate {
        id: worker,
        ..Default::default()
    };
    // The document with the limits its `p` and its `q` set.
    let built = |limits: [Option<u32>; 2]| {
        let mut spec = doc(both);
        for (name, limit) in ["p", "q"].into_iter().zip(limits) {
            let profile = spec.profiles.get_mut(name).expect("the profile");
            profile.sent_ttl_ms = limit;
        }
        spec.validate().expect("a valid document")
    };
    // The sends the count under the time limit `limit` holds at `now`,
    // as a decision under a profile of that limit reads them.
    let read = |engine: &Engine, limit: u32, now_micros: u64| {
        let facts = RequestFacts {
            now_micros,
            ..Default::default()
        };
        let mut counts = engine.sent_credits.iter();
        let count = counts.find(|count| count.settings.ttl_ms == Some(limit));
        let count = count.expect("a count under the limit");
        count.read(&facts, &row).requests
    };
    // `p` counts a send for one millisecond, and `q` for nine.
    let standing = built([Some(1), Some(9)]);
    let lease = crate::tracking::Lease {
        issued_micros: SENT,
        ..Default::default()
    };
    standing.on_dispatched(&lease, &target, crate::tracking::Side::Single, 0);
    // Two milliseconds on, a decision under each profile reads its
    // count: the send is past `p`'s limit and inside `q`'s.
    let now = SENT + 2_000;
    assert_eq!(read(&standing, 1, now), 0, "past one millisecond");
    assert_eq!(read(&standing, 9, now), 1, "inside nine");
    // `p` takes the limit `q` had, and `q` a longer one: the send is
    // inside both.
    let next = built([Some(9), Some(43)]);
    next.succeed(&standing);
    let held = [9, 43].map(|limit| read(&next, limit, now));
    assert_eq!(held, [1, 1], "under the limit `q` had and a longer one");
}

#[test]
fn every_catalog_scorer_parses_and_the_ones_this_build_lacks_are_refused_by_name() {
    let in_build = [
        "least-load",
        "least-requests",
        "fewest-sessions",
        "session-affinity",
        "prefix-affinity",
        "consistent-hash",
        "kv-pressure",
        "warmup-slice",
        "bucket",
    ];
    for &name in SCORERS {
        let bare = spec_with_score(&format!("{name:?}"));
        if in_build.contains(&name) {
            assert!(bare.validate().is_ok(), "{name}");
        } else if matches!(name, "resident-work" | "least-cost") {
            assert_eq!(bad_field(&bare), "profiles.p.score[0]");
        } else {
            assert_eq!(
                not_in_build(&bare).0,
                format!("profiles.p.score[0].{name}"),
                "{name}"
            );
        }
    }
    // The affinity stages and the bucket stage build with their
    // parameters; the forms a later step carries are refused by name.
    for score in [
        r#"{"kv-pressure":{"spread":0.3,"ceiling":0.9}}"#,
        r#"{"warmup-slice":{"secs":0,"miss_share":0.5}}"#,
        r#"{"prefix-affinity":{"threshold":0.5,"source":"merged","spill":{"abs":8,"rel":2.0}}}"#,
        r#"{"prefix-affinity":{"decay":0.9}}"#,
        r#"{"prefix-affinity":{"decay":0.9,"temperature":0.05}}"#,
        r#"{"prefix-affinity":{"accounting_ttl_ms":200}}"#,
        r#"{"prefix-affinity":{"accounting_ttl_ms":200,"source":"predictor"}}"#,
        r#"{"prefix-affinity":{"accounting_ttl_ms":200,"decay":0.9,"temperature":0.05}}"#,
        r#"{"prefix-affinity":{"spill":{"uncached_credit":true}}}"#,
        r#"{"bucket":{"abs_threshold":32,"rel_threshold":1.0001,"adjust_interval_s":5}}"#,
    ] {
        assert!(spec_with_score(score).validate().is_ok(), "{score}");
    }
    // The resident-work scorer is in the build with its parameter, and
    // reads the load reports.
    let resident = spec_with_score(r#"{"resident-work":{"request_tokens":512}}"#);
    assert!(resident.validate().expect("validates").needs().loads);
    // The consistent-hash scorer is in the build with its bounded-load
    // rule and with its prefix form, which reads the request's block
    // hashes; without the form it asks for none.
    let bounded = spec_with_score(r#"{"consistent-hash":{"bounded_load":{"factor":1.5}}}"#);
    let needs = bounded.validate().expect("validates").needs();
    assert!(needs.ring && !needs.token_hashes && !needs.text_hashes);
    let prefix = spec_with_score(
        r#"{"consistent-hash":{"prefix_tokens":512,"bounded_load":{"factor":1.5,"abs_margin":4}}}"#,
    );
    let needs = prefix.validate().expect("validates").needs();
    assert!(needs.ring && needs.token_hashes && needs.text_hashes);
    // Under a view that names boundaries the prefix ring keys at the
    // deepest one a request reaches, and asks for the same.
    let levelled = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"boundaries":[256,1024]},"profiles":{"p":{"score":[{"consistent-hash":{"prefix_tokens":512}}],"pick":"best"}}}"#,
    );
    let needs = levelled.validate().expect("validates").needs();
    assert!(needs.ring && needs.token_hashes && needs.text_hashes);
    // A ring with no prefix form reads no boundary and asks for no
    // hashes there.
    let plain = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"boundaries":[256,1024]},"profiles":{"p":{"score":[{"consistent-hash":{"bounded_load":{"factor":1.5}}}],"pick":"best"}}}"#,
    );
    let needs = plain.validate().expect("validates").needs();
    assert!(needs.ring && !needs.token_hashes && !needs.text_hashes);
}

/// The prefix depth is held to the view that carries the hashes: at
/// least one block of the view's block size, at most the blocks a
/// request carries.
#[test]
fn a_prefix_depth_the_view_cannot_carry_is_refused() {
    let spec = |view: &str, tokens: u32| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{view},"profiles":{{"p":{{"score":[{{"consistent-hash":{{"prefix_tokens":{tokens}}}}}],"pick":"best"}}}}}}"#
        ))
    };
    let refused = |view: &str, tokens: u32| match spec(view, tokens).validate() {
        Err(SpecError::BadField { path, reason, .. }) => {
            assert_eq!(
                path, "profiles.p.score[0].consistent-hash.prefix_tokens",
                "{view} {tokens}"
            );
            reason
        }
        other => panic!("{view} {tokens}: validated as {other:?}"),
    };
    let under = "at least one block of view.block_size";
    let over = "at most view.max_block_hashes blocks of view.block_size";
    // The default view: blocks of 16 tokens, 256 of them a request.
    for tokens in [16, 256, 4096, 4111] {
        assert!(spec("{}", tokens).validate().is_ok(), "{tokens}");
    }
    assert_eq!(refused("{}", 15), under);
    assert_eq!(refused("{}", 4112), over);
    // The view's own block size and its cap move both edges.
    let view = r#"{"block_size":64,"max_block_hashes":4}"#;
    for tokens in [64, 256, 319] {
        assert!(spec(view, tokens).validate().is_ok(), "{tokens}");
    }
    assert_eq!(refused(view, 63), under);
    assert_eq!(refused(view, 320), over);
    // Under a prefix key each of the view's boundaries is held to the
    // same two edges.
    let boundary = |boundaries: &str| {
        let view = format!(r#"{{"boundaries":{boundaries}}}"#);
        match spec(&view, 256).validate() {
            Err(SpecError::BadField { path, reason, .. }) => (path, reason),
            other => panic!("{boundaries}: validated as {other:?}"),
        }
    };
    assert!(spec(r#"{"boundaries":[16,4096,4111]}"#, 256)
        .validate()
        .is_ok());
    assert_eq!(
        boundary("[8,64]"),
        (
            "view.boundaries[0]".to_string(),
            "at least one block of view.block_size under a consistent-hash prefix key"
        )
    );
    assert_eq!(
        boundary("[64,4112]"),
        (
            "view.boundaries[1]".to_string(),
            "at most view.max_block_hashes blocks of view.block_size under a consistent-hash prefix key"
        )
    );
    // A view that no prefix key reads keeps such boundaries.
    assert!(spec_with_view(r#"{"boundaries":[8,4112]}"#)
        .validate()
        .is_ok());
}

/// A host that lends its ring to every request a ring places says so in
/// its catalog (`StageRegistry::lending_rings`), and the prefix depths of
/// a profile its ring places are held to none of those edges: a lent ring
/// keys a prompt by its heads, cut in tokens, and reads no block. Each
/// document the stock catalog refuses for a depth or a boundary is taken
/// over that one. The stock catalog refuses each as it did, a ring of 256
/// tokens under blocks of 512 in its own sentence. The word moves no other
/// check.
#[test]
fn a_host_that_lends_its_ring_is_held_to_no_prefix_depth() {
    let lending = StageRegistry::builtin().lending_rings();
    let spec = |view: &str, tokens: u32| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{view},"profiles":{{"p":{{"score":[{{"consistent-hash":{{"prefix_tokens":{tokens}}}}}],"pick":"best"}}}}}}"#
        ))
    };
    // A depth under one block and one past the blocks a request carries,
    // a depth of 256 tokens under blocks of 512, and a boundary at each
    // edge under a prefix key.
    let rows = [
        ("{}", 15),
        ("{}", 4112),
        (r#"{"block_size":512}"#, 256),
        (r#"{"boundaries":[8,64]}"#, 256),
        (r#"{"boundaries":[64,4112]}"#, 256),
    ];
    for (view, tokens) in rows {
        let document = spec(view, tokens);
        assert!(
            matches!(document.validate(), Err(SpecError::BadField { .. })),
            "{view} {tokens}: the stock catalog"
        );
        let taken = document.validate_in(&lending, &[]);
        assert_eq!(taken.err(), None, "{view} {tokens}");
    }
    let refusal = spec(r#"{"block_size":512}"#, 256).validate();
    assert_eq!(
        refusal.err().map(|refusal| refusal.to_string()),
        Some(
            "profiles.p.score[0].consistent-hash.prefix_tokens = 256 is not at least one block of view.block_size"
                .to_owned()
        )
    );
    // A depth of no token is refused over either catalog.
    assert!(spec("{}", 0).validate_in(&lending, &[]).is_err());
}

/// The lent ring places a profile whose scorers read a ring at one depth
/// and which no binding names as a shadow. Any other profile keys by its
/// own blocks. A profile of two depths is stated no place on the lent
/// ring, and neither is one of a prefix ring beside the plain ring. A
/// shadow is lent none beside a live profile of another depth, and the
/// check asks no more of a shadow than its name. So over the catalog of a
/// host that lends its ring the check holds each of them to the view's
/// blocks, at the path and in the sentence of the stock check. Two rings
/// of one depth in a profile are placed, and so are a pair's two sides of
/// two depths, each by its own: those are held to no block.
#[test]
fn a_profile_the_lent_ring_does_not_place_is_held_to_the_blocks() {
    let lending = StageRegistry::builtin().lending_rings();
    let ring = |tokens: u32| format!(r#"{{"consistent-hash":{{"prefix_tokens":{tokens}}}}}"#);
    let profile = |score: &[String]| format!(r#"{{"score":[{}],"pick":"best"}}"#, score.join(","));
    let spec = |profiles: String, bindings: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"block_size":512}},"profiles":{{{profiles}}},"bindings":[{bindings}]}}"#
        ))
    };
    let alone = |score: &[String]| spec(format!(r#""p":{}"#, profile(score)), "");
    let two = |first: &str, second: &str, bindings: &str| {
        let (first_ring, second_ring) = (profile(&[ring(256)]), profile(&[ring(128)]));
        let profiles = format!(r#""{first}":{first_ring},"{second}":{second_ring}"#);
        spec(profiles, bindings)
    };
    let plain = r#""consistent-hash""#.to_owned();
    // Under blocks of 512 a depth of 128 or of 256 tokens holds no block.
    let rows = [
        (
            "two rings of two depths in one profile",
            alone(&[ring(128), ring(256)]),
            Some("profiles.p.score[0].consistent-hash.prefix_tokens"),
        ),
        (
            "a prefix ring beside the plain ring",
            alone(&[plain, ring(256)]),
            Some("profiles.p.score[1].consistent-hash.prefix_tokens"),
        ),
        (
            "a shadow of another depth than its live profile's",
            two("live", "trial", r#"{"profile":"live","shadow":"trial"}"#),
            Some("profiles.trial.score[0].consistent-hash.prefix_tokens"),
        ),
        (
            "a shadow of its live profile's own depth",
            spec(
                format!(
                    r#""live":{},"trial":{}"#,
                    profile(&[ring(256)]),
                    profile(&[ring(256)])
                ),
                r#"{"profile":"live","shadow":"trial"}"#,
            ),
            Some("profiles.trial.score[0].consistent-hash.prefix_tokens"),
        ),
        (
            "two rings of one depth in one profile",
            alone(&[ring(256), ring(256)]),
            None,
        ),
        (
            "a pair's two sides of two depths",
            two(
                "decode",
                "prefill",
                r#"{"plan":"pd-pair","profiles":{"prefill":"prefill","decode":"decode"}}"#,
            ),
            None,
        ),
    ];
    for (row, document, held) in rows {
        let path = match document.validate_in(&lending, &[]) {
            Ok(_) => None,
            Err(SpecError::BadField { path, .. }) => Some(path),
            Err(other) => panic!("{row}: refused as {other}"),
        };
        assert_eq!(path.as_deref(), held, "{row}");
        assert!(
            matches!(document.validate(), Err(SpecError::BadField { .. })),
            "{row}: the stock catalog"
        );
    }
    // The sentence is the stock check's own.
    let refusal = alone(&[ring(128), ring(256)]).validate_in(&lending, &[]);
    assert_eq!(
        refusal.err().map(|refusal| refusal.to_string()),
        Some(
            "profiles.p.score[0].consistent-hash.prefix_tokens = 128 is not at least one block of view.block_size"
                .to_owned()
        )
    );
}

#[test]
fn stage_parameters_are_range_checked_before_the_build_check() {
    let cases = [
        (r#"{"kv-pressure":{"spread":0}}"#, "kv-pressure.spread"),
        (r#"{"warmup-slice":{"share":2}}"#, "warmup-slice.share"),
        (
            r#"{"bucket":{"rel_threshold":0.5}}"#,
            "bucket.rel_threshold",
        ),
        (
            r#"{"consistent-hash":{"prefix_tokens":0}}"#,
            "consistent-hash.prefix_tokens",
        ),
        (
            r#"{"consistent-hash":{"bounded_load":{"factor":0.9}}}"#,
            "consistent-hash.bounded_load.factor",
        ),
        (
            r#"{"prefix-affinity":{"threshold":1.5}}"#,
            "prefix-affinity.threshold",
        ),
        (
            r#"{"prefix-affinity":{"spill":{"rel":0.5}}}"#,
            "prefix-affinity.spill.rel",
        ),
    ];
    for (score, path) in cases {
        assert_eq!(
            bad_field(&spec_with_score(score)),
            format!("profiles.p.score[0].{path}"),
            "{score}"
        );
    }
}

/// A `prefix-affinity` entry takes a temperature under the bound of its
/// decay: a finite number at or above zero, refused at the entry's path in
/// the decay's words. Within the bound the entry builds.
#[test]
fn a_prefix_affinity_temperature_is_bounded_as_its_decay_is() {
    let entry = |name: &str, value: &str| {
        spec_with_score(&format!(
            r#"{{"prefix-affinity":{{"{name}":{value}}}}},"least-load""#
        ))
    };
    let refusal = |name: &str, value: &str| match entry(name, value).validate() {
        Err(SpecError::BadField { path, reason, .. }) => (path, reason),
        other => panic!("{name} of {value} validated as {other:?}"),
    };
    // A number below zero, far from it and next to it. A number past the
    // greatest finite one is held with every field of single precision.
    for value in ["-0.5", "-1e-30"] {
        let (path, reason) = refusal("temperature", value);
        assert_eq!(path, "profiles.p.score[0].prefix-affinity.temperature");
        assert_eq!(reason, "a finite number at or above zero", "{value}");
        assert_eq!(reason, refusal("decay", value).1, "{value}");
    }
    for value in ["0", "0.05", "0.3", "3.4e38"] {
        let written = entry("temperature", value);
        assert!(written.validate().is_ok(), "{value}");
        // The decay builds within the same bound.
        let decayed = entry("decay", value);
        assert!(decayed.validate().is_ok(), "a decay of {value}");
    }
}

/// One profile for every assignment: the `manual` preset's picker
/// leaves the placement to the binding's rule, the rule names the
/// classic default, and each other assignment is that one field and
/// validates. The recorded rows hold where each one places. The built
/// engine answers each rule with the assignment the document names:
/// under this picker it places a `delegate` by the fewest in flight,
/// and a reader of the binding still reads `delegate`.
#[test]
fn the_manual_preset_is_one_profile_for_every_assignment() {
    let mut spec = PolicySpec::preset("manual").expect("the preset");
    let pick = spec.profiles.get("manual").map(|p| p.pick.name());
    assert_eq!(pick, Some("manual"));
    let default = spec
        .bindings
        .first()
        .and_then(|b| b.sessions.as_ref())
        .map(|rule| rule.assignment);
    assert_eq!(default, Some(Assignment::Random), "the classic default");
    for assignment in [
        Assignment::Random,
        Assignment::MinLoad,
        Assignment::MinGroup,
        Assignment::Delegate,
    ] {
        let rule = spec
            .bindings
            .first_mut()
            .and_then(|b| b.sessions.as_mut())
            .expect("the preset's sessions rule");
        rule.assignment = assignment;
        let engine = spec.validate().expect("every assignment validates");
        assert_eq!(
            engine.needs().active_sessions,
            assignment == Assignment::MinGroup,
            "{assignment:?}"
        );
        let read_back = engine
            .binding("m", Phase::Single)
            .and_then(|binding| binding.sessions)
            .map(|rule| rule.assignment);
        assert_eq!(read_back, Some(assignment), "read back as declared");
    }
}

/// The `manual` preset's whole rule, as the gateway's keyed policy runs
/// today: the routing-key header as the session key and the view's one
/// header, no header list of the rule's own, four hours of idle time
/// swept each minute, a random assignment, no in-flight cap, no session
/// id issued, the first worker back in the lead.
#[test]
fn the_manual_preset_states_its_whole_rule() {
    let spec = PolicySpec::preset("manual").expect("the preset");
    let rule = spec
        .bindings
        .first()
        .and_then(|b| b.sessions.as_ref())
        .expect("the preset's sessions rule");
    assert_eq!(
        *rule,
        SessionsSpec {
            sticky_header: "x-smg-routing-key".into(),
            headers: vec![],
            ttl_s: 14_400,
            sweep_s: 60,
            assignment: Assignment::Random,
            inflight_cap: u16::MAX,
            issue_session_id: false,
            recovery: Recovery::Original,
            rule_placed: RulePlaced::Told,
            sides: None,
        }
    );
    assert_eq!(spec.view.headers, ["x-smg-routing-key"]);
}

/// The manual picker places by a sessions rule, and a rule runs under
/// the single plan and on the two sides of a pair, and places no item.
/// So on the encode side of `epd` the profile is refused, with the side
/// that names it, whatever the pair's two sides run. The built picker
/// answers, so any picker that leaves the placement to the rule is
/// refused the same way.
#[test]
fn the_manual_picker_on_the_encode_side_of_epd_is_not_in_this_build() {
    for (prefill, decode) in [("q", "q"), ("sticky", "sticky")] {
        let epd = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},"bindings":[{{"plan":"epd","profiles":{{"encode":"sticky","prefill":"{prefill}","decode":"{decode}"}}}}]}}"#
        ));
        assert_eq!(
            not_in_build(&epd),
            (
                "bindings[0].profiles.encode".to_string(),
                "a picker that places by the sessions rule on the encode side"
            ),
            "{prefill} and {decode}"
        );
    }
    // Each profile whose picker leaves the placement to the rule is
    // refused there, the second of two by name as the first, beside the
    // other on the prefill side.
    for (encode, prefill) in [("held", "sticky"), ("sticky", "held")] {
        let epd = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"held":{{"pick":"manual"}},"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},"bindings":[{{"plan":"epd","profiles":{{"encode":"{encode}","prefill":"{prefill}","decode":"q"}}}}]}}"#
        ));
        assert_eq!(
            not_in_build(&epd),
            (
                "bindings[0].profiles.encode".to_string(),
                "a picker that places by the sessions rule on the encode side"
            ),
            "{encode} on the encode side"
        );
    }
    // On a side of a pair the same profile validates, and so it does
    // under the single plan, here with no rule; the preset is the
    // profile with one.
    let pair = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"q":{"pick":"random"},"sticky":{"pick":"manual"}},"bindings":[{"plan":"pd-pair","profiles":{"prefill":"q","decode":"sticky"}}]}"#,
    );
    assert!(pair.validate().is_ok());
    let single = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"sticky":{"pick":"manual"}},"bindings":[{"profile":"sticky"}]}"#,
    );
    assert!(single.validate().is_ok());
}

/// A sessions rule that says `issue_session_id` validates in the build of a
/// host that issues session ids, as its catalog says
/// (`StageRegistry::issuing_session_ids`). There a header of the
/// binding's key takes an id's 32 bytes, or the rule is refused by name.
/// The target's header takes none, where it is a source of the key too.
/// A build without the engine over worker lists has no value that
/// issues an id, and no catalog that says so.
///
/// A host that issues none refuses the word at its path, in the words it
/// was refused in before, whatever the binding's key reads. The stock
/// catalog is such a host's.
#[test]
fn issue_session_id_runs_in_the_build_of_a_host_that_issues_ids() {
    let ruled = |rules: &str| spec_with_binding(&format!(r#"{{"profile":"p",{rules}}}"#));
    let own = r#""sessions":{"sticky_header":"x-session-id","issue_session_id":true}"#;
    let block = |sources: &str| {
        format!(r#""routing_key":{{"sources":[{sources}]}},"sessions":{{"issue_session_id":true}}"#)
    };
    let behind = block(r#"{"header":"x-conversation"},{"rid":true}"#);
    let headless = [
        r#"{"rid":true}"#,
        r#"{"header":"x-conversation","max_bytes":31}"#,
        r#"{"rid":true},{"header":"x-forwarded-for","client":true}"#,
        r#"{"rid":true},{"header":"x-target","target":true}"#,
        r#"{"header":"x-target"},{"header":"x-target","target":true}"#,
    ];
    let silent = r#""sessions":{"sticky_header":"x-session-id","issue_session_id":false}"#;
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        assert!(ruled(own).validate_in(&issuing, &[]).is_ok());
        assert!(ruled(&behind).validate_in(&issuing, &[]).is_ok());
        let wide = block(
            r#"{"header":"x-short","max_bytes":16},{"header":"x-conversation","max_bytes":32}"#,
        );
        assert!(ruled(&wide).validate_in(&issuing, &[]).is_ok());
        let beside = block(
            r#"{"header":"x-target"},{"header":"x-target","target":true},{"header":"x-conversation"}"#,
        );
        assert!(ruled(&beside).validate_in(&issuing, &[]).is_ok());
        for sources in headless {
            assert_eq!(
                ruled(&block(sources)).validate_in(&issuing, &[]).err(),
                Some(SpecError::BadSessions {
                    index: 0,
                    name: "issue_session_id",
                    reason: "left out while no header of the key takes an id's 32 bytes",
                }),
                "{sources}"
            );
        }
        assert!(ruled(silent).validate_in(&issuing, &[]).is_ok());
    }
    // A host that issues none: the words of the build before.
    let stock = StageRegistry::builtin();
    let rules = [own.to_owned(), behind, block(headless[0])];
    for rules in &rules {
        let refused = match ruled(rules).validate_in(&stock, &[]) {
            Err(SpecError::NotInBuild { path, what }) => (path, what),
            other => panic!("{rules}: validated as {other:?}"),
        };
        let at = "bindings[0].sessions.issue_session_id".to_owned();
        assert_eq!(refused, (at, "issuing a session id"), "{rules}");
    }
    assert!(ruled(silent).validate_in(&stock, &[]).is_ok());
}

/// A sessions rule that never expires (`ttl_s: 4294967295`) takes no
/// `issue_session_id`, in the build of a host that issues ids. A client
/// that never sends its id back leaves one pin a request, and no sweep
/// takes such a pin out of the table. The rule is refused by the word's
/// name, whatever its sweep says and whatever the binding's key reads. A
/// rule one second short of for ever takes the word, and a rule for ever
/// that leaves the word out validates.
///
/// A host that issues none refuses the word in the words it was refused in
/// before, whatever the rule's `ttl_s` says.
#[test]
fn issue_session_id_is_refused_beside_a_rule_that_never_expires() {
    let ruled = |rules: &str| spec_with_binding(&format!(r#"{{"profile":"p",{rules}}}"#));
    let lasting = |ttl_s: u32, issue: bool| {
        let rule = r#""sticky_header":"x-session-id""#;
        format!(r#""sessions":{{{rule},"ttl_s":{ttl_s},"issue_session_id":{issue}}}"#)
    };
    let for_ever = lasting(u32::MAX, true);
    let silent = lasting(u32::MAX, false);
    let unswept = r#""sessions":{"sticky_header":"x-session-id","ttl_s":4294967295,"sweep_s":4294967295,"issue_session_id":true}"#;
    // A key whose one header takes no id's 32 bytes: the word is refused
    // there for two reasons, and the rule's own is the one it is told.
    let keyed = r#""routing_key":{"sources":[{"header":"x-conversation","max_bytes":31}]},"sessions":{"ttl_s":4294967295,"issue_session_id":true}"#;
    let rules = [for_ever.as_str(), unswept, keyed];
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        let reason = "left out while ttl_s is 4294967295: an issued id's pin would never leave";
        let refused = SpecError::BadSessions {
            index: 0,
            name: "issue_session_id",
            reason,
        };
        for rules in rules {
            let said = ruled(rules).validate_in(&issuing, &[]).err();
            assert_eq!(said.as_ref(), Some(&refused), "{rules}");
        }
        let short = lasting(u32::MAX - 1, true);
        assert!(ruled(&short).validate_in(&issuing, &[]).is_ok());
        assert!(ruled(&silent).validate_in(&issuing, &[]).is_ok());
    }
    // A host that issues none: the words of the build before.
    let stock = StageRegistry::builtin();
    for rules in rules {
        let refused = match ruled(rules).validate_in(&stock, &[]) {
            Err(SpecError::NotInBuild { path, what }) => (path, what),
            other => panic!("{rules}: validated as {other:?}"),
        };
        let at = "bindings[0].sessions.issue_session_id".to_owned();
        assert_eq!(refused, (at, "issuing a session id"), "{rules}");
    }
    assert!(ruled(&silent).validate_in(&stock, &[]).is_ok());
}

/// A document says each binding whose sessions rule issues a session id,
/// by its place, with the header its id comes back under: the first of the
/// rule's headers that takes an id. A binding whose rule issues none is
/// not said, and neither is one with no rule.
///
/// The document is read as it is written: a host's judge asks it ahead of
/// every check. So a document the validator refuses elsewhere answers too:
/// one whose issuing binding names a profile the document does not hold,
/// under a view that lists no header.
#[test]
fn a_document_says_each_issuing_binding_and_its_ids_header() {
    let document = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id","x-talk"]},"profiles":{"p":{"pick":"best"}},"bindings":[
            {"match":{"model":"code/*"},"profile":"p","sessions":{"sticky_header":"x-session-id"}},
            {"match":{"model":"chat/*"},"profile":"p","sessions":{"sticky_header":"x-talk","headers":["x-talk","x-session-id"],"issue_session_id":true}},
            {"profile":"p"}]}"#,
    );
    let issued: Vec<_> = document.issued_session_headers().collect();
    assert_eq!(issued, [(1, "x-talk".to_owned())]);
    let silent = spec_with_binding(r#"{"profile":"p"}"#);
    assert_eq!(silent.issued_session_headers().count(), 0);

    let faulty = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}},"bindings":[
            {"profile":"nobody","sessions":{"sticky_header":"x-talk","issue_session_id":true}}]}"#,
    );
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        let refused = faulty.validate_in(&issuing, &[]);
        assert!(refused.is_err(), "refused, and not for the word");
    }
    let issued: Vec<_> = faulty.issued_session_headers().collect();
    assert_eq!(issued, [(0, "x-talk".to_owned())]);
}

/// A binding that says `override: allowed` validates under every plan in
/// the build of a host that hands the engine the profile a request names,
/// as its catalog says (`StageRegistry::naming_profiles`): one name speaks
/// for both sides of a pair. A build without the engine over worker lists
/// has no call that takes a name, and no catalog that says so.
///
/// A host that hands no name refuses the word under every plan, in the
/// words it was refused in before. The stock catalog is such a host's.
/// `locked`, the default, validates under it.
#[test]
fn override_allowed_runs_under_every_plan_of_a_host_in_process() {
    let bound = |plan: &str, word: &str| {
        let profiles = match plan {
            "single" => r#""profile":"p""#,
            "pd-pair" => r#""plan":"pd-pair","profiles":{"prefill":"p","decode":"q"}"#,
            _ => r#""plan":"epd","profiles":{"encode":"q","prefill":"p","decode":"q"}"#,
        };
        spec_with_binding(&format!(r#"{{{profiles},"override":"{word}"}}"#))
    };
    let lacks = |plan: &str, catalog: &StageRegistry| match bound(plan, "allowed")
        .validate_in(catalog, &[])
    {
        Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
        Ok(_) => None,
        Err(other) => panic!("{plan}: refused as {other:?}"),
    };
    let at = || "bindings[0].override".to_owned();
    #[cfg(feature = "in-process")]
    {
        let naming = StageRegistry::builtin().naming_profiles();
        for plan in ["single", "pd-pair", "epd"] {
            assert_eq!(lacks(plan, &naming), None, "{plan}");
            let locked = bound(plan, "locked").validate_in(&naming, &[]);
            assert!(locked.is_ok(), "{plan}");
        }
    }
    // A host that hands no name: the words of the build before, whatever
    // the plan.
    let unnamed = "the profile override header";
    let stock = StageRegistry::builtin();
    for plan in ["single", "pd-pair", "epd"] {
        assert_eq!(lacks(plan, &stock), Some((at(), unnamed)), "{plan}");
    }
    let refused = bound("single", "allowed").validate().err();
    let printed = refused.map(|refused| refused.to_string());
    let said = format!("bindings[0].override: {unnamed} is not in this build");
    assert_eq!(printed, Some(said));
    for plan in ["single", "pd-pair", "epd"] {
        let locked = bound(plan, "locked").validate_in(&stock, &[]);
        assert!(locked.is_ok(), "{plan}");
    }
}

/// The manual picker runs on the prefill and the decode side of `epd`, as
/// on the two sides of a pair. It runs on both, and on either one beside a
/// picker of its own. With no rule on its binding such a side is placed by
/// its assignment. Under a rule that tells its stages it follows its key.
///
/// A gateway's own check takes any policy on the prefill and the decode
/// side of its encode mode, the manual one among them: `validate_mode` in
/// `model_gateway/src/config/validation.rs`.
#[test]
fn the_manual_picker_runs_on_the_pairs_two_sides_of_epd() {
    let rule = r#","sessions":{"sticky_header":"x-session-id","inflight_cap":65535}"#;
    let epd = |prefill: &str, decode: &str, rule: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"]}},"profiles":{{"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},"bindings":[{{"plan":"epd","profiles":{{"encode":"q","prefill":"{prefill}","decode":"{decode}"}}{rule}}}]}}"#
        ))
    };
    for (prefill, decode) in [("sticky", "sticky"), ("sticky", "q"), ("q", "sticky")] {
        let sides = format!("{prefill} and {decode}");
        let bare = epd(prefill, decode, "");
        assert!(bare.validate().is_ok(), "{sides}");
        let ruled = epd(prefill, decode, rule);
        assert!(ruled.validate().is_ok(), "{sides}");
    }
}

/// A sessions rule under the pair plan is in the stock build, which a host
/// whose leases are on file validates by too: a file of leases keeps each
/// side's own session verdict.
#[test]
fn a_pairs_sessions_rule_is_in_the_build_of_a_host_whose_leases_are_on_file() {
    let rule = r#"{"sticky_header":"x-session-id","inflight_cap":65535}"#;
    let pair = format!(
        r#"{{"plan":"pd-pair","profiles":{{"prefill":"q","decode":"q"}},"sessions":{rule}}}"#
    );
    let pair = spec_with_binding(&pair);
    assert!(pair.validate_in(&StageRegistry::builtin(), &[]).is_ok());
}

#[test]
fn the_pickers_of_v1_resolve_or_are_refused_by_name() {
    assert_eq!(
        bad_field(&spec_with_pick(r#""best-with-temperature""#)),
        "profiles.p.pick"
    );
    // A temperature within the bounds builds the picker: zero, a small
    // one, and one near the greatest finite number.
    for temperature in ["0", "0.05", "3.4e38"] {
        let pick = format!(r#"{{"best-with-temperature":{{"temperature":{temperature}}}}}"#);
        assert!(spec_with_pick(&pick).validate().is_ok(), "{temperature}");
    }
    // Beside a prefix-affinity entry the picker is built too, at zero and
    // above it: there it draws by the combined score over every row. The
    // draw among a prefix's holders is that entry's own `temperature`.
    for temperature in ["0", "0.05"] {
        let beside_affinity = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"score":["least-load","prefix-affinity"],"pick":{{"best-with-temperature":{{"temperature":{temperature}}}}}}}}}}}"#
        ));
        assert!(beside_affinity.validate().is_ok(), "{temperature}");
    }
    assert_eq!(
        bad_field(&spec_with_pick(
            r#"{"best-with-temperature":{"temperature":-1}}"#
        )),
        "profiles.p.pick.best-with-temperature.temperature"
    );
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":{"best-with-temperature":{"heat":1}}}}}"#,
    );
    assert!(err.contains("unknown field `heat`"), "{err}");
    for name in [
        "best",
        "round-robin",
        "random",
        "power-of-two",
        "count-first",
        "power-of-two-count-first",
        "passthrough",
    ] {
        assert!(
            spec_with_pick(&format!("{name:?}")).validate().is_ok(),
            "{name}"
        );
    }
    // The manual picker leaves the placement to the binding's rule: no
    // scorer of its profile would ever run, so one is refused by name.
    match spec_with_pick(r#""manual""#).validate() {
        Err(SpecError::PickerRunsNoScorer { profile, picker }) => {
            assert_eq!((profile.as_str(), picker.as_str()), ("p", "manual"));
        }
        other => panic!("a scorer beside the manual picker validated as {other:?}"),
    }
    let alone = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"manual"}}}"#);
    assert!(alone.validate().is_ok());
}

/// The tempered picker runs wherever `best` runs: under each plan and as
/// a shadow. An engine under a temperature of zero
/// hands out the targets of the engine under `best`, seed for seed, over
/// a pool read whole and over one large enough to be decided by rank.
/// Above zero a seed draws the same targets each time it is asked, and
/// the rows that hold the fewest requests do not lead under every seed.
#[test]
fn the_tempered_picker_runs_where_best_runs_and_at_zero_decides_as_it_does() {
    use crate::engine::{Health, Scratch, WorkerId};
    let tempered = r#"{"best-with-temperature":{"temperature":0.5}}"#;
    let bound = |bindings: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"t":{{"score":["least-requests"],"pick":{tempered}}},"q":{{"pick":"random"}}}},"bindings":[{bindings}]}}"#
        ))
    };
    for binding in [
        r#"{"profile":"t"}"#,
        r#"{"profile":"q","shadow":"t"}"#,
        r#"{"plan":"pd-pair","profiles":{"prefill":"t","decode":"t"}}"#,
        r#"{"plan":"epd","profiles":{"encode":"t","prefill":"t","decode":"t"}}"#,
    ] {
        let built = bound(binding).validate_in(&StageRegistry::builtin(), &[]);
        assert!(built.is_ok(), "{binding}: {:?}", built.err());
    }

    let engine = |score: &str, pick: &str| -> Engine {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"score":[{score}],"pick":{pick}}}}}}}"#
        ))
        .validate()
        .expect("the document validates")
    };
    let row = |(position, in_flight): (u32, u32)| Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        in_flight,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    };
    let targets = |engine: &Engine, rows: &[Candidate], seed: u64| -> Vec<WorkerId> {
        let pool = PoolFacts {
            pool_size: rows.len() as u32,
            generation: 1,
            ..PoolFacts::default()
        };
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let cx = Constraints::default();
        let decision = engine.decide(&facts, &pool, rows, &cx, &mut Scratch::new());
        let pick = decision.pick().expect("a pick");
        pick.targets.as_slice().iter().map(|t| t.id).collect()
    };
    let zero = r#"{"best-with-temperature":{"temperature":0}}"#;
    for rows in [8u32, 24] {
        let rows: Vec<Candidate> = (0..rows).map(|at| row((at, (at * 7) % 5))).collect();
        for score in [
            r#""least-requests""#,
            r#""least-requests","fewest-sessions""#,
        ] {
            let (best, cold) = (engine(score, r#""best""#), engine(score, zero));
            let warm = engine(score, tempered);
            let mut leaders = BTreeSet::new();
            for seed in 0..64u64 {
                assert_eq!(
                    targets(&cold, &rows, seed),
                    targets(&best, &rows, seed),
                    "{} rows under {score}, seed {seed}",
                    rows.len()
                );
                let drawn = targets(&warm, &rows, seed);
                assert_eq!(drawn, targets(&warm, &rows, seed), "seed {seed} replays");
                assert_eq!(drawn.len(), 4, "seed {seed}");
                leaders.insert(rows[(drawn[0].0 - 100) as usize].in_flight);
            }
            assert!(
                leaders.len() > 1,
                "{score}: every seed led with {leaders:?}"
            );
        }
    }
}

/// The start a binding is built from by hand ([`Binding::of`]) is the
/// binding a document gets that states its model and its profile and
/// nothing else: the two are held equal here.
#[test]
fn a_binding_of_a_model_and_a_profile_alone_is_the_start_built_by_hand() {
    let built = spec_with_binding(r#"{"match":{"model":"m"},"profile":"p"}"#)
        .validate()
        .expect("the binding validates");
    let binding = built.binding("m", Phase::Single).expect("the binding");
    assert_eq!(
        format!("{binding:?}"),
        format!("{:?}", Binding::of("m".into(), 0))
    );
}

#[test]
fn the_binding_rules_are_checked_in_shape_then_by_the_build() {
    // A block names no number, and a null is no number. Switched on or
    // off, with a shed word or none, the binding validates, and so
    // does a binding with no block.
    for block in [
        r#"{"profile":"p"}"#,
        r#"{"profile":"p","overload":{}}"#,
        r#"{"profile":"p","overload":{"enabled":true,"shed_when_all_vetoed":true}}"#,
        r#"{"profile":"p","overload":{"waiting_requests":null,"token_usage":null}}"#,
        r#"{"profile":"p","overload":{"enabled":false,"shed_when_all_vetoed":true}}"#,
    ] {
        assert!(spec_with_binding(block).validate().is_ok(), "{block}");
    }

    let sessions = spec_with_binding(
        r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","ttl_s":600,"assignment":"min_load"}}"#,
    );
    let built = sessions
        .validate()
        .expect("the session table is in this build");
    assert!(built.needs().headers && !built.needs().active_sessions);
    assert!(built.needs().session_in_flight, "the default cap of two");
    assert_eq!(
        built.needs_for_phase(Phase::Single),
        built.needs(),
        "the rule's needs are the binding's phase needs"
    );
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","sessions":{"sticky_header":"x-other"}}"#)
            .validate()
            .err(),
        Some(SpecError::HeaderNotAllowed {
            path: "bindings[0].sessions.sticky_header".into(),
            name: "x-other".into()
        })
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","headers":["x-session-id"],"ttl_s":0}}"#
        )),
        "bindings[0].sessions.ttl_s"
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","headers":["x-request-id"]}}"#
        )),
        "bindings[0].sessions.sticky_header"
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","inflight_cap":0}}"#
        )),
        "bindings[0].sessions.inflight_cap"
    );
    // A sweep for ever under a finite idle time would never forget a key.
    assert_eq!(
        spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","ttl_s":600,"sweep_s":4294967295}}"#
        )
        .validate()
        .err(),
        Some(SpecError::BadSessions {
            index: 0,
            name: "sweep_s",
            reason: "finite while ttl_s is",
        })
    );
    // An idle time for ever keeps every key and sweeps nothing, whatever
    // the sweep says; a finite pair maps to the rule in microseconds.
    let rule = |sessions: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","sessions":{{"sticky_header":"x-session-id",{sessions}}}}}"#
        ))
        .validate()
        .expect("a sessions rule")
        .binding("m", Phase::Single)
        .and_then(|binding| binding.sessions)
        .map(|rule| (rule.ttl_micros, rule.sweep_micros))
    };
    assert_eq!(
        rule(r#""ttl_s":4294967295,"sweep_s":4294967295"#),
        Some((None, 0))
    );
    assert_eq!(rule(r#""ttl_s":4294967295,"sweep_s":60"#), Some((None, 0)));
    assert_eq!(
        rule(r#""ttl_s":600,"sweep_s":60"#),
        Some((Some(600_000_000), 60_000_000))
    );
    assert_eq!(
        not_in_build(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","issue_session_id":true}}"#
        )),
        (
            "bindings[0].sessions.issue_session_id".to_string(),
            "issuing a session id"
        )
    );
    // A rule names its key's header, or the binding names `routing_key`.
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","sessions":{"ttl_s":1}}"#)
            .validate()
            .err(),
        Some(SpecError::BadSessions {
            index: 0,
            name: "sticky_header",
            reason: "named while the binding names no routing_key",
        })
    );

    // The canary of a binding of one profile is decided: by a share, by a
    // header of the view, and by tenants under a host that states each
    // request's tenant. Every other canary is refused by its own path.
    let canary = r#""canary":{"profile":"q","percent":5}"#;
    let taken = spec_with_binding(&format!(r#"{{"profile":"p",{canary}}}"#));
    assert_eq!(taken.validate().err(), None);
    let tenants =
        spec_with_binding(r#"{"profile":"p","canary":{"profile":"q","tenants":["acme"]}}"#);
    assert_eq!(
        not_in_build(&tenants),
        (
            "bindings[0].canary.tenants".to_string(),
            "a canary by tenants"
        )
    );
    let stating = StageRegistry::builtin().stating_tenants();
    assert_eq!(tenants.validate_in(&stating, &[]).err(), None);
    // A tenant is named by an id, as a binding's `match.tenant` names it.
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","canary":{"profile":"q","tenants":["acme",""]}}"#)
            .validate_in(&stating, &[])
            .err(),
        Some(SpecError::BadField {
            path: "bindings[0].canary.tenants".into(),
            value: "\"\"".into(),
            reason: "a tenant id",
        })
    );
    // One profile under a pair's plan is refused as it was before a canary
    // named its sides: by the canary's path, as not in this build.
    let pair =
        format!(r#"{{"plan":"pd-pair","profiles":{{"prefill":"p","decode":"p"}},{canary}}}"#);
    assert_eq!(
        not_in_build(&spec_with_binding(&pair)),
        (
            "bindings[0].canary".to_string(),
            "a canary of one profile under a pair plan"
        )
    );
    // A binding names a shadow beside its canary: a third profile. The
    // canary's own profile decides live, so no shadow names it. A canary
    // of every request would leave the shadow none, and is refused at its
    // share.
    let mut both = spec_with_binding(&format!(r#"{{"profile":"p","shadow":"r",{canary}}}"#));
    let third = both.profiles["q"].clone();
    both.profiles.insert("r".into(), third);
    assert_eq!(both.validate().err(), None);
    let same = spec_with_binding(&format!(r#"{{"profile":"p","shadow":"q",{canary}}}"#));
    assert_eq!(
        same.validate().err(),
        Some(SpecError::BadField {
            path: "bindings[0].shadow".into(),
            value: "q".into(),
            reason: "a profile unused by live decisions",
        })
    );
    let mut every = both.clone();
    let share = every.bindings[0].canary.as_mut().expect("the canary");
    share.percent = Some(100);
    assert_eq!(
        every.validate().err(),
        Some(SpecError::BadField {
            path: "bindings[0].canary.percent".into(),
            value: "100".into(),
            reason: "under 100 beside a shadow: the canary would decide every request and the shadow none",
        })
    );
    let alone = r#"{"profile":"p","canary":{"profile":"q","percent":100}}"#;
    assert_eq!(spec_with_binding(alone).validate().err(), None);
    assert_eq!(
        spec_with_binding(
            r#"{"profile":"p","canary":{"profile":"q","percent":5,"tenants":["acme"]}}"#
        )
        .validate()
        .err(),
        Some(SpecError::CanaryForm {
            path: "bindings[0].canary".into(),
            count: 2
        })
    );
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","canary":{"profile":"q"}}"#)
            .validate()
            .err(),
        Some(SpecError::CanaryForm {
            path: "bindings[0].canary".into(),
            count: 0
        })
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","canary":{"profile":"q","percent":101}}"#
        )),
        "bindings[0].canary.percent"
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","canary":{"profile":"q","percent":0}}"#
        )),
        "bindings[0].canary.percent"
    );
    // A canary by a header names a header of the view's list.
    let header = |name: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","canary":{{"profile":"q","header":{{"name":"{name}","values":["beta"]}}}}}}"#
        ))
    };
    assert_eq!(header("x-session-id").validate().err(), None);
    assert_eq!(
        header("x-unlisted").validate().err(),
        Some(SpecError::HeaderNotAllowed {
            path: "bindings[0].canary.header.name".into(),
            name: "x-unlisted".into(),
        })
    );

    // A binding's `override` has a case of its own
    // ([`override_allowed_runs_under_the_single_plan_of_a_host_in_process`]).
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","admission":{"enabled":true}}"#)
            .validate()
            .err(),
        Some(SpecError::Reserved {
            path: "bindings[0].admission.enabled".into(),
            reason:
                "the block is reserved and stays off: name an admission of `admissions` instead"
        })
    );
    assert!(
        spec_with_binding(r#"{"profile":"p","admission":{"enabled":false}}"#)
            .validate()
            .is_ok()
    );
}

/// A canary names its profiles as its binding names its own: one `profile`
/// or `profiles.single` under the `single` plan, and `profiles` by side
/// under `pd-pair` and `epd`, where a side left out keeps the binding's
/// profile. Under `epd` the encode side is one of them. A
/// form the plan does not take is refused in the sentence the binding's own
/// profiles get for it, behind the canary's path. What is not in a build
/// keeps "is not in this build": a catalog that does not
/// say a later decode is handed its pair's first decision (the stock table
/// among them), and a side's profile the engine cannot run in its live
/// profile's place, by that side's path.
///
/// A canary that names no `profiles` keeps the kind of each refusal it
/// read before the key stood: an unknown name where it names none, and
/// "is not in this build" for one profile under a plan of several sides.
#[test]
fn a_canary_names_its_profiles_as_its_binding_does() {
    let single =
        |canary: &str| spec_with_binding(&format!(r#"{{"profile":"p","canary":{canary}}}"#));
    let pair = |canary: &str| {
        let sides = r#""plan":"pd-pair","profiles":{"prefill":"p","decode":"p"}"#;
        spec_with_binding(&format!(r#"{{{sides},"canary":{canary}}}"#))
    };
    let said = |spec: &PolicySpec| {
        let refused = spec.validate().expect_err("a form the plan does not take");
        assert!(
            matches!(refused, SpecError::CanaryProfiles { .. }),
            "{refused:?}"
        );
        (refused.to_string(), refused.field_path())
    };
    let at = |field: &str| format!("bindings[0].canary{field}");
    // Under `single`: one name, written one way.
    let taken = single(r#"{"profiles":{"single":"q"},"percent":5}"#);
    assert_eq!(taken.validate().err(), None);
    let twice = single(r#"{"profile":"q","profiles":{"single":"q"},"percent":5}"#);
    let sentence = "bindings[0].canary: names its profile twice, as profile and under profiles";
    assert_eq!(said(&twice), (sentence.to_owned(), at(".profile")));
    // No name at all reads as the empty name did before the key stood.
    let unnamed = |spec: PolicySpec| {
        let (path, name) = (at(".profile"), String::new());
        let unknown = SpecError::UnknownProfileAt { path, name };
        assert_eq!(spec.validate().err(), Some(unknown));
    };
    unnamed(single(r#"{"percent":5}"#));
    unnamed(single(r#"{"profile":"","percent":5}"#));
    let sided = single(r#"{"profiles":{"prefill":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: the single plan has no "prefill" side"#;
    assert_eq!(said(&sided), (sentence.to_owned(), at(".profiles.prefill")));
    // Under `pd-pair`: by side, either side or both, over a catalog that
    // says a later decode is handed its pair's first decision. The stock
    // table does not say it, and refuses each by the canary's path.
    let says = StageRegistry::builtin().following_first_decisions();
    for sides in [
        r#"{"prefill":"q"}"#,
        r#"{"decode":"q"}"#,
        r#"{"prefill":"q","decode":"q"}"#,
    ] {
        let taken = pair(&format!(r#"{{"profiles":{sides},"percent":5}}"#));
        assert_eq!(taken.validate_in(&says, &[]).err(), None, "{sides}");
        let lacks = "a canary under the pd-pair plan";
        assert_eq!(not_in_build(&taken), (at(""), lacks), "{sides}");
    }
    // One profile under the plan keeps the kind of its refusal. Beside
    // `profiles` it is a form of the key, refused in the binding's sentence.
    let alone = r#"{"profile":"q","percent":5}"#;
    assert_eq!(
        not_in_build(&pair(alone)),
        (at(""), "a canary of one profile under a pair plan")
    );
    // Its name is checked first, as before.
    let stray = pair(r#"{"profile":"nope","percent":5}"#).validate().err();
    let (path, name) = (at(".profile"), "nope".to_owned());
    assert_eq!(stray, Some(SpecError::UnknownProfileAt { path, name }));
    let both = pair(r#"{"profile":"q","profiles":{"decode":"q"},"percent":5}"#);
    let sentence =
        "bindings[0].canary: the pd-pair plan takes its profiles per side, not one profile";
    assert_eq!(said(&both), (sentence.to_owned(), at(".profile")));
    let unknown = pair(r#"{"profiles":{"left":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: profiles names an unknown side "left""#;
    assert_eq!(said(&unknown), (sentence.to_owned(), at(".profiles.left")));
    let other = pair(r#"{"profiles":{"encode":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: the pd-pair plan has no "encode" side"#;
    assert_eq!(said(&other), (sentence.to_owned(), at(".profiles.encode")));
    unnamed(pair(r#"{"percent":5}"#));
    // A side's profile is found by its own path.
    let lost = pair(r#"{"profiles":{"decode":"nope"},"percent":5}"#);
    assert_eq!(
        lost.validate().err(),
        Some(SpecError::UnknownProfileAt {
            path: at(".profiles.decode"),
            name: "nope".into(),
        })
    );
    // Under `epd` the canary names its pair's two sides and its encode
    // side: any one of the three or several, over the same catalog. The
    // stock table refuses each by the canary's path.
    let sides = r#""plan":"epd","profiles":{"encode":"p","prefill":"p","decode":"p"}"#;
    let epd = |canary: &str| spec_with_binding(&format!(r#"{{{sides},"canary":{canary}}}"#));
    let lacks = "a canary under the epd plan";
    for sides in [
        r#"{"prefill":"q"}"#,
        r#"{"decode":"q"}"#,
        r#"{"prefill":"q","decode":"q"}"#,
        r#"{"encode":"q"}"#,
        r#"{"encode":"q","decode":"q"}"#,
    ] {
        let taken = epd(&format!(r#"{{"profiles":{sides},"percent":5}}"#));
        assert_eq!(taken.validate_in(&says, &[]).err(), None, "{sides}");
        assert_eq!(not_in_build(&taken), (at(""), lacks), "{sides}");
    }
    // The encode side's profile is found by its own path, as each side's
    // is. A name is looked up ahead of what a build lacks, so the stock
    // table answers the same.
    let lost = epd(r#"{"profiles":{"encode":"nope"},"percent":5}"#);
    let unknown = || SpecError::UnknownProfileAt {
        path: at(".profiles.encode"),
        name: "nope".into(),
    };
    assert_eq!(lost.validate_in(&says, &[]).err(), Some(unknown()));
    assert_eq!(lost.validate().err(), Some(unknown()));
    // No rule places an item. So a picker that leaves the placement to the
    // sessions rule is refused on the canary's encode side, by that side's
    // path, as on the binding's own.
    let mut ruled = epd(r#"{"profiles":{"encode":"sticky"},"percent":5}"#);
    let mut sticky = ruled.profiles["q"].clone();
    sticky.pick = "manual".into();
    ruled.profiles.insert("sticky".into(), sticky);
    let (path, what) = (
        at(".profiles.encode"),
        "a picker that places by the sessions rule on the encode side",
    );
    let refused = ruled.validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    // A canary by tenants under `epd` is taken as a pair's is, over a
    // catalog that states a request's tenant: an encode request states its
    // caller as a pair does. Over a catalog that states none, the list is
    // refused by its own path, as under every plan.
    let listed = r#"{"profiles":{"decode":"q"},"tenants":["acme"]}"#;
    let (path, what) = (at(".tenants"), "a canary by tenants");
    let refused = epd(listed).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    let stated = StageRegistry::builtin().following_first_decisions();
    let stated = stated.stating_tenants();
    assert_eq!(epd(listed).validate_in(&stated, &[]).err(), None);
    assert_eq!(pair(listed).validate_in(&stated, &[]).err(), None);
    // The list is a lack the check notes: a fault of the document's shape
    // answers ahead of it, as ahead of every `epd` canary before.
    let stray = r#"{"profiles":{"decode":"nope"},"tenants":["acme"]}"#;
    let (path, name) = (at(".profiles.decode"), "nope".to_owned());
    let refused = epd(stray).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::UnknownProfileAt { path, name }));
    // Not in this build under any catalog: one profile under a pair's
    // plan, also where the catalog says the word.
    assert_eq!(
        not_in_build(&epd(alone)),
        (at(""), "a canary of one profile under a pair plan")
    );
    let (path, what) = (at(""), "a canary of one profile under a pair plan");
    let refused = pair(alone).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    // The stock table takes a canary of one profile on a `single` binding.
    let share = single(r#"{"profile":"q","percent":5}"#);
    assert_eq!(share.validate().err(), None);
    // A side's profile that reads another column than its live side's pool
    // carries is refused by that side's path.
    let mut apart = pair(r#"{"profiles":{"decode":"c"},"percent":5}"#);
    let preset = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let reads_rows = preset.profiles.into_values().next();
    apart
        .profiles
        .insert("c".into(), reads_rows.expect("the preset's profile"));
    let (path, what) = (
        at(".profiles.decode"),
        "a canary profile that reads affinity rows of its own",
    );
    let refused = apart.validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
}

/// A binding's `routing_key` block names one to eight sources, each a
/// header outside the credential names or the request's own id, each
/// once, with a byte cap inside the schema's. Beside it a sessions rule
/// names no header of its own.
#[test]
fn a_routing_key_block_is_checked_in_shape() {
    let block = |block: &str| {
        spec_with_binding(&format!(r#"{{"profile":"p","routing_key":{block}}}"#)).validate()
    };
    // Every form of a source, `cookie` among the headers: no value of
    // these enters a view, so none is held to `view.headers`.
    assert!(block(
        r#"{"sources":[{"header":"x-smg-routing-key"},{"rid":true},{"header":"x-forwarded-for","max_bytes":8192},{"header":"cookie"}],"strip_lineage":true}"#
    )
    .is_ok());
    // A header named `rid` and the request's own id are two sources.
    assert!(block(r#"{"sources":[{"header":"rid"},{"rid":true}]}"#).is_ok());
    let refused = |text: &str| block(text).expect_err(text).to_string();
    let nine: Vec<String> = (0..9).map(|i| format!(r#"{{"header":"x-{i}"}}"#)).collect();
    let nine = format!(r#"{{"sources":[{}]}}"#, nine.join(","));
    // Client sources are counted apart: four stand beside eight.
    let beside_eight = |clients: usize| {
        let listed: Vec<String> = (0..8)
            .map(|i| format!(r#"{{"header":"x-{i}"}}"#))
            .chain((0..clients).map(|i| format!(r#"{{"header":"x-c{i}","client":true}}"#)))
            .collect();
        format!(r#"{{"sources":[{}]}}"#, listed.join(","))
    };
    assert!(block(&beside_eight(4)).is_ok());
    let five = beside_eight(5);
    for (text, message) in [
        (
            r#"{"sources":[]}"#,
            "bindings[0].routing_key.sources = 0 entries is not a list of one to eight sources",
        ),
        (
            nine.as_str(),
            "bindings[0].routing_key.sources = 9 entries is not a list of one to eight sources",
        ),
        (
            five.as_str(),
            "bindings[0].routing_key.sources = 5 client entries is not a list of four client sources at most",
        ),
        (
            r#"{"sources":[{}]}"#,
            "bindings[0].routing_key.sources[0] = neither is not one of header and rid",
        ),
        (
            r#"{"sources":[{"header":"x-a","rid":true}]}"#,
            "bindings[0].routing_key.sources[0] = both is not one of header and rid",
        ),
        (
            r#"{"sources":[{"header":"X-A"}]}"#,
            "bindings[0].routing_key.sources[0].header = X-A is not a lowercase header name",
        ),
        (
            r#"{"sources":[{"header":"authorization"}]}"#,
            "bindings[0].routing_key.sources[0].header: header \"authorization\" is on the deny-list",
        ),
        (
            r#"{"sources":[{"header":"x-a"},{"header":"x-a"}]}"#,
            "bindings[0].routing_key.sources[1]: \"x-a\" appears twice",
        ),
        (
            r#"{"sources":[{"rid":true},{"rid":true}]}"#,
            "bindings[0].routing_key.sources[1]: \"rid\" appears twice",
        ),
        (
            r#"{"sources":[{"rid":true,"max_bytes":0}]}"#,
            "bindings[0].routing_key.sources[0].max_bytes = 0 is not between 1 and 8192",
        ),
        (
            r#"{"sources":[{"rid":true,"max_bytes":8193}]}"#,
            "bindings[0].routing_key.sources[0].max_bytes = 8193 is not between 1 and 8192",
        ),
    ] {
        assert_eq!(refused(text), message);
    }
    // A host's own denied name, its tenant header, is refused as a
    // credential is.
    let tenant = spec_with_binding(
        r#"{"profile":"p","routing_key":{"sources":[{"header":"x-tenant-id"}]}}"#,
    );
    assert!(tenant.validate().is_ok());
    assert_eq!(
        tenant.validate_with(&["x-tenant-id"]).err(),
        Some(SpecError::DeniedHeader {
            path: "bindings[0].routing_key.sources[0].header".to_string(),
            name: "x-tenant-id".to_string(),
        })
    );
    // A client source is a header read whole.
    let client = |source: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","routing_key":{{"sources":[{source}]}}}}"#
        ))
        .validate()
        .err()
    };
    assert_eq!(
        client(r#"{"header":"x-a"},{"header":"cookie","client":true}"#),
        None
    );
    // Client sources alone are no block: a sessions rule beside the
    // block would have no source of a session's key.
    assert_eq!(
        client(r#"{"header":"cookie","client":true}"#).map(|refused| refused.to_string()),
        Some(
            "bindings[0].routing_key.sources = client entries alone is not a list of one to eight sources"
                .to_string()
        )
    );
    // A header is named once each way.
    assert_eq!(
        client(r#"{"header":"x-forwarded-for"},{"header":"x-forwarded-for","client":true}"#),
        None
    );
    assert!(matches!(
        client(r#"{"header":"cookie","client":true},{"header":"cookie","client":true}"#),
        Some(SpecError::Duplicate { .. })
    ));
    for refused in [
        r#"{"rid":true,"client":true}"#,
        r#"{"header":"cookie","max_bytes":64,"client":true}"#,
    ] {
        assert!(
            matches!(
                client(refused),
                Some(SpecError::BadField { path, .. }) if path.ends_with("sources[0].client")
            ),
            "{refused}"
        );
    }
    // A target source stands beside the eight and the four. It hands
    // no key, so it is no block alone, nor with client sources only: a
    // sessions rule beside the block would have no source of a
    // session's key.
    let with_target =
        |block: String| block.replace("]}", r#",{"header":"x-target","target":true}]}"#);
    assert!(block(&with_target(beside_eight(4))).is_ok());
    for alone in [
        r#"{"header":"x-target","target":true}"#,
        r#"{"header":"cookie","client":true},{"header":"x-target","target":true}"#,
    ] {
        assert_eq!(
            client(alone).map(|refused| refused.to_string()),
            Some(
                "bindings[0].routing_key.sources = a target entry and no source of a key is not a list of one to eight sources"
                    .to_string()
            ),
            "{alone}"
        );
    }
    // A header is named once as the target's too, and a block names
    // one target.
    assert_eq!(
        client(r#"{"header":"x-a"},{"header":"x-a","target":true}"#),
        None
    );
    assert_eq!(
        client(r#"{"header":"x-a","target":true},{"header":"x-b","target":true}"#)
            .map(|refused| refused.to_string()),
        Some(
            "bindings[0].routing_key.sources = 2 target entries is not a list of one target source at most"
                .to_string()
        )
    );
    // A target source is a header alone.
    for refused in [
        r#"{"rid":true,"target":true}"#,
        r#"{"header":"x-target","max_bytes":64,"target":true}"#,
        r#"{"header":"x-target","client":true,"target":true}"#,
    ] {
        assert!(
            matches!(
                client(refused),
                Some(SpecError::BadField { path, .. }) if path.ends_with("sources[0].target")
            ),
            "{refused}"
        );
    }
    // One spelling or the other beside a sessions rule.
    let beside = |sessions: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","routing_key":{{"sources":[{{"rid":true}}]}},"sessions":{sessions}}}"#
        ))
        .validate()
        .err()
    };
    assert_eq!(beside(r#"{"ttl_s":600}"#), None);
    for (sessions, name) in [
        (r#"{"sticky_header":"x-session-id"}"#, "sticky_header"),
        (r#"{"headers":["x-session-id"]}"#, "headers"),
    ] {
        assert_eq!(
            beside(sessions),
            Some(SpecError::BadSessions {
                index: 0,
                name,
                reason: "left out while the binding names routing_key",
            })
        );
    }
}

#[test]
fn the_matchers_are_checked_in_shape_and_refused_as_not_in_this_build() {
    let matching = |m: &str| spec_with_binding(&format!(r#"{{"match":{m},"profile":"p"}}"#));
    assert_eq!(
        bad_field(&matching(r#"{"tenant":""}"#)),
        "bindings[0].match.tenant"
    );
    assert_eq!(
        not_in_build(&matching(r#"{"tenant":"acme"}"#)),
        ("bindings[0].match.tenant".to_string(), "the tenant matcher")
    );
    assert_eq!(
        bad_field(&matching(r#"{"priority":{}}"#)),
        "bindings[0].match.priority"
    );
    assert_eq!(
        bad_field(&matching(r#"{"priority":{"min":5,"max":1}}"#)),
        "bindings[0].match.priority.min"
    );
    assert_eq!(
        not_in_build(&matching(r#"{"priority":{"max":-1}}"#)).1,
        "the priority matcher"
    );
    // A header is honoured: its name is checked in shape and each of its
    // values is named once, and a binding that states it validates, with
    // values and with none.
    assert_eq!(
        bad_field(&matching(r#"{"header":{"name":"X-Session-Id"}}"#)),
        "bindings[0].match.header.name"
    );
    assert_eq!(
        matching(r#"{"header":{"name":"x-session-id","values":["a","b","a"]}}"#)
            .validate()
            .err(),
        Some(SpecError::Duplicate {
            path: "bindings[0].match.header.values".into(),
            name: "a".into()
        })
    );
    for honoured in [
        r#"{"header":{"name":"x-session-id"}}"#,
        r#"{"header":{"name":"x-session-id","values":["a","b"]}}"#,
    ] {
        assert!(matching(honoured).validate().is_ok(), "{honoured}");
    }
    assert_eq!(
        matching(r#"{"header":{"name":"x-other","values":["a"]}}"#)
            .validate()
            .err(),
        Some(SpecError::HeaderNotAllowed {
            path: "bindings[0].match.header.name".into(),
            name: "x-other".into()
        })
    );
    // The prompt's size is honoured: its bounds are checked in shape, and
    // a binding that states them validates.
    assert_eq!(
        bad_field(&matching(r#"{"prompt_tokens":{}}"#)),
        "bindings[0].match.prompt_tokens"
    );
    assert_eq!(
        bad_field(&matching(r#"{"prompt_tokens":{"min":2,"max":1}}"#)),
        "bindings[0].match.prompt_tokens.min"
    );
    for bounds in [r#"{"min":1024}"#, r#"{"max":8}"#, r#"{"min":8,"max":8}"#] {
        let sized = matching(&format!(r#"{{"prompt_tokens":{bounds}}}"#));
        assert!(sized.validate().is_ok(), "{bounds}");
    }
    assert_eq!(
        matching(r#"{"labels":["large","large"]}"#).validate().err(),
        Some(SpecError::Duplicate {
            path: "bindings[0].match.labels".into(),
            name: "large".into()
        })
    );
    assert_eq!(
        not_in_build(&matching(r#"{"labels":["large"]}"#)).1,
        "the label matcher"
    );
}

/// A binding matches by a tenant, or by a priority band, under a host that
/// states that fact of each request, which its catalog says. Over any
/// other catalog the field is refused by its own name, as it was before
/// the engine could ask it: the stock catalog, the one the stock
/// controller validates in, and one that says the other word alone. A
/// field's shape is checked over each.
#[test]
fn a_tenant_and_a_priority_band_are_matched_under_a_host_that_states_them() {
    type Says = fn(StageRegistry) -> StageRegistry;
    let tenants: Says = StageRegistry::stating_tenants;
    let priorities: Says = StageRegistry::stating_priorities;
    for (matcher, path, what, says, other) in [
        (
            r#"{"tenant":"acme"}"#,
            "bindings[0].match.tenant",
            "the tenant matcher",
            tenants,
            priorities,
        ),
        (
            r#"{"priority":{"min":3,"max":3}}"#,
            "bindings[0].match.priority",
            "the priority matcher",
            priorities,
            tenants,
        ),
    ] {
        let document = spec_with_binding(&format!(r#"{{"match":{matcher},"profile":"p"}}"#));
        let refused = Some(SpecError::NotInBuild {
            path: path.to_owned(),
            what,
        });
        for unsaid in [StageRegistry::builtin(), other(StageRegistry::builtin())] {
            assert_eq!(document.validate_in(&unsaid, &[]).err(), refused, "{path}");
        }
        let said = says(StageRegistry::builtin());
        assert!(document.validate_in(&said, &[]).is_ok(), "{path}");
    }
    // A host that states both takes a binding that states both, and a
    // shape error stands over it as over any catalog.
    let both = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
    let stating = |m: &str| {
        let binding = format!(r#"{{"match":{m},"profile":"p"}}"#);
        spec_with_binding(&binding).validate_in(&both, &[])
    };
    assert!(stating(r#"{"tenant":"acme","priority":{"max":-1}}"#).is_ok());
    for (matcher, path) in [
        (r#"{"tenant":""}"#, "bindings[0].match.tenant"),
        (r#"{"priority":{}}"#, "bindings[0].match.priority"),
    ] {
        match stating(matcher).err() {
            Some(SpecError::BadField { path: at, .. }) => assert_eq!(at, path),
            other => panic!("{matcher} validated as {other:?}"),
        }
    }
}

/// A catalog's judge is the validator's first question
/// ([`StageRegistry::judged_by`]). Its refusal is answered in its own
/// words, ahead of every check of the document's content: of a document
/// the validator takes over the same table with no judge, and of that
/// document under a version this build does not read. A document the
/// judge takes is the validator's, to take or to refuse in its own words.
/// The stock table judges nothing, and a later judge replaces the one
/// before.
#[test]
fn a_hosts_judge_is_asked_ahead_of_every_check_of_the_content() {
    fn refusal() -> SpecError {
        SpecError::BadField {
            path: "bindings[0].match.tenant".to_owned(),
            value: "acme".to_owned(),
            reason: "a tenant any request of this host has",
        }
    }
    // A host that refuses every document that matches by a tenant.
    let by_tenant = |document: &PolicySpec| {
        let mut matchers = document.bindings.iter().map(|binding| &binding.matcher);
        if matchers.any(|matcher| matcher.tenant.is_some()) {
            return Err(refusal());
        }
        Ok(())
    };
    let stating = || StageRegistry::builtin().stating_tenants();
    let unread = |document: &PolicySpec| {
        let mut unread = document.clone();
        unread.api_version = "smg.policy/v0".to_owned();
        unread
    };
    let version = Some(SpecError::ApiVersion("smg.policy/v0".to_owned()));
    let named = spec_with_binding(r#"{"match":{"tenant":"acme"},"profile":"p"}"#);
    let plain = spec_with_binding(r#"{"match":{"model":"m"},"profile":"p"}"#);

    let judged = stating().judged_by(by_tenant);
    assert!(named.validate_in(&stating(), &[]).is_ok());
    assert_eq!(named.validate_in(&judged, &[]).err(), Some(refusal()));
    assert_eq!(
        unread(&named).validate_in(&judged, &[]).err(),
        Some(refusal())
    );
    assert!(plain.validate_in(&judged, &[]).is_ok());
    assert_eq!(unread(&plain).validate_in(&judged, &[]).err(), version);
    // No judge, and a judge handed behind another.
    assert_eq!(unread(&named).validate_in(&stating(), &[]).err(), version);
    let replaced = judged.judged_by(|_| Ok(()));
    assert!(named.validate_in(&replaced, &[]).is_ok());
}

/// A judge handed beside another ([`StageRegistry::judged_also_by`]) keeps
/// the one the catalog holds. That one is asked first and the new one
/// behind it: a document both would refuse is refused in the first one's
/// words, and one the first takes still meets the second. Over a catalog
/// that holds no judge the new one alone is asked.
#[test]
fn a_judge_handed_beside_another_is_asked_behind_it() {
    fn refusal(reason: &'static str) -> SpecError {
        SpecError::BadField {
            path: "generation".to_owned(),
            value: "refused".to_owned(),
            reason,
        }
    }
    // A judge that refuses the documents numbered `numbers`, for `reason`.
    fn refusing(
        numbers: [u64; 2],
        reason: &'static str,
    ) -> impl Fn(&PolicySpec) -> Result<(), SpecError> + Send + Sync + 'static {
        move |document| {
            if numbers.contains(&document.generation) {
                return Err(refusal(reason));
            }
            Ok(())
        }
    }
    let answered = |catalog: &StageRegistry, generation: u64| {
        let mut document = spec_with_binding(r#"{"match":{"model":"m"},"profile":"p"}"#);
        document.generation = generation;
        document.validate_in(catalog, &[]).err()
    };
    let (earlier, later) = ("the earlier judge's", "the later judge's");

    let both = StageRegistry::builtin()
        .judged_by(refusing([1, 2], earlier))
        .judged_also_by(refusing([2, 3], later));
    assert_eq!(answered(&both, 1), Some(refusal(earlier)));
    assert_eq!(answered(&both, 2), Some(refusal(earlier)));
    assert_eq!(answered(&both, 3), Some(refusal(later)));
    assert_eq!(answered(&both, 4), None);

    let alone = StageRegistry::builtin().judged_also_by(refusing([2, 3], later));
    assert_eq!(answered(&alone, 1), None);
    assert_eq!(answered(&alone, 3), Some(refusal(later)));
}

/// A binding's overload block names no number. Either one is refused by
/// its path, with the block switched on, switched off or left as it
/// stands, at the crate's own number too, and the refusal says where a
/// threshold is stated and states the number as it was written. A block
/// that names both is refused by the count, switched off too.
#[test]
fn a_number_in_a_bindings_overload_block_is_refused_by_its_path() {
    const STATED: &str =
        "left out: a worker's registration states this threshold, or its program's default does";
    let refused = |block: &str| {
        let binding = format!(r#"{{"profile":"p","overload":{block}}}"#);
        match spec_with_binding(&binding).validate().err() {
            Some(SpecError::BadField {
                path,
                value,
                reason,
            }) => (path, value, reason),
            other => panic!("{block} validated as {other:?}"),
        }
    };
    for (block, field, value) in [
        (r#"{"waiting_requests":8}"#, "waiting_requests", "8"),
        (r#"{"waiting_requests":0}"#, "waiting_requests", "0"),
        (r#"{"waiting_requests":300}"#, "waiting_requests", "300"),
        (
            r#"{"enabled":true,"waiting_requests":32}"#,
            "waiting_requests",
            "32",
        ),
        (
            r#"{"enabled":false,"waiting_requests":3}"#,
            "waiting_requests",
            "3",
        ),
        (r#"{"token_usage":0.8}"#, "token_usage", "0.8"),
        (r#"{"token_usage":1.5}"#, "token_usage", "1.5"),
        (r#"{"token_usage":0}"#, "token_usage", "0"),
        (r#"{"token_usage":-0.5}"#, "token_usage", "-0.5"),
        (
            r#"{"enabled":true,"token_usage":0.9}"#,
            "token_usage",
            "0.9",
        ),
        (
            r#"{"enabled":false,"token_usage":0.5}"#,
            "token_usage",
            "0.5",
        ),
        (
            r#"{"waiting_requests":32,"token_usage":0.9,"shed_when_all_vetoed":true}"#,
            "waiting_requests",
            "32",
        ),
        (
            r#"{"enabled":false,"waiting_requests":32,"token_usage":0.9}"#,
            "waiting_requests",
            "32",
        ),
    ] {
        assert_eq!(
            refused(block),
            (
                format!("bindings[0].overload.{field}"),
                value.to_owned(),
                STATED
            ),
            "{block}"
        );
    }
    // The refusal as a document's writer reads it.
    let named = spec_with_binding(r#"{"profile":"p","overload":{"token_usage":0.9}}"#);
    assert_eq!(
        named.validate().err().map(|refusal| refusal.to_string()),
        Some(format!(
            "bindings[0].overload.token_usage = 0.9 is not {STATED}"
        ))
    );
}

#[test]
fn a_shape_error_outranks_what_the_build_lacks() {
    let spec = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["kv-pressure"],"pick":"best"}},"bindings":[{"profile":"p","overload":{"token_usage":2}}]}"#,
    );
    assert_eq!(bad_field(&spec), "bindings[0].overload.token_usage");
}

#[test]
fn the_plans_section_says_when_a_pairs_decode_is_picked() {
    let document = |plans: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1"{plans},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        ))
    };
    let applied =
        |spec: &PolicySpec| AppliedSpec::validate(spec).map(|applied| applied.decode_pick());
    // A document that names no rule, and one that names the other rule
    // of the plan alone, pick the decode with the prefill.
    for plans in ["", r#","plans":{"pd-pair":{"pairing":"strict"}}"#] {
        let spec = document(plans);
        assert_eq!(
            spec.plans.pd_pair.decode,
            DecodePick::WithPrefill,
            "{plans}"
        );
        assert_eq!(
            applied(&spec).ok(),
            Some(DecodePick::WithPrefill),
            "{plans}"
        );
    }
    let spec = document(r#","plans":{"pd-pair":{"decode":"with-prefill"}}"#);
    assert_eq!(applied(&spec).ok(), Some(DecodePick::WithPrefill));
    let spec = document(r#","plans":{"pd-pair":{"decode":"after-prefill"}}"#);
    assert_eq!(spec.plans.pd_pair.decode, DecodePick::AfterPrefill);
    assert_eq!(spec.plans.pd_pair.pairing, Pairing::default());
    assert_eq!(applied(&spec).ok(), Some(DecodePick::AfterPrefill));
    // The document written back names the rule, and reads back the same.
    let written = serde_json::to_string(&spec).expect("the document writes");
    assert!(written.contains(r#""decode":"after-prefill""#), "{written}");
    assert_eq!(doc(&written), spec);
    // A start with no document picks with the prefill.
    assert_eq!(
        AppliedSpec::unbound().decode_pick(),
        DecodePick::WithPrefill
    );
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","plans":{"pd-pair":{"decode":"later"}},"profiles":{"p":{"pick":"best"}}}"#,
    );
    assert!(err.contains("unknown variant `later`"), "{err}");
}

#[test]
fn the_plans_section_carries_the_pairing_mode() {
    let spec = doc(
        r#"{"apiVersion":"smg.policy/v1","plans":{"pd-pair":{"pairing":"strict"}},"profiles":{"p":{"pick":"best"}}}"#,
    );
    assert_eq!(spec.plans.pd_pair.pairing, Pairing::Strict);
    assert!(spec.validate().is_ok());
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","plans":{"epd":{}},"profiles":{"p":{"pick":"best"}}}"#,
    );
    assert!(err.contains("unknown field `epd`"), "{err}");
}

#[test]
fn a_document_with_every_section_round_trips_and_writes_the_stage_forms() {
    let text = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 7,
          "view": { "headers": ["x-session-id", "x-tenant-tier"], "block_size": 16, "boundaries": [256, 1024], "max_block_hashes": 128 },
          "index": { "*": { "kind": "hash", "ttl_s": 180, "max_size": 67108864, "sweep_s": 120 } },
          "profiles": {
            "cache_aware": {
              "filter": ["healthy", "not-overloaded", "not-tried"],
              "score": [
                { "prefix-affinity": { "weight": 0.7, "threshold": 0.3, "decay": 0.9, "source": "merged", "accounting_ttl_ms": 200, "spill": { "abs": 64, "rel": 1.5, "prefix_margin_tokens": 0, "uncached_credit": true } } },
                { "kv-pressure": { "spread": 0.3, "ceiling": 0.9 } },
                { "least-load": { "weight": 0.3, "kv_pressure_weight": 0.15 } },
                { "warmup-slice": { "secs": 60, "share": 0.25, "blocks": 1024, "thin_ratio": 0.5, "divert_every": 8 } },
                { "bucket": { "abs_threshold": 64, "rel_threshold": 1.5, "adjust_interval_s": 5 } },
                { "consistent-hash": { "prefix_tokens": 256, "bounded_load": { "factor": 1.25, "abs_margin": 10 } } },
                { "resident-work": { "request_tokens": 512 } },
                "least-requests",
                "session-affinity"
              ],
              "pick": { "best-with-temperature": { "temperature": 0.05 } }
            },
            "least_load": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "spare": { "pick": "random" }
          },
          "plans": { "pd-pair": { "pairing": "lenient" } },
          "bindings": [
            { "match": { "model": "pd/*", "phase": ["prefill", "decode"], "tenant": "acme", "priority": { "max": -1 }, "header": { "name": "x-tenant-tier", "values": ["gold"] }, "prompt_tokens": { "min": 1, "max": 4096 }, "labels": ["large"] },
              "plan": "pd-pair", "profiles": { "prefill": "least_load", "decode": "least_load" } },
            { "match": { "model": "*" }, "profile": "cache_aware", "shadow": "spare",
              "canary": { "profile": "least_load", "percent": 5 }, "override": "allowed",
              "overload": { "enabled": true, "shed_when_all_vetoed": false },
              "sessions": { "sticky_header": "x-session-id", "headers": ["x-session-id"], "ttl_s": 600, "sweep_s": 120, "assignment": "delegate", "inflight_cap": 2, "issue_session_id": false },
              "admission": { "enabled": false } }
          ]
        }"#;
    let spec = doc(text);
    let written = serde_json::to_string(&spec).expect("serializes");
    assert_eq!(doc(&written), spec);
    assert!(
        written.contains(r#"{"prefix-affinity":{"weight":0.7"#),
        "{written}"
    );
    assert!(
        written.contains(r#""least-requests","session-affinity"]"#),
        "{written}"
    );
    assert!(written.contains(r#""pick":{"best-with-temperature":{"temperature":0.05}}"#));
    assert!(written.contains(r#""override":"allowed""#));
    // The shape is whole; this build lacks the stages, in document order.
    // The uncached credit beside the hash index is none of them, and
    // neither is the document's one profile that reads a hash ring by a
    // prompt's heads: the first is the tenant its pair's binding matches
    // by, under a host that states none.
    assert_eq!(
        not_in_build(&spec),
        ("bindings[0].match.tenant".to_string(), "the tenant matcher")
    );
    let yaml = serde_yaml::to_string(&spec).expect("yaml");
    let from_yaml: PolicySpec = serde_yaml::from_str(&yaml).expect("yaml round trip");
    assert_eq!(from_yaml, spec);
}

/// A filter entry is written as it was read: a bare name as the string
/// it always was, a name with parameters as its one-key map, the keys
/// of every map in order. The order a file wrote the keys in is in no
/// digest.
#[test]
fn a_filter_entry_round_trips_a_bare_name_as_a_string_and_a_map_as_a_map() {
    let document = |entry: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"filter":["healthy",{entry},"not-tried"],"pick":"random"}}}}}}"#
        ))
    };
    let spec = document(r#"{"min-free":{"slots":2,"by":{"zone":3,"class":"a"}}}"#);
    assert_eq!(
        spec.profiles["p"].filter,
        [
            FilterSpec::Name("healthy".into()),
            FilterSpec::Added {
                name: "min-free".into(),
                written: serde_json::json!({ "slots": 2, "by": { "zone": 3, "class": "a" } }),
            },
            "not-tried".into(),
        ]
    );
    let written = serde_json::to_string(&spec).expect("serializes");
    assert!(
        written.contains(
            r#""filter":["healthy",{"min-free":{"by":{"class":"a","zone":3},"slots":2}},"not-tried"]"#
        ),
        "{written}"
    );
    assert_eq!(doc(&written), spec);
    let yaml = serde_yaml::to_string(&spec).expect("yaml");
    let from_yaml: PolicySpec = serde_yaml::from_str(&yaml).expect("yaml round trip");
    assert_eq!(from_yaml, spec);
    // Another order of the same keys is the same document, and another
    // value is another.
    let reordered = document(r#"{"min-free":{"by":{"class":"a","zone":3},"slots":2}}"#);
    assert_eq!(reordered.digest(), spec.digest());
    assert_eq!(
        serde_json::to_string(&reordered).expect("serializes"),
        written
    );
    let moved = document(r#"{"min-free":{"slots":3,"by":{"zone":3,"class":"a"}}}"#);
    assert_ne!(moved.digest(), spec.digest());
    // An entry names one filter.
    for (entry, message) in [
        (r#"{"min-free":{"slots":2},"healthy":{}}"#, "single key"),
        ("{}", "names one filter"),
        (
            "7",
            "a filter name, or one filter name mapped to its parameters",
        ),
    ] {
        let err = parse_error(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"filter":[{entry}],"pick":"random"}}}}}}"#
        ));
        assert!(err.contains(message), "{entry}: {err}");
    }
}

/// YAML reads a bare `true`, a number or `~` as no string. A filter of
/// such a name is written in quotes, as a scorer of such a name is.
#[test]
fn a_filter_name_yaml_reads_as_no_string_is_written_in_quotes() {
    let document = |entry: &str| {
        format!("apiVersion: smg.policy/v1\nprofiles: {{p: {{filter: [{entry}], pick: random}}}}\n")
    };
    for bare in ["true", "7", "~"] {
        let refused = serde_yaml::from_str::<PolicySpec>(&document(bare))
            .expect_err("no string")
            .to_string();
        assert!(
            refused.contains("a filter name, or one filter name mapped to its parameters"),
            "{bare}: {refused}"
        );
    }
    let quoted: PolicySpec = serde_yaml::from_str(&document(r#""true""#)).expect("a name");
    assert_eq!(
        quoted.profiles["p"].filter,
        [FilterSpec::Name("true".into())]
    );
}

#[test]
fn the_schema_is_generated_from_the_types() {
    let text = PolicySpec::schema_json().expect("the schema serializes");
    assert!(text.ends_with("}\n"));
    let value: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    assert_eq!(value["title"], "PolicySpec");
    assert!(value["properties"]["bindings"].is_object());
    assert!(value["$defs"]["ScoreStage"]["oneOf"].is_array());
}

#[test]
fn the_index_map_resolves_by_specificity_and_refuses_an_ambiguous_pair() {
    let spec = doc(
        r#"{"apiVersion":"smg.policy/v1","index":{"*":{},"chat-*":{},"chat-7b":{},"*-7b":{}},
                "profiles":{"p":{"pick":"round-robin"}}}"#,
    );
    spec.validate().expect("distinct keys");
    let key = |model: &str| spec.index_for(model).map(|(key, _)| key);
    assert_eq!(key("chat-7b"), Some("chat-7b"));
    assert_eq!(key("chat-13b"), Some("chat-*"));
    assert_eq!(key("llama-7b"), Some("*-7b"));
    assert_eq!(key("other"), Some("*"));
    let mut without_default = spec.clone();
    without_default.index.remove("*");
    assert_eq!(without_default.index_for("other"), None);
    let ambiguous = doc(
        r#"{"apiVersion":"smg.policy/v1","index":{"ab*":{},"*cd":{}},
                "profiles":{"p":{"pick":"round-robin"}}}"#,
    );
    assert_eq!(
        ambiguous.validate().err(),
        Some(SpecError::IndexOverlap {
            first: "*cd".into(),
            second: "ab*".into()
        })
    );
}

#[test]
fn more_profiles_than_a_binding_can_address_are_refused() {
    let mut spec = spec_with_binding(r#"{"profile":"p"}"#);
    let template = spec.profiles["p"].clone();
    for i in 0..=u16::MAX {
        spec.profiles.insert(format!("p{i}"), template.clone());
    }
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::TooManyProfiles {
            count: spec.profiles.len(),
            max: u16::MAX
        })
    );
}

/// Every refusal names the field it is about, in the document's own
/// names; a path the validator built is handed back as it stands.
#[test]
fn every_refusal_names_its_field() {
    let word = || "x".to_owned();
    let profile = || "default".to_owned();
    let built = || "a.b[0]".to_owned();
    let rows = [
        (SpecError::Kind(word()), "kind"),
        (SpecError::ApiVersion(word()), "apiVersion"),
        (
            SpecError::UnknownFilter {
                profile: profile(),
                name: word(),
            },
            "profiles.default.filter",
        ),
        (
            SpecError::UnknownScorer {
                profile: profile(),
                name: word(),
            },
            "profiles.default.score",
        ),
        (
            SpecError::PickerRunsNoScorer {
                profile: profile(),
                picker: word(),
            },
            "profiles.default.score",
        ),
        (
            SpecError::UnknownPicker {
                profile: profile(),
                name: word(),
            },
            "profiles.default.pick",
        ),
        (
            SpecError::PickerNeedsScorer {
                profile: profile(),
                picker: word(),
            },
            "profiles.default.pick",
        ),
        (
            SpecError::UnknownProfile {
                index: 2,
                name: word(),
            },
            "bindings[2]",
        ),
        (SpecError::NoProfile { index: 2 }, "bindings[2].profile"),
        (
            SpecError::ProfileUnderPlan {
                index: 2,
                plan: "pd-pair",
            },
            "bindings[2].profile",
        ),
        (SpecError::ProfileTwice { index: 2 }, "bindings[2].profile"),
        (
            SpecError::SideUnnamed {
                index: 2,
                plan: "pd-pair",
                side: "decode",
            },
            "bindings[2].profiles.decode",
        ),
        (
            SpecError::UnknownSide {
                index: 2,
                side: "left".to_owned(),
            },
            "bindings[2].profiles.left",
        ),
        (
            SpecError::SideNotInPlan {
                index: 2,
                plan: "single",
                side: "decode".to_owned(),
            },
            "bindings[2].profiles.decode",
        ),
        (
            SpecError::PlanPhases {
                index: 2,
                plan: "pd-pair",
                side: "decode",
            },
            "bindings[2].match.phase",
        ),
        (
            SpecError::BadModelGlob {
                index: 2,
                model: word(),
            },
            "bindings[2].match.model",
        ),
        (
            SpecError::BadSessions {
                index: 2,
                name: "sweep_s",
                reason: "so",
            },
            "bindings[2].sessions.sweep_s",
        ),
        (SpecError::NoBindings { profiles: 2 }, "bindings"),
        (
            SpecError::IndexOverlap {
                first: "a*".to_owned(),
                second: "*b".to_owned(),
            },
            "index.a*",
        ),
        (
            SpecError::HashIndexNeedsBoundaries {
                model: "a*".to_owned(),
            },
            "index.a*.kind",
        ),
        (
            SpecError::TooManyProfiles {
                count: 70_000,
                max: u16::MAX,
            },
            "profiles",
        ),
        (SpecError::Empty, "profiles"),
        (
            SpecError::TooManyHeaders {
                count: 300,
                max: 256,
            },
            "view.headers",
        ),
        (
            SpecError::TooManyListed {
                path: "view.zones",
                count: 300,
                max: 256,
            },
            "view.zones",
        ),
        (
            SpecError::BadField {
                path: built(),
                value: word(),
                reason: "so",
            },
            "a.b[0]",
        ),
        (
            SpecError::NotInBuild {
                path: built(),
                what: "it",
            },
            "a.b[0]",
        ),
        (
            SpecError::DeniedHeader {
                path: built(),
                name: word(),
            },
            "a.b[0]",
        ),
        (
            SpecError::HeaderNotAllowed {
                path: built(),
                name: word(),
            },
            "a.b[0]",
        ),
        (
            SpecError::Duplicate {
                path: built(),
                name: word(),
            },
            "a.b[0]",
        ),
        (
            SpecError::UnknownProfileAt {
                path: built(),
                name: word(),
            },
            "a.b[0]",
        ),
        (
            SpecError::CanaryForm {
                path: built(),
                count: 2,
            },
            "a.b[0]",
        ),
        (
            SpecError::Reserved {
                path: built(),
                reason: "so",
            },
            "a.b[0]",
        ),
        (SpecError::UnknownPreset(word()), ""),
        (SpecError::NoCanonicalForm(word()), ""),
    ];
    for (error, path) in rows {
        assert_eq!(error.field_path(), path, "{error}");
    }
}

/// The path is the validator's own finding's: a document refused for a
/// stage, a weight, a binding or its version reads the field to edit.
#[test]
fn a_refused_document_reads_the_field_to_edit() {
    let refused = |document: &str| {
        let document: PolicySpec = serde_yaml::from_str(document).expect("a document");
        document.validate().expect_err("refused").field_path()
    };
    let profile =
        |stages: &str| format!("apiVersion: smg.policy/v1\nprofiles:\n  default:\n{stages}");
    assert_eq!(
        refused(&profile("    filter: [nowhere]\n    pick: random\n")),
        "profiles.default.filter"
    );
    assert_eq!(
        refused(&profile("    pick: nothing\n")),
        "profiles.default.pick"
    );
    let weight = refused(&profile(
        "    score: [{ least-load: { weight: -1.0 } }]\n    pick: best\n",
    ));
    assert!(weight.starts_with("profiles.default.score[0]"), "{weight}");
    assert_eq!(
        refused(&profile(
            "    score: [{ kv-pressure: { spread: 0.3 } }, kv-pressure]\n    pick: best\n",
        )),
        "profiles.default.score[1].kv-pressure.spread"
    );
    assert_eq!(
        refused(&profile(
            "    score: [{ kv-pressure: { ceiling: 0.9 } }, kv-pressure]\n    pick: best\n",
        )),
        "profiles.default.score[1].kv-pressure.ceiling"
    );
    // Entries of one gate load: the weights apart, a bare name as the
    // entry at its defaults, a limit at 1 and above as off.
    for one_gate in [
        "[{ kv-pressure: { spread: 0.3, weight: 2.0 } }, { kv-pressure: { spread: 0.3 } }]",
        "[{ kv-pressure: { ceiling: 1.0 } }, kv-pressure]",
        "[kv-pressure, { kv-pressure: { spread: 2.0 } }]",
    ] {
        let document = profile(&format!("    score: {one_gate}\n    pick: best\n"));
        let document: PolicySpec = serde_yaml::from_str(&document).expect("a document");
        document.validate().expect(one_gate);
    }
    let bound = |binding: &str| {
        refused(&format!(
            "{}bindings:\n  - {binding}\n",
            profile("    pick: random\n")
        ))
    };
    assert_eq!(
        bound("{ match: { model: \"*\" }, profile: nowhere }"),
        "bindings[0]"
    );
    assert_eq!(
        bound("{ match: { model: \"a*b*\" }, profile: default }"),
        "bindings[0].match.model"
    );
    assert_eq!(
        refused("apiVersion: smg.policy/v9\nprofiles:\n  default:\n    pick: random\n"),
        "apiVersion"
    );
    let unnamed: PolicySpec =
        serde_yaml::from_str("apiVersion: smg.policy/v1\nprofiles:\n  \"\":\n    pick: random\n")
            .expect("a document");
    assert!(matches!(
        unnamed.validate(),
        Err(SpecError::BadField { path, .. }) if path == "profiles"
    ));
}

#[test]
fn a_document_built_in_code_is_this_version_and_validates() {
    let mut profiles = spec_with_binding(r#"{"profile":"p"}"#).profiles;
    profiles.remove("q");
    let spec = PolicySpec::new(profiles);
    assert_eq!(spec.api_version, API_VERSION);
    spec.validate().expect("one profile binds to everything");
    let text = serde_json::to_string(&spec).expect("serializes");
    assert!(!text.contains("kind"), "{text}");
}

/// A warm-up slice follows the profile's one spill gate. Beside a slice
/// a `prefix-affinity` entry that writes another `rel` or `abs` than the
/// profile's first is refused by that limit, wherever the slice stands,
/// and a bare name writes the defaults. Entries of one gate load, and
/// so do two gates with no slice: each scorer spills by its own.
#[test]
fn a_warmup_slice_beside_two_spill_gates_is_refused() {
    let refused = |score: &str| match spec_with_score(score).validate() {
        Err(SpecError::BadField { path, .. }) => path,
        Err(other) => panic!("{score}: {other:?}"),
        Ok(_) => panic!("{score}: the document loads"),
    };
    let (wide, tight) = (
        r#"{"prefix-affinity":{"spill":{"rel":4.0}}}"#,
        r#"{"prefix-affinity":{"spill":{"rel":1.0}}}"#,
    );
    for (score, path) in [
        (
            format!(r#"{wide},{tight},"warmup-slice""#),
            "profiles.p.score[1].prefix-affinity.spill.rel",
        ),
        (
            format!(r#"{tight},"warmup-slice",{wide}"#),
            "profiles.p.score[2].prefix-affinity.spill.rel",
        ),
        (
            format!(r#""warmup-slice",{wide},"prefix-affinity""#),
            "profiles.p.score[2].prefix-affinity.spill.rel",
        ),
        (
            r#"{"prefix-affinity":{"spill":{"abs":8}}},"prefix-affinity","warmup-slice""#
                .to_owned(),
            "profiles.p.score[1].prefix-affinity.spill.abs",
        ),
    ] {
        assert_eq!(refused(&score), path, "{score}");
    }
    for loads in [
        format!("{wide},{tight}"),
        format!(r#"{wide},{wide},"warmup-slice""#),
        r#"{"prefix-affinity":{"spill":{"rel":1.5,"abs":64}}},"prefix-affinity","warmup-slice""#
            .to_owned(),
        r#"{"prefix-affinity":{"spill":{"prefix_margin_tokens":512}}},"prefix-affinity","warmup-slice""#
            .to_owned(),
    ] {
        assert!(spec_with_score(&loads).validate().is_ok(), "{loads}");
    }
}

/// The spill parameters of a prefix-affinity entry reach the gates the
/// profile's stages share: under a relative threshold of four a holder
/// three times as loaded as the mean keeps its request; under the
/// default (1.5, plus the margin) it spills. Of two entries each spills
/// by its own gate.
#[test]
fn the_spill_parameters_of_the_spec_reach_the_profiles_gates() {
    use crate::engine::{
        AffinityFacts, Candidate, Constraints, Health, PoolFacts, RequestFacts, Scratch, WorkerId,
    };
    let hashes = [0u64; 16];
    // The first worker holds the whole request; the column says so.
    let held = [
        AffinityFacts {
            overlap_blocks: 16,
            ..AffinityFacts::default()
        },
        AffinityFacts::default(),
        AffinityFacts::default(),
    ];
    let facts = RequestFacts {
        model: "m",
        block_hashes: &hashes,
        prompt_tokens: 256,
        seed: 7,
        affinity: &held,
        ..RequestFacts::default()
    };
    let row = |position: u32, in_flight: u32| Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        health: Health {
            healthy: true,
            ..Health::default()
        },
        in_flight,
        ..Candidate::default()
    };
    let pool = [row(0, 20), row(1, 0), row(2, 0)];
    let leader = |score: &str| {
        let engine = spec_with_score(score).validate().expect("a valid profile");
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision.pick().expect("a pick").targets.as_slice()[0].position
    };
    assert_eq!(
        leader(r#"{"prefix-affinity":{"spill":{"rel":4.0}}}"#),
        0,
        "a holder under the configured gate keeps its request"
    );
    assert_ne!(
        leader(r#"{"prefix-affinity":{}}"#),
        0,
        "under the default gate the loaded holder spills"
    );
    // Two entries, each under its own gate: the heavier one keeps the
    // holder whichever is written first.
    let heavy = r#"{"prefix-affinity":{"weight":4.0,"spill":{"rel":4.0}}}"#;
    let light = r#"{"prefix-affinity":{"weight":1.0}}"#;
    for score in [format!("{light},{heavy}"), format!("{heavy},{light}")] {
        assert_eq!(leader(&score), 0, "{score}");
    }
}

/// The digest names the document, not the file: the form (YAML or JSON,
/// the order of the keys, a comment) and the `generation` line leave it
/// as it was, and any other field moves it. Its input is the document's
/// JSON with the line zeroed, under SHA-256.
#[test]
fn a_digest_holds_across_the_form_and_the_line_and_moves_with_any_other_field() {
    let written = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"filter":["healthy"],"score":["least-load"],"pick":"best"}}}"#,
    );
    let digest = written.digest().expect("a digest");

    let numbered = PolicySpec {
        generation: 7,
        ..written.clone()
    };
    assert_eq!(numbered.digest(), Ok(digest), "the line is not in it");
    let yaml: PolicySpec = serde_yaml::from_str(
        "profiles:\n  p:\n    pick: best   # a comment\n    score: [least-load]\n    filter: [healthy]\ngeneration: 3\napiVersion: smg.policy/v1\n",
    )
    .expect("the same document in YAML, its keys in another order");
    assert_eq!(yaml.digest(), Ok(digest), "the form is not in it");

    let mut moved = written.clone();
    moved
        .profiles
        .get_mut("p")
        .expect("the profile")
        .filter
        .push("not-tried".into());
    assert_ne!(moved.digest(), Ok(digest), "a filter more is in it");

    // The one line a document can write that no canonical form carries:
    // the validator refuses it, and the digest does not read it.
    let kinded: PolicySpec = serde_yaml::from_str(
        "kind: PolicySpec\napiVersion: smg.policy/v1\nprofiles:\n  p:\n    filter: [healthy]\n    score: [least-load]\n    pick: best\n",
    )
    .expect("a kind line parses");
    assert_eq!(kinded.digest(), Ok(digest), "a kind line is not in it");
    assert_eq!(
        kinded.validate().err(),
        Some(SpecError::Kind("PolicySpec".into()))
    );

    let canonical = serde_json::to_string(&PolicySpec {
        generation: 0,
        ..numbered
    })
    .expect("serializes");
    assert!(
        canonical.starts_with(r#"{"apiVersion":"smg.policy/v1","generation":0,"#),
        "{canonical}"
    );
    let hex: String = Sha256::digest(canonical.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(digest.to_string(), format!("sha256:{hex}"));
}

/// The digest's "any", over the type's fields: a change to each field
/// the schema names moves the digest, the `generation` line alone
/// excepted. The names are the schema's, so a field added to the type
/// joins the case, and fails it until a change to it is shown here.
#[test]
fn a_digest_moves_with_every_field_the_schema_names_but_the_line() {
    let base = PolicySpec::preset("least_load").expect("a preset");
    let digest = base.digest().expect("a digest");

    let mut bindings = base.bindings.clone();
    bindings.push(BindingSpec::default());
    let mut index = base.index.clone();
    index.insert("another*".to_owned(), IndexSpec::default());
    let held = SignalSpec {
        unit: "tokens".to_owned(),
        max_age_ms: None,
        across_ranks: AcrossRanks::default(),
    };
    let signals = BTreeMap::from([("held".to_owned(), held)]);
    let plugins = BTreeMap::from([("named".to_owned(), NamedPlugin::default())]);
    let mut profiles = base.profiles.clone();
    let profile = profiles.values().next().expect("a profile").clone();
    profiles.insert("another".to_owned(), profile);
    let plans = PlansSpec {
        pd_pair: PdPairPlanSpec {
            pairing: Pairing::Off,
            ..PdPairPlanSpec::default()
        },
    };
    let view = ViewSpec {
        headers: vec!["x-team".to_owned()],
        ..base.view.clone()
    };
    let admissions = BTreeMap::from([("held".to_owned(), least_admission())]);
    let changed = [
        (
            "admissions",
            PolicySpec {
                admissions,
                ..base.clone()
            },
        ),
        (
            "apiVersion",
            PolicySpec {
                api_version: "smg.policy/v2".to_owned(),
                ..base.clone()
            },
        ),
        (
            "bindings",
            PolicySpec {
                bindings,
                ..base.clone()
            },
        ),
        (
            "explain",
            PolicySpec {
                explain: ExplainSpec { sample: 2 },
                ..base.clone()
            },
        ),
        (
            "generation",
            PolicySpec {
                generation: base.generation + 9,
                ..base.clone()
            },
        ),
        (
            "index",
            PolicySpec {
                index,
                ..base.clone()
            },
        ),
        (
            "plans",
            PolicySpec {
                plans,
                ..base.clone()
            },
        ),
        (
            "plugins",
            PolicySpec {
                plugins,
                ..base.clone()
            },
        ),
        (
            "profiles",
            PolicySpec {
                profiles,
                ..base.clone()
            },
        ),
        (
            "signals",
            PolicySpec {
                signals,
                ..base.clone()
            },
        ),
        (
            "view",
            PolicySpec {
                view,
                ..base.clone()
            },
        ),
    ];

    let schema = serde_json::to_value(PolicySpec::schema()).expect("the schema is JSON");
    let named: BTreeSet<&str> = schema["properties"]
        .as_object()
        .expect("the type's fields")
        .keys()
        .map(String::as_str)
        .collect();
    let shown: BTreeSet<&str> = changed.iter().map(|(field, _)| *field).collect();
    assert_eq!(named, shown, "one change a field the schema names");
    for (field, document) in &changed {
        assert_ne!(document, &base, "{field} is changed");
        let moved = document.digest().expect("a digest") != digest;
        assert_eq!(moved, *field != "generation", "{field}");
    }
}

#[test]
fn validate_in_leaves_an_unnumbered_document_at_generation_zero() {
    use crate::store::{MemoryStore, StaleGeneration};

    let document = spec_with_view("{}");
    let catalog = StageRegistry::builtin();
    let validate = |document: &PolicySpec| {
        AppliedSpec::validate_in(document, &catalog, &[]).expect("the document validates")
    };
    let store = MemoryStore::new();
    let standing = 71;
    store
        .apply(validate(&PolicySpec {
            generation: standing,
            ..document.clone()
        }))
        .expect("a newer generation");

    let unnumbered = validate(&document);
    assert_eq!(unnumbered.generation(), 0);
    assert_eq!(
        store.apply(unnumbered),
        Err(StaleGeneration {
            standing,
            offered: 0,
        })
    );
    assert_eq!(store.snapshot().spec().generation(), standing);
}

/// `best` takes a sample in the parameter form and stays the unit by its
/// name: the sample is a whole number from 1 to 64 and the profile's
/// need, and the cache-aware preset states sixteen.
#[test]
fn the_best_picker_takes_a_sample_in_the_parameter_form() {
    let sampled = spec_with_pick(r#"{"best":{"sample":16}}"#);
    let engine = sampled.validate().expect("validates");
    assert_eq!(engine.needs().sample, 16);
    let written = serde_json::to_string(&sampled).expect("serializes");
    assert!(
        written.contains(r#""pick":{"best":{"sample":16}}"#),
        "{written}"
    );
    assert_eq!(doc(&written), sampled);
    // By its name it is the unit: the whole pool, and no sample needed.
    let unit = spec_with_pick(r#""best""#);
    assert_eq!(unit.validate().expect("validates").needs().sample, 0);
    for sample in [0, 65] {
        let pick = format!(r#"{{"best":{{"sample":{sample}}}}}"#);
        assert_eq!(
            bad_field(&spec_with_pick(&pick)),
            "profiles.p.pick.best.sample"
        );
    }
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":{"best":{"draws":4}}}}}"#,
    );
    assert!(err.contains("unknown field `draws`"), "{err}");
    let preset = PolicySpec::preset("cache_aware").expect("a preset");
    assert_eq!(preset.validate().expect("validates").needs().sample, 16);
}

/// The guard of each stock stage's word on what the gateways report of
/// leases
/// ([`Filter::refuses_by_reports`](crate::engine::Filter::refuses_by_reports)),
/// over the catalog's own lists: a profile of each stock stage says no
/// line. The same lists hold the fewest requests to the rows' counts:
/// its profiles decide otherwise over rows that carry none.
#[test]
fn every_catalog_stage_says_no_line_on_what_gateways_report_of_leases() {
    use crate::engine::{view::Identity, Health, PoolFacts, Scratch, WorkerId};
    let sessions = r#""score":["fewest-sessions"]"#;
    let scored = |pick: &str| format!(r#"{{{sessions},"pick":{pick}}}"#);
    let alone = |pick: &str| format!(r#"{{"filter":["healthy"],"pick":{pick}}}"#);
    // The forms that take parameters, then each other name of the
    // lists in the forms it validates in. A name this build lacks is
    // refused by name in each of its forms and is no reader.
    let bounded = r#"{"consistent-hash":{"bounded_load":{"factor":1.0,"abs_margin":0}}}"#;
    let tempered = r#"{"best-with-temperature":{"temperature":1.0}}"#;
    let mut profiles: Vec<Vec<String>> = vec![
        vec![r#"{"score":[{"resident-work":{"request_tokens":512}}],"pick":"best"}"#.into()],
        vec![
            r#"{"score":[{"least-cost":{"terms":{"candidate.in_flight":3}}}],"pick":"best"}"#
                .into(),
        ],
        vec![format!(r#"{{"score":[{bounded}],"pick":"best"}}"#)],
        vec![scored(tempered), alone(tempered)],
    ];
    let apart = ["resident-work", "least-cost", "best-with-temperature"];

    for name in FILTERS {
        profiles.push(vec![format!(
            r#"{{"filter":["{name}"],{sessions},"pick":"best"}}"#
        )]);
    }
    for name in SCORERS.iter().filter(|name| !apart.contains(name)) {
        profiles.push(vec![format!(r#"{{"score":["{name}"],"pick":"best"}}"#)]);
    }
    for name in PICKERS.iter().filter(|name| !apart.contains(name)) {
        let pick = format!("{name:?}");
        profiles.push(vec![
            scored(&pick),
            alone(&pick),
            format!(r#"{{"pick":{pick}}}"#),
        ]);
    }
    let document = |profile: &String| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{profile}}}}}"#
        ))
    };
    let lacked =
        |form: &String| matches!(document(form).validate(), Err(SpecError::NotInBuild { .. }));
    profiles.retain(|forms| !forms.iter().all(lacked));
    let build = |forms: &[String]| -> Engine {
        let built = forms.iter().find_map(|form| document(form).validate().ok());
        built.unwrap_or_else(|| panic!("no form validates: {forms:?}"))
    };
    // Counts that part the rows, and rows that read none.
    let counts = [5, 1, 3, 0, 4, 2, 6, 1];
    let row = |(position, in_flight): (u32, u32)| Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        in_flight,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    };
    let rows = |held: [u32; 8]| -> Vec<Candidate> { (0..).zip(held).map(row).collect() };
    let (own, bare) = (rows(counts), rows([0; 8]));
    let pool = PoolFacts {
        pool_size: 8,
        generation: 1,
        ..PoolFacts::default()
    };
    // One engine a feed: a stage that keeps a rotation starts each
    // feed's decisions at the same place.
    let run = |forms: &[String], rows: &[Candidate]| {
        let engine = build(forms);
        let picks = |seed: u64| {
            let facts = RequestFacts {
                model: "m",
                session_key: Identity::hashed(seed),
                seed,
                ..RequestFacts::default()
            };
            let cx = Constraints::default();
            let decision = engine.decide(&facts, &pool, rows, &cx, &mut Scratch::new());
            let picked = decision.pick();
            picked.map(|pick| {
                pick.targets
                    .as_slice()
                    .iter()
                    .map(|t| t.id)
                    .collect::<Vec<_>>()
            })
        };
        (0..32).map(picks).collect::<Vec<_>>()
    };
    for forms in &profiles {
        // The counts part the rows: the fewest requests answer by them.
        let moved = run(forms, &own) != run(forms, &bare);
        assert!(moved || !forms[0].contains("least-requests"), "{forms:?}");
        // No stock stage takes a silent stage's side: each says it
        // refuses by nothing a gateway reports of leases, so a decision
        // under it applies nothing first.
        let (_, _, applies_first) = build(forms).reads_for("m", Phase::Single);
        assert!(!applies_first, "a stock stage says no line: {forms:?}");
    }
}

/// Deserializing `PolicySpec` from a value tree preallocates `filter`,
/// `score`, and `bindings` to their exact length instead of doubling from
/// `serde`'s 4 KiB cap, while direct `serde_yaml` (no `size_hint`) still works.
#[test]
fn sequence_deserialization_preallocates_exact_length_when_known() {
    let binding_count = 200;
    let stage_count = 100;
    let filters: Vec<serde_json::Value> = vec![serde_json::json!("healthy"); stage_count];
    let scorers: Vec<serde_json::Value> = vec![serde_json::json!("least-requests"); stage_count];
    let bindings: Vec<serde_json::Value> = vec![serde_json::json!({}); binding_count];
    let doc = serde_json::json!({
        "apiVersion": API_VERSION,
        "profiles": {
            "default": {
                "filter": filters,
                "score": scorers,
                "pick": "best",
            }
        },
        "bindings": bindings,
    });
    let from_value: PolicySpec =
        serde_json::from_value(doc).expect("deserializing PolicySpec from Value succeeds");
    let default_profile = from_value
        .profiles
        .get("default")
        .expect("default profile present");
    assert_eq!(default_profile.filter.len(), stage_count);
    assert_eq!(default_profile.filter.capacity(), stage_count);
    assert_eq!(default_profile.score.len(), stage_count);
    assert_eq!(default_profile.score.capacity(), stage_count);
    assert_eq!(from_value.bindings.len(), binding_count);
    assert_eq!(from_value.bindings.capacity(), binding_count);

    // Direct YAML stream provides no sequence size_hint and still deserializes.
    let yaml = format!(
        "apiVersion: {API_VERSION}\nprofiles:\n  default:\n    score: [least-requests, least-load]\n    pick: best\nbindings: [{{}}, {{}}]\n"
    );
    let from_yaml: PolicySpec =
        serde_yaml::from_str(&yaml).expect("deserializing PolicySpec directly from YAML succeeds");
    assert_eq!(from_yaml.bindings.len(), 2);
}
