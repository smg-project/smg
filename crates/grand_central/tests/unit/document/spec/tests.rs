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

mod bindings;
mod digests;
mod fields;
mod listed;
mod pickers;
mod shadows;
mod stages;
mod views;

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

/// An admission that writes its required fields alone: one load limit, the
/// longest wait, the cap and the retry range.
pub(in crate::document) fn least_admission() -> Admission {
    let written = r#"{"load_limits":[{"used":{"sent.requests":1},"capacity":4}],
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
        // One profile bound to every model and phase under the `single` plan:
        // the per-phase and per-binding reads are the summary.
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
/// where it is read: the profiles, the index, the tenants and a binding's
/// profiles. A JSON document ran the last of the two before.
#[test]
fn a_map_key_written_twice_is_refused_by_name() {
    let documents = [
        (
            r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"random"},"p":{"pick":"round-robin"}}}"#,
            "p",
        ),
        (
            r#"{"apiVersion":"smg.policy/v1","tenants":{"acme":{},"acme":{"max_priority":1}},"profiles":{"p":{"pick":"random"}}}"#,
            "acme",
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

/// The YAML form of the four maps is refused in the same words: its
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
            "apiVersion: smg.policy/v1\ntenants:\n  acme: {}\n  acme: {max_priority: 1}\nprofiles:\n  p: {pick: random}\n",
            "acme",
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
fn a_spec_without_bindings_binds_its_one_profile_to_every_request_that_takes_one_worker() {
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

#[test]
fn a_document_built_in_code_is_this_version_and_validates() {
    let mut profiles = spec_with_binding(r#"{"profile":"p"}"#).profiles;
    profiles.remove("q");
    let spec = PolicySpec::new(profiles);
    assert_eq!(spec.api_version, API_VERSION);
    spec.validate().expect("one profile needs no binding");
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
    let preferred = r#"{"prefer-labels":{"labels":["zone=a"]}}"#;
    let preferred_capped = r#"{"prefer-labels":{"labels":["zone=a"],"cap":{"used":{"candidate.in_flight":1},"under":2}}}"#;
    let mut profiles: Vec<Vec<String>> = vec![
        vec![format!(
            r#"{{"filter":[{preferred}],{sessions},"pick":"best"}}"#
        )],
        vec![format!(
            r#"{{"filter":[{preferred_capped}],{sessions},"pick":"best"}}"#
        )],
        vec![r#"{"score":[{"resident-work":{"request_tokens":512}}],"pick":"best"}"#.into()],
        vec![
            r#"{"score":[{"least-cost":{"terms":{"candidate.in_flight":3}}}],"pick":"best"}"#
                .into(),
        ],
        vec![format!(r#"{{"score":[{bounded}],"pick":"best"}}"#)],
        vec![scored(tempered), alone(tempered)],
    ];
    let apart = [
        "prefer-labels",
        "resident-work",
        "least-cost",
        "best-with-temperature",
    ];

    for name in FILTERS.iter().filter(|name| !apart.contains(name)) {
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
            r#"{{"apiVersion":"smg.policy/v1","view":{{"labels":["zone=a"]}},"profiles":{{"p":{profile}}}}}"#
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
