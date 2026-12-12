//! Cases of a spec's stage entries: the scorers of the catalog and the
//! ones a build lacks, a prefix depth against the view and a lent ring,
//! the ranges checked ahead of the build, and a temperature's bound.

use super::*;

#[test]
fn profile_rows_keep_stage_names_in_order_and_omit_parameters() {
    let spec: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "team\none": {
                    "filter": ["healthy", {"local-filter": {"limit": 9}}],
                    "score": [{"price": {"unit": 7}}, {"least-load": {"weight": 2}}, "price"],
                    "pick": {"best": {"sample": 4}}
                },
                "plain": {"pick": {"local\"pick": {"size": 3}}}
            }
        }"#,
    )
    .expect("a document with host stages");

    let rows: Vec<_> = spec.profile_stage_rows().collect();
    assert_eq!(
        rows,
        [
            r#""plain": filter=[] score=[] pick="local\"pick""#,
            r#""team\none": filter=["healthy", "local-filter"] score=["price", "least-load", "price"] pick="best""#,
        ]
    );
}

#[test]
fn the_ring_preserves_both_overload_settings_and_omits_only_an_unset_one() {
    let key = "session_key_keeps_overloaded_owner";
    let omitted = spec_with_score(r#"{"consistent-hash":{}}"#);
    let disabled =
        spec_with_score(r#"{"consistent-hash":{"session_key_keeps_overloaded_owner":false}}"#);
    let preset = PolicySpec::preset("consistent_hashing").expect("the ring preset");
    for (profile, spec, setting) in [
        ("p", &omitted, None),
        ("p", &disabled, Some(false)),
        ("consistent_hashing", &preset, Some(true)),
    ] {
        let written = serde_json::to_value(spec).expect("a written spec");
        let ring = &written["profiles"][profile]["score"][0]["consistent-hash"];
        assert_eq!(ring.get(key), setting.map(serde_json::Value::Bool).as_ref());
        let back: PolicySpec = serde_json::from_value(written).expect("the spec reads back");
        assert_eq!(&back, spec);
    }
    assert_ne!(
        omitted.digest().expect("an omitted setting"),
        disabled.digest().expect("an explicit false"),
        "applying an explicit false must replace a document an older reader accepts"
    );
    let null = r#"{"consistent-hash":{"session_key_keeps_overloaded_owner":null}}"#;
    assert!(serde_json::from_str::<ScoreSpec>(null).is_err());
}

#[cfg(feature = "controller")]
#[test]
fn an_audit_keeps_the_live_rings_overload_setting() {
    use serde_json::{json, Value};

    use crate::{
        document::operator::{test_support::stock, DocumentManager, Format},
        store::MemoryStore,
    };

    let key = "session_key_keeps_overloaded_owner";
    let policy = |score: Value| {
        let spec = json!({
            "apiVersion": API_VERSION,
            "view": {"routing_key": {"sources": [{"header": "x-smg-routing-key"}]}},
            "profiles": {"chat": {
                "filter": ["healthy", "not-overloaded", "not-tried"],
                "score": [score],
                "pick": "best"
            }}
        });
        serde_json::to_vec(&spec).expect("a policy")
    };
    let shadow = policy(json!("least-load"));
    for setting in [None, Some(false), Some(true)] {
        let mut ring = json!({});
        if let Some(value) = setting {
            ring[key] = json!(value);
        }
        let live = policy(json!({"consistent-hash": ring}));
        let manager = DocumentManager::new(Arc::new(MemoryStore::new()), stock(), Vec::new());
        manager.apply(live, Format::Json).expect("the ring runs");
        let audit = manager
            .audit_unwritten("", &shadow, Format::Json, || true, |_, _, _| {})
            .expect("the live spec is held")
            .expect("the controller leads");
        let (generation, digest) = audit.ran.expect("the audit runs");
        let document = manager.document(generation).expect("the audit document");
        assert!(document.audit);
        assert_eq!(document.format, Format::Yaml);
        let written: Value = serde_yaml::from_slice(&document.document).expect("the audit YAML");
        let params = &written["profiles"]["chat"]["score"][0]["consistent-hash"];
        assert_eq!(params.get(key), ring.get(key), "{setting:?}");
        let back = document.format.read(&document.document).expect("a policy");
        assert_eq!(back.digest(), Ok(digest));
    }
}

#[test]
fn only_a_ring_that_decides_the_pick_alone_can_keep_an_overloaded_owner() {
    use serde_json::json;

    let key = "session_key_keeps_overloaded_owner";
    let prefix = json!({"prefix_tokens": 256});
    let bound = json!({"bounded_load": {}});
    let sampled = json!({"best": {"sample": 8}});
    for (mut params, second, pick, condition) in [
        (prefix, false, json!("best"), "prefix_tokens"),
        (bound, false, json!("best"), "bounded_load"),
        (json!({}), true, json!("best"), "another scorer"),
        (json!({}), false, json!("power-of-two"), "other than best"),
        (json!({}), false, sampled, "parameters on best"),
    ] {
        params[key] = json!(true);
        let mut score = vec![json!({"consistent-hash": params})];
        if second {
            score.insert(0, json!("least-load"));
        }
        let index = usize::from(second);
        let mut spec = json!({
            "apiVersion": API_VERSION,
            "profiles": {"chat": {"score": score, "pick": pick}}
        });
        let document: PolicySpec = serde_json::from_value(spec.clone()).expect("a ring profile");
        let error = document
            .validate()
            .expect_err("the exception must be refused");
        let SpecError::BadField {
            path,
            value,
            reason,
        } = error
        else {
            panic!("unexpected refusal for {spec}: {error}");
        };
        assert_eq!(
            path,
            format!("profiles.chat.score[{index}].consistent-hash.{key}")
        );
        assert_eq!(value, "true");
        assert!(reason.contains(condition), "{spec}: {reason}");
        spec["profiles"]["chat"]["score"][index]["consistent-hash"][key] = json!(false);
        let plain: PolicySpec =
            serde_json::from_value(spec).expect("the same ring without the exception");
        plain.validate().expect("the profile otherwise builds");
    }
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
                r#"{"plan":"pd-pair","profile":{"prefill":"prefill","decode":"decode"}}"#,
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
