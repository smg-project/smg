use std::collections::BTreeSet;

use super::*;
use crate::document::spec::{
    tests::{doc, least_admission, spec_with_view},
    AcrossRanks, Pairing, PdPairPlanSpec, PluginFailure, PRESETS,
};

/// The digest copies none of the document: what it hashes is, byte for
/// byte, the JSON the document itself writes under a zeroed line, except
/// that `view` is omitted from the digest only at the v1 baseline
/// (`max_block_hashes: 256` with all other fields default) rather than
/// at the current default (`4_096`). Held for every preset, under a line
/// and under none, for a document that writes every field the schema
/// names and for one that writes the least. None of these lists runtimes:
/// the next case holds the key that such a document is hashed under by
/// another name.
#[test]
fn a_digest_hashes_what_the_document_itself_writes_under_a_zeroed_line() {
    let base = PolicySpec::preset("least_load").expect("a preset");
    let every_field = PolicySpec {
        explain: ExplainSpec { sample: 2 },
        view: ViewSpec {
            headers: vec!["x-team".to_owned()],
            ..base.view.clone()
        },
        index: BTreeMap::from([("another*".to_owned(), IndexSpec::default())]),
        signals: BTreeMap::from([(
            "held".to_owned(),
            SignalSpec {
                unit: "tokens".to_owned(),
                max_age_ms: Some(4_000),
                across_ranks: AcrossRanks::Max,
            },
        )]),
        plugins: BTreeMap::from([(
            "named".to_owned(),
            NamedPlugin {
                failure: PluginFailure::Closed,
            },
        )]),
        sessions: PolicySpec::preset("manual").expect("a preset").sessions,
        admissions: BTreeMap::from([("held".to_owned(), least_admission())]),
        tenants: BTreeMap::from([("acme".to_owned(), TenantSpec::default())]),
        plans: PlansSpec {
            pd_pair: PdPairPlanSpec {
                pairing: Pairing::Off,
                ..PdPairPlanSpec::default()
            },
        },
        bindings: vec![BindingSpec::default()],
        ..base
    };
    let written = serde_json::to_value(&every_field).expect("the document is JSON");
    let schema = serde_json::to_value(PolicySpec::schema()).expect("the schema is JSON");
    let fields = |of: &serde_json::Value| -> BTreeSet<String> {
        let fields = of.as_object().expect("a map of fields");
        fields.keys().cloned().collect()
    };
    assert_eq!(
        fields(&written),
        fields(&schema["properties"]),
        "the document writes every field the schema names"
    );
    let least = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}}}"#);
    let mut documents = vec![every_field, least];
    for name in PRESETS {
        let preset = PolicySpec::preset(name).expect(name);
        documents.push(PolicySpec {
            generation: 7,
            ..preset.clone()
        });
        documents.push(preset);
    }
    for document in documents {
        let borrowed = serde_json::to_string(&document.lineless()).expect("serializes");
        let default_view = document.view == ViewSpec::default();
        let owned = serde_json::to_string(&PolicySpec {
            generation: 0,
            ..document
        })
        .expect("serializes");
        let expected = if default_view {
            owned.replacen(
                r#""generation":0,"#,
                r#""generation":0,"view":{"headers":[],"boundaries":[],"max_block_hashes":4096},"#,
                1,
            )
        } else {
            owned
        };
        assert_eq!(borrowed, expected);
    }
}

/// Canonical view omission uses the frozen v1 baseline (`max_block_hashes: 256`
/// with all other view fields default) so an explicit 256 keeps its pre-upgrade
/// omitted-view digest while 4,096 hashes explicitly and matches an omitted view.
#[test]
fn canonical_view_omission_uses_the_v1_256_baseline() {
    let omitted = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}}}"#);
    let explicit_4096 = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"max_block_hashes":4096},"profiles":{"p":{"pick":"best"}}}"#,
    );
    let explicit_256 = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"max_block_hashes":256},"profiles":{"p":{"pick":"best"}}}"#,
    );
    let omitted_json = serde_json::to_string(&omitted.lineless()).expect("serializes");
    let explicit_4096_json = serde_json::to_string(&explicit_4096.lineless()).expect("serializes");
    let explicit_256_json = serde_json::to_string(&explicit_256.lineless()).expect("serializes");
    assert_eq!(omitted_json, explicit_4096_json);
    assert!(
        omitted_json.contains(r#""max_block_hashes":4096"#),
        "{omitted_json}"
    );
    assert!(
        !explicit_256_json.contains(r#""view":"#),
        "v1 baseline view stays omitted: {explicit_256_json}"
    );
    assert_eq!(
        omitted.digest().expect("a digest"),
        explicit_4096.digest().expect("a digest")
    );
    assert_ne!(
        explicit_256.digest().expect("a digest"),
        explicit_4096.digest().expect("a digest")
    );
    // The cap alone leaves no view out: one that moves another field as well stays in.
    let moved: [fn(&mut ViewSpec); 2] = [
        |view| view.block_size = Some(32),
        |view| view.priority.default = 1,
    ];
    for (at, change) in moved.into_iter().enumerate() {
        let mut stated = explicit_256.clone();
        change(&mut stated.view);
        let stated_json = serde_json::to_string(&stated.lineless()).expect("serializes");
        assert!(
            stated_json.contains(r#""max_block_hashes":256"#),
            "change {at}: {stated_json}"
        );
        assert_ne!(
            stated.digest().expect("a digest"),
            explicit_256.digest().expect("a digest"),
            "change {at}"
        );
    }
}

/// The priority table is a word of the document: a change of it alone is
/// another view and another digest. No stage is built from it, so the two
/// views are the same for a profile's stages.
#[test]
fn a_change_to_only_the_priority_table_changes_the_view_and_the_digest() {
    let first = spec_with_view(r#"{"headers":["x-team"]}"#);
    let mut next = first.clone();
    next.view.priority.default = -1;
    assert_ne!(first.view, next.view);
    #[cfg(feature = "in-process")]
    assert!(first.view.same_for_stages(&next.view));
    assert_ne!(
        first.digest().expect("a digest"),
        next.digest().expect("a digest")
    );
}

/// A document that lists runtimes is hashed with the list under the key's
/// first name, `engines`. Its canonical form is the JSON the document
/// itself writes, but for that key: held for a view that writes the list
/// alone and for one that writes every field the schema names for a view.
/// The digest below is the one the build printed for the list alone
/// while `engines` was the key. Either name reads as the same document
/// and gives the same digest.
#[test]
fn a_document_that_lists_runtimes_keeps_the_digest_it_had_under_engines() {
    let document = |view: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{view},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        ))
    };
    let list_alone = r#"{"runtimes":["alpha","beta"]}"#;
    let every_field = r#"{"headers":["x-team"],"priority":{"default":4},"block_size":128,"boundaries":[256,1024],"max_block_hashes":512,"max_report_age_ms":4000,"labels":["tier=gold"],"zones":["east"],"runtimes":["alpha","beta"],"routing_key":{"sources":[{"rid":true}]}}"#;
    let fields = |of: &serde_json::Value| -> BTreeSet<String> {
        let fields = of.as_object().expect("a map of fields");
        fields.keys().cloned().collect()
    };
    let view = serde_json::to_value(&document(every_field).view).expect("the view is JSON");
    let schema = serde_json::to_value(PolicySpec::schema()).expect("the schema is JSON");
    let mut listed = fields(&schema["$defs"]["ViewSpec"]["properties"]);
    assert!(listed.remove("engines"), "the schema lists the first name");
    assert_eq!(fields(&view), listed, "the view writes every field");
    for view in [list_alone, every_field] {
        let named = document(view);
        let written = serde_json::to_string(&named).expect("serializes");
        assert!(
            written.contains(r#""runtimes":["alpha","beta"]"#),
            "{written}"
        );
        let hashed = serde_json::to_string(&named.lineless()).expect("serializes");
        assert_eq!(hashed, written.replace(r#""runtimes":"#, r#""engines":"#));
        let first = document(&view.replace("runtimes", "engines"));
        assert_eq!(
            first.digest().expect("a digest"),
            named.digest().expect("a digest"),
            "{view}"
        );
    }
    let digest = document(list_alone).digest().expect("a digest");
    assert_eq!(
        digest.to_string(),
        "sha256:a306a2c48074001df859f3569742b0f9c16adaf8d1ef95dd1463992c77d3114f"
    );
}
