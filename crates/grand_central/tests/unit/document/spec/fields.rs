//! Cases of the field a refusal names: every refusal by its own field, and
//! the path a refused document reads to edit.

use super::*;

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
        (
            SpecError::ProfileUnderPlan {
                index: 2,
                plan: "single",
            },
            "bindings[2].profile",
        ),
        (
            SpecError::SideUnnamed {
                index: 2,
                plan: "pd-pair",
                side: "decode",
            },
            "bindings[2].profile.decode",
        ),
        (
            SpecError::UnknownSide {
                index: 2,
                side: "left".to_owned(),
            },
            "bindings[2].profile.left",
        ),
        (
            SpecError::SideNotInPlan {
                index: 2,
                plan: "pd-pair",
                side: "encode".to_owned(),
            },
            "bindings[2].profile.encode",
        ),
        (
            SpecError::BadModelGlob {
                index: 2,
                model: word(),
            },
            "bindings[2].match.model",
        ),
        (
            SpecError::OverloadWithoutFilter {
                index: 2,
                profile: word(),
            },
            "bindings[2].overload",
        ),
        (
            SpecError::BadSessions {
                index: 2,
                rule: "sticky".into(),
                name: "sweep_s",
                reason: "so",
            },
            "sessions.sticky.sweep_s",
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
