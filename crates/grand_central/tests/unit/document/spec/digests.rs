//! Cases of a spec's digest: what holds it across the form and the line,
//! and each field that moves it.

use super::*;

#[test]
fn the_old_and_new_scope_keys_mean_one_limit() {
    let read = |scope: &str| {
        let yaml = format!(
            "apiVersion: {API_VERSION}\nprofiles:\n  p: {{pick: random}}\n\
             admissions:\n  batch:\n    rate_limits:\n      - requests_per_minute: 1\n        {scope}\n"
        );
        let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("a document with one rate limit");
        (doc.digest().expect("a digest"), doc)
    };
    let tenant = read("");
    assert_eq!(read("shared: false"), tenant);
    assert_eq!(read("by: tenant"), tenant);
    let shared = read("shared: true");
    assert_eq!(read("by: admission"), shared);
    assert_ne!(tenant.0, shared.0);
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
        ..numbered.clone()
    })
    .expect("serializes");
    assert!(
        canonical.starts_with(r#"{"apiVersion":"smg.policy/v1","generation":0,"#),
        "{canonical}"
    );
    let expected = canonical.replacen(
        r#""generation":0,"#,
        r#""generation":0,"view":{"headers":[],"boundaries":[],"max_block_hashes":4096},"#,
        1,
    );
    let hex: String = Sha256::digest(expected.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(digest.to_string(), format!("sha256:{hex}"));

    // The v1 baseline view (`max_block_hashes: 256` with all other fields default)
    // omits `"view"` in canonical form, preserving its pre-upgrade digest.
    let mut v1_baseline = numbered;
    v1_baseline.view.max_block_hashes = 256;
    let baseline_hex: String = Sha256::digest(canonical.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(
        v1_baseline.digest().expect("a digest").to_string(),
        format!("sha256:{baseline_hex}")
    );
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
    let tenants = BTreeMap::from([("acme".to_owned(), TenantSpec::default())]);
    let sessions = PolicySpec::preset("manual").expect("a preset").sessions;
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
            "sessions",
            PolicySpec {
                sessions,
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
            "tenants",
            PolicySpec {
                tenants,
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
