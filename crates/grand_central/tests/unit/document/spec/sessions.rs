use super::*;

const BY_SESSION: &str = "{}";

fn spec_with_spare(name: &str, rule: &str) -> PolicySpec {
    let mut spec = spec_with_binding(r#"{"profile":"p"}"#);
    spec.view.routing_key = Some(RoutingKeySpec::of(vec![KeySourceSpec {
        header: Some("x-session-id".into()),
        ..KeySourceSpec::default()
    }]));
    let rule = serde_json::from_str(rule).expect("a well-formed rule");
    spec.sessions.insert(name.to_owned(), rule);
    spec
}

#[test]
fn a_binding_that_names_no_listed_rule_is_refused_at_its_own_key() {
    let mut spec = spec_with_spare("sticky", BY_SESSION);
    spec.bindings[0].sessions = Some("stick".to_owned());
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::BadField {
            path: "bindings[0].sessions".into(),
            value: r#""stick""#.into(),
            reason: "a rule the document lists under `sessions`",
        })
    );
    spec.bindings[0].sessions = Some("sticky".to_owned());
    assert!(spec.validate().is_ok());
}

#[test]
fn a_rules_name_is_written_as_a_signals() {
    let longest = "a".repeat(63);
    for name in ["sticky", "by_talk_2", longest.as_str()] {
        let taken = spec_with_spare(name, BY_SESSION).validate();
        assert!(taken.is_ok(), "{name}");
    }
    let too_long = "a".repeat(64);
    for name in ["", "Sticky", "2nd", "_own", "by-talk", "by talk", &too_long] {
        match spec_with_spare(name, BY_SESSION).validate() {
            Err(SpecError::BadField { path, value, .. }) => {
                assert_eq!((path.as_str(), value.as_str()), ("sessions", name));
            }
            other => panic!("{name:?}: validated as {other:?}"),
        }
    }
}

#[test]
fn a_rule_no_binding_names_is_checked_for_its_shape_and_pins_nothing() {
    let unswept = spec_with_spare("spare", r#"{"ttl_s":0}"#);
    assert_eq!(bad_field(&unswept), "sessions.spare.ttl_s");

    for (rule, field) in [
        (r#"{"sweep_s":4294967295}"#, "sweep_s"),
        (r#"{"sides":["encode"]}"#, "sides"),
    ] {
        let refused = bad_field(&spec_with_spare("spare", rule));
        assert_eq!(refused, format!("sessions.spare.{field}"), "{rule}");
    }

    let plain = spec_with_binding(r#"{"profile":"p"}"#).validate();
    let plain = plain.expect("a document with no rule");
    let spare = spec_with_spare("spare", BY_SESSION).validate();
    let spare = spare.expect("a rule of a sound shape");
    assert_eq!(spare.needs(), plain.needs());
    assert!(!spare.needs().session_in_flight);
}

#[test]
fn two_bindings_follow_the_one_rule_they_name() {
    let both = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id"],"routing_key":{"sources":[{"header":"x-session-id"}]}},"profiles":{"p":{"pick":"best"}},
            "sessions":{"sticky":{"ttl_s":600}},
            "bindings":[{"match":{"model":"code/*"},"profile":"p","sessions":"sticky"},
                        {"match":{"model":"*"},"profile":"p","sessions":"sticky"}]}"#,
    );
    assert_eq!(both.rule(0), both.rule(1));
    assert!(both.rule(1).is_some_and(|rule| rule.ttl_s == 600));
    let built = both.validate().expect("one rule under two bindings");
    assert!(built.needs().headers && built.needs().session_in_flight);
}

#[test]
fn a_rule_written_inside_a_binding_is_refused_by_the_reader() {
    let wrong = "invalid type: map, expected a string";
    let json = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}},"bindings":[{"profile":"p","sessions":{"ttl_s":600}}]}"#,
    );
    assert!(json.contains(wrong), "{json}");
    let yaml = serde_yaml::from_str::<PolicySpec>(
        "apiVersion: smg.policy/v1\nprofiles:\n  p: {pick: best}\nbindings:\n  - profile: p\n    sessions: {ttl_s: 600}\n",
    );
    let yaml = yaml.expect_err("a rule inside a binding").to_string();
    assert!(yaml.contains(wrong), "{yaml}");
}

#[test]
fn the_manual_preset_names_its_rule_and_a_pair_of_presets_writes_none() {
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    assert_eq!(manual.sessions.keys().collect::<Vec<_>>(), ["manual"]);
    assert_eq!(manual.bindings.len(), 1);
    assert_eq!(manual.bindings[0].sessions.as_deref(), Some("manual"));

    let pair = PolicySpec::pair_presets("manual", "manual").expect("a pair of presets");
    assert!(pair.sessions.is_empty());
    assert!(pair
        .bindings
        .iter()
        .all(|binding| binding.sessions.is_none()));
}

#[test]
fn a_digest_moves_with_a_rule_and_with_each_field_of_it() {
    let plain = spec_with_binding(r#"{"profile":"p"}"#);
    let spare = spec_with_spare("spare", BY_SESSION);
    assert_ne!(spare.digest(), plain.digest());
    let mut longer = spare.clone();
    longer.sessions.get_mut("spare").expect("the rule").ttl_s += 1;
    assert_ne!(longer.digest(), spare.digest());
}

#[test]
fn sessions_spec_rejects_retired_sticky_header_and_headers_keys() {
    for (key, value) in [
        ("sticky_header", r#""x-session-id""#),
        ("headers", r#"["x-session-id"]"#),
    ] {
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"pick":"best"}}}},"sessions":{{"sticky":{{"{key}":{value}}}}}}}"#
        );
        let refused = parse_error(&json);
        assert!(
            refused.contains(&format!("unknown field `{key}`")),
            "{key}: {refused}"
        );
    }
}

#[test]
fn a_binding_with_sessions_requires_view_routing_key() {
    let mut spec = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}},"sessions":{"sticky":{"ttl_s":600}},"bindings":[{"profile":"p","sessions":"sticky"}]}"#,
    );
    assert_eq!(
        spec.validate().err(),
        Some(SpecError::BadField {
            path: "bindings[0].sessions".into(),
            value: r#""sticky""#.into(),
            reason: "left out while the spec names no view.routing_key",
        })
    );
    spec.view.routing_key = Some(RoutingKeySpec::of(vec![KeySourceSpec {
        header: Some("x-session-id".into()),
        ..KeySourceSpec::default()
    }]));
    assert!(spec.validate().is_ok());
}

#[test]
fn the_manual_preset_places_its_key_in_view_routing_key() {
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    let routing_key = manual
        .view
        .routing_key
        .as_ref()
        .expect("manual preset defines view.routing_key");
    assert_eq!(
        routing_key.sources,
        vec![KeySourceSpec {
            header: Some(MANUAL_SESSION_HEADER.into()),
            ..KeySourceSpec::default()
        }]
    );
}
