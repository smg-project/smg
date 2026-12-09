//! Cases of the document's `sessions` block: sticky rules written once,
//! each under a name, and the bindings that name them.

use super::*;

/// A sound rule that reads the header the binding tests allow.
const BY_SESSION: &str = r#"{"sticky_header":"x-session-id"}"#;

/// The binding tests' document with one binding under the profile `p`, and
/// `rule` written under `name`. No binding names the rule.
fn spec_with_spare(name: &str, rule: &str) -> PolicySpec {
    let mut spec = spec_with_binding(r#"{"profile":"p"}"#);
    let rule = serde_json::from_str(rule).expect("a well-formed rule");
    spec.sessions.insert(name.to_owned(), rule);
    spec
}

/// A binding names a rule the document lists. A name the document does not
/// list is refused at the binding's own key, by the name.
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

/// A rule's name is written as a signal's: a lower-case letter, then
/// lower-case letters, digits and underscores, 63 bytes at most. Any other
/// name is refused at the block by the name, though no binding names it.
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

/// A rule no binding names is checked for its shape as any rule is, and
/// pins nothing: the document asks of a request what it asks with no rule.
#[test]
fn a_rule_no_binding_names_is_checked_for_its_shape_and_pins_nothing() {
    let unswept = spec_with_spare("spare", r#"{"sticky_header":"x-session-id","ttl_s":0}"#);
    assert_eq!(bad_field(&unswept), "sessions.spare.ttl_s");
    let unread = spec_with_spare("spare", r#"{"sticky_header":"x-other"}"#);
    assert_eq!(
        unread.validate().err(),
        Some(SpecError::HeaderNotAllowed {
            path: "sessions.spare.sticky_header".into(),
            name: "x-other".into()
        })
    );

    // Its whole shape is the rule's own: a sweep for ever under a finite
    // idle time, a side of another word, and a header of no name's form
    // where the rule writes no sticky header.
    for (rule, field) in [
        (
            r#"{"sticky_header":"x-session-id","sweep_s":4294967295}"#,
            "sweep_s",
        ),
        (
            r#"{"sticky_header":"x-session-id","sides":["encode"]}"#,
            "sides",
        ),
        (r#"{"headers":["Bad Header"]}"#, "headers[0]"),
        (r#"{"headers":["x-session-id"]}"#, "headers"),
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

/// Several bindings may name one rule: the document writes it once, and
/// each of them follows it.
#[test]
fn two_bindings_follow_the_one_rule_they_name() {
    let both = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id"]},"profiles":{"p":{"pick":"best"}},
            "sessions":{"sticky":{"sticky_header":"x-session-id","ttl_s":600}},
            "bindings":[{"match":{"model":"code/*"},"profile":"p","sessions":"sticky"},
                        {"match":{"model":"*"},"profile":"p","sessions":"sticky"}]}"#,
    );
    assert_eq!(both.rule(0), both.rule(1));
    assert!(both.rule(1).is_some_and(|rule| rule.ttl_s == 600));
    let built = both.validate().expect("one rule under two bindings");
    assert!(built.needs().headers && built.needs().session_in_flight);
}

/// A binding's `sessions` is a rule's name. The reader refuses a rule
/// written there, in JSON and in YAML.
#[test]
fn a_rule_written_inside_a_binding_is_refused_by_the_reader() {
    let wrong = "invalid type: map, expected a string";
    let json = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}},"bindings":[{"profile":"p","sessions":{"sticky_header":"x-session-id"}}]}"#,
    );
    assert!(json.contains(wrong), "{json}");
    let yaml = serde_yaml::from_str::<PolicySpec>(
        "apiVersion: smg.policy/v1\nprofiles:\n  p: {pick: best}\nbindings:\n  - profile: p\n    sessions: {sticky_header: x-session-id}\n",
    );
    let yaml = yaml.expect_err("a rule inside a binding").to_string();
    assert!(yaml.contains(wrong), "{yaml}");
}

/// The `manual` preset writes its rule under its own name, and its one
/// binding names it. A pair of presets writes no rule and names none.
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

/// The block is in the digest: a rule no binding names moves it, and so
/// does a field of a rule.
#[test]
fn a_digest_moves_with_a_rule_and_with_each_field_of_it() {
    let plain = spec_with_binding(r#"{"profile":"p"}"#);
    let spare = spec_with_spare("spare", BY_SESSION);
    assert_ne!(spare.digest(), plain.digest());
    let mut longer = spare.clone();
    longer.sessions.get_mut("spare").expect("the rule").ttl_s += 1;
    assert_ne!(longer.digest(), spare.digest());
}
