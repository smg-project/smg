use super::*;

fn rule(text: &str) -> NameRule {
    text.parse().expect("a rule")
}

#[test]
fn a_text_is_an_exact_name_a_prefix_or_a_pattern_with_a_model() {
    assert_eq!(
        rule("spiffe://example/router"),
        NameRule::Exact("spiffe://example/router".to_owned())
    );
    assert_eq!(
        rule("spiffe://example/engine/*"),
        NameRule::Prefix("spiffe://example/engine/".to_owned())
    );
    assert_eq!(
        rule("spiffe://example/engine/{model}"),
        NameRule::Model {
            before: "spiffe://example/engine/".to_owned(),
            after: String::new(),
        }
    );
    for text in [
        "spiffe://example/router",
        "spiffe://example/engine/*",
        "spiffe://example/engine/{model}",
        "spiffe://example/engine/{model}/v1",
    ] {
        assert_eq!(rule(text).to_string(), text);
    }
}

#[test]
fn a_text_that_would_admit_every_name_is_no_rule() {
    assert_eq!("".parse::<NameRule>(), Err(NameRuleError::Empty));
    for text in ["*", "spiffe://*/router", "spiffe://example/**"] {
        assert_eq!(
            text.parse::<NameRule>(),
            Err(NameRuleError::Star(text.to_owned())),
            "{text}"
        );
    }
    for text in [
        "{model}",
        "spiffe://example/{model}/{model}",
        "spiffe://example/{model}*",
    ] {
        assert_eq!(
            text.parse::<NameRule>(),
            Err(NameRuleError::Model(text.to_owned())),
            "{text}"
        );
    }
}

#[test]
fn an_exact_name_admits_that_name_alone() {
    let router = rule("spiffe://example/router");
    assert_eq!(router.admits("spiffe://example/router"), Some(None));
    assert_eq!(router.admits("spiffe://example/router-plain"), None);
    assert_eq!(router.admits("spiffe://example/route"), None);
    assert_eq!(router.admits("SPIFFE://example/router"), None);
}

#[test]
fn a_prefix_admits_every_name_that_starts_with_it() {
    let engines = rule("spiffe://example/engine/*");
    assert_eq!(engines.admits("spiffe://example/engine/a"), Some(None));
    assert_eq!(engines.admits("spiffe://example/engine/"), Some(None));
    assert_eq!(engines.admits("spiffe://example/engines"), None);
    assert_eq!(engines.admits("spiffe://other/engine/a"), None);
}

#[test]
fn a_pattern_admits_a_name_with_a_model_and_reads_the_model() {
    let engines = rule("spiffe://example/engine/{model}");
    assert_eq!(
        engines.admits("spiffe://example/engine/org/model-a"),
        Some(Some("org/model-a"))
    );
    assert_eq!(engines.admits("spiffe://example/engine/"), None);
    assert_eq!(engines.admits("spiffe://example/router"), None);

    let versioned = rule("spiffe://example/engine/{model}/v1");
    assert_eq!(
        versioned.admits("spiffe://example/engine/model-a/v1"),
        Some(Some("model-a"))
    );
    assert_eq!(versioned.admits("spiffe://example/engine/model-a/v2"), None);
    assert_eq!(versioned.admits("spiffe://example/engine//v1"), None);
}

#[test]
fn names_ask_for_exactly_one_uri_name_that_passes_a_rule() {
    let names = Names::one_of(["spiffe://example/router", "spiffe://example/engine/{model}"])
        .expect("names");
    let one = |name: &str| vec![name.to_owned()];
    assert_eq!(
        names.admit(one("spiffe://example/router")),
        Some((Some("spiffe://example/router".to_owned()), None))
    );
    assert_eq!(
        names.admit(one("spiffe://example/engine/m")),
        Some((
            Some("spiffe://example/engine/m".to_owned()),
            Some("m".to_owned())
        ))
    );
    assert_eq!(names.admit(one("spiffe://example/gateway")), None);
    assert_eq!(names.admit(Vec::new()), None);
    assert_eq!(
        names.admit(vec![
            "spiffe://example/router".to_owned(),
            "spiffe://example/gateway".to_owned()
        ]),
        None,
        "a certificate with two names has no one name to hold to a rule"
    );
}

/// A list may hold a prefix and a pattern that one name passes both. The
/// name holds the pattern's model whichever of the two is listed first: a
/// prefix ahead of the pattern must not leave the peer with no model, and
/// so with no check of the model it serves.
#[test]
fn a_name_holds_the_model_of_a_pattern_wherever_the_pattern_stands() {
    let engine = "spiffe://example/engine/llama";
    for rules in [
        ["spiffe://example/*", "spiffe://example/engine/{model}"],
        ["spiffe://example/engine/{model}", "spiffe://example/*"],
    ] {
        let names = Names::one_of(rules).expect("rules");
        assert_eq!(
            names.admit(vec![engine.to_owned()]),
            Some((Some(engine.to_owned()), Some("llama".to_owned()))),
            "{rules:?}"
        );
        // A name that passes the prefix alone holds no model.
        let router = "spiffe://example/router";
        assert_eq!(
            names.admit(vec![router.to_owned()]),
            Some((Some(router.to_owned()), None)),
            "{rules:?}"
        );
    }

    // Of two patterns a name passes, the first in the list reads the model.
    let names = Names::one_of([
        "spiffe://example/engine/{model}",
        "spiffe://example/{model}",
    ])
    .expect("rules");
    assert_eq!(
        names.admit(vec![engine.to_owned()]),
        Some((Some(engine.to_owned()), Some("llama".to_owned())))
    );
}

#[test]
fn an_empty_list_of_names_admits_nobody_and_any_admits_all() {
    let nobody = Names::OneOf(Vec::new());
    assert_eq!(
        nobody.admit(vec!["spiffe://example/router".to_owned()]),
        None
    );
    assert_eq!(Names::Any.admit(Vec::new()), Some((None, None)));
    assert_eq!(
        Names::Any.admit(vec!["spiffe://example/router".to_owned()]),
        Some((Some("spiffe://example/router".to_owned()), None))
    );
}
