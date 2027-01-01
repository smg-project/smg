use std::collections::BTreeMap;

use k8s_openapi::apimachinery::pkg::apis::meta::v1::{LabelSelector, LabelSelectorRequirement};

use super::*;
use crate::testing::make_labeled_pod;

fn labels(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn expression(key: &str, operator: &str, values: Option<&[&str]>) -> LabelSelectorRequirement {
    LabelSelectorRequirement {
        key: key.to_string(),
        operator: operator.to_string(),
        values: values.map(|values| values.iter().map(|v| v.to_string()).collect()),
    }
}

fn selector(
    match_labels: &[(&str, &str)],
    expressions: Vec<LabelSelectorRequirement>,
) -> LabelSelector {
    LabelSelector {
        match_labels: (!match_labels.is_empty()).then(|| labels(match_labels)),
        match_expressions: (!expressions.is_empty()).then_some(expressions),
    }
}

fn matcher(
    match_labels: &[(&str, &str)],
    expressions: Vec<LabelSelectorRequirement>,
) -> LabelSelectorMatcher {
    LabelSelectorMatcher::new(&selector(match_labels, expressions)).unwrap()
}

#[test]
fn match_labels_must_all_be_present_with_their_values() {
    let m = matcher(&[("app", "vllm"), ("tier", "gpu")], Vec::new());
    assert!(m.matches(&labels(&[("app", "vllm"), ("tier", "gpu"), ("x", "y")])));
    assert!(!m.matches(&labels(&[("app", "vllm")])));
    assert!(!m.matches(&labels(&[("app", "vllm"), ("tier", "cpu")])));
    assert!(!m.matches_optional(None));
}

#[test]
fn in_needs_the_key_with_one_of_the_values() {
    let m = matcher(
        &[],
        vec![expression("track", "In", Some(&["stable", "canary"]))],
    );
    assert!(m.matches(&labels(&[("track", "stable")])));
    assert!(m.matches(&labels(&[("track", "canary")])));
    assert!(!m.matches(&labels(&[("track", "dev")])));
    assert!(!m.matches(&labels(&[])));
}

#[test]
fn not_in_holds_when_the_key_is_absent_or_its_value_is_not_listed() {
    let m = matcher(&[], vec![expression("track", "NotIn", Some(&["canary"]))]);
    assert!(m.matches(&labels(&[("track", "stable")])));
    assert!(m.matches(&labels(&[])));
    assert!(m.matches_optional(None));
    assert!(!m.matches(&labels(&[("track", "canary")])));
}

#[test]
fn exists_and_does_not_exist_read_the_key_alone() {
    let exists = matcher(&[], vec![expression("gpu", "Exists", None)]);
    assert!(exists.matches(&labels(&[("gpu", "")])));
    assert!(!exists.matches(&labels(&[])));

    let absent = matcher(&[], vec![expression("gpu", "DoesNotExist", Some(&[]))]);
    assert!(absent.matches(&labels(&[])));
    assert!(absent.matches_optional(None));
    assert!(!absent.matches(&labels(&[("gpu", "a100")])));
}

#[test]
fn pairs_and_expressions_must_all_hold() {
    let m = matcher(
        &[("app", "llama")],
        vec![
            expression("track", "In", Some(&["stable"])),
            expression("draining", "DoesNotExist", None),
        ],
    );
    assert!(m.matches(&labels(&[("app", "llama"), ("track", "stable")])));
    assert!(!m.matches(&labels(&[("app", "llama"), ("track", "canary")])));
    assert!(!m.matches(&labels(&[
        ("app", "llama"),
        ("track", "stable"),
        ("draining", "true")
    ])));
    assert!(!m.matches(&labels(&[("track", "stable")])));
}

#[test]
fn a_leader_worker_set_pool_selects_its_leaders_alone() {
    const INDEX: &str = "leaderworkerset.sigs.k8s.io/worker-index";
    let m = matcher(&[("app", "deepseek"), (INDEX, "0")], Vec::new());
    let leader = make_labeled_pod("lws-0", "10.0.0.1", &[("app", "deepseek"), (INDEX, "0")]);
    let follower = make_labeled_pod("lws-0-1", "10.0.0.2", &[("app", "deepseek"), (INDEX, "1")]);
    assert!(m.matches_pod(&leader));
    assert!(!m.matches_pod(&follower));

    let by_expression = matcher(
        &[("app", "deepseek")],
        vec![expression(INDEX, "In", Some(&["0"]))],
    );
    assert!(by_expression.matches_pod(&leader));
    assert!(!by_expression.matches_pod(&follower));
}

#[test]
fn an_empty_selector_matches_everything_and_says_so() {
    let m = LabelSelectorMatcher::new(&LabelSelector::default()).unwrap();
    assert!(m.is_empty());
    assert!(m.matches(&labels(&[])));
    assert!(m.matches_optional(None));
    assert!(!matcher(&[("a", "b")], Vec::new()).is_empty());
}

#[test]
fn a_selector_the_api_server_would_refuse_is_refused() {
    let refused = |expr| LabelSelectorMatcher::new(&selector(&[], vec![expr])).unwrap_err();
    assert!(matches!(
        refused(expression("k", "Gt", Some(&["1"]))),
        LabelSelectorError::UnknownOperator { .. }
    ));
    assert!(matches!(
        refused(expression("k", "in", Some(&["1"]))),
        LabelSelectorError::UnknownOperator { .. }
    ));
    assert!(matches!(
        refused(expression("k", "In", None)),
        LabelSelectorError::MissingValues { .. }
    ));
    assert!(matches!(
        refused(expression("k", "NotIn", Some(&[]))),
        LabelSelectorError::MissingValues { .. }
    ));
    assert!(matches!(
        refused(expression("k", "Exists", Some(&["v"]))),
        LabelSelectorError::UnexpectedValues { .. }
    ));
    assert!(matches!(
        refused(expression("", "Exists", None)),
        LabelSelectorError::EmptyKey
    ));
    assert_eq!(
        LabelSelectorMatcher::new(&selector(&[("", "v")], Vec::new())),
        Err(LabelSelectorError::EmptyKey)
    );
    assert!(refused(expression("k", "Gt", Some(&["1"])))
        .to_string()
        .contains("unknown operator"));
}

#[test]
fn a_selector_renders_in_the_query_syntax() {
    let m = matcher(
        &[("tier", "gpu"), ("app", "vllm")],
        vec![
            expression("track", "In", Some(&["stable", "canary", "stable"])),
            expression("zone", "NotIn", Some(&["b"])),
            expression("gpu", "Exists", None),
            expression("draining", "DoesNotExist", None),
        ],
    );
    assert_eq!(
        m.to_string(),
        "app=vllm,tier=gpu,track in (canary,stable),zone notin (b),gpu,!draining"
    );
    assert_eq!(
        LabelSelectorMatcher::new(&LabelSelector::default())
            .unwrap()
            .to_string(),
        ""
    );
}

#[test]
fn a_label_map_compiles_to_the_same_matcher_as_match_labels() {
    let from_map = LabelSelectorMatcher::from_match_labels([("b", "2"), ("a", "1")]).unwrap();
    assert_eq!(from_map, matcher(&[("a", "1"), ("b", "2")], Vec::new()));
    assert_eq!(
        LabelSelectorMatcher::try_from(&selector(&[("a", "1"), ("b", "2")], Vec::new())),
        Ok(from_map)
    );
    assert!(LabelSelectorMatcher::from_match_labels::<&str, &str>([])
        .unwrap()
        .is_empty());
}

#[test]
fn invalid_kubernetes_label_keys_and_values_are_rejected() {
    let overlong_name = "a".repeat(64);
    let overlong_prefix = format!("{}/name", "a".repeat(254));
    let invalid_keys = [
        "a=b",
        "!foo",
        "foo bar",
        "a,b",
        "-foo",
        "foo-",
        "_foo",
        "foo_",
        ".foo",
        "foo.",
        "/name",
        "example.com/",
        "a/b/c",
        "Example.com/name",
        "a..b/name",
        "-a.b/name",
        "a.b-/name",
        "a_b.com/name",
        overlong_name.as_str(),
        overlong_prefix.as_str(),
    ];
    for key in invalid_keys {
        assert_eq!(
            LabelSelectorMatcher::new(&selector(&[(key, "ok")], Vec::new())),
            Err(LabelSelectorError::InvalidKey {
                key: key.to_string()
            }),
            "matchLabels should reject key {key:?}"
        );
        assert_eq!(
            LabelSelectorMatcher::new(&selector(&[], vec![expression(key, "Exists", None)])),
            Err(LabelSelectorError::InvalidKey {
                key: key.to_string()
            }),
            "matchExpressions should reject key {key:?}"
        );
        assert_eq!(
            LabelSelectorMatcher::from_match_labels([(key, "ok")]),
            Err(LabelSelectorError::InvalidKey {
                key: key.to_string()
            }),
            "from_match_labels should reject key {key:?}"
        );
    }

    assert_eq!(
        LabelSelectorMatcher::from_match_labels([("", "v")]),
        Err(LabelSelectorError::EmptyKey)
    );

    let invalid_values = [
        "vllm,tier=gpu",
        "a=b",
        "!foo",
        "with space",
        "-leading",
        "trailing-",
        "_leading",
        "trailing_",
        ".leading",
        "trailing.",
        "a/b",
        overlong_name.as_str(),
    ];
    for value in invalid_values {
        assert_eq!(
            LabelSelectorMatcher::new(&selector(&[("app", value)], Vec::new())),
            Err(LabelSelectorError::InvalidValue {
                key: "app".to_string(),
                value: value.to_string(),
            }),
            "matchLabels should reject value {value:?}"
        );
        assert_eq!(
            LabelSelectorMatcher::new(&selector(
                &[],
                vec![expression("app", "In", Some(&["valid", value]))]
            )),
            Err(LabelSelectorError::InvalidValue {
                key: "app".to_string(),
                value: value.to_string(),
            }),
            "In expression should reject value {value:?}"
        );
        assert_eq!(
            LabelSelectorMatcher::new(&selector(
                &[],
                vec![expression("app", "NotIn", Some(&[value]))]
            )),
            Err(LabelSelectorError::InvalidValue {
                key: "app".to_string(),
                value: value.to_string(),
            }),
            "NotIn expression should reject value {value:?}"
        );
        assert_eq!(
            LabelSelectorMatcher::from_match_labels([("app", value)]),
            Err(LabelSelectorError::InvalidValue {
                key: "app".to_string(),
                value: value.to_string(),
            }),
            "from_match_labels should reject value {value:?}"
        );
    }

    let max_name = "a".repeat(63);
    let max_prefix = format!(
        "{}.{}.{}.{}",
        "a".repeat(62),
        "b".repeat(62),
        "c".repeat(62),
        "d".repeat(64)
    );
    assert_eq!(max_prefix.len(), 253);
    let max_key = format!("{max_prefix}/{max_name}");
    let valid = LabelSelectorMatcher::from_match_labels([
        (max_key.as_str(), max_name.as_str()),
        ("example.com/My_Label-1.0", ""),
    ])
    .unwrap();
    assert!(valid.matches(&labels(&[
        (max_key.as_str(), max_name.as_str()),
        ("example.com/My_Label-1.0", ""),
    ])));
    let expr_empty_val =
        LabelSelectorMatcher::new(&selector(&[], vec![expression("app", "In", Some(&[""]))]))
            .unwrap();
    assert!(expr_empty_val.matches(&labels(&[("app", "")])));
}

#[test]
fn display_formats_every_requirement_variant_across_empty_single_and_multi_value_sets() {
    use std::fmt::Write as _;

    let cases = [
        (
            LabelSelectorMatcher {
                requirements: Vec::new(),
            },
            "",
        ),
        (matcher(&[("app", "vllm")], Vec::new()), "app=vllm"),
        (matcher(&[("app", "")], Vec::new()), "app="),
        (
            LabelSelectorMatcher {
                requirements: vec![Requirement::In("env".into(), BTreeSet::new())],
            },
            "env in ()",
        ),
        (
            matcher(&[], vec![expression("env", "In", Some(&["prod"]))]),
            "env in (prod)",
        ),
        (
            matcher(
                &[],
                vec![expression("env", "In", Some(&["stage", "dev", "prod"]))],
            ),
            "env in (dev,prod,stage)",
        ),
        (
            LabelSelectorMatcher {
                requirements: vec![Requirement::NotIn("zone".into(), BTreeSet::new())],
            },
            "zone notin ()",
        ),
        (
            matcher(&[], vec![expression("zone", "NotIn", Some(&["a"]))]),
            "zone notin (a)",
        ),
        (
            matcher(
                &[],
                vec![expression("zone", "NotIn", Some(&["c", "a", "b"]))],
            ),
            "zone notin (a,b,c)",
        ),
        (matcher(&[], vec![expression("gpu", "Exists", None)]), "gpu"),
        (
            matcher(&[], vec![expression("draining", "DoesNotExist", None)]),
            "!draining",
        ),
        (
            matcher(
                &[("b", "2"), ("a", "1")],
                vec![
                    expression("env", "In", Some(&["prod", "canary", "alpha"])),
                    expression("zone", "NotIn", Some(&["z", "x", "y"])),
                    expression("gpu", "Exists", None),
                    expression("draining", "DoesNotExist", None),
                ],
            ),
            "a=1,b=2,env in (alpha,canary,prod),zone notin (x,y,z),gpu,!draining",
        ),
    ];

    let mut buf = String::with_capacity(256);
    for (selector_matcher, expected) in cases {
        buf.clear();
        write!(buf, "{selector_matcher}").expect("writing to String is infallible");
        assert_eq!(buf, expected);
        assert_eq!(selector_matcher.to_string(), expected);
    }
    assert_eq!(buf.capacity(), 256);
}
