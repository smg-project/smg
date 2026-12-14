//! The warnings a start gives of a supplied spec's overload blocks.

use smg_grand_central::document::{BindingSpec, OverloadSpec, PolicySpec};

use super::RouterConfig;
use crate::{
    app_context::AppContextBuilder,
    config::test_support::with_flag_limits,
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
};

fn warned(config: &RouterConfig, text: &str) -> Vec<String> {
    let logs = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(logs.clone());
    let _checked = AppContextBuilder::spec_checked(config, None).expect("the gateway starts");
    let lines = logs.lines().into_iter().map(|(_, line)| line);
    lines.filter(|line| line.contains(text)).collect()
}

/// A gateway that runs `document` alone.
fn supplied(document: PolicySpec) -> RouterConfig {
    RouterConfig {
        grand_central: true,
        policy_spec: Some(document),
        ..RouterConfig::default()
    }
}

#[test]
fn startup_names_supplied_overload_switches_in_one_warning() {
    let mut off = OverloadSpec::default();
    off.enabled = false;
    let on = OverloadSpec::default();
    for (first, last, paths) in [
        (None, None, [false, false]),
        (Some(on.clone()), None, [true, false]),
        (None, Some(off.clone()), [false, true]),
        (Some(off), Some(on), [true, true]),
    ] {
        let mut document = PolicySpec::preset("round_robin").expect("a preset");
        let mut named = document.bindings[0].clone();
        named.matcher.model = "m".into();
        named.overload = first;
        document.bindings[0].overload = last;
        document.bindings.insert(0, named);
        let lines = warned(&supplied(document), "gateway ignores bindings[");
        assert_eq!(lines.len(), usize::from(paths.contains(&true)), "{lines:?}");
        for (at, expected) in paths.into_iter().enumerate() {
            let path = format!("bindings[{at}].overload.enabled");
            assert_eq!(
                lines.iter().any(|line| line.contains(&path)),
                expected,
                "{lines:?}"
            );
        }
    }
}

#[test]
fn startup_names_a_refusal_no_load_limit_can_meet() {
    let mut block = OverloadSpec::default();
    block.shed_when_all_vetoed = true;
    let mut by_block = PolicySpec::preset("round_robin").expect("a preset");
    by_block.bindings[0].overload = Some(block);
    let by_profile = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "default": {
            "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
            "pick": "round-robin"
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default" }]
    });
    let by_profile: PolicySpec = serde_json::from_value(by_profile).expect("a spec");
    let mut implicit = by_profile.clone();
    implicit.bindings.clear();
    let mut steering = implicit.clone();
    steering
        .profiles
        .get_mut("default")
        .expect("profile")
        .filter = vec!["healthy".into(), "has-capacity".into()];
    for (document, expected) in [
        (implicit, Some("profiles.default")),
        (steering, None),
        (with_flag_limits(by_block.clone()), None),
        (by_block, Some("bindings[0]")),
        (with_flag_limits(by_profile.clone()), None),
        (by_profile, Some("bindings[0]")),
    ] {
        let named = warned(&supplied(document), "states no load limit");
        assert_eq!(named.len(), usize::from(expected.is_some()), "{named:?}");
        if let Some(path) = expected {
            assert!(named[0].contains(path), "{path}: {named:?}");
        }
    }
}

#[test]
fn startup_names_no_switch_of_the_spec_its_flags_build() {
    let config = RouterConfig {
        grand_central: true,
        worker_overload_protection: false,
        ..RouterConfig::default()
    };
    let document = config.policy_document_in_force().expect("the flags' spec");
    let off = |binding: &BindingSpec| {
        binding
            .overload
            .as_ref()
            .is_some_and(|block| !block.enabled)
    };
    assert!(document.bindings.iter().all(off), "{:?}", document.bindings);
    assert!(warned(&config, "overload.").is_empty());
}
