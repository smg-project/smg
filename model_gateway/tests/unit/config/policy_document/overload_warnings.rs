use smg_grand_central::document::{BindingSpec, OverloadSpec, PolicySpec};

use super::{PolicyConfig, RouterConfig};
use crate::{
    app_context::AppContextBuilder,
    config::test_support::{with_flag_limits, with_limits},
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
};

fn warned(config: &RouterConfig, text: &str) -> Vec<String> {
    let logs = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(logs.clone());
    let _checked = AppContextBuilder::spec_checked(config, None).expect("the gateway starts");
    let lines = logs.lines().into_iter().map(|(_, line)| line);
    lines.filter(|line| line.contains(text)).collect()
}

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
fn startup_omits_ignored_overload_switch_warning_under_a_controller() {
    let mut off = OverloadSpec::default();
    off.enabled = false;
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.bindings[0].overload = Some(off);
    let mut config = supplied(document);
    config.grand_central_address = Some("http://127.0.0.1:50051".to_owned());
    let lines = warned(&config, "gateway ignores bindings[");
    assert!(
        lines.is_empty(),
        "follower honors overload.enabled and must not emit ignored-switch warning: {lines:?}"
    );
}

#[test]
fn startup_names_overload_steering_without_a_load_limit() {
    let explicit = PolicySpec::preset("round_robin").expect("a preset");
    let mut implicit = explicit.clone();
    implicit.bindings.clear();
    for (document, path) in [
        (explicit.clone(), "bindings[0]"),
        (implicit, "profiles.round_robin"),
    ] {
        let lines = warned(&supplied(document), "states no load limit");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains(path), "{lines:?}");
    }
    let stated = RouterConfig {
        worker_overload_stated: (true, true),
        ..RouterConfig::default()
    };
    let limited = with_limits(explicit, &stated);
    assert!(warned(&supplied(limited), "states no load limit").is_empty());
}

#[test]
fn startup_names_the_pair_role_its_admission_leaves_without_a_load_limit() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("a pair");
    let mut pair = with_flag_limits(pair);
    for admission in pair.admissions.values_mut() {
        admission.load_limits.remove("decode");
    }
    let lines = warned(&supplied(pair), "states no load limit");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("bindings[0]"), "{lines:?}");
    assert!(lines[0].contains("load_limits.decode"), "{lines:?}");
}

#[test]
fn a_bare_filter_inherits_only_its_own_live_or_shadow_refusal() {
    use serde_json::json;

    for (prefill, decode, mut binding, missing) in [
        ("refuse", "bare", json!({}), true),
        ("bare", "bare", json!({}), false),
        ("refuse", "healthy", json!({}), false),
        ("bare", "bare", json!({"override": "allowed"}), true),
        (
            "bare",
            "bare",
            json!({"canary": {"profile": {"prefill": "refuse", "decode": "healthy"}, "percent": 5}}),
            true,
        ),
        (
            "bare",
            "bare",
            json!({"compare": {"prefill": "refuse"}}),
            true,
        ),
        (
            "refuse",
            "healthy",
            json!({"compare": {"decode": "bare"}}),
            true,
        ),
        (
            "bare",
            "bare",
            json!({"compare": {"prefill": "refuse", "decode": "healthy"}}),
            false,
        ),
    ] {
        binding["plan"] = json!("pd-pair");
        binding["profile"] = json!({ "prefill": prefill, "decode": decode });
        binding["admission"] = json!("partial");
        let document = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "healthy": { "filter": ["healthy"], "pick": "round-robin" },
                "bare": { "filter": ["healthy", "has-capacity"], "pick": "round-robin" },
                "refuse": {
                    "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                    "pick": "round-robin"
                }
            },
            "admissions": { "partial": { "load_limits": {
                "prefill": [{ "limit": 8, "metrics": [{ "name": "load.queued" }] }]
            } } },
            "bindings": [binding]
        });
        let spec = serde_json::from_value(document).expect("a pair");
        let lines = warned(&supplied(spec), "states no load limit");
        assert_eq!(lines.len(), usize::from(missing), "{binding}: {lines:?}");
        for line in lines {
            assert!(line.contains("load_limits.decode"), "{binding}: {line}");
        }
    }
}

#[test]
fn startup_names_a_shadow_refusal_without_a_load_limit() {
    let document = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "live": { "filter": ["healthy"], "pick": "round-robin" },
            "shadow": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "bindings": [{ "profile": "live", "compare": "shadow" }]
    });
    let document = serde_json::from_value(document).expect("a spec");
    let lines = warned(&supplied(document), "states no load limit");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("bindings[0]"), "{lines:?}");
}

#[test]
fn startup_names_overload_steering_in_a_profile_a_request_can_name() {
    let document = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "live": { "filter": ["healthy"], "pick": "round-robin" },
            "steer": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "bindings": [{ "profile": "live", "override": "allowed" }]
    });
    let document = serde_json::from_value(document).expect("a spec");
    let lines = warned(&supplied(document), "states no load limit");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("bindings[0]"), "{lines:?}");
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
    let mut shed_only = by_block.clone();
    shed_only.bindings[0]
        .overload
        .as_mut()
        .expect("a block")
        .enabled = false;
    let mut refuse_only = by_profile.clone();
    let mut off = OverloadSpec::default();
    off.enabled = false;
    refuse_only.bindings[0].overload = Some(off);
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
        (shed_only, Some("bindings[0]")),
        (refuse_only, Some("bindings[0]")),
        (
            with_limits(
                by_block.clone(),
                &RouterConfig {
                    worker_overload_stated: (true, true),
                    ..RouterConfig::default()
                },
            ),
            None,
        ),
        (by_block, Some("bindings[0]")),
        (
            with_limits(
                by_profile.clone(),
                &RouterConfig {
                    worker_overload_stated: (true, true),
                    ..RouterConfig::default()
                },
            ),
            None,
        ),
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
fn printing_with_protection_off_and_loading_the_print_warns_only_about_the_switch() {
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        grand_central: true,
        ..RouterConfig::default()
    };
    let disabled = RouterConfig {
        worker_overload_protection: false,
        ..config.clone()
    };
    let off = |binding: &BindingSpec| {
        binding
            .overload
            .as_ref()
            .is_some_and(|block| !block.enabled)
    };
    for settings in [disabled, config.unreported()] {
        let document = settings
            .policy_document_in_force()
            .expect("the flags' spec");
        assert!(document.bindings.iter().all(off), "{:?}", document.bindings);
        assert!(warned(&settings, "Grand Central:").is_empty());
        let lines = warned(&supplied(document), "Grand Central:");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].ends_with("gateway ignores bindings[0].overload.enabled"),
            "{lines:?}"
        );
    }
}

#[test]
fn generated_shed_without_limits_warns_at_startup() {
    let shed_only = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        grand_central: true,
        worker_overload_shed: true,
        ..RouterConfig::default()
    };
    let lines = warned(&shed_only, "--worker-overload-shed");
    assert_eq!(lines.len(), 1, "{lines:?}");
    for expected in [
        "--worker-overload-protection",
        "--worker-overload-waiting-requests",
        "--worker-overload-token-usage",
    ] {
        assert!(lines[0].contains(expected), "{expected}: {lines:?}");
    }

    let stated = RouterConfig {
        worker_overload_stated: (true, false),
        ..shed_only.clone()
    };
    assert!(warned(&stated, "Grand Central:").is_empty());

    let pure_pair = RouterConfig {
        connection_mode: smg_worker::worker::ConnectionMode::Grpc,
        mode: crate::config::RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        ..shed_only.clone()
    };
    assert!(warned(&pure_pair, "Grand Central:").is_empty());

    let http_pair = RouterConfig {
        connection_mode: smg_worker::worker::ConnectionMode::Http,
        ..pure_pair
    };
    assert!(
        warned(&http_pair, "Grand Central:").is_empty(),
        "HTTP PD without IGW keeps defaults on its prefill token-count binding and must not warn"
    );

    let disabled_shed = RouterConfig {
        worker_overload_protection: false,
        ..shed_only
    };
    let disabled_lines = warned(&disabled_shed, "--worker-overload-shed");
    assert_eq!(disabled_lines.len(), 1, "{disabled_lines:?}");
    assert!(
        disabled_lines[0].contains("--disable-worker-overload-protection"),
        "{disabled_lines:?}"
    );
}
