//! Report age warnings at gateway startup.

use serde_json::json;
use tracing::Level;

use super::RouterConfig;
use crate::{
    app_context::AppContextBuilder,
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
};

fn gateway(age_ms: u64) -> RouterConfig {
    let document = json!({
        "apiVersion": "smg.policy/v1",
        "view": { "max_report_age_ms": age_ms },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
                        {
                            "limit": 4,
                            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }]
                        },
                        { "limit": 4, "metrics": [{ "name": "load.running" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    });
    RouterConfig {
        grand_central: true,
        policy_spec: Some(serde_json::from_value(document).expect("a policy spec")),
        ..RouterConfig::default()
    }
}

fn warnings(config: &RouterConfig, refusal: Option<&str>) -> Vec<String> {
    let logs = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(logs.clone());
    let checked = AppContextBuilder::spec_checked(config, None);
    if let Some(field) = refusal {
        let reason = checked.expect_err("the gateway refuses the supplied settings");
        assert!(reason.contains(field), "{reason}");
    } else {
        let (spec, _, _) = checked.expect("the gateway accepts it");
        assert!(spec.is_some(), "the gateway loads the supplied spec");
    }
    logs.lines()
        .into_iter()
        .filter(|(_, line)| line.contains("view.max_report_age_ms"))
        .map(|(level, line)| {
            assert_eq!(level, Level::WARN, "{line}");
            line
        })
        .collect()
}

#[test]
fn hosted_policy_accepts_a_short_report_age_without_warning() {
    let config = gateway(5_000);
    let document = config.policy_spec.as_ref().expect("a supplied spec");
    let logs = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(logs.clone());
    config
        .hosted_policy(document, &config.stage_table(None))
        .expect("the document is valid");
    let lines = logs.lines();
    assert!(lines.is_empty(), "{lines:?}");
}

#[test]
fn startup_warns_once_per_affected_limit_with_both_values() {
    let lines = warnings(&gateway(5_000), None);
    assert_eq!(lines.len(), 2, "{lines:?}");
    for (index, line) in [1, 2].into_iter().zip(lines) {
        let path = format!("admissions.batch.load_limits.single[{index}]");
        assert!(line.contains(&path), "{line}");
        assert!(line.contains("view.max_report_age_ms (5000 ms)"), "{line}");
        assert!(
            line.contains("default load poll interval of 10000 ms"),
            "{line}"
        );
        assert!(line.contains("worker group overrides"), "{line}");
        assert!(line.contains("longest gap between reports"), "{line}");
    }
}

#[test]
fn startup_uses_seconds_unless_milliseconds_override_them() {
    let millis = |age_ms| RouterConfig {
        load_monitor_interval_ms: Some(250),
        ..gateway(age_ms)
    };
    let seconds = RouterConfig {
        load_monitor_interval_secs: 12,
        ..gateway(12_000)
    };
    assert!(warnings(&millis(251), None).is_empty());
    for (config, poll_ms) in [(millis(250), 250), (seconds, 12_000)] {
        let lines = warnings(&config, None);
        let interval = format!("poll interval of {poll_ms} ms");
        assert_eq!(lines.len(), 2, "{interval}: {lines:?}");
        assert!(
            lines.iter().all(|line| line.contains(&interval)),
            "{lines:?}"
        );
    }
}

#[test]
fn only_a_standalone_gateway_that_accepts_the_spec_warns_about_report_age() {
    let follower = RouterConfig {
        grand_central_address: Some("127.0.0.1:30100".to_owned()),
        ..gateway(10_000)
    };
    let refused = RouterConfig {
        worker_overload_waiting_requests: None,
        worker_overload_token_usage: None,
        ..gateway(10_000)
    };
    for (config, refusal, count) in [
        (gateway(10_000), None, 2),
        (gateway(10_001), None, 0),
        (follower, None, 0),
        (refused, Some("worker_overload_waiting_requests"), 0),
    ] {
        let lines = warnings(&config, refusal);
        assert_eq!(lines.len(), count, "{lines:?}");
    }
}

/// A supplied spec that switches a binding's overload block off starts, and
/// the start names the switch, which no gateway reads.
#[test]
fn startup_names_an_overload_switch_no_gateway_reads() {
    let mut config = gateway(30_000);
    let document = config.policy_spec.as_mut().expect("a supplied spec");
    let mut block = smg_grand_central::document::OverloadSpec::default();
    block.enabled = false;
    document.bindings[0].overload = Some(block);
    let logs = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(logs.clone());
    let checked = AppContextBuilder::spec_checked(&config, None);
    assert!(checked.is_ok(), "the gateway accepts the spec");
    let named: Vec<_> = logs
        .lines()
        .into_iter()
        .filter(|(_, line)| line.contains("bindings[0].overload.enabled is read by no gateway"))
        .collect();
    assert_eq!(named.len(), 1, "{named:?}");
}
