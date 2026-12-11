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
                "load_limits": [
                    { "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
                    { "used": { "load.queued": 1, "sent.requests": 1 }, "capacity_per_worker": 4 },
                    { "used": { "load.running": 1 }, "capacity_per_worker": 4 }
                ],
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

fn warnings(config: &RouterConfig) -> Vec<String> {
    let logs = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(logs.clone());
    let (spec, _) = AppContextBuilder::spec_checked(config, None).expect("the gateway accepts it");
    assert!(spec.is_some(), "the gateway loads the supplied spec");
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
fn startup_warns_once_per_affected_limit_with_both_values() {
    let lines = warnings(&gateway(5_000));
    assert_eq!(lines.len(), 2, "{lines:?}");
    for (index, line) in [1, 2].into_iter().zip(lines) {
        let path = format!("admissions.batch.load_limits[{index}]");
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
    assert!(warnings(&millis(251)).is_empty());
    for (config, poll_ms) in [(millis(250), 250), (seconds, 12_000)] {
        let lines = warnings(&config);
        let interval = format!("poll interval of {poll_ms} ms");
        assert_eq!(lines.len(), 2, "{interval}: {lines:?}");
        assert!(
            lines.iter().all(|line| line.contains(&interval)),
            "{lines:?}"
        );
    }
}

#[test]
fn only_a_gateway_that_polls_load_warns_at_the_default_interval() {
    let follower = RouterConfig {
        grand_central_address: Some("127.0.0.1:30100".to_owned()),
        ..gateway(10_000)
    };
    assert!(warnings(&follower).is_empty());
    assert_eq!(warnings(&gateway(10_000)).len(), 2);
    assert!(warnings(&gateway(10_001)).is_empty());
}
