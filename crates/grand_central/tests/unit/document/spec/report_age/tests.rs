//! Which load limits depend on the view's report age.

use serde_json::{json, Value};

use super::{Duration, PolicySpec};

fn document(age_ms: u64) -> PolicySpec {
    let admission = |limits: Value| {
        json!({
            "load_limits": limits,
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
            }
        })
    };
    let sent = json!({ "limit": 4, "metrics": [{ "name": "sent.requests" }] });
    let signal = json!({ "limit": 4, "metrics": [{ "name": "signal.held" }] });
    let queued =
        json!({ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "load.running" }] });
    let mixed =
        json!({ "limit": 4, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] });
    let spec = json!({
        "apiVersion": "smg.policy/v1",
        "view": { "max_report_age_ms": age_ms },
        "signals": { "held": { "unit": "tokens", "max_age_ms": 1000 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": admission(json!({ "single": [sent, signal, queued] })),
            "idle": admission(json!({ "single": [mixed] })),
            "shared": admission(json!({ "single": [mixed] }))
        },
        "bindings": [
            { "match": { "model": "a" }, "profile": "p", "admission": "batch" },
            { "match": { "model": "b" }, "profile": "p", "admission": "shared" },
            { "match": { "model": "c" }, "profile": "p", "admission": "shared" }
        ]
    });
    serde_json::from_value(spec).expect("a policy spec")
}

#[test]
fn each_bound_limit_with_a_load_term_warns_once() {
    let warnings = document(5_000).load_limit_age_warnings(Duration::from_secs(10));
    let paths = [
        "admissions.batch.load_limits.single[2]",
        "admissions.shared.load_limits.single[0]",
    ];
    assert_eq!(warnings.len(), paths.len(), "{warnings:?}");
    for (warning, path) in warnings.iter().zip(paths) {
        assert!(warning.starts_with(path), "{warning}");
    }
}

#[test]
fn report_ages_at_or_below_the_poll_interval_trigger_warnings() {
    for poll_ms in [100, 10_000] {
        let poll = Duration::from_millis(poll_ms);
        for (age_ms, count) in [(poll_ms - 1, 2), (poll_ms, 2), (poll_ms + 1, 0)] {
            let warnings = document(age_ms).load_limit_age_warnings(poll);
            assert_eq!(warnings.len(), count, "age {age_ms} ms, poll {poll_ms} ms");
        }
    }
}
