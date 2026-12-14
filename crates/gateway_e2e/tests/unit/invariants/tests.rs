use serde_json::json;

use super::*;

fn sample(name: &str, labels: &[(&str, &str)], value: f64) -> Sample {
    Sample {
        name: name.to_string(),
        labels: labels
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect(),
        value,
    }
}

fn gated(limit: u64, mode: &str) -> Value {
    json!({
        "admissions": { "gate": {
            "load_limits": { "single": [{ "limit": limit, "metrics": [{ "name": "load.running" }] }] },
            "scheduler": { "mode": mode },
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "gate" }],
    })
}

#[test]
fn a_peak_of_three_under_a_limit_of_two_is_one_finding() {
    let limit = worker_limit(&gated(2, "enforce"));
    assert_eq!(limit, Some(2.0));
    let findings: Vec<String> = [("a", Some(3)), ("b", Some(2))]
        .into_iter()
        .filter_map(|(worker, peak)| peak_under_limit(worker, peak, 2.0))
        .collect();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("peak under the limit: `a` ran 3"),
        "{findings:?}"
    );
}

#[test]
fn a_limit_that_holds_no_request_or_spares_a_binding_bounds_no_worker() {
    assert_eq!(worker_limit(&gated(2, "count-only")), None);
    let mut spec = gated(2, "enforce");
    if let Some(bindings) = spec["bindings"].as_array_mut() {
        bindings.push(json!({ "match": { "model": "*" }, "profile": "default" }));
    }
    assert_eq!(worker_limit(&spec), None);
}

#[test]
fn a_worker_that_states_no_peak_under_a_limit_is_a_finding() {
    let finding = peak_under_limit("a", None, 1.0);
    assert!(finding.is_some_and(|finding| finding.starts_with("peak under the limit")));
}

#[test]
fn a_hold_gauge_of_one_at_rest_is_one_finding() {
    let page = [
        sample(BOOKED, &[("worker", "http://127.0.0.1:1")], 0.0),
        sample(HELD, &[("admission", "gate")], 1.0),
    ];
    let findings = nothing_held(&page, true, true);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].starts_with("nothing held at rest: `smg_policy_admission_held`"));
    assert!(findings[0].contains("reads 1"), "{findings:?}");
}

#[test]
fn a_gauge_absent_from_the_page_is_a_finding_and_not_a_pass() {
    let findings = nothing_held(&[], true, false);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("shows no `smg_worker_requests_active`"));
    assert!(nothing_held(&[], false, false).is_empty());
}

#[test]
fn answers_that_sum_to_one_less_than_the_sends_are_one_finding() {
    let sent = BTreeMap::from([(CHAT.to_string(), 4)]);
    let page = [
        sample(ANSWERED, &[("path", CHAT), ("status_code", "200")], 2.0),
        sample(ANSWERED, &[("path", CHAT), ("status_code", "429")], 1.0),
        sample(
            ANSWERED,
            &[("path", "/health"), ("status_code", "200")],
            9.0,
        ),
    ];
    let finding = metrics_add_up(&sent, &page);
    assert!(
        finding.as_deref().is_some_and(|finding| {
            finding.starts_with("metrics add up") && finding.contains("counts 3 answers")
        }),
        "{finding:?}"
    );
    let page = [sample(
        ANSWERED,
        &[("path", CHAT), ("status_code", "200")],
        4.0,
    )];
    assert_eq!(metrics_add_up(&sent, &page), None);
}
