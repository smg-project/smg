use std::future::{pending, ready};

use anyhow::anyhow;
use serde_json::json;
use tokio::{sync::Notify, task::yield_now};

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

fn series(gauge: &'static str, label: &'static str, value: &str) -> Series {
    Series {
        gauge,
        label,
        value: value.to_string(),
    }
}

/// A spec whose one admission caps a worker at `limit` requests in flight.
fn gated(limit: u64, mode: &str) -> Value {
    json!({
        "admissions": { "gate": {
            "load_limits": { "single": [{ "limit": limit, "metrics": [{ "name": "sent.in_flight" }] }] },
            "scheduler": {
                "mode": mode,
                "retry_after_s": { "min": 1, "max": 5 },
                "queues": [{ "size": 10, "timeout_ms": 60000 }],
            },
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "gate" }],
    })
}

#[test]
fn a_peak_of_three_under_a_limit_of_two_is_one_finding() {
    let limit = worker_limit(&gated(2, "enforce"));
    assert_eq!(limit, Some(2.0));
    let findings: Vec<String> = [("a", 3), ("b", 2)]
        .into_iter()
        .filter_map(|(worker, peak)| peak_under_limit(worker, Ok(peak), 2.0))
        .collect();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("peak under the limit: `a` ran 3"),
        "{findings:?}"
    );
}

#[test]
fn only_a_cap_that_holds_every_request_bounds_a_worker() -> Result<()> {
    let preempting = json!({ "size": 10, "timeout_ms": 60000, "can_preempt": true });
    let unqueued = json!([{ "priority": -1, "size": 10, "timeout_ms": 60000 }]);
    let not_alone = json!([{ "name": "load.running" }, { "name": "sent.requests" }]);
    let spared = json!({ "match": { "model": "*" }, "profile": "default" });
    let weighed = |multiplier: f64| json!({ "name": "sent.in_flight", "multiplier": multiplier });
    let in_flight = "/admissions/gate/load_limits/single/0/metrics/0";
    let pinned = json!([{
        "match": { "model": "*", "header": { "name": "x-pin", "values": ["b"] } },
        "profile": "default",
        "admission": "gate",
    }]);
    let cases: [(&str, &str, Value, Option<f64>); 10] = [
        (
            "count-only",
            "/admissions/gate/scheduler/mode",
            json!("count-only"),
            None,
        ),
        (
            "a queue that puts a placed request out",
            "/admissions/gate/scheduler/queues/0",
            preempting,
            None,
        ),
        (
            "a band no queue takes, as in admissions/unqueued-band-not-held",
            "/admissions/gate/scheduler/queues",
            unqueued,
            None,
        ),
        (
            "reported load",
            "/admissions/gate/load_limits/single/0/metrics",
            not_alone,
            None,
        ),
        (
            "tokens",
            "/admissions/gate/load_limits/single/0/metrics/0/name",
            json!("sent.tokens"),
            None,
        ),
        ("a binding with no admission", "/bindings/1", spared, None),
        ("no binding takes every request", "/bindings", pinned, None),
        (
            "a request weighing one half",
            in_flight,
            weighed(0.5),
            Some(4.0),
        ),
        ("a request weighing two", in_flight, weighed(2.0), Some(1.0)),
        (
            "a second request of two under a limit of three",
            "/admissions/gate/load_limits/single/0",
            json!({ "limit": 3, "metrics": [weighed(2.0)] }),
            Some(2.0),
        ),
    ];
    for (case, pointer, value, cap) in cases {
        let mut spec = gated(2, "enforce");
        if let Some(bindings) = spec["bindings"].as_array_mut() {
            bindings.push(bindings[0].clone());
        }
        let field = spec.pointer_mut(pointer);
        *field.ok_or_else(|| anyhow!("{case}: the spec has no {pointer}"))? = value;
        assert_eq!(worker_limit(&spec), cap, "{case}");
    }
    Ok(())
}

#[test]
fn the_cell_whose_unmarked_band_no_queue_takes_has_no_cap() -> Result<()> {
    let spec: Value = serde_yaml::from_str(include_str!(
        "../../../cells/admissions/unqueued-band-not-held/spec.yaml"
    ))?;
    assert_eq!(worker_limit(&spec), None);
    Ok(())
}

#[test]
fn a_cell_that_leaves_requests_open_is_not_read_for_a_peak() -> Result<()> {
    let cell = |open: bool| {
        serde_yaml::from_str::<Cell>(&format!(
            "shows: A cell.\nworkers: [{{ name: a }}]\n\
             script: [{{ send: {{ as: one, count: 3, open: {open} }} }}]\n\
             expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
        ))
    };
    let spec = gated(2, "enforce");
    assert_eq!(peak_cap(&cell(false)?, &spec), Some(2.0));
    assert_eq!(peak_cap(&cell(true)?, &spec), None);
    Ok(())
}

#[test]
fn a_worker_that_states_no_peak_under_a_limit_is_a_finding() {
    let finding = peak_under_limit("a", Err(anyhow!("no row")), 1.0);
    assert!(finding.is_some_and(|finding| finding.starts_with("peak under the limit")));
}

#[test]
fn a_hold_gauge_of_one_at_rest_is_one_finding() {
    let page = [
        sample(BOOKED, &[("worker", "http://127.0.0.1:1")], 0.0),
        sample(HELD, &[("admission", "gate")], 1.0),
    ];
    let shown = [
        series(BOOKED, "worker", "http://127.0.0.1:1"),
        series(HELD, "admission", "gate"),
    ];
    let findings = nothing_held(&page, &shown);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].starts_with("nothing held at rest: `smg_policy_admission_held`"));
    assert!(findings[0].contains("reads 1"), "{findings:?}");
}

#[test]
fn a_gauge_absent_from_the_page_is_a_finding_and_not_a_pass() {
    let findings = nothing_held(&[], &[series(BOOKED, "worker", "http://127.0.0.1:1")]);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("shows no `smg_worker_requests_active`"));
    assert!(nothing_held(&[], &[]).is_empty());
}

#[test]
fn one_workers_zero_row_does_not_stand_for_another() {
    let page = [sample(BOOKED, &[("worker", "http://127.0.0.1:1/")], 0.0)];
    let shown = [
        series(BOOKED, "worker", "http://127.0.0.1:1"),
        series(BOOKED, "worker", "http://127.0.0.1:2"),
    ];
    let findings = nothing_held(&page, &shown);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].ends_with("worker `http://127.0.0.1:2`"),
        "{findings:?}"
    );
}

#[test]
fn only_an_admission_a_binding_names_must_show_its_holds() {
    let mut spec = gated(2, "count-only");
    spec["admissions"]["spare"] = json!({ "scheduler": { "mode": "enforce" } });
    assert_eq!(holding(&spec).count(), 0);
    let shown: Vec<Series> = holding(&gated(2, "enforce")).collect();
    assert_eq!(shown, [series(HELD, "admission", "gate")]);
}

#[test]
fn answers_that_sum_to_one_less_than_the_sends_are_one_finding() {
    let page = [
        sample(ANSWERED, &[("path", CHAT), ("status_code", "200")], 2.0),
        sample(ANSWERED, &[("path", CHAT), ("status_code", "429")], 1.0),
        sample(
            ANSWERED,
            &[("path", "/workers"), ("status_code", "200")],
            9.0,
        ),
    ];
    let finding = metrics_add_up(4, &page);
    assert!(
        finding.as_deref().is_some_and(|finding| {
            finding.starts_with("metrics add up") && finding.contains("counts 3 answers")
        }),
        "{finding:?}"
    );
    assert_eq!(metrics_add_up(3, &page), None);
}

#[test]
fn a_send_is_counted_under_whatever_label_its_route_takes() {
    let cases = [
        (CHAT, true),
        ("/v1/chat/completions?stream=1", true),
        ("/v1/responses/abc", true),
        ("/no/such/route", true),
        ("/workers", false),
        ("/readiness?x=1", false),
    ];
    for (path, expected) in cases {
        assert_eq!(counted(path), expected, "{path}");
    }
    let page = [
        sample(ANSWERED, &[("path", CHAT), ("status_code", "200")], 1.0),
        sample(
            ANSWERED,
            &[
                ("path", "/v1/responses/{response_id}"),
                ("status_code", "200"),
            ],
            1.0,
        ),
        sample(ANSWERED, &[("path", "other"), ("status_code", "404")], 1.0),
    ];
    assert_eq!(metrics_add_up(3, &page), None);
}

#[tokio::test]
async fn a_page_that_comes_after_the_deadline_is_not_read() {
    let breaking = vec![sample(HELD, &[("admission", "gate")], 1.0)];
    let deadline = Notify::new();
    let mut reads = 0;
    // The second read passes the deadline, then answers a clean page.
    let read = || {
        reads += 1;
        let late = reads > 1;
        let page = if late { Vec::new() } else { breaking.clone() };
        let deadline = &deadline;
        async move {
            if late {
                deadline.notify_one();
                yield_now().await;
            }
            Ok(page)
        }
    };
    let rules = |page: &[Sample]| nothing_held(page, &[]);
    let findings = settle(deadline.notified(), read, rules).await;
    assert_eq!(findings, nothing_held(&breaking, &[]));
    let never = || pending::<Result<Vec<Sample>>>();
    let findings = settle(ready(()), never, rules).await;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("the rules read no metrics page"),
        "{findings:?}"
    );
}
