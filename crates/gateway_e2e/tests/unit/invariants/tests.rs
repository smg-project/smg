use std::future::{pending, ready};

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

/// A spec whose one admission holds a request where no worker has fewer
/// than `limit` in flight.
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
fn a_worker_is_booked_once_it_counts_a_request_of_the_gateway() {
    let seen = Seen {
        received: [("a", 0), ("b", 1)]
            .map(|(worker, count)| (worker.to_string(), count))
            .into(),
        ..Seen::default()
    };
    // The worker, the requests the script sent it itself, its count at rest.
    let cases = [
        ("a", 0, 1, true),
        ("a", 0, 0, false),
        ("a", 1, 1, false),
        ("a", 1, 2, true),
        ("b", 2, 1, true),
    ];
    for (worker, sent_itself, counted, expected) in cases {
        assert_eq!(
            placed(&seen, worker, sent_itself, counted),
            expected,
            "{worker} {sent_itself} {counted}"
        );
    }
}

#[test]
fn the_requests_sent_past_the_gateway_add_up_by_worker() -> Result<()> {
    let cell = crate::cell::parse(
        "shows: A cell.\nworkers: [{ name: a }, { name: b }]\n\
         script:\n\
         - send: { as: one, to: a, count: 2, open: true }\n\
         - send: { as: two, to: a, open: true }\n\
         - send: { as: three, count: 4 }\n\
         expect: [{ answers: { of: three, status: 200 } }]\n",
    )?;
    assert_eq!(sent_past_gateway(&cell), BTreeMap::from([("a", 3)]));
    Ok(())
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
fn an_answer_where_the_script_sent_nothing_is_a_finding() {
    let harness_only = [sample(
        ANSWERED,
        &[("path", "/workers"), ("status_code", "200")],
        2.0,
    )];
    assert_eq!(metrics_add_up(0, &[]), None);
    assert_eq!(metrics_add_up(0, &harness_only), None);
    let answered = [sample(
        ANSWERED,
        &[("path", CHAT), ("status_code", "200")],
        1.0,
    )];
    let finding = metrics_add_up(0, &answered);
    assert!(
        finding
            .as_deref()
            .is_some_and(|finding| finding.contains("counts 1 answers")),
        "{finding:?}"
    );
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
    let rules = |page: &Vec<Sample>| nothing_held(page, &[]);
    let findings = settle(deadline.notified(), read, rules).await;
    assert_eq!(findings, nothing_held(&breaking, &[]));
    let never = || pending::<Result<Vec<Sample>>>();
    let findings = settle(ready(()), never, rules).await;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("the rules finished no reading at rest"),
        "{findings:?}"
    );
}
