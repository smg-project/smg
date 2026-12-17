use std::{
    future::{pending, ready},
    path::PathBuf,
};

use serde_json::json;
use tokio::{sync::Notify, task::yield_now};

use super::*;
use crate::{bed::tests::bed_of, cell};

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
        own: [("a", 0), ("b", 1)]
            .map(|(worker, count)| (worker.to_string(), count))
            .into(),
        ..Seen::default()
    };
    // The worker and its count at rest. `a` did not count the script's own
    // request to it, a cache flush; `c` was sent none.
    let cases = [
        ("a", 0, false),
        ("a", 1, true),
        ("b", 1, false),
        ("b", 2, true),
        ("c", 0, false),
        ("c", 1, true),
    ];
    for (worker, counted, expected) in cases {
        assert_eq!(
            placed(&seen, worker, counted),
            expected,
            "{worker} {counted}"
        );
    }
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
        ("/workers/{worker_id}", false),
        ("/workers/abc", false),
        ("/workers/abc/extra", true),
        ("/readiness?x=1", false),
    ];
    for (path, expected) in cases {
        assert_eq!(counted(path), expected, "{path}");
    }
    let page = [
        sample(ANSWERED, &[("path", CHAT), ("status_code", "200")], 1.0),
        sample(
            ANSWERED,
            &[("path", "/workers/{worker_id}"), ("status_code", "202")],
            1.0,
        ),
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
    // The second read passes the deadline before answering a clean page; the
    // deadline interrupts it as a harness error instead of accepting the late page.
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
    let error = format!(
        "{:#}",
        settle(deadline.notified(), read, rules).await.unwrap_err()
    );
    assert!(
        error.contains("answered clean after the deadline"),
        "{error}"
    );
    let never = || pending::<Result<Vec<Sample>>>();
    let error = format!("{:#}", settle(ready(()), never, rules).await.unwrap_err());
    assert!(
        error.starts_with("the rules finished no reading at rest"),
        "{error}"
    );
    let broken_read = || ready(Err::<Vec<Sample>, _>(anyhow!("connection refused")));
    let error = format!(
        "{:#}",
        settle(pending(), broken_read, rules).await.unwrap_err()
    );
    assert_eq!(
        error,
        "the rules could not read the bed at rest: connection refused"
    );
}

#[tokio::test]
async fn a_stalled_final_read_interrupted_by_deadline_is_an_error_not_old_findings() {
    let breaking = vec![sample(HELD, &[("admission", "gate")], 1.0)];
    let rules = |page: &Vec<Sample>| nothing_held(page, &[]);

    // 1. A stalled read interrupted by the deadline returns Err after in-flight grace.
    let deadline = Notify::new();
    let mut reads = 0;
    let stalled_read = || {
        reads += 1;
        let second = reads > 1;
        let page = breaking.clone();
        let deadline = &deadline;
        async move {
            if second {
                deadline.notify_one();
                yield_now().await;
                return pending::<Result<Vec<Sample>>>().await;
            }
            Ok(page)
        }
    };
    let error = format!(
        "{:#}",
        settle_with(
            deadline.notified(),
            None,
            Duration::from_secs(2),
            Duration::from_millis(60),
            stalled_read,
            rules,
        )
        .await
        .expect_err("stalled read interrupted by deadline must return Err, not old findings")
    );
    assert!(
        error.contains("an at-rest read did not finish within"),
        "{error}"
    );

    // 2. A read that stalls before the deadline still hits `read_timeout`.
    let mut reads = 0;
    let timed_out_read = || {
        reads += 1;
        let second = reads > 1;
        let page = breaking.clone();
        async move {
            if second {
                return pending::<Result<Vec<Sample>>>().await;
            }
            Ok(page)
        }
    };
    let error = format!(
        "{:#}",
        settle_with(
            pending(),
            None,
            Duration::from_millis(80),
            Duration::from_millis(60),
            timed_out_read,
            rules,
        )
        .await
        .expect_err("stalled read must hit read_timeout and return Err")
    );
    assert!(
        error.contains("at-rest read did not answer within"),
        "{error}"
    );

    // 3. A deadline reached between polls (during `POLL`) returns the last findings as Ok.
    let deadline = Notify::new();
    let mut reads = 0;
    let between_polls = || {
        reads += 1;
        let page = breaking.clone();
        let deadline = &deadline;
        async move {
            deadline.notify_one();
            Ok(page)
        }
    };
    let findings = settle_with(
        deadline.notified(),
        None,
        Duration::from_millis(80),
        Duration::from_millis(60),
        between_polls,
        rules,
    )
    .await
    .unwrap();
    assert_eq!(findings, nothing_held(&breaking, &[]));
    assert_eq!(reads, 1);
}

#[tokio::test]
async fn a_pending_read_interrupted_by_deadline_stops_at_deadline_without_waiting_for_read_timeout()
{
    let breaking = vec![sample(HELD, &[("admission", "gate")], 1.0)];
    let rules = |page: &Vec<Sample>| nothing_held(page, &[]);
    let deadline = Notify::new();
    let mut reads = 0;
    let stalled_second = || {
        reads += 1;
        let second = reads > 1;
        let page = breaking.clone();
        let deadline = &deadline;
        async move {
            if second {
                deadline.notify_one();
                yield_now().await;
                return pending::<Result<Vec<Sample>>>().await;
            }
            Ok(page)
        }
    };
    let start = std::time::Instant::now();
    let error = format!(
        "{:#}",
        settle_with(
            deadline.notified(),
            None,
            Duration::from_secs(2),
            Duration::from_millis(80),
            stalled_second,
            rules,
        )
        .await
        .expect_err("stalled read interrupted by deadline must return Err")
    );
    let elapsed = start.elapsed();
    assert_eq!(reads, 2);
    assert!(
        elapsed < Duration::from_secs(1),
        "deadline interrupted a pending read but settle waited {elapsed:?} past deadline: {error}"
    );
    assert!(
        error.contains("the rules could not read the bed at rest"),
        "{error}"
    );
}

#[test]
fn two_gateways_count_their_own_sends_and_share_booked_workers_at_rest() {
    let cell = cell::parse(
        "
shows: Two gateways.
controller: { replicas: [lead] }
gateways: [g1, g2]
workers: [{ name: a }, { name: b }]
script:
  - send: { as: first, via: g1, count: 2 }
  - send: { as: second, via: g2, count: 3 }
  - send: { as: default, count: 1 }
  - send: { as: direct, to: a, count: 4 }
expect:
  - answers: { of: first, status: 200 }
  - answers: { of: second, status: 200 }
  - answers: { of: default, status: 200 }
  - answers: { of: direct, status: 200 }
",
    )
    .unwrap();
    let sent = sent_by_gateway(&cell);
    assert_eq!(sent.get("g1"), Some(&3));
    assert_eq!(sent.get("g2"), Some(&3));

    // `g1` booked worker `a`, `g2` booked worker `b`; both answered their own sends.
    let read = AtRest {
        booked: vec![
            series(BOOKED, "worker", "http://127.0.0.1:1"),
            series(BOOKED, "worker", "http://127.0.0.1:2"),
        ],
        gateways: vec![
            (
                "g1".to_string(),
                vec![
                    sample(BOOKED, &[("worker", "http://127.0.0.1:1")], 0.0),
                    sample(HELD, &[("admission", "gate")], 0.0),
                    sample(ANSWERED, &[("path", CHAT), ("status_code", "200")], 3.0),
                ],
            ),
            (
                "g2".to_string(),
                vec![
                    sample(BOOKED, &[("worker", "http://127.0.0.1:2")], 0.0),
                    sample(HELD, &[("admission", "gate")], 0.0),
                    sample(ANSWERED, &[("path", CHAT), ("status_code", "200")], 3.0),
                ],
            ),
        ],
        controller: Some((
            "lead".to_string(),
            vec![sample(HELD, &[("admission", "gate")], 0.0)],
        )),
    };
    let holds = [series(HELD, "admission", "gate")];
    assert_eq!(rules_at_rest(&read, &holds, &sent), Vec::<String>::new());

    // A count short on `g2` and a held ticket on `lead` each produce a finding named by program.
    let mut broken = read;
    broken.gateways[1].1[2].value = 2.0;
    broken.controller.as_mut().unwrap().1[0].value = 1.0;
    let findings = rules_at_rest(&broken, &holds, &sent);
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].starts_with("`g2`: metrics add up:"),
        "{findings:?}"
    );
    assert!(
        findings[1].starts_with("`lead`: nothing held at rest:"),
        "{findings:?}"
    );

    // A missing series on `lead` uses neutral wording rather than naming a gateway.
    broken.gateways[1].1[2].value = 3.0;
    broken.controller.as_mut().unwrap().1.clear();
    assert_eq!(
        rules_at_rest(&broken, &holds, &sent),
        ["`lead`: nothing held at rest: the page shows no `smg_policy_admission_held` of admission `gate`"]
    );
}

#[tokio::test]
async fn a_missing_final_spec_is_a_finding_and_does_not_fall_back() {
    let cell = cell::parse(
        "
shows: Missing final spec.
workers: [{ name: a }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
  - spec: { file: spec-3.yaml }
expect: [{ answers: { of: one, status: 200 } }]
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "spec/missing".to_string(),
        dir: PathBuf::from("cells/spec/missing"),
        cell,
        spec_text: b"{}\n".to_vec(),
        specs: BTreeMap::from([("spec-2.yaml".to_string(), b"{}\n".to_vec())]),
    };
    let bed = bed_of(&[]);
    let client = http::client().unwrap();
    let error = format!(
        "{:#}",
        evaluate(&loaded, &Seen::default(), &bed, &client)
            .await
            .unwrap_err()
    );
    assert_eq!(
        error,
        "the rules could not read the cell's spec: its final spec file was not loaded"
    );
}

#[tokio::test]
async fn a_normal_in_flight_read_breaking_a_rule_at_the_deadline_returns_its_findings() {
    let breaking = vec![sample(HELD, &[("admission", "gate")], 1.0)];
    let deadline = Notify::new();
    let mut reads = 0;
    let read = || {
        reads += 1;
        let second = reads > 1;
        let page = breaking.clone();
        let deadline = &deadline;
        async move {
            if second {
                deadline.notify_one();
                yield_now().await;
            }
            Ok(page)
        }
    };
    let rules = |page: &Vec<Sample>| nothing_held(page, &[]);
    let findings = settle(deadline.notified(), read, rules)
        .await
        .expect("normal-speed in-flight read still breaking a rule must return its findings");
    assert_eq!(findings, nothing_held(&breaking, &[]));
    assert_eq!(reads, 2);
}

#[tokio::test]
async fn in_flight_grace_uses_absolute_cutoff_from_original_deadline() {
    let breaking = vec![sample(HELD, &[("admission", "gate")], 1.0)];
    let rules = |page: &Vec<Sample>| nothing_held(page, &[]);

    // 1. Task wakes 100 ms past the 200 ms deadline (leaving 50 ms of the 150 ms grace),
    //    and the in-flight read answers 90 ms later (within a relative 150 ms, but past the
    //    350 ms absolute cutoff): must be classified as Err, not Ok(findings).
    let started_second = std::sync::Arc::new(Notify::new());
    let answer_second = std::sync::Arc::new(Notify::new());
    let started_task = std::sync::Arc::clone(&started_second);
    let answer_task = std::sync::Arc::clone(&answer_second);
    let mut blocker = tokio::task::JoinSet::new();
    blocker.spawn(async move {
        started_task.notified().await;
        std::thread::sleep(Duration::from_millis(250));
        sleep(Duration::from_millis(90)).await;
        answer_task.notify_one();
    });
    let mut reads = 0;
    let delayed_read = || {
        reads += 1;
        let second = reads > 1;
        let page = breaking.clone();
        let started = std::sync::Arc::clone(&started_second);
        let answer = std::sync::Arc::clone(&answer_second);
        async move {
            if second {
                started.notify_one();
                answer.notified().await;
            }
            Ok(page)
        }
    };
    let error = format!(
        "{:#}",
        settle_within(
            Duration::from_millis(200),
            Duration::from_secs(2),
            Duration::from_millis(150),
            delayed_read,
            rules,
        )
        .await
        .expect_err("response completing past deadline + in_flight_grace must return Err")
    );
    blocker.join_next().await.unwrap().unwrap();
    assert_eq!(reads, 2);
    assert!(
        error.contains("an at-rest read did not finish within"),
        "{error}"
    );

    // 2. Task wakes already past `deadline + in_flight_grace` while the in-flight read is ready:
    //    must still return Err instead of accepting the late breaking reading.
    let started_late = std::sync::Arc::new(Notify::new());
    let answer_late = std::sync::Arc::new(Notify::new());
    let started_late_task = std::sync::Arc::clone(&started_late);
    let answer_late_task = std::sync::Arc::clone(&answer_late);
    let mut late_blocker = tokio::task::JoinSet::new();
    late_blocker.spawn(async move {
        started_late_task.notified().await;
        std::thread::sleep(Duration::from_millis(300));
        answer_late_task.notify_one();
    });
    let mut reads = 0;
    let ready_past_cutoff = || {
        reads += 1;
        let second = reads > 1;
        let page = breaking.clone();
        let started = std::sync::Arc::clone(&started_late);
        let answer = std::sync::Arc::clone(&answer_late);
        async move {
            if second {
                started.notify_one();
                answer.notified().await;
            }
            Ok(page)
        }
    };
    let error = format!(
        "{:#}",
        settle_within(
            Duration::from_millis(200),
            Duration::from_secs(2),
            Duration::from_millis(100),
            ready_past_cutoff,
            rules,
        )
        .await
        .expect_err("ready response after deadline + in_flight_grace must return Err")
    );
    late_blocker.join_next().await.unwrap().unwrap();
    assert_eq!(reads, 2);
    assert!(
        error.contains("an at-rest read did not finish within"),
        "{error}"
    );
}
