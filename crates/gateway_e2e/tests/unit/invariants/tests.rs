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

fn gated(limit: u64, scheduled: bool) -> Value {
    let mut gate = json!({
        "load_limits": { "single": [{ "limit": limit, "metrics": [{ "name": "candidate.in_flight" }] }] },
    });
    if scheduled {
        gate["scheduler"] = json!({
            "retry_after_s": { "min": 1, "max": 5 },
            "queues": [{ "size": 10, "timeout_ms": 60000 }],
        });
    }
    json!({
        "admissions": { "gate": gate },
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
fn series_matches_dp_rank_suffix_on_worker_label_only() {
    let page = [
        sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001@2")], 0.0),
        sample(HELD, &[("admission", "gate@2")], 0.0),
    ];
    let shown = [
        series(BOOKED, "worker", "grpc://127.0.0.1:7001"),
        series(HELD, "admission", "gate"),
    ];
    let findings = nothing_held(&page, &shown);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("admission `gate`"), "{findings:?}");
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
    let bed = bed_of(&[
        ("a", "http://127.0.0.1:7001"),
        ("b", "http://127.0.0.1:7002"),
        ("c", "http://127.0.0.1:7003"),
    ]);
    let seen = Seen {
        own: [("a", 0), ("b", 1)]
            .map(|(worker, count)| (worker.to_string(), count))
            .into(),
        ..Seen::default()
    };
    let cases = [
        ("a", 0, false),
        ("a", 1, true),
        ("b", 1, false),
        ("b", 2, true),
        ("c", 0, false),
        ("c", 1, true),
    ];
    for (worker, counted, expected) in cases {
        let entry = bed.worker(worker).unwrap();
        assert_eq!(
            placed_since_registration(&seen, entry, counted),
            expected,
            "{worker} {counted}"
        );
    }
}

#[test]
fn a_providers_worker_is_never_booked() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    assert!(placed_since_registration(
        &Seen::default(),
        &bed.workers[0],
        1
    ));
    bed.workers[0].serve_a_provider();
    assert!(!placed_since_registration(
        &Seen::default(),
        &bed.workers[0],
        1
    ));
}

#[tokio::test]
async fn a_replaced_worker_is_booked_only_after_serving_under_its_new_registration() {
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };

    use crate::bed::tests::{metrics_of, serving, with_admin, writing};

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    bed.workers[0].set_prior_before_registration(3);
    let seen = Seen {
        own: [("a".to_string(), 2)].into(),
        own_before_replace: [("a".to_string(), 1)].into(),
        ..Seen::default()
    };
    assert!(!placed_since_registration(&seen, &bed.workers[0], 3));
    assert!(!placed_since_registration(&seen, &bed.workers[0], 4));
    assert!(placed_since_registration(&seen, &bed.workers[0], 5));

    let reqs = Arc::new(AtomicU64::new(0));
    let admin_reqs = Arc::clone(&reqs);
    let admin = serving(
        move |_| json!({ "workers": [{ "worker": "http:7001", "requests": admin_reqs.load(Ordering::SeqCst) }] }),
    );
    with_admin(&mut bed, "a", &admin, "http:7001");
    let gw_metrics = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            .to_string()
    });
    *metrics_of(&mut bed) = format!("{gw_metrics}/metrics");
    bed.workers[0].set_prior_before_registration(2);
    let gateway_only = Seen::default();
    assert!(!placed_since_registration(
        &gateway_only,
        &bed.workers[0],
        2
    ));
    assert!(placed_since_registration(&gateway_only, &bed.workers[0], 3));

    let client = http::client().unwrap();
    bed.workers[0].set_prior_received_for_test(2);
    let before = at_rest(&gateway_only, &bed, &client).await.unwrap();
    assert!(before.booked.is_empty(), "{:?}", before.booked);

    reqs.store(1, Ordering::SeqCst);
    let after = at_rest(&gateway_only, &bed, &client).await.unwrap();
    assert_eq!(
        after.booked,
        [series(BOOKED, "worker", "http://127.0.0.1:7001")]
    );
}

#[test]
fn only_an_admission_a_binding_names_must_show_its_holds() {
    let mut spec = gated(2, false);
    spec["admissions"]["spare"] = json!({ "scheduler": {} });
    assert_eq!(holding(&spec).count(), 0);
    let shown: Vec<Series> = holding(&gated(2, true)).collect();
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
    let (findings, _) = settle(deadline.notified(), read, rules).await;
    assert_eq!(findings, nothing_held(&breaking, &[]));
    let never = || pending::<Result<Vec<Sample>>>();
    let (findings, _) = settle(ready(()), never, rules).await;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("the rules finished no reading at rest"),
        "{findings:?}"
    );
    let broken = || ready(Err::<Vec<Sample>, _>(anyhow::anyhow!("connection refused")));
    assert_eq!(
        settle(pending(), broken, rules).await.0,
        ["the rules could not read the bed at rest: connection refused"]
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
    assert_eq!(
        rules_at_rest(&read, &holds, &[], &sent),
        Vec::<String>::new()
    );

    let mut broken = read;
    broken.gateways[1].1[2].value = 2.0;
    broken.controller.as_mut().unwrap().1[0].value = 1.0;
    let findings = rules_at_rest(&broken, &holds, &[], &sent);
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].starts_with("`g2`: metrics add up:"),
        "{findings:?}"
    );
    assert!(
        findings[1].starts_with("`lead`: nothing held at rest:"),
        "{findings:?}"
    );

    broken.gateways[1].1[2].value = 3.0;
    broken.controller.as_mut().unwrap().1.clear();
    assert_eq!(
        rules_at_rest(&broken, &holds, &[], &sent),
        ["`lead`: nothing held at rest: the page shows no `smg_policy_admission_held` of admission `gate`"]
    );
}

#[test]
fn gateway_admission_scheduler_and_prefill_bookings_nonzero_at_rest_are_findings() {
    let mut page = vec![
        sample("smg_admission_inflight", &[], 1.0),
        sample("smg_admission_queue_depth", &[], 2.0),
        sample("smg_pd_prefill_admission_inflight", &[], 1.0),
        sample("smg_pd_prefill_admission_queued", &[], 1.0),
    ];
    page.extend(scheduler_page(1.0, 1.0));
    let findings = nothing_held(&page, &[]);
    assert_eq!(findings.len(), 4, "{findings:?}");
    let scheduler = scheduler_nothing_held(&page);
    assert_eq!(scheduler.len(), 2, "{scheduler:?}");
}

#[test]
fn pure_sent_credit_nonzero_at_rest_is_a_finding_unless_delayed_or_stale() {
    let spec = json!({
        "profiles": {
            "plain": { "pick": "round-robin" },
            "delayed": { "pick": "round-robin", "sent_report_delay_ms": 192000 },
        },
        "admissions": {
            "credit": {
                "load_limits": {
                    "single": [
                        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 4, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
                    ]
                },
            },
            "delayed_adm": {
                "load_limits": {
                    "single": [
                        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] },
                    ]
                },
            },
        },
        "bindings": [
            { "match": { "model": "a" }, "profile": "plain", "admission": "credit" },
            { "match": { "model": "b" }, "profile": "delayed", "admission": "delayed_adm" },
        ],
    });
    let credits = credit_limits(&spec);
    assert_eq!(
        credits,
        [
            CreditLimit {
                admission: "credit".to_string(),
                role: "single".to_string(),
                load_limit: "0".to_string(),
            },
            CreditLimit {
                admission: "delayed_adm".to_string(),
                role: "single".to_string(),
                load_limit: "1".to_string(),
            },
        ]
    );
    let labels = [
        ("admission", "credit"),
        ("model", "a"),
        ("role", "single"),
        ("load_limit", "0"),
    ];
    let held_page = [
        sample(LOAD_LIMIT_USE, &labels, 0.25),
        sample(LOAD_LIMIT_WORKERS, &labels, 1.0),
    ];
    let findings = credits_at_rest(&credits, &held_page);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("reads 0.25"), "{findings:?}");

    let zero_page = [
        sample(LOAD_LIMIT_USE, &labels, 0.0),
        sample(LOAD_LIMIT_WORKERS, &labels, 1.0),
    ];
    assert!(credits_at_rest(&credits, &zero_page).is_empty());

    // Zero counted workers intentionally renders use_ratio = 1.
    let stale_page = [
        sample(LOAD_LIMIT_USE, &labels, 1.0),
        sample(LOAD_LIMIT_WORKERS, &labels, 0.0),
    ];
    assert!(credits_at_rest(&credits, &stale_page).is_empty());

    let missing_workers = [sample(LOAD_LIMIT_USE, &labels, 0.0)];
    let findings = credits_at_rest(&credits, &missing_workers);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("shows no `smg_policy_admission_load_limit_workers`"),
        "{findings:?}"
    );
}

#[test]
fn controller_holds_and_credits_nonzero_at_rest_are_findings() {
    let credit_labels = [
        ("admission", "gate"),
        ("model", "m"),
        ("role", "single"),
        ("load_limit", "0"),
    ];
    let credits = [CreditLimit {
        admission: "gate".to_string(),
        role: "single".to_string(),
        load_limit: "0".to_string(),
    }];
    let holds = [series(HELD, "admission", "gate")];
    let read = AtRest {
        booked: vec![series(BOOKED, "worker", "http://127.0.0.1:1")],
        gateways: vec![(
            "gateway".to_string(),
            vec![
                sample(BOOKED, &[("worker", "http://127.0.0.1:1")], 0.0),
                sample(HELD, &[("admission", "gate")], 0.0),
                sample(ANSWERED, &[("path", CHAT), ("status_code", "200")], 1.0),
            ],
        )],
        controller: Some((
            "lead".to_string(),
            vec![
                sample(HELD, &[("admission", "gate")], 1.0),
                sample(LOAD_LIMIT_USE, &credit_labels, 0.5),
                sample(LOAD_LIMIT_WORKERS, &credit_labels, 1.0),
            ],
        )),
    };
    let sent = BTreeMap::from([("gateway".to_string(), 1)]);
    let findings = rules_at_rest(&read, &holds, &credits, &sent);
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(findings[0].starts_with("`lead`: nothing held at rest: `smg_policy_admission_held`"));
    assert!(findings[1]
        .starts_with("`lead`: nothing held at rest: `smg_policy_admission_load_limit_use_ratio`"));
}

fn rate_cell(extra_gateway: &str, script: &str, expect: &str) -> Cell {
    cell::parse(&format!(
        "shows: Rate limit rule test.
{extra_gateway}
workers: [{{ name: a }}]
script:
{script}
expect:
{expect}"
    ))
    .unwrap()
}

fn timed_answer(worker: Option<&str>, sent_ms: u64, ended_ms: u64) -> script::Answer {
    script::Answer {
        status: if worker.is_some() { 200 } else { 429 },
        worker: worker.map(str::to_string),
        sent_at: Duration::from_millis(sent_ms),
        ended_at: Duration::from_millis(ended_ms),
        ..script::Answer::default()
    }
}

fn burst(from_ms: u64, count: u64) -> Vec<script::Answer> {
    (0..count)
        .map(|at| timed_answer(Some("a"), from_ms + at * 10, from_ms + at * 10 + 10))
        .collect()
}

fn scheduler_page(default_inflight: f64, default_queue: f64) -> Vec<Sample> {
    let mut rows = Vec::new();
    for class in SCHEDULER_CLASSES {
        let inflight = if class == "default" {
            default_inflight
        } else {
            0.0
        };
        let queue = if class == "default" {
            default_queue
        } else {
            0.0
        };
        rows.push(sample(
            "smg_scheduler_inflight",
            &[("class", class)],
            inflight,
        ));
        rows.push(sample(
            "smg_scheduler_queue_depth",
            &[("class", class)],
            queue,
        ));
    }
    rows
}

fn rl_rows(admission: &str, index: &str, passed: f64) -> [Sample; 3] {
    [
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", admission),
                ("rate_limit", index),
                ("result", "passed"),
            ],
            passed,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", admission),
                ("rate_limit", index),
                ("result", "no-tenant"),
            ],
            0.0,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", admission),
                ("rate_limit", index),
                ("result", "past-bound"),
            ],
            0.0,
        ),
    ]
}

#[test]
fn policy_rate_limit_metric_over_window_and_missing_series_are_findings() {
    let spec = json!({
        "admissions": {
            "ten": {
                "share": 0.5,
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 10, "mode": "enforce" },
                    { "shared": true, "requests_per_minute": 1, "mode": "count-only" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }],
    });
    let cell = rate_cell(
        "",
        "  - send: { as: burst, count: 6 }",
        "  - answers: { of: burst, status: 200 }",
    );
    let seen = Seen::default();
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_millis(500);

    let ok_page = rl_rows("ten", "0", 5.0);
    assert!(rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &ok_page)],
        window,
        None,
        &fill
    )
    .is_empty());

    let over_page = rl_rows("ten", "0", 6.0);
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &over_page)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("passed 6"), "{findings:?}");

    let missing = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &[])],
        window,
        None,
        &fill,
    );
    assert_eq!(missing.len(), 3, "{missing:?}");
    assert!(
        missing.iter().all(|f| f.contains("shows no")),
        "{missing:?}"
    );

    let gw_zero = rl_rows("ten", "0", 0.0);
    let ctl_ok = rl_rows("ten", "0", 10.0);
    assert!(rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &gw_zero)],
        window,
        Some(("lead", &ctl_ok)),
        &fill
    )
    .is_empty());
    let ctl_over = rl_rows("ten", "0", 11.0);
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &gw_zero)],
        window,
        Some(("lead", &ctl_over)),
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("`lead`: rate limit:"),
        "{findings:?}"
    );

    // Bucket under 1 (`rpm = 6, burst_s = 5 => bucket = 0.5`) allows 1 on a full counter, then 1 per 10 s.
    assert_eq!(rate_limit::max_admitted(6, 1.0, 5, 5.0), 1);
    assert_eq!(rate_limit::max_admitted(6, 1.0, 5, 10.0), 2);
}

#[test]
fn policy_rate_limit_burst_inside_long_run_trips_sliding_window() {
    let spec = json!({
        "admissions": {
            "burst": {
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 60, "burst_s": 2, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "burst" }],
    });
    let cell = rate_cell(
        "",
        "  - send: { as: first, count: 1 }\n  - send: { as: later, count: 3 }",
        "  - answers: { of: first, status: 200 }\n  - answers: { of: later, status: 200 }",
    );
    let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
    page.extend(rl_rows("burst", "0", 4.0));
    let fill = |text: &str, _: u32| text.to_string();
    let over_burst = Seen {
        answers: BTreeMap::from([
            ("first".to_string(), vec![timed_answer(Some("a"), 0, 20)]),
            (
                "later".to_string(),
                vec![
                    timed_answer(Some("a"), 4000, 4030),
                    timed_answer(Some("a"), 4005, 4040),
                    timed_answer(Some("a"), 4010, 4050),
                ],
            ),
        ]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &cell,
        &spec,
        &over_burst,
        &[("gateway", &page)],
        Duration::from_secs(5),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("routed 3 requests") && findings[0].contains("window limit of 2"),
        "{findings:?}"
    );

    let ok_burst = Seen {
        answers: BTreeMap::from([
            ("first".to_string(), vec![timed_answer(Some("a"), 0, 20)]),
            (
                "later".to_string(),
                vec![
                    timed_answer(Some("a"), 4000, 4030),
                    timed_answer(Some("a"), 4005, 4040),
                    timed_answer(None, 4010, 4050),
                ],
            ),
        ]),
        ..Seen::default()
    };
    assert!(rate_limit::check(
        &cell,
        &spec,
        &ok_burst,
        &[("gateway", &page)],
        Duration::from_secs(5),
        None,
        &fill
    )
    .is_empty());
}

#[test]
fn per_tenant_rate_limit_sliding_window_isolates_tenants_and_respects_uncounted() {
    let spec = json!({
        "admissions": {
            "rpm": {
                "rate_limits": [
                    { "shared": false, "requests_per_minute": 2, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "rpm" }],
    });
    let trusted = rate_cell(
        "gateway: { args: [--trust-tenant-header] }",
        "  - send: { as: red, count: 3, headers: { x-smg-tenant-id: red } }\n  - send: { as: blue, count: 2, headers: { x-smg-tenant-id: blue } }",
        "  - answers: { of: red, status: 200 }\n  - answers: { of: blue, status: 200 }",
    );
    let untrusted = rate_cell(
        "",
        "  - send: { as: red, count: 2, headers: { x-smg-tenant-id: red } }\n  - send: { as: blue, count: 2, headers: { x-smg-tenant-id: blue } }",
        "  - answers: { of: red, status: 200 }\n  - answers: { of: blue, status: 200 }",
    );
    let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
    page.extend(rl_rows("rpm", "0", 4.0));
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_millis(100);

    let ok = Seen {
        answers: BTreeMap::from([
            (
                "red".to_string(),
                vec![
                    timed_answer(Some("a"), 0, 10),
                    timed_answer(Some("a"), 10, 20),
                    timed_answer(None, 20, 30),
                ],
            ),
            (
                "blue".to_string(),
                vec![
                    timed_answer(Some("a"), 30, 40),
                    timed_answer(Some("a"), 40, 50),
                ],
            ),
        ]),
        ..Seen::default()
    };
    assert!(rate_limit::check(
        &trusted,
        &spec,
        &ok,
        &[("gateway", &page)],
        window,
        None,
        &fill
    )
    .is_empty());

    let findings = rate_limit::check(
        &untrusted,
        &spec,
        &ok,
        &[("gateway", &page)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(findings[0].contains("passed 4"), "{findings:?}");
    assert!(
        findings[1].contains("tenant `ip:127.0.0.1`"),
        "{findings:?}"
    );

    // Three routed for `red` trips the per-tenant window.
    let red_over = Seen {
        answers: BTreeMap::from([
            (
                "red".to_string(),
                vec![
                    timed_answer(Some("a"), 0, 10),
                    timed_answer(Some("a"), 10, 20),
                    timed_answer(Some("a"), 20, 30),
                ],
            ),
            ("blue".to_string(), vec![timed_answer(Some("a"), 30, 40)]),
        ]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &trusted,
        &spec,
        &red_over,
        &[("gateway", &page)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("tenant `header:red`"), "{findings:?}");

    let uncounted_page = [
        sample("smg_policy_hosts", &[], 0.0),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "rpm"),
                ("rate_limit", "0"),
                ("result", "passed"),
            ],
            2.0,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "rpm"),
                ("rate_limit", "0"),
                ("result", "no-tenant"),
            ],
            1.0,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "rpm"),
                ("rate_limit", "0"),
                ("result", "past-bound"),
            ],
            0.0,
        ),
    ];
    assert!(rate_limit::check(
        &trusted,
        &spec,
        &red_over,
        &[("gateway", &uncounted_page)],
        window,
        None,
        &fill
    )
    .is_empty());
}

/// What the rate limit rule finds under the one limit `limit` of an admission, where each caller
/// of `routed` routed its count of requests within 100 ms. A caller sends its name as its tenant
/// header, which the gateway trusts where `trusts` says so.
fn found_under(limit: Value, trusts: bool, routed: &[(&str, u64)]) -> Vec<String> {
    let spec = json!({
        "admissions": { "rpm": { "rate_limits": [limit] } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "rpm" }],
    });
    let (mut script, mut expect) = (String::new(), String::new());
    for (name, count) in routed {
        let header = format!("headers: {{ x-smg-tenant-id: {name} }}");
        script += &format!("  - send: {{ as: {name}, count: {count}, {header} }}\n");
        expect += &format!("  - answers: {{ of: {name}, status: 200 }}\n");
    }
    let gateway = if trusts {
        "gateway: { args: [--trust-tenant-header] }"
    } else {
        ""
    };
    let cell = rate_cell(gateway, &script, &expect);
    let answers = routed
        .iter()
        .map(|(name, count)| ((*name).to_string(), burst(0, *count)));
    let seen = Seen {
        answers: answers.collect(),
        ..Seen::default()
    };
    let passed: u64 = routed.iter().map(|(_, count)| count).sum();
    let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
    page.extend(rl_rows("rpm", "0", passed as f64));
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_millis(100);
    rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &page)],
        window,
        None,
        &fill,
    )
}

#[test]
fn a_named_tenant_is_held_to_its_own_requests_a_minute() {
    let limit = json!({
        "requests_per_minute": 2,
        "mode": "enforce",
        "tenants": { "header:red": { "requests_per_minute": 3 } },
    });
    let found =
        |red: u64, blue: u64| found_under(limit.clone(), true, &[("red", red), ("blue", blue)]);

    // `red` routes its own three a minute, and `blue` the limit's two.
    assert_eq!(found(3, 2), Vec::<String>::new());
    let over = found(4, 2);
    assert_eq!(over.len(), 1, "{over:?}");
    assert!(over[0].contains("tenant `header:red`"), "{over:?}");
    let over = found(3, 3);
    assert_eq!(over.len(), 1, "{over:?}");
    assert!(over[0].contains("tenant `header:blue`"), "{over:?}");
}

/// The gateway keys a caller that states no trusted tenant by its address, the bed's loopback:
/// an entry under that key gives the caller its own number.
#[test]
fn a_caller_with_no_trusted_tenant_is_held_by_the_gateways_key_for_its_address() {
    let limit = json!({
        "requests_per_minute": 2,
        "mode": "enforce",
        "tenants": { "ip:127.0.0.1": { "requests_per_minute": 5 } },
    });
    let found = |count: u64| found_under(limit.clone(), false, &[("red", count)]);

    assert_eq!(found(3), Vec::<String>::new());
    // Six are over its five: in its window, and on the limit's counter.
    let over = found(6);
    assert_eq!(over.len(), 2, "{over:?}");
    let held = "routed 6 requests for tenant `ip:127.0.0.1`";
    assert!(over[1].contains(held), "{over:?}");
    assert!(over[1].ends_with("above the window limit of 5"), "{over:?}");
}

#[test]
fn gateway_token_rate_limit_metric_and_sliding_window_catch_excess() {
    let spec = json!({ "bindings": [{ "match": { "model": "*" }, "profile": "default" }] });
    let cell = rate_cell(
        "gateway: { args: [--max-concurrent-requests, \"3\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: burst, count: 4 }",
        "  - answers: { of: burst, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let seen = Seen {
        received: BTreeMap::from([("a".to_string(), 4)]),
        answers: BTreeMap::from([(
            "burst".to_string(),
            vec![
                timed_answer(Some("a"), 3000, 3020),
                timed_answer(Some("a"), 3010, 3030),
                timed_answer(Some("a"), 3020, 3040),
                timed_answer(Some("a"), 3030, 3050),
            ],
        )]),
        ..Seen::default()
    };
    let ok_metric = [sample(
        "smg_http_rate_limit_total",
        &[("result", "allowed")],
        4.0,
    )];
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &ok_metric)],
        Duration::from_secs(4),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("gateway routed 4 requests")
            && findings[0].contains("window limit of 3"),
        "{findings:?}"
    );

    let over_metric = rate_limit::check(
        &cell,
        &spec,
        &Seen::default(),
        &[("gateway", &ok_metric)],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert_eq!(over_metric.len(), 1, "{over_metric:?}");
    assert!(over_metric[0].contains("allowed 4"), "{over_metric:?}");

    let missing = rate_limit::check(
        &cell,
        &spec,
        &Seen {
            received: BTreeMap::from([("a".to_string(), 1)]),
            ..Seen::default()
        },
        &[("gateway", &[])],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert_eq!(missing.len(), 1, "{missing:?}");
    assert!(
        missing[0].contains("shows no `smg_http_rate_limit_total`"),
        "{missing:?}"
    );
}

#[tokio::test]
async fn check_reads_controller_metrics_for_rate_limit_and_at_rest_rules() {
    use std::path::PathBuf;

    use crate::bed::tests::{bed_of, idle_admin, metrics_of, with_admin, with_controller, writing};

    let http_page = |body: &'static str| {
        writing(move |_| {
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    };
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = idle_admin("http:7001", 3);
    with_admin(&mut bed, "a", &admin, "http:7001");
    let gw_body = concat!(
        "smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n",
        "smg_admission_inflight 0\n",
        "smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 3\n",
        "smg_policy_hosts 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"two\",rate_limit=\"0\",result=\"passed\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"two\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"two\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    );
    let ctl_body = concat!(
        "smg_policy_admission_rate_limit_requests_total{admission=\"two\",rate_limit=\"0\",result=\"passed\"} 3\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"two\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"two\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    );
    *metrics_of(&mut bed) = format!("{}/metrics", http_page(gw_body));
    with_controller(
        &mut bed,
        "lead",
        "127.0.0.1:1",
        &format!("{}/metrics", http_page(ctl_body)),
    );

    let cell = Loaded {
        name: "rate/controller".to_string(),
        dir: PathBuf::new(),
        cell: rate_cell(
            "controller: { replicas: [lead] }",
            "  - send: { as: burst, count: 3 }",
            "  - answers: { of: burst, status: 200 }",
        ),
        spec_text: br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  two:
    rate_limits:
      - shared: true
        requests_per_minute: 2
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: two
"#
        .to_vec(),
        specs: BTreeMap::new(),
    };
    let seen = Seen {
        metrics: metrics::parse(gw_body),
        metrics_of: BTreeMap::from([("lead".to_string(), metrics::parse(ctl_body))]),
        duration: Duration::from_millis(100),
        ..Seen::default()
    };
    let client = http::client().unwrap();
    let findings = check(&cell, &seen, &bed, &client).await;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("`lead`: rate limit:") && findings[0].contains("passed 3"),
        "{findings:?}"
    );
}

#[test]
fn non_finite_rate_limit_samples_are_findings() {
    let policy_spec = json!({
        "admissions": {
            "ten": {
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 10, "mode": "enforce" },
                    { "shared": false, "requests_per_minute": 10, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }],
    });
    let policy_cell = rate_cell(
        "",
        "  - send: { as: burst, count: 1 }",
        "  - answers: { of: burst, status: 200 }",
    );
    let gw_spec = json!({ "bindings": [{ "match": { "model": "*" }, "profile": "default" }] });
    let gw_cell = rate_cell(
        "gateway: { args: [--max-concurrent-requests, \"3\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: burst, count: 1 }",
        "  - answers: { of: burst, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_millis(500);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
        page.extend(rl_rows("ten", "0", bad));
        page.extend(rl_rows("ten", "1", bad));
        let findings = rate_limit::check(
            &policy_cell,
            &policy_spec,
            &Seen::default(),
            &[("gateway", &page)],
            window,
            None,
            &fill,
        );
        assert_eq!(findings.len(), 2, "bad={bad}: {findings:?}");
        assert!(
            findings
                .iter()
                .all(|finding| finding.contains("not finite")),
            "bad={bad}: {findings:?}"
        );

        let gw_page = [sample(
            "smg_http_rate_limit_total",
            &[("result", "allowed")],
            bad,
        )];
        let findings = rate_limit::check(
            &gw_cell,
            &gw_spec,
            &Seen::default(),
            &[("gateway", &gw_page)],
            window,
            None,
            &fill,
        );
        assert_eq!(findings.len(), 1, "bad={bad}: {findings:?}");
        assert!(
            findings[0].contains("not finite"),
            "bad={bad}: {findings:?}"
        );
    }
}

#[tokio::test]
async fn at_rest_controller_scrape_error_names_the_controller() {
    use std::path::PathBuf;

    use crate::bed::tests::{bed_of, idle_admin, metrics_of, with_admin, with_controller, writing};

    let http_answer = |status: &'static str, body: &'static str| {
        writing(move |_| {
            format!(
                "HTTP/1.1 {status}\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    };
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = idle_admin("http:7001", 1);
    with_admin(&mut bed, "a", &admin, "http:7001");
    let gw_body = concat!(
        "smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n",
        "smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n",
    );
    *metrics_of(&mut bed) = format!("{}/metrics", http_answer("200 OK", gw_body));
    with_controller(
        &mut bed,
        "lead",
        "127.0.0.1:1",
        &format!(
            "{}/metrics",
            http_answer("500 Internal Server Error", "down")
        ),
    );

    let cell = Loaded {
        name: "rest/controller-error".to_string(),
        dir: PathBuf::new(),
        cell: rate_cell(
            "controller: { replicas: [lead] }",
            "  - send: { as: one, count: 1 }",
            "  - answers: { of: one, status: 200 }",
        ),
        spec_text: br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: default
"#
        .to_vec(),
        specs: BTreeMap::new(),
    };
    let seen = Seen {
        metrics: metrics::parse(gw_body),
        ..Seen::default()
    };
    let client = http::client().unwrap();
    let findings = check(&cell, &seen, &bed, &client).await;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("controller `lead`'s metrics page")
            && !findings[0].contains("the gateway"),
        "{findings:?}"
    );
}

#[test]
fn two_gateways_rate_limits_and_rest_rules_check_each_gateway() {
    let policy_spec = json!({
        "admissions": {
            "ten": {
                "share": 0.5,
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 4, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }],
    });
    let two_gw_cell = rate_cell(
        "gateways: [g1, g2]\ngateway: { args: [--max-concurrent-requests, \"2\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: first, via: g1, count: 2 }\n  - send: { as: second, via: g2, count: 3 }",
        "  - answers: { of: first, status: 200 }\n  - answers: { of: second, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_millis(200);
    let rl_sample = |v: f64| rl_rows("ten", "0", v);
    let gw_sample = |v: f64| sample("smg_http_rate_limit_total", &[("result", "allowed")], v);

    let ok_seen = Seen {
        answers: BTreeMap::from([
            (
                "first".to_string(),
                vec![
                    timed_answer(Some("a"), 0, 10),
                    timed_answer(Some("a"), 10, 20),
                ],
            ),
            (
                "second".to_string(),
                vec![
                    timed_answer(Some("a"), 0, 10),
                    timed_answer(Some("a"), 10, 20),
                    timed_answer(None, 20, 30),
                ],
            ),
        ]),
        ..Seen::default()
    };
    let mut g1_ok = rl_sample(2.0).to_vec();
    g1_ok.push(gw_sample(2.0));
    let mut g2_ok = rl_sample(2.0).to_vec();
    g2_ok.push(gw_sample(2.0));
    assert!(rate_limit::check(
        &two_gw_cell,
        &policy_spec,
        &ok_seen,
        &[("g1", &g1_ok), ("g2", &g2_ok)],
        window,
        None,
        &fill
    )
    .is_empty());

    let mut g2_over = rl_sample(3.0).to_vec();
    g2_over.push(gw_sample(f64::NAN));
    let g2_burst = Seen {
        answers: BTreeMap::from([
            (
                "first".to_string(),
                vec![
                    timed_answer(Some("a"), 0, 10),
                    timed_answer(Some("a"), 10, 20),
                ],
            ),
            (
                "second".to_string(),
                vec![
                    timed_answer(Some("a"), 0, 10),
                    timed_answer(Some("a"), 10, 20),
                    timed_answer(Some("a"), 20, 30),
                ],
            ),
        ]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &two_gw_cell,
        &policy_spec,
        &g2_burst,
        &[("g1", &g1_ok), ("g2", &g2_over)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 4, "{findings:?}");
    assert!(
        findings.iter().all(|f| f.starts_with("`g2`: rate limit:")),
        "{findings:?}"
    );

    let mut g1_ctl = rl_sample(0.0).to_vec();
    g1_ctl.push(gw_sample(2.0));
    let mut g2_ctl = rl_sample(0.0).to_vec();
    g2_ctl.push(gw_sample(2.0));
    let ctl_page = rl_sample(4.0);
    let findings = rate_limit::check(
        &two_gw_cell,
        &policy_spec,
        &g2_burst,
        &[("g1", &g1_ctl), ("g2", &g2_ctl)],
        Duration::from_secs(5),
        Some(("lead", &ctl_page)),
        &fill,
    );
    assert!(
        findings.iter().any(|f| {
            f.starts_with("rate limit: admission `ten`") && f.contains("routed 5 requests")
        }),
        "{findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.starts_with("`g2`: rate limit: gateway routed 3 requests")),
        "{findings:?}"
    );

    let credit_labels = [
        ("admission", "gate"),
        ("model", "m"),
        ("role", "single"),
        ("load_limit", "0"),
    ];
    let credits = [CreditLimit {
        admission: "gate".to_string(),
        role: "single".to_string(),
        load_limit: "0".to_string(),
    }];
    let read = AtRest {
        booked: vec![],
        gateways: vec![
            ("g1".to_string(), vec![]),
            (
                "g2".to_string(),
                vec![
                    sample("smg_admission_inflight", &[], 1.0),
                    sample(LOAD_LIMIT_USE, &credit_labels, 0.5),
                    sample(LOAD_LIMIT_WORKERS, &credit_labels, 1.0),
                ],
            ),
        ],
        controller: None,
    };
    let sent = BTreeMap::from([("g1".to_string(), 0), ("g2".to_string(), 0)]);
    let findings = rules_at_rest(&read, &[], &credits, &sent);
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings
            .iter()
            .all(|f| f.starts_with("`g2`: nothing held at rest:")),
        "{findings:?}"
    );
}

#[test]
fn scheduler_gauges_are_not_checked_on_live_nothing_held() {
    let page = [
        sample("smg_scheduler_inflight", &[("class", "default")], 1.0),
        sample("smg_scheduler_queue_depth", &[("class", "default")], 1.0),
    ];
    assert!(nothing_held(&page, &[]).is_empty());
}

#[tokio::test]
async fn settle_after_waits_for_fresh_scheduler_sample_and_catches_leak() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    let ticked = Arc::new(AtomicBool::new(false));
    let ticked_read = Arc::clone(&ticked);
    let ready_flag = Arc::clone(&ticked);
    let deadline = Notify::new();
    let mut reads = 0;
    let findings = settle_after(
        async move {
            yield_now().await;
            ready_flag.store(true, Ordering::SeqCst);
        },
        || deadline.notified(),
        || {
            reads += 1;
            let val = if ticked_read.load(Ordering::SeqCst) {
                1.0
            } else {
                0.0
            };
            if reads > 1 {
                deadline.notify_one();
            }
            async move {
                if reads > 1 {
                    yield_now().await;
                }
                Ok(vec![("gateway".to_string(), scheduler_page(val, 0.0))])
            }
        },
        |pages| scheduler_rules_at_rest(pages),
    )
    .await;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("smg_scheduler_inflight") && findings[0].contains("reads 1"),
        "{findings:?}"
    );

    let mut attempt = 0;
    let cleared = settle_after(
        ready(()),
        pending,
        || {
            attempt += 1;
            let val = if attempt == 1 { 1.0 } else { 0.0 };
            async move { Ok(vec![("gateway".to_string(), scheduler_page(val, 0.0))]) }
        },
        |pages| scheduler_rules_at_rest(pages),
    )
    .await;
    assert!(cleared.is_empty(), "{cleared:?}");
}

#[test]
fn ttl_backed_sent_credit_is_excluded_while_in_flight_remains() {
    let spec = json!({
        "profiles": {
            "timed": { "pick": "round-robin", "sent_ttl_ms": 60000 },
        },
        "admissions": {
            "ttl_adm": {
                "load_limits": {
                    "single": [
                        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] },
                    ]
                },
            },
        },
        "bindings": [
            { "match": { "model": "*" }, "profile": "timed", "admission": "ttl_adm" },
        ],
    });
    assert_eq!(
        credit_limits(&spec),
        [CreditLimit {
            admission: "ttl_adm".to_string(),
            role: "single".to_string(),
            load_limit: "1".to_string(),
        }]
    );
}

#[test]
fn controller_local_fallback_checks_gateway_windows_and_missing_gw_counter_blocks_ctl_window() {
    let spec = json!({
        "admissions": {
            "burst": {
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 60, "burst_s": 2, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "burst" }],
    });
    let cell = rate_cell(
        "controller: { replicas: [lead] }",
        "  - send: { as: later, count: 3 }",
        "  - answers: { of: later, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let seen = Seen {
        answers: BTreeMap::from([(
            "later".to_string(),
            vec![
                timed_answer(Some("a"), 4000, 4030),
                timed_answer(Some("a"), 4005, 4040),
                timed_answer(Some("a"), 4010, 4050),
            ],
        )]),
        ..Seen::default()
    };
    let rl = |result: &str, value: f64| {
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "burst"),
                ("rate_limit", "0"),
                ("result", result),
            ],
            value,
        )
    };
    let hosts = sample("smg_policy_hosts", &[], 0.0);

    let ctl_zero = [
        rl("passed", 0.0),
        rl("no-tenant", 0.0),
        rl("past-bound", 0.0),
    ];
    let gw_fallback = [
        hosts.clone(),
        rl("passed", 3.0),
        rl("no-tenant", 0.0),
        rl("past-bound", 0.0),
    ];
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &gw_fallback)],
        Duration::from_secs(5),
        Some(("lead", &ctl_zero)),
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("routed 3 requests") && findings[0].contains("window limit of 2"),
        "{findings:?}"
    );

    let ctl_uncounted = [
        rl("passed", 0.0),
        rl("no-tenant", 1.0),
        rl("past-bound", 0.0),
    ];
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &gw_fallback)],
        Duration::from_secs(5),
        Some(("lead", &ctl_uncounted)),
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");

    let ctl_active = [
        rl("passed", 3.0),
        rl("no-tenant", 0.0),
        rl("past-bound", 0.0),
    ];
    let gw_missing = [hosts];
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &gw_missing)],
        Duration::from_secs(5),
        Some(("lead", &ctl_active)),
        &fill,
    );
    assert_eq!(findings.len(), 3, "{findings:?}");
    assert!(
        findings.iter().all(|f| f.contains("shows no")),
        "{findings:?}"
    );
}

#[test]
fn a_restarted_controllers_page_does_not_put_earlier_admissions_on_a_gateway() {
    let spec = json!({
        "admissions": {
            "ten": {
                "share": 0.5,
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 10, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }],
    });
    let cell = rate_cell(
        "controller: { replicas: [lead] }\ngateways: [g1, g2]",
        "  - send: { as: under, via: g1, count: 6 }\n  - kill: lead\n  \
         - send: { as: alone, via: g2, count: 6 }\n  - restart: lead",
        "  - answers: { of: under, status: 200 }\n  - answers: { of: alone, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_secs(5);
    let page = |passed: f64| rl_rows("ten", "0", passed);
    let six = |from: u64, passed: u64| -> Vec<script::Answer> {
        (0..6)
            .map(|at| {
                timed_answer(
                    (at < passed).then_some("a"),
                    from + at * 10,
                    from + at * 10 + 10,
                )
            })
            .collect()
    };
    let seen = |alone: u64| Seen {
        answers: BTreeMap::from([
            ("under".to_string(), six(0, 6)),
            ("alone".to_string(), six(1000, alone)),
        ]),
        ..Seen::default()
    };

    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen(1),
        &[("g1", &page(0.0)), ("g2", &page(1.0))],
        window,
        Some(("lead", &page(0.0))),
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");

    for counted in [5.0, 0.0] {
        let findings = rate_limit::check(
            &cell,
            &spec,
            &seen(6),
            &[("g1", &page(0.0)), ("g2", &page(counted))],
            window,
            Some(("lead", &page(0.0))),
            &fill,
        );
        assert_eq!(findings.len(), 1, "`g2` counts {counted}: {findings:?}");
        assert!(
            findings[0].starts_with("`g2`: rate limit:")
                && findings[0].contains("routed 6 requests")
                && findings[0].contains("window limit of 5"),
            "`g2` counts {counted}: {findings:?}"
        );
    }
}

#[test]
fn a_controllers_answers_are_held_on_the_process_that_ran_when_they_were_sent() {
    let spec = |shared: bool, per_minute: u64| {
        json!({
            "admissions": { "ten": { "share": 1, "rate_limits": [
                { "shared": shared, "requests_per_minute": per_minute, "mode": "enforce" },
            ] } },
            "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }],
        })
    };
    let cell = rate_cell(
        "controller: { replicas: [lead] }",
        "  - send: { as: first, count: 11 }\n  - restart: lead\n  - send: { as: second, count: 11 }",
        "  - answers: { of: first, status: 200 }\n  - answers: { of: second, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let check = |spec: &Value, first: u64, second: u64, passed: f64| {
        let seen = Seen {
            answers: BTreeMap::from([
                ("first".to_string(), burst(0, first)),
                ("second".to_string(), burst(2000, second)),
            ]),
            ..Seen::default()
        };
        rate_limit::check(
            &cell,
            spec,
            &seen,
            &[("gateway", &rl_rows("ten", "0", 0.0))],
            Duration::from_secs(10),
            Some(("lead", &rl_rows("ten", "0", passed))),
            &fill,
        )
    };
    let over = "rate limit: admission `ten` rate_limit `0` routed 11 requests in 0.110 s, above \
                the window limit of 10";

    assert_eq!(check(&spec(true, 10), 11, 10, 10.0), [over]);
    assert_eq!(check(&spec(true, 10), 10, 11, 11.0), [over]);
    let within = check(&spec(true, 10), 10, 10, 10.0);
    assert!(within.is_empty(), "{within:?}");

    // A limit by tenant is held on answers only where a page says that every request was
    // counted. No page is left of the process that the restart ended: of three answers under
    // each process, over a limit of two, the later three alone are a finding.
    let later = "rate limit: admission `ten` rate_limit `0` routed 3 requests for tenant `ip:127.0.0.1` in \
                 0.030 s, above the window limit of 2";
    assert_eq!(check(&spec(false, 2), 3, 3, 2.0), [later]);
    let earlier = check(&spec(false, 2), 3, 2, 2.0);
    assert!(earlier.is_empty(), "{earlier:?}");
}

#[test]
fn a_gateways_answers_under_a_frozen_controller_are_held_on_the_gateway() {
    let spec = json!({
        "admissions": { "two": { "share": 1, "rate_limits": [
            { "shared": true, "requests_per_minute": 60, "burst_s": 2, "mode": "enforce" },
        ] } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "two" }],
    });
    let fill = |text: &str, _: u32| text.to_string();
    let check = |script: &str, sends: &[(&str, u64)], gateway: f64, controller: f64| {
        let expect: String = sends
            .iter()
            .map(|(send, _)| format!("  - answers: {{ of: {send}, status: 200 }}\n"))
            .collect();
        let answers = sends.iter().zip([1000, 3000]);
        let seen = Seen {
            answers: answers
                .map(|(&(send, count), from)| (send.to_string(), burst(from, count)))
                .collect(),
            ..Seen::default()
        };
        rate_limit::check(
            &rate_cell("controller: { replicas: [lead] }", script, &expect),
            &spec,
            &seen,
            &[("gateway", &rl_rows("two", "0", gateway))],
            Duration::from_secs(5),
            Some(("lead", &rl_rows("two", "0", controller))),
            &fill,
        )
    };
    let over = "rate limit: admission `two` rate_limit `0` routed 3 requests in 0.030 s, above \
                the window limit of 2";

    let restarted = "  - pause: lead\n  - send: { as: alone, count: 3 }\n  - restart: lead";
    let killed = "  - kill: lead\n  - send: { as: alone, count: 3 }\n  - restart: lead";
    let woken = "  - pause: lead\n  - send: { as: alone, count: 3 }\n  - resume: lead\n  \
                 - send: { as: under, count: 2 }";
    let sends = [("alone", 3), ("under", 2)];
    for counted in [3.0, 0.0] {
        let held = [
            check(restarted, &sends[..1], counted, 0.0),
            check(killed, &sends[..1], counted, 0.0),
            check(woken, &sends, counted, 2.0),
        ];
        assert_eq!(held, [[over]; 3], "the gateway counts {counted}");
    }

    let mixed = "  - send: { as: under, count: 3 }\n  - pause: lead\n  - resume: lead";
    let unknown = check(mixed, &[("under", 3)], 1.0, 2.0);
    assert!(unknown.is_empty(), "{unknown:?}");

    let plain = "  - send: { as: under, count: 3 }";
    assert_eq!(check(plain, &[("under", 3)], 0.0, 0.0), [over]);
}

#[test]
fn per_tenant_passed_counter_is_bounded_even_when_shed_requests_have_no_worker() {
    let spec = json!({
        "admissions": {
            "rpm": {
                "rate_limits": [
                    { "shared": false, "requests_per_minute": 2, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "rpm" }],
    });
    let cell = rate_cell(
        "",
        "  - send: { as: burst, count: 3 }",
        "  - answers: { of: burst, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let seen = Seen {
        answers: BTreeMap::from([(
            "burst".to_string(),
            vec![
                timed_answer(Some("a"), 0, 10),
                timed_answer(Some("a"), 10, 20),
                timed_answer(None, 20, 30),
            ],
        )]),
        ..Seen::default()
    };
    let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
    page.extend(rl_rows("rpm", "0", 3.0));
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &page)],
        Duration::from_secs(1),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("passed 3") && findings[0].contains("above the limit's 2"),
        "{findings:?}"
    );

    let two_tenant_cell = rate_cell(
        "gateway: { args: [--trust-tenant-header] }",
        "  - send: { as: red, count: 3, headers: { x-smg-tenant-id: red } }\n  - send: { as: blue, open: true, count: 2, headers: { x-smg-tenant-id: blue } }",
        "  - answers: { of: red, status: 200 }",
    );
    let mut five_passed = vec![sample("smg_policy_hosts", &[], 0.0)];
    five_passed.extend(rl_rows("rpm", "0", 5.0));
    let findings = rate_limit::check(
        &two_tenant_cell,
        &spec,
        &Seen::default(),
        &[("gateway", &five_passed)],
        Duration::from_secs(1),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("passed 5")
            && findings[0].contains("at most 2 tenant(s)")
            && findings[0].contains("above the limit's 4"),
        "{findings:?}"
    );
}

#[test]
fn multi_gateway_open_only_send_still_requires_legacy_rate_limit_counter() {
    let spec = json!({ "bindings": [{ "match": { "model": "*" }, "profile": "default" }] });
    let cell = rate_cell(
        "gateways: [g1, g2]\ngateway: { args: [--max-concurrent-requests, \"2\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: first, via: g1, count: 1 }\n  - send: { as: open, via: g2, open: true, count: 1 }",
        "  - answers: { of: first, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let seen = Seen {
        received: BTreeMap::from([("a".to_string(), 2)]),
        answers: BTreeMap::from([("first".to_string(), vec![timed_answer(Some("a"), 0, 10)])]),
        ..Seen::default()
    };
    let g1_page = [sample(
        "smg_http_rate_limit_total",
        &[("result", "allowed")],
        1.0,
    )];
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("g1", &g1_page), ("g2", &[])],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("`g2`: rate limit:")
            && findings[0].contains("shows no `smg_http_rate_limit_total`"),
        "{findings:?}"
    );
}

#[test]
fn unreadable_policy_hosts_sample_reports_finding_instead_of_widening_auto_share() {
    let spec = json!({
        "admissions": {
            "auto_rl": {
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 4, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "auto_rl" }],
    });
    let cell = rate_cell(
        "",
        "  - send: { as: burst, count: 3 }",
        "  - answers: { of: burst, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_millis(200);
    let passed = rl_rows("auto_rl", "0", 3.0);

    let missing = rate_limit::check(
        &cell,
        &spec,
        &Seen::default(),
        &[("gateway", &passed)],
        window,
        None,
        &fill,
    );
    assert_eq!(missing.len(), 1, "{missing:?}");
    assert!(missing[0].contains("smg_policy_hosts"), "{missing:?}");

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 1.5] {
        let mut page = vec![sample("smg_policy_hosts", &[], bad)];
        page.extend(passed.clone());
        let findings = rate_limit::check(
            &cell,
            &spec,
            &Seen::default(),
            &[("gateway", &page)],
            window,
            None,
            &fill,
        );
        assert_eq!(findings.len(), 1, "bad={bad}: {findings:?}");
        assert!(
            findings[0].contains("smg_policy_hosts"),
            "bad={bad}: {findings:?}"
        );
    }

    let mut two_hosts = vec![sample("smg_policy_hosts", &[], 2.0)];
    two_hosts.extend(passed.clone());
    let findings = rate_limit::check(
        &cell,
        &spec,
        &Seen::default(),
        &[("gateway", &two_hosts)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("passed 3"), "{findings:?}");

    let mut zero_hosts = vec![sample("smg_policy_hosts", &[], 0.0)];
    zero_hosts.extend(passed);
    assert!(rate_limit::check(
        &cell,
        &spec,
        &Seen::default(),
        &[("gateway", &zero_hosts)],
        window,
        None,
        &fill,
    )
    .is_empty());
}

#[test]
fn missing_gateway_attribution_counter_under_controller_reports_finding() {
    let spec = json!({
        "admissions": {
            "burst": {
                "rate_limits": [
                    { "shared": true, "requests_per_minute": 60, "burst_s": 2, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "burst" }],
    });
    let cell = rate_cell(
        "controller: { replicas: [lead] }",
        "  - send: { as: later, count: 3 }",
        "  - answers: { of: later, status: 200 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let seen = Seen {
        answers: BTreeMap::from([(
            "later".to_string(),
            vec![
                timed_answer(Some("a"), 4000, 4030),
                timed_answer(Some("a"), 4005, 4040),
                timed_answer(Some("a"), 4010, 4050),
            ],
        )]),
        ..Seen::default()
    };
    let rl = |result: &str, value: f64| {
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "burst"),
                ("rate_limit", "0"),
                ("result", result),
            ],
            value,
        )
    };
    let ctl_active = [
        rl("passed", 3.0),
        rl("no-tenant", 0.0),
        rl("past-bound", 0.0),
    ];
    let gw_missing_passed = [
        sample("smg_policy_hosts", &[], 0.0),
        rl("no-tenant", 0.0),
        rl("past-bound", 0.0),
    ];
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &gw_missing_passed)],
        Duration::from_secs(5),
        Some(("lead", &ctl_active)),
        &fill,
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("shows no") && f.contains("passed row")),
        "{findings:?}"
    );
}

#[test]
fn canary_ttl_does_not_suppress_primary_dispatch_credit_check() {
    let spec = json!({
        "profiles": {
            "plain": { "pick": "round-robin" },
            "timed": { "pick": "round-robin", "sent_ttl_ms": 60000 },
        },
        "admissions": {
            "single_adm": {
                "load_limits": {
                    "single": [
                        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
                    ]
                },
            },
            "pd_adm": {
                "load_limits": {
                    "prefill": [
                        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
                    ],
                    "decode": [
                        { "limit": 4, "metrics": [{ "name": "sent.requests" }] },
                    ],
                },
            },
        },
        "bindings": [
            {
                "match": { "model": "a" },
                "profile": "plain",
                "canary": { "profile": "timed", "percent": 10 },
                "admission": "single_adm",
            },
            {
                "match": { "model": "b" },
                "plan": "pd-pair",
                "profile": { "prefill": "timed", "decode": "plain" },
                "admission": "pd_adm",
            },
        ],
    });
    assert_eq!(
        credit_limits(&spec),
        [
            CreditLimit {
                admission: "pd_adm".to_string(),
                role: "decode".to_string(),
                load_limit: "0".to_string(),
            },
            CreditLimit {
                admission: "single_adm".to_string(),
                role: "single".to_string(),
                load_limit: "0".to_string(),
            },
        ]
    );
}

#[tokio::test]
async fn scheduler_missing_gauges_after_busy_reading_fails_settle_after() {
    let deadline = Notify::new();
    let mut attempt = 0;
    let findings = settle_after(
        ready(()),
        || deadline.notified(),
        || {
            attempt += 1;
            if attempt > 2 {
                deadline.notify_one();
            }
            async move {
                if attempt > 2 {
                    yield_now().await;
                }
                let page = if attempt == 1 {
                    vec![sample(
                        "smg_scheduler_inflight",
                        &[("class", "default")],
                        1.0,
                    )]
                } else {
                    Vec::new()
                };
                Ok(vec![("gateway".to_string(), page)])
            }
        },
        |pages| scheduler_rules_at_rest(pages),
    )
    .await;
    assert!(
        findings
            .iter()
            .any(|f| f.contains("shows no `smg_scheduler_inflight`"))
            && findings
                .iter()
                .any(|f| f.contains("shows no `smg_scheduler_queue_depth`")),
        "{findings:?}"
    );
}

#[test]
fn gateway_supplied_request_id_tenant_header_does_not_false_positive() {
    let spec = json!({
        "explain": { "sample": 1 },
        "admissions": {
            "one": {
                "rate_limits": [
                    { "shared": false, "requests_per_minute": 1, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "one" }],
    });
    let fill = |text: &str, number: u32| text.replace("${n}", &number.to_string());
    let window = Duration::from_secs(1);
    let page = |passed: f64| {
        [
            sample("smg_policy_hosts", &[], 0.0),
            sample(
                "smg_policy_admission_rate_limit_requests_total",
                &[
                    ("admission", "one"),
                    ("rate_limit", "0"),
                    ("result", "passed"),
                ],
                passed,
            ),
            sample(
                "smg_policy_admission_rate_limit_requests_total",
                &[
                    ("admission", "one"),
                    ("rate_limit", "0"),
                    ("result", "no-tenant"),
                ],
                0.0,
            ),
            sample(
                "smg_policy_admission_rate_limit_requests_total",
                &[
                    ("admission", "one"),
                    ("rate_limit", "0"),
                    ("result", "past-bound"),
                ],
                0.0,
            ),
        ]
    };

    let distinct_req_ids = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id] }",
        "  - send: { as: a, open: true, count: 1, headers: { x-request-id: req-a } }\n  - send: { as: b, open: true, count: 1, headers: { x-request-id: req-b } }",
        "  - received: { a: 0 }",
    );
    let findings = rate_limit::check(
        &distinct_req_ids,
        &spec,
        &Seen::default(),
        &[("gateway", &page(2.0))],
        window,
        None,
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");

    let generated_ids = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id] }",
        "  - send: { as: a, open: true, count: 2 }",
        "  - received: { a: 0 }",
    );
    assert!(rate_limit::check(
        &generated_ids,
        &spec,
        &Seen::default(),
        &[("gateway", &page(2.0))],
        window,
        None,
        &fill,
    )
    .is_empty());
    let over_generated = rate_limit::check(
        &generated_ids,
        &spec,
        &Seen::default(),
        &[("gateway", &page(3.0))],
        window,
        None,
        &fill,
    );
    assert_eq!(over_generated.len(), 1, "{over_generated:?}");

    let same_req_id = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id] }",
        "  - send: { as: a, open: true, count: 2, headers: { x-request-id: shared } }",
        "  - received: { a: 0 }",
    );
    let over_same = rate_limit::check(
        &same_req_id,
        &spec,
        &Seen::default(),
        &[("gateway", &page(2.0))],
        window,
        None,
        &fill,
    );
    assert_eq!(over_same.len(), 1, "{over_same:?}");
    assert!(over_same[0].contains("passed 2"), "{over_same:?}");

    // Invalid inbound x-request-id is replaced per request by RequestIdLayer.
    let invalid_inbound = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-request-id] }",
        "  - send: { as: a, open: true, count: 2, headers: { x-request-id: \"   \" } }",
        "  - received: { a: 0 }",
    );
    assert!(rate_limit::check(
        &invalid_inbound,
        &spec,
        &Seen::default(),
        &[("gateway", &page(2.0))],
        window,
        None,
        &fill,
    )
    .is_empty());

    // `issue_session_id: true` also activates `restate` for `x-smg-request-id`.
    let issued_spec = json!({
        "sessions": { "s": { "issue_session_id": true } },
        "admissions": {
            "one": {
                "rate_limits": [
                    { "shared": false, "requests_per_minute": 1, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "sessions": "s", "admission": "one" }],
    });
    assert!(rate_limit::check(
        &distinct_req_ids,
        &issued_spec,
        &Seen::default(),
        &[("gateway", &page(2.0))],
        window,
        None,
        &fill,
    )
    .is_empty());
}

#[test]
fn harness_default_request_id_headers_share_one_tenant_bucket() {
    let spec = json!({
        "explain": { "sample": 1 },
        "admissions": {
            "one": {
                "rate_limits": [
                    { "shared": false, "requests_per_minute": 1, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "one" }],
    });
    let fill = |text: &str, number: u32| text.replace("${n}", &number.to_string());
    let window = Duration::from_secs(1);
    let page = [
        sample("smg_policy_hosts", &[], 0.0),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "one"),
                ("rate_limit", "0"),
                ("result", "passed"),
            ],
            2.0,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "one"),
                ("rate_limit", "0"),
                ("result", "no-tenant"),
            ],
            0.0,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "one"),
                ("rate_limit", "0"),
                ("result", "past-bound"),
            ],
            0.0,
        ),
    ];
    let seen = Seen {
        answers: BTreeMap::from([(
            "a".to_string(),
            vec![
                timed_answer(Some("a"), 10, 20),
                timed_answer(Some("a"), 30, 40),
            ],
        )]),
        duration: window,
        ..Seen::default()
    };

    for default_header in ["content-type", "accept", "content-length", "host"] {
        let cell = rate_cell(
            &format!(
                "gateway: {{ args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id, \
                 --request-id-headers, {default_header}] }}"
            ),
            "  - send: { as: a, count: 2 }",
            "  - answers: { of: a, status: 200 }",
        );
        let findings = rate_limit::check(
            &cell,
            &spec,
            &seen,
            &[("gateway", &page)],
            window,
            None,
            &fill,
        );
        assert_eq!(
            findings.len(),
            2,
            "default header `{default_header}` should flag counter and window: {findings:?}"
        );
        assert!(
            findings[0].contains("across at most 1 tenant(s)"),
            "{findings:?}"
        );
        assert!(findings[1].contains("routed 2 requests"), "{findings:?}");
    }

    let explicit_and_default = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, content-type] }",
        "  - send: { as: a, open: true, count: 1 }\n  - send: { as: b, open: true, count: 1, headers: { content-type: application/json } }",
        "  - received: { a: 0 }",
    );
    let findings = rate_limit::check(
        &explicit_and_default,
        &spec,
        &Seen::default(),
        &[("gateway", &page)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("across at most 1 tenant(s)"),
        "{findings:?}"
    );

    let varying_len = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id, --request-id-headers, content-length] }",
        "  - send: { as: a, open: true, count: 1, body: { model: mock-model, tag: x } }\n  - send: { as: b, open: true, count: 1, body: { model: mock-model, tag: longer } }",
        "  - received: { a: 0 }",
    );
    assert!(rate_limit::check(
        &varying_len,
        &spec,
        &Seen::default(),
        &[("gateway", &page)],
        window,
        None,
        &fill,
    )
    .is_empty());
}

#[test]
fn http1_padded_request_id_header_normalizes_before_validation() {
    let spec = json!({
        "explain": { "sample": 1 },
        "admissions": {
            "one": {
                "rate_limits": [
                    { "shared": false, "requests_per_minute": 1, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "one" }],
    });
    let fill = |text: &str, number: u32| text.replace("${n}", &number.to_string());
    let window = Duration::from_secs(1);
    let page = [
        sample("smg_policy_hosts", &[], 0.0),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "one"),
                ("rate_limit", "0"),
                ("result", "passed"),
            ],
            2.0,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "one"),
                ("rate_limit", "0"),
                ("result", "no-tenant"),
            ],
            0.0,
        ),
        sample(
            "smg_policy_admission_rate_limit_requests_total",
            &[
                ("admission", "one"),
                ("rate_limit", "0"),
                ("result", "past-bound"),
            ],
            0.0,
        ),
    ];
    let seen = Seen {
        answers: BTreeMap::from([(
            "a".to_string(),
            vec![
                timed_answer(Some("a"), 10, 20),
                timed_answer(Some("a"), 30, 40),
            ],
        )]),
        duration: window,
        ..Seen::default()
    };

    for (tenant_header, raw_id) in [
        ("x-request-id", "\" shared\""),
        ("x-request-id", "\"\\tshared\\t\""),
        ("x-smg-request-id", "\" shared \""),
    ] {
        let cell = rate_cell(
            &format!(
                "gateway: {{ args: [--trust-tenant-header, --tenant-header-name, {tenant_header}] }}"
            ),
            &format!("  - send: {{ as: a, count: 2, headers: {{ x-request-id: {raw_id} }} }}"),
            "  - answers: { of: a, status: 200 }",
        );
        let findings = rate_limit::check(
            &cell,
            &spec,
            &seen,
            &[("gateway", &page)],
            window,
            None,
            &fill,
        );
        assert_eq!(
            findings.len(),
            2,
            "padded ID {raw_id} on {tenant_header} should flag counter and window: {findings:?}"
        );
        assert!(
            findings[0].contains("across at most 1 tenant(s)"),
            "{findings:?}"
        );
        assert!(
            findings[1].contains("for tenant `header:shared`"),
            "{findings:?}"
        );
    }

    let internal_ws = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-request-id] }",
        "  - send: { as: a, open: true, count: 2, headers: { x-request-id: \"a b\" } }",
        "  - received: { a: 0 }",
    );
    assert!(rate_limit::check(
        &internal_ws,
        &spec,
        &Seen::default(),
        &[("gateway", &page)],
        window,
        None,
        &fill,
    )
    .is_empty());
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
    let findings = check(&loaded, &Seen::default(), &bed, &client).await;
    assert_eq!(
        findings,
        vec!["the rules could not read the cell's spec: its final spec file was not loaded"]
    );
}

#[tokio::test]
async fn live_spec_edit_checks_rate_limits_per_interval() {
    use crate::bed::tests::{metrics_of, writing};
    let http_page = |body: &'static str| {
        writing(move |_| {
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    };
    let before_spec = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  rpm:
    rate_limits:
      - shared: true
        requests_per_minute: 2
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let lower_spec = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  rpm:
    rate_limits:
      - shared: true
        requests_per_minute: 1
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let cell = rate_cell(
        "",
        "  - send: { as: before, count: 2 }\n  - spec: { file: lower.yaml }\n  - send: { as: after, count: 1 }",
        "  - answers: { of: before, status: 200 }\n  - answers: { of: after, status: 429 }",
    );
    let loaded = Loaded {
        name: "spec/lower-rpm".to_string(),
        dir: PathBuf::new(),
        cell,
        spec_text: before_spec.to_vec(),
        specs: BTreeMap::from([("lower.yaml".to_string(), lower_spec.to_vec())]),
    };
    let page_body = concat!(
        "smg_policy_hosts 0\n",
        "smg_worker_requests_active{worker=\"http://127.0.0.1:1\"} 0\n",
        "smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 2\n",
        "smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"429\"} 1\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"passed\"} 2\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    );
    let before_page = metrics::parse(concat!(
        "smg_policy_hosts 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"passed\"} 2\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    ));
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", http_page(page_body));
    let edit = script::SpecEdit {
        step_index: 1,
        before_page: before_page.clone(),
        before_at: Duration::from_millis(60),
        after_page: before_page,
        after_at: Duration::from_millis(100),
    };
    let seen = Seen {
        answers: BTreeMap::from([
            (
                "before".to_string(),
                vec![
                    timed_answer(Some("a"), 10, 40),
                    timed_answer(Some("a"), 20, 50),
                ],
            ),
            ("after".to_string(), vec![timed_answer(None, 200, 220)]),
        ]),
        metrics: metrics::parse(page_body),
        gateways: vec!["gateway".to_string()],
        duration: Duration::from_millis(300),
        spec_edits: vec![edit.clone()],
        ..Seen::default()
    };
    let client = http::client().unwrap();
    let findings = check(&loaded, &seen, &bed, &client).await;
    assert!(
        findings.is_empty(),
        "two legal pre-edit admissions at 2 RPM followed by reduction to 1 RPM should pass: {findings:?}"
    );

    let fill = |text: &str, _: u32| text.to_string();
    let over_after_page = metrics::parse(concat!(
        "smg_policy_hosts 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"passed\"} 4\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    ));
    let over_after_seen = Seen {
        answers: BTreeMap::from([
            (
                "before".to_string(),
                vec![
                    timed_answer(Some("a"), 10, 40),
                    timed_answer(Some("a"), 20, 50),
                ],
            ),
            (
                "after".to_string(),
                vec![
                    timed_answer(Some("a"), 150, 170),
                    timed_answer(Some("a"), 160, 180),
                ],
            ),
        ]),
        spec_edits: vec![edit],
        ..Seen::default()
    };
    let findings = rate_limit::check_loaded(
        &loaded,
        &over_after_seen,
        &[("gateway", &over_after_page)],
        Duration::from_millis(300),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].starts_with("`lower.yaml` from step 2: ")
            && findings[0].contains("passed 2")
            && findings[0].contains("above the limit's 1"),
        "{findings:?}"
    );
    assert!(
        findings[1].starts_with("`lower.yaml` from step 2: ")
            && findings[1].contains("routed 2 requests")
            && findings[1].contains("above the window limit of 1"),
        "{findings:?}"
    );

    let higher_spec = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  rpm:
    rate_limits:
      - shared: true
        requests_per_minute: 10
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let raised = Loaded {
        specs: BTreeMap::from([("lower.yaml".to_string(), higher_spec.to_vec())]),
        ..loaded.clone()
    };
    let over_before_page = metrics::parse(concat!(
        "smg_policy_hosts 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"passed\"} 3\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    ));
    let raised_seen = Seen {
        answers: BTreeMap::from([(
            "before".to_string(),
            vec![
                timed_answer(Some("a"), 10, 40),
                timed_answer(Some("a"), 20, 50),
                timed_answer(Some("a"), 30, 55),
            ],
        )]),
        spec_edits: vec![script::SpecEdit {
            step_index: 1,
            before_page: over_before_page.clone(),
            before_at: Duration::from_millis(60),
            after_page: over_before_page.clone(),
            after_at: Duration::from_millis(100),
        }],
        ..Seen::default()
    };
    let findings = rate_limit::check_loaded(
        &raised,
        &raised_seen,
        &[("gateway", &over_before_page)],
        Duration::from_millis(300),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].starts_with("startup spec: ") && findings[0].contains("passed 3"),
        "{findings:?}"
    );
    assert!(
        findings[1].starts_with("startup spec: ") && findings[1].contains("routed 3 requests"),
        "{findings:?}"
    );

    let missing_edit = rate_limit::check_loaded(
        &loaded,
        &Seen::default(),
        &[("gateway", &over_after_page)],
        Duration::from_millis(300),
        None,
        &fill,
    );
    assert_eq!(missing_edit.len(), 1, "{missing_edit:?}");
    assert!(
        missing_edit[0].contains("missing metrics snapshot"),
        "{missing_edit:?}"
    );
}

#[tokio::test]
async fn live_spec_edit_disabling_sampling_keeps_startup_request_id_restatement() {
    use crate::bed::tests::{metrics_of, writing};
    let http_page = |body: &'static str| {
        writing(move |_| {
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    };
    let startup_spec = br#"
apiVersion: smg.policy/v1
explain:
  sample: 1
profiles:
  default:
    pick: round-robin
admissions:
  rpm:
    rate_limits:
      - by: tenant
        requests_per_minute: 1
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let no_sample_spec = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  rpm:
    rate_limits:
      - by: tenant
        requests_per_minute: 1
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let cell = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id] }",
        "  - spec: { file: no-sample.yaml }\n  - send: { as: a, count: 1, headers: { x-request-id: req-a } }\n  - send: { as: b, count: 1, headers: { x-request-id: req-b } }",
        "  - answers: { of: a, status: 200 }\n  - answers: { of: b, status: 200 }",
    );
    let loaded = Loaded {
        name: "spec/drop-sample".to_string(),
        dir: PathBuf::new(),
        cell,
        spec_text: startup_spec.to_vec(),
        specs: BTreeMap::from([("no-sample.yaml".to_string(), no_sample_spec.to_vec())]),
    };
    let zero_page = metrics::parse(concat!(
        "smg_policy_hosts 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"passed\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    ));
    let page_body = concat!(
        "smg_policy_hosts 0\n",
        "smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 2\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"passed\"} 2\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"no-tenant\"} 0\n",
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"past-bound\"} 0\n",
    );
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", http_page(page_body));
    let edit = script::SpecEdit {
        step_index: 0,
        before_page: zero_page.clone(),
        before_at: Duration::from_millis(10),
        after_page: zero_page,
        after_at: Duration::from_millis(50),
    };
    let seen = Seen {
        answers: BTreeMap::from([
            ("a".to_string(), vec![timed_answer(Some("a"), 100, 120)]),
            ("b".to_string(), vec![timed_answer(Some("a"), 110, 130)]),
        ]),
        metrics: metrics::parse(page_body),
        gateways: vec!["gateway".to_string()],
        duration: Duration::from_millis(200),
        spec_edits: vec![edit.clone()],
        ..Seen::default()
    };
    let client = http::client().unwrap();
    let findings = check(&loaded, &seen, &bed, &client).await;
    assert!(
        findings.is_empty(),
        "standalone gateway keeps startup request-id restatement after sampling is disabled: {findings:?}"
    );

    let same_id = Loaded {
        cell: rate_cell(
            "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id] }",
            "  - spec: { file: no-sample.yaml }\n  - send: { as: both, count: 2, headers: { x-request-id: req-a } }",
            "  - answers: { of: both, status: 200 }",
        ),
        ..loaded
    };
    let fill = |text: &str, _: u32| text.to_string();
    let same_seen = Seen {
        answers: BTreeMap::from([(
            "both".to_string(),
            vec![
                timed_answer(Some("a"), 100, 120),
                timed_answer(Some("a"), 110, 130),
            ],
        )]),
        spec_edits: vec![edit],
        ..Seen::default()
    };
    let findings = rate_limit::check_loaded(
        &same_id,
        &same_seen,
        &[("gateway", &metrics::parse(page_body))],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("passed 2") && findings[0].contains("at most 1 tenant(s)"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("for tenant `header:req-a`"),
        "{findings:?}"
    );
}

#[test]
fn non_ascii_direct_tenant_header_falls_back_to_ip_without_hiding_request_id_presence() {
    let spec = json!({
        "admissions": {
            "rpm": {
                "rate_limits": [
                    { "by": "tenant", "requests_per_minute": 1, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "rpm" }],
    });
    let fill = |text: &str, _: u32| text.to_string();
    let window = Duration::from_secs(1);
    let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
    page.extend(rl_rows("rpm", "0", 2.0));

    let distinct = rate_cell(
        "gateway: { args: [--trust-tenant-header, --request-id-headers, content-type, x-smg-tenant-id] }",
        "  - send: { as: ascii, count: 1, headers: { x-smg-tenant-id: blue } }\n  - send: { as: nbsp, count: 1, headers: { x-smg-tenant-id: \"blue\\u00a0\" } }",
        "  - answers: { of: ascii, status: 200 }\n  - answers: { of: nbsp, status: 200 }",
    );
    let seen = Seen {
        answers: BTreeMap::from([
            ("ascii".to_string(), vec![timed_answer(Some("a"), 0, 20)]),
            ("nbsp".to_string(), vec![timed_answer(Some("a"), 10, 30)]),
        ]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &distinct,
        &spec,
        &seen,
        &[("gateway", &page)],
        window,
        None,
        &fill,
    );
    assert!(
        findings.is_empty(),
        "non-ASCII tenant header falls back to IP and must not merge with ASCII `blue`: {findings:?}"
    );

    let both_ip = rate_cell(
        "gateway: { args: [--trust-tenant-header] }",
        "  - send: { as: nbsp, count: 1, headers: { x-smg-tenant-id: \"blue\\u00a0\" } }\n  - send: { as: none, count: 1 }",
        "  - answers: { of: nbsp, status: 200 }\n  - answers: { of: none, status: 200 }",
    );
    let both_ip_seen = Seen {
        answers: BTreeMap::from([
            ("nbsp".to_string(), vec![timed_answer(Some("a"), 0, 20)]),
            ("none".to_string(), vec![timed_answer(Some("a"), 10, 30)]),
        ]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &both_ip,
        &spec,
        &both_ip_seen,
        &[("gateway", &page)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("passed 2") && findings[0].contains("at most 1 tenant(s)"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("for tenant `ip:127.0.0.1`"),
        "{findings:?}"
    );

    // An unreadable request-ID header still counts as present and wins ID selection, leaving
    // `x-smg-tenant-id: blue team` untouched. Because `blue team` contains a space, it is valid as
    // a direct tenant header but invalid as an inbound request ID, so skipping the unreadable
    // `x-request-id` would instead generate distinct tenants and miss the violation.
    let unreadable_id = rate_cell(
        "gateway: { args: [--trust-tenant-header, --request-id-headers, x-request-id, x-smg-tenant-id] }",
        "  - send: { as: both, count: 2, headers: { x-request-id: \"bad\\u00a0\", x-smg-tenant-id: \"blue team\" } }",
        "  - answers: { of: both, status: 200 }",
    );
    let unreadable_seen = Seen {
        answers: BTreeMap::from([(
            "both".to_string(),
            vec![
                timed_answer(Some("a"), 0, 20),
                timed_answer(Some("a"), 10, 30),
            ],
        )]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &unreadable_id,
        &spec,
        &unreadable_seen,
        &[("gateway", &page)],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("passed 2") && findings[0].contains("at most 1 tenant(s)"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("for tenant `header:blue team`"),
        "{findings:?}"
    );
}

#[test]
fn unchanged_retained_rate_limit_across_spec_edit_preserves_cumulative_checks() {
    let startup_spec = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  rpm:
    rate_limits:
      - shared: true
        requests_per_minute: 1
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let picker_only_spec = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: random
admissions:
  rpm:
    rate_limits:
      - shared: true
        requests_per_minute: 1
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let cell = rate_cell(
        "",
        "  - send: { as: before, count: 1 }\n  - spec: { file: picker-only.yaml }\n  - send: { as: after, count: 1 }",
        "  - answers: { of: before, status: 200 }\n  - answers: { of: after, status: 200 }",
    );
    let loaded = Loaded {
        name: "spec/picker-only".to_string(),
        dir: PathBuf::new(),
        cell,
        spec_text: startup_spec.to_vec(),
        specs: BTreeMap::from([("picker-only.yaml".to_string(), picker_only_spec.to_vec())]),
    };
    let fill = |text: &str, _: u32| text.to_string();
    let page_of = |passed: u64| {
        let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
        page.extend(rl_rows("rpm", "0", passed as f64));
        page
    };

    let edit_retained = script::SpecEdit {
        step_index: 1,
        before_page: page_of(1),
        before_at: Duration::from_millis(1_000),
        after_page: page_of(1),
        after_at: Duration::from_millis(1_050),
    };
    let seen = Seen {
        answers: BTreeMap::from([
            ("before".to_string(), vec![timed_answer(Some("a"), 0, 10)]),
            (
                "after".to_string(),
                vec![timed_answer(Some("a"), 2_000, 2_010)],
            ),
        ]),
        spec_edits: vec![edit_retained.clone()],
        ..Seen::default()
    };
    let findings = rate_limit::check_loaded(
        &loaded,
        &seen,
        &[("gateway", &page_of(2))],
        Duration::from_millis(2_100),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("passed 2") && findings[0].contains("above the limit's 1"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("routed 2 requests")
            && findings[1].contains("above the window limit of 1"),
        "{findings:?}"
    );

    let legal_seen = Seen {
        answers: BTreeMap::from([
            ("before".to_string(), vec![timed_answer(Some("a"), 0, 10)]),
            (
                "after".to_string(),
                vec![timed_answer(Some("a"), 65_000, 65_010)],
            ),
        ]),
        spec_edits: vec![edit_retained],
        ..Seen::default()
    };
    let findings = rate_limit::check_loaded(
        &loaded,
        &legal_seen,
        &[("gateway", &page_of(2))],
        Duration::from_millis(66_000),
        None,
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");

    let reset_seen = Seen {
        answers: BTreeMap::from([
            ("before".to_string(), vec![timed_answer(Some("a"), 0, 10)]),
            (
                "after".to_string(),
                vec![timed_answer(Some("a"), 2_000, 2_010)],
            ),
        ]),
        spec_edits: vec![script::SpecEdit {
            step_index: 1,
            before_page: page_of(1),
            before_at: Duration::from_millis(1_000),
            after_page: page_of(0),
            after_at: Duration::from_millis(1_050),
        }],
        ..Seen::default()
    };
    let findings = rate_limit::check_loaded(
        &loaded,
        &reset_seen,
        &[("gateway", &page_of(1))],
        Duration::from_millis(2_100),
        None,
        &fill,
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("decreased across spec edit")),
        "{findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("routed 2 requests") && f.contains("above the window limit of 1")),
        "{findings:?}"
    );

    // Changing from plain to by-kind legally starts fresh state in Grand Central, since
    // `Limit::succeed` checks `by` and `by_kind`.
    let by_kind_spec = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: random
admissions:
  rpm:
    rate_limits:
      - shared: true
        requests_per_minute: 1
        output_tokens_per_minute: 1000
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let by_kind_loaded = Loaded {
        specs: BTreeMap::from([("picker-only.yaml".to_string(), by_kind_spec.to_vec())]),
        ..loaded
    };
    let findings = rate_limit::check_loaded(
        &by_kind_loaded,
        &reset_seen,
        &[("gateway", &page_of(1))],
        Duration::from_millis(2_100),
        None,
        &fill,
    );
    assert!(
        findings.is_empty(),
        "by_kind slot change resets state legally: {findings:?}"
    );

    let tenant_startup = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  rpm:
    rate_limits:
      - by: tenant
        requests_per_minute: 1
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let tenant_edit = br#"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: random
admissions:
  rpm:
    rate_limits:
      - by: tenant
        requests_per_minute: 1
        mode: enforce
bindings:
  - match: { model: "*" }
    profile: default
    admission: rpm
"#;
    let same_tenant = Loaded {
        name: "spec/tenant-same".to_string(),
        dir: PathBuf::new(),
        cell: rate_cell(
            "gateway: { args: [--trust-tenant-header] }",
            "  - send: { as: before, count: 1, headers: { x-smg-tenant-id: alpha } }\n  - spec: { file: picker-only.yaml }\n  - send: { as: after, count: 1, headers: { x-smg-tenant-id: alpha } }",
            "  - answers: { of: before, status: 200 }\n  - answers: { of: after, status: 200 }",
        ),
        spec_text: tenant_startup.to_vec(),
        specs: BTreeMap::from([("picker-only.yaml".to_string(), tenant_edit.to_vec())]),
    };
    let findings = rate_limit::check_loaded(
        &same_tenant,
        &seen,
        &[("gateway", &page_of(2))],
        Duration::from_millis(2_100),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("passed 2") && findings[0].contains("at most 1 tenant(s)"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("for tenant `header:alpha`"),
        "{findings:?}"
    );

    let distinct_tenants = Loaded {
        cell: rate_cell(
            "gateway: { args: [--trust-tenant-header] }",
            "  - send: { as: before, count: 1, headers: { x-smg-tenant-id: alpha } }\n  - spec: { file: picker-only.yaml }\n  - send: { as: after, count: 1, headers: { x-smg-tenant-id: beta } }",
            "  - answers: { of: before, status: 200 }\n  - answers: { of: after, status: 200 }",
        ),
        ..same_tenant
    };
    let findings = rate_limit::check_loaded(
        &distinct_tenants,
        &seen,
        &[("gateway", &page_of(2))],
        Duration::from_millis(2_100),
        None,
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn implicit_harness_request_id_is_resolved_for_rate_limit_tenants() {
    let spec = json!({
        "explain": { "sample": 1 },
        "admissions": {
            "rpm": {
                "rate_limits": [
                    { "by": "tenant", "requests_per_minute": 1, "mode": "enforce" },
                ],
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "rpm" }],
    });
    let fill = |text: &str, number: u32| text.replace("${n}", &number.to_string());
    let window = Duration::from_secs(1);
    let page_of = |passed: f64| {
        let mut page = vec![sample("smg_policy_hosts", &[], 0.0)];
        page.extend(rl_rows("rpm", "0", passed));
        page
    };

    let mut receipts = crate::receipts::Receipts::default();
    receipts.issue("a", 0, None, false, None, None);
    receipts.issue("a", 1, None, false, None, None);
    let seen = Seen {
        answers: BTreeMap::from([(
            "a".to_string(),
            vec![
                timed_answer(Some("a"), 0, 20),
                timed_answer(Some("a"), 10, 30),
            ],
        )]),
        receipts,
        duration: window,
        ..Seen::default()
    };
    let direct_id = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-request-id] }",
        "  - send: { as: a, count: 2 }",
        "  - answers: { of: a, status: 200 }",
    );
    let findings = rate_limit::check(
        &direct_id,
        &spec,
        &seen,
        &[("gateway", &page_of(2.0))],
        window,
        None,
        &fill,
    );
    assert!(
        findings.is_empty(),
        "distinct harness-generated x-request-id tenants must not collapse to `ip`: {findings:?}"
    );
    let over = rate_limit::check(
        &direct_id,
        &spec,
        &seen,
        &[("gateway", &page_of(3.0))],
        window,
        None,
        &fill,
    );
    assert_eq!(over.len(), 1, "{over:?}");
    assert!(over[0].contains("at most 2 tenant(s)"), "{over:?}");

    let mut colliding = crate::receipts::Receipts::default();
    let shared_id = colliding.issue("implicit", 0, None, false, None, None);
    colliding.issue("explicit", 0, None, false, Some(&shared_id), None);
    let colliding_seen = Seen {
        answers: BTreeMap::from([
            ("implicit".to_string(), vec![timed_answer(Some("a"), 0, 20)]),
            (
                "explicit".to_string(),
                vec![timed_answer(Some("a"), 10, 30)],
            ),
        ]),
        receipts: colliding,
        duration: window,
        ..Seen::default()
    };
    let colliding_cell = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-request-id] }",
        &format!(
            "  - send: {{ as: implicit, count: 1 }}\n  - send: {{ as: explicit, count: 1, headers: {{ x-request-id: {shared_id} }} }}"
        ),
        "  - answers: { of: implicit, status: 200 }\n  - answers: { of: explicit, status: 200 }",
    );
    let findings = rate_limit::check(
        &colliding_cell,
        &spec,
        &colliding_seen,
        &[("gateway", &page_of(2.0))],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("passed 2") && findings[0].contains("at most 1 tenant(s)"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains(&format!("for tenant `header:{shared_id}`")),
        "{findings:?}"
    );

    let restated = rate_cell(
        "gateway: { args: [--trust-tenant-header, --tenant-header-name, x-smg-request-id] }",
        "  - send: { as: a, count: 2, headers: { x-correlation-id: shared } }",
        "  - answers: { of: a, status: 200 }",
    );
    let findings = rate_limit::check(
        &restated,
        &spec,
        &seen,
        &[("gateway", &page_of(2.0))],
        window,
        None,
        &fill,
    );
    assert!(
        findings.is_empty(),
        "injected x-request-id wins over x-correlation-id: {findings:?}"
    );

    let direct_preserved = rate_cell(
        "gateway: { args: [--trust-tenant-header, --request-id-headers, x-request-id, x-smg-tenant-id] }",
        "  - send: { as: a, count: 2, headers: { x-smg-tenant-id: \"blue team\" } }",
        "  - answers: { of: a, status: 200 }",
    );
    let findings = rate_limit::check(
        &direct_preserved,
        &spec,
        &seen,
        &[("gateway", &page_of(2.0))],
        window,
        None,
        &fill,
    );
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("passed 2") && findings[0].contains("at most 1 tenant(s)"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("for tenant `header:blue team`"),
        "{findings:?}"
    );
}

#[test]
fn a_restarted_or_replaced_gateway_counts_only_sends_after_its_last_start() {
    let cell: Cell = serde_yaml::from_str(
        "shows: Gateway restart resets metrics_add_up count.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1, g2]\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: before, via: g1, count: 2 }\n\
           - send: { as: other, via: g2, count: 3 }\n\
           - restart: g1\n\
           - send: { as: mid, via: g1, count: 4 }\n\
           - replace: g1\n\
           - send: { as: after, via: g1, count: 1 }\n\
         expect:\n\
           - answers: { of: before, status: 200 }\n\
           - answers: { of: other, status: 200 }\n\
           - answers: { of: mid, status: 200 }\n\
           - answers: { of: after, status: 200 }\n",
    )
    .unwrap();
    let counts = sent_by_gateway(&cell);
    assert_eq!(counts.get("g1"), Some(&1));
    assert_eq!(counts.get("g2"), Some(&3));
}

#[tokio::test]
async fn killing_one_gateway_keeps_surviving_gateways_worker_booking_required() {
    use crate::bed::tests::{add_gateway, idle_admin, with_admin, with_standing_gateway};

    let root = tempfile::tempdir().unwrap();
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    add_gateway(
        &mut bed,
        "g2",
        "http://127.0.0.1:3",
        "http://127.0.0.1:4/metrics",
    );
    let admin = idle_admin("http:7001", 1);
    with_admin(&mut bed, "a", &admin, "http:7001");
    with_standing_gateway(&mut bed, root.path()).await;

    bed.kill_gateway("gateway").await.unwrap();
    let seen = Seen::default();
    assert!(
        placed_since_registration(&seen, bed.worker("a").unwrap(), 1),
        "killing gateway must not erase g2's booking requirement on worker a"
    );

    // If the stopped gateway delivered a receipt to worker a (and showed its active gauge), its share is credited.
    let mut receipts = crate::receipts::Receipts::default();
    let id = receipts.issue("before", 0, None, false, None, None);
    receipts.set_via("before", 0, Some("gateway"));
    receipts.ingest([crate::receipts::Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: id,
        x_request_id: None,
    }]);
    let booked_by_stopped = Seen {
        receipts,
        stopped_gateways: vec![script::StoppedGateway {
            name: "gateway".to_string(),
            step: 1,
            sent_end: 1,
            page: vec![sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0)],
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(!placed_since_registration(
        &booked_by_stopped,
        bed.worker("a").unwrap(),
        1
    ));
    // A second request placed by g2 (total = 2) must still be required on a surviving gateway.
    assert!(placed_since_registration(
        &booked_by_stopped,
        bed.worker("a").unwrap(),
        2
    ));
    bed.stop().await;
}

#[test]
fn a_restarted_gateway_partitions_gateway_rate_limit_windows_and_counters() {
    let cell = cell::parse(
        "shows: Gateway rate-limit windows split across restart.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         gateway: { args: [--max-concurrent-requests, \"1\", --rate-limit-tokens-per-second, \"1\"] }\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: before, via: g1 }\n\
           - restart: g1\n\
           - send: { as: after, via: g1 }\n\
         expect:\n\
           - answers: { of: before, status: 200 }\n\
           - answers: { of: after, status: 200 }\n",
    )
    .unwrap();
    let spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default" }]
    });
    let mut seen = Seen::default();
    seen.answers.insert(
        "before".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(10),
            ended_at: Duration::from_millis(20),
            ..script::Answer::default()
        }],
    );
    seen.answers.insert(
        "after".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(50),
            ended_at: Duration::from_millis(60),
            ..script::Answer::default()
        }],
    );
    let page = [sample(
        "smg_http_rate_limit_total",
        &[("result", "allowed")],
        1.0,
    )];
    let fill = |text: &str, _: u32| text.to_string();
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("g1", &page)],
        Duration::from_secs(1),
        Some(("lead", &[])),
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");

    let no_after = cell::parse(
        "shows: Restarted gateway with no post-restart traffic needs no allowed row.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         gateway: { args: [--max-concurrent-requests, \"1\", --rate-limit-tokens-per-second, \"1\"] }\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: before, via: g1 }\n\
           - restart: g1\n\
         expect:\n\
           - answers: { of: before, status: 200 }\n",
    )
    .unwrap();
    let mut seen_before_only = Seen::default();
    seen_before_only.received.insert("a".to_string(), 1);
    seen_before_only
        .answers
        .insert("before".to_string(), seen.answers["before"].clone());
    let findings = rate_limit::check(
        &no_after,
        &spec,
        &seen_before_only,
        &[("g1", &[])],
        Duration::from_secs(1),
        Some(("lead", &[])),
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn all_pre_dispatch_open_send_does_not_require_legacy_rate_limit_allowed_row() {
    let spec = json!({ "bindings": [{ "match": { "model": "*" }, "profile": "default" }] });
    let cell = rate_cell(
        "gateway: { args: [--max-concurrent-requests, \"2\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: oversize, open: true, count: 2, ends: [{ status: 413 }] }",
        "  - metric: { name: smg_http_responses_total, labels: { status_code: \"413\" }, is: 2 }",
    );
    let fill = |text: &str, _: u32| text.to_string();
    let seen = Seen {
        received: BTreeMap::from([("a".to_string(), 0)]),
        open_admitted: BTreeMap::from([("oversize".to_string(), 0)]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &[])],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");

    let multi = rate_cell(
        "gateways: [g1, g2]\ngateway: { args: [--max-concurrent-requests, \"2\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: oversize, via: g1, open: true, count: 2, ends: [{ status: 413 }] }\n\
         \x20 - send: { as: mixed, via: g2, open: true, count: 2, ends: [{ status: 413 }] }",
        "  - metric: { name: smg_http_responses_total, of: g1, labels: { status_code: \"413\" }, is: 2 }",
    );
    let multi_seen = Seen {
        received: BTreeMap::from([("a".to_string(), 1)]),
        open_admitted: BTreeMap::from([("oversize".to_string(), 0), ("mixed".to_string(), 1)]),
        ..Seen::default()
    };
    let findings = rate_limit::check(
        &multi,
        &spec,
        &multi_seen,
        &[("g1", &[]), ("g2", &[])],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("`g2`: rate limit:")
            && findings[0].contains("shows no `smg_http_rate_limit_total`"),
        "{findings:?}"
    );
}

#[tokio::test]
async fn post_admission_pre_dispatch_open_send_still_requires_legacy_rate_limit_allowed_row() {
    use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

    let spec = json!({ "bindings": [{ "match": { "model": "*" }, "profile": "default" }] });
    let client = http::client().unwrap();
    let fill = |text: &str, _: u32| text.to_string();

    let run_open = |cell: &Cell, reply_text: String| {
        let client = client.clone();
        let cell = cell.clone();
        async move {
            let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
            let admin = serving(|_| {
                json!({
                    "workers": [{ "worker": "http:7001", "requests": 0 }],
                    "records": [],
                    "next": 0
                })
            });
            with_admin(&mut bed, "a", &admin, "http:7001");
            *gateway_of(&mut bed) = writing(move |_| reply_text.clone());
            *metrics_of(&mut bed) = writing(|_| {
                "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
            });
            script::run(&cell, &mut bed, &client).await.unwrap()
        }
    };

    let admitted_refusal = rate_cell(
        "gateway: { args: [--max-concurrent-requests, \"2\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: bad_profile, open: true, count: 2, ends: [{ status: 400, code: unknown_policy_profile }] }",
        "  - metric: { name: smg_http_responses_total, labels: { status_code: \"400\" }, is: 2 }",
    );
    let body_400 = r#"{"error":{"code":"unknown_policy_profile"}}"#;
    let reply_400 = format!(
        "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\
         x-smg-error-code: unknown_policy_profile\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body_400}",
        body_400.len()
    );
    let seen_400 = run_open(&admitted_refusal, reply_400).await;
    let findings = rate_limit::check(
        &admitted_refusal,
        &spec,
        &seen_400,
        &[("gateway", &[])],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("shows no `smg_http_rate_limit_total` allowed row"),
        "{findings:?}"
    );

    let pre_admission_refusal = rate_cell(
        "gateway: { args: [--max-concurrent-requests, \"2\", --rate-limit-tokens-per-second, \"1\"] }",
        "  - send: { as: oversize, open: true, count: 2, ends: [{ status: 413 }] }",
        "  - metric: { name: smg_http_responses_total, labels: { status_code: \"413\" }, is: 2 }",
    );
    let body_413 = r#"{"error":{"code":"request_body_too_large"}}"#;
    let reply_413 = format!(
        "HTTP/1.1 413 Payload Too Large\r\ncontent-type: application/json\r\n\
         x-smg-error-code: request_body_too_large\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body_413}",
        body_413.len()
    );
    let seen_413 = run_open(&pre_admission_refusal, reply_413).await;
    let findings = rate_limit::check(
        &pre_admission_refusal,
        &spec,
        &seen_413,
        &[("gateway", &[])],
        Duration::from_millis(200),
        None,
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn failed_stopped_gateway_dispatch_does_not_mask_surviving_gateway_booking() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let mut receipts = Receipts::default();
    let _g1_failed_id = receipts.issue("g1-fail", 0, None, false, None, None);
    receipts.set_via("g1-fail", 0, Some("g1"));
    let g2_ok_id = receipts.issue("g2-ok", 0, None, false, None, None);
    receipts.set_via("g2-ok", 0, Some("g2"));
    receipts.ingest([Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: g2_ok_id,
        x_request_id: None,
    }]);
    let seen = Seen {
        receipts,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 1,
            sent_end: 1,
            page: vec![
                sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0),
                sample(
                    "smg_worker_requests_total",
                    &[("worker", "http://127.0.0.1:7001")],
                    1.0,
                ),
            ],
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen, bed.worker("a").unwrap(), 1),
        "failed g1 dispatch must not mask g2's actual receipt on worker a"
    );
}

#[test]
fn a_restarted_gateway_partitions_policy_rate_limit_fallback_windows() {
    let cell = cell::parse(
        "shows: Policy fallback rate-limit windows split across gateway restart.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         workers: [{ name: a }]\n\
         script:\n\
           - kill: lead\n\
           - send: { as: before, via: g1 }\n\
           - restart: lead\n\
           - restart: g1\n\
           - kill: lead\n\
           - send: { as: after, via: g1 }\n\
           - restart: lead\n\
         expect:\n\
           - answers: { of: before, status: 200 }\n\
           - answers: { of: after, status: 200 }\n",
    )
    .unwrap();
    let spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "admissions": {
            "ten": {
                "share": 1,
                "rate_limits": [{
                    "shared": true,
                    "requests_per_minute": 1,
                    "mode": "enforce"
                }]
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }]
    });
    let mut seen = Seen::default();
    seen.answers.insert(
        "before".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(10),
            ended_at: Duration::from_millis(20),
            ..script::Answer::default()
        }],
    );
    seen.answers.insert(
        "after".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(50),
            ended_at: Duration::from_millis(60),
            ..script::Answer::default()
        }],
    );
    let gw_page = rl_rows("ten", "0", 1.0);
    let ctl_page = rl_rows("ten", "0", 0.0);
    let fill = |text: &str, _: u32| text.to_string();
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("g1", &gw_page)],
        Duration::from_secs(1),
        Some(("lead", &ctl_page)),
        &fill,
    );
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn stopped_gateway_grpc_receipts_with_repeated_request_id_are_credited() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let mut receipts = Receipts::default();
    receipts.issue("s1", 0, None, false, Some("dup-id"), Some("rid-1"));
    receipts.set_via("s1", 0, Some("g1"));
    receipts.issue("s2", 0, None, false, Some("dup-id"), Some("rid-2"));
    receipts.set_via("s2", 0, Some("g1"));
    receipts.ingest([
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: "rid-1".to_string(),
            x_request_id: None,
        },
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: "rid-2".to_string(),
            x_request_id: None,
        },
    ]);
    let seen = Seen {
        receipts,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 2,
            sent_end: 2,
            page: vec![sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001")], 0.0)],
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        !placed_since_registration(&seen, bed.worker("a").unwrap(), 2),
        "both gRPC receipts with repeated x-request-id must be credited to stopped g1"
    );
    assert!(placed_since_registration(
        &seen,
        bed.worker("a").unwrap(),
        3
    ));
}

#[test]
fn controller_burst_is_checked_for_gateway_lifetimes_with_zero_local_admissions() {
    let cell = cell::parse(
        "shows: Controller burst check still runs for replacement lifetime with zero local admissions.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: early, via: g1 }\n\
           - restart: g1\n\
           - send: { as: burst, via: g1, count: 2 }\n\
         expect:\n\
           - answers: { of: early, status: 200 }\n\
           - answers: { of: burst, status: 200 }\n",
    )
    .unwrap();
    let spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "admissions": {
            "ten": {
                "share": 1,
                "rate_limits": [{
                    "shared": true,
                    "requests_per_minute": 60,
                    "burst_s": 1,
                    "mode": "enforce"
                }]
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }]
    });
    let mut seen = Seen::default();
    seen.answers.insert(
        "early".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(10),
            ended_at: Duration::from_millis(20),
            ..script::Answer::default()
        }],
    );
    seen.answers.insert(
        "burst".to_string(),
        vec![
            script::Answer {
                status: 200,
                worker: Some("a".to_string()),
                sent_at: Duration::from_millis(5000),
                ended_at: Duration::from_millis(5050),
                ..script::Answer::default()
            },
            script::Answer {
                status: 200,
                worker: Some("a".to_string()),
                sent_at: Duration::from_millis(5050),
                ended_at: Duration::from_millis(5100),
                ..script::Answer::default()
            },
        ],
    );
    seen.stopped_gateways.push(script::StoppedGateway {
        name: "g1".to_string(),
        step: 1,
        scraped_at: Duration::from_secs(1),
        page: rl_rows("ten", "0", 1.0).to_vec(),
        ..script::StoppedGateway::default()
    });
    seen.gateway_started_at
        .insert("g1".to_string(), vec![(1, Duration::from_secs(2))]);
    let fill = |text: &str, _: u32| text.to_string();
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("g1", &rl_rows("ten", "0", 0.0))],
        Duration::from_secs(10),
        Some(("lead", &rl_rows("ten", "0", 2.0))),
        &fill,
    );
    assert!(
        findings.iter().any(|f| f.contains("routed 2 requests")),
        "expected controller burst violation for zero-local replacement lifetime, got: {findings:?}"
    );
}

#[test]
fn restarted_gateway_and_stopped_policy_lifetimes_use_own_windows() {
    let fill = |text: &str, _: u32| text.to_string();
    let plain_spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default" }]
    });

    // 1. Consecutive restarts: middle empty lifetime `2..2` must use step 1's start (5.0 s), not step 2's (9.9 s).
    let back_to_back = cell::parse(
        "shows: Consecutive restarts keep prior start time for middle lifetime.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         gateway: { args: [--max-concurrent-requests, \"1\", --rate-limit-tokens-per-second, \"1\"] }\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: first, via: g1 }\n\
           - restart: g1\n\
           - restart: g1\n\
           - send: { as: last, via: g1 }\n\
         expect:\n\
           - answers: { of: first, status: 200 }\n\
           - answers: { of: last, status: 200 }\n",
    )
    .unwrap();
    let mut seen_bb = Seen::default();
    seen_bb.stopped_gateways.push(script::StoppedGateway {
        name: "g1".to_string(),
        step: 1,
        scraped_at: Duration::from_secs(1),
        page: vec![sample(
            "smg_http_rate_limit_total",
            &[("result", "allowed")],
            1.0,
        )],
        ..script::StoppedGateway::default()
    });
    seen_bb.stopped_gateways.push(script::StoppedGateway {
        name: "g1".to_string(),
        step: 2,
        scraped_at: Duration::from_millis(9500),
        page: vec![sample(
            "smg_http_rate_limit_total",
            &[("result", "allowed")],
            4.0,
        )],
        ..script::StoppedGateway::default()
    });
    seen_bb.gateway_started_at.insert(
        "g1".to_string(),
        vec![
            (1, Duration::from_secs(5)),
            (2, Duration::from_millis(9900)),
        ],
    );
    let final_ok = [sample(
        "smg_http_rate_limit_total",
        &[("result", "allowed")],
        1.0,
    )];
    let findings = rate_limit::check(
        &back_to_back,
        &plain_spec,
        &seen_bb,
        &[("g1", &final_ok)],
        Duration::from_secs(10),
        Some(("lead", &[])),
        &fill,
    );
    assert!(
        findings.is_empty(),
        "middle lifetime born at 5.0 s and stopped at 9.5 s allows 4, got: {findings:?}"
    );

    // 2. Surviving lifetime born at 9.9 s of a 10 s run has only 0.1 s of refill (cap 1), so allowed=2 fails.
    let final_over = [sample(
        "smg_http_rate_limit_total",
        &[("result", "allowed")],
        2.0,
    )];
    let findings = rate_limit::check(
        &back_to_back,
        &plain_spec,
        &seen_bb,
        &[("g1", &final_over)],
        Duration::from_secs(10),
        Some(("lead", &[])),
        &fill,
    );
    assert!(
        findings.iter().any(|f| f.contains("allowed 2")),
        "expected surviving lifetime cap violation with born=9.9s, got: {findings:?}"
    );

    // 3. Stopped gateway policy metric must use its own 0.1 s life_window (cap 1), not the full 120 s run (cap 3).
    let policy_cell = cell::parse(
        "shows: Stopped gateway policy metric uses its own lifetime window.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         workers: [{ name: a }]\n\
         script:\n\
           - kill: lead\n\
           - send: { as: early, via: g1 }\n\
           - restart: lead\n\
           - restart: g1\n\
         expect:\n\
           - answers: { of: early, status: 200 }\n",
    )
    .unwrap();
    let policy_spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "admissions": {
            "ten": {
                "share": 1,
                "rate_limits": [{
                    "shared": true,
                    "requests_per_minute": 1,
                    "mode": "enforce"
                }]
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }]
    });
    let mut seen_pol = Seen::default();
    seen_pol.stopped_gateways.push(script::StoppedGateway {
        name: "g1".to_string(),
        step: 3,
        scraped_at: Duration::from_millis(100),
        page: rl_rows("ten", "0", 2.0).to_vec(),
        ..script::StoppedGateway::default()
    });
    let findings = rate_limit::check(
        &policy_cell,
        &policy_spec,
        &seen_pol,
        &[("g1", &rl_rows("ten", "0", 0.0))],
        Duration::from_secs(120),
        Some(("lead", &rl_rows("ten", "0", 0.0))),
        &fill,
    );
    assert!(
        findings.iter().any(|f| f.contains("passed 2")),
        "expected stopped-lifetime policy metric violation over 0.1 s, got: {findings:?}"
    );
}

#[test]
fn implicit_host_tenant_splits_across_replace_and_keeps_same_across_restart() {
    let spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "admissions": {
            "ten": {
                "share": 1,
                "rate_limits": [{
                    "by": "tenant",
                    "requests_per_minute": 1,
                    "mode": "enforce"
                }]
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }]
    });
    let make_cell = |step: &str| {
        cell::parse(&format!(
            "shows: Host tenant splits on replace and stays same on restart.\n\
             controller: {{ replicas: [lead] }}\n\
             gateways: [g1, g2]\n\
             gateway: {{ args: [--trust-tenant-header, --tenant-header-name, host] }}\n\
             workers: [{{ name: a }}]\n\
             script:\n\
               - send: {{ as: before, via: g1 }}\n\
               - send: {{ as: local-g2, via: g2 }}\n\
               - {step}: g1\n\
               - send: {{ as: after, via: g1 }}\n\
             expect:\n\
               - answers: {{ of: before, status: 200 }}\n\
               - answers: {{ of: local-g2, status: 200 }}\n\
               - answers: {{ of: after, status: 200 }}\n"
        ))
        .unwrap()
    };
    let mut seen = Seen::default();
    seen.answers.insert(
        "before".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(10),
            ended_at: Duration::from_millis(20),
            ..script::Answer::default()
        }],
    );
    seen.answers.insert(
        "local-g2".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(25),
            ended_at: Duration::from_millis(30),
            ..script::Answer::default()
        }],
    );
    seen.answers.insert(
        "after".to_string(),
        vec![script::Answer {
            status: 200,
            worker: Some("a".to_string()),
            sent_at: Duration::from_millis(50),
            ended_at: Duration::from_millis(60),
            ..script::Answer::default()
        }],
    );
    seen.stopped_gateways.push(script::StoppedGateway {
        name: "g1".to_string(),
        step: 2,
        scraped_at: Duration::from_millis(35),
        page: rl_rows("ten", "0", 0.0).to_vec(),
        ..script::StoppedGateway::default()
    });
    seen.gateway_started_at
        .insert("g1".to_string(), vec![(2, Duration::from_millis(40))]);
    let fill = |text: &str, _: u32| text.to_string();
    let g1_zero = rl_rows("ten", "0", 0.0);
    let g2_local = rl_rows("ten", "0", 1.0);
    let ctl_two = rl_rows("ten", "0", 2.0);

    // Replace picks fresh ports -> distinct Host tenants -> 1 each is valid.
    let replace_findings = rate_limit::check(
        &make_cell("replace"),
        &spec,
        &seen,
        &[("g1", &g1_zero), ("g2", &g2_local)],
        Duration::from_secs(1),
        Some(("lead", &ctl_two)),
        &fill,
    );
    assert!(
        replace_findings.is_empty(),
        "replace assigns new Host port, so two 1-RPM admissions must pass: {replace_findings:?}"
    );

    // Same-port restart keeps the same Host tenant -> 2 in 50 ms must fail.
    let restart_findings = rate_limit::check(
        &make_cell("restart"),
        &spec,
        &seen,
        &[("g1", &g1_zero), ("g2", &g2_local)],
        Duration::from_secs(1),
        Some(("lead", &ctl_two)),
        &fill,
    );
    assert!(
        restart_findings
            .iter()
            .any(|f| f.contains("for tenant `default-host:g1`")),
        "same-port restart must keep default-host:g1 merged: {restart_findings:?}"
    );
}

#[test]
fn restarted_controller_tenant_count_excludes_pre_restart_host_generations() {
    let spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "admissions": {
            "ten": {
                "share": 1,
                "rate_limits": [{
                    "by": "tenant",
                    "requests_per_minute": 1,
                    "mode": "enforce"
                }]
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "ten" }]
    });
    let cell = cell::parse(
        "shows: Restarted controller ignores pre-restart Host tenant generations.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         gateway: { args: [--trust-tenant-header, --tenant-header-name, host] }\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: early, via: g1 }\n\
           - replace: g1\n\
           - restart: lead\n\
           - send: { as: open-burst, via: g1, count: 2, open: true }\n\
         expect:\n\
           - answers: { of: early, status: 200 }\n",
    )
    .unwrap();
    let mut seen = Seen::default();
    seen.stopped_gateways.push(script::StoppedGateway {
        name: "g1".to_string(),
        step: 1,
        scraped_at: Duration::from_millis(100),
        page: rl_rows("ten", "0", 0.0).to_vec(),
        ..script::StoppedGateway::default()
    });
    seen.gateway_started_at
        .insert("g1".to_string(), vec![(1, Duration::from_millis(200))]);
    let fill = |text: &str, _: u32| text.to_string();
    let g1_zero = rl_rows("ten", "0", 0.0);
    let ctl_two = rl_rows("ten", "0", 2.0);
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("g1", &g1_zero)],
        Duration::from_secs(1),
        Some(("lead", &ctl_two)),
        &fill,
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("passed 2") && f.contains("at most 1 tenant(s)")),
        "expected restarted controller to bound passed=2 to 1 post-restart tenant, got: {findings:?}"
    );
}

#[tokio::test]
async fn malformed_at_rest_metrics_page_fails_gateway_and_controller_checks() {
    use std::path::PathBuf;

    use crate::bed::tests::{bed_of, idle_admin, metrics_of, with_admin, with_controller, writing};

    let http_page = |body: &'static str| {
        writing(move |_| {
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    };
    let clean_gw = concat!(
        "smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n",
        "smg_admission_inflight 0\n",
        "smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n",
    );
    let cell = Loaded {
        name: "rest/malformed".to_string(),
        dir: PathBuf::new(),
        cell: cell::parse(
            "shows: Malformed at-rest metrics fail.\nworkers: [{ name: a }]\n\
             script: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n\
                     bindings: [{ match: { model: \"*\" }, profile: default }]\n"
            .to_vec(),
        specs: BTreeMap::new(),
    };
    let seen = Seen {
        answers: BTreeMap::from([("one".to_string(), vec![timed_answer(Some("a"), 10, 20)])]),
        metrics: metrics::parse(clean_gw),
        gateways: vec!["gateway".to_string()],
        ..Seen::default()
    };
    let client = http::client().unwrap();

    // Malformed gateway at-rest page must fail instead of dropping the nonzero gauge.
    let mut gw_bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut gw_bed, "a", &idle_admin("http:7001", 1), "http:7001");
    let bad_gw = "smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
                  smg_admission_inflight 1 bad-ts\n\
                  smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n";
    *metrics_of(&mut gw_bed) = format!("{}/metrics", http_page(bad_gw));
    let (gw_findings, _) = check_with_page(&cell, &seen, &gw_bed, &client).await;
    assert!(
        gw_findings
            .iter()
            .any(|f| f.contains("malformed metrics sample") && f.contains("GET http://")),
        "{gw_findings:?}"
    );

    // Malformed controller at-rest page must also fail.
    let mut ctl_bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut ctl_bed, "a", &idle_admin("http:7001", 1), "http:7001");
    *metrics_of(&mut ctl_bed) = format!("{}/metrics", http_page(clean_gw));
    with_controller(
        &mut ctl_bed,
        "lead",
        "127.0.0.1:1",
        &format!(
            "{}/metrics",
            http_page("smg_policy_admission_held 1 bad-ts\n")
        ),
    );
    let (ctl_findings, _) = check_with_page(&cell, &seen, &ctl_bed, &client).await;
    assert!(
        ctl_findings
            .iter()
            .any(|f| f.contains("malformed metrics sample") && f.contains("GET http://")),
        "{ctl_findings:?}"
    );
}

#[test]
fn ambiguous_grpc_receipt_owned_solely_by_one_stopped_gateway_is_credited() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let mut receipts = Receipts::default();
    receipts.grpc = true;
    receipts.issue("served", 0, None, false, Some("id-1"), Some("-p0"));
    receipts.set_via("served", 0, Some("g1"));
    receipts.issue("rejected", 0, None, false, Some("id-2"), Some(""));
    receipts.set_via("rejected", 0, Some("g1"));
    receipts.ingest([Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: "-p0".to_string(),
        x_request_id: None,
    }]);
    assert_eq!(receipts.unmatched.len(), 1);
    let seen = Seen {
        receipts,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 2,
            sent_end: 2,
            page: vec![sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001")], 0.0)],
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        !placed_since_registration(&seen, bed.worker("a").unwrap(), 1),
        "ambiguous gRPC receipt owned solely by stopped g1 must be credited once"
    );
    assert!(placed_since_registration(
        &seen,
        bed.worker("a").unwrap(),
        2
    ));

    // If the overlapping empty-rid send went through surviving g2, do not credit the receipt to stopped g1.
    let mut mixed = Receipts::default();
    mixed.grpc = true;
    mixed.issue("served", 0, None, false, Some("id-1"), Some("-p0"));
    mixed.set_via("served", 0, Some("g1"));
    mixed.issue("other", 0, None, false, Some("id-2"), Some(""));
    mixed.set_via("other", 0, Some("g2"));
    mixed.ingest([Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: "-p0".to_string(),
        x_request_id: None,
    }]);
    let seen_mixed = Seen {
        receipts: mixed,
        stopped_gateways: seen.stopped_gateways,
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen_mixed, bed.worker("a").unwrap(), 1),
        "ambiguous receipt shared with surviving g2 must not be credited to stopped g1"
    );
}

#[test]
fn http_echoed_id_for_unacceptable_raw_id_blocks_stopped_credit() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let mut receipts = Receipts::default();
    receipts.issue("s1", 0, None, false, Some("dup"), None);
    receipts.set_via("s1", 0, Some("g1"));
    receipts.issue("s2", 0, None, false, Some(" dup"), None);
    receipts.set_via("s2", 0, Some("g2"));
    receipts.rebind("s2", 0, "dup");
    receipts.ingest([
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
    ]);
    assert_eq!(receipts.unmatched.len(), 2);
    let seen = Seen {
        receipts,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 1,
            sent_end: 1,
            page: vec![sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0)],
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen, bed.worker("a").unwrap(), 2),
        "g2's unacceptable raw ID echoed as `dup` must prevent crediting both receipts to stopped g1"
    );
}

#[test]
fn ambiguous_grpc_receipts_across_distinct_stopped_processes_are_credited() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let mut receipts = Receipts::default();
    receipts.grpc = true;
    receipts.issue("s1", 0, None, false, Some("id-1"), Some("r"));
    receipts.set_via("s1", 0, Some("g1"));
    receipts.issue("s2", 0, None, false, Some("id-2"), Some("r"));
    receipts.set_via("s2", 0, Some("g1"));
    receipts.ingest([
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: "r".to_string(),
            x_request_id: None,
        },
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: "r".to_string(),
            x_request_id: None,
        },
    ]);
    assert_eq!(receipts.unmatched.len(), 2);
    let page = vec![sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001")], 0.0)];
    let seen = Seen {
        receipts,
        stopped_gateways: vec![
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 1,
                sent_end: 1,
                page: page.clone(),
                ..script::StoppedGateway::default()
            },
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 3,
                sent_end: 2,
                page,
                ..script::StoppedGateway::default()
            },
        ],
        ..Seen::default()
    };
    assert!(
        !placed_since_registration(&seen, bed.worker("a").unwrap(), 2),
        "both unmatched receipts across two stopped g1 processes must be credited"
    );
    assert!(placed_since_registration(
        &seen,
        bed.worker("a").unwrap(),
        3
    ));
}

#[test]
fn shared_request_id_booking_credit_scales_linearly() {
    use std::time::Instant;

    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let n = 4096_u32;
    let mut receipts = Receipts::default();
    receipts.grpc = true;
    let mut recs = Vec::with_capacity(n as usize);
    for i in 0..n {
        receipts.issue(
            "burst",
            i,
            None,
            false,
            Some("shared-id"),
            Some("shared-rid"),
        );
        receipts.set_via("burst", i, Some("g1"));
        recs.push(Receipt {
            worker: "a".to_string(),
            role: None,
            seq: u64::from(i) + 1,
            arrived_unix_ns: u64::from(i) + 1,
            request_id: "shared-rid".to_string(),
            x_request_id: None,
        });
    }
    receipts.ingest(recs);
    let seen = Seen {
        receipts,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 1,
            sent_end: n as usize,
            page: vec![sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001")], 0.0)],
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    let start = Instant::now();
    assert!(!placed_since_registration(
        &seen,
        bed.worker("a").unwrap(),
        u64::from(n)
    ));
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_millis(200),
        "shared-key credit took {elapsed:?} for {n} receipts (quadratic scan/allocation)"
    );
    let no_stops = Seen {
        receipts: seen.receipts,
        ..Seen::default()
    };
    assert!(placed_since_registration(
        &no_stops,
        bed.worker("a").unwrap(),
        1
    ));
}

#[test]
fn open_untrimmed_http_request_id_blocks_cross_process_stopped_credit() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let page = vec![sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0)];
    let mk_receipt = |seq: u64, ts: u64| Receipt {
        worker: "a".to_string(),
        role: None,
        seq,
        arrived_unix_ns: ts,
        request_id: String::new(),
        x_request_id: Some("dup".to_string()),
    };

    // Two stopped processes each sent `dup`, then surviving gateway sent open `" dup"` (no rebind).
    let mut receipts = Receipts::default();
    receipts.issue("s1", 0, None, false, Some("dup"), None);
    receipts.set_via("s1", 0, Some("g1"));
    receipts.issue("s2", 0, None, false, Some("dup"), None);
    receipts.set_via("s2", 0, Some("g1"));
    receipts.issue("s3", 0, None, true, Some(" dup"), None);
    receipts.set_via("s3", 0, Some("g1"));
    receipts.ingest([mk_receipt(1, 100), mk_receipt(2, 200), mk_receipt(3, 300)]);
    let seen = Seen {
        receipts,
        stopped_gateways: vec![
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 1,
                sent_end: 1,
                page: page.clone(),
                ..script::StoppedGateway::default()
            },
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 3,
                sent_end: 2,
                page: page.clone(),
                ..script::StoppedGateway::default()
            },
        ],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen, bed.worker("a").unwrap(), 3),
        "live open `\" dup\"` trims to `dup` on HTTP/1 and must block crediting all 3 receipts"
    );

    // Also verify a single restart + live open `" dup"` cannot match both receipts to sent[0].
    let mut one_restart = Receipts::default();
    one_restart.issue("s1", 0, None, false, Some("dup"), None);
    one_restart.set_via("s1", 0, Some("g1"));
    one_restart.issue("s2", 0, None, true, Some(" dup"), None);
    one_restart.set_via("s2", 0, Some("g1"));
    one_restart.ingest([mk_receipt(1, 100), mk_receipt(2, 200)]);
    let seen_one = Seen {
        receipts: one_restart,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 1,
            sent_end: 1,
            page,
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen_one, bed.worker("a").unwrap(), 2),
        "single restart + live open `\" dup\"` must still require surviving gateway booking"
    );
}

#[test]
fn trimmed_forwarded_http_header_blocks_stopped_credit_when_custom_header_rebound() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let page = vec![sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0)];
    let mk_receipt = |seq: u64, ts: u64| Receipt {
        worker: "a".to_string(),
        role: None,
        seq,
        arrived_unix_ns: ts,
        request_id: String::new(),
        x_request_id: Some("dup".to_string()),
    };

    // With `--request-id-headers x-correlation-id x-request-id`, s2's selected custom header
    // rebinds echoed_id to `other`, while HTTP/1 still forwards the OWS-trimmed `x-request-id: dup`.
    let mut receipts = Receipts::default();
    receipts.issue("s1", 0, None, false, Some("dup"), None);
    receipts.set_via("s1", 0, Some("g1"));
    receipts.issue("s2", 0, None, true, Some(" dup"), None);
    receipts.set_via("s2", 0, Some("g1"));
    receipts.rebind("s2", 0, "other");
    receipts.ingest([mk_receipt(1, 100), mk_receipt(2, 200)]);
    let seen = Seen {
        receipts,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 1,
            sent_end: 1,
            page,
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen, bed.worker("a").unwrap(), 2),
        "trimmed forwarded `x-request-id: \" dup\"` must block stopped credit even when custom header rebound `other`"
    );

    // Guard against self-collision when echoed_id equals the trimmed x-request-id (`" dup"` -> `"dup"`).
    let mut single = Receipts::default();
    let id = single.issue("only", 0, None, true, Some(" dup"), None);
    single.rebind("only", 0, "dup");
    single.ingest([mk_receipt(1, 100)]);
    assert_eq!(single.ambiguity(&id), None);
    assert_eq!(single.attempts(&id), 1);
}

#[test]
fn open_untrimmed_grpc_request_id_blocks_stopped_credit() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let page = vec![sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001")], 0.0)];
    let mk_receipt = |seq: u64, ts: u64, suffix: &str| Receipt {
        worker: "a".to_string(),
        role: None,
        seq,
        arrived_unix_ns: ts,
        request_id: format!("dup-{suffix}"),
        x_request_id: None,
    };

    // Single restart: s1 sent `dup` (stopped), s2 sent open `" dup"` (surviving).
    let mut one_restart = Receipts::default();
    one_restart.grpc = true;
    one_restart.issue("s1", 0, None, false, Some("dup"), None);
    one_restart.set_via("s1", 0, Some("g1"));
    one_restart.issue("s2", 0, None, true, Some(" dup"), None);
    one_restart.set_via("s2", 0, Some("g1"));
    one_restart.rebind("s2", 0, "dup");
    one_restart.ingest([
        mk_receipt(1, 100, "11111111-2222-3333-4444-555555555555"),
        mk_receipt(2, 200, "66666666-7777-8888-9999-aaaaaaaaaaaa"),
    ]);
    let seen_one = Seen {
        receipts: one_restart,
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 1,
            sent_end: 1,
            page: page.clone(),
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen_one, bed.worker("a").unwrap(), 2),
        "gRPC open `\" dup\"` trims to `dup` on the wire and must keep surviving gateway booking required"
    );

    // Two restarts: s1 and s2 sent `dup` (stopped), s3 sent open `" dup"` (surviving).
    let mut two_restarts = Receipts::default();
    two_restarts.grpc = true;
    two_restarts.issue("s1", 0, None, false, Some("dup"), None);
    two_restarts.set_via("s1", 0, Some("g1"));
    two_restarts.issue("s2", 0, None, false, Some("dup"), None);
    two_restarts.set_via("s2", 0, Some("g1"));
    two_restarts.issue("s3", 0, None, true, Some(" dup"), None);
    two_restarts.set_via("s3", 0, Some("g1"));
    two_restarts.rebind("s3", 0, "dup");
    two_restarts.ingest([
        mk_receipt(1, 100, "11111111-2222-3333-4444-555555555555"),
        mk_receipt(2, 200, "66666666-7777-8888-9999-aaaaaaaaaaaa"),
        mk_receipt(3, 300, "bbbbbbbb-cccc-dddd-eeee-ffffffffffff"),
    ]);
    let seen_two = Seen {
        receipts: two_restarts,
        stopped_gateways: vec![
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 1,
                sent_end: 1,
                page: page.clone(),
                ..script::StoppedGateway::default()
            },
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 3,
                sent_end: 2,
                page,
                ..script::StoppedGateway::default()
            },
        ],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen_two, bed.worker("a").unwrap(), 3),
        "gRPC open `\" dup\"` must block cross-process stopped credit through wire_ok too"
    );
}

#[test]
fn pre_replace_rebound_send_does_not_block_post_replace_stopped_credit() {
    use crate::{
        bed::tests::set_prior_receipts,
        receipts::{Receipt, Receipts},
    };

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let r0 = Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: String::new(),
        x_request_id: Some("dup".to_string()),
    };
    let r1 = Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 200,
        request_id: String::new(),
        x_request_id: Some("dup".to_string()),
    };
    set_prior_receipts(&mut bed, 0, vec![r0.clone()]);

    let mut receipts = Receipts::default();
    receipts.issue("before", 0, None, false, Some(" dup"), None);
    receipts.set_via("before", 0, Some("gateway"));
    receipts.rebind("before", 0, "dup");
    receipts.issue("after", 0, None, false, Some("dup"), None);
    receipts.set_via("after", 0, Some("gateway"));
    receipts.ingest([r0.clone(), r1.clone()]);
    assert_eq!(receipts.unmatched.len(), 2);

    let page = vec![sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0)];
    let seen = Seen {
        receipts,
        replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
        stopped_gateways: vec![script::StoppedGateway {
            name: "gateway".to_string(),
            step: 3,
            sent_end: 2,
            page: page.clone(),
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        !placed_since_registration(&seen, bed.worker("a").unwrap(), 2),
        "pre-replace rebound send must not block crediting the post-replace stopped gateway receipt"
    );

    // Converse: if the surviving gateway also places a request on the new registration,
    // the pre-replace receipt must NOT double-credit `stopped` and mask the survivor's booking.
    let mut with_survivor = Receipts::default();
    with_survivor.issue("before", 0, None, false, Some(" dup"), None);
    with_survivor.set_via("before", 0, Some("gateway"));
    with_survivor.rebind("before", 0, "dup");
    with_survivor.issue("after", 0, None, false, Some("dup"), None);
    with_survivor.set_via("after", 0, Some("gateway"));
    with_survivor.issue("live", 0, None, false, Some("other"), None);
    with_survivor.set_via("live", 0, Some("gateway"));
    with_survivor.ingest([
        r0,
        r1,
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 300,
            request_id: String::new(),
            x_request_id: Some("other".to_string()),
        },
    ]);
    let seen_live = Seen {
        receipts: with_survivor,
        replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
        stopped_gateways: vec![script::StoppedGateway {
            name: "gateway".to_string(),
            step: 3,
            sent_end: 2,
            page,
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen_live, bed.worker("a").unwrap(), 3),
        "pre-replace receipt must not be credited toward the new registration's count"
    );
}

#[test]
fn terminated_open_send_before_worker_replace_does_not_block_credit() {
    use crate::{
        bed::tests::set_prior_receipts,
        receipts::{Receipt, Receipts},
    };

    let mut bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let r0 = Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: "dup-11111111-2222-3333-4444-555555555555".to_string(),
        x_request_id: None,
    };
    let r1 = Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 200,
        request_id: "dup-66666666-7777-8888-9999-aaaaaaaaaaaa".to_string(),
        x_request_id: None,
    };
    set_prior_receipts(&mut bed, 0, vec![r0.clone()]);

    let mut receipts = Receipts::default();
    receipts.grpc = true;
    receipts.issue("before", 0, None, true, Some(" dup"), None);
    receipts.set_via("before", 0, Some("g1"));
    receipts.rebind("before", 0, "dup");
    receipts.issue("after", 0, None, false, Some("dup"), None);
    receipts.set_via("after", 0, Some("g1"));
    receipts.ingest([r0, r1]);
    assert_eq!(receipts.unmatched.len(), 2);

    let page = vec![sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001")], 0.0)];
    let ended_before = [("before".to_string(), vec![Some(Duration::from_millis(10))])];
    let seen = Seen {
        receipts: receipts.clone(),
        replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
        open_ended: ended_before.clone().into(),
        stopped_gateways: vec![
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 1,
                sent_end: 1,
                page: page.clone(),
                ..script::StoppedGateway::default()
            },
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 4,
                sent_end: 2,
                page: page.clone(),
                ..script::StoppedGateway::default()
            },
        ],
        ..Seen::default()
    };
    assert!(
        !placed_since_registration(&seen, bed.worker("a").unwrap(), 2),
        "open send terminated by gateway restart before worker replace must not block post-replace credit"
    );

    // Open pre-replace send that completed before `replace: a` (even if its gateway stopped later)
    // is recorded in `open_ended` at or before `replace_at` and must also be excluded.
    let seen_after = Seen {
        receipts,
        replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
        open_ended: ended_before.into(),
        stopped_gateways: vec![
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 2,
                sent_end: 1,
                page: Vec::new(),
                ..script::StoppedGateway::default()
            },
            script::StoppedGateway {
                name: "g1".to_string(),
                step: 4,
                sent_end: 2,
                page,
                ..script::StoppedGateway::default()
            },
        ],
        ..Seen::default()
    };
    assert!(
        !placed_since_registration(&seen_after, bed.worker("a").unwrap(), 2),
        "open send completed at or before worker replace must be excluded from post-replace credit candidates"
    );
}

#[test]
fn in_flight_pre_replace_open_send_still_blocks_stopped_credit() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let mut receipts = Receipts::default();
    receipts.grpc = true;
    receipts.issue("before", 0, None, true, Some("dup"), None);
    receipts.set_via("before", 0, Some("g1"));
    receipts.issue("after", 0, None, false, Some("dup"), None);
    receipts.set_via("after", 0, Some("g2"));
    receipts.ingest([
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: "dup-11111111-2222-3333-4444-555555555555".to_string(),
            x_request_id: None,
        },
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 300,
            request_id: "dup-66666666-7777-8888-9999-aaaaaaaaaaaa".to_string(),
            x_request_id: None,
        },
    ]);
    let page = vec![sample(BOOKED, &[("worker", "grpc://127.0.0.1:7001")], 0.0)];
    for open_end in [None, Some(Duration::from_millis(30))] {
        let seen = Seen {
            receipts: receipts.clone(),
            replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
            open_ended: [("before".to_string(), vec![open_end])].into(),
            stopped_gateways: vec![script::StoppedGateway {
                name: "g2".to_string(),
                step: 3,
                sent_end: 2,
                page: page.clone(),
                ..script::StoppedGateway::default()
            }],
            ..Seen::default()
        };
        assert!(
            placed_since_registration(&seen, bed.worker("a").unwrap(), 2),
            "in-flight pre-replace open send (ended {open_end:?}) must stay a candidate so g2 cannot absorb both receipts"
        );
    }
}

#[test]
fn retained_pre_replace_open_send_on_same_stopped_gateway_gets_booking_credit() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[
        ("a", "http://127.0.0.1:7001"),
        ("b", "http://127.0.0.1:7002"),
    ]);
    let mut receipts = Receipts::default();
    receipts.issue("before", 0, None, true, Some("dup"), None);
    receipts.set_via("before", 0, Some("g1"));
    receipts.issue("after", 0, None, false, Some("dup"), None);
    receipts.set_via("after", 0, Some("g1"));
    receipts.ingest([
        Receipt {
            worker: "b".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
    ]);
    assert_eq!(receipts.unmatched.len(), 2);

    let both_booked = vec![
        sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0),
        sample(BOOKED, &[("worker", "http://127.0.0.1:7002")], 0.0),
    ];
    for open_end in [None, Some(Duration::from_millis(30))] {
        let seen = Seen {
            receipts: receipts.clone(),
            replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
            open_ended: [("before".to_string(), vec![open_end])].into(),
            stopped_gateways: vec![script::StoppedGateway {
                name: "g1".to_string(),
                step: 3,
                sent_end: 2,
                page: both_booked.clone(),
                ..script::StoppedGateway::default()
            }],
            ..Seen::default()
        };
        assert!(
            !placed_since_registration(&seen, bed.worker("a").unwrap(), 1),
            "retained pre-replace open send on the same stopped gateway (ended {open_end:?}) must not block booking credit"
        );
    }

    let only_b_booked = vec![sample(BOOKED, &[("worker", "http://127.0.0.1:7002")], 0.0)];
    let without_a_gauge = Seen {
        receipts,
        replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
        open_ended: [("before".to_string(), vec![None])].into(),
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 3,
            sent_end: 2,
            page: only_b_booked,
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&without_a_gauge, bed.worker("a").unwrap(), 1),
        "stopped gateway lacking worker a's booking gauge must not receive credit"
    );
}

#[test]
fn direct_open_send_to_other_worker_does_not_block_stopped_credit() {
    use crate::receipts::{Receipt, Receipts};

    let bed = bed_of(&[
        ("a", "http://127.0.0.1:7001"),
        ("b", "http://127.0.0.1:7002"),
    ]);
    let page = vec![sample(BOOKED, &[("worker", "http://127.0.0.1:7001")], 0.0)];
    let receipt_a = Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 200,
        request_id: String::new(),
        x_request_id: Some("dup".to_string()),
    };

    // Pending direct open send to worker `b` across `replace: a` cannot reach `a`.
    let mut receipts = Receipts::default();
    receipts.issue("direct-b", 0, Some("b"), true, Some("dup"), None);
    receipts.issue("via-g1", 0, None, false, Some("dup"), None);
    receipts.set_via("via-g1", 0, Some("g1"));
    receipts.ingest([
        Receipt {
            worker: "b".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        receipt_a.clone(),
    ]);
    let seen = Seen {
        receipts,
        replaced_at: [("a".to_string(), (1, Duration::from_millis(20)))].into(),
        open_ended: [("direct-b".to_string(), vec![None])].into(),
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 3,
            sent_end: 2,
            page: page.clone(),
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        !placed_since_registration(&seen, bed.worker("a").unwrap(), 1),
        "direct open request to worker b must not veto stopped-gateway credit on worker a"
    );

    // Converse: a direct send to worker `a` itself must stay a candidate so g1 cannot
    // double-credit the direct receipt on top of `own` and hide a surviving gateway's booking.
    let mut same_worker = Receipts::default();
    same_worker.issue("direct-a", 0, Some("a"), false, Some("dup"), None);
    same_worker.issue("via-g1", 0, None, false, Some("dup"), None);
    same_worker.set_via("via-g1", 0, Some("g1"));
    same_worker.issue("via-g2", 0, None, false, Some("other"), None);
    same_worker.set_via("via-g2", 0, Some("g2"));
    same_worker.ingest([
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 3,
            arrived_unix_ns: 300,
            request_id: String::new(),
            x_request_id: Some("other".to_string()),
        },
    ]);
    let seen_same = Seen {
        receipts: same_worker,
        own: [("a".to_string(), 1)].into(),
        stopped_gateways: vec![script::StoppedGateway {
            name: "g1".to_string(),
            step: 3,
            sent_end: 2,
            page,
            ..script::StoppedGateway::default()
        }],
        ..Seen::default()
    };
    assert!(
        placed_since_registration(&seen_same, bed.worker("a").unwrap(), 3),
        "direct send to worker a itself must remain a candidate to avoid double-crediting own"
    );
}

#[test]
fn stopped_gateway_rate_limit_uses_scrape_timestamp_without_post_scrape_refill() {
    let cell = cell::parse(
        "shows: Stopped gateway refill window stops at metrics scrape time.\n\
         controller: { replicas: [lead] }\n\
         gateways: [g1]\n\
         gateway: { args: [--max-concurrent-requests, \"1\", --rate-limit-tokens-per-second, \"10\"] }\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: open-empty, via: g1, count: 2, open: true, headers: { x-request-id: \"\" } }\n\
           - kill: g1\n\
           - restart: g1\n\
         expect:\n\
           - received: { a: 2 }\n",
    )
    .unwrap();
    let spec = json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default" }]
    });
    let fill = |text: &str, _: u32| text.to_string();
    let mut seen = Seen::default();
    seen.open_admitted.insert("open-empty".to_string(), 2);
    seen.stopped_gateways.push(script::StoppedGateway {
        name: "g1".to_string(),
        step: 1,
        scraped_at: Duration::from_millis(90),
        page: vec![sample(
            "smg_http_rate_limit_total",
            &[("result", "allowed")],
            2.0,
        )],
        ..script::StoppedGateway::default()
    });
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("g1", &[])],
        Duration::from_millis(120),
        Some(("lead", &[])),
        &fill,
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("allowed 2") && f.contains("above the gateway limit's 1")),
        "expected allowed=2 at scraped_at=90 ms to exceed capacity 1 + 10/s refill, got: {findings:?}"
    );

    seen.stopped_gateways[0].scraped_at = Duration::from_millis(120);
    let post_refill = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("g1", &[])],
        Duration::from_millis(120),
        Some(("lead", &[])),
        &fill,
    );
    assert!(
        post_refill.is_empty(),
        "expected 120 ms window at capacity 1 + 10/s refill to allow 2, got: {post_refill:?}"
    );
}
