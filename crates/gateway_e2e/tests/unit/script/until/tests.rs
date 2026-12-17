use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use anyhow::anyhow;
use serde_json::json;

use super::*;
use crate::{
    bed::tests::{add_gateway, gateway_of, metrics_of, serving, with_controller, writing},
    cell::Bound,
    http,
    script::tests::{bed, held_and_gauge},
};

#[test]
fn a_load_is_held_against_the_bounds_a_step_names() {
    let read = |running: Option<Bound>, waiting: Option<Bound>| LoadRead {
        worker: "busy".to_string(),
        running,
        waiting,
    };
    let load = Load {
        running: 1,
        waiting: 5,
    };
    let least = |min| Bound {
        min: Some(min),
        max: None,
    };
    assert!(holds(
        &read(Some(Bound::exactly(1)), Some(Bound::exactly(5))),
        load
    ));
    assert!(holds(&read(None, Some(least(5))), load));
    assert!(holds(&read(Some(least(1)), None), load));
    assert!(!holds(&read(Some(Bound::exactly(2)), None), load));
    assert!(!holds(&read(Some(Bound::exactly(1)), Some(least(6))), load));
}

#[tokio::test]
async fn a_wait_for_a_report_ends_at_its_time_whatever_is_read_later() {
    // The gateway's worker list: its first read holds no waiting request,
    // and every later read holds five.
    let gateway = serving(|read| {
        let waiting = if read == 0 { 0 } else { 5 };
        json!({ "workers": [{
            "url": "http://127.0.0.1:7002",
            "engine_load": { "loads": [{ "num_running_reqs": 1, "num_waiting_reqs": waiting }] },
        }] })
    });
    let mut bed = bed();
    *gateway_of(&mut bed) = gateway;
    let client = http::client().unwrap();
    let want: LoadRead = serde_yaml::from_str("{ worker: busy, waiting: 5 }").unwrap();
    // The second read stands behind a pause that is longer than the step's
    // time: the report it would read does not end the wait.
    let late = until_reads(&want, 20, &mut bed, &client, &mut JoinSet::new()).await;
    let late = format!("{:#}", late.unwrap_err());
    assert!(
        late.starts_with(
            "within 20 ms the gateway did not read the report the step names of `busy`"
        ),
        "{late}"
    );
    until_reads(&want, 5000, &mut bed, &client, &mut JoinSet::new())
        .await
        .unwrap();
}

/// A metrics page whose held gauge reads 0 at its first read and 8 at every
/// later one.
fn held_page(read: usize) -> String {
    let body = format!(
        "smg_held{{admission=\"gate\"}} {}\n",
        if read == 0 { 0 } else { 8 }
    );
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn a_wait_for_a_metric_ends_when_the_series_holds_and_fails_at_its_time() {
    let mut bed = bed();
    *metrics_of(&mut bed) = format!("{}/metrics", writing(held_page));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let want = |is: u32| -> Metric {
        let text = format!("{{ name: smg_held, labels: {{ admission: gate }}, is: {is} }}");
        serde_yaml::from_str(&text).unwrap()
    };
    until_metric(&want(8), 5000, None, &mut bed, &client, &mut open)
        .await
        .unwrap();
    let never = until_metric(&want(9), 200, None, &mut bed, &client, &mut open).await;
    let never = format!("{:#}", never.unwrap_err());
    assert_eq!(
        never,
        "within 200 ms smg_held{admission=\"gate\"} reads 8, where the cell expects 9"
    );
}

#[tokio::test]
async fn a_wait_for_a_metric_fails_at_once_where_an_open_request_failed() {
    let mut bed = bed();
    *metrics_of(&mut bed) = format!("{}/metrics", writing(held_page));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    open.spawn(async {
        Err(Failure::Behavior(anyhow!(
            "`queued`: open request 1 ended with status 429"
        )))
    });
    let want: Metric = serde_yaml::from_str("{ name: smg_held, is: 9 }").unwrap();
    let failed = until_metric(&want, 5000, None, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "`queued`: open request 1 ended with status 429"
    );
}

#[tokio::test]
async fn a_wait_for_a_metric_names_a_failed_open_request_while_the_page_stalls() {
    let mut bed = bed();
    // A page that answers after the step's time.
    let stalled = writing(|_| {
        std::thread::sleep(Duration::from_secs(5));
        String::new()
    });
    *metrics_of(&mut bed) = format!("{stalled}/metrics");
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    open.spawn(async {
        Err(Failure::Behavior(anyhow!(
            "`queued`: open request 1 ended with status 429"
        )))
    });
    let want: Metric = serde_yaml::from_str("{ name: smg_held, is: 9 }").unwrap();
    let failed = until_metric(&want, 1000, None, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "`queued`: open request 1 ended with status 429"
    );
}

#[tokio::test]
async fn a_wait_behind_a_held_send_needs_the_count_held_to_rise_by_its_requests() {
    let mut bed = bed();
    let page = "smg_held{admission=\"gate\"} 8\n\
                smg_policy_admission_requests_total{admission=\"gate\",band=\"0\",result=\"held\"} 6\n\
                smg_policy_admission_requests_total{admission=\"gate\",band=\"100\",result=\"held\"} 2\n";
    *metrics_of(&mut bed) = format!("{}/metrics", writing(page_after(Duration::ZERO, page)));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let want: Metric =
        serde_yaml::from_str("{ name: smg_held, labels: { admission: gate }, is: 8 }").unwrap();
    // Eight held from none, over both bands.
    until_metric(&want, 5000, Some((0.0, 8)), &mut bed, &client, &mut open)
        .await
        .unwrap();
    // One more held where eight were counted already: no rise.
    let stale = until_metric(&want, 300, Some((8.0, 1)), &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", stale.unwrap_err()),
        "within 300 ms smg_policy_admission_requests_total{result=\"held\"} read 8 before the 1 \
         held requests of the step before, and 8 now"
    );
}

/// A metrics page as an answer: `body`, written after `delay`.
fn page_after(delay: Duration, body: &'static str) -> impl Fn(usize) -> String {
    move |_| {
        std::thread::sleep(delay);
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    }
}

#[tokio::test]
async fn open_requests_that_end_well_do_not_restart_a_slow_read_of_the_page() {
    let mut bed = bed();
    let page = "smg_held{admission=\"gate\"} 8\n";
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(page_after(Duration::from_millis(300), page))
    );
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    // An open request ends well every 100 ms, past the step's time.
    for at in 1..=20 {
        open.spawn(async move {
            sleep(Duration::from_millis(100 * at)).await;
            Ok(())
        });
    }
    let want: Metric = serde_yaml::from_str("{ name: smg_held, is: 8 }").unwrap();
    until_metric(&want, 1500, None, &mut bed, &client, &mut open)
        .await
        .unwrap();
}

#[tokio::test]
async fn a_wait_behind_a_held_send_counts_the_requests_held_not_the_gauge() {
    // An older ticket left as the new one came: the gauge reads 1 before
    // and after, while the count of requests held rose from 1 to 2.
    let mut bed = bed();
    let page = "smg_policy_admission_held{admission=\"gate\"} 1\n\
                smg_policy_admission_requests_total{admission=\"gate\",band=\"0\",result=\"held\"} 2\n";
    *metrics_of(&mut bed) = format!("{}/metrics", writing(page_after(Duration::ZERO, page)));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let want: Metric = serde_yaml::from_str(
        "{ name: smg_policy_admission_held, labels: { admission: gate }, is: 1 }",
    )
    .unwrap();
    until_metric(&want, 1000, Some((1.0, 1)), &mut bed, &client, &mut open)
        .await
        .unwrap();
}

#[tokio::test]
async fn a_wait_for_a_report_ends_at_once_where_an_open_request_failed() {
    // A worker list that never names the worker: the report never comes.
    let mut bed = bed();
    *gateway_of(&mut bed) = serving(|_| json!({ "workers": [] }));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    open.spawn(async {
        Err(Failure::Behavior(anyhow!(
            "`queued`: open request 1 ended with status 429"
        )))
    });
    let want: LoadRead = serde_yaml::from_str("{ worker: busy, running: 1 }").unwrap();
    let failed = until_reads(&want, 5000, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "`queued`: open request 1 ended with status 429"
    );
}

#[tokio::test]
async fn a_page_that_shows_the_request_held_is_not_read_for_the_wait_itself() {
    // The gauge is read before the counts: the first page caught the
    // request between them, so it counts it held and shows no queue yet.
    let mut bed = bed();
    let page = |read: usize| {
        if read == 0 {
            held_and_gauge(0, 1)
        } else {
            held_and_gauge(1, 1)
        }
    };
    *metrics_of(&mut bed) = format!("{}/metrics", writing(page));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let empty: Metric = serde_yaml::from_str(
        "{ name: smg_policy_admission_held, labels: { admission: gate }, is: 0 }",
    )
    .unwrap();
    let waited = until_metric(&empty, 500, Some((0.0, 1)), &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", waited.unwrap_err()),
        "within 500 ms smg_policy_admission_held{admission=\"gate\"} reads 1, where the cell \
         expects 0"
    );
}

#[tokio::test]
async fn a_wait_for_a_metric_reads_the_named_program_or_each_gateway() {
    let mut bed = bed();
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(page_after(Duration::ZERO, "smg_hosts 2\nsmg_split 2\n"))
    );
    let g2_reads = Arc::new(AtomicUsize::new(0));
    let seen_reads = Arc::clone(&g2_reads);
    let g2_metrics = format!(
        "{}/metrics",
        writing(move |read| {
            seen_reads.fetch_add(1, Ordering::SeqCst);
            let value = if read == 0 { 1 } else { 2 };
            let body = format!("smg_hosts {value}\nsmg_split 1\n");
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    );
    add_gateway(&mut bed, "g2", "http://127.0.0.1:3", &g2_metrics);
    let lead_metrics = format!(
        "{}/metrics",
        writing(page_after(Duration::ZERO, "smg_policy_sheds_total 3\n"))
    );
    with_controller(&mut bed, "lead", "127.0.0.1:4", &lead_metrics);
    let client = http::client().unwrap();
    let mut open = JoinSet::new();

    let on_lead: Metric =
        serde_yaml::from_str("{ name: smg_policy_sheds_total, of: lead, is: 3 }").unwrap();
    until_metric(&on_lead, 2000, None, &mut bed, &client, &mut open)
        .await
        .unwrap();

    // `g2` reaches 2 on its second scrape, so `of: each` waits past the first.
    let on_each: Metric = serde_yaml::from_str("{ name: smg_hosts, of: each, is: 2 }").unwrap();
    until_metric(&on_each, 2000, None, &mut bed, &client, &mut open)
        .await
        .unwrap();
    assert!(
        g2_reads.load(Ordering::SeqCst) >= 2,
        "expected `of: each` to wait for `g2`'s second scrape"
    );

    // A mismatch on `g2` alone fails `of: each` even when the first gateway holds.
    let split_each: Metric = serde_yaml::from_str("{ name: smg_split, of: each, is: 2 }").unwrap();
    let split_failed = until_metric(&split_each, 200, None, &mut bed, &client, &mut open)
        .await
        .unwrap_err();
    assert_eq!(
        format!("{split_failed:#}"),
        "within 200 ms `g2`: smg_split{} reads 1, where the cell expects 2"
    );

    let miss_g2: Metric = serde_yaml::from_str("{ name: smg_hosts, of: g2, is: 9 }").unwrap();
    let failed = until_metric(&miss_g2, 200, None, &mut bed, &client, &mut open)
        .await
        .unwrap_err();
    assert_eq!(
        format!("{failed:#}"),
        "within 200 ms `g2`: smg_hosts{} reads 2, where the cell expects 9"
    );
}

#[tokio::test]
async fn a_stalled_report_or_metric_read_after_an_initial_poll_is_a_harness_error() {
    let client = http::client().unwrap();

    // 1. `until_reads`: first poll succeeds with waiting=0, second poll stalls.
    let gateway = writing(|read| {
        if read == 0 {
            let body = json!({ "workers": [{
                "url": "http://127.0.0.1:7002",
                "engine_load": { "loads": [{ "num_running_reqs": 1, "num_waiting_reqs": 0 }] },
            }] })
            .to_string();
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        } else {
            std::thread::sleep(Duration::from_secs(5));
            String::new()
        }
    });
    let mut load_bed = bed();
    *gateway_of(&mut load_bed) = gateway;
    let want_load: LoadRead = serde_yaml::from_str("{ worker: busy, waiting: 5 }").unwrap();
    let err = until_reads(
        &want_load,
        2500,
        &mut load_bed,
        &client,
        &mut JoinSet::new(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "stalled load read after initial poll must be Harness, got: {err:?}"
    );

    // 2. `until_metric`: first poll succeeds with 0, second poll stalls (both above and below read timeout).
    for within_ms in [2500, 200] {
        let mut metric_bed = bed();
        *metrics_of(&mut metric_bed) = format!(
            "{}/metrics",
            writing(|read| {
                if read == 0 {
                    let body = "smg_held{admission=\"gate\"} 0\n";
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                         connection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    std::thread::sleep(Duration::from_secs(5));
                    String::new()
                }
            })
        );
        let want_metric: Metric =
            serde_yaml::from_str("{ name: smg_held, labels: { admission: gate }, is: 8 }").unwrap();
        let err = until_metric(
            &want_metric,
            within_ms,
            None,
            &mut metric_bed,
            &client,
            &mut JoinSet::new(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Failure::Harness(_)),
            "stalled metric read (within_ms={within_ms}) after initial poll must be Harness, got: {err:?}"
        );
    }
}

#[tokio::test]
async fn a_delayed_first_report_or_metric_response_past_within_ms_is_a_harness_error() {
    let client = http::client().unwrap();

    // 1. `until_reads`: first response matches, but arrives after `within_ms`.
    let gateway = writing(|_| {
        std::thread::sleep(Duration::from_millis(250));
        let body = json!({ "workers": [{
            "url": "http://127.0.0.1:7002",
            "engine_load": { "loads": [{ "num_running_reqs": 1, "num_waiting_reqs": 5 }] },
        }] })
        .to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut load_bed = bed();
    *gateway_of(&mut load_bed) = gateway;
    let want_load: LoadRead = serde_yaml::from_str("{ worker: busy, waiting: 5 }").unwrap();
    let err = until_reads(&want_load, 150, &mut load_bed, &client, &mut JoinSet::new())
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "delayed first load response must be Harness, got: {err:?}"
    );

    // 2. `until_metric`: first response matches, but arrives after `within_ms`.
    let mut metric_bed = bed();
    *metrics_of(&mut metric_bed) = format!(
        "{}/metrics",
        writing(page_after(
            Duration::from_millis(250),
            "smg_held{admission=\"gate\"} 8\n",
        ))
    );
    let want_metric: Metric =
        serde_yaml::from_str("{ name: smg_held, labels: { admission: gate }, is: 8 }").unwrap();
    let err = until_metric(
        &want_metric,
        150,
        None,
        &mut metric_bed,
        &client,
        &mut JoinSet::new(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "delayed first metric response must be Harness, got: {err:?}"
    );
}

#[tokio::test]
async fn a_healthy_read_crossing_within_ms_after_a_mismatch_stays_a_behavior_failure() {
    let client = http::client().unwrap();

    // 1. `until_metric`: first read answers immediately, second read crosses the 120 ms deadline.
    let metric_reads = Arc::new(AtomicUsize::new(0));
    let seen_metric = Arc::clone(&metric_reads);
    let mut metric_bed = bed();
    *metrics_of(&mut metric_bed) = format!(
        "{}/metrics",
        writing(move |read| {
            seen_metric.fetch_add(1, Ordering::SeqCst);
            if read > 0 {
                std::thread::sleep(Duration::from_millis(120));
            }
            let body = "smg_held{admission=\"gate\"} 0\n";
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    );
    let want_metric: Metric =
        serde_yaml::from_str("{ name: smg_held, labels: { admission: gate }, is: 8 }").unwrap();
    let err = until_metric(
        &want_metric,
        120,
        None,
        &mut metric_bed,
        &client,
        &mut JoinSet::new(),
    )
    .await
    .unwrap_err();
    assert!(
        metric_reads.load(Ordering::SeqCst) >= 2,
        "expected a second metric read crossing the deadline"
    );
    assert!(
        matches!(err, Failure::Behavior(_)),
        "healthy metric read crossing deadline after mismatch must stay Behavior, got: {err:?}"
    );
    assert!(
        format!("{err:#}").contains("reads 0, where the cell expects 8"),
        "{err:#}"
    );

    // 2. `until_reads`: first read answers immediately, second read crosses the 120 ms deadline.
    let load_reads = Arc::new(AtomicUsize::new(0));
    let seen_load = Arc::clone(&load_reads);
    let gateway = writing(move |read| {
        seen_load.fetch_add(1, Ordering::SeqCst);
        if read > 0 {
            std::thread::sleep(Duration::from_millis(120));
        }
        let body = json!({ "workers": [{
            "url": "http://127.0.0.1:7002",
            "engine_load": { "loads": [{ "num_running_reqs": 1, "num_waiting_reqs": 0 }] },
        }] })
        .to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut load_bed = bed();
    *gateway_of(&mut load_bed) = gateway;
    let want_load: LoadRead = serde_yaml::from_str("{ worker: busy, waiting: 5 }").unwrap();
    let err = until_reads(&want_load, 120, &mut load_bed, &client, &mut JoinSet::new())
        .await
        .unwrap_err();
    assert!(
        load_reads.load(Ordering::SeqCst) >= 2,
        "expected a second load read crossing the deadline"
    );
    assert!(
        matches!(err, Failure::Behavior(_)),
        "healthy load read crossing deadline after mismatch must stay Behavior, got: {err:?}"
    );
    assert!(
        format!("{err:#}").contains("1 running and 0 waiting"),
        "{err:#}"
    );
}

#[tokio::test]
async fn a_match_completed_after_deadline_while_draining_open_joins_is_a_harness_error() {
    let client = http::client().unwrap();

    // 1. `until_metric`: draining ready open joins exhausts the coop budget and lets another task
    // run past `within_ms` before the read starts; the late match must not pass the step.
    let mut open = JoinSet::new();
    let mut handles = Vec::new();
    for _ in 0..200 {
        handles.push(open.spawn(async { Ok(()) }));
    }
    while handles.iter().any(|handle| !handle.is_finished()) {
        tokio::task::yield_now().await;
    }
    let mut metric_bed = bed();
    *metrics_of(&mut metric_bed) = format!(
        "{}/metrics",
        writing(page_after(
            Duration::ZERO,
            "smg_held{admission=\"gate\"} 8\n",
        ))
    );
    let want_metric: Metric =
        serde_yaml::from_str("{ name: smg_held, labels: { admission: gate }, is: 8 }").unwrap();
    let mut blocker = JoinSet::new();
    blocker.spawn(async {
        std::thread::sleep(Duration::from_millis(80));
    });
    let err = until_metric(&want_metric, 40, None, &mut metric_bed, &client, &mut open)
        .await
        .expect_err("metric read completing past deadline must not pass the step");
    blocker.join_next().await;
    assert!(
        matches!(err, Failure::Harness(_)),
        "late metric match after draining open joins must be Harness, got: {err:?}"
    );

    // 2. `until_reads`: same late match after draining ready open joins.
    let mut open = JoinSet::new();
    let mut handles = Vec::new();
    for _ in 0..200 {
        handles.push(open.spawn(async { Ok(()) }));
    }
    while handles.iter().any(|handle| !handle.is_finished()) {
        tokio::task::yield_now().await;
    }
    let gateway = serving(|_| {
        json!({ "workers": [{
            "url": "http://127.0.0.1:7002",
            "engine_load": { "loads": [{ "num_running_reqs": 1, "num_waiting_reqs": 5 }] },
        }] })
    });
    let mut load_bed = bed();
    *gateway_of(&mut load_bed) = gateway;
    let want_load: LoadRead = serde_yaml::from_str("{ worker: busy, waiting: 5 }").unwrap();
    let mut blocker = JoinSet::new();
    blocker.spawn(async {
        std::thread::sleep(Duration::from_millis(80));
    });
    let err = until_reads(&want_load, 40, &mut load_bed, &client, &mut open)
        .await
        .expect_err("load read completing past deadline must not pass the step");
    blocker.join_next().await;
    assert!(
        matches!(err, Failure::Harness(_)),
        "late load match after draining open joins must be Harness, got: {err:?}"
    );
}

#[tokio::test]
async fn an_of_each_sweep_does_not_start_a_second_gateway_scrape_after_the_deadline() {
    let client = http::client().unwrap();
    let mut bed = bed();
    // Gateway 1 mismatches immediately on sweep 1 (setting `observed`), then matches after the
    // 250 ms deadline on sweep 2.
    let g1_reads = Arc::new(AtomicUsize::new(0));
    let seen_g1 = Arc::clone(&g1_reads);
    let g1 = writing(move |read| {
        seen_g1.fetch_add(1, Ordering::SeqCst);
        let body = if read == 0 {
            "smg_hosts 0\n"
        } else {
            std::thread::sleep(Duration::from_millis(300));
            "smg_hosts 2\n"
        };
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    *metrics_of(&mut bed) = format!("{g1}/metrics");
    let g2_reads = Arc::new(AtomicUsize::new(0));
    let seen_g2 = Arc::clone(&g2_reads);
    let g2 = writing(move |_| {
        seen_g2.fetch_add(1, Ordering::SeqCst);
        let body = "smg_hosts 0\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    add_gateway(
        &mut bed,
        "g2",
        "http://127.0.0.1:3",
        &format!("{g2}/metrics"),
    );

    let want: Metric = serde_yaml::from_str("{ name: smg_hosts, of: each, is: 2 }").unwrap();
    let err = until_metric(&want, 250, None, &mut bed, &client, &mut JoinSet::new())
        .await
        .unwrap_err();
    match &err {
        Failure::Harness(error) => {
            let text = format!("{error:#}");
            assert!(
                text.contains("the sweep across gateways did not finish within 250 ms"),
                "expected interrupted-sweep diagnostic, got: {text}"
            );
        }
        Failure::Behavior(error) => panic!(
            "of: each sweep crossing deadline on g1 must be Harness without scraping g2, got: Behavior({error:#})"
        ),
    }
    assert_eq!(
        g1_reads.load(Ordering::SeqCst),
        2,
        "both sweep 1 and sweep 2 must scrape g1"
    );
    assert_eq!(
        g2_reads.load(Ordering::SeqCst),
        0,
        "g2 must not be scraped after the step deadline"
    );
}

#[tokio::test]
async fn an_open_request_failing_after_within_ms_during_a_stalled_first_scrape_is_a_harness_error()
{
    let client = http::client().unwrap();

    // 1. `until_metric`: stalled first scrape with within_ms: 100, open request 429 at 200 ms.
    let mut metric_bed = bed();
    *metrics_of(&mut metric_bed) = format!(
        "{}/metrics",
        writing(page_after(
            Duration::from_millis(500),
            "smg_held{admission=\"gate\"} 8\n",
        ))
    );
    let mut open = JoinSet::new();
    open.spawn(async {
        sleep(Duration::from_millis(200)).await;
        Err(Failure::Behavior(anyhow!(
            "`queued`: open request 1 ended with status 429"
        )))
    });
    let want_metric: Metric =
        serde_yaml::from_str("{ name: smg_held, labels: { admission: gate }, is: 8 }").unwrap();
    let err = until_metric(&want_metric, 100, None, &mut metric_bed, &client, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "open request failing after within_ms during stalled first metric scrape must be Harness, got: {err:?}"
    );

    // 2. `until_reads`: stalled first load read with within_ms: 100, open request 429 at 200 ms.
    let gateway = writing(|_| {
        std::thread::sleep(Duration::from_millis(500));
        let body = json!({ "workers": [{
            "url": "http://127.0.0.1:7002",
            "engine_load": { "loads": [{ "num_running_reqs": 1, "num_waiting_reqs": 5 }] },
        }] })
        .to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut load_bed = bed();
    *gateway_of(&mut load_bed) = gateway;
    let mut open = JoinSet::new();
    open.spawn(async {
        sleep(Duration::from_millis(200)).await;
        Err(Failure::Behavior(anyhow!(
            "`queued`: open request 1 ended with status 429"
        )))
    });
    let want_load: LoadRead = serde_yaml::from_str("{ worker: busy, waiting: 5 }").unwrap();
    let err = until_reads(&want_load, 100, &mut load_bed, &client, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "open request failing after within_ms during stalled first load read must be Harness, got: {err:?}"
    );
}
