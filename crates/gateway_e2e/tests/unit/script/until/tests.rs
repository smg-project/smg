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
    open.spawn(async { Err(anyhow!("`queued`: open request 1 ended with status 429")) });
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
    open.spawn(async { Err(anyhow!("`queued`: open request 1 ended with status 429")) });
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
    open.spawn(async { Err(anyhow!("`queued`: open request 1 ended with status 429")) });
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

fn readiness(status: &str) -> String {
    format!("HTTP/1.1 {status}\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{{}}")
}

#[tokio::test]
async fn a_wait_for_ready_ends_when_each_gateway_named_answers_ready_and_fails_at_its_time() {
    let mut bed = bed();
    let reads = Arc::new(AtomicUsize::new(0));
    let seen_reads = Arc::clone(&reads);
    // Not ready at its first two reads.
    *gateway_of(&mut bed) = writing(move |read| {
        seen_reads.fetch_add(1, Ordering::SeqCst);
        readiness(if read < 2 {
            "503 Service Unavailable"
        } else {
            "200 OK"
        })
    });
    let never = writing(|_| readiness("503 Service Unavailable"));
    add_gateway(&mut bed, "g2", &never, "http://127.0.0.1:4/metrics");
    let client = http::client().unwrap();
    let mut open = JoinSet::new();

    until_ready("gateway", 5000, &mut bed, &client, &mut open)
        .await
        .unwrap();
    assert_eq!(reads.load(Ordering::SeqCst), 3);

    // `each` reads `g2` behind the first gateway in every round, and names the one that
    // was not ready.
    let failed = until_ready("each", 300, &mut bed, &client, &mut open)
        .await
        .unwrap_err();
    let failed = format!("{failed:#}");
    assert!(
        failed.starts_with(&format!(
            "within 300 ms `g2` was not ready: GET {never}/readiness: HTTP 503"
        )),
        "{failed}"
    );
    assert!(reads.load(Ordering::SeqCst) >= 4);
}

/// A gateway's readiness can go back to not ready: each round reads every
/// gateway again, and one that was ready before another was does not stand
/// for ready now.
#[tokio::test]
async fn a_wait_for_each_gateway_ends_where_all_answer_ready_in_one_round() {
    let unready = "503 Service Unavailable";
    let mut bed = bed();
    let reads = Arc::new(AtomicUsize::new(0));
    let seen_reads = Arc::clone(&reads);
    // Ready at its first read, not at the two behind it, then ready.
    *gateway_of(&mut bed) = writing(move |read| {
        seen_reads.fetch_add(1, Ordering::SeqCst);
        readiness(if matches!(read, 1 | 2) {
            unready
        } else {
            "200 OK"
        })
    });
    // A gateway that is ready from its second read on.
    let late = || writing(move |read| readiness(if read == 0 { unready } else { "200 OK" }));
    add_gateway(&mut bed, "g2", &late(), "http://127.0.0.1:4/metrics");
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    until_ready("each", 5000, &mut bed, &client, &mut open)
        .await
        .unwrap();
    // The fourth round is the first in which both answer ready.
    assert_eq!(reads.load(Ordering::SeqCst), 4);

    // Ready at its first read alone: never in a round with `g2`.
    let mut bed = self::bed();
    let first = writing(move |read| readiness(if read == 0 { "200 OK" } else { unready }));
    *gateway_of(&mut bed) = first.clone();
    add_gateway(&mut bed, "g2", &late(), "http://127.0.0.1:4/metrics");
    let apart = until_ready("each", 300, &mut bed, &client, &mut open).await;
    let apart = apart.expect_err("the gateways were never ready in one round");
    let apart = format!("{apart:#}");
    assert!(
        apart.starts_with(&format!(
            "within 300 ms `gateway` was not ready: GET {first}/readiness: HTTP 503"
        )),
        "{apart}"
    );
}

/// The step's time can end while a gateway's answer is awaited: the failure
/// names that gateway, not one whose earlier answer was not ready.
#[tokio::test]
async fn a_wait_for_ready_that_ends_at_its_time_names_the_gateway_it_waits_for() {
    let mut bed = bed();
    // Not ready at its first read alone.
    *gateway_of(&mut bed) = writing(|read| {
        readiness(if read == 0 {
            "503 Service Unavailable"
        } else {
            "200 OK"
        })
    });
    // An answer that comes after the step's time.
    let stalled = writing(|_| {
        std::thread::sleep(Duration::from_secs(5));
        readiness("200 OK")
    });
    add_gateway(&mut bed, "g2", &stalled, "http://127.0.0.1:4/metrics");
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let failed = until_ready("each", 1000, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "within 1000 ms `g2` did not answer its readiness route"
    );
}

#[tokio::test]
async fn a_wait_for_ready_fails_at_once_where_an_open_request_failed() {
    let mut bed = bed();
    *gateway_of(&mut bed) = writing(|_| readiness("503 Service Unavailable"));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    open.spawn(async { Err(anyhow!("`queued`: open request 1 ended with status 429")) });
    let failed = until_ready("gateway", 5000, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "`queued`: open request 1 ended with status 429"
    );
}
