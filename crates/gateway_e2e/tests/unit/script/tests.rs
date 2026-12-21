use std::sync::mpsc;

use serde_json::json;

use super::*;
use crate::bed::tests::{
    bed_of, gateway_of, idle_admin, metrics_of, on_port, serving, with_admin,
    with_standing_controller, writing,
};

pub(super) fn bed() -> Bed {
    bed_of(&[
        ("idle", "http://127.0.0.1:7001"),
        ("busy", "http://127.0.0.1:7002"),
    ])
}

#[test]
fn a_placeholder_is_filled_with_a_workers_address_or_a_requests_number() {
    let bed = bed();
    for (text, number, filled) in [
        ("key-${n}", Some(7), "key-7"),
        (
            "${idle} and ${busy}",
            Some(0),
            "http://127.0.0.1:7001 and http://127.0.0.1:7002",
        ),
        ("${idle}", None, "http://127.0.0.1:7001"),
        ("key-${n}", None, "key-${n}"),
        ("${gone} ${n}", Some(3), "${gone} 3"),
        ("open ${idle", Some(3), "open ${idle"),
        ("no placeholder", Some(3), "no placeholder"),
    ] {
        assert_eq!(fill(text, number, &bed), filled, "{text}");
    }
}

#[test]
fn an_answer_says_its_code_and_itself_in_short() {
    let refused = Answer {
        status: 429,
        body: r#"{"error":{"type":"rate_limit","code":"rate_limited","message":"slow down"}}"#
            .to_string(),
        ..Answer::default()
    };
    assert_eq!(refused.code().as_deref(), Some("rate_limited"));
    assert!(refused.in_short().starts_with("status 429 ({\"error\""));
    let plain = Answer {
        status: 200,
        body: "not JSON".to_string(),
        ..Answer::default()
    };
    assert_eq!(plain.code(), None);
    let none = Answer::none("connection refused".to_string());
    assert_eq!(none.status, 0);
    assert_eq!(none.in_short(), "no answer (connection refused)");
}

#[test]
fn the_gateways_share_of_a_workers_count_leaves_out_the_scripts_own_requests() {
    assert_eq!(gateways_share("busy", 26, 6).unwrap(), 20);
    assert_eq!(gateways_share("busy", 6, 6).unwrap(), 0);
    let fewer = format!("{:#}", gateways_share("busy", 5, 6).unwrap_err());
    assert_eq!(
        fewer,
        "`busy` counts 5 requests, fewer than the 6 the script sent to it itself"
    );
}

fn taking_one() -> (String, mpsc::Receiver<String>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (send, taken) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut part = [0_u8; 4096];
        while !whole(&request) {
            let read = stream.read(&mut part).unwrap();
            request.extend_from_slice(&part[..read]);
        }
        let ok = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
        stream.write_all(ok.as_bytes()).unwrap();
        send.send(String::from_utf8(request).unwrap()).unwrap();
    });
    (address, taken)
}

fn whole(request: &[u8]) -> bool {
    let text = String::from_utf8_lossy(request);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    let length = head
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length: ")
                .map(str::to_string)
        })
        .and_then(|length| length.trim().parse::<usize>().ok())
        .unwrap_or(0);
    body.len() >= length
}

#[tokio::test]
async fn a_stated_load_is_posted_to_the_workers_own_load_route() {
    let mut bed = bed();
    let (admin, taken) = taking_one();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let busy = bed.worker("busy").unwrap().clone();
    let client = http::client().unwrap();
    let load = json!({ "num_waiting_reqs": 8 });
    bed.state_load(&client, &busy, &load).await.unwrap();
    let request = taken.recv().unwrap();
    assert!(
        request.starts_with("POST /admin/load/http:7002 HTTP/1.1\r\n"),
        "{request}"
    );
    assert!(
        request.ends_with("\r\n\r\n{\"num_waiting_reqs\":8}"),
        "{request}"
    );
}

#[tokio::test]
async fn a_stated_load_goes_to_the_workers_admin_api_and_a_refusal_fails_it() {
    let mut bed = bed();
    let load = json!({ "num_waiting_reqs": 8 });
    let client = http::client().unwrap();
    with_admin(&mut bed, "busy", &idle_admin("http:7002", 0), "http:7002");
    let busy = bed.worker("busy").unwrap().clone();
    bed.state_load(&client, &busy, &load).await.unwrap();
    let refusing = writing(|_| {
        "HTTP/1.1 400 Bad Request\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into()
    });
    with_admin(&mut bed, "busy", &refusing, "http:7002");
    let busy = bed.worker("busy").unwrap().clone();
    let refused = bed.state_load(&client, &busy, &load).await.unwrap_err();
    assert!(
        format!("{refused:#}").contains("/admin/load/http:7002"),
        "{refused:#}"
    );
}

/// A cell of `idle` and `busy`, each with `words`, whose first step states `serving` of `busy`.
fn health_cell(words: &str, serving: bool) -> Cell {
    let text = format!(
        "shows: A cell.\nworkers: [{{ name: idle{words} }}, {{ name: busy{words} }}]\n\
         script: [{{ health: {{ worker: busy, serving: {serving} }} }}, {{ send: {{ as: s }} }}]\n\
         expect: [{{ answers: {{ of: s, status: 200 }} }}]"
    );
    crate::cell::parse(&text).unwrap()
}

#[tokio::test]
async fn a_health_step_posts_its_word_to_the_admin_route_of_the_workers_port() {
    for (words, scheme, serving) in [("", "http", false), (", wire: grpc", "grpc", true)] {
        let cell = health_cell(words, serving);
        let busy_url = format!("{scheme}://127.0.0.1:7002");
        let mut bed = bed_of(&[
            ("idle", &format!("{scheme}://127.0.0.1:7001")),
            ("busy", &busy_url),
        ]);
        let (admin, taken) = taking_one();
        with_admin(&mut bed, "busy", &admin, &format!("{scheme}:7002"));
        on_port(&mut bed, "busy", 7002, &cell.workers[1]);
        assert_eq!(bed.worker("busy").unwrap().url, busy_url);
        run_some(&cell, 0..1, &mut bed).await.unwrap();
        let request = taken.recv().unwrap();
        assert!(
            request.starts_with("POST /admin/serving/7002 HTTP/1.1\r\n"),
            "{request}"
        );
        let body = format!("\r\n\r\n{{\"serving\":{serving}}}");
        assert!(request.ends_with(&body), "{request}");
    }
}

#[tokio::test]
async fn a_health_step_fails_where_the_workers_admin_api_refuses_its_word() {
    let cell = health_cell("", false);
    let mut bed = bed();
    let refusing = writing(|_| {
        "HTTP/1.1 400 Bad Request\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into()
    });
    with_admin(&mut bed, "busy", &refusing, "http:7002");
    on_port(&mut bed, "busy", 7002, &cell.workers[1]);
    let refused = run_some(&cell, 0..1, &mut bed).await.unwrap_err();
    let named = format!("step 1 of the script: POST {refusing}/admin/serving/7002: HTTP 400");
    assert!(format!("{refused:#}").starts_with(&named), "{refused:#}");
}

/// A metrics page of the held gauge and the count of requests ever held:
/// `gauge` and `held` by the read's number, from 0.
pub(super) fn held_and_gauge(gauge: u32, held: u32) -> String {
    let body = format!(
        "smg_policy_admission_held{{admission=\"gate\"}} {gauge}\n\
         smg_policy_admission_requests_total{{admission=\"gate\",band=\"0\",result=\"held\"}} {held}\n"
    );
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn a_held_send_waits_for_the_count_of_requests_ever_held_to_pass_its_own() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };
    let reads = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&reads);
    let arrived = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&arrived);
    let page = move |read: usize| {
        counted.fetch_max(read + 1, Ordering::SeqCst);
        if read < 4 || !seen.load(Ordering::SeqCst) {
            held_and_gauge(1, 8)
        } else {
            held_and_gauge(1, 9)
        }
    };
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", writing(page));
    // The gateway holds the request: it never answers.
    *gateway_of(&mut bed) = writing(move |_| {
        arrived.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_secs(30));
        String::new()
    });
    let cell = crate::cell::parse(
        "
shows: A cell.
workers: [{ name: only }]
script:
  - send: { as: queued, open: true, held: true }
  - until: { metric: { name: smg_policy_admission_held, labels: { admission: gate }, is: 1 } }
expect:
  - metric: { name: smg_policy_admission_requests_total, is: 9 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    run(&cell, &mut bed, &client).await.unwrap();
    // The baseline, four reads short of the rise, a fresh read for the gauge, and the script's end.
    assert!(
        reads.load(Ordering::SeqCst) >= 7,
        "{} reads",
        reads.load(Ordering::SeqCst)
    );
}

#[tokio::test]
async fn failing_receipt_collection_queries_each_worker_once() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let mut bed = bed_of(&[
        ("a", "http://127.0.0.1:7001"),
        ("b", "http://127.0.0.1:7002"),
    ]);
    let hits_a = Arc::new(AtomicUsize::new(0));
    let hits_b = Arc::new(AtomicUsize::new(0));
    let count_a = Arc::clone(&hits_a);
    let count_b = Arc::clone(&hits_b);
    let admin_a = writing(move |read| {
        count_a.fetch_add(1, Ordering::SeqCst);
        let body = if read == 0 {
            json!({ "workers": [{ "worker": "http:7001", "requests": 1 }] })
        } else {
            json!({
                "records": [{
                    "seq": 1, "arrived_unix_ns": 100, "worker": "http:7001",
                    "role": null, "request_id": "", "x_request_id": "e2e-1-one"
                }],
                "next": 1
            })
        }
        .to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let admin_b = writing(move |read| {
        count_b.fetch_add(1, Ordering::SeqCst);
        if read == 0 {
            let body = json!({ "workers": [{ "worker": "http:7002", "requests": 0 }] }).to_string();
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        } else {
            "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                .to_string()
        }
    });
    with_admin(&mut bed, "a", &admin_a, "http:7001");
    with_admin(&mut bed, "b", &admin_b, "http:7002");
    *gateway_of(&mut bed) = serving(|_| json!({ "ok": true }));
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|_| "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into())
    );
    let cell = crate::cell::parse(
        "
shows: Receipt failure does not re-query workers.
workers: [{ name: a }, { name: b }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let (seen, ran) = run_to_end(&cell, &mut bed, &client).await;
    assert!(ran.is_err());
    assert_eq!(seen.receipts.workers_of("e2e-1-one"), ["a"]);
    // One call each for `/admin/ops/all` in `finish_seen`, and one call each for `/admin/received`.
    assert_eq!(hits_a.load(Ordering::SeqCst), 2);
    assert_eq!(hits_b.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn generated_id_skips_later_sends_explicit_x_request_id() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = idle_admin("http:7001", 2);
    with_admin(&mut bed, "a", &admin, "http:7001");
    *gateway_of(&mut bed) = serving(|_| json!({ "ok": true }));
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|_| "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into())
    );
    let cell = crate::cell::parse(
        "
shows: Later send explicitly uses the first generated id name.
workers: [{ name: a }]
script:
  - send: { as: first }
  - send: { as: second, headers: { x-request-id: e2e-1-first } }
expect:
  - answers: { of: first, status: 200 }
  - answers: { of: second, status: 200 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let (seen, ran) = run_to_end(&cell, &mut bed, &client).await;
    ran.unwrap();
    let first_id = &seen.answers["first"][0].id;
    let second_id = &seen.answers["second"][0].id;
    assert_eq!(second_id, "e2e-1-first");
    assert_ne!(first_id, second_id);
}

#[tokio::test]
async fn step_error_attaches_receipt_collection_failure_as_context() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let failing_admin = writing(|_| {
        "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            .to_string()
    });
    with_admin(&mut bed, "a", &failing_admin, "http:7001");
    *gateway_of(&mut bed) = serving(|_| json!({ "ok": true }));
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|_| "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into())
    );
    let cell = crate::cell::parse(
        "
shows: Script error preserves receipt collection error.
workers: [{ name: a }]
script:
  - until: { metric: { name: smg_policy_admission_held, is: 99 }, within_ms: 50 }
expect:
  - received: { a: 0 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let (_, ran) = run_to_end(&cell, &mut bed, &client).await;
    let err = format!("{:#}", ran.unwrap_err());
    assert!(err.contains("step 1"), "{err}");
    assert!(
        err.contains("receipts") && err.contains("500"),
        "missing receipt collection error: {err}"
    );
}

#[test]
fn seen_serializes_marks_and_open_ended_in_milliseconds() {
    let empty = serde_json::to_value(Seen::default()).unwrap();
    assert!(empty.get("marks_ms").is_none(), "{empty}");
    assert!(empty.get("open_ended_ms").is_none(), "{empty}");

    let seen = Seen {
        marks: BTreeMap::from([("start".to_string(), Duration::from_millis(250))]),
        open_ended: BTreeMap::from([
            (
                "ahead".to_string(),
                vec![Some(Duration::from_millis(6000)), None],
            ),
            ("held".to_string(), vec![None]),
        ]),
        ..Seen::default()
    };
    let serialized = serde_json::to_value(&seen).unwrap();
    assert_eq!(serialized["marks_ms"], json!({ "start": 250 }));
    assert_eq!(
        serialized["open_ended_ms"],
        json!({ "ahead": [6000, null], "held": [null] })
    );
}

async fn run_some(cell: &Cell, steps: std::ops::Range<usize>, bed: &mut Bed) -> Result<()> {
    let cell = Cell {
        script: cell.script[steps].to_vec(),
        ..cell.clone()
    };
    let client = http::client().unwrap();
    let (mut open, mut own, mut seen) = (JoinSet::new(), BTreeMap::new(), Seen::default());
    let open_ended: OpenEnded = Arc::default();
    let open_echoed: OpenEchoed = Arc::default();
    let open_listed: OpenListed = Arc::default();
    let started = Instant::now();
    run_steps(
        &cell,
        bed,
        &client,
        started,
        &mut open,
        &open_ended,
        &open_echoed,
        &open_listed,
        &mut own,
        &mut seen,
    )
    .await
}

#[tokio::test]
async fn the_steps_of_the_controllers_name_reach_the_controllers_process() {
    let root = tempfile::tempdir().unwrap();
    let ready = "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}";
    let readiness = writing(move |_| ready.to_string());
    let mut bed = bed();
    with_standing_controller(&mut bed, root.path(), &readiness).await;
    let cell = crate::cell::parse(
        "
shows: A cell.
controller: { replicas: [lead] }
workers: [{ name: idle }, { name: busy }]
script:
  - pause: lead
  - resume: lead
  - kill: lead
  - restart: lead
  - pause: lead
  - restart: lead
  - send: { as: one }
expect: [{ answers: { of: one, status: 200 } }]
",
    )
    .unwrap();
    let pid_file = root.path().join("lead.pid");
    let pid = || std::fs::read_to_string(&pid_file).ok();
    let first = pid().unwrap();
    run_some(&cell, 0..2, &mut bed).await.unwrap();
    assert_eq!(pid(), Some(first.clone()));
    run_some(&cell, 2..3, &mut bed).await.unwrap();
    assert_eq!(pid(), None);
    run_some(&cell, 3..4, &mut bed).await.unwrap();
    let second = pid().unwrap();
    assert_ne!(second, first);
    run_some(&cell, 4..6, &mut bed).await.unwrap();
    assert!(pid().is_some_and(|third| third != second));
    bed.stop().await;
}

fn http_page(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn marks_scrape_metrics_for_since_until_and_rose_expectations() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &idle_admin("http:7001", 0), "http:7001");
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|read| match read {
            0 => http_page("smg_count{result=\"passed\"} 1\n"),
            1 => http_page("smg_count{result=\"passed\"} 3\nsmg_created 2\nsmg_gone 4\n"),
            _ => http_page("smg_count{result=\"passed\"} 6\nsmg_created 5\n"),
        })
    );
    let cell = crate::cell::parse(
        "
shows: Marks capture metric scrapes for delta checks.
workers: [{ name: a }]
script:
  - mark: m1
  - mark: m2
expect:
  - metric: { name: smg_count, labels: { result: passed }, since: m1, until: m2, rose: 2, is: 3 }
  - metric: { name: smg_count, labels: { result: passed }, since: m2, rose: { min: 2, max: 4 } }
  - metric: { name: smg_count, labels: { result: passed }, until: m1, is: 1 }
  - metric: { name: smg_created, since: m1, until: m2, rose: 2 }
  - metric: { name: smg_count, labels: { result: refused }, since: m1, rose: 0 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let seen = run(&cell, &mut bed, &client).await.unwrap();
    assert_eq!(
        crate::expect::check(&cell, &seen, &str::to_string),
        Vec::<String>::new()
    );

    let broken = crate::cell::parse(
        "
shows: Broken deltas fail.
workers: [{ name: a }]
script:
  - mark: m1
  - mark: m2
expect:
  - metric: { name: smg_count, labels: { result: refused }, since: m1, rose: 1 }
  - metric: { name: smg_count, labels: { result: passed }, since: m1, until: m2, rose: 0 }
  - metric: { name: smg_gone, since: m2, rose: 0 }
  - metric: { name: smg_typo, since: m1, rose: 0 }
",
    )
    .unwrap();
    assert_eq!(
        crate::expect::check(&broken, &seen, &str::to_string),
        [
            "smg_count{result=\"refused\"} rose by 0 since `m1`, where the cell expects 1",
            "smg_count{result=\"passed\"} rose by 2 from `m1` to `m2`, where the cell expects 0",
            "the metrics page has no sample of smg_gone{}",
            "the metrics page has no sample of smg_typo{}",
        ]
    );
}

#[tokio::test]
async fn mark_skips_controller_metrics_while_controller_is_paused() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let root = tempfile::tempdir().unwrap();
    let ctl_hits = Arc::new(AtomicUsize::new(0));
    let seen_hits = Arc::clone(&ctl_hits);
    let ctl_server = writing(move |_| {
        seen_hits.fetch_add(1, Ordering::SeqCst);
        http_page("smg_ctl 1\n")
    });
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &idle_admin("http:7001", 0), "http:7001");
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|read| http_page(&format!("smg_gw {}\n", read + 1)))
    );
    with_standing_controller(&mut bed, root.path(), &ctl_server).await;

    let cell = crate::cell::parse(
        "
shows: A mark while the controller is paused scrapes gateways alone.
controller: { replicas: [lead] }
workers: [{ name: a }]
script:
  - pause: lead
  - mark: paused
  - resume: lead
expect:
  - metric: { name: smg_gw, since: paused, rose: 1 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let seen = run(&cell, &mut bed, &client).await.unwrap();
    assert_eq!(
        crate::expect::check(&cell, &seen, &str::to_string),
        Vec::<String>::new()
    );
    // start_controller (/readiness) + resume (/readiness) + finish_seen (/metrics) = 3.
    assert_eq!(ctl_hits.load(Ordering::SeqCst), 3);
    bed.stop().await;
}

#[tokio::test]
async fn malformed_metrics_line_at_mark_fails_instead_of_counting_as_zero() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &idle_admin("http:7001", 0), "http:7001");
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|read| match read {
            0 => http_page("jobs broken\n"),
            _ => http_page("jobs 3\n"),
        })
    );
    let cell = crate::cell::parse(
        "
shows: Corrupt baseline fails rather than reading as zero.
workers: [{ name: a }]
script:
  - mark: m1
expect:
  - metric: { name: jobs, since: m1, rose: 3 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let err = format!("{:#}", run(&cell, &mut bed, &client).await.unwrap_err());
    assert!(
        err.contains("GET http://")
            && err.contains("malformed metrics sample")
            && err.contains("jobs broken"),
        "{err}"
    );
}

#[tokio::test]
async fn timing_only_mark_does_not_scrape_metrics() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let hits = Arc::new(AtomicUsize::new(0));
    let seen_hits = Arc::clone(&hits);
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &idle_admin("http:7001", 0), "http:7001");
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(move |_| {
            seen_hits.fetch_add(1, Ordering::SeqCst);
            http_page("smg_count 1\n")
        })
    );
    let cell = crate::cell::parse(
        "
shows: A mark unused by any metric does not scrape metrics.
workers: [{ name: a }]
script:
  - mark: start
expect:
  - metric: { name: smg_count, is: 1 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let seen = run(&cell, &mut bed, &client).await.unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert!(seen.mark_metrics.is_empty());
}

#[tokio::test]
async fn marks_map_each_program_page_across_two_gateways_and_controller_kill_restart() {
    use crate::bed::tests::add_gateway;

    let root = tempfile::tempdir().unwrap();
    let ctl_server = writing(|read| http_page(&format!("smg_ctl {}\n", read + 1)));
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &idle_admin("http:7001", 0), "http:7001");
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|read| http_page(&format!("smg_gw {}\n", (read + 1) * 10)))
    );
    let g2_metrics = format!(
        "{}/metrics",
        writing(|read| http_page(&format!("smg_gw {}\n", (read + 1) * 100)))
    );
    add_gateway(&mut bed, "g2", "http://127.0.0.1:3", &g2_metrics);
    with_standing_controller(&mut bed, root.path(), &ctl_server).await;

    let cell = crate::cell::parse(
        "
shows: Marks map each gateway and controller page and track kill and restart.
controller: { replicas: [lead] }
gateways: [gateway, g2]
workers: [{ name: a }]
script:
  - mark: m
  - kill: lead
  - mark: k
  - restart: lead
  - mark: after
expect:
  - metric: { of: each, name: smg_gw, until: m, min: 10, max: 100 }
  - metric: { of: gateway, name: smg_gw, until: m, is: 10 }
  - metric: { of: g2, name: smg_gw, until: m, is: 100 }
  - metric: { of: lead, name: smg_ctl, until: m, min: 1 }
  - metric: { of: each, name: smg_gw, until: k, min: 20, max: 200 }
  - metric: { of: lead, name: smg_ctl, since: after, rose: 1 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let seen = run(&cell, &mut bed, &client).await.unwrap();
    assert_eq!(
        metrics::sum(
            &seen.mark_metrics["m"]["gateway"],
            "smg_gw",
            &BTreeMap::new()
        ),
        Some(10.0)
    );
    assert_eq!(
        metrics::sum(&seen.mark_metrics["m"]["g2"], "smg_gw", &BTreeMap::new()),
        Some(100.0)
    );
    assert!(metrics::sum(&seen.mark_metrics["m"]["lead"], "smg_ctl", &BTreeMap::new()).is_some());
    assert!(seen.mark_metrics["k"].contains_key("gateway"));
    assert!(seen.mark_metrics["k"].contains_key("g2"));
    assert!(!seen.mark_metrics["k"].contains_key("lead"));
    assert!(seen.mark_metrics["after"].contains_key("lead"));
    assert_eq!(
        crate::expect::check(&cell, &seen, &str::to_string),
        Vec::<String>::new()
    );
    bed.stop().await;
}

#[tokio::test]
async fn open_send_echoed_id_after_until_counted_is_rebound_before_final_receipt_ingest() {
    use std::io::{Read, Write};

    let mut bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let grpc_worker: crate::cell::Worker = serde_yaml::from_str("{ name: a, wire: grpc }").unwrap();
    on_port(&mut bed, "a", 7001, &grpc_worker);
    let admin = serving(|read| {
        if read == 0 {
            json!({
                "workers": [{ "worker": "grpc:7001", "requests": 0 }],
                "records": [],
                "next": 0
            })
        } else {
            json!({
                "workers": [{ "worker": "grpc:7001", "requests": 1 }],
                "records": [{
                    "seq": 1,
                    "arrived_unix_ns": 1,
                    "request_id": "gw-slow-504-00000000-0000-0000-0000-000000000001",
                    "x_request_id": Value::Null,
                }],
                "next": 1
            })
        }
    });
    with_admin(&mut bed, "a", &admin, "grpc:7001");
    *metrics_of(&mut bed) = format!("{}/metrics", writing(|_| http_page("")));

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let (mut slow, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let _ = slow.read(&mut buf);
        let (mut refused, _) = listener.accept().unwrap();
        let _ = refused.read(&mut buf);
        let body_504 = r#"{"error":{"code":"call_upstream_timeout"}}"#;
        let reply_504 = format!(
            "HTTP/1.1 504 Gateway Timeout\r\ncontent-type: application/json\r\n\
             x-request-id: gw-slow-504\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body_504}",
            body_504.len()
        );
        let _ = slow.write_all(reply_504.as_bytes());
        let body_429 = r#"{"error":{"code":"policy_hold_full"}}"#;
        let reply_429 = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\n\
             x-request-id: gw-refused\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body_429}",
            body_429.len()
        );
        let _ = refused.write_all(reply_429.as_bytes());
    });
    *gateway_of(&mut bed) = gw_addr;

    let cell = crate::cell::parse(
        "
shows: Late 504 echoed ID is rebound before final receipt ingest.
gateway:
  args: [--request-id-headers, x-alt]
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: slow, open: true, ends: [{ status: 504 }] }
  - send: { as: refused }
expect:
  - answers: { of: refused, status: 429, attempts: 0 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let seen = run(&cell, &mut bed, &client).await.unwrap();
    assert_eq!(
        crate::expect::check(&cell, &seen, &str::to_string),
        Vec::<String>::new()
    );
    assert_eq!(seen.receipts.correlation_of("slow", 0).unwrap().len(), 1);
}

#[tokio::test]
async fn late_echoed_id_collision_on_non_held_listed_open_sends_fails_run() {
    use std::io::{Read, Write};

    let mut bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let grpc_worker: crate::cell::Worker = serde_yaml::from_str("{ name: a, wire: grpc }").unwrap();
    on_port(&mut bed, "a", 7001, &grpc_worker);
    let admin = serving(|read| {
        let count = match read {
            0 => 0,
            1 | 2 => 1,
            _ => 2,
        };
        json!({
            "workers": [{ "worker": "grpc:7001", "requests": count }],
            "records": [
                {
                    "seq": 1,
                    "arrived_unix_ns": 1,
                    "request_id": "shared-00000000-0000-0000-0000-000000000001",
                    "x_request_id": Value::Null,
                },
                {
                    "seq": 2,
                    "arrived_unix_ns": 2,
                    "request_id": "shared-00000000-0000-0000-0000-000000000002",
                    "x_request_id": Value::Null,
                },
            ],
            "next": 2
        })
    });
    with_admin(&mut bed, "a", &admin, "grpc:7001");
    *metrics_of(&mut bed) = format!("{}/metrics", writing(|_| http_page("")));

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let (mut first, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let _ = first.read(&mut buf);
        let (mut second, _) = listener.accept().unwrap();
        let _ = second.read(&mut buf);
        let (mut probe, _) = listener.accept().unwrap();
        let _ = probe.read(&mut buf);
        let body_504 = r#"{"error":{"code":"call_upstream_timeout"}}"#;
        let reply_504 = format!(
            "HTTP/1.1 504 Gateway Timeout\r\ncontent-type: application/json\r\n\
             x-request-id: shared\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body_504}",
            body_504.len()
        );
        let _ = first.write_all(reply_504.as_bytes());
        let _ = second.write_all(reply_504.as_bytes());
        let body_429 = r#"{"error":{"code":"policy_hold_full"}}"#;
        let reply_429 = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\n\
             x-request-id: gw-probe\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body_429}",
            body_429.len()
        );
        let _ = probe.write_all(reply_429.as_bytes());
    });
    *gateway_of(&mut bed) = gw_addr;

    let cell = crate::cell::parse(
        "
shows: Late echoed ID collision on listed non-held sends fails correlation.
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: s1, open: true, headers: { x-request-id: orig-1 }, ends: [{ status: 504 }] }
  - send: { as: s2, open: true, headers: { x-request-id: orig-2 }, ends: [{ status: 504 }] }
  - send: { as: probe }
expect:
  - answers: { of: probe, status: 429, attempts: 0 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let err = format!("{:#}", run(&cell, &mut bed, &client).await.unwrap_err());
    assert!(
        err.contains("cannot match ended open request")
            && err.contains("effective request id `shared` is shared by 2 requests"),
        "{err}"
    );
}
