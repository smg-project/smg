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
    taking_n(1)
}

fn taking_n(count: usize) -> (String, mpsc::Receiver<String>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (send, taken) = mpsc::channel();
    std::thread::spawn(move || {
        for _ in 0..count {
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
        }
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

#[tokio::test]
async fn a_reports_step_posts_load_mute_and_load_fail_to_the_workers_admin_api() {
    for (muted, status) in [(true, 503), (false, 0)] {
        let text = format!(
            "shows: A cell.\nworkers: [{{ name: idle, wire: grpc }}, {{ name: busy, wire: grpc }}]\n\
             script: [{{ reports: {{ worker: busy, muted: {muted} }} }}, {{ send: {{ as: s }} }}]\n\
             expect: [{{ answers: {{ of: s, status: 200 }} }}]"
        );
        let cell = crate::cell::parse(&text).unwrap();
        let mut bed = bed_of(&[
            ("idle", "grpc://127.0.0.1:7001"),
            ("busy", "grpc://127.0.0.1:7002"),
        ]);
        let (admin, taken) = taking_n(2);
        with_admin(&mut bed, "busy", &admin, "grpc:7002");
        on_port(&mut bed, "busy", 7002, &cell.workers[1]);
        run_some(&cell, 0..1, &mut bed).await.unwrap();
        let first = taken.recv().unwrap();
        let second = taken.recv().unwrap();
        assert!(
            first.starts_with(&format!(
                "POST /admin/fault/grpc:7002/load-mute?on={muted} HTTP/1.1\r\n"
            )),
            "{first}"
        );
        assert!(
            second.starts_with(&format!(
                "POST /admin/fault/grpc:7002/load-fail?status={status} HTTP/1.1\r\n"
            )),
            "{second}"
        );
    }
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
    let (mut open, mut gw_open) = (JoinSet::new(), GatewayOpen::new());
    let (mut own, mut seen) = (BTreeMap::new(), Seen::default());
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
        &mut gw_open,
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

#[tokio::test]
async fn the_steps_of_a_gateways_name_kill_restart_and_replace_its_process() {
    use crate::bed::tests::{setup_gateway_restart_bed, with_controller, with_standing_gateway};

    let root = tempfile::tempdir().unwrap();
    let worker_url = "http://127.0.0.1:7001";
    let ok_workers = json!({ "workers": [{ "url": worker_url, "is_healthy": true }] }).to_string();
    let ok_resp = format!(
        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{ok_workers}",
        ok_workers.len()
    );
    let r1 = ok_resp.clone();
    let gw_one = writing(move |_| r1.clone());
    let gw_two = writing(move |_| ok_resp.clone());
    let gw_metrics = writing(|_| {
        let body = "smg_policy_spec_generation 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let metrics_port: u16 = gw_metrics.rsplit(':').next().unwrap().parse().unwrap();

    let cell = crate::cell::parse(
        "shows: A cell.\n\
         controller: { replicas: [lead] }\n\
         workers: [{ name: idle }]\n\
         script:\n\
           - kill: gateway\n\
           - restart: gateway\n\
           - restart: gateway\n\
           - replace: gateway\n\
           - send: { as: one }\n\
         expect: [{ answers: { of: one, status: 200 } }]\n",
    )
    .unwrap();
    let mut bed = bed_of(&[("idle", worker_url)]);
    with_controller(
        &mut bed,
        "lead",
        "127.0.0.1:7200",
        "http://127.0.0.1:7203/metrics",
    );
    with_standing_gateway(&mut bed, root.path()).await;
    setup_gateway_restart_bed(
        &mut bed,
        root.path(),
        cell.clone(),
        &gw_one,
        &gw_two,
        metrics_port,
    );

    let pid_file = root.path().join("gateway.pid");
    let pid = || std::fs::read_to_string(&pid_file).ok();
    let first = pid().unwrap();

    run_some(&cell, 0..1, &mut bed).await.unwrap();
    assert_eq!(pid(), None);

    // Restart after kill keeps the same URL and starts a new process.
    run_some(&cell, 1..2, &mut bed).await.unwrap();
    let second = pid().unwrap();
    assert_ne!(second, first);
    assert_eq!(bed.gateway(Some("gateway")).unwrap(), gw_one);

    // Restart while running ends the running process and keeps the same URL.
    run_some(&cell, 2..3, &mut bed).await.unwrap();
    let third = pid().unwrap();
    assert_ne!(third, second);
    assert_eq!(bed.gateway(Some("gateway")).unwrap(), gw_one);

    // Replace while running moves the gateway to the new preset port/URL.
    run_some(&cell, 3..4, &mut bed).await.unwrap();
    let fourth = pid().unwrap();
    assert_ne!(fourth, third);
    assert_eq!(bed.gateway(Some("gateway")).unwrap(), gw_two);
    bed.stop().await;
}

fn spawn_gw_open(
    gw: &str,
    send: &str,
    open: &mut JoinSet<Result<()>>,
    gw_open: &mut GatewayOpen,
    work: impl Future<Output = Result<()>> + Send + 'static,
) {
    let entry = gw_open
        .entry(gw.to_string())
        .or_insert_with(|| GatewayOpenState {
            killing: Arc::new(AtomicBool::new(false)),
            reaped: watch::channel(false).0,
            sends: Vec::new(),
        });
    entry.sends.push(send.to_string());
    let killing = Arc::clone(&entry.killing);
    let reaped = entry.reaped.subscribe();
    open.spawn(async move {
        send::until_killed(work, killing, reaped).await?;
        Ok(())
    });
}

#[tokio::test]
async fn gateway_kill_discards_its_open_requests_and_keeps_prior_and_other_failures() {
    use tokio::sync::{oneshot, Notify};

    use crate::bed::tests::{set_before_reap, with_standing_gateway};

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let ok_page = writing(|_| {
        let body = "smg_policy_spec_generation 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let open_ended: OpenEnded = Arc::default();
    let open_echoed: OpenEchoed = Arc::default();

    // 1. Live open task stays connected while paused inside reap_program, then is discarded.
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{ok_page}/metrics");
    with_standing_gateway(&mut bed, root.path()).await;
    let reap_entered = Arc::new(Notify::new());
    set_before_reap(&mut bed, Arc::clone(&reap_entered));
    let mut open = JoinSet::new();
    let mut gw_open = GatewayOpen::new();
    let (dropped_tx, mut dropped_rx) = oneshot::channel::<()>();
    spawn_gw_open("gateway", "g1", &mut open, &mut gw_open, async move {
        let _guard = dropped_tx;
        std::future::pending::<Result<()>>().await
    });
    let mut seen = Seen::default();
    let started = Instant::now();
    tokio::select! {
        res = gateway_step(("gateway", 0, None), &mut bed, &client, started, &mut open, (&mut gw_open, &open_ended, &open_echoed, &mut seen)) => {
            panic!("gateway_step finished before reap pause: {res:?}");
        }
        () = reap_entered.notified() => {
            assert!(
                matches!(dropped_rx.try_recv(), Err(oneshot::error::TryRecvError::Empty)),
                "open task was dropped before SIGKILL/reap completed"
            );
        }
    }
    bed.stop().await;

    // 2. Completing kill discards gateway's open task while other gateway's failure still surfaces.
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{ok_page}/metrics");
    with_standing_gateway(&mut bed, root.path()).await;
    let mut open = JoinSet::new();
    let mut gw_open = GatewayOpen::new();
    let (dropped_tx, dropped_rx) = oneshot::channel::<()>();
    spawn_gw_open("gateway", "g1", &mut open, &mut gw_open, async move {
        let _guard = dropped_tx;
        std::future::pending::<Result<()>>().await
    });

    let (fail_tx, fail_rx) = oneshot::channel::<()>();
    spawn_gw_open("g2", "other", &mut open, &mut gw_open, async move {
        let _ = fail_rx.await;
        Err(anyhow!("`other`: open request 1 ended with status 500"))
    });

    let mut seen = Seen::default();
    gateway_step(
        ("gateway", 0, None),
        &mut bed,
        &client,
        Instant::now(),
        &mut open,
        (&mut gw_open, &open_ended, &OpenEchoed::default(), &mut seen),
    )
    .await
    .unwrap();
    assert!(dropped_rx.await.is_err());

    let _ = fail_tx.send(());
    let err = open::end_open(&mut open).await.unwrap_err();
    assert!(format!("{err:#}").contains("`other`: open request 1 ended with status 500"));
    bed.stop().await;

    // 3. Dropping gw_open without signalling must not discard open request failures.
    let mut open = JoinSet::new();
    let mut gw_open = GatewayOpen::new();
    let (tx, rx) = oneshot::channel::<()>();
    spawn_gw_open("gateway", "kept", &mut open, &mut gw_open, async move {
        let _ = rx.await;
        Err(anyhow!("`kept`: open request 1 ended with status 502"))
    });
    gw_open.clear();
    let _ = tx.send(());
    let err = open::end_open(&mut open).await.unwrap_err();
    assert!(format!("{err:#}").contains("status 502"));

    // 4. A non-cut error (status 500) arriving even after killing is true must never be suppressed.
    let killing = Arc::new(AtomicBool::new(true));
    let (_reaped_tx, reaped_rx) = watch::channel(false);
    let err = send::until_killed(
        async { Err::<(), _>(anyhow!("`late-err`: open request 1 ended with status 500")) },
        killing,
        reaped_rx,
    )
    .await
    .expect_err("non-cut HTTP status error must never be suppressed after killing is set");
    assert!(format!("{err:#}").contains("status 500"), "{err:#}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gateway_kill_catches_open_failure_that_finished_just_before_kill() {
    use tokio::sync::oneshot;

    use crate::bed::tests::with_standing_gateway;

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let ok_page = writing(|_| {
        let body = "smg_policy_spec_generation 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let open_ended: OpenEnded = Arc::default();

    for round in 0..50 {
        let mut bed = bed_of(&[]);
        *metrics_of(&mut bed) = format!("{ok_page}/metrics");
        with_standing_gateway(&mut bed, root.path()).await;
        let mut open = JoinSet::new();
        let mut gw_open = GatewayOpen::new();
        let (tx, rx) = oneshot::channel::<()>();
        spawn_gw_open("gateway", "race", &mut open, &mut gw_open, async move {
            let _ = rx.await;
            Err(anyhow!("`race`: open request 1 ended with status 503"))
        });
        let _ = tx.send(());
        let mut seen = Seen::default();
        let step_res = gateway_step(
            ("gateway", 0, None),
            &mut bed,
            &client,
            Instant::now(),
            &mut open,
            (&mut gw_open, &open_ended, &OpenEchoed::default(), &mut seen),
        )
        .await;
        let err = step_res
            .and(open::end_open(&mut open).await)
            .expect_err(&format!(
                "round {round}: prior failure was silently discarded"
            ));
        assert!(format!("{err:#}").contains("status 503"), "{err:#}");
        bed.stop().await;
    }
}

#[tokio::test]
async fn gateway_kill_records_interruption_time_in_open_ended() {
    use crate::{bed::tests::with_standing_gateway, expect};

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = idle_admin("http:7001", 1);
    with_admin(&mut bed, "a", &admin, "http:7001");
    let gw_server = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}".to_string()
    });
    let gw_metrics = writing(|_| {
        let body = "smg_policy_spec_generation 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    *gateway_of(&mut bed) = gw_server;
    *metrics_of(&mut bed) = format!("{gw_metrics}/metrics");
    with_standing_gateway(&mut bed, root.path()).await;

    let cell = crate::cell::parse(
        "shows: Interrupted open request records end time.\n\
         controller: { replicas: [lead] }\n\
         workers: [{ name: a }]\n\
         script:\n\
           - send: { as: gone, open: true }\n\
           - kill: gateway\n\
           - restart: gateway\n\
           - send: { as: after }\n\
         expect:\n\
           - answers: { of: after, status: 200, ended_before: gone }\n",
    )
    .unwrap();
    let started = Instant::now();
    let mut open = JoinSet::new();
    let mut gw_open = GatewayOpen::new();
    let open_ended: OpenEnded = Arc::new(Mutex::new(BTreeMap::from([(
        "gone".to_string(),
        vec![None],
    )])));
    spawn_gw_open(
        "gateway",
        "gone",
        &mut open,
        &mut gw_open,
        std::future::pending::<Result<()>>(),
    );
    sleep(Duration::from_millis(5)).await;
    let mut seen = Seen::default();
    gateway_step(
        ("gateway", 1, None),
        &mut bed,
        &client,
        started,
        &mut open,
        (&mut gw_open, &open_ended, &OpenEchoed::default(), &mut seen),
    )
    .await
    .unwrap();
    let _ = open::end_open(&mut open).await;
    seen.open_ended = std::mem::take(&mut *open_ended.lock().unwrap());
    let killed_at = seen.open_ended["gone"][0];
    assert!(
        killed_at.is_some(),
        "killed request stayed None in open_ended"
    );
    seen.answers.insert(
        "after".to_string(),
        vec![Answer {
            status: 200,
            ended_at: killed_at.unwrap() + Duration::from_millis(50),
            ..Answer::default()
        }],
    );
    let findings = expect::check(&cell, &seen, &|t| t.to_string());
    assert!(
        findings
            .iter()
            .any(|f| f.contains("did not end before `gone`")),
        "{findings:?}"
    );
    bed.stop().await;
}

#[tokio::test]
async fn gateway_kill_catches_stream_cut_during_pre_kill_scrape() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
        thread,
    };

    use tokio::sync::oneshot;

    use crate::bed::tests::with_standing_gateway;

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let (scrape_entered_tx, scrape_entered_rx) = mpsc::channel::<()>();
    let (scrape_go_tx, scrape_go_rx) = mpsc::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let metrics_addr = format!("http://{}/metrics", listener.local_addr().unwrap());
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0_u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = scrape_entered_tx.send(());
            let _ = scrape_go_rx.recv();
            let body = "smg_policy_spec_generation 1\n";
            let reply = format!(
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(reply.as_bytes());
        }
    });

    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = metrics_addr;
    with_standing_gateway(&mut bed, root.path()).await;

    let mut open = JoinSet::new();
    let mut gw_open = GatewayOpen::new();
    let open_ended: OpenEnded = Arc::default();
    let (cut_tx, cut_rx) = oneshot::channel::<()>();
    spawn_gw_open("gateway", "gone", &mut open, &mut gw_open, async move {
        let _ = cut_rx.await;
        Err(anyhow!("`gone`: open request 1 ended with its answer cut"))
    });

    thread::spawn(move || {
        let _ = scrape_entered_rx.recv();
        let _ = cut_tx.send(());
        thread::sleep(Duration::from_millis(20));
        let _ = scrape_go_tx.send(());
    });

    let mut seen = Seen::default();
    let step_res = gateway_step(
        ("gateway", 0, None),
        &mut bed,
        &client,
        Instant::now(),
        &mut open,
        (&mut gw_open, &open_ended, &OpenEchoed::default(), &mut seen),
    )
    .await;
    let err = step_res
        .and(open::end_open(&mut open).await)
        .expect_err("stream cut during pre-kill metrics scrape was silently discarded");
    assert!(format!("{err:#}").contains("its answer cut"), "{err:#}");
    bed.stop().await;
}

#[tokio::test]
async fn gateway_kill_rejects_empty_or_malformed_pre_kill_metrics_page() {
    use crate::bed::tests::with_standing_gateway;

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let malformed = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 14\r\nconnection: close\r\n\r\nnot prometheus"
            .to_string()
    });
    let empty_page = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{malformed}/metrics");
    with_standing_gateway(&mut bed, root.path()).await;

    let mut open = JoinSet::new();
    let mut gw_open = GatewayOpen::new();
    let open_ended: OpenEnded = Arc::default();
    let mut seen = Seen::default();
    let err = gateway_step(
        ("gateway", 0, None),
        &mut bed,
        &client,
        Instant::now(),
        &mut open,
        (&mut gw_open, &open_ended, &OpenEchoed::default(), &mut seen),
    )
    .await
    .expect_err("malformed pre-kill metrics response must be rejected");
    assert!(
        format!("{err:#}").contains("malformed metrics sample"),
        "{err:#}"
    );
    assert_eq!(bed.gateway_alive("gateway"), Some(true));

    *metrics_of(&mut bed) = format!("{empty_page}/metrics");
    let err = gateway_step(
        ("gateway", 0, None),
        &mut bed,
        &client,
        Instant::now(),
        &mut open,
        (&mut gw_open, &open_ended, &OpenEchoed::default(), &mut seen),
    )
    .await
    .expect_err("empty pre-kill metrics response must be rejected");
    assert!(
        format!("{err:#}").contains("smg_policy_spec_generation"),
        "{err:#}"
    );
    assert_eq!(bed.gateway_alive("gateway"), Some(true));
    bed.stop().await;
}

#[tokio::test]
async fn gateway_kill_rejects_gateway_that_already_exited() {
    use std::{fs, os::unix::fs::PermissionsExt, sync::atomic::Ordering};

    use crate::bed::tests::{set_gateway_program, with_controller};

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let exit_flag = root.path().join("exit-now");
    let program = root.path().join("crashing-gateway");
    fs::write(
        &program,
        format!(
            "#!/bin/sh\nwhile [ ! -e '{}' ]; do sleep 0.01; done\nexit 1\n",
            exit_flag.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();

    let flag = exit_flag.clone();
    let gw_metrics = writing(move |_| {
        let _ = fs::write(&flag, b"1");
        let body = "smg_policy_spec_generation 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });

    let mut bed = bed_of(&[]);
    with_controller(
        &mut bed,
        "lead",
        "127.0.0.1:7200",
        "http://127.0.0.1:7203/metrics",
    );
    *metrics_of(&mut bed) = format!("{gw_metrics}/metrics");
    set_gateway_program(&mut bed, root.path(), &program).await;
    let _ = http::get_text(&client, bed.metrics_page(Some("gateway")).unwrap()).await;
    sleep(Duration::from_millis(80)).await;

    let killing = AtomicBool::new(false);
    let err = bed
        .kill_gateway_flag("gateway", Some(&killing))
        .await
        .expect_err("kill_gateway must reject an already-exited gateway");
    assert!(
        format!("{err:#}").contains("exited unexpectedly before kill"),
        "{err:#}"
    );
    assert!(!killing.load(Ordering::Acquire));
    bed.stop().await;
}

#[tokio::test]
async fn gateway_kill_does_not_suppress_cut_before_kill_starts() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
        thread,
    };

    use crate::bed::tests::with_standing_gateway;

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let (cut_tx, cut_rx) = mpsc::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0_u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\nconnection: close\r\n\r\n{");
            let _ = stream.flush();
            let _ = cut_rx.recv();
            // Drop socket mid-body before SIGKILL starts -> reqwest returns IncompleteMessage -> `its answer cut`.
        }
    });
    let ok_page = writing(|_| {
        let body = "smg_policy_spec_generation 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let counter = Arc::new(AtomicU64::new(0));
    let c = Arc::clone(&counter);
    let counting_admin = serving(move |_| {
        let n = c.fetch_add(1, Ordering::SeqCst);
        json!({ "workers": [{ "worker": "http:7001", "requests": u64::from(n > 0) }], "records": [], "next": 0 })
    });
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &counting_admin, "http:7001");
    *gateway_of(&mut bed) = gw_addr;
    *metrics_of(&mut bed) = format!("{ok_page}/metrics");
    with_standing_gateway(&mut bed, root.path()).await;

    let send_step: crate::cell::SendStep =
        serde_yaml::from_str("{ as: first, open: true, body: { model: m, messages: [] } }")
            .unwrap();
    let mut open = JoinSet::new();
    let mut gw_open = GatewayOpen::new();
    let open_ended: OpenEnded = Arc::default();
    let (mut own, mut held, mut seen) = (BTreeMap::new(), None, Seen::default());
    let entry = gw_open
        .entry("gateway".to_string())
        .or_insert_with(|| GatewayOpenState {
            killing: Arc::new(AtomicBool::new(false)),
            reaped: watch::channel(false).0,
            sends: vec!["first".to_string()],
        });
    let mut state = send::State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: Some((Arc::clone(&entry.killing), entry.reaped.subscribe())),
    };
    send::run(&send_step, &mut bed, &client, &mut state)
        .await
        .unwrap();

    // Cut the stream while killing is still false, then run gateway_step (which sets killing=true).
    let _ = cut_tx.send(());
    sleep(Duration::from_millis(30)).await;

    let step_res = gateway_step(
        ("gateway", 0, None),
        &mut bed,
        &client,
        Instant::now(),
        &mut open,
        (&mut gw_open, &open_ended, &OpenEchoed::default(), &mut seen),
    )
    .await;
    let err = step_res
        .and(open::end_open(&mut open).await)
        .expect_err("pre-kill stream cut via send::run must never be suppressed");
    assert!(format!("{err:#}").contains("its answer cut"), "{err:#}");
    bed.stop().await;
}

#[tokio::test]
async fn delayed_open_success_does_not_overwrite_earlier_kill_timestamp() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
        thread,
    };

    use tokio::time::timeout;

    let (finish_tx, finish_rx) = mpsc::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0_u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = finish_rx.recv();
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}",
            );
            let _ = stream.flush();
        }
    });
    let counter = Arc::new(AtomicU64::new(0));
    let c = Arc::clone(&counter);
    let counting_admin = serving(move |_| {
        let n = c.fetch_add(1, Ordering::SeqCst);
        json!({ "workers": [{ "worker": "http:7001", "requests": u64::from(n > 0) }], "records": [], "next": 0 })
    });
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &counting_admin, "http:7001");
    *gateway_of(&mut bed) = gw_addr;

    let send_step: crate::cell::SendStep =
        serde_yaml::from_str("{ as: gone, open: true, body: { model: m, messages: [] } }").unwrap();
    let mut open = JoinSet::new();
    let open_ended: OpenEnded = Arc::default();
    let (mut own, mut held, mut seen) = (BTreeMap::new(), None, Seen::default());
    let killing = Arc::new(AtomicBool::new(false));
    let (reaped_tx, reaped_rx) = watch::channel(false);
    let mut state = send::State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: Some((Arc::clone(&killing), reaped_rx)),
    };
    send::run(&send_step, &mut bed, &http::client().unwrap(), &mut state)
        .await
        .unwrap();

    // Simulate gateway_step recording the earlier kill time before a buffered 200 finishes.
    let kill_at = Duration::from_millis(5);
    open_ended.lock().unwrap().get_mut("gone").unwrap()[0] = Some(kill_at);
    sleep(Duration::from_millis(30)).await;
    let _ = finish_tx.send(());
    let done = timeout(Duration::from_secs(2), open.join_next())
        .await
        .expect("open request task did not finish within 2 s");
    assert!(
        matches!(done, Some(Ok(Ok(())))),
        "expected Some(Ok(Ok(()))), got {done:?}"
    );
    drop(reaped_tx);

    assert_eq!(
        open_ended.lock().unwrap()["gone"][0],
        Some(kill_at),
        "delayed 200 completion overwrote earlier kill timestamp"
    );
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
        writing(|read| http_page(&format!(
            "smg_policy_spec_generation 1\nsmg_gw {}\n",
            read + 1
        )))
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
        writing(|read| http_page(&format!(
            "smg_policy_spec_generation 1\nsmg_gw {}\n",
            (read + 1) * 10
        )))
    );
    let g2_metrics = format!(
        "{}/metrics",
        writing(|read| http_page(&format!(
            "smg_policy_spec_generation 1\nsmg_gw {}\n",
            (read + 1) * 100
        )))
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
async fn controller_gateway_mark_rejects_empty_metrics_page() {
    let root = tempfile::tempdir().unwrap();
    let ctl_server = writing(|_| http_page("smg_ctl 1\n"));
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &idle_admin("http:7001", 0), "http:7001");
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|read| {
            match read {
            0 => http_page(""),
            _ => http_page("smg_policy_spec_generation 1\nsmg_policy_placed_without_controller_total{reason=\"late\"} 1\n"),
        }
        })
    );
    with_standing_controller(&mut bed, root.path(), &ctl_server).await;

    let cell = crate::cell::parse(
        "
shows: Empty HTTP 200 at a controller-managed gateway mark is rejected.
controller: { replicas: [lead] }
workers: [{ name: a }]
script:
  - mark: a
  - mark: b
expect:
  - metric: { name: smg_policy_placed_without_controller_total, labels: { reason: late }, since: a, until: b, rose: 1 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let err = run(&cell, &mut bed, &client)
        .await
        .expect_err("empty 200 at controller-managed gateway mark must fail");
    assert!(
        format!("{err:#}").contains("smg_policy_spec_generation"),
        "{err:#}"
    );
    bed.stop().await;
}

#[test]
fn reserve_explicit_ids_trims_http_header_ows_without_trimming_body_rid() {
    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let cell = crate::cell::parse(
        "
shows: Header OWS reservation prevents generated-ID collision without trimming body.rid.
gateway: { args: [--request-id-headers, x-correlation-id, x-request-id] }
workers: [{ name: a }]
script:
  - send: { as: first }
  - send: { as: second, open: true, headers: { x-correlation-id: \" e2e-1-first\" } }
  - send: { as: body, body: { rid: \" e2e-2-body\" } }
expect:
  - answers: { of: first, status: 200 }
  - answers: { of: body, status: 200 }
",
    )
    .unwrap();
    let mut receipts = Receipts::default();
    reserve_explicit_ids(&cell, &bed, &mut receipts);
    let first_id = receipts.issue("first", 0, None, false, None, None);
    assert_ne!(
        first_id, "e2e-1-first",
        "trimmed custom header `x-correlation-id: \" e2e-1-first\"` must be reserved"
    );
    let mut body_only = Receipts::default();
    let body_cell = crate::cell::parse(
        "
shows: body.rid is not OWS-trimmed during reservation.
workers: [{ name: a }]
script:
  - send: { as: body, body: { rid: \" e2e-1-body\" } }
expect:
  - answers: { of: body, status: 200 }
",
    )
    .unwrap();
    reserve_explicit_ids(&body_cell, &bed, &mut body_only);
    let body_id = body_only.issue("body", 0, None, false, None, Some(" e2e-1-body"));
    assert_eq!(
        body_id, "e2e-1-body",
        "body.rid must not be trimmed during explicit ID reservation"
    );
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

#[tokio::test]
async fn worker_replace_cutoff_excludes_open_send_finished_during_deregistration() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicU64, AtomicUsize, Ordering},
            mpsc,
        },
        thread,
    };

    use crate::bed::tests::with_standing_worker;

    let root = tempfile::tempdir().unwrap();
    let worker_addr = serving(|_| json!({}));
    let worker_port: u16 = worker_addr.rsplit(':').next().unwrap().parse().unwrap();
    let worker_url = format!("http://127.0.0.1:{worker_port}");
    let listener_key = format!("http:{worker_port}");
    let admin_calls = Arc::new(AtomicU64::new(0));
    let admin_calls_srv = Arc::clone(&admin_calls);
    let admin_key = listener_key.clone();
    let admin = serving(move |_| {
        let n = admin_calls_srv.fetch_add(1, Ordering::SeqCst);
        let count = u64::from(n > 0);
        let records = if count > 0 {
            json!([{
                "seq": 1,
                "arrived_unix_ns": 100,
                "request_id": "",
                "x_request_id": "dup",
            }])
        } else {
            json!([])
        };
        json!({
            "workers": [{ "worker": admin_key, "requests": count, "aborts": { "count": 0 } }],
            "records": records,
            "next": count,
        })
    });

    let open_ended: OpenEnded = Arc::default();
    let started = Instant::now();
    let post_at = Arc::new(Mutex::new(None::<Duration>));
    let (finish_open_tx, finish_open_rx) = mpsc::channel::<()>();
    let finish_open_rx = Arc::new(Mutex::new(Some(finish_open_rx)));
    let finish_open_tx = Arc::new(Mutex::new(Some(finish_open_tx)));
    let phase = Arc::new(AtomicUsize::new(0));

    let gw_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", gw_listener.local_addr().unwrap());
    let gw_url = worker_url.clone();
    let gw_ended = Arc::clone(&open_ended);
    let gw_post_at = Arc::clone(&post_at);
    thread::spawn(move || {
        let ok = |body: &str| {
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            )
        };
        for stream in gw_listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let gw_url = gw_url.clone();
            let gw_ended = Arc::clone(&gw_ended);
            let gw_post_at = Arc::clone(&gw_post_at);
            let phase = Arc::clone(&phase);
            let rx_slot = Arc::clone(&finish_open_rx);
            let tx_slot = Arc::clone(&finish_open_tx);
            thread::spawn(move || {
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]);
                let first = head.lines().next().unwrap_or("");
                if first.starts_with("POST /v1/chat/completions ") {
                    if let Some(rx) = rx_slot.lock().unwrap().take() {
                        let _ = rx.recv();
                    }
                    let _ = stream.write_all(ok("{}").as_bytes());
                    return;
                }
                let reply = if first.starts_with("DELETE /workers/wid-1 ") {
                    if let Some(tx) = tx_slot.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let wait_end = Instant::now() + Duration::from_secs(2);
                    while Instant::now() < wait_end {
                        let done = gw_ended
                            .lock()
                            .unwrap()
                            .get("before")
                            .and_then(|slots| slots.first())
                            .copied()
                            .flatten()
                            .is_some();
                        if done {
                            break;
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                    phase.store(1, Ordering::SeqCst);
                    ok("{}")
                } else if first.starts_with("POST /workers ") {
                    *gw_post_at.lock().unwrap() = Some(started.elapsed());
                    phase.store(2, Ordering::SeqCst);
                    "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                        .to_string()
                } else if first.starts_with("GET /workers ") {
                    match phase.load(Ordering::SeqCst) {
                        0 => ok(&json!({
                            "workers": [{ "id": "wid-1", "url": gw_url, "is_healthy": true }]
                        })
                        .to_string()),
                        1 => ok(&json!({ "workers": [] }).to_string()),
                        _ => ok(&json!({
                            "workers": [{ "id": "wid-2", "url": gw_url, "is_healthy": true }]
                        })
                        .to_string()),
                    }
                } else {
                    "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                        .to_string()
                };
                let _ = stream.write_all(reply.as_bytes());
            });
        }
    });

    let mut bed = bed_of(&[("a", &worker_url)]);
    *gateway_of(&mut bed) = gw_addr;
    with_standing_worker(&mut bed, root.path(), "a", worker_port, &admin).await;

    let cell = crate::cell::parse(
        "
shows: Worker replace cutoff follows deregistration and old process stop.
workers: [{ name: a }]
script:
  - send: { as: before, open: true, headers: { x-request-id: dup } }
  - replace: a
expect:
  - received: { a: 1 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let (mut open, mut gw_open) = (JoinSet::new(), GatewayOpen::new());
    let (mut own, mut seen) = (BTreeMap::new(), Seen::default());
    let open_echoed: OpenEchoed = Arc::default();
    let open_listed: OpenListed = Arc::default();
    run_steps(
        &cell,
        &mut bed,
        &client,
        started,
        &mut open,
        &mut gw_open,
        &open_ended,
        &open_echoed,
        &open_listed,
        &mut own,
        &mut seen,
    )
    .await
    .unwrap();
    open::end_open(&mut open).await.unwrap();
    bed.stop().await;

    let open_end = open_ended.lock().unwrap()["before"][0]
        .expect("open send should have recorded its completion time during deregistration");
    let (after, replace_at) = seen.replaced_at["a"];
    let registered_at = post_at
        .lock()
        .unwrap()
        .expect("replace_worker should have posted the new registration");
    assert_eq!(after, 1);
    assert!(
        open_end <= replace_at,
        "replacement cutoff ({replace_at:?}) must be at or after open send completion ({open_end:?}) during deregistration"
    );
    assert!(
        replace_at <= registered_at,
        "replacement cutoff ({replace_at:?}) must be captured before registering the new worker ({registered_at:?})"
    );
}

#[tokio::test]
async fn gateway_kill_drains_open_echoed_before_pre_kill_explain_lookup() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
        thread,
    };

    use crate::bed::tests::with_standing_gateway;

    let root = tempfile::tempdir().unwrap();
    let mut bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let grpc_worker: crate::cell::Worker = serde_yaml::from_str("{ name: a, wire: grpc }").unwrap();
    on_port(&mut bed, "a", 7001, &grpc_worker);
    let admin = serving(|read| {
        let count = u64::from(read > 0);
        json!({
            "workers": [{ "worker": "grpc:7001", "requests": count }],
            "records": [],
            "next": 0
        })
    });
    with_admin(&mut bed, "a", &admin, "grpc:7001");
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|_| http_page("smg_policy_spec_generation 1\n"))
    );
    bed.explain_sample = true;
    with_standing_gateway(&mut bed, root.path()).await;

    let (release_504_tx, release_504_rx) = mpsc::channel::<()>();
    let release_504_rx = Arc::new(Mutex::new(Some(release_504_rx)));
    let explained_paths = Arc::new(Mutex::new(Vec::<String>::new()));
    let explained_paths_srv = Arc::clone(&explained_paths);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let rx_slot = Arc::clone(&release_504_rx);
            let paths = Arc::clone(&explained_paths_srv);
            thread::spawn(move || {
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]);
                let first = head.lines().next().unwrap_or("");
                if first.starts_with("POST /v1/chat/completions ") {
                    if let Some(rx) = rx_slot.lock().unwrap().take() {
                        let _ = rx.recv();
                    }
                    let body = r#"{"error":{"code":"call_upstream_timeout"}}"#;
                    let reply = format!(
                        "HTTP/1.1 504 Gateway Timeout\r\ncontent-type: application/json\r\n\
                         x-request-id: gw-slow-504\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes());
                } else if let Some(path) = first
                    .split_whitespace()
                    .nth(1)
                    .filter(|p| p.starts_with("/policy/explain/"))
                {
                    paths.lock().unwrap().push(path.to_string());
                    let reply = if path == "/policy/explain/gw-slow-504" {
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                         content-length: 2\r\nconnection: close\r\n\r\n{}"
                            .to_string()
                    } else {
                        let body = r#"{"error":"not kept","code":"DECISION_NOT_KEPT"}"#;
                        format!(
                            "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\n\
                             content-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    };
                    let _ = stream.write_all(reply.as_bytes());
                }
            });
        }
    });
    *gateway_of(&mut bed) = gw_addr;

    let cell = crate::cell::parse(
        "
shows: Pre-kill explain lookup drains open_echoed before querying stopped gateway.
controller: { replicas: [lead] }
gateway:
  args: [--request-id-headers, x-alt]
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: slow, open: true, ends: [{ status: 504 }] }
  - kill: gateway
  - restart: gateway
expect:
  - received: { a: 1 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let (mut open, mut gw_open) = (JoinSet::new(), GatewayOpen::new());
    let (mut own, mut seen) = (BTreeMap::new(), Seen::default());
    let open_ended: OpenEnded = Arc::default();
    let open_echoed: OpenEchoed = Arc::default();
    let open_listed: OpenListed = Arc::default();
    let started = Instant::now();

    let send_only = Cell {
        script: cell.script[0..1].to_vec(),
        ..cell.clone()
    };
    run_steps(
        &send_only,
        &mut bed,
        &client,
        started,
        &mut open,
        &mut gw_open,
        &open_ended,
        &open_echoed,
        &open_listed,
        &mut own,
        &mut seen,
    )
    .await
    .unwrap();
    assert!(seen.receipts.sent[0].echoed_id.is_none());

    release_504_tx.send(()).unwrap();
    open.join_next().await.unwrap().unwrap().unwrap();
    assert!(seen.receipts.sent[0].echoed_id.is_none());
    assert_eq!(open_echoed.lock().unwrap().len(), 1);

    let kill_only = Cell {
        script: cell.script[1..2].to_vec(),
        ..cell.clone()
    };
    run_steps(
        &kill_only,
        &mut bed,
        &client,
        started,
        &mut open,
        &mut gw_open,
        &open_ended,
        &open_echoed,
        &open_listed,
        &mut own,
        &mut seen,
    )
    .await
    .unwrap();
    bed.stop().await;

    let sent_id = seen.receipts.sent[0].id.clone();
    assert_eq!(
        explained_paths.lock().unwrap().as_slice(),
        ["/policy/explain/gw-slow-504"],
        "pre-kill explain lookup must query the late echoed ID rather than the original ID"
    );
    assert_eq!(seen.stopped_gateways.len(), 1);
    assert!(
        seen.stopped_gateways[0]
            .explained
            .locally
            .contains(&sent_id),
        "stopped gateway must keep the explain hit for the late listed open response"
    );
    assert_eq!(
        seen.stopped_gateways[0].local_hits,
        vec![(sent_id, "slow".to_string())]
    );
}

#[tokio::test]
async fn gateway_kill_timestamps_metrics_before_pre_kill_explain_lookups() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Condvar,
        },
        thread,
    };

    use crate::bed::tests::with_standing_gateway;

    let root = tempfile::tempdir().unwrap();
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = serving(|read| {
        let count = if read > 0 { 2 } else { 0 };
        json!({
            "workers": [{ "worker": "http:7001", "requests": count }],
            "records": [],
            "next": 0
        })
    });
    with_admin(&mut bed, "a", &admin, "http:7001");
    let kill_started_slot = Arc::new(Mutex::new(None::<Instant>));
    let metrics_ready_at = Arc::new(Mutex::new(None::<Duration>));
    let kill_started_metrics = Arc::clone(&kill_started_slot);
    let metrics_ready_srv = Arc::clone(&metrics_ready_at);
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(move |_| {
            if let Some(started) = *kill_started_metrics.lock().unwrap() {
                let mut slot = metrics_ready_srv.lock().unwrap();
                if slot.is_none() {
                    *slot = Some(started.elapsed());
                }
            }
            http_page("smg_policy_spec_generation 1\n")
        })
    );
    bed.explain_sample = true;
    with_standing_gateway(&mut bed, root.path()).await;

    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let next_id = Arc::new(AtomicUsize::new(0));
    let first_explain_at = Arc::new(Mutex::new(None::<Duration>));
    let explained_paths = Arc::new(Mutex::new(Vec::<String>::new()));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", listener.local_addr().unwrap());
    let gate_srv = Arc::clone(&gate);
    let next_id_srv = Arc::clone(&next_id);
    let kill_started_srv = Arc::clone(&kill_started_slot);
    let first_explain_srv = Arc::clone(&first_explain_at);
    let explained_paths_srv = Arc::clone(&explained_paths);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let gate = Arc::clone(&gate_srv);
            let next_id = Arc::clone(&next_id_srv);
            let kill_started = Arc::clone(&kill_started_srv);
            let first_explain = Arc::clone(&first_explain_srv);
            let paths = Arc::clone(&explained_paths_srv);
            thread::spawn(move || {
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]);
                let first = head.lines().next().unwrap_or("");
                if first.starts_with("POST /v1/chat/completions ") {
                    let (lock, cvar) = &*gate;
                    let mut released = lock.lock().unwrap();
                    while !*released {
                        released = cvar.wait(released).unwrap();
                    }
                    let id = next_id.fetch_add(1, Ordering::Relaxed) + 1;
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                         x-request-id: gw-open-{id}\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{{}}"
                    );
                    let _ = stream.write_all(reply.as_bytes());
                } else if let Some(path) = first
                    .split_whitespace()
                    .nth(1)
                    .filter(|p| p.starts_with("/policy/explain/"))
                {
                    if let Some(started) = *kill_started.lock().unwrap() {
                        let mut slot = first_explain.lock().unwrap();
                        if slot.is_none() {
                            *slot = Some(started.elapsed());
                        }
                    }
                    paths.lock().unwrap().push(path.to_string());
                    let body = r#"{"error":"not kept","code":"DECISION_NOT_KEPT"}"#;
                    let reply = format!(
                        "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\n\
                         content-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes());
                }
            });
        }
    });
    *gateway_of(&mut bed) = gw_addr;

    let cell = crate::cell::parse(
        "
shows: Pre-kill metrics timestamp excludes post-scrape explain lookups.
controller: { replicas: [lead] }
workers: [{ name: a }]
script:
  - send: { as: open-empty, count: 2, open: true, headers: { x-request-id: \"\" } }
  - kill: gateway
  - restart: gateway
expect:
  - received: { a: 2 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    let (mut open, mut gw_open) = (JoinSet::new(), GatewayOpen::new());
    let (mut own, mut seen) = (BTreeMap::new(), Seen::default());
    let open_ended: OpenEnded = Arc::default();
    let open_echoed: OpenEchoed = Arc::default();
    let open_listed: OpenListed = Arc::default();
    let started = Instant::now();

    let send_only = Cell {
        script: cell.script[0..1].to_vec(),
        ..cell.clone()
    };
    run_steps(
        &send_only,
        &mut bed,
        &client,
        started,
        &mut open,
        &mut gw_open,
        &open_ended,
        &open_echoed,
        &open_listed,
        &mut own,
        &mut seen,
    )
    .await
    .unwrap();
    assert_eq!(seen.receipts.sent.len(), 2);
    assert!(seen
        .receipts
        .sent
        .iter()
        .all(|s| s.id.is_empty() && s.echoed_id.is_none()));

    {
        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }
    for _ in 0..2 {
        open.join_next().await.unwrap().unwrap().unwrap();
    }
    assert_eq!(open_echoed.lock().unwrap().len(), 2);

    let kill_started = Instant::now();
    *kill_started_slot.lock().unwrap() = Some(kill_started);
    let ctx = (&mut gw_open, &open_ended, &open_echoed, &mut seen);
    gateway_step(
        ("gateway", 1, None),
        &mut bed,
        &client,
        kill_started,
        &mut open,
        ctx,
    )
    .await
    .unwrap();
    bed.stop().await;

    let mut paths = explained_paths.lock().unwrap().clone();
    paths.sort();
    assert_eq!(
        paths,
        ["/policy/explain/gw-open-1", "/policy/explain/gw-open-2"],
        "both rebound empty-ID open requests must trigger pre-kill explain lookups"
    );
    let metrics_ready = metrics_ready_at
        .lock()
        .unwrap()
        .expect("pre-kill metrics scrape must record response preparation time");
    let first_explain = first_explain_at
        .lock()
        .unwrap()
        .expect("pre-kill explain lookup must record arrival time");
    assert_eq!(seen.stopped_gateways.len(), 1);
    let scraped_at = seen.stopped_gateways[0].scraped_at;
    assert!(
        metrics_ready <= scraped_at && scraped_at <= first_explain,
        "metrics snapshot timestamp ({scraped_at:?}) must fall between metrics response \
         preparation ({metrics_ready:?}) and first explain lookup ({first_explain:?})"
    );
}
