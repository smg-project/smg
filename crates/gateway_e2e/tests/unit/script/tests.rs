use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    task::{Context, Waker},
};

use serde_json::json;
use tokio::process::Command;

use super::*;
use crate::bed::tests::{
    add_later_worker, bed_of, configure_mock_worker, gateway_of, metrics_of, serving,
    set_worker_ports, spawn_test_program, stop_test_program, stop_test_program_with,
    wait_test_program_exited, with_admin, writing,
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
        // A request's number fills a request's own text alone.
        ("key-${n}", None, "key-${n}"),
        // A name that is no worker's, and a placeholder that never closes, stay as written.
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
    // A count below the script's own is no share: it would hide requests.
    let fewer = format!("{:#}", gateways_share("busy", 5, 6).unwrap_err());
    assert_eq!(
        fewer,
        "`busy` counts 5 requests, fewer than the 6 the script sent to it itself"
    );
}

/// A server that takes one request, hands its head and body to the test,
/// and answers it with no body.
fn taking_one() -> (String, mpsc::Receiver<String>) {
    use std::io::{Read, Write};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (send, taken) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut part = [0_u8; 4096];
        // The head, then as much body as it states.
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

/// Whether a request's bytes hold its head and the body its head states.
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
    with_admin(&mut bed, "busy", &serving(|_| json!({})), "http:7002");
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
    // One request is held already and eight were ever held. The held send's
    // request is counted from the fifth read of the page on, once it has arrived.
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
    execute(&cell, &mut bed, &client).await.unwrap();
    // The baseline, four reads short of the rise, a fresh read for the
    // gauge, and the script's end.
    assert!(
        reads.load(Ordering::SeqCst) >= 7,
        "{} reads",
        reads.load(Ordering::SeqCst)
    );
}

#[tokio::test]
async fn beside_open_prioritizes_harness_failures_over_behavior_failures() {
    for behavior_first in [true, false] {
        let mut open = JoinSet::new();
        let first = if behavior_first {
            Failure::Behavior(anyhow!("gateway refused"))
        } else {
            Failure::Harness(anyhow!("direct worker failed"))
        };
        let second = if behavior_first {
            Failure::Harness(anyhow!("direct worker failed"))
        } else {
            Failure::Behavior(anyhow!("gateway refused"))
        };
        let h1 = open.spawn(async move { Err(first) });
        let h2 = open.spawn(async move { Err(second) });
        while !h1.is_finished() || !h2.is_finished() {
            tokio::task::yield_now().await;
        }
        let err = beside_open(&mut open, std::future::pending::<()>())
            .await
            .unwrap_err();
        assert!(
            matches!(err, Failure::Harness(_)),
            "beside_open (behavior_first={behavior_first}) must return Harness, got: {err:?}"
        );
    }
}

fn mock_http(answer: impl Fn(&str, usize) -> String + Send + Sync + 'static) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let answer = Arc::new(answer);
    let count = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let answer = Arc::clone(&answer);
            let n = count.fetch_add(1, Ordering::SeqCst);
            std::thread::spawn(move || {
                let mut stream = stream;
                let mut buf = [0_u8; 4096];
                let read = stream.read(&mut buf).unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..read]);
                let first_line = head.lines().next().unwrap_or("");
                let _ = stream.write_all(answer(first_line, n).as_bytes());
            });
        }
    });
    format!("http://{addr}")
}

fn ok_json(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

fn port_of(addr: &str) -> u16 {
    addr.rsplit(':').next().unwrap().parse().unwrap()
}

fn stand_in_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[tokio::test]
async fn an_open_gateway_failure_during_worker_restart_stays_behavioral_in_both_orders() {
    let root = tempfile::tempdir().unwrap();

    // Order 1: open gateway failure cancels `stop_program` after `start_kill` and
    // before the worker is removed from `bed.programs`.
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let mut cmd = Command::new("sleep");
    cmd.arg("60");
    spawn_test_program(&mut bed, "worker-a", cmd, root.path()).await;
    let mut open = JoinSet::new();
    let step_result: Result<(), Failure> = {
        let mut stop = Box::pin(stop_test_program_with(
            &mut bed,
            "worker-a",
            std::future::pending(),
        ));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop_program_with must suspend at the post-stopping barrier"
        );
        let h = open.spawn(async { Err(Failure::Behavior(anyhow!("gateway refused"))) });
        while !h.is_finished() {
            tokio::task::yield_now().await;
        }
        beside_open(&mut open, stop)
            .await
            .and_then(|res| res.map_err(Failure::Harness))
    };
    wait_test_program_exited(&mut bed, "worker-a").await;
    let err = check_alive_on_behavior(&mut bed, step_result).unwrap_err();
    assert!(
        matches!(err, Failure::Behavior(_)),
        "order 1 (cancelled mid-stop) must stay Behavior, got: {err:?}"
    );
    assert!(format!("{err:#}").contains("gateway refused"), "{err:#}");
    bed.stop().await;

    // Order 2: `stop_program` finishes reaping and removing the worker before the
    // open gateway failure arrives.
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let mut cmd = Command::new("sleep");
    cmd.arg("60");
    spawn_test_program(&mut bed, "worker-a", cmd, root.path()).await;
    stop_test_program(&mut bed, "worker-a").await.unwrap();
    let mut open = JoinSet::new();
    let h = open.spawn(async { Err(Failure::Behavior(anyhow!("gateway refused"))) });
    while !h.is_finished() {
        tokio::task::yield_now().await;
    }
    let step_result: Result<(), Failure> =
        beside_open(&mut open, std::future::pending::<()>()).await;
    let err = check_alive_on_behavior(&mut bed, step_result).unwrap_err();
    assert!(
        matches!(err, Failure::Behavior(_)),
        "order 2 (post-stop) must stay Behavior, got: {err:?}"
    );
    bed.stop().await;

    // Control: an unrelated program crashing while `worker-a` is intentionally
    // stopping is still caught as a Harness failure.
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let mut cmd = Command::new("sleep");
    cmd.arg("60");
    spawn_test_program(&mut bed, "worker-a", cmd, root.path()).await;
    let mut crashed = Command::new("sh");
    crashed.args(["-c", "exit 1"]);
    spawn_test_program(&mut bed, "gateway", crashed, root.path()).await;
    wait_test_program_exited(&mut bed, "gateway").await;
    let mut open = JoinSet::new();
    let step_result: Result<(), Failure> = {
        let mut stop = Box::pin(stop_test_program_with(
            &mut bed,
            "worker-a",
            std::future::pending(),
        ));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(stop.as_mut().poll(&mut cx).is_pending());
        let h = open.spawn(async { Err(Failure::Behavior(anyhow!("gateway refused"))) });
        while !h.is_finished() {
            tokio::task::yield_now().await;
        }
        beside_open(&mut open, stop)
            .await
            .and_then(|res| res.map_err(Failure::Harness))
    };
    wait_test_program_exited(&mut bed, "worker-a").await;
    let err = check_alive_on_behavior(&mut bed, step_result).unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "unrelated crash must produce Harness, got: {err:?}"
    );
    assert!(format!("{err:#}").contains("gateway"), "{err:#}");
    bed.stop().await;
}

#[tokio::test]
async fn an_observed_membership_timeout_is_behavioral_while_a_failed_observation_is_harness() {
    let root = tempfile::tempdir().unwrap();
    let mock = stand_in_script(root.path(), "mock-worker", "exec sleep 60");
    let worker_addr = mock_http(|_, _| ok_json("{}"));
    let worker_port = port_of(&worker_addr);
    let admin_addr = mock_http(move |_, _| {
        ok_json(
            &json!({
                "workers": [{ "worker": format!("http:{worker_port}"), "requests": 0 }],
                "records": [],
                "next": 0
            })
            .to_string(),
        )
    });
    let admin_port = port_of(&admin_addr);
    let short = Duration::from_millis(150);

    // 1. leave: DELETE succeeds, every GET /workers is valid JSON still listing the worker -> Behavior.
    let url = worker_addr.clone();
    let gw = mock_http(move |line, _| {
        if line.starts_with("DELETE /workers/") {
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        ok_json(
            &json!({ "workers": [{ "id": "wid-a", "url": url, "is_healthy": true }] }).to_string(),
        )
    });
    let mut bed = bed_of(&[("a", &worker_addr)]);
    *gateway_of(&mut bed) = gw;
    let mut open = JoinSet::new();
    let err = membership::leave_within("a", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Behavior(_)),
        "leave observed timeout must be Behavior, got: {err:?}"
    );

    // 2. join: POST succeeds, every GET /workers is valid JSON showing unhealthy -> Behavior.
    let url = worker_addr.clone();
    let gw = mock_http(move |line, _| {
        if line.starts_with("POST /workers ") {
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        ok_json(
            &json!({ "workers": [{ "id": "wid-c", "url": url, "is_healthy": false }] }).to_string(),
        )
    });
    let mut bed = bed_of(&[]);
    *gateway_of(&mut bed) = gw;
    configure_mock_worker(&mut bed, root.path().to_path_buf(), mock.clone());
    add_later_worker(&mut bed, "c", (worker_port, admin_port));
    let mut open = JoinSet::new();
    let err = membership::join_within("c", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Behavior(_)),
        "join observed timeout must be Behavior, got: {err:?}"
    );
    bed.stop().await;

    // 3. restart: worker restarts, every GET /workers is valid JSON showing unhealthy -> Behavior.
    let url = worker_addr.clone();
    let gw = mock_http(move |_, _| {
        ok_json(
            &json!({ "workers": [{ "id": "wid-a", "url": url, "is_healthy": false }] }).to_string(),
        )
    });
    let mut bed = bed_of(&[("a", &worker_addr)]);
    *gateway_of(&mut bed) = gw;
    configure_mock_worker(&mut bed, root.path().to_path_buf(), mock.clone());
    with_admin(&mut bed, "a", &admin_addr, &format!("http:{worker_port}"));
    set_worker_ports(&mut bed, "a", (worker_port, admin_port));
    spawn_test_program(&mut bed, "worker-a", Command::new(&mock), root.path()).await;
    let mut open = JoinSet::new();
    let err = membership::restart_within("a", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Behavior(_)),
        "restart observed timeout must be Behavior, got: {err:?}"
    );
    bed.stop().await;

    // 4. leave: after DELETE, GET /workers fails with 503 -> Harness.
    let url = worker_addr.clone();
    let gw = mock_http(move |line, n| {
        if line.starts_with("DELETE /workers/") {
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if n == 0 {
            return ok_json(
                &json!({ "workers": [{ "id": "wid-a", "url": url, "is_healthy": true }] })
                    .to_string(),
            );
        }
        "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy"
            .to_string()
    });
    let mut bed = bed_of(&[("a", &worker_addr)]);
    *gateway_of(&mut bed) = gw;
    let mut open = JoinSet::new();
    let err = membership::leave_within("a", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "leave HTTP 503 observation failure must be Harness, got: {err:?}"
    );

    // 5. leave: after DELETE, one valid mismatch then HTTP 503 until timeout -> Harness.
    let url = worker_addr.clone();
    let gw = mock_http(move |line, n| {
        if line.starts_with("DELETE /workers/") {
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if n <= 2 {
            return ok_json(
                &json!({ "workers": [{ "id": "wid-a", "url": url, "is_healthy": true }] })
                    .to_string(),
            );
        }
        "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy"
            .to_string()
    });
    let mut bed = bed_of(&[("a", &worker_addr)]);
    *gateway_of(&mut bed) = gw;
    let mut open = JoinSet::new();
    let err = membership::leave_within("a", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "leave mismatch followed by 503 must be Harness, got: {err:?}"
    );

    // 6. leave: after DELETE, GET /workers returns malformed JSON -> Harness.
    let url = worker_addr.clone();
    let gw = mock_http(move |line, n| {
        if line.starts_with("DELETE /workers/") {
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if n == 0 {
            return ok_json(
                &json!({ "workers": [{ "id": "wid-a", "url": url, "is_healthy": true }] })
                    .to_string(),
            );
        }
        ok_json("not json")
    });
    let mut bed = bed_of(&[("a", &worker_addr)]);
    *gateway_of(&mut bed) = gw;
    let mut open = JoinSet::new();
    let err = membership::leave_within("a", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "leave malformed JSON observation failure must be Harness, got: {err:?}"
    );

    // 7. leave: after DELETE, HTTP 503 followed by a valid mismatch -> Harness.
    let url = worker_addr.clone();
    let gw = mock_http(move |line, n| {
        if line.starts_with("DELETE /workers/") {
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if n == 2 {
            return "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy"
                .to_string();
        }
        ok_json(
            &json!({ "workers": [{ "id": "wid-a", "url": url, "is_healthy": true }] }).to_string(),
        )
    });
    let mut bed = bed_of(&[("a", &worker_addr)]);
    *gateway_of(&mut bed) = gw;
    let mut open = JoinSet::new();
    let err = membership::leave_within("a", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "leave 503 followed by valid mismatch must be Harness, got: {err:?}"
    );

    // 8. join: malformed worker row ("is_healthy": "true") -> Harness.
    let url = worker_addr.clone();
    let gw = mock_http(move |line, _| {
        if line.starts_with("POST /workers ") {
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        ok_json(
            &json!({ "workers": [{ "id": "wid-c", "url": url, "is_healthy": "true" }] })
                .to_string(),
        )
    });
    let mut bed = bed_of(&[]);
    *gateway_of(&mut bed) = gw;
    configure_mock_worker(&mut bed, root.path().to_path_buf(), mock.clone());
    add_later_worker(&mut bed, "c", (worker_port, admin_port));
    let mut open = JoinSet::new();
    let err = membership::join_within("c", short, &mut bed, &mut open)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "join malformed is_healthy row must be Harness, got: {err:?}"
    );
    bed.stop().await;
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
    let admin = serving(|_| {
        json!({
            "workers": [{ "worker": "http:7001", "requests": 2 }],
            "records": [],
            "next": 0
        })
    });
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
