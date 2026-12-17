use std::sync::mpsc;

use serde_json::json;

use super::*;
use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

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
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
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
