use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread,
};

use serde_json::json;

use super::*;
use crate::bed::{
    controller::Controller,
    gateway::Gateway,
    tests::{
        bed_of, gateway_of, idle_admin, serving, timed_out_behind_an_answer, with_admin, writing,
    },
    topology::WorkerPlace,
    HOST,
};

fn stand_in(dir: &Path, name: &str, script: &str) -> PathBuf {
    let file = dir.join(name);
    fs::write(&file, format!("#!/bin/sh\n{script}\n")).unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
    file
}

fn port_of(address: &str) -> u16 {
    address.rsplit(':').next().unwrap().parse().unwrap()
}

fn ok(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

fn whole_request(request: &[u8]) -> bool {
    let text = String::from_utf8_lossy(request);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    let length = head
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|value| value.trim().to_string())
        })
        .and_then(|length| length.parse::<usize>().ok())
        .unwrap_or(0);
    body.len() >= length
}

fn mock_server(
    handler: impl Fn(&str, &str) -> String + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind((HOST, 0)).unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&seen);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut request = Vec::new();
            let mut part = [0_u8; 4096];
            while !whole_request(&request) {
                match stream.read(&mut part) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => request.extend_from_slice(&part[..read]),
                }
            }
            let raw = String::from_utf8_lossy(&request).into_owned();
            let first = raw.lines().next().unwrap_or("").to_string();
            let body = raw
                .split_once("\r\n\r\n")
                .map_or("", |(_, body)| body)
                .to_string();
            recorded.lock().unwrap().push(first.clone());
            let answer = handler(&first, &body);
            let _ = stream.write_all(answer.as_bytes());
        }
    });
    (address, seen)
}

fn started_lines(path: &Path) -> usize {
    fs::read_to_string(path).map_or(0, |text| text.lines().count())
}

#[test]
fn worker_id_and_absence_match_trailing_slashes() {
    let list = json!({
        "workers": [
            { "id": "w-1", "url": "http://127.0.0.1:7001/", "is_healthy": true }
        ]
    });
    assert_eq!(
        worker_id_of(&list, "http://127.0.0.1:7001").as_deref(),
        Some("w-1")
    );
    assert_eq!(worker_id_of(&list, "http://127.0.0.1:7002"), None);
    let text = list.to_string();
    assert!(!absent(&text, "http://127.0.0.1:7001"));
    assert!(absent(&text, "http://127.0.0.1:7002"));
    assert!(!absent("{}", "http://127.0.0.1:7002"));
    assert!(!absent("not json", "http://127.0.0.1:7002"));
}

#[tokio::test]
async fn join_starts_posts_and_waits_for_healthy_and_leave_deletes_until_absent() {
    let root = tempfile::tempdir().unwrap();
    let worker_addr = serving(|_| json!({}));
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let admin_addr = idle_admin(&listener, 0);
    let admin_port = port_of(&admin_addr);

    let registered = Arc::new(AtomicUsize::new(0));
    let removed = Arc::new(AtomicUsize::new(0));
    let reg = Arc::clone(&registered);
    let rem = Arc::clone(&removed);
    let url = format!("http://{HOST}:{worker_port}");
    let expected_url = url.clone();
    let (gateway_addr, requests) = mock_server(move |first, body| {
        if first.starts_with("POST /workers ") {
            let parsed: Value = serde_json::from_str(body).unwrap();
            assert_eq!(parsed["url"], expected_url);
            reg.store(1, Ordering::SeqCst);
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if first.starts_with("DELETE /workers/wid-c ") {
            rem.store(1, Ordering::SeqCst);
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if first.starts_with("GET /workers ") {
            let phase = reg.load(Ordering::SeqCst);
            let gone = rem.load(Ordering::SeqCst);
            if gone == 1 {
                rem.store(2, Ordering::SeqCst);
                return ok(&json!({
                    "workers": [{ "id": "wid-c", "url": expected_url, "is_healthy": false }]
                })
                .to_string());
            }
            if gone >= 2 {
                rem.store(3, Ordering::SeqCst);
                return ok(&json!({ "workers": [] }).to_string());
            }
            if phase == 0 {
                return ok(&json!({ "workers": [] }).to_string());
            }
            if phase == 1 {
                reg.store(2, Ordering::SeqCst);
                return ok(&json!({
                    "workers": [{ "id": "wid-c", "url": expected_url, "is_healthy": false }]
                })
                .to_string());
            }
            if phase == 2 {
                reg.store(3, Ordering::SeqCst);
            }
            return ok(&json!({
                "workers": [{ "id": "wid-c", "url": expected_url, "is_healthy": true }]
            })
            .to_string());
        }
        "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });

    let mut bed = bed_of(&[]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = stand_in(root.path(), "mock", "exec sleep 60");
    bed.later = vec![WorkerPlace {
        spec: serde_yaml::from_str("{ name: c, joins: later }").unwrap(),
        ports: (worker_port, admin_port),
        bootstrap_port: None,
    }];

    bed.join_worker("c").await.unwrap();
    assert_eq!(registered.load(Ordering::SeqCst), 3);
    assert!(bed.worker("c").unwrap().is_listed());
    assert_eq!(bed.worker("c").unwrap().url, url);

    bed.leave_worker("c").await.unwrap();
    assert_eq!(removed.load(Ordering::SeqCst), 3);
    assert!(!bed.worker("c").unwrap().is_listed());
    assert_eq!(bed.programs.len(), 1);
    bed.all_alive().unwrap();
    bed.stop().await;

    let verbs: Vec<String> = requests
        .lock()
        .unwrap()
        .iter()
        .map(|line| {
            line.split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    assert_eq!(
        verbs,
        [
            "POST /workers",
            "GET /workers",
            "GET /workers",
            "GET /workers",
            "DELETE /workers/wid-c",
            "GET /workers",
            "GET /workers",
        ]
    );
}

#[tokio::test]
async fn restart_keeps_ports_and_accumulates_prior_received() {
    let root = tempfile::tempdir().unwrap();
    let starts = root.path().join("starts");
    let count = Arc::new(AtomicUsize::new(3));
    let aborts = Arc::new(AtomicUsize::new(1));
    let tokenizer_calls = Arc::new(AtomicUsize::new(1));
    let need_lines = Arc::new(AtomicUsize::new(1));
    let flip_on_read = Arc::new(AtomicBool::new(false));

    let worker_starts = starts.clone();
    let worker_need = Arc::clone(&need_lines);
    let worker_addr = writing(move |_| {
        if started_lines(&worker_starts) >= worker_need.load(Ordering::SeqCst) {
            ok("{}")
        } else {
            String::new()
        }
    });
    let worker_port = port_of(&worker_addr);

    let listener = format!("http:{worker_port}");
    let receipts_now = Arc::new(Mutex::new(vec![
        "req-1".to_string(),
        "req-2".to_string(),
        "req-3".to_string(),
    ]));
    let admin_starts = starts.clone();
    let admin_need = Arc::clone(&need_lines);
    let admin_count = Arc::clone(&count);
    let admin_aborts = Arc::clone(&aborts);
    let admin_calls = Arc::clone(&tokenizer_calls);
    let admin_flip = Arc::clone(&flip_on_read);
    let admin_receipts = Arc::clone(&receipts_now);
    let (admin_addr, _) = mock_server(move |first, _| {
        if started_lines(&admin_starts) < admin_need.load(Ordering::SeqCst) {
            return String::new();
        }
        if first.starts_with("GET /admin/received/") {
            let records: Vec<Value> = admin_receipts
                .lock()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(index, id)| {
                    json!({
                        "seq": index + 1,
                        "arrived_unix_ns": (index + 1) * 100,
                        "role": null,
                        "request_id": "",
                        "x_request_id": id,
                    })
                })
                .collect();
            let next = records.len();
            return ok(&json!({ "records": records, "next": next }).to_string());
        }
        let n = admin_count.load(Ordering::SeqCst);
        let a = admin_aborts.load(Ordering::SeqCst);
        let calls = admin_calls.load(Ordering::SeqCst);
        if admin_flip.swap(false, Ordering::SeqCst) {
            admin_need.fetch_add(1, Ordering::SeqCst);
            admin_count.store(0, Ordering::SeqCst);
            admin_aborts.store(0, Ordering::SeqCst);
            admin_calls.store(0, Ordering::SeqCst);
            admin_receipts.lock().unwrap().clear();
        }
        ok(&json!({
            "workers": [{
                "worker": listener,
                "requests": n,
                "aborts": { "count": a },
                "calls": { "get_tokenizer": calls },
            }]
        })
        .to_string())
    });
    let admin_port = port_of(&admin_addr);

    let worker_url = format!("http://{HOST}:{worker_port}");
    let listed_url = worker_url.clone();
    let gateway_addr = serving(
        move |_| json!({ "workers": [{ "id": "wid-a", "url": listed_url, "is_healthy": true }] }),
    );

    let script = format!("echo \"$*\" >> '{}'\nexec sleep 60", starts.display());
    let mock = stand_in(root.path(), "mock", &script);

    let mut bed = bed_of(&[("a", &worker_url)]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = mock.clone();
    with_admin(&mut bed, "a", &admin_addr, &format!("http:{worker_port}"));
    bed.workers[0].place.ports = (worker_port, admin_port);
    bed.spawn(
        "worker-a".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    let worker = bed.workers[0].clone();
    bed.wait_worker(&worker, Instant::now() + START_TIMEOUT)
        .await
        .unwrap();
    let client = http::client().unwrap();
    let (received, calls) = bed.ops_counts(&client, &bed.workers[0]).await.unwrap();
    assert_eq!(received, 3);
    assert_eq!(calls.get("get_tokenizer").copied(), Some(1));

    let receipt_ids = |records: Vec<crate::receipts::Receipt>| -> Vec<Option<String>> {
        records.into_iter().map(|r| r.x_request_id).collect()
    };

    flip_on_read.store(true, Ordering::SeqCst);
    bed.restart_worker("a").await.unwrap();
    let (received, calls) = bed.ops_counts(&client, &bed.workers[0]).await.unwrap();
    assert_eq!(received, 3);
    assert_eq!(calls.get("get_tokenizer").copied(), Some(1));
    assert_eq!(bed.aborts(&client, &bed.workers[0]).await.unwrap(), 1);
    assert_eq!(
        receipt_ids(bed.receipts(&client, &bed.workers[0]).await.unwrap()),
        vec![
            Some("req-1".to_string()),
            Some("req-2".to_string()),
            Some("req-3".to_string()),
        ]
    );

    count.store(2, Ordering::SeqCst);
    aborts.store(2, Ordering::SeqCst);
    tokenizer_calls.store(2, Ordering::SeqCst);
    receipts_now
        .lock()
        .unwrap()
        .extend(["req-4".to_string(), "req-5".to_string()]);
    let (received, calls) = bed.ops_counts(&client, &bed.workers[0]).await.unwrap();
    assert_eq!(received, 5);
    assert_eq!(calls.get("get_tokenizer").copied(), Some(3));
    assert_eq!(bed.aborts(&client, &bed.workers[0]).await.unwrap(), 3);

    flip_on_read.store(true, Ordering::SeqCst);
    bed.restart_worker("a").await.unwrap();
    let (received, calls) = bed.ops_counts(&client, &bed.workers[0]).await.unwrap();
    assert_eq!(received, 5);
    assert_eq!(calls.get("get_tokenizer").copied(), Some(3));
    assert_eq!(bed.aborts(&client, &bed.workers[0]).await.unwrap(), 3);
    assert_eq!(
        receipt_ids(bed.receipts(&client, &bed.workers[0]).await.unwrap()),
        vec![
            Some("req-1".to_string()),
            Some("req-2".to_string()),
            Some("req-3".to_string()),
            Some("req-4".to_string()),
            Some("req-5".to_string()),
        ]
    );

    count.store(4, Ordering::SeqCst);
    tokenizer_calls.store(1, Ordering::SeqCst);
    receipts_now.lock().unwrap().extend([
        "req-6".to_string(),
        "req-7".to_string(),
        "req-8".to_string(),
        "req-9".to_string(),
    ]);
    let (received, calls) = bed.ops_counts(&client, &bed.workers[0]).await.unwrap();
    assert_eq!(received, 9);
    assert_eq!(calls.get("get_tokenizer").copied(), Some(4));
    assert_eq!(
        receipt_ids(bed.receipts(&client, &bed.workers[0]).await.unwrap()),
        vec![
            Some("req-1".to_string()),
            Some("req-2".to_string()),
            Some("req-3".to_string()),
            Some("req-4".to_string()),
            Some("req-5".to_string()),
            Some("req-6".to_string()),
            Some("req-7".to_string()),
            Some("req-8".to_string()),
            Some("req-9".to_string()),
        ]
    );
    assert_eq!(bed.workers[0].url, worker_url);

    bed.kill_worker("a").await.unwrap();
    tokenizer_calls.store(99, Ordering::SeqCst);
    let (received, calls) = bed.ops_counts(&client, &bed.workers[0]).await.unwrap();
    assert_eq!(received, 9);
    assert_eq!(calls.get("get_tokenizer").copied(), Some(4));

    let lines: Vec<String> = fs::read_to_string(&starts)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(lines.len(), 3);
    for args in &lines[1..] {
        assert!(
            args.contains(&format!("--http-base-port {worker_port}")),
            "{args}"
        );
        assert!(
            args.contains(&format!("--admin-port {admin_port}")),
            "{args}"
        );
    }
    bed.stop().await;
}

#[tokio::test]
async fn wait_worker_for_http_does_not_probe_worker_health() {
    let health_hits = Arc::new(AtomicUsize::new(0));
    let hits = Arc::clone(&health_hits);
    let worker_addr = writing(move |_| {
        hits.fetch_add(1, Ordering::SeqCst);
        ok("OK")
    });
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let admin_addr = idle_admin(&listener, 0);

    let mut bed = bed_of(&[("a", &worker_addr)]);
    with_admin(&mut bed, "a", &admin_addr, &listener);
    let worker = bed.workers[0].clone();
    bed.wait_worker(&worker, Instant::now() + START_TIMEOUT)
        .await
        .unwrap();
    assert_eq!(health_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn multi_gateway_join_and_leave_submit_to_every_gateway_before_polling() {
    let root = tempfile::tempdir().unwrap();
    let worker_addr = serving(|_| json!({}));
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let admin_addr = idle_admin(&listener, 0);
    let admin_port = port_of(&admin_addr);
    let url = format!("http://{HOST}:{worker_port}");

    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let make_gateway = |tag: &'static str, events: Arc<Mutex<Vec<String>>>, url: String| {
        let reg = Arc::new(AtomicUsize::new(0));
        let rem = Arc::new(AtomicUsize::new(0));
        let (addr, _) = mock_server(move |first, _| {
            let verb = first
                .split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ");
            events.lock().unwrap().push(format!("{tag} {verb}"));
            if first.starts_with("POST /workers ") {
                reg.store(1, Ordering::SeqCst);
                return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                    .to_string();
            }
            if first.starts_with("DELETE /workers/wid-c ") {
                rem.store(1, Ordering::SeqCst);
                return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                    .to_string();
            }
            if first.starts_with("GET /workers ") {
                let gone = rem.load(Ordering::SeqCst);
                if gone == 1 {
                    rem.store(2, Ordering::SeqCst);
                    return ok(&json!({
                        "workers": [{ "id": "wid-c", "url": url, "is_healthy": false }]
                    })
                    .to_string());
                }
                if gone >= 2 {
                    return ok(&json!({ "workers": [] }).to_string());
                }
                let phase = reg.load(Ordering::SeqCst);
                if phase == 1 {
                    reg.store(2, Ordering::SeqCst);
                    return ok(&json!({
                        "workers": [{ "id": "wid-c", "url": url, "is_healthy": false }]
                    })
                    .to_string());
                }
                return ok(&json!({
                    "workers": [{ "id": "wid-c", "url": url, "is_healthy": true }]
                })
                .to_string());
            }
            "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
        });
        addr
    };

    let g1 = make_gateway("g1", Arc::clone(&events), url.clone());
    let g2 = make_gateway("g2", Arc::clone(&events), url.clone());

    let mut bed = bed_of(&[]);
    bed.gateways = vec![
        Gateway {
            name: "g1".to_string(),
            url: g1,
            metrics: "http://127.0.0.1:2/metrics".to_string(),
            ports: (1, 2),
            alive: true,
        },
        Gateway {
            name: "g2".to_string(),
            url: g2,
            metrics: "http://127.0.0.1:3/metrics".to_string(),
            ports: (2, 3),
            alive: true,
        },
    ];
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = stand_in(root.path(), "mock", "exec sleep 60");
    bed.later = vec![WorkerPlace {
        spec: serde_yaml::from_str("{ name: c, joins: later }").unwrap(),
        ports: (worker_port, admin_port),
        bootstrap_port: None,
    }];

    bed.join_worker("c").await.unwrap();
    let join_log = std::mem::take(&mut *events.lock().unwrap());

    bed.leave_worker("c").await.unwrap();
    let leave_log = std::mem::take(&mut *events.lock().unwrap());
    bed.stop().await;

    let g1_del = leave_log
        .iter()
        .position(|e| e == "g1 DELETE /workers/wid-c")
        .unwrap();
    let g2_del = leave_log
        .iter()
        .position(|e| e == "g2 DELETE /workers/wid-c")
        .unwrap();
    let g1_poll = leave_log[g1_del + 1..]
        .iter()
        .position(|e| e == "g1 GET /workers")
        .unwrap()
        + g1_del
        + 1;
    let g2_poll = leave_log[g2_del + 1..]
        .iter()
        .position(|e| e == "g2 GET /workers")
        .unwrap()
        + g2_del
        + 1;
    assert!(
        g1_del.max(g2_del) < g1_poll.min(g2_poll),
        "leave polled before deleting on every gateway: {leave_log:?}"
    );
    let g1_post = join_log
        .iter()
        .position(|e| e == "g1 POST /workers")
        .unwrap();
    let g2_post = join_log
        .iter()
        .position(|e| e == "g2 POST /workers")
        .unwrap();
    let first_poll = join_log
        .iter()
        .position(|e| e.ends_with("GET /workers"))
        .unwrap();
    assert!(
        g1_post.max(g2_post) < first_poll,
        "join polled before posting to every gateway: {join_log:?}"
    );
}

#[tokio::test]
async fn until_listed_reports_last_row_and_error_on_timeout() {
    let url = "http://127.0.0.1:7001";
    let listed_url = url.to_string();
    let (unhealthy_gw, _) = mock_server(move |_, _| {
        ok(&json!({
            "workers": [{ "id": "wid-b", "url": listed_url, "is_healthy": false, "status": "pending" }]
        })
        .to_string())
    });
    let (failing_gw, _) = mock_server(|_, _| {
        "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy"
            .to_string()
    });

    let mut bed = bed_of(&[]);
    let client = http::client().unwrap();
    let (unanswered, expired) = ("it last listed: no answer", "timed out waiting for b");

    let err = timed_out_behind_an_answer(unanswered, async |deadline| {
        bed.until_listed(&client, &unhealthy_gw, url, deadline, expired, |_| false)
            .await
    })
    .await;
    assert!(err.contains("\"is_healthy\":false"), "{err}");
    assert!(err.contains("\"status\":\"pending\""), "{err}");

    let err = timed_out_behind_an_answer(unanswered, async |deadline| {
        bed.until_listed(&client, &failing_gw, url, deadline, expired, |_| false)
            .await
    })
    .await;
    assert!(err.contains("HTTP 503"), "{err}");

    assert_eq!(last_row(r#"{"workers":[]}"#, url), "absent");
    assert_eq!(last_row("{}", url), "unexpected `{}`");
    assert_eq!(last_row("not json", url), "unexpected `not json`");
}

fn receipts_page(count: usize) -> String {
    let records: Vec<Value> = (1..=count)
        .map(|seq| {
            json!({
                "seq": seq,
                "arrived_unix_ns": seq * 100,
                "role": null,
                "request_id": "",
                "x_request_id": format!("req-{seq}"),
            })
        })
        .collect();
    json!({ "records": records, "next": count }).to_string()
}

#[tokio::test]
async fn restart_fails_without_stopping_worker_when_receipts_do_not_match_received_count() {
    let root = tempfile::tempdir().unwrap();
    let worker_addr = serving(|_| json!({}));
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let (admin_addr, _) = mock_server(move |first, _| {
        if first.starts_with("GET /admin/received/") {
            return ok(&json!({
                "records": [{
                    "seq": 3,
                    "arrived_unix_ns": 300,
                    "role": null,
                    "request_id": "",
                    "x_request_id": "req-3",
                }],
                "next": 3
            })
            .to_string());
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": 3, "aborts": { "count": 0 } }] })
            .to_string())
    });
    let admin_port = port_of(&admin_addr);
    let worker_url = format!("http://{HOST}:{worker_port}");
    let listed_url = worker_url.clone();
    let gateway_addr = serving(
        move |_| json!({ "workers": [{ "id": "wid-a", "url": listed_url, "is_healthy": true }] }),
    );
    let mock = stand_in(root.path(), "mock", "exec sleep 60");

    let mut bed = bed_of(&[("a", &worker_url)]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = mock.clone();
    with_admin(&mut bed, "a", &admin_addr, &format!("http:{worker_port}"));
    bed.workers[0].place.ports = (worker_port, admin_port);
    bed.spawn(
        "worker-a".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    let pid_before = bed
        .programs
        .iter()
        .find(|program| program.name == "worker-a")
        .and_then(|program| program.child.id())
        .expect("worker-a is registered with a live pid");

    let err = bed
        .restart_worker("a")
        .await
        .expect_err("evicted receipts must fail restart before stopping the worker");
    let text = format!("{err:#}");
    assert!(
        text.contains("3 received") && text.contains("1 receipt"),
        "{text}"
    );
    let pid_after = bed
        .programs
        .iter()
        .find(|program| program.name == "worker-a")
        .and_then(|program| program.child.id());
    assert_eq!(pid_after, Some(pid_before));
    bed.all_alive().expect("worker stays running on refusal");
    assert_eq!(bed.workers[0].prior_received, 0);
    assert!(bed.workers[0].prior_receipts.is_empty());
    bed.stop().await;
}

#[tokio::test]
async fn kill_preserves_received_count_and_restart_revives_stopped_worker() {
    let root = tempfile::tempdir().unwrap();
    let starts = root.path().join("starts");
    let count = Arc::new(AtomicUsize::new(4));
    let worker_addr = serving(|_| json!({}));
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let admin_count = Arc::clone(&count);
    let (admin_addr, _) = mock_server(move |first, _| {
        let n = admin_count.load(Ordering::SeqCst);
        if first.starts_with("GET /admin/received/") {
            return ok(&receipts_page(n));
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": n, "aborts": { "count": n } }] })
            .to_string())
    });
    let admin_port = port_of(&admin_addr);
    let worker_url = format!("http://{HOST}:{worker_port}");
    let listed_url = worker_url.clone();
    let gateway_addr = serving(
        move |_| json!({ "workers": [{ "id": "wid-a", "url": listed_url, "is_healthy": true }] }),
    );
    let mock = stand_in(
        root.path(),
        "mock",
        &format!("echo \"$*\" >> '{}'\nexec sleep 60", starts.display()),
    );

    let mut bed = bed_of(&[("a", &worker_url)]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = mock.clone();
    with_admin(&mut bed, "a", &admin_addr, &format!("http:{worker_port}"));
    bed.workers[0].place.ports = (worker_port, admin_port);
    bed.spawn(
        "worker-a".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    bed.kill_worker("a").await.unwrap();
    assert!(bed.workers[0].is_listed());
    assert!(!bed.workers[0].alive);
    assert!(bed.programs.is_empty());
    bed.all_alive().unwrap();

    count.store(99, Ordering::SeqCst);
    let client = http::client().unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 4);
    assert_eq!(
        bed.receipts(&client, &bed.workers[0]).await.unwrap().len(),
        4
    );

    count.store(2, Ordering::SeqCst);
    bed.restart_worker("a").await.unwrap();
    assert!(bed.workers[0].alive);
    assert_eq!(bed.programs.len(), 1);
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 6);
    assert_eq!(
        bed.receipts(&client, &bed.workers[0]).await.unwrap().len(),
        6
    );
    bed.stop().await;
}

#[tokio::test]
async fn restart_waits_for_stalled_veto_to_clear_before_declaring_recovery() {
    let url = "grpc://127.0.0.1:41055";
    let stalled = json!({
        "workers": [{ "id": "wid-a", "url": url, "is_healthy": true, "stalled": "unreachable" }]
    })
    .to_string();
    let cleared_null = json!({
        "workers": [{ "id": "wid-a", "url": url, "is_healthy": true, "stalled": null }]
    })
    .to_string();
    let cleared_absent = json!({
        "workers": [{ "id": "wid-a", "url": url, "is_healthy": true }]
    })
    .to_string();
    assert!(!healthy_row(&stalled, url, None));
    assert!(healthy_row(&cleared_null, url, None));
    assert!(healthy_row(&cleared_absent, url, None));

    let root = tempfile::tempdir().unwrap();
    let worker_port = 41055;
    let listener = format!("grpc:{worker_port}");
    let admin_addr = idle_admin(&listener, 0);
    let admin_port = port_of(&admin_addr);
    let worker_url = format!("grpc://{HOST}:{worker_port}");

    let polls = Arc::new(AtomicUsize::new(0));
    let gw_polls = Arc::clone(&polls);
    let gw_url = worker_url.clone();
    let (gateway_addr, _) = mock_server(move |first, _| {
        if first.starts_with("GET /readiness ") {
            return ok("{}");
        }
        if first.starts_with("GET /workers ") {
            let n = gw_polls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return ok(&json!({
                    "workers": [{ "id": "wid-a", "url": gw_url, "is_healthy": true, "stalled": "unreachable" }]
                })
                .to_string());
            }
            return ok(&json!({
                "workers": [{ "id": "wid-a", "url": gw_url, "is_healthy": true }]
            })
            .to_string());
        }
        "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });

    let mock = stand_in(root.path(), "mock", "exec sleep 60");
    let mut bed = bed_of(&[("a", &worker_url)]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = mock.clone();
    with_admin(&mut bed, "a", &admin_addr, &format!("grpc:{worker_port}"));
    bed.workers[0].place.spec = serde_yaml::from_str("{ name: a, wire: grpc }").unwrap();
    bed.workers[0].place.ports = (worker_port, admin_port);
    bed.workers[0].alive = false;

    bed.restart_worker("a").await.unwrap();
    assert!(
        polls.load(Ordering::SeqCst) >= 2,
        "restart returned on a healthy-but-stalled row"
    );
    bed.stop().await;
}

#[tokio::test]
async fn replace_deregisters_restarts_and_requires_new_worker_id() {
    let root = tempfile::tempdir().unwrap();
    let count = Arc::new(AtomicUsize::new(3));
    let worker_addr = serving(|_| json!({}));
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let admin_count = Arc::clone(&count);
    let (admin_addr, _) = mock_server(move |first, _| {
        let n = admin_count.load(Ordering::SeqCst);
        if first.starts_with("GET /admin/received/") {
            return ok(&receipts_page(n));
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": n, "aborts": { "count": n } }] })
            .to_string())
    });
    let admin_port = port_of(&admin_addr);
    let worker_url = format!("http://{HOST}:{worker_port}");

    let phase = Arc::new(AtomicUsize::new(0));
    let gw_phase = Arc::clone(&phase);
    let gw_url = worker_url.clone();
    let (gateway_addr, requests) = mock_server(move |first, body| {
        if first.starts_with("DELETE /workers/wid-1 ") {
            gw_phase.store(1, Ordering::SeqCst);
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if first.starts_with("POST /workers ") {
            let parsed: Value = serde_json::from_str(body).unwrap();
            assert_eq!(parsed["url"], gw_url);
            gw_phase.store(2, Ordering::SeqCst);
            return "HTTP/1.1 202 Accepted\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                .to_string();
        }
        if first.starts_with("GET /workers ") {
            return match gw_phase.load(Ordering::SeqCst) {
                0 => ok(&json!({
                    "workers": [{ "id": "wid-1", "url": gw_url, "is_healthy": true }]
                })
                .to_string()),
                1 => ok(&json!({ "workers": [] }).to_string()),
                2 => {
                    gw_phase.store(3, Ordering::SeqCst);
                    ok(&json!({
                        "workers": [{ "id": "wid-1", "url": gw_url, "is_healthy": true }]
                    })
                    .to_string())
                }
                _ => ok(&json!({
                    "workers": [{ "id": "wid-2", "url": gw_url, "is_healthy": true }]
                })
                .to_string()),
            };
        }
        "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });

    let mock = stand_in(root.path(), "mock", "exec sleep 60");
    let mut bed = bed_of(&[("a", &worker_url)]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = mock.clone();
    with_admin(&mut bed, "a", &admin_addr, &format!("http:{worker_port}"));
    bed.workers[0].place.ports = (worker_port, admin_port);
    bed.spawn(
        "worker-a".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    bed.replace_worker("a").await.unwrap();
    assert_eq!(phase.load(Ordering::SeqCst), 3);
    assert!(bed.workers[0].is_listed());
    assert!(bed.workers[0].alive);
    assert_eq!(bed.workers[0].prior_before_registration(), 3);
    assert_eq!(bed.workers[0].prior_receipts.len(), 3);
    bed.stop().await;

    let verbs: Vec<String> = requests
        .lock()
        .unwrap()
        .iter()
        .map(|line| {
            line.split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    assert_eq!(
        verbs,
        [
            "GET /workers",
            "DELETE /workers/wid-1",
            "GET /workers",
            "POST /workers",
            "GET /workers",
            "GET /workers",
        ]
    );
}

#[tokio::test]
async fn controller_join_leave_and_replace_publish_manifest_and_grpc_waits_for_readiness() {
    let root = tempfile::tempdir().unwrap();
    let worker_port = 41001;
    let listener = format!("grpc:{worker_port}");
    let admin_addr = idle_admin(&listener, 0);
    let admin_port = port_of(&admin_addr);
    let url_a = "grpc://127.0.0.1:41000".to_string();
    let url_b = format!("grpc://{HOST}:{worker_port}");

    let manifest_path = root.path().join("workers.json");
    let readiness_calls = Arc::new(AtomicUsize::new(0));
    let id_gen = Arc::new(AtomicUsize::new(1));
    let last_b_present = Arc::new(AtomicBool::new(false));
    let gw_manifest = manifest_path.clone();
    let gw_readiness = Arc::clone(&readiness_calls);
    let gw_id_gen = Arc::clone(&id_gen);
    let gw_b_present = Arc::clone(&last_b_present);
    let gw_url_b = url_b.clone();
    let (gateway_addr, requests) = mock_server(move |first, _| {
        if first.starts_with("GET /readiness ") {
            let n = gw_readiness.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string();
            }
            return ok("{}");
        }
        if first.starts_with("GET /workers ") {
            let text = fs::read_to_string(&gw_manifest)
                .unwrap_or_else(|_| r#"{"workers":[]}"#.to_string());
            let manifest: Value = serde_json::from_str(&text).unwrap();
            let listed = manifest["workers"].as_array().cloned().unwrap_or_default();
            let has_b = listed.iter().any(|row| row["url"] == gw_url_b);
            if has_b && !gw_b_present.swap(true, Ordering::SeqCst) {
                gw_id_gen.fetch_add(1, Ordering::SeqCst);
            } else if !has_b {
                gw_b_present.store(false, Ordering::SeqCst);
            }
            let b_id = format!("ctl-b-{}", gw_id_gen.load(Ordering::SeqCst));
            let rows: Vec<Value> = listed
                .into_iter()
                .map(|row| {
                    let u = row["url"].as_str().unwrap().to_string();
                    let id = if u == gw_url_b {
                        b_id.clone()
                    } else {
                        "ctl-a-1".to_string()
                    };
                    json!({ "id": id, "url": u, "is_healthy": true })
                })
                .collect();
            return ok(&json!({ "workers": rows }).to_string());
        }
        "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });

    let mut bed = bed_of(&[("a", &url_a)]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.controller = Some(Controller {
        name: "lead".to_string(),
        address: "127.0.0.1:41999".to_string(),
        metrics: "http://127.0.0.1:41998/metrics".to_string(),
    });
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = stand_in(root.path(), "mock", "exec sleep 60");
    bed.later = vec![WorkerPlace {
        spec: serde_yaml::from_str("{ name: b, wire: grpc, joins: later }").unwrap(),
        ports: (worker_port, admin_port),
        bootstrap_port: None,
    }];

    bed.join_worker("b").await.unwrap();
    let after_join: Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(
        after_join["workers"],
        json!([{ "url": url_a }, { "url": url_b }])
    );
    assert!(readiness_calls.load(Ordering::SeqCst) >= 2);

    bed.replace_worker("b").await.unwrap();
    let after_replace: Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(
        after_replace["workers"],
        json!([{ "url": url_a }, { "url": url_b }])
    );

    bed.leave_worker("b").await.unwrap();
    let after_leave: Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(after_leave["workers"], json!([{ "url": url_a }]));
    bed.stop().await;

    let seen = requests.lock().unwrap();
    assert!(seen
        .iter()
        .all(|line| !line.starts_with("POST ") && !line.starts_with("DELETE ")));
}

#[tokio::test]
async fn cancelled_stop_during_reap_keeps_collected_receipts() {
    use tokio::{sync::Notify, time::timeout};

    use crate::receipts::Receipt;

    let root = tempfile::tempdir().unwrap();
    let listener = "http:7001";
    let admin_dead = Arc::new(AtomicBool::new(false));
    let server_dead = Arc::clone(&admin_dead);
    let (admin_addr, _) = mock_server(move |first, _| {
        if server_dead.load(Ordering::SeqCst) {
            return String::new();
        }
        if first.starts_with("GET /admin/received/") {
            return ok(&receipts_page(2));
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": 2, "aborts": { "count": 1 } }] })
            .to_string())
    });
    let mock = stand_in(root.path(), "mock", "exec sleep 60");

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &admin_addr, listener);
    bed.workers[0].prior_received = 1;
    bed.workers[0].prior_receipts = vec![Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 50,
        request_id: String::new(),
        x_request_id: Some("req-0".to_string()),
    }];
    bed.spawn(
        "worker-a".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    let reap_entered = Arc::new(Notify::new());
    bed.before_reap = Some(Arc::clone(&reap_entered));
    timeout(Duration::from_secs(5), async {
        tokio::select! {
            res = bed.kill_worker("a") => panic!("kill_worker finished before reap pause: {res:?}"),
            () = reap_entered.notified() => {}
        }
    })
    .await
    .unwrap();
    assert_eq!(bed.programs.len(), 1, "cancelled stop left program to reap");

    admin_dead.store(true, Ordering::SeqCst);
    let client = http::client().unwrap();
    let (records, status) = bed.collect_receipts(&client).await;
    let ids: Vec<Option<String>> = records.into_iter().map(|r| r.x_request_id).collect();
    assert_eq!(
        ids,
        vec![
            Some("req-0".to_string()),
            Some("req-1".to_string()),
            Some("req-2".to_string()),
        ]
    );
    status.expect("cancelled stop should not probe dead admin port");
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 3);
    assert!(!bed.workers[0].alive);

    bed.stop().await;
}

#[tokio::test]
async fn stop_failure_before_kill_leaves_worker_state_unchanged() {
    let listener = "http:7001";
    let (admin_addr, _) = mock_server(move |first, _| {
        if first.starts_with("GET /admin/received/") {
            return ok(&receipts_page(2));
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": 2, "aborts": { "count": 1 } }] })
            .to_string())
    });

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &admin_addr, listener);

    let err = format!("{:#}", bed.kill_worker("a").await.unwrap_err());
    assert!(err.contains("no running program `worker-a`"), "{err}");
    assert!(bed.workers[0].alive);
    assert_eq!(bed.workers[0].prior_received, 0);
    assert_eq!(bed.workers[0].prior_aborts, 0);
    assert!(bed.workers[0].prior_receipts.is_empty());
}

#[tokio::test]
async fn stop_propagates_missing_aborts_and_carries_over_from_same_snapshot() {
    let root = tempfile::tempdir().unwrap();
    let listener = "http:7001";
    let (bad_admin, _) = mock_server(move |first, _| {
        if first.starts_with("GET /admin/received/") {
            return ok(&receipts_page(2));
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": 2 }] }).to_string())
    });
    let mock = stand_in(root.path(), "mock", "exec sleep 60");

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &bad_admin, listener);
    bed.spawn(
        "worker-a".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    let err = format!(
        "{:#}",
        bed.kill_worker("a")
            .await
            .expect_err("missing abort count must fail before stopping the worker")
    );
    assert!(err.contains("abort count"), "{err}");
    bed.all_alive()
        .expect("worker stays running on abort read failure");
    assert!(bed.workers[0].alive);
    assert_eq!(bed.workers[0].prior_received, 0);
    assert_eq!(bed.workers[0].prior_aborts, 0);
    assert!(bed.workers[0].prior_receipts.is_empty());
    bed.stop().await;

    let ops_reads = Arc::new(AtomicUsize::new(0));
    let reads_copy = Arc::clone(&ops_reads);
    let (single_shot_admin, _) = mock_server(move |first, _| {
        if first.starts_with("GET /admin/received/") {
            return ok(&receipts_page(2));
        }
        if reads_copy.fetch_add(1, Ordering::SeqCst) > 0 {
            return String::new();
        }
        ok(&json!({
            "workers": [{ "worker": listener, "requests": 2, "aborts": { "count": 3 } }]
        })
        .to_string())
    });
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "a", &single_shot_admin, listener);
    bed.spawn(
        "worker-a".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    bed.kill_worker("a").await.unwrap();
    assert_eq!(ops_reads.load(Ordering::SeqCst), 1);
    let client = http::client().unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 2);
    assert_eq!(bed.aborts(&client, &bed.workers[0]).await.unwrap(), 3);
    bed.stop().await;
}

#[tokio::test]
async fn join_worker_posts_what_the_cell_states_of_the_worker() {
    let root = tempfile::tempdir().unwrap();
    let (worker_addr, _) = mock_server(|_, _| ok("OK"));
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let listener_copy = listener.clone();
    let (admin_addr, _) = mock_server(move |_, _| {
        ok(&json!({ "workers": [{ "worker": listener_copy, "requests": 0 }] }).to_string())
    });
    let admin_port = port_of(&admin_addr);
    let url = format!("http://{HOST}:{worker_port}");
    let url_copy = url.clone();
    let posted = Arc::new(Mutex::new(Vec::<Value>::new()));
    let posted_copy = Arc::clone(&posted);
    let (gateway_addr, _) = mock_server(move |first, body| {
        if first.starts_with("POST /workers ") {
            posted_copy
                .lock()
                .unwrap()
                .push(serde_json::from_str(body).unwrap());
            return ok(&json!({ "status": "accepted" }).to_string());
        }
        ok(
            &json!({ "workers": [{ "id": "wid-p2", "url": url_copy, "is_healthy": true }] })
                .to_string(),
        )
    });

    let mut bed = bed_of(&[]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = stand_in(root.path(), "mock", "exec sleep 60");
    bed.later = vec![
        WorkerPlace {
            spec: serde_yaml::from_str("{ name: p2, role: prefill, joins: later }").unwrap(),
            ports: (worker_port, admin_port),
            bootstrap_port: Some(8999),
        },
        WorkerPlace {
            spec: serde_yaml::from_str("{ name: d2, role: decode, joins: later }").unwrap(),
            ports: (worker_port, admin_port),
            bootstrap_port: None,
        },
        WorkerPlace {
            spec: serde_yaml::from_str("{ name: o, provider: openai, joins: later }").unwrap(),
            ports: (worker_port, admin_port),
            bootstrap_port: None,
        },
        WorkerPlace {
            spec: serde_yaml::from_str(
                "{ name: g, provider: openai, joins: later, args: [--model, gpt] }",
            )
            .unwrap(),
            ports: (worker_port, admin_port),
            bootstrap_port: None,
        },
    ];

    for name in ["p2", "d2", "o", "g"] {
        bed.join_worker(name).await.unwrap();
    }
    bed.stop().await;

    let bodies = posted.lock().unwrap();
    assert_eq!(
        *bodies,
        vec![
            json!({
                "url": url,
                "worker_type": "prefill",
                "bootstrap_port": 8999,
            }),
            json!({
                "url": url,
                "worker_type": "decode",
            }),
            json!({
                "url": url,
                "runtime_type": "external",
                "models": [{ "id": "mock-model", "provider": "openai" }],
            }),
            json!({
                "url": url,
                "runtime_type": "external",
                "models": [{ "id": "gpt", "provider": "openai" }],
            }),
        ]
    );
}

#[tokio::test]
async fn join_and_kill_support_encode_workers() {
    let root = tempfile::tempdir().unwrap();
    let listener = "grpc:7021";
    let (admin_addr, _) = mock_server(move |first, _| {
        if first.starts_with("GET /admin/received/") {
            return ok(&json!({ "records": [], "next": 0 }).to_string());
        }
        ok(
            &json!({ "workers": [{ "worker": listener, "requests": 0, "encodes": 3, "aborts": { "count": 0 } }] })
                .to_string(),
        )
    });
    let admin_port = port_of(&admin_addr);
    let url = format!("grpc://{HOST}:7021");
    let url_copy = url.clone();
    let posted = Arc::new(Mutex::new(Vec::<Value>::new()));
    let posted_copy = Arc::clone(&posted);
    let (gateway_addr, _) = mock_server(move |first, body| {
        if first.starts_with("POST /workers ") {
            posted_copy
                .lock()
                .unwrap()
                .push(serde_json::from_str(body).unwrap());
            return ok(&json!({ "status": "accepted" }).to_string());
        }
        if first.starts_with("GET /readiness ") {
            return ok(&json!({ "status": "ready" }).to_string());
        }
        ok(
            &json!({ "workers": [{ "id": "wid-e2", "url": url_copy, "is_healthy": true }] })
                .to_string(),
        )
    });

    let mut bed = bed_of(&[]);
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = stand_in(root.path(), "mock", "exec sleep 60");
    bed.later = vec![WorkerPlace {
        spec: serde_yaml::from_str("{ name: e2, wire: grpc, role: encode, joins: later }").unwrap(),
        ports: (7021, admin_port),
        bootstrap_port: Some(8997),
    }];

    bed.join_worker("e2").await.unwrap();
    {
        let bodies = posted.lock().unwrap();
        assert_eq!(
            *bodies,
            vec![json!({
                "url": url,
                "worker_type": "encode",
                "bootstrap_port": 8997,
            })]
        );
    }

    bed.kill_worker("e2").await.unwrap();
    let client = http::client().unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 3);
    assert!(!bed.workers[0].alive);
    bed.stop().await;
}

#[tokio::test]
async fn restart_epd_prefill_allows_failed_encode_handoff_receipt_and_rejects_gaps() {
    use crate::cell::Wire;
    let root = tempfile::tempdir().unwrap();
    let worker_addr = serving(|_| json!({}));
    let worker_port = port_of(&worker_addr);
    let listener = format!("grpc:{worker_port}");
    let phase = Arc::new(AtomicUsize::new(0));
    let admin_phase = Arc::clone(&phase);
    let (admin_addr, _) = mock_server(move |first, _| {
        let p = admin_phase.load(Ordering::SeqCst);
        if first.starts_with("GET /admin/received/") {
            return match p {
                0 => ok(&receipts_page(3)),
                1 => ok(&receipts_page(2)),
                2 => ok(&json!({
                    "records": [
                        { "seq": 2, "arrived_unix_ns": 200, "role": "prefill", "request_id": "r2", "x_request_id": null },
                        { "seq": 3, "arrived_unix_ns": 300, "role": "prefill", "request_id": "r3", "x_request_id": null },
                        { "seq": 4, "arrived_unix_ns": 400, "role": "prefill", "request_id": "r4", "x_request_id": null }
                    ],
                    "next": 4
                })
                .to_string()),
                _ => ok(&receipts_page(1)),
            };
        }
        let reqs = match p {
            0 => 2,
            1 => 1,
            _ => 2,
        };
        ok(
            &json!({ "workers": [{ "worker": listener, "requests": reqs, "encodes": 0, "aborts": { "count": 0 } }] })
                .to_string(),
        )
    });
    let admin_port = port_of(&admin_addr);
    let worker_url = format!("grpc://{HOST}:{worker_port}");
    let listed_url = worker_url.clone();
    let (gateway_addr, _) = mock_server(move |first, _| {
        if first.starts_with("GET /readiness ") {
            return ok(&json!({ "status": "ready" }).to_string());
        }
        ok(
            &json!({ "workers": [{ "id": "wid-p1", "url": listed_url, "is_healthy": true }] })
                .to_string(),
        )
    });
    let mock = stand_in(root.path(), "mock", "exec sleep 60");

    let mut bed = bed_of(&[("e1", "grpc://127.0.0.1:7001"), ("p1", &worker_url)]);
    bed.workers[0].place.spec.wire = Some(Some(Wire::Grpc));
    bed.workers[0].place.spec.role = Some(Some(Role::Encode));
    bed.workers[1].place.spec.wire = Some(Some(Wire::Grpc));
    bed.workers[1].place.spec.role = Some(Some(Role::Prefill));
    *gateway_of(&mut bed) = gateway_addr;
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = mock.clone();
    with_admin(&mut bed, "p1", &admin_addr, &format!("grpc:{worker_port}"));
    bed.workers[1].place.ports = (worker_port, admin_port);
    bed.spawn(
        "worker-p1".to_string(),
        tokio::process::Command::new(&mock),
        root.path(),
    )
    .await
    .unwrap();

    // First restart: 2 succeeded + 1 failed encode handoff (3 contiguous receipts).
    bed.restart_worker("p1").await.unwrap();
    assert_eq!(bed.workers[1].prior_received, 2);
    assert_eq!(bed.workers[1].prior_receipts.len(), 3);

    // Second restart: per-process sequences start at 1 again (1 succeeded + 1 failed handoff).
    phase.store(1, Ordering::SeqCst);
    bed.restart_worker("p1").await.unwrap();
    assert_eq!(bed.workers[1].prior_received, 3);
    assert_eq!(bed.workers[1].prior_receipts.len(), 5);

    // Gap in per-process sequences (seq starts at 2) must refuse without stopping worker.
    phase.store(2, Ordering::SeqCst);
    let gap = format!("{:#}", bed.restart_worker("p1").await.unwrap_err());
    assert!(gap.contains("receipt sequence"), "{gap}");
    bed.all_alive()
        .expect("worker stays running after gap refusal");

    // Fewer receipts than completed requests must refuse without stopping worker.
    phase.store(3, Ordering::SeqCst);
    let short = format!("{:#}", bed.restart_worker("p1").await.unwrap_err());
    assert!(
        short.contains("received") && short.contains("receipt"),
        "{short}"
    );
    bed.all_alive()
        .expect("worker stays running after short refusal");

    bed.stop().await;
}
