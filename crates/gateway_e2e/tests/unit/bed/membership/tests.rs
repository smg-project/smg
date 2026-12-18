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
    gateway::Gateway,
    tests::{bed_of, gateway_of, serving, with_admin, writing},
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
    let admin_addr =
        serving(move |_| json!({ "workers": [{ "worker": listener, "requests": 0 }] }));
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
    }];

    bed.join_worker("c").await.unwrap();
    assert_eq!(registered.load(Ordering::SeqCst), 3);
    assert!(bed.worker("c").unwrap().is_listed());
    assert_eq!(bed.worker("c").unwrap().url, url);

    bed.leave_worker("c").await.unwrap();
    assert_eq!(removed.load(Ordering::SeqCst), 3);
    assert!(!bed.worker("c").unwrap().is_listed());
    // The worker process stays tracked and running after `leave`.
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
        if admin_flip.swap(false, Ordering::SeqCst) {
            admin_need.fetch_add(1, Ordering::SeqCst);
            admin_count.store(0, Ordering::SeqCst);
            admin_receipts.lock().unwrap().clear();
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": n }] }).to_string())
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

    // Wait for the first stand-in to append its start line before restarting.
    let worker = bed.workers[0].clone();
    bed.wait_worker(&worker, Instant::now() + START_TIMEOUT)
        .await
        .unwrap();
    let client = http::client().unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 3);

    let receipt_ids = |records: Vec<crate::receipts::Receipt>| -> Vec<Option<String>> {
        records.into_iter().map(|r| r.x_request_id).collect()
    };

    flip_on_read.store(true, Ordering::SeqCst);
    bed.restart_worker("a").await.unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 3);
    assert_eq!(
        receipt_ids(bed.receipts(&client, &bed.workers[0]).await.unwrap()),
        vec![
            Some("req-1".to_string()),
            Some("req-2".to_string()),
            Some("req-3".to_string()),
        ]
    );

    // Simulate 2 more requests, then restart a second time to catch double-counting.
    count.store(2, Ordering::SeqCst);
    receipts_now
        .lock()
        .unwrap()
        .extend(["req-4".to_string(), "req-5".to_string()]);
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 5);

    flip_on_read.store(true, Ordering::SeqCst);
    bed.restart_worker("a").await.unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 5);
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
    receipts_now.lock().unwrap().extend([
        "req-6".to_string(),
        "req-7".to_string(),
        "req-8".to_string(),
        "req-9".to_string(),
    ]);
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 9);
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
async fn multi_gateway_join_and_leave_submit_to_every_gateway_before_polling() {
    let root = tempfile::tempdir().unwrap();
    let worker_addr = serving(|_| json!({}));
    let worker_port = port_of(&worker_addr);
    let listener = format!("http:{worker_port}");
    let admin_addr =
        serving(move |_| json!({ "workers": [{ "worker": listener, "requests": 0 }] }));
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
        },
        Gateway {
            name: "g2".to_string(),
            url: g2,
            metrics: "http://127.0.0.1:3/metrics".to_string(),
        },
    ];
    bed.dir = root.path().to_path_buf();
    bed.paths.mock_worker = stand_in(root.path(), "mock", "exec sleep 60");
    bed.later = vec![WorkerPlace {
        spec: serde_yaml::from_str("{ name: c, joins: later }").unwrap(),
        ports: (worker_port, admin_port),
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

    let err = bed
        .until_listed(
            &client,
            &unhealthy_gw,
            url,
            Instant::now() + Duration::from_millis(200),
            "timed out waiting for b",
            |_| false,
        )
        .await
        .unwrap_err();
    assert!(
        err.chain().any(|cause| cause.is::<MembershipMismatch>()),
        "observed mismatch must return MembershipMismatch, got: {err:#}"
    );
    let err = format!("{err:#}");
    assert!(err.contains("\"is_healthy\":false"), "{err}");
    assert!(err.contains("\"status\":\"pending\""), "{err}");

    let err = bed
        .until_listed(
            &client,
            &failing_gw,
            url,
            Instant::now() + Duration::from_millis(200),
            "timed out waiting for b",
            |_| false,
        )
        .await
        .unwrap_err();
    assert!(
        !err.chain().any(|cause| cause.is::<MembershipMismatch>()),
        "HTTP 503 failure must not return MembershipMismatch, got: {err:#}"
    );
    let err = format!("{err:#}");
    assert!(err.contains("HTTP 503"), "{err}");

    // A valid mismatch followed by a stalled `/workers` read fails observation, not mismatch.
    let stalled_after_mismatch = {
        let count = Arc::new(AtomicUsize::new(0));
        let url_copy = url.to_string();
        mock_server(move |_, _| {
            let n = count.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                ok(&json!({
                    "workers": [{ "id": "wid-b", "url": url_copy, "is_healthy": false }]
                })
                .to_string())
            } else {
                thread::sleep(Duration::from_secs(2));
                String::new()
            }
        })
        .0
    };
    let err = bed
        .until_listed_with(
            &client,
            &stalled_after_mismatch,
            url,
            Instant::now() + Duration::from_millis(200),
            Duration::from_millis(120),
            "timed out waiting for b",
            |_| false,
        )
        .await
        .unwrap_err();
    assert!(
        !err.chain().any(|cause| cause.is::<MembershipMismatch>()),
        "stalled read after mismatch must not return MembershipMismatch, got: {err:#}"
    );

    assert_eq!(last_row(r#"{"workers":[]}"#, url), "absent");
    assert_eq!(last_row("{}", url), "unexpected `{}`");
    assert_eq!(last_row("not json", url), "unexpected `not json`");
}

#[tokio::test]
async fn malformed_worker_rows_fail_observation_instead_of_killing_mutants() {
    let url = "http://127.0.0.1:7002";
    let bad_health = serving({
        let url = url.to_string();
        move |_| json!({ "workers": [{ "id": "wid-b", "url": url, "is_healthy": "true" }] })
    });
    let mut bed = bed_of(&[]);
    let client = http::client().unwrap();
    let err = bed
        .until_listed(
            &client,
            &bad_health,
            url,
            Instant::now() + Duration::from_millis(150),
            "timed out waiting for b",
            |list| all_healthy(list, slice::from_ref(&url.to_string())),
        )
        .await
        .unwrap_err();
    assert!(
        !err.chain().any(|cause| cause.is::<MembershipMismatch>()),
        "malformed is_healthy row must fail observation, got: {err:#}"
    );

    let bad_url =
        serving(|_| json!({ "workers": [{ "id": "wid-b", "url": 123, "is_healthy": true }] }));
    let err = bed
        .until_listed(
            &client,
            &bad_url,
            url,
            Instant::now() + Duration::from_millis(150),
            "timed out removing b",
            |list| absent(list, url),
        )
        .await
        .unwrap_err();
    assert!(
        !err.chain().any(|cause| cause.is::<MembershipMismatch>()),
        "malformed url row must fail observation rather than match absent, got: {err:#}"
    );
}

#[tokio::test]
async fn earlier_observation_failure_is_not_erased_by_a_later_mismatch() {
    let url = "http://127.0.0.1:7002";
    let count = Arc::new(AtomicUsize::new(0));
    let url_copy = url.to_string();
    let gw = mock_server(move |_, _| {
        let n = count.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy"
                .to_string()
        } else {
            ok(&json!({
                "workers": [{ "id": "wid-b", "url": url_copy, "is_healthy": true }]
            })
            .to_string())
        }
    })
    .0;

    let mut bed = bed_of(&[]);
    let client = http::client().unwrap();
    let err = bed
        .until_listed(
            &client,
            &gw,
            url,
            Instant::now() + Duration::from_millis(200),
            "timed out removing b",
            |list| absent(list, url),
        )
        .await
        .unwrap_err();
    assert!(
        !err.chain().any(|cause| cause.is::<MembershipMismatch>()),
        "503 followed by valid mismatch must fail observation, got: {err:#}"
    );
    let text = format!("{err:#}");
    assert!(text.contains("a `/workers` read failed:"), "{text}");
    assert!(text.contains("HTTP 503"), "{text}");
    assert!(text.contains("it last listed:"), "{text}");
    assert!(text.contains("\"id\":\"wid-b\""), "{text}");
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
        ok(&json!({ "workers": [{ "worker": listener, "requests": 3 }] }).to_string())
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
