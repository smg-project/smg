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
            if gone >= 2 || phase == 0 {
                return ok(&json!({ "workers": [] }).to_string());
            }
            if phase == 1 {
                reg.store(2, Ordering::SeqCst);
                return ok(&json!({
                    "workers": [{ "id": "wid-c", "url": expected_url, "is_healthy": false }]
                })
                .to_string());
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
    assert!(bed.worker("c").unwrap().is_listed());
    assert_eq!(bed.worker("c").unwrap().url, url);

    bed.leave_worker("c").await.unwrap();
    assert!(!bed.worker("c").unwrap().is_listed());
    // The worker process stays running after `leave`.
    bed.all_alive().unwrap();
    bed.stop().await;

    let seen = requests.lock().unwrap();
    assert!(seen.iter().any(|line| line.starts_with("POST /workers ")));
    assert!(seen
        .iter()
        .any(|line| line.starts_with("DELETE /workers/wid-c ")));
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
    let admin_starts = starts.clone();
    let admin_need = Arc::clone(&need_lines);
    let admin_count = Arc::clone(&count);
    let admin_flip = Arc::clone(&flip_on_read);
    let admin_addr = writing(move |_| {
        if started_lines(&admin_starts) < admin_need.load(Ordering::SeqCst) {
            return String::new();
        }
        let n = admin_count.load(Ordering::SeqCst);
        if admin_flip.swap(false, Ordering::SeqCst) {
            admin_need.store(2, Ordering::SeqCst);
            admin_count.store(0, Ordering::SeqCst);
        }
        ok(&json!({ "workers": [{ "worker": listener, "requests": n }] }).to_string())
    });
    let admin_port = port_of(&admin_addr);

    let worker_url = format!("http://{HOST}:{worker_port}");
    let listed_url = worker_url.clone();
    let gateway_addr = serving(
        move |_| json!({ "workers": [{ "id": "wid-a", "url": listed_url, "is_healthy": true }] }),
    );

    let script = format!("echo started >> '{}'\nexec sleep 60", starts.display());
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
    .unwrap();

    // Wait for the first stand-in to append its start line before restarting.
    let worker = bed.workers[0].clone();
    bed.wait_worker(&worker, Instant::now() + START_TIMEOUT)
        .await
        .unwrap();
    let client = http::client().unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 3);

    flip_on_read.store(true, Ordering::SeqCst);
    bed.restart_worker("a").await.unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 3);

    // Simulate the fresh mock worker receiving 2 more requests after restart.
    count.store(2, Ordering::SeqCst);
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 5);
    assert_eq!(bed.workers[0].url, worker_url);
    assert_eq!(started_lines(&starts), 2);
    bed.stop().await;
}
