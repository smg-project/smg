use std::{
    collections::BTreeSet,
    io::{Read, Write},
    thread,
};

use serde_json::json;

use super::*;

/// A bed of named workers at the given addresses, with no program behind
/// it: what a test of the script's or the checks' own logic needs.
pub(crate) fn bed_of(workers: &[(&str, &str)]) -> Bed {
    Bed {
        gateway: "http://127.0.0.1:1".to_string(),
        metrics: "http://127.0.0.1:2/metrics".to_string(),
        workers: workers
            .iter()
            .map(|(name, url)| Worker {
                name: (*name).to_string(),
                url: (*url).to_string(),
                admin: String::new(),
                listener: String::new(),
            })
            .collect(),
        programs: Vec::new(),
    }
}

/// Gives the bed's worker `name` an admin API at `admin`, which calls the
/// worker `listener`.
pub(crate) fn with_admin(bed: &mut Bed, name: &str, admin: &str, listener: &str) {
    let worker = bed
        .workers
        .iter_mut()
        .find(|worker| worker.name == name)
        .unwrap();
    worker.admin = admin.to_string();
    worker.listener = listener.to_string();
}

/// A server on a loopback port that answers every request with status 200
/// and the JSON body `answer` gives for the request's number, from 0. It
/// serves until the test's process ends. Its address is returned.
pub(crate) fn serving(answer: impl Fn(usize) -> Value + Send + 'static) -> String {
    let listener = TcpListener::bind((HOST, 0)).unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for (number, stream) in listener.incoming().enumerate() {
            let mut stream = stream.unwrap();
            // A request to one of a program's own routes is small: one read
            // takes all of it.
            let mut request = [0_u8; 4096];
            let _ = stream.read(&mut request);
            let body = answer(number).to_string();
            let answer = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(answer.as_bytes());
        }
    });
    address
}

/// The gateway's worker list, in the shape the gateway answers it.
fn worker_list() -> Value {
    json!({
        "workers": [
            {
                "id": "a", "url": "http://127.0.0.1:7001", "is_healthy": true, "load": 0,
                "engine_load": { "dp_rank_count": 2, "loads": [
                    { "dp_rank": 0, "num_running_reqs": 1, "num_waiting_reqs": 3 },
                    { "dp_rank": 1, "num_running_reqs": 2, "num_waiting_reqs": 4 },
                ] },
            },
            { "id": "b", "url": "http://127.0.0.1:7002", "is_healthy": false, "load": 0 },
        ],
        "total": 2,
        "stats": { "prefill_count": 0, "decode_count": 0, "regular_count": 2 },
    })
}

#[test]
fn the_healthy_workers_of_the_gateways_list_are_counted() {
    assert_eq!(healthy_workers(&worker_list().to_string()), 1);
    assert_eq!(healthy_workers("{}"), 0);
    assert_eq!(healthy_workers("not JSON"), 0);
}

#[test]
fn a_workers_load_is_the_sum_over_the_ranks_of_its_last_report() {
    let list = worker_list();
    assert_eq!(
        load_of(&list, "http://127.0.0.1:7001"),
        Some(Load {
            running: 3,
            waiting: 7
        })
    );
    // A worker the gateway has read no report of, and a worker it does not list.
    assert_eq!(load_of(&list, "http://127.0.0.1:7002"), None);
    assert_eq!(load_of(&list, "http://127.0.0.1:7003"), None);
}

#[test]
fn a_routed_address_names_its_worker() {
    let bed = bed_of(&[
        ("idle", "http://127.0.0.1:7001"),
        ("busy", "http://127.0.0.1:7002"),
    ]);
    assert_eq!(bed.name_of("http://127.0.0.1:7002"), Some("busy"));
    assert_eq!(bed.name_of("http://127.0.0.1:7001/"), Some("idle"));
    assert_eq!(bed.name_of("http://127.0.0.1:7009"), None);
    assert_eq!(bed.worker("idle").unwrap().url, "http://127.0.0.1:7001");
    assert!(bed.worker("gone").is_err());
}

#[test]
fn free_ports_are_each_a_different_one() {
    let ports = free_ports(8).unwrap();
    let different: BTreeSet<u16> = ports.iter().copied().collect();
    assert_eq!(different.len(), 8);
    assert!(ports.iter().all(|port| *port != 0));
}

#[tokio::test]
async fn a_program_that_ended_is_named_with_the_end_of_its_log() {
    let dir = tempfile::tempdir().unwrap();
    // A program that ends at once, and thirty lines in its log.
    let mut bed = bed_of(&[]);
    bed.spawn("gateway".to_string(), Command::new("true"), dir.path())
        .unwrap();
    let lines: Vec<String> = (1..=30).map(|n| format!("line {n}")).collect();
    fs::write(dir.path().join("gateway.log"), lines.join("\n")).unwrap();
    bed.programs[0].child.wait().await.unwrap();
    let ended = format!("{:#}", bed.all_alive().unwrap_err());
    assert!(ended.starts_with("gateway ended: "), "{ended}");
    assert!(
        ended.contains("line 30") && ended.contains("line 11"),
        "{ended}"
    );
    assert!(!ended.contains("line 10\n"), "{ended}");

    // A program that runs is alive, until the bed stops it.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, dir.path())
        .unwrap();
    bed.all_alive().unwrap();
    assert!(dir.path().join("worker-a.log").is_file());
    bed.stop().await;
}

#[tokio::test]
async fn a_program_that_lives_on_without_its_port_ends_the_wait_at_once() {
    let dir = tempfile::tempdir().unwrap();
    // A program that runs on, and whose log says its port was taken.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, dir.path())
        .unwrap();
    fs::write(
        dir.path().join("worker-a.log"),
        "admin bind 127.0.0.1:7 failed: Address already in use (os error 98)\n",
    )
    .unwrap();
    // Nothing answers at the address: without the log's line the wait
    // would last the bed's whole time to come up.
    let client = http::client().unwrap();
    let start = Instant::now();
    let waited = bed
        .until_ready(&client, "http://127.0.0.1:1/admin/health", |_| true)
        .await;
    let taken = format!("{:#}", waited.unwrap_err());
    assert!(
        taken.starts_with("worker-a found a port taken (Address already in use)"),
        "{taken}"
    );
    assert!(start.elapsed() < START_TIMEOUT / 2, "{:?}", start.elapsed());
    bed.stop().await;
}
