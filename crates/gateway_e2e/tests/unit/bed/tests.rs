use std::collections::BTreeSet;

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
