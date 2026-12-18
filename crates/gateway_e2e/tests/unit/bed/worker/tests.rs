use super::*;
use crate::bed::tests::bed_of;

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
fn a_mock_workers_command_binds_it_to_loopback() {
    let worker = cell::Worker {
        name: "only".to_string(),
        args: vec!["--engine".to_string(), "realistic".to_string()],
        wire: None,
        role: None,
        ranks: None,
        provider: None,
        joins: None,
    };
    let command = mock_worker(Path::new("mock"), &worker, (7001, 7002));
    let words: Vec<String> = command
        .as_std()
        .get_args()
        .map(|word| word.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        words,
        [
            "--host",
            HOST,
            "--http-base-port",
            "7001",
            "--http-count",
            "1",
            "--admin-port",
            "7002",
            "--engine",
            "realistic"
        ]
    );
}

#[test]
fn a_grpc_worker_opens_its_grpc_port_alone_and_is_named_by_it() {
    let worker = cell::Worker {
        name: "only".to_string(),
        args: Vec::new(),
        wire: Some(Some(cell::Wire::Grpc)),
        role: None,
        ranks: None,
        provider: None,
        joins: None,
    };
    let command = mock_worker(Path::new("mock"), &worker, (7001, 7002));
    let words: Vec<String> = command
        .as_std()
        .get_args()
        .map(|word| word.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        words,
        [
            "--host",
            HOST,
            "--http-count",
            "0",
            "--grpc-base-port",
            "7001",
            "--grpc-count",
            "1",
            "--tokenizer",
            TOKENIZER,
            "--admin-port",
            "7002"
        ]
    );
    assert_eq!(scheme(&worker), "grpc");
}
