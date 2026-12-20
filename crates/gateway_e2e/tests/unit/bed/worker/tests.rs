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
    let command = mock_worker(Path::new("mock"), &worker, (7001, 7002), None);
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
    let command = mock_worker(Path::new("mock"), &worker, (7001, 7002), None);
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

#[test]
fn prefill_and_decode_workers_pass_role_and_bootstrap_port() {
    let prefill: cell::Worker = serde_yaml::from_str("{ name: p1, role: prefill }").unwrap();
    let decode: cell::Worker =
        serde_yaml::from_str("{ name: d1, wire: grpc, role: decode }").unwrap();
    let words = |command: Command| -> Vec<String> {
        command
            .as_std()
            .get_args()
            .map(|word| word.to_string_lossy().into_owned())
            .collect()
    };
    assert_eq!(
        words(mock_worker(
            Path::new("mock"),
            &prefill,
            (7001, 7002),
            Some(7003),
        )),
        [
            "--host",
            HOST,
            "--http-base-port",
            "7001",
            "--http-count",
            "1",
            "--worker-type",
            "prefill",
            "--bootstrap-base-port",
            "7003",
            "--admin-port",
            "7002",
        ]
    );
    assert_eq!(
        words(mock_worker(Path::new("mock"), &decode, (7011, 7012), None)),
        [
            "--host",
            HOST,
            "--http-count",
            "0",
            "--grpc-base-port",
            "7011",
            "--grpc-count",
            "1",
            "--tokenizer",
            TOKENIZER,
            "--worker-type",
            "decode",
            "--admin-port",
            "7012",
        ]
    );
}

#[tokio::test]
async fn collect_receipts_reads_every_live_worker_and_reports_the_first_failure() {
    use serde_json::json;

    use crate::{
        bed::tests::{hanging_up, serving, with_admin},
        http,
        receipts::Receipts,
    };

    let mut bed = bed_of(&[
        ("a", "http://127.0.0.1:7001"),
        ("b", "http://127.0.0.1:7002"),
    ]);
    let mut receipts = Receipts::default();
    let id_a = receipts.issue("burst", 0, None, false, None, None);
    let id_b = receipts.issue("burst", 1, None, false, None, None);
    let id_a_copy = id_a.clone();
    let id_b_copy = id_b.clone();
    let admin_a = serving(move |_| {
        json!({
            "records": [{
                "seq": 1,
                "arrived_unix_ns": 100,
                "worker": "http:7001",
                "role": null,
                "request_id": "",
                "x_request_id": id_a_copy,
            }],
            "next": 1
        })
    });
    let admin_b = serving(move |_| {
        json!({
            "records": [{
                "seq": 1,
                "arrived_unix_ns": 200,
                "worker": "http:7002",
                "role": null,
                "request_id": "",
                "x_request_id": id_b_copy,
            }],
            "next": 1
        })
    });
    with_admin(&mut bed, "a", &admin_a, "http:7001");
    with_admin(&mut bed, "b", &admin_b, "http:7002");
    let client = http::client().unwrap();

    let (records, status) = bed.collect_receipts(&client).await;
    status.unwrap();
    receipts.ingest(records);
    assert_eq!(receipts.workers_of(&id_a), ["a"]);
    assert_eq!(receipts.workers_of(&id_b), ["b"]);

    let id_before = receipts.issue("burst", 2, None, false, None, None);
    bed.workers[1].prior_receipts = vec![Receipt {
        worker: "b".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 50,
        request_id: String::new(),
        x_request_id: Some(id_before.clone()),
    }];
    with_admin(&mut bed, "b", &hanging_up(""), "http:7002");
    let (records, status) = bed.collect_receipts(&client).await;
    assert!(status.is_err());
    receipts.ingest(records);
    assert_eq!(receipts.workers_of(&id_a), ["a"]);
    assert_eq!(receipts.workers_of(&id_before), ["b"]);
    assert_eq!(receipts.attempts(&id_b), 0);
}

#[test]
fn encode_worker_passes_role_and_bootstrap_port() {
    let encode: cell::Worker =
        serde_yaml::from_str("{ name: e1, wire: grpc, role: encode }").unwrap();
    let words: Vec<String> = mock_worker(Path::new("mock"), &encode, (7021, 7022), Some(7023))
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
            "7021",
            "--grpc-count",
            "1",
            "--tokenizer",
            TOKENIZER,
            "--worker-type",
            "encode",
            "--bootstrap-base-port",
            "7023",
            "--admin-port",
            "7022",
        ]
    );
}

#[tokio::test]
async fn received_reads_encodes_count_for_encode_workers() {
    use serde_json::json;

    use crate::{
        bed::tests::{serving, with_admin},
        http,
    };

    let mut bed = bed_of(&[("e1", "grpc://127.0.0.1:7021")]);
    bed.workers[0].place.spec.role = Some(Some(cell::Role::Encode));
    let admin = serving(|_| {
        json!({
            "workers": [{ "worker": "grpc:7021", "requests": 0, "encodes": 5 }]
        })
    });
    with_admin(&mut bed, "e1", &admin, "grpc:7021");
    let client = http::client().unwrap();
    assert_eq!(bed.received(&client, &bed.workers[0]).await.unwrap(), 5);
}
