use std::path::Path;

use super::*;
use crate::testing::TestHost;

fn parse(json: &str, roles: Roles) -> Result<Vec<DiscoveredWorker>, String> {
    parse_manifest(json.as_bytes(), roles)
}

fn parse_err(json: &str, roles: Roles) -> String {
    match parse(json, roles) {
        Ok(workers) => panic!("expected a rejection, parsed {workers:?}"),
        Err(reason) => reason,
    }
}

fn manifest(workers: &str) -> String {
    format!(r#"{{"version": 1, "workers": [{workers}]}}"#)
}

#[test]
fn every_field_reaches_the_record() {
    let workers = parse(
        &manifest(
            r#"{"id": "prefill-a", "url": "10.0.0.22:8000", "worker_type": "prefill",
                    "bootstrap_port": 8998, "model_id": "llama", "kv_connector": "MooncakeConnector",
                    "kv_role": "kv_producer", "kv_engine_id": "engine-a"}"#,
        ),
        Roles::PrefillDecode,
    )
    .unwrap();
    assert_eq!(workers.len(), 1);
    let worker = &workers[0];
    assert_eq!(worker.discovery_id, "prefill-a");
    assert_eq!(worker.endpoint.render(), "10.0.0.22:8000");
    assert_eq!(worker.worker_type, WorkerType::Prefill);
    assert_eq!(worker.bootstrap_port, Some(8998));
    assert_eq!(worker.model_id_override.as_deref(), Some("llama"));
    assert_eq!(worker.kv_connector.as_deref(), Some("MooncakeConnector"));
    assert_eq!(worker.kv_role.as_deref(), Some("kv_producer"));
    assert_eq!(worker.kv_engine_id.as_deref(), Some("engine-a"));
    assert!(worker.compat_labels.is_empty());
}

#[test]
fn all_worker_types_and_endpoint_forms_parse() {
    let workers = parse(
        &manifest(
            r#"{"url": "10.0.0.21:8000", "worker_type": "encode", "bootstrap_port": 8998},
                   {"url": "[2001:db8::1]:8000", "worker_type": "prefill"},
                   {"url": "grpc://decode.internal:9000", "worker_type": "decode"},
                   {"url": "ipc:///tmp/engine.sock", "worker_type": "decode"}"#,
        ),
        Roles::EncodePrefillDecode,
    )
    .unwrap();
    let types: Vec<WorkerType> = workers.iter().map(|w| w.worker_type).collect();
    assert_eq!(
        types,
        [
            WorkerType::Encode,
            WorkerType::Prefill,
            WorkerType::Decode,
            WorkerType::Decode
        ]
    );
}

#[test]
fn an_empty_fleet_is_valid() {
    assert!(parse(&manifest(""), Roles::Regular).unwrap().is_empty());
}

#[test]
fn a_missing_id_defaults_to_the_redacted_endpoint() {
    let workers = parse(
        &manifest(r#"{"url": "http://admin:hunter2@10.0.0.11:8000"}"#),
        Roles::Regular,
    )
    .unwrap();
    assert_eq!(workers[0].discovery_id, "http://***@10.0.0.11:8000");
}

#[test]
fn regular_routing_defaults_the_worker_type() {
    let workers = parse(&manifest(r#"{"url": "10.0.0.11:8000"}"#), Roles::Regular).unwrap();
    assert_eq!(workers[0].worker_type, WorkerType::Regular);
}

#[test]
fn malformed_manifests_are_rejected_with_the_reason() {
    let cases: [(&str, String, Roles, &str); 18] = [
        ("bad JSON", "{".to_string(), Roles::Regular, "EOF"),
        (
            "missing version",
            r#"{"workers": []}"#.to_string(),
            Roles::Regular,
            "missing field `version`",
        ),
        (
            "unsupported version",
            r#"{"version": 2, "workers": []}"#.to_string(),
            Roles::Regular,
            "unsupported version 2",
        ),
        (
            "unknown top-level field",
            r#"{"version": 1, "workers": [], "worker": []}"#.to_string(),
            Roles::Regular,
            "unknown field `worker`",
        ),
        (
            "misspelled worker field",
            manifest(r#"{"url": "10.0.0.11:8000", "worker_typ": "regular"}"#),
            Roles::Regular,
            "unknown field `worker_typ`",
        ),
        (
            "unknown worker type",
            manifest(r#"{"url": "10.0.0.11:8000", "worker_type": "router"}"#),
            Roles::Regular,
            "unknown variant `router`",
        ),
        (
            "type the routing mode does not use",
            manifest(r#"{"url": "10.0.0.11:8000", "worker_type": "prefill"}"#),
            Roles::Regular,
            "'prefill' is not used in regular routing",
        ),
        (
            "encode in prefill-decode routing",
            manifest(r#"{"url": "10.0.0.11:8000", "worker_type": "encode"}"#),
            Roles::PrefillDecode,
            "'encode' is not used in prefill-decode routing",
        ),
        (
            "no type in disaggregated routing",
            manifest(r#"{"url": "10.0.0.11:8000"}"#),
            Roles::PrefillDecode,
            "worker_type is required in prefill-decode routing",
        ),
        (
            "bootstrap port 0",
            manifest(r#"{"url": "10.0.0.11:8000", "worker_type": "prefill", "bootstrap_port": 0}"#),
            Roles::PrefillDecode,
            "bootstrap_port must be between 1 and 65535",
        ),
        (
            "bootstrap port on a decode worker",
            manifest(
                r#"{"url": "10.0.0.11:8000", "worker_type": "decode", "bootstrap_port": 8998}"#,
            ),
            Roles::PrefillDecode,
            "bootstrap_port applies only to encode and prefill workers, not decode",
        ),
        (
            "rank suffix",
            manifest(r#"{"url": "10.0.0.11:8000@1"}"#),
            Roles::Regular,
            "the gateway reads them as a rank suffix",
        ),
        (
            "unparsable url",
            manifest(r#"{"url": "10.0.0.11:http"}"#),
            Roles::Regular,
            "workers[0]: invalid url",
        ),
        (
            "empty id",
            manifest(r#"{"id": "", "url": "10.0.0.11:8000"}"#),
            Roles::Regular,
            "id must not be empty",
        ),
        (
            "duplicate id",
            manifest(
                r#"{"id": "a", "url": "10.0.0.11:8000"}, {"id": "a", "url": "10.0.0.12:8000"}"#,
            ),
            Roles::Regular,
            "workers[1]: duplicate id 'a'",
        ),
        (
            "the same id-less entry twice",
            manifest(r#"{"url": "10.0.0.11:8000"}, {"url": "10.0.0.11:8000"}"#),
            Roles::Regular,
            "workers[1]: duplicate id '10.0.0.11:8000'",
        ),
        (
            "two id-less entries at one address that differ only in their credentials",
            manifest(
                r#"{"url": "http://alice:x@10.0.0.11:8000"}, {"url": "http://bob:y@10.0.0.11:8000"}"#,
            ),
            Roles::Regular,
            "workers[1]: duplicate id 'http://***@10.0.0.11:8000' (the default id, the address \
                 with its userinfo masked; set an explicit id)",
        ),
        (
            "two spellings of one endpoint",
            manifest(
                r#"{"id": "a", "url": "10.0.0.11:8000"}, {"id": "b", "url": "http://10.0.0.11:8000"}"#,
            ),
            Roles::Regular,
            "'b' and 'a' name the same endpoint",
        ),
    ];
    for (case, json, roles, expected) in cases {
        let reason = parse_err(&json, roles);
        assert!(
            reason.contains(expected),
            "{case}: expected '{expected}' in '{reason}'"
        );
    }
    // Exact: the plain duplicate carries no default-id hint (the table's
    // `contains` would accept the hint's longer message as well).
    assert_eq!(
        parse_err(
            &manifest(r#"{"url": "10.0.0.11:8000"}, {"url": "10.0.0.11:8000"}"#),
            Roles::Regular,
        ),
        "workers[1]: duplicate id '10.0.0.11:8000'",
    );
}

#[test]
fn an_address_the_worker_url_door_refuses_is_refused_with_no_part_named() {
    let entry = |url: &str| manifest(&format!(r#"{{"url": "{url}"}}"#));
    for url in [
        "http://adm1n:s3cret@2130706433/",
        "http://adm1n:s3cret@2130706433",
        "http://adm1n:s3cret@99999999999",
        "adm1n:s3cret@2130706433/",
        "adm1n:s3cret@2130706433",
        "http://s3cret@2130706433",
    ] {
        let reason = parse_err(&entry(url), Roles::Regular);
        assert!(
            reason.starts_with("workers[0]: invalid url: "),
            "{url}: {reason}"
        );
        for part in ["adm1n", "s3cret", "2130706433", "99999999999"] {
            assert!(
                !reason.contains(part),
                "{url}: the refusal names '{part}': {reason}"
            );
        }
    }
    assert_eq!(
        parse_err(&entry("http://adm1n:s3cret@2130706433"), Roles::Regular),
        "workers[0]: invalid url: the gateway cannot read this address as a host and a port, \
             though a URL client can: write it as scheme://host:port, with a port from 1 to 65535",
    );

    for (url, stored) in [
        (
            "http://adm1n:s3cret@10.0.0.11:8000",
            "http://adm1n:s3cret@10.0.0.11:8000",
        ),
        ("http://10.0.0.11:8000", "http://10.0.0.11:8000"),
        ("HTTP://10.0.0.11:8000", "http://10.0.0.11:8000"),
        ("adm1n:s3cret@10.0.0.11:8000", "adm1n:s3cret@10.0.0.11:8000"),
        (" 10.0.0.11:8000 ", "10.0.0.11:8000"),
    ] {
        let workers = parse(&entry(url), Roles::Regular).unwrap();
        assert_eq!(workers[0].endpoint.render(), stored, "{url}");
    }
}

#[test]
fn an_address_the_door_refuses_as_it_is_kept_is_refused_with_no_part_named() {
    let entry = |url: &str| manifest(&format!(r#"{{"url": "{url}"}}"#));
    for (url, reason) in [
        (
            "grpc://s3cret-token@2130706433/",
            "the gateway reads them as a rank suffix",
        ),
        (
            "GRPC://s3cret-token@2130706433//",
            "the gateway reads them as a rank suffix",
        ),
        (
            "grpc://adm1n:s3cret@2130706433/",
            "the gateway cannot read this address as a host and a port",
        ),
        (
            "grpc://decode.internal\u{a0}/",
            "the address reads two ways",
        ),
        ("tcp://decode.internal\u{a0}/", "the address reads two ways"),
    ] {
        let refusal = parse_err(&entry(url), Roles::Regular);
        assert!(
            refusal.starts_with("workers[0]: invalid url: ") && refusal.contains(reason),
            "{url}: {refusal}"
        );
        for part in ["adm1n", "s3cret", "2130706433", "decode"] {
            assert!(
                !refusal.contains(part),
                "{url}: the refusal names '{part}': {refusal}"
            );
        }
    }

    for (url, stored) in [
        (
            "grpc://decode.internal:9000/",
            "grpc://decode.internal:9000",
        ),
        (
            "grpc://adm1n:s3cret@10.0.0.11:9000/",
            "grpc://adm1n:s3cret@10.0.0.11:9000",
        ),
        ("http://10.0.0.11:8000/", "http://10.0.0.11:8000"),
        ("tcp://10.0.0.11:5555/", "tcp://10.0.0.11:5555"),
    ] {
        let workers = parse(&entry(url), Roles::Regular).unwrap();
        assert_eq!(workers[0].endpoint.render(), stored, "{url}");
    }
}

#[test]
fn a_scheme_is_read_at_the_start_of_a_listed_address_alone() {
    let entry = |url: &str| manifest(&format!(r#"{{"url": "{url}"}}"#));
    for url in [
        "10.0.0.11:8000/a://b",
        "10.0.0.11:8000/proxy/http://backend:9000",
        "decode.internal:8000/v1?next=http://x",
        "adm1n:s3cret@10.0.0.11:8000/a://b",
        "http://10.0.0.11:8000/a://b",
    ] {
        let workers = parse(&entry(url), Roles::Regular).unwrap();
        assert_eq!(workers[0].endpoint.render(), url, "{url}");
    }

    for (url, reason) in [
        (
            "ftp://10.0.0.11:8000",
            "the gateway cannot read this address as a host and a port",
        ),
        (
            "S3CRET.Token+1://10.0.0.11:8000",
            "the gateway cannot read this address as a host and a port",
        ),
        (
            "adm1n:s3cr://et@10.0.0.11:8000",
            "Invalid URL format: invalid port number",
        ),
    ] {
        let refusal = parse_err(&entry(url), Roles::Regular);
        assert!(
            refusal.starts_with("workers[0]: invalid url: ") && refusal.contains(reason),
            "{url}: {refusal}"
        );
        let lowered = refusal.to_ascii_lowercase();
        for part in ["ftp", "s3cr", "token", "adm1n", "10.0.0.11"] {
            assert!(
                !lowered.contains(part),
                "{url}: the refusal names '{part}': {refusal}"
            );
        }
    }
}

#[test]
fn modes_without_worker_pools_cannot_use_file_discovery() {
    assert!(
        FileProviderConfig::new(PathBuf::from("w.json"), Duration::from_secs(1), None).is_err()
    );
}

#[tokio::test]
async fn an_absent_manifest_is_unreadable_not_empty() {
    let dir = tempfile::tempdir().unwrap();
    let config = FileProviderConfig::new(
        dir.path().join("workers.json"),
        Duration::from_secs(1),
        Some(Roles::Regular),
    )
    .unwrap();
    let err = read_manifest(
        &config,
        DoorSettings::default(),
        TestHost::without_a_queue().as_ref(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ManifestError::Unreadable { .. }), "{err}");
    assert_eq!(err.metric_reason(), series::SNAPSHOT_ERROR_UNREADABLE);
}

fn discovery(path: &Path) -> FileDiscovery {
    discovery_checking_every(path, Duration::from_secs(60))
}

fn discovery_checking_every(path: &Path, check_interval: Duration) -> FileDiscovery {
    let config =
        FileProviderConfig::new(path.to_path_buf(), check_interval, Some(Roles::Regular)).unwrap();
    FileDiscovery::new(config, TestHost::without_a_queue())
}

fn listed(discovery: &FileDiscovery) -> Option<Vec<String>> {
    discovery.last_good.desired().map(|desired| {
        desired
            .workers
            .values()
            .map(|worker| worker.endpoint.render())
            .collect()
    })
}

#[tokio::test]
async fn a_failed_read_keeps_the_last_good_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workers.json");
    let mut discovery = discovery(&path);

    discovery.reread().await;
    assert_eq!(listed(&discovery), None, "nothing read yet");

    std::fs::write(&path, manifest(r#"{"url": "10.0.0.11:8000"}"#)).unwrap();
    discovery.reread().await;
    assert_eq!(listed(&discovery), Some(vec!["10.0.0.11:8000".to_string()]));

    std::fs::write(&path, "{").unwrap();
    discovery.reread().await;
    assert_eq!(
        listed(&discovery),
        Some(vec!["10.0.0.11:8000".to_string()]),
        "a half-written manifest replaced the snapshot"
    );

    std::fs::remove_file(&path).unwrap();
    discovery.reread().await;
    assert_eq!(
        listed(&discovery),
        Some(vec!["10.0.0.11:8000".to_string()]),
        "a missing manifest replaced the snapshot"
    );

    std::fs::write(&path, manifest("")).unwrap();
    discovery.reread().await;
    assert_eq!(listed(&discovery), Some(vec![]), "an empty fleet is valid");
}

#[tokio::test]
#[tracing_test::traced_test]
async fn one_entry_the_door_refuses_refuses_its_manifest_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workers.json");
    let mut discovery = discovery(&path);
    for (refused, reason) in [
        (
            "grpcs://127.0.0.1:9000",
            "grpcs:// workers are not supported",
        ),
        (
            "tcp://adm1n:s3cret@127.0.0.1:31000",
            "a tcp:// worker URL takes no userinfo",
        ),
    ] {
        let workers = format!(r#"{{"url": "10.0.0.11:8000"}}, {{"url": "{refused}"}}"#);
        std::fs::write(&path, manifest(&workers)).unwrap();
        discovery.reread().await;
        assert_eq!(listed(&discovery), None, "{refused}: a worker is listed");
        assert!(
            logs_contain(&format!("workers[1]: invalid url: {reason}")),
            "{refused}: no warning names the entry and the door's reason"
        );
    }
    for part in ["adm1n", "s3cret", "127.0.0.1"] {
        assert!(!logs_contain(part), "a line names '{part}'");
    }
}

#[tokio::test]
async fn grpcs_entries_are_accepted_when_host_supports_grpcs() {
    use smg_worker::{
        identity::basic::Worker,
        jobs::WorkerJobs,
        registry::{WorkerId, WorkerOrigin},
        worker::WorkerSpec,
    };

    struct GrpcsHost(Arc<TestHost>);

    impl DiscoveryHost for GrpcsHost {
        fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
            self.0.workers()
        }

        fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
            self.0.origin_of(worker_id)
        }

        fn stamp(&self, spec: &mut WorkerSpec) {
            self.0.stamp(spec);
            spec.api_key = None;
        }

        fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
            self.0.jobs()
        }

        fn supports_grpcs(&self) -> bool {
            true
        }
    }

    let raw = br#"{"version": 1, "workers": [{"url": "grpcs://127.0.0.1:9000"}]}"#;
    let err = parse_manifest(raw, Roles::Regular).unwrap_err();
    assert!(err.contains("grpcs:// workers are not supported"), "{err}");

    let workers = parse_manifest_under(
        raw,
        Roles::Regular,
        DoorSettings::default().with_grpcs(true),
        |_| {},
    )
    .unwrap();
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].endpoint.render(), "grpcs://127.0.0.1:9000");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workers.json");
    std::fs::write(&path, raw).unwrap();
    let config =
        FileProviderConfig::new(path, Duration::from_secs(60), Some(Roles::Regular)).unwrap();
    let mut discovery =
        FileDiscovery::new(config, Arc::new(GrpcsHost(TestHost::without_a_queue())));
    discovery.reread().await;
    assert_eq!(
        listed(&discovery),
        Some(vec!["grpcs://127.0.0.1:9000".to_string()])
    );
}

#[tokio::test]
async fn keyed_host_rejects_grpcs_manifest_and_keeps_last_good_snapshot() {
    use smg_worker::{
        identity::{basic::Worker, metadata::KEYED_GRPC_NEEDS_TLS},
        jobs::WorkerJobs,
        registry::{WorkerId, WorkerOrigin},
        worker::WorkerSpec,
    };

    struct KeyedGrpcsHost(Arc<TestHost>);

    impl DiscoveryHost for KeyedGrpcsHost {
        fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
            self.0.workers()
        }

        fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
            self.0.origin_of(worker_id)
        }

        fn stamp(&self, spec: &mut WorkerSpec) {
            self.0.stamp(spec);
        }

        fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
            self.0.jobs()
        }

        fn supports_grpcs(&self) -> bool {
            true
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workers.json");
    std::fs::write(&path, manifest(r#"{"url": "http://127.0.0.1:8000"}"#)).unwrap();
    let config =
        FileProviderConfig::new(path.clone(), Duration::from_secs(60), Some(Roles::Regular))
            .unwrap();
    let mut discovery = FileDiscovery::new(
        config,
        Arc::new(KeyedGrpcsHost(TestHost::without_a_queue())),
    );
    discovery.reread().await;
    assert_eq!(
        listed(&discovery),
        Some(vec!["http://127.0.0.1:8000".to_string()])
    );

    let grpcs_raw = manifest(r#"{"url": "grpcs://127.0.0.1:9000"}"#);
    let err = parse_manifest_under(
        grpcs_raw.as_bytes(),
        Roles::Regular,
        DoorSettings::default().with_grpcs(true),
        |spec| spec.api_key = Some("host-key".to_string()),
    )
    .unwrap_err();
    assert!(err.contains(KEYED_GRPC_NEEDS_TLS), "{err}");

    std::fs::write(&path, grpcs_raw).unwrap();
    discovery.reread().await;
    assert_eq!(
        listed(&discovery),
        Some(vec!["http://127.0.0.1:8000".to_string()]),
        "keyed host must reject grpcs:// during manifest validation so the last good snapshot survives ({KEYED_GRPC_NEEDS_TLS})"
    );
}

#[tokio::test]
async fn an_unwatchable_directory_leaves_the_provider_polling() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("smg");
    let mut discovery = discovery(&dir.join("workers.json"));
    let mut timers = Timers::new(discovery.config.check_interval);

    discovery.start_watch(&mut timers);
    assert!(discovery.watch.is_none());
    assert!(discovery.warned, "the failure is logged");
    discovery.start_watch(&mut timers);
    assert!(discovery.watch.is_none());
    assert!(discovery.warned, "a failed retry stays quiet");

    std::fs::create_dir(&dir).unwrap();
    discovery.start_watch(&mut timers);
    assert!(discovery.watch.is_some(), "the directory exists now");
    assert!(!discovery.warned, "the watch starting is logged in turn");
}

#[tokio::test]
async fn a_lost_watch_is_retried_under_a_check_interval_as_short_as_the_retry() {
    for check_interval in [Duration::from_millis(250), REWATCH] {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("smg");
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("workers.json");
        std::fs::write(&path, manifest("")).unwrap();
        let mut discovery = discovery_checking_every(&path, check_interval);
        let mut timers = Timers::new(check_interval);
        discovery.start_watch(&mut timers);
        assert!(discovery.watch.is_some());

        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        let deadline = time::Instant::now() + Duration::from_secs(10);
        while discovery.watch.is_some() {
            assert!(time::Instant::now() < deadline, "the loss was never seen");
            discovery.pass(&mut timers).await;
        }
        assert!(discovery.warned, "polling only, and said so");

        std::fs::create_dir(&dir).unwrap();
        std::fs::write(&path, manifest("")).unwrap();
        let deadline = time::Instant::now() + Duration::from_secs(5);
        while discovery.watch.is_none() && time::Instant::now() < deadline {
            discovery.pass(&mut timers).await;
        }
        assert!(
            discovery.watch.is_some(),
            "the watch was not tried again under a check interval of {check_interval:?}"
        );
        assert!(!discovery.warned, "the watch starting is logged in turn");
    }
}

#[test]
fn an_exported_fleet_parses_back_without_its_credentials() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        identity::basic::{worker_to_info, Worker},
        test_support::BasicWorkerBuilder,
    };

    fn info(worker: BasicWorkerBuilder) -> WorkerInfo {
        let worker: Arc<dyn Worker> = Arc::new(worker.build());
        worker_to_info(&worker)
    }
    let fleet = [
        info(
            BasicWorkerBuilder::new("http://10.0.0.22:8000")
                .worker_type(WorkerType::Prefill)
                .bootstrap_port(Some(8998))
                .kv_connector("MooncakeConnector")
                .kv_role("kv_producer")
                .kv_engine_id("engine-a")
                .model(ModelCard::new("llama")),
        ),
        info(
            BasicWorkerBuilder::new("grpc://decode.internal:9000")
                .worker_type(WorkerType::Decode)
                .model(ModelCard::new("llama")),
        ),
        info(
            BasicWorkerBuilder::new("http://admin:hunter2@10.0.0.23:8001")
                .worker_type(WorkerType::Decode)
                .api_key("s3cr3t"),
        ),
    ];

    let exported = export_manifest(&fleet);
    let text = serde_json::to_string(&exported).unwrap();

    for secret in ["hunter2", "s3cr3t", r#""api_key""#, "admin", r#""id""#] {
        assert!(
            !text.contains(secret),
            "{secret} reached the export: {text}"
        );
    }
    assert_eq!(
        exported.warnings,
        [
            "http://10.0.0.23:8001: url credentials not exported",
            "http://10.0.0.23:8001: api_key not exported"
        ]
    );

    let parsed = parse(&text, Roles::PrefillDecode).unwrap();
    let summary: Vec<_> = parsed
        .iter()
        .map(|w| {
            (
                w.endpoint.render(),
                w.worker_type,
                w.bootstrap_port,
                w.model_id_override.as_deref(),
                w.kv_connector.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        [
            (
                "http://10.0.0.22:8000".to_string(),
                WorkerType::Prefill,
                Some(8998),
                Some("llama"),
                Some("MooncakeConnector"),
            ),
            (
                "grpc://decode.internal:9000".to_string(),
                WorkerType::Decode,
                None,
                Some("llama"),
                None,
            ),
            (
                "http://10.0.0.23:8001".to_string(),
                WorkerType::Decode,
                None,
                None,
                None,
            ),
        ]
    );
    assert_eq!(parsed[0].kv_role.as_deref(), Some("kv_producer"));
    assert_eq!(parsed[0].kv_engine_id.as_deref(), Some("engine-a"));
}

#[test]
fn a_data_parallel_group_exports_as_one_record_at_its_base_address() {
    use smg_worker::{
        identity::basic::{worker_to_info, Worker},
        test_support::BasicWorkerBuilder,
    };

    let fleet: Vec<WorkerInfo> = (0..2)
        .map(|rank| {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://10.0.0.30:8000")
                    .worker_type(WorkerType::Regular)
                    .dp_config(rank, 2)
                    .build(),
            );
            worker_to_info(&worker)
        })
        .collect();

    let exported = export_manifest(&fleet);
    let text = serde_json::to_string(&exported).unwrap();

    assert_eq!(exported.workers.len(), 1, "{text}");
    assert_eq!(exported.workers[0].url, "http://10.0.0.30:8000");
    assert!(exported.workers[0].id.is_none(), "{text}");
    assert!(exported.warnings.is_empty(), "{text}");
    assert_eq!(parse(&text, Roles::Regular).unwrap().len(), 1);
}

#[test]
fn warnings_in_a_manifest_are_read_past() {
    let workers = parse(
        r#"{"version": 1, "workers": [{"url": "10.0.0.5:8000"}], "warnings": ["worker a: api_key not exported"]}"#,
        Roles::Regular,
    )
    .unwrap();
    assert_eq!(workers.len(), 1);
}

#[test]
fn export_manifest_preserves_operator_bootstrap_port_label_without_pinning_discovered() {
    use smg_worker::{
        identity::basic::{worker_to_info, Worker},
        test_support::BasicWorkerBuilder,
    };

    let mut discovered_only_map = HashMap::new();
    discovered_only_map.insert(
        "disaggregation_bootstrap_port".to_string(),
        "8999".to_string(),
    );
    let discovered_only: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.40:8000")
            .worker_type(WorkerType::Prefill)
            .label("disaggregation_bootstrap_port", "8999")
            .discovered_labels(discovered_only_map.clone())
            .build(),
    );
    let operator_override: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.41:8000")
            .worker_type(WorkerType::Prefill)
            .label("disaggregation_bootstrap_port", "9100")
            .discovered_labels(discovered_only_map)
            .build(),
    );
    let static_label: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.42:8000")
            .worker_type(WorkerType::Prefill)
            .label("disaggregation_bootstrap_port", "9200")
            .build(),
    );

    let fleet = [
        worker_to_info(&discovered_only),
        worker_to_info(&operator_override),
        worker_to_info(&static_label),
    ];
    let exported = export_manifest(&fleet);
    let text = serde_json::to_string(&exported).unwrap();
    let parsed = parse(&text, Roles::PrefillDecode).unwrap();
    let ports: Vec<_> = parsed
        .iter()
        .map(|w| (w.endpoint.render(), w.bootstrap_port))
        .collect();
    assert_eq!(
        ports,
        [
            ("http://10.0.0.40:8000".to_string(), None),
            ("http://10.0.0.41:8000".to_string(), Some(9100)),
            ("http://10.0.0.42:8000".to_string(), Some(9200)),
        ]
    );
}
