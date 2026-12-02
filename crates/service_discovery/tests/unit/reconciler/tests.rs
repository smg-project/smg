use std::{slice, sync::Arc};

use openai_protocol::worker::{RuntimeType, WorkerStatus, WorkerType};
use smg_worker::{
    identity::endpoint::endpoint_key,
    pd::pairing::{PairingMismatch, PdPairing, PdPairingMode},
    test_support::{assert_metric, render_with_recorder},
};
use tokio::runtime::Builder;

use super::*;
use crate::testing::{Queued, TestHost, STAMPED_API_KEY, STAMPED_ATTEMPTS};

fn key(url: &str) -> EndpointKey {
    endpoint_key(url).expect(url)
}

fn published(url: &str, discovery_id: &str) -> DiscoveredWorker {
    DiscoveredWorker {
        discovery_id: discovery_id.to_string(),
        endpoint: Endpoint::parse_with_rank(url).expect(url).0,
        worker_type: WorkerType::Regular,
        bootstrap_port: None,
        model_id_override: None,
        kv_connector: None,
        kv_role: None,
        kv_engine_id: None,
        pairing_protocol: None,
        transport_tag: None,
        expected_pool_tls_digest: None,
        compat_labels: BTreeMap::new(),
    }
}

fn desired_state_of(workers: &[DiscoveredWorker]) -> DesiredState {
    DesiredState::from_workers(workers.iter().cloned())
}

fn owned(url: &str, discovery_id: &str) -> OwnedWorker {
    owned_rank(url, discovery_id, url, 1)
}

fn owned_rank(url: &str, discovery_id: &str, worker_id: &str, revision: u64) -> OwnedWorker {
    OwnedWorker {
        worker_id: WorkerId::from_string(worker_id.to_string()),
        discovery_id: Some(discovery_id.to_string()),
        spec_hash: Some(published(url, discovery_id).fingerprint()),
        endpoint: Endpoint::parse_with_rank(url).expect(url).0,
        revision,
        drain: Drain::None,
        model_id_unknown: false,
    }
}

#[test]
fn ownership_grouping_uses_the_shared_canonical_key() {
    for spelling in [
        "10.0.0.1:8080",
        "http://10.0.0.1:8080",
        "grpc://10.0.0.1:8080@2",
        "10.0.0.1:8080@0",
        "HTTPS://10.0.0.1:8080",
    ] {
        assert_eq!(key(spelling).as_str(), "10.0.0.1:8080", "{spelling}");
    }
    assert_eq!(key("ipc:///tmp/a@b.sock").as_str(), "/tmp/a@b.sock");
    assert_eq!(key("http://user@host:8080").as_str(), "user@host:8080");
}

#[test]
fn desired_state_keeps_the_first_record_for_an_endpoint() {
    let state = desired_state_of(&[
        published("10.0.0.1:8080", "first"),
        published("http://10.0.0.1:8080", "second"),
    ]);
    assert_eq!(state.workers.len(), 1);
    assert_eq!(state.workers[&key("10.0.0.1:8080")].discovery_id, "first");
}

#[test]
fn test_compute_actions_adds_missing_workers() {
    let desired = desired_state_of(&[
        published("10.0.0.1:8080", "a:8080"),
        published("10.0.0.1:8081", "a:8081"),
    ]);
    let actions = compute_actions(&desired, &[]);
    assert_eq!(actions.add.len(), 2);
    assert!(actions.remove.is_empty());
}

#[test]
fn test_compute_actions_unchanged_instance_is_kept() {
    let desired = desired_state_of(&[published("10.0.0.1:8080", "u1")]);
    let registered = [owned("10.0.0.1:8080", "u1")];
    let actions = compute_actions(&desired, &registered);
    assert!(actions.add.is_empty());
    assert!(actions.remove.is_empty());
}

#[test]
fn test_compute_actions_same_instance_configuration_change_is_updated_in_place() {
    let registered = [owned("10.0.0.1:8080", "u1")];
    for change in [
        |w: &mut DiscoveredWorker| w.kv_connector = Some("NixlConnector".to_string()),
        |w: &mut DiscoveredWorker| w.model_id_override = Some("llama".to_string()),
        |w: &mut DiscoveredWorker| w.kv_engine_id = Some("engine-1".to_string()),
    ] {
        let mut worker = published("10.0.0.1:8080", "u1");
        change(&mut worker);
        let actions = compute_actions(&desired_state_of(&[worker.clone()]), &registered);
        assert!(actions.remove.is_empty(), "{worker:?}");
        assert_eq!(actions.add, vec![worker]);
    }
}

#[test]
fn test_compute_actions_configuration_change_updates_a_dp_group_with_one_add() {
    let registered = [
        owned_rank("10.0.0.1:8080", "u1", "w@0", 4),
        owned_rank("10.0.0.1:8080", "u1", "w@1", 9),
    ];
    let mut worker = published("10.0.0.1:8080", "u1");
    worker.kv_connector = Some("NixlConnector".to_string());
    let actions = compute_actions(&desired_state_of(&[worker]), &registered);
    assert!(actions.remove.is_empty());
    assert_eq!(actions.add.len(), 1);
}

#[test]
fn test_compute_actions_removes_a_stale_registration_beside_a_current_one() {
    let desired = desired_state_of(&[published("grpc://10.0.0.1:8080", "u1")]);
    let registered = [
        owned("grpc://10.0.0.1:8080", "u1"),
        owned("http://10.0.0.1:8080", "u1"),
    ];
    let actions = compute_actions(&desired, &registered);
    assert!(actions.add.is_empty());
    assert_eq!(actions.remove.len(), 1);
    assert_eq!(actions.remove[0].endpoint.render(), "http://10.0.0.1:8080");
}

#[test]
fn test_compute_actions_removes_workers_no_longer_published() {
    let desired = desired_state_of(&[published("10.0.0.1:8080", "u1")]);
    let registered = [owned("10.0.0.1:8080", "u1"), owned("10.0.0.2:8080", "u2")];
    let actions = compute_actions(&desired, &registered);
    assert!(actions.add.is_empty());
    assert_eq!(actions.remove.len(), 1);
    assert_eq!(actions.remove[0].endpoint.key().as_str(), "10.0.0.2:8080");
}

#[test]
fn test_compute_actions_new_instance_at_same_endpoint_is_replaced() {
    let desired = desired_state_of(&[published("10.0.0.1:8080", "new")]);
    let registered = [owned("10.0.0.1:8080", "old")];
    let actions = compute_actions(&desired, &registered);
    assert_eq!(actions.add.len(), 1);
    assert_eq!(actions.add[0].discovery_id, "new");
    assert_eq!(actions.remove.len(), 1);
    assert_eq!(actions.remove[0].discovery_id.as_deref(), Some("old"));
}

#[test]
fn test_compute_actions_dp_ranks_removed_once() {
    let registered = [
        owned_rank("10.0.0.1:8080", "u1", "w@0", 1),
        owned_rank("10.0.0.1:8080", "u1", "w@1", 1),
    ];
    let actions = compute_actions(&DesiredState::default(), &registered);
    assert_eq!(actions.remove.len(), 1);
    assert_eq!(actions.remove[0].endpoint.key().as_str(), "10.0.0.1:8080");
    assert_eq!(actions.remove[0].guards.len(), 2);
    assert!(actions.add.is_empty());
}

#[test]
fn dp_ranks_keep_their_own_revision_when_diverged() {
    let registered = [
        owned_rank("10.0.0.1:8080", "u1", "w@0", 7),
        owned_rank("10.0.0.1:8080", "u1", "w@1", 2),
    ];
    let actions = compute_actions(&DesiredState::default(), &registered);
    assert_eq!(actions.remove.len(), 1, "one job per canonical endpoint");
    let guards: Vec<(&str, u64)> = actions.remove[0]
        .guards
        .iter()
        .map(|(id, revision)| (id.as_str(), *revision))
        .collect();
    assert_eq!(guards, vec![("w@0", 7), ("w@1", 2)]);
}

#[test]
fn diverged_ranks_do_not_collapse_on_equal_revisions() {
    let registered = [
        owned_rank("10.0.0.1:8080", "u1", "w@0", 3),
        owned_rank("10.0.0.1:8080", "u1", "w@1", 3),
        owned_rank("10.0.0.1:8081", "u1", "x@0", 3),
    ];
    let actions = compute_actions(&DesiredState::default(), &registered);
    assert_eq!(actions.remove.len(), 2, "one job per canonical endpoint");
    assert_eq!(actions.remove[0].guards.len(), 2);
    assert_eq!(actions.remove[1].guards.len(), 1);
}

fn register_with_labels(host: &TestHost, url: &str, labels: &[(&str, &str)]) {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::test_support::BasicWorkerBuilder;

    let labels: HashMap<String, String> = labels
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let worker = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .labels(labels)
            .build(),
    );
    host.registry.register(worker).unwrap();
}

#[test]
fn owned_workers_are_scoped_by_provider_label_and_origin() {
    let host = TestHost::without_a_queue();
    register_with_labels(
        &host,
        "http://10.0.0.1:8080",
        &[
            (DISCOVERY_PROVIDER_LABEL, "kubernetes"),
            (DISCOVERY_ID_LABEL, "uid-1:8080"),
        ],
    );
    register_with_labels(
        &host,
        "http://10.0.0.2:8080",
        &[
            (DISCOVERY_PROVIDER_LABEL, "file"),
            (DISCOVERY_ID_LABEL, "f-1"),
        ],
    );
    register_with_labels(&host, "http://10.0.0.3:8080", &[]);

    let owned = owned_workers(&*host, DiscoveryKind::Kubernetes);
    assert_eq!(owned.len(), 1);
    assert_eq!(owned[0].endpoint.key().as_str(), "10.0.0.1:8080");
    assert_eq!(owned[0].discovery_id.as_deref(), Some("uid-1:8080"));
}

#[test]
fn owned_workers_read_back_the_spec_hash() {
    let host = TestHost::without_a_queue();
    let worker = published("10.0.0.1:8080", "uid-1:8080");
    register_with_labels(
        &host,
        "http://10.0.0.1:8080",
        &[
            (DISCOVERY_PROVIDER_LABEL, "kubernetes"),
            (DISCOVERY_ID_LABEL, "uid-1:8080"),
            (DISCOVERY_SPEC_HASH_LABEL, &worker.fingerprint()),
        ],
    );
    let owned = owned_workers(&*host, DiscoveryKind::Kubernetes);
    assert_eq!(owned[0].spec_hash, Some(worker.fingerprint()));

    let actions = compute_actions(&desired_state_of(&[worker]), &owned);
    assert!(actions.add.is_empty());
    assert!(actions.remove.is_empty());
}

#[tokio::test]
async fn a_worker_listed_again_while_it_drains_is_registered_again() {
    let (host, jobs) = TestHost::recording();
    let worker = published("10.0.0.1:8080", "f-1");
    register_with_labels(
        &host,
        "http://10.0.0.1:8080",
        &[
            (DISCOVERY_PROVIDER_LABEL, "file"),
            (DISCOVERY_ID_LABEL, "f-1"),
            (DISCOVERY_SPEC_HASH_LABEL, &worker.fingerprint()),
        ],
    );
    for registered in host.registry.get_all() {
        registered.set_status(WorkerStatus::Draining);
    }
    jobs.hold_for_another_job("10.0.0.1:8080");
    let desired = desired_state_of(&[worker]);

    reconcile(&desired, DiscoveryKind::File, &*host, time::Instant::now()).await;
    assert!(matches!(jobs.queued().as_slice(), [Queued::Add { .. }]));

    jobs.hold_for_another_job("http://10.0.0.1:8080");
    reconcile(&desired, DiscoveryKind::File, &*host, time::Instant::now()).await;
    assert_eq!(jobs.queued().len(), 1);

    let mut marked = owned_rank("10.0.0.1:8080", "f-1", "w@0", 4);
    marked.drain = Drain::Reclaimable;
    let mut ranks = [marked, owned_rank("10.0.0.1:8080", "f-1", "w@1", 9)];
    let actions = compute_actions(&desired, &ranks);
    assert!(actions.remove.is_empty());
    assert_eq!(actions.add.len(), 1);

    ranks[1].drain = Drain::Final;
    let actions = compute_actions(&desired, &ranks);
    assert!(actions.remove.is_empty());
    assert!(actions.add.is_empty());
}

#[test]
fn an_owned_worker_without_a_spec_hash_is_updated_in_place() {
    let host = TestHost::without_a_queue();
    register_with_labels(
        &host,
        "http://10.0.0.1:8080",
        &[
            (DISCOVERY_PROVIDER_LABEL, "kubernetes"),
            (DISCOVERY_ID_LABEL, "uid-1:8080"),
        ],
    );
    let owned = owned_workers(&*host, DiscoveryKind::Kubernetes);
    assert_eq!(owned[0].spec_hash, None);

    let desired = desired_state_of(&[published("10.0.0.1:8080", "uid-1:8080")]);
    let actions = compute_actions(&desired, &owned);
    assert!(actions.remove.is_empty());
    assert_eq!(actions.add.len(), 1);
}

#[test]
fn an_owned_worker_without_an_id_is_replaced() {
    let host = TestHost::without_a_queue();
    register_with_labels(
        &host,
        "http://10.0.0.1:8080",
        &[(DISCOVERY_PROVIDER_LABEL, "kubernetes")],
    );
    let owned = owned_workers(&*host, DiscoveryKind::Kubernetes);
    assert_eq!(owned[0].discovery_id, None);

    let desired = desired_state_of(&[published("10.0.0.1:8080", "uid-1:8080")]);
    let actions = compute_actions(&desired, &owned);
    assert_eq!(actions.remove.len(), 1);
    assert_eq!(actions.add.len(), 1);
}

#[test]
fn an_empty_published_id_does_not_match_a_missing_label() {
    let host = TestHost::without_a_queue();
    register_with_labels(
        &host,
        "http://10.0.0.1:8080",
        &[(DISCOVERY_PROVIDER_LABEL, "kubernetes")],
    );
    let owned = owned_workers(&*host, DiscoveryKind::Kubernetes);

    let desired = desired_state_of(&[published("10.0.0.1:8080", "")]);
    let actions = compute_actions(&desired, &owned);
    assert_eq!(actions.remove.len(), 1, "the unlabelled worker is replaced");
    assert_eq!(actions.add.len(), 1);
}

#[test]
fn owned_workers_exclude_mesh_imported_workers() {
    let host = TestHost::without_a_queue();

    let mut spec = WorkerSpec::new("http://10.0.0.3:8080");
    spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        "kubernetes".to_string(),
    );
    let state = smg_worker::registry::RemoteWorkerState {
        worker_id: "peer-w1".to_string(),
        model_id: "m".to_string(),
        url: "http://10.0.0.3:8080".to_string(),
        health: true,
        version: 0,
        spec: serde_json::to_vec(&spec).unwrap(),
    };
    host.registry.on_remote_worker_state(&state);
    assert!(host.registry.get_by_url("http://10.0.0.3:8080").is_some());

    assert!(owned_workers(&*host, DiscoveryKind::Kubernetes).is_empty());
}

#[test]
fn workers_of_different_pairing_protocols_never_pair_under_strict_mode() {
    let host = TestHost::without_a_queue();
    let pairing = |url: &str, worker_type: WorkerType, protocol: Option<&str>| {
        let worker = DiscoveredWorker {
            worker_type,
            kv_connector: Some("NixlConnector".to_string()),
            pairing_protocol: protocol.map(str::to_string),
            ..published(url, url)
        };
        let mut spec = build_worker_spec(&worker, DiscoveryKind::Kubernetes, &*host);
        // As registration completes the spec: the runtime its probe detects.
        spec.runtime_type = RuntimeType::Vllm;
        PdPairing::derive(&spec)
    };
    let prefill = |protocol| pairing("10.0.1.1:8080", WorkerType::Prefill, protocol);
    let decode = |protocol| pairing("10.0.2.1:8080", WorkerType::Decode, protocol);
    let strict = PdPairingMode::Strict;

    for same in ["v1", "v2"] {
        let (prefill, decode) = (prefill(Some(same)), decode(Some(same)));
        assert_eq!(prefill.mismatch(&decode, strict), None, "{same}");
    }
    for (old, new) in [("v1", "v2"), ("v2", "v1")] {
        let (prefill, decode) = (prefill(Some(old)), decode(Some(new)));
        assert_eq!(
            prefill.mismatch(&decode, strict),
            Some(PairingMismatch::Explicit),
            "a prefill of {old} and a decode of {new}"
        );
    }
    assert_eq!(prefill(None).mismatch(&decode(None), strict), None);
}

#[test]
fn build_worker_spec_carries_the_record_and_stamps_provenance() {
    let host = TestHost::without_a_queue();
    let worker = DiscoveredWorker {
        worker_type: WorkerType::Prefill,
        bootstrap_port: Some(9080),
        model_id_override: Some("llama".to_string()),
        kv_connector: Some("MooncakeConnector".to_string()),
        kv_role: Some("kv_producer".to_string()),
        kv_engine_id: Some("engine-1".to_string()),
        pairing_protocol: Some("rollout-7".to_string()),
        ..published("10.0.0.1:8081", "uid-1:8081")
    };
    let spec = build_worker_spec(&worker, DiscoveryKind::Kubernetes, &*host);

    assert_eq!(spec.url, "10.0.0.1:8081");
    assert_eq!(spec.worker_type, WorkerType::Prefill);
    assert_eq!(spec.bootstrap_port, Some(9080));
    assert_eq!(spec.kv_connector.as_deref(), Some("MooncakeConnector"));
    assert_eq!(spec.kv_role.as_deref(), Some("kv_producer"));
    assert_eq!(spec.kv_engine_id.as_deref(), Some("engine-1"));
    assert_eq!(spec.pairing_protocol.as_deref(), Some("rollout-7"));
    assert_eq!(
        spec.labels.get("served_model_name").map(String::as_str),
        Some("llama")
    );
    assert_eq!(
        spec.labels
            .get(DISCOVERY_PROVIDER_LABEL)
            .map(String::as_str),
        Some("kubernetes")
    );
    assert_eq!(
        spec.labels.get(DISCOVERY_ID_LABEL).map(String::as_str),
        Some("uid-1:8081")
    );
    assert_eq!(spec.api_key.as_deref(), Some(STAMPED_API_KEY));
    assert_eq!(spec.max_connection_attempts, STAMPED_ATTEMPTS);
    assert_eq!(
        spec.labels.get(DISCOVERY_SPEC_HASH_LABEL),
        Some(&worker.fingerprint())
    );
}

#[test]
fn build_worker_spec_omits_a_blank_model_override() {
    let host = TestHost::without_a_queue();
    for model_id_override in ["", " \t"] {
        let worker = DiscoveredWorker {
            model_id_override: Some(model_id_override.to_string()),
            ..published("10.0.0.1:8081", "uid-1:8081")
        };
        let spec = build_worker_spec(&worker, DiscoveryKind::Kubernetes, &*host);

        assert!(
            !spec.labels.contains_key("served_model_name"),
            "override {model_id_override:?} was stamped as served_model_name"
        );
    }
}

#[test]
fn build_worker_spec_trims_a_padded_model_override() {
    let host = TestHost::without_a_queue();
    let worker = DiscoveredWorker {
        model_id_override: Some(" llama \t".to_string()),
        ..published("10.0.0.1:8081", "uid-1:8081")
    };
    let spec = build_worker_spec(&worker, DiscoveryKind::Kubernetes, &*host);

    assert_eq!(
        spec.labels.get("served_model_name").map(String::as_str),
        Some("llama")
    );
}

#[test]
fn compat_labels_are_written_verbatim_but_cannot_claim_provenance() {
    let host = TestHost::without_a_queue();
    let worker = DiscoveredWorker {
        compat_labels: BTreeMap::from([
            ("example.com/source-ref".to_string(), "rec-7".to_string()),
            (DISCOVERY_PROVIDER_LABEL.to_string(), "forged".to_string()),
            (
                format!("{DISCOVERY_LABEL_PREFIX}extra"),
                "forged".to_string(),
            ),
        ]),
        ..published("10.0.0.1:8080", "rec-7")
    };
    let spec = build_worker_spec(&worker, DiscoveryKind::Kubernetes, &*host);

    assert_eq!(
        spec.labels
            .get("example.com/source-ref")
            .map(String::as_str),
        Some("rec-7")
    );
    assert_eq!(
        spec.labels
            .get(DISCOVERY_PROVIDER_LABEL)
            .map(String::as_str),
        Some("kubernetes"),
        "a provider cannot forge ownership through its compatibility labels"
    );
    assert!(!spec
        .labels
        .contains_key(&format!("{DISCOVERY_LABEL_PREFIX}extra")));
}

#[test]
fn debug_output_masks_a_provider_published_credential() {
    let desired = desired_state_of(&[published("http://user:pass@10.0.0.1:8080", "u1")]);
    let actions = compute_actions(&desired, &[]);
    for rendered in [format!("{desired:?}"), format!("{actions:?}")] {
        assert!(!rendered.contains("pass"), "{rendered}");
    }
}

#[test]
fn test_deregistration_reconciled_metric_label() {
    assert_eq!(series::DEREGISTRATION_RECONCILED, "reconciled");
}

#[tokio::test]
async fn test_reconcile_without_job_queue_is_safe() {
    let host = TestHost::without_a_queue();
    let desired = desired_state_of(&[published("10.0.0.1:8080", "u1")]);
    reconcile(
        &desired,
        DiscoveryKind::Kubernetes,
        &*host,
        time::Instant::now(),
    )
    .await;
}

#[test]
fn a_discovered_prefill_worker_without_a_bootstrap_annotation_carries_no_port() {
    let host = TestHost::without_a_queue();
    let worker = DiscoveredWorker {
        worker_type: WorkerType::Prefill,
        ..published("127.0.0.1:18081", "uid-1:18081")
    };
    let spec = build_worker_spec(&worker, DiscoveryKind::Kubernetes, &*host);
    assert_eq!(spec.worker_type, WorkerType::Prefill);
    assert_eq!(spec.bootstrap_port, None, "no annotation, no port");
}

async fn pass(desired: &DesiredState, host: &TestHost) {
    reconcile(
        desired,
        DiscoveryKind::Kubernetes,
        host,
        time::Instant::now(),
    )
    .await;
}

fn scrape_of(scenario: impl std::future::Future<Output = ()>) -> String {
    render_with_recorder(|| {
        Builder::new_current_thread()
            .build()
            .expect("a runtime")
            .block_on(scenario);
    })
}

fn register_an_unpublished_worker(host: &TestHost, url: &str) {
    register_with_labels(
        host,
        url,
        &[
            (DISCOVERY_PROVIDER_LABEL, "kubernetes"),
            (DISCOVERY_ID_LABEL, "gone"),
        ],
    );
}

#[tokio::test]
async fn the_reconciler_asks_as_discovery() {
    let (host, jobs) = TestHost::recording();
    register_an_unpublished_worker(&host, "http://10.0.0.2:8080");
    let desired = desired_state_of(&[published("http://10.0.0.1:8080", "u1")]);

    pass(&desired, &host).await;

    assert!(matches!(
        jobs.queued().as_slice(),
        [
            Queued::Remove {
                asker: WorkerJobAsker::Discovery,
                ..
            },
            Queued::Add {
                asker: WorkerJobAsker::Discovery,
                ..
            },
        ]
    ));
}

#[tokio::test]
async fn a_pass_registers_the_spec_its_host_stamped() {
    let (host, jobs) = TestHost::recording();
    let worker = published("10.0.0.1:8080", "u1");
    pass(&desired_state_of(slice::from_ref(&worker)), &host).await;

    let queued = jobs.queued();
    let [Queued::Add { spec, mode, .. }] = queued.as_slice() else {
        panic!("one addition and nothing else: {queued:?}");
    };
    assert_eq!(*mode, WorkerRegistrationMode::Upsert);
    assert_eq!(spec.url, "10.0.0.1:8080");
    assert_eq!(spec.api_key.as_deref(), Some(STAMPED_API_KEY));
    assert_eq!(spec.max_connection_attempts, STAMPED_ATTEMPTS);
    assert_eq!(
        spec.labels.get(DISCOVERY_SPEC_HASH_LABEL),
        Some(&worker.fingerprint())
    );
}

#[tokio::test]
async fn a_pass_leaves_an_address_whose_job_is_in_flight() {
    let (host, jobs) = TestHost::recording();
    register_an_unpublished_worker(&host, "http://10.0.0.2:8080");
    let desired = desired_state_of(&[published("http://10.0.0.1:8080", "u1")]);
    jobs.hold_for_another_job("10.0.0.2:8080");
    jobs.hold_for_another_job("http://10.0.0.1:8080");

    pass(&desired, &host).await;
    assert!(jobs.queued().is_empty(), "{:?}", jobs.queued());
    assert!(jobs.refused().is_empty(), "a held address is not asked for");

    jobs.release("10.0.0.2:8080");
    jobs.release("http://10.0.0.1:8080");
    pass(&desired, &host).await;
    let queued = jobs.queued();
    let [Queued::Remove { url, guards, .. }, Queued::Add { spec, .. }] = queued.as_slice() else {
        panic!("the removal, then the addition: {queued:?}");
    };
    assert_eq!(url, "10.0.0.2:8080");
    assert_eq!(guards.len(), 1);
    assert_eq!(spec.url, "http://10.0.0.1:8080");
}

#[test]
fn an_addition_the_queue_refuses_is_left_to_the_next_pass() {
    let (host, jobs) = TestHost::recording();
    let desired = desired_state_of(&[published("10.0.0.1:8080", "u1")]);
    jobs.hold_after_the_next_read("10.0.0.1:8080");

    let rendered = scrape_of(pass(&desired, &host));
    assert_eq!(jobs.refused(), ["10.0.0.1:8080"]);
    assert!(jobs.queued().is_empty(), "{:?}", jobs.queued());
    assert!(
        !rendered.contains("smg_discovery_registrations_total"),
        "{rendered}"
    );

    jobs.release("10.0.0.1:8080");
    let rendered = scrape_of(pass(&desired, &host));
    assert_eq!(jobs.queued().len(), 1, "{:?}", jobs.queued());
    assert_metric(
        &rendered,
        "smg_discovery_registrations_total",
        &[r#"source="kubernetes""#, r#"result="success""#],
        "1",
    );
}

#[test]
fn a_pass_counts_what_the_queue_took() {
    let (host, jobs) = TestHost::recording();
    register_an_unpublished_worker(&host, "http://10.0.0.2:8080");
    let desired = desired_state_of(&[published("10.0.0.1:8080", "u1")]);

    let rendered = scrape_of(pass(&desired, &host));
    assert_eq!(jobs.queued().len(), 2, "{:?}", jobs.queued());
    let kubernetes = r#"source="kubernetes""#;
    assert_metric(
        &rendered,
        "smg_discovery_registrations_total",
        &[kubernetes, r#"result="success""#],
        "1",
    );
    assert_metric(
        &rendered,
        "smg_discovery_deregistrations_total",
        &[kubernetes, r#"reason="reconciled""#],
        "1",
    );
    assert_metric(
        &rendered,
        "smg_discovery_workers_discovered",
        &[kubernetes],
        "1",
    );
}

#[test]
fn drop_foreign_addresses_skips_non_owned_workers_and_keeps_owned_ones() {
    use smg_worker::{registry::RemoteWorkerState, test_support::BasicWorkerBuilder};

    let (host, _jobs) = TestHost::applying();
    host.registry.register_or_replace(Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.1:8000")
            .label(
                DISCOVERY_PROVIDER_LABEL,
                DiscoveryKind::InferencePool.as_label(),
            )
            .build(),
    ));
    host.registry.register_or_replace(Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.2:8000").build(),
    ));
    host.registry.register_or_replace(Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.3:8000")
            .label(
                DISCOVERY_PROVIDER_LABEL,
                DiscoveryKind::Kubernetes.as_label(),
            )
            .build(),
    ));
    // InferencePool-labeled workers are refused at mesh import, so a regular mesh worker is used.
    let mesh_worker = BasicWorkerBuilder::new("http://10.0.0.4:8000").build();
    host.registry.on_remote_worker_state(&RemoteWorkerState {
        worker_id: "peer-w4".to_owned(),
        model_id: "llama-3".to_owned(),
        url: "http://10.0.0.4:8000".to_owned(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&mesh_worker.metadata.spec).unwrap(),
    });
    let mesh_id = host
        .registry
        .get_id_by_url("http://10.0.0.4:8000")
        .expect("mesh worker registered");
    assert_eq!(host.registry.origin_of(&mesh_id), Some(WorkerOrigin::Mesh));

    let mut desired = desired_state_of(&[
        published("http://10.0.0.1:8000", "owned"),
        published("http://10.0.0.2:8000", "manual"),
        published("http://10.0.0.3:8000", "k8s"),
        published("http://10.0.0.4:8000", "mesh"),
        published("http://10.0.0.5:8000", "fresh"),
    ]);

    let rendered = render_with_recorder(|| {
        drop_foreign_addresses(&mut desired, host.as_ref(), DiscoveryKind::InferencePool);
    });

    let remaining: Vec<&str> = desired
        .workers
        .values()
        .map(|w| w.discovery_id.as_str())
        .collect();
    assert_eq!(remaining, ["owned", "fresh"]);
    assert_metric(
        &rendered,
        "smg_discovery_skipped_total",
        &[r#"source="inference_pool""#, r#"reason="conflict""#],
        "3",
    );
}

#[tokio::test]
async fn inference_pool_uses_create_only_for_new_endpoint_and_upsert_for_owned_update() {
    let (host, jobs) = TestHost::recording();

    let initial = published("http://10.0.0.10:8000", "ml/pool-a:uid-1:8000");
    reconcile(
        &desired_state_of(slice::from_ref(&initial)),
        DiscoveryKind::InferencePool,
        host.as_ref(),
        time::Instant::now(),
    )
    .await;
    {
        let queued = jobs.queued();
        let [Queued::Add { spec, mode, .. }] = queued.as_slice() else {
            panic!("expected single CreateOnly add: {queued:?}");
        };
        assert_eq!(spec.url, "http://10.0.0.10:8000");
        assert_eq!(*mode, WorkerRegistrationMode::CreateOnly);
    }

    register_with_labels(
        &host,
        "http://10.0.0.10:8000",
        &[
            (DISCOVERY_PROVIDER_LABEL, "inference-pool"),
            (DISCOVERY_ID_LABEL, "ml/pool-a:uid-1:8000"),
            (DISCOVERY_SPEC_HASH_LABEL, &initial.fingerprint()),
        ],
    );

    let updated = DiscoveredWorker {
        model_id_override: Some("llama-v2".to_string()),
        ..initial
    };
    reconcile(
        &desired_state_of(slice::from_ref(&updated)),
        DiscoveryKind::InferencePool,
        host.as_ref(),
        time::Instant::now(),
    )
    .await;
    let queued = jobs.queued();
    let [_, Queued::Add { spec, mode, .. }] = queued.as_slice() else {
        panic!("expected second Upsert add for owned update: {queued:?}");
    };
    assert_eq!(spec.url, "http://10.0.0.10:8000");
    assert_eq!(*mode, WorkerRegistrationMode::Upsert);
}

#[tokio::test]
async fn a_mismatched_discovery_id_stays_visible_for_removal_and_keeps_host_refresh_across_a_b_a() {
    use parking_lot::Mutex;
    use smg_worker::{identity::basic::Worker, jobs::WorkerJobs};

    struct RefreshingHost {
        inner: Arc<TestHost>,
        owed: Mutex<HashSet<EndpointKey>>,
    }

    impl DiscoveryHost for RefreshingHost {
        fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
            self.inner.workers()
        }

        fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
            self.inner.origin_of(worker_id)
        }

        fn stamp(&self, spec: &mut WorkerSpec) {
            self.inner.stamp(spec);
        }

        fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
            self.inner.jobs()
        }

        fn take_refresh(&self, endpoint: &EndpointKey, _discovery_id: &str) -> bool {
            self.owed.lock().remove(endpoint)
        }
    }

    let (inner, jobs) = TestHost::recording();
    let worker_a = published("10.0.0.1:8080", "pod-a:8080");
    let worker_b = published("10.0.0.1:8080", "pod-b:8080");
    register_with_labels(
        &inner,
        "http://10.0.0.1:8080",
        &[
            (DISCOVERY_PROVIDER_LABEL, "file"),
            (DISCOVERY_ID_LABEL, "pod-a:8080"),
            (DISCOVERY_SPEC_HASH_LABEL, &worker_a.fingerprint()),
        ],
    );
    let host = RefreshingHost {
        inner,
        owed: Mutex::new(HashSet::from([key("10.0.0.1:8080")])),
    };

    reconcile(
        &desired_state_of(slice::from_ref(&worker_b)),
        DiscoveryKind::File,
        &host,
        time::Instant::now(),
    )
    .await;
    assert!(
        matches!(
            jobs.queued().as_slice(),
            [Queued::Remove { .. }, Queued::Add { spec, .. }]
                if spec.labels.get(DISCOVERY_ID_LABEL).map(String::as_str) == Some("pod-b:8080")
        ),
        "mismatched pass must queue removal of A and add of B: {:?}",
        jobs.queued()
    );
    assert!(
        host.owed.lock().contains(&key("10.0.0.1:8080")),
        "mismatched pass must not consume A's refresh"
    );

    reconcile(
        &desired_state_of(slice::from_ref(&worker_a)),
        DiscoveryKind::File,
        &host,
        time::Instant::now(),
    )
    .await;
    assert!(
        matches!(
            jobs.queued().as_slice(),
            [Queued::Remove { .. }, Queued::Add { .. }, Queued::Add { spec, .. }]
                if spec.labels.get(DISCOVERY_ID_LABEL).map(String::as_str) == Some("pod-a:8080")
        ),
        "reverting to A must consume refresh and queue add of A: {:?}",
        jobs.queued()
    );
    assert!(host.owed.lock().is_empty());

    reconcile(
        &desired_state_of(slice::from_ref(&worker_a)),
        DiscoveryKind::File,
        &host,
        time::Instant::now(),
    )
    .await;
    assert_eq!(jobs.queued().len(), 3, "refresh runs for one pass only");
}

#[tokio::test]
async fn reconcile_with_refresh_adds_desired_removes_unpublished_and_skips_final_drain_owed_workers(
) {
    use parking_lot::Mutex;
    use smg_worker::{identity::basic::Worker, jobs::WorkerJobs};

    struct RefreshingHost {
        inner: Arc<TestHost>,
        owed: Mutex<HashSet<EndpointKey>>,
    }

    impl DiscoveryHost for RefreshingHost {
        fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
            self.inner.workers()
        }

        fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
            self.inner.origin_of(worker_id)
        }

        fn stamp(&self, spec: &mut WorkerSpec) {
            self.inner.stamp(spec);
        }

        fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
            self.inner.jobs()
        }

        fn take_refresh(&self, endpoint: &EndpointKey, _discovery_id: &str) -> bool {
            self.owed.lock().remove(endpoint)
        }
    }

    let (inner, jobs) = TestHost::recording();
    let desired_worker = published("http://10.0.0.1:8000", "inst-1");
    let unpublished_worker = published("http://10.0.0.2:8000", "inst-2");
    let draining_worker = published("10.0.0.3:8000", "inst-3");
    for (url, worker) in [
        ("http://10.0.0.1:8000", &desired_worker),
        ("http://10.0.0.2:8000", &unpublished_worker),
        ("http://10.0.0.3:8000", &draining_worker),
    ] {
        register_with_labels(
            &inner,
            url,
            &[
                (DISCOVERY_PROVIDER_LABEL, "file"),
                (DISCOVERY_ID_LABEL, &worker.discovery_id),
                (DISCOVERY_SPEC_HASH_LABEL, &worker.fingerprint()),
            ],
        );
    }
    inner
        .registry
        .get_by_url("http://10.0.0.3:8000")
        .expect("draining worker")
        .set_status(WorkerStatus::Draining);
    jobs.hold_for_another_job("http://10.0.0.3:8000");

    let host = RefreshingHost {
        inner,
        owed: Mutex::new(HashSet::from([
            key("http://10.0.0.1:8000"),
            key("http://10.0.0.2:8000"),
            key("http://10.0.0.3:8000"),
        ])),
    };
    let desired = desired_state_of(&[desired_worker, draining_worker]);

    reconcile(&desired, DiscoveryKind::File, &host, time::Instant::now()).await;

    let mut added = Vec::new();
    let mut removed = Vec::new();
    for queued in jobs.queued() {
        match queued {
            Queued::Add { spec, .. } => added.push(key(&spec.url)),
            Queued::Remove { url, .. } => removed.push(key(&url)),
        }
    }
    assert_eq!(added, vec![key("http://10.0.0.1:8000")]);
    assert_eq!(removed, vec![key("http://10.0.0.2:8000")]);
    assert!(
        !host.owed.lock().contains(&key("http://10.0.0.1:8000")),
        "desired worker consumed its refresh mark"
    );
    assert!(
        host.owed.lock().contains(&key("http://10.0.0.2:8000"))
            && host.owed.lock().contains(&key("http://10.0.0.3:8000")),
        "unpublished and final-drain workers must not consume refresh marks"
    );
}

#[test]
fn unknown_model_id_owned_worker_removes_first_then_re_adds() {
    let desired = desired_state_of(&[published("10.0.0.1:30000", "uid-1:30000")]);
    let mut stale = owned("10.0.0.1:30000", "uid-1:30000");
    stale.model_id_unknown = true;

    // Pass 1: schedule guarded removal only; do not submit removal and add concurrently
    // so a plain-to-DP shape change succeeds cleanly once removal completes.
    let actions = compute_actions(&desired, &[stale]);
    assert!(
        actions.add.is_empty(),
        "unknown model_id worker must be removed before re-registering"
    );
    assert_eq!(actions.remove.len(), 1);
    assert_eq!(actions.remove[0].endpoint.key().as_str(), "10.0.0.1:30000");
    assert_eq!(
        actions.remove[0].guards,
        vec![(WorkerId::from_string("10.0.0.1:30000".to_string()), 1)]
    );

    // Pass 2: once removal completes, the next pass adds the worker freshly.
    let next = compute_actions(&desired, &[]);
    assert!(next.remove.is_empty());
    assert_eq!(next.add.len(), 1);
    assert_eq!(next.add[0].discovery_id, "uid-1:30000");
}

#[tokio::test]
async fn unknown_model_id_reclaimable_drain_worker_waits_for_removal_without_re_add() {
    let (host, jobs) = TestHost::recording();
    let desired = desired_state_of(&[published("10.0.0.1:30000", "uid-1:30000")]);

    let mut draining = owned("10.0.0.1:30000", "uid-1:30000");
    draining.model_id_unknown = true;
    draining.drain = Drain::Reclaimable;

    let actions = compute_actions(&desired, &[draining]);
    assert!(
        actions.add.is_empty(),
        "an unknown-model worker draining for removal must not be reclaimed by an add"
    );
    assert_eq!(actions.remove.len(), 1);

    // End-to-end reconcile pass while removal is in flight: neither duplicate removal
    // nor concurrent add is submitted.
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{identity::basic::Worker as _, test_support::BasicWorkerBuilder};
    let labels = HashMap::from([
        (DISCOVERY_PROVIDER_LABEL.to_string(), "file".to_string()),
        (DISCOVERY_ID_LABEL.to_string(), "uid-1:30000".to_string()),
    ]);
    let worker = Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.1:30000")
            .model(ModelCard::new(UNKNOWN_MODEL_ID))
            .labels(labels)
            .build(),
    );
    worker.set_status(WorkerStatus::Draining);
    host.registry.register(worker).unwrap();
    jobs.hold_for_another_job("10.0.0.1:30000");

    reconcile(&desired, DiscoveryKind::File, &*host, time::Instant::now()).await;
    assert!(
        jobs.queued().is_empty(),
        "expected no queued jobs while unknown-model removal is in flight, got {:?}",
        jobs.queued()
    );
}

#[test]
fn unknown_model_id_final_drain_worker_is_not_re_added() {
    let desired = desired_state_of(&[published("10.0.0.1:30000", "uid-1:30000")]);
    let mut draining = owned("10.0.0.1:30000", "uid-1:30000");
    draining.model_id_unknown = true;
    draining.drain = Drain::Final;

    let actions = compute_actions(&desired, &[draining]);
    assert!(
        actions.add.is_empty(),
        "a Drain::Final unknown-model worker must stay leaving and not be re-added"
    );
    assert!(actions.remove.is_empty());
}

mod found_passes;
