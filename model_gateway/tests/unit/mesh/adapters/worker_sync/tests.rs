use std::{collections::BTreeMap, time::Duration};

use openai_protocol::{
    model_card::ModelCard,
    worker::{ProviderType, WorkerModels, WorkerStatus},
};
use smg_mesh::{gossip::NodeState, MergeStrategy, MeshKV};
use smg_worker::identity::basic::WorkerType;
use tokio::{sync::mpsc::error::TryRecvError, time::sleep};

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

fn worker_namespace(mesh: &MeshKV) -> Arc<CrdtNamespace> {
    mesh.configure_crdt_prefix(PREFIX, MergeStrategy::LastWriterWins)
}

fn sample_state(worker_id: &str, url: &str) -> WorkerState {
    WorkerState {
        worker_id: worker_id.into(),
        model_id: "llama-3".into(),
        url: url.into(),
        health: true,
        load: 0.25,
        version: 1,
        spec: vec![],
        owner: "node-b".into(),
    }
}

fn owned_state(worker_id: &str, url: &str, owner: &str) -> WorkerState {
    WorkerState {
        owner: owner.into(),
        ..sample_state(worker_id, url)
    }
}

fn empty_cluster() -> ClusterState {
    Arc::new(parking_lot::RwLock::new(BTreeMap::new()))
}

fn cluster_with(nodes: &[(&str, NodeStatus)]) -> ClusterState {
    let state = nodes
        .iter()
        .map(|(name, status)| {
            (
                (*name).to_string(),
                NodeState {
                    name: (*name).to_string(),
                    address: "127.0.0.1:9000".into(),
                    status: *status as i32,
                    version: 1,
                    metadata: Default::default(),
                },
            )
        })
        .collect();
    Arc::new(parking_lot::RwLock::new(state))
}

fn set_status(cluster: &ClusterState, name: &str, status: NodeStatus) {
    cluster.write().get_mut(name).expect("node present").status = status as i32;
}

fn adapter(ns: Arc<CrdtNamespace>, registry: Arc<WorkerRegistry>) -> Arc<WorkerSyncAdapter> {
    adapter_as(ns, registry, "node-a")
}

fn adapter_as(
    ns: Arc<CrdtNamespace>,
    registry: Arc<WorkerRegistry>,
    node: &str,
) -> Arc<WorkerSyncAdapter> {
    WorkerSyncAdapter::new(ns, registry, node.into(), empty_cluster())
}

fn adapter_in(
    ns: Arc<CrdtNamespace>,
    registry: Arc<WorkerRegistry>,
    cluster: ClusterState,
) -> Arc<WorkerSyncAdapter> {
    WorkerSyncAdapter::new(ns, registry, "node-a".into(), cluster)
}

fn setup() -> (
    Arc<CrdtNamespace>,
    Arc<WorkerRegistry>,
    Arc<WorkerSyncAdapter>,
) {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let adapter = adapter(ns.clone(), registry.clone());
    (ns, registry, adapter)
}

fn local_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("llama-3"))
            .build(),
    )
}

fn version_of(ns: &CrdtNamespace, key: &str) -> Option<u64> {
    ns.get(key)
        .and_then(|bytes| decode_worker_state(&bytes).ok())
        .map(|state| state.version)
}

async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..100 {
        if cond() {
            return true;
        }
        sleep(Duration::from_millis(10)).await;
    }
    false
}

#[tokio::test]
async fn on_worker_changed_writes_decodable_state() {
    let (ns, _registry, adapter) = setup();

    let state = sample_state("w1", "http://worker-a:8080");
    adapter.on_worker_changed("w1", &state);

    let raw = ns.get("worker:w1").expect("adapter wrote through to CRDT");
    let decoded: WorkerState = bincode::deserialize(&raw).unwrap();
    assert_eq!(decoded, state);
}

#[tokio::test]
async fn on_worker_removed_tombstones_only_our_own_record() {
    for (owner, id, remove) in [
        ("node-a", "w1", true),
        ("node-b", "w1", false),
        ("", "w1", false),
        ("node-a", "w2", false),
    ] {
        let (ns, _registry, adapter) = setup();
        adapter.on_worker_changed("w1", &owned_state(id, "http://worker-a:8080", owner));
        assert!(ns.get("worker:w1").is_some());
        adapter.on_worker_removed("w1");
        assert_eq!(ns.get("worker:w1").is_none(), remove, "{owner}, {id}");
    }
}

#[tokio::test]
async fn start_routes_remote_state_into_registry() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);

    let registry = Arc::new(WorkerRegistry::new());
    let subscriber = adapter(ns.clone(), registry.clone());
    subscriber.start();

    let publisher_registry = Arc::new(WorkerRegistry::new());
    let publisher = adapter(ns, publisher_registry);
    publisher.on_worker_changed("w1", &sample_state("w1", "http://remote:8080"));

    for _ in 0..20 {
        if registry.get_by_url("http://remote:8080").is_some() {
            return;
        }
        sleep(Duration::from_millis(10)).await;
    }
    panic!("registry did not see the remote worker");
}

#[tokio::test]
async fn a_remote_records_health_is_the_imports_status() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);

    let registry = Arc::new(WorkerRegistry::new());
    let subscriber = adapter(ns.clone(), registry.clone());
    subscriber.start();

    let publisher = adapter(ns, Arc::new(WorkerRegistry::new()));
    let unhealthy = WorkerState {
        health: false,
        ..sample_state("w1", "http://remote:8080")
    };
    publisher.on_worker_changed("w1", &unhealthy);
    let status = || {
        registry
            .get_by_url("http://remote:8080")
            .map(|worker| worker.status())
    };
    assert!(
        wait_for(|| matches!(status(), Some(WorkerStatus::NotReady))).await,
        "an unhealthy record is imported not ready"
    );

    publisher.on_worker_changed("w1", &sample_state("w1", "http://remote:8080"));
    assert!(
        wait_for(|| matches!(status(), Some(WorkerStatus::Ready))).await,
        "the owner's healthy record makes the import ready"
    );
}

#[tokio::test]
async fn start_ignores_malformed_payload() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    ns.put("worker:bogus", b"not-bincode".to_vec());
    sleep(Duration::from_millis(20)).await;
    assert!(registry.get_by_url("http://remote:8080").is_none());

    let good = sample_state("w1", "http://remote:8080");
    ns.put(
        "worker:w1",
        bincode::serialize(&good).expect("state serializes"),
    );
    for _ in 0..20 {
        if registry.get_by_url("http://remote:8080").is_some() {
            return;
        }
        sleep(Duration::from_millis(10)).await;
    }
    panic!("subscription task aborted after a bad payload");
}

#[tokio::test]
async fn start_backfills_preexisting_entries() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);

    let seeded = sample_state("w-seeded", "http://seeded:8080");
    ns.put(
        "worker:w-seeded",
        bincode::serialize(&seeded).expect("state serializes"),
    );

    let registry = Arc::new(WorkerRegistry::new());
    let adapter = adapter(ns, registry.clone());
    adapter.start();

    for _ in 0..20 {
        if registry.get_by_url("http://seeded:8080").is_some() {
            return;
        }
        sleep(Duration::from_millis(10)).await;
    }
    panic!("registry did not see the pre-existing worker");
}

#[tokio::test]
#[should_panic(expected = "WorkerSyncAdapter requires a namespace scoped to `worker:`")]
async fn new_rejects_wrong_prefix() {
    let mesh = MeshKV::new("node-a".into());
    let ns = mesh.configure_crdt_prefix("policy:", MergeStrategy::LastWriterWins);
    let registry = Arc::new(WorkerRegistry::new());
    let _ = WorkerSyncAdapter::new(ns, registry, "node-a".into(), empty_cluster());
}

#[tokio::test]
#[should_panic(expected = "non-empty node name")]
async fn new_rejects_empty_node_name() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let _ = WorkerSyncAdapter::new(ns, registry, String::new(), empty_cluster());
}

#[tokio::test]
async fn remote_tombstone_removes_mesh_imported_worker() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    ns.put(
        "worker:peer-w1",
        bincode::serialize(&sample_state("peer-w1", "http://remote:8080")).unwrap(),
    );
    assert!(
        wait_for(|| registry.get_by_url("http://remote:8080").is_some()).await,
        "import landed"
    );

    ns.delete("worker:peer-w1");
    assert!(
        wait_for(|| registry.get_by_url("http://remote:8080").is_none()).await,
        "remote tombstone must remove the mesh-imported worker"
    );
}

#[tokio::test]
async fn remote_tombstone_never_removes_local_worker() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();
    let key = format!("worker:{}", id.as_str());
    assert!(wait_for(|| ns.get(&key).is_some()).await, "publish landed");

    ns.delete(&key);
    assert!(
        wait_for(|| ns.get(&key).is_some()).await,
        "owned key must be re-published after a foreign tombstone"
    );
    assert!(
        registry.get(&id).is_some(),
        "a remote tombstone must never remove a locally-owned worker"
    );
}

#[tokio::test]
async fn outbound_publishes_local_registration() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();

    let key = format!("worker:{}", id.as_str());
    assert!(
        wait_for(|| ns.get(&key).is_some()).await,
        "local registration was not published to mesh"
    );
    let decoded: WorkerState =
        bincode::deserialize(&ns.get(&key).unwrap()).expect("published state decodes");
    assert_eq!(decoded.worker_id, id.as_str());
    assert_eq!(decoded.url, "http://local:8080");
    assert_eq!(decoded.model_id, "llama-3");
    assert!(
        !decoded.spec.is_empty(),
        "spec rides along for faithful import"
    );
}

#[path = "grpc_keys.rs"]
mod grpc_keys;

#[tokio::test]
async fn outbound_never_publishes_local_zmq_worker() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let zmq: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/smg-local.sock")
            .model(ModelCard::new("llama-3"))
            .connection_mode(ConnectionMode::Zmq)
            .build(),
    );
    let zmq_id = registry.register(zmq).unwrap();
    registry
        .get(&zmq_id)
        .unwrap()
        .set_status(WorkerStatus::Ready);

    // A published HTTP worker is the ordering fence: once its key is in
    // the store the outbound loop has drained past the ZMQ events.
    let http_id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();
    assert!(
        wait_for(|| ns.get(&format!("worker:{}", http_id.as_str())).is_some()).await,
        "local HTTP registration was not published"
    );
    assert!(
        ns.get(&format!("worker:{}", zmq_id.as_str())).is_none(),
        "a ZMQ worker must never be published to the mesh"
    );

    let mut published = HashMap::new();
    adapter.resync_local(&mut published);
    assert!(
        ns.get(&format!("worker:{}", zmq_id.as_str())).is_none(),
        "resync must not publish a ZMQ worker"
    );
    assert!(published.contains_key(&http_id) && !published.contains_key(&zmq_id));
}

#[tokio::test]
async fn outbound_never_publishes_https_inference_pool_worker() {
    use smg_worker::{
        inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
        labels::DISCOVERY_PROVIDER_LABEL,
        worker::WorkerSpec,
    };

    let (ns, registry, adapter) = setup();
    adapter.start();

    let mut tls_pool_spec = WorkerSpec::new("https://10.0.0.21:8443");
    tls_pool_spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    tls_pool_spec
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    let tls_pool_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(tls_pool_spec)
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    let tls_pool_id = registry.register(tls_pool_worker).unwrap();

    let mut http_pool_spec = WorkerSpec::new("http://10.0.0.22:8000");
    http_pool_spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    http_pool_spec
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    let http_pool_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(http_pool_spec)
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    let http_pool_id = registry.register(http_pool_worker).unwrap();

    // The control: a sync that published nothing at all would pass the two checks below it.
    let http_id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();
    assert!(
        wait_for(|| ns.get(&format!("worker:{}", http_id.as_str())).is_some()).await,
        "local HTTP registration was not published"
    );
    assert!(
        ns.get(&format!("worker:{}", tls_pool_id.as_str()))
            .is_none(),
        "an https:// InferencePool worker must never be published to the mesh"
    );
    assert!(
        ns.get(&format!("worker:{}", http_pool_id.as_str()))
            .is_none(),
        "a plaintext http:// InferencePool worker must never be published to the mesh"
    );

    let mut published = HashMap::new();
    adapter.resync_local(&mut published);
    assert!(
        ns.get(&format!("worker:{}", tls_pool_id.as_str()))
            .is_none(),
        "resync must not publish an https:// InferencePool worker"
    );
    assert!(
        ns.get(&format!("worker:{}", http_pool_id.as_str()))
            .is_none(),
        "resync must not publish a plaintext http:// InferencePool worker"
    );
    assert!(
        published.contains_key(&http_id)
            && !published.contains_key(&tls_pool_id)
            && !published.contains_key(&http_pool_id)
    );
}

#[tokio::test]
async fn outbound_never_republishes_mesh_imported_worker() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let original = sample_state("peer-w1", "http://remote:8080");
    ns.put(
        "worker:peer-w1",
        bincode::serialize(&original).expect("state serializes"),
    );
    assert!(
        wait_for(|| registry.get_by_url("http://remote:8080").is_some()).await,
        "import did not land in the registry"
    );

    // The import fired a Registered event; give the outbound loop time
    // to (wrongly) act on it, then prove the stored state is untouched.
    sleep(Duration::from_millis(50)).await;
    let stored: WorkerState =
        bincode::deserialize(&ns.get("worker:peer-w1").unwrap()).expect("state decodes");
    assert_eq!(
        stored, original,
        "a mesh-imported worker must never be re-published"
    );
}

#[tokio::test]
async fn outbound_tombstones_local_removal() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();
    let key = format!("worker:{}", id.as_str());
    assert!(wait_for(|| ns.get(&key).is_some()).await, "publish landed");

    registry.remove(&id);
    assert!(
        wait_for(|| ns.get(&key).is_none()).await,
        "local removal was not tombstoned"
    );
}

#[tokio::test]
async fn reconcile_recovers_missed_put_and_missed_tombstone() {
    let (ns, registry, adapter) = setup();
    // No start(): models every notification being dropped.

    ns.put(
        "worker:peer-w1",
        bincode::serialize(&sample_state("peer-w1", "http://remote:8080")).unwrap(),
    );
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://remote:8080").is_some(),
        "reconcile recovers a missed put"
    );

    ns.delete("worker:peer-w1");
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://remote:8080").is_none(),
        "reconcile recovers a missed tombstone"
    );
}

#[tokio::test]
async fn a_pass_builds_one_fleet_for_its_imports_or_its_removals() {
    let (ns, registry, adapter) = setup();
    let put = |ids: [&str; 3]| {
        for id in ids {
            let state = sample_state(id, &format!("http://{id}:8080"));
            ns.put(
                &format!("{PREFIX}{id}"),
                bincode::serialize(&state).unwrap(),
            );
        }
    };
    let backfill: fn(&WorkerSyncAdapter) = WorkerSyncAdapter::backfill_existing;
    let reconcile: fn(&WorkerSyncAdapter) = WorkerSyncAdapter::reconcile_once;
    let delete_all = || ns.keys("").iter().for_each(|key| ns.delete(key));
    let cases: [(&str, &dyn Fn(), _, _, _); 3] = [
        (
            "the start's backfill imports",
            &|| put(["w1", "w2", "w3"]),
            backfill,
            3,
            1,
        ),
        (
            "a reconcile pass imports",
            &|| put(["w4", "w5", "w6"]),
            reconcile,
            6,
            1,
        ),
        ("a reconcile pass removes", &delete_all, reconcile, 0, 1),
    ];
    for (case, seed, pass, standing, builds) in cases {
        seed();
        let before = registry.fleet_builds();
        pass(&adapter);
        assert_eq!(registry.len(), standing, "{case}");
        assert_eq!(registry.fleet_builds() - before, builds, "{case}");
    }
}

#[tokio::test]
async fn the_reconcile_pass_leaves_a_local_zmq_worker_alone_which_it_never_published() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let (ns, registry, adapter) = setup();
    let zmq: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/smg-local.sock")
            .model(ModelCard::new("llama-3"))
            .connection_mode(ConnectionMode::Zmq)
            .build(),
    );
    let zmq_id = registry.register(zmq).unwrap();
    let http_id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();

    adapter.reconcile_once();
    adapter.reconcile_once();

    assert!(
        registry.get(&zmq_id).is_some() && registry.get(&http_id).is_some(),
        "both local workers stay registered"
    );
    assert!(
        ns.get(&format!("worker:{}", zmq_id.as_str())).is_none(),
        "the pass does not publish the ZMQ worker either"
    );
    assert!(
        ns.get(&format!("worker:{}", http_id.as_str())).is_some(),
        "the pass re-asserts the published worker whose key is missing"
    );
    assert!(
        !logs.contain("Refusing remote tombstone"),
        "a pass must not take the absent key of a worker this node never publishes \
             for a remote tombstone"
    );
}

#[tokio::test]
async fn rapid_put_then_delete_converges_to_absent() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    ns.put(
        "worker:peer-w1",
        bincode::serialize(&sample_state("peer-w1", "http://remote:8080")).unwrap(),
    );
    ns.delete("worker:peer-w1");

    sleep(Duration::from_millis(100)).await;
    assert!(
        registry.get_by_url("http://remote:8080").is_none(),
        "store truth wins: the tombstoned worker must not survive"
    );
}

#[tokio::test]
async fn published_spec_round_trips_into_importing_registry() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);

    let pub_registry = Arc::new(WorkerRegistry::new());
    let publisher = adapter(ns.clone(), pub_registry.clone());
    publisher.start();

    // The importer is another member: under the publisher's own name it
    // would take the key for a leftover of an earlier life and tombstone it.
    let sub_registry = Arc::new(WorkerRegistry::new());
    let subscriber = adapter_as(ns, sub_registry.clone(), "node-b");
    subscriber.start();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://remote:9000")
            .model(ModelCard::new("llama-3"))
            .connection_mode(ConnectionMode::Grpc)
            .worker_type(WorkerType::Decode)
            .build(),
    );
    pub_registry.register(worker).unwrap();

    assert!(
        wait_for(|| sub_registry.get_by_url("grpc://remote:9000").is_some()).await,
        "import did not land"
    );
    let imported = sub_registry.get_by_url("grpc://remote:9000").unwrap();
    assert_eq!(
        *imported.connection_mode(),
        ConnectionMode::Grpc,
        "connection mode must survive the spec round trip"
    );
    assert_eq!(
        *imported.worker_type(),
        WorkerType::Decode,
        "worker type must survive the spec round trip"
    );
}

#[tokio::test]
async fn an_owners_replacement_in_place_reaches_its_peers_import() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);

    let pub_registry = Arc::new(WorkerRegistry::new());
    let publisher = adapter(ns.clone(), pub_registry.clone());
    publisher.start();

    let sub_registry = Arc::new(WorkerRegistry::new());
    let subscriber = adapter_as(ns, sub_registry.clone(), "node-b");
    subscriber.start();

    let url = "http://remote:9000";
    pub_registry.register(local_worker(url)).unwrap();
    assert!(
        wait_for(|| sub_registry.get_by_url(url).is_some()).await,
        "import did not land"
    );
    let imported_as = sub_registry.get_id_by_url(url).unwrap();

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("llama-4"))
            .worker_type(WorkerType::Decode)
            .build(),
    );
    pub_registry.register_or_replace(replacement);

    assert!(
        wait_for(|| sub_registry
            .get_by_url(url)
            .is_some_and(|worker| worker.model_id() == "llama-4"))
        .await,
        "the import did not follow the owner's replacement; it serves {:?}",
        sub_registry
            .get_by_url(url)
            .map(|w| w.model_id().to_string())
    );
    let followed = sub_registry.get_by_url(url).unwrap();
    assert_eq!(
        *followed.worker_type(),
        WorkerType::Decode,
        "the role follows too"
    );
    assert_eq!(
        sub_registry.get_id_by_url(url),
        Some(imported_as),
        "under the id the import adopted"
    );
}

#[tokio::test]
async fn claimed_import_publishes_from_next_mutation() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    ns.put(
        "worker:old-id",
        bincode::serialize(&sample_state("old-id", "http://local:8080")).unwrap(),
    );
    assert!(
        wait_for(|| registry.get_by_url("http://local:8080").is_some()).await,
        "import landed"
    );

    let claimed = registry.register_or_replace(local_worker("http://local:8080"));

    let key = format!("worker:{}", claimed.as_str());
    assert!(
        wait_for(|| {
            ns.get(&key)
                .and_then(|bytes| bincode::deserialize::<WorkerState>(&bytes).ok())
                .is_some_and(|s| !s.spec.is_empty())
        })
        .await,
        "claimed worker must be published with its local spec"
    );
}

#[tokio::test]
async fn resync_skips_republish_when_state_unchanged() {
    // A put always notifies local subscribers, so an empty channel after the second resync proves
    // the skip.
    let (ns, registry, adapter) = setup();

    let id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();
    let mut published = HashMap::new();
    adapter.resync_local(&mut published);

    let mut sub = ns.subscribe("");
    adapter.resync_local(&mut published);
    assert!(
        matches!(sub.receiver.try_recv(), Err(TryRecvError::Empty)),
        "unchanged state must not be re-put on resync"
    );

    registry.get(&id).unwrap().set_status(WorkerStatus::Ready);
    adapter.resync_local(&mut published);
    assert!(
        sub.receiver.try_recv().is_ok(),
        "changed state must be republished on resync"
    );
}

#[tokio::test]
async fn resync_publishes_local_skips_mesh_and_tombstones_stale() {
    let (ns, registry, adapter) = setup();

    let local_id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();
    registry.on_remote_worker_state(&remote_worker_state(sample_state(
        "peer-w1",
        "http://remote:8080",
    )));
    let phantom = WorkerId::from_string("gone-w9".to_string());
    adapter.on_worker_changed(
        "gone-w9",
        &owned_state("gone-w9", "http://gone:8080", "node-a"),
    );
    assert!(ns.get("worker:gone-w9").is_some());

    let mut published: HashMap<WorkerId, Published> = [(
        phantom,
        Published {
            url: "http://gone:8080".into(),
            instance: None,
        },
    )]
    .into_iter()
    .collect();
    adapter.resync_local(&mut published);

    assert!(
        ns.get(&format!("worker:{}", local_id.as_str())).is_some(),
        "local worker is re-published"
    );
    assert!(
        ns.get("worker:gone-w9").is_none(),
        "stale published key is tombstoned"
    );
    assert_eq!(
        published.keys().cloned().collect::<HashSet<_>>(),
        HashSet::from([local_id]),
        "published set tracks exactly the local workers"
    );
    assert!(
        adapter.holds_back(&sample_state("x", "http://gone:8080")),
        "a worker removed during the lag retires its endpoint too"
    );
}

#[tokio::test]
async fn published_state_names_the_owner_and_keeps_worker_load_local() {
    let (ns, registry, adapter) = setup();
    let worker = local_worker("http://local:8080");
    let id = registry.register(worker.clone()).expect("new worker");
    worker.increment_load();

    let mut published = HashMap::new();
    adapter.resync_local(&mut published);

    let stored: WorkerState =
        bincode::deserialize(&ns.get(&format!("worker:{}", id.as_str())).unwrap())
            .expect("published state decodes");
    assert_eq!(worker.load(), 1);
    assert_eq!(stored.load, 0.0);
    assert_eq!(stored.owner, "node-a", "a key names the node that owns it");
}

#[tokio::test]
async fn legacy_state_without_owner_still_imports() {
    #[derive(serde::Serialize)]
    struct Legacy {
        worker_id: String,
        model_id: String,
        url: String,
        health: bool,
        load: f64,
        version: u64,
        spec: Vec<u8>,
    }
    let (ns, registry, adapter) = setup();

    let legacy = Legacy {
        worker_id: "old-w1".into(),
        model_id: "llama-3".into(),
        url: "http://old-node:8080".into(),
        health: true,
        load: 0.0,
        version: 1,
        spec: vec![],
    };
    ns.put("worker:old-w1", bincode::serialize(&legacy).unwrap());
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://old-node:8080").is_some(),
        "a record without an owner field still imports"
    );
}

#[tokio::test(start_paused = true)]
async fn dead_owner_key_is_not_imported() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let cluster = cluster_with(&[
        ("node-a", NodeStatus::Alive),
        ("node-b", NodeStatus::Alive),
        ("node-c", NodeStatus::Down),
        ("node-d", NodeStatus::Leaving),
    ]);
    let adapter = adapter_in(ns.clone(), registry.clone(), cluster);

    adapter.reconcile_once();
    tokio::time::advance(DEAD_OWNER_GRACE).await;

    for (key, state) in [
        (
            "worker:c-w1",
            owned_state("c-w1", "http://gone-c:8080", "node-c"),
        ),
        (
            "worker:d-w1",
            owned_state("d-w1", "http://gone-d:8080", "node-d"),
        ),
        (
            "worker:b-w1",
            owned_state("b-w1", "http://live-b:8080", "node-b"),
        ),
        (
            "worker:x-w1",
            owned_state("x-w1", "http://unknown-x:8080", "node-x"),
        ),
    ] {
        ns.put(key, bincode::serialize(&state).unwrap());
    }
    adapter.reconcile_once();

    assert!(
        registry.get_by_url("http://gone-c:8080").is_none(),
        "a Down owner's key must not import"
    );
    assert!(
        registry.get_by_url("http://gone-d:8080").is_none(),
        "a Leaving owner's key must not import"
    );
    assert!(
        registry.get_by_url("http://live-b:8080").is_some(),
        "an alive owner's key imports"
    );
    assert!(
        registry.get_by_url("http://unknown-x:8080").is_some(),
        "an owner the cluster state does not list is not evidence of death"
    );
}

#[tokio::test(start_paused = true)]
async fn import_of_an_owner_that_went_down_is_removed_after_the_grace_and_returns_with_it() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let cluster = cluster_with(&[("node-a", NodeStatus::Alive), ("node-c", NodeStatus::Alive)]);
    let adapter = adapter_in(ns.clone(), registry.clone(), cluster.clone());

    ns.put(
        "worker:c-w1",
        bincode::serialize(&owned_state("c-w1", "http://remote:8080", "node-c")).unwrap(),
    );
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://remote:8080").is_some(),
        "import landed while the owner was alive"
    );

    set_status(&cluster, "node-c", NodeStatus::Down);
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://remote:8080").is_some(),
        "one Down sighting within the grace is not evidence yet"
    );

    tokio::time::advance(DEAD_OWNER_GRACE).await;
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://remote:8080").is_none(),
        "the import of a dead owner is removed"
    );
    assert!(
        ns.get("worker:c-w1").is_some(),
        "the key is the owner's to tombstone; it stays"
    );

    set_status(&cluster, "node-c", NodeStatus::Alive);
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://remote:8080").is_some(),
        "a returning owner's key is imported again"
    );
}

#[tokio::test(start_paused = true)]
async fn replaced_worker_is_not_resurrected_from_a_dead_owners_key() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let cluster = cluster_with(&[("node-a", NodeStatus::Alive), ("node-c", NodeStatus::Down)]);
    let adapter = adapter_in(ns.clone(), registry.clone(), cluster);
    adapter.start();
    tokio::time::advance(DEAD_OWNER_GRACE).await;

    let local_id = registry
        .register(local_worker("http://worker:8080"))
        .unwrap();
    let local_key = format!("worker:{}", local_id.as_str());
    assert!(
        wait_for(|| ns.get(&local_key).is_some()).await,
        "publish landed"
    );
    ns.put(
        "worker:c-w1",
        bincode::serialize(&owned_state("c-w1", "http://worker:8080", "node-c")).unwrap(),
    );
    adapter.reconcile_once();
    assert_eq!(
        registry.origin_of(&local_id),
        Some(WorkerOrigin::Local),
        "the local worker is untouched by the peer's key"
    );

    registry.remove(&local_id);
    assert!(
        wait_for(|| ns.get(&local_key).is_none()).await,
        "local removal was tombstoned"
    );
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://worker:8080").is_none(),
        "the replaced URL must not come back from the dead owner's key"
    );
}

#[tokio::test(start_paused = true)]
async fn dead_owner_key_does_not_touch_an_import_from_a_live_owner() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let cluster = cluster_with(&[
        ("node-a", NodeStatus::Alive),
        ("node-b", NodeStatus::Alive),
        ("node-c", NodeStatus::Down),
    ]);
    let adapter = adapter_in(ns.clone(), registry.clone(), cluster);
    adapter.reconcile_once();
    tokio::time::advance(DEAD_OWNER_GRACE).await;

    ns.put(
        "worker:b-w1",
        bincode::serialize(&owned_state("b-w1", "http://shared:8080", "node-b")).unwrap(),
    );
    adapter.reconcile_once();
    let imported = registry
        .get_id_by_url("http://shared:8080")
        .expect("the live owner's key imported");
    assert_eq!(imported.as_str(), "b-w1");

    ns.put(
        "worker:c-w1",
        bincode::serialize(&owned_state("c-w1", "http://shared:8080", "node-c")).unwrap(),
    );
    let mut events = registry.subscribe_events();
    for _ in 0..8 {
        adapter.reconcile_once();
        assert_eq!(
            registry.get_id_by_url("http://shared:8080").as_ref(),
            Some(&imported),
            "the import from the live owner survives a pass with the dead key"
        );
    }
    assert!(
        matches!(
            events.try_recv(),
            Err(broadcast::error::TryRecvError::Empty)
        ),
        "no removal or re-registration churn from the dead key"
    );
}

#[tokio::test(start_paused = true)]
async fn a_live_owners_key_refills_a_url_the_dead_key_vacated_in_the_same_pass() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let cluster = cluster_with(&[
        ("node-a", NodeStatus::Alive),
        ("node-b", NodeStatus::Alive),
        ("node-c", NodeStatus::Alive),
    ]);
    let adapter = adapter_in(ns.clone(), registry.clone(), cluster.clone());

    ns.put(
        "worker:c-w1",
        bincode::serialize(&owned_state("c-w1", "http://shared:8080", "node-c")).unwrap(),
    );
    adapter.reconcile_once();
    assert_eq!(
        registry
            .get_id_by_url("http://shared:8080")
            .map(|id| id.as_str().to_string()),
        Some("c-w1".to_string()),
        "the import came from the owner that is about to die"
    );
    ns.put(
        "worker:b-w1",
        bincode::serialize(&owned_state("b-w1", "http://shared:8080", "node-b")).unwrap(),
    );

    set_status(&cluster, "node-c", NodeStatus::Down);
    adapter.reconcile_once();
    tokio::time::advance(DEAD_OWNER_GRACE).await;
    // The live key first: one loop over the keys in this order would leave the URL out.
    adapter.backfill_keys(["worker:b-w1".to_string(), "worker:c-w1".to_string()]);
    assert_eq!(
        registry
            .get_id_by_url("http://shared:8080")
            .map(|id| id.as_str().to_string()),
        Some("b-w1".to_string()),
        "the live owner's key refills the URL in the pass that dropped the dead import"
    );
    for _ in 0..8 {
        adapter.reconcile_once();
        assert!(
            registry.get_by_url("http://shared:8080").is_some(),
            "the URL a live owner still publishes is present after every pass"
        );
    }
    assert_eq!(
        registry
            .get_id_by_url("http://shared:8080")
            .map(|id| id.as_str().to_string()),
        Some("b-w1".to_string()),
        "the import now belongs to the live owner's key"
    );
}

#[tokio::test(start_paused = true)]
async fn returning_owner_is_live_at_once_on_the_event_path() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let cluster = cluster_with(&[("node-a", NodeStatus::Alive), ("node-c", NodeStatus::Down)]);
    let adapter = adapter_in(ns.clone(), registry.clone(), cluster.clone());
    adapter.reconcile_once();
    tokio::time::advance(DEAD_OWNER_GRACE).await;
    assert_eq!(adapter.owner_liveness("node-c"), OwnerLiveness::Dead);

    set_status(&cluster, "node-c", NodeStatus::Alive);
    ns.put(
        "worker:c-w1",
        bincode::serialize(&owned_state("c-w1", "http://remote:8080", "node-c")).unwrap(),
    );
    adapter.sync_key_from_store("worker:c-w1", "c-w1");
    assert!(
        registry.get_by_url("http://remote:8080").is_some(),
        "a returning owner's key imports before the next pass"
    );
}
#[tokio::test]
async fn an_owner_that_comes_back_tombstones_the_keys_of_its_earlier_life_and_its_peer_rebinds_its_import(
) {
    let mesh = MeshKV::new("node-p".into());
    let ns = worker_namespace(&mesh);
    let url = "http://engine:8080";

    let first_registry = Arc::new(WorkerRegistry::new());
    let first_life = adapter_as(ns.clone(), first_registry.clone(), "node-p");
    let first_id = first_registry.register(local_worker(url)).unwrap();
    first_life.resync_local(&mut HashMap::new());
    let first_key = format!("worker:{}", first_id.as_str());
    assert!(
        ns.get(&first_key).is_some(),
        "the first life published its worker"
    );
    drop(first_life);
    drop(first_registry);

    let peer_registry = Arc::new(WorkerRegistry::new());
    let peer = adapter_as(ns.clone(), peer_registry.clone(), "node-s");
    peer.start();
    assert!(
        wait_for(|| peer_registry.get_id_by_url(url).as_ref() == Some(&first_id)).await,
        "the peer imported the worker under the owner's first id"
    );

    let second_registry = Arc::new(WorkerRegistry::new());
    let second_id = second_registry.register(local_worker(url)).unwrap();
    assert_ne!(second_id, first_id, "a fresh registry mints a fresh id");
    let second_life = adapter_as(ns.clone(), second_registry.clone(), "node-p");
    second_life.start();

    assert!(
        wait_for(|| ns.get(&first_key).is_none()).await,
        "the owner tombstones the key of its earlier life"
    );
    assert!(
        wait_for(|| peer_registry.get_id_by_url(url).as_ref() == Some(&second_id)).await,
        "the peer's import follows the owner's new id, not the next pass: {:?}",
        peer_registry.get_id_by_url(url)
    );

    second_registry.remove(&second_id);
    assert!(
        wait_for(|| peer_registry.get_by_url(url).is_none()).await,
        "the owner's removal reaches the peer"
    );
}

#[tokio::test]
async fn a_key_back_before_the_new_life_registers_its_endpoint_is_claimed_under_its_id() {
    // The test runs on a current-thread runtime, so the new life's outbound loop runs only while
    // the test awaits: each step it must see is awaited before the next.
    let mesh = MeshKV::new("node-p".into());
    let ns = worker_namespace(&mesh);
    let url = "http://engine:8080";
    let first_registry = Arc::new(WorkerRegistry::new());
    let first_life = adapter_as(ns.clone(), first_registry.clone(), "node-p");
    let first_id = first_registry.register(local_worker(url)).unwrap();
    first_life.resync_local(&mut HashMap::new());
    let first_key = format!("worker:{}", first_id.as_str());
    let first_version = version_of(&ns, &first_key).expect("the first life's key");
    drop(first_life);
    drop(first_registry);

    let peer_registry = Arc::new(WorkerRegistry::new());
    let peer = adapter_as(ns.clone(), peer_registry.clone(), "node-s");
    peer.start();
    assert!(
        wait_for(|| peer_registry.get_id_by_url(url).as_ref() == Some(&first_id)).await,
        "the peer imported the worker under the owner's first id"
    );

    let second_registry = Arc::new(WorkerRegistry::new());
    let second_life = adapter_as(ns.clone(), second_registry.clone(), "node-p");
    second_life.start();
    assert!(
        wait_for(|| second_registry.get_id_by_url(url).as_ref() == Some(&first_id)).await,
        "the new life imports the key of its earlier life instead of tombstoning it"
    );
    assert!(ns.get(&first_key).is_some(), "the key stands");

    assert_eq!(
        second_registry.register_or_replace(local_worker(url)),
        first_id,
        "the claim keeps the id"
    );
    assert_eq!(
        second_registry.origin_of(&first_id),
        Some(WorkerOrigin::Local)
    );
    assert!(
        wait_for(|| version_of(&ns, &first_key).is_some_and(|v| v > first_version)).await,
        "the new life publishes the claimed worker under the same key"
    );
    second_life.reconcile_once();
    assert!(
        ns.get(&first_key).is_some(),
        "the claimed key is this life's own now"
    );
    assert_eq!(
        peer_registry.get_id_by_url(url).as_ref(),
        Some(&first_id),
        "the peer's import never moved"
    );

    second_registry.remove(&first_id);
    assert!(
        wait_for(|| peer_registry.get_by_url(url).is_none()).await,
        "the owner's removal reaches the peer"
    );
}

#[tokio::test]
async fn a_live_local_workers_own_key_is_never_taken_for_a_leftover() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let id = registry
        .register(local_worker("http://local:8080"))
        .unwrap();
    let key = format!("worker:{}", id.as_str());
    assert!(wait_for(|| ns.get(&key).is_some()).await, "publish landed");

    adapter.reconcile_once();
    sleep(Duration::from_millis(50)).await;
    assert!(
        ns.get(&key).is_some(),
        "the key of a worker this node holds is not tombstoned"
    );
    assert!(
        registry.get(&id).is_some(),
        "and the worker stays registered"
    );
}

#[tokio::test]
async fn a_tombstone_that_removes_an_import_refills_its_endpoint_from_another_live_key_at_once() {
    let (ns, registry, adapter) = setup();
    adapter.start();
    let url = "http://shared:8080";
    ns.put(
        "worker:b-w1",
        bincode::serialize(&owned_state("b-w1", url, "node-b")).unwrap(),
    );
    assert!(
        wait_for(|| registry
            .get_id_by_url(url)
            .is_some_and(|id| id.as_str() == "b-w1"))
        .await,
        "imported from the first publisher's key"
    );
    ns.put(
        "worker:c-w1",
        bincode::serialize(&owned_state("c-w1", url, "node-c")).unwrap(),
    );
    sleep(Duration::from_millis(50)).await;
    assert!(
        registry
            .get_id_by_url(url)
            .is_some_and(|id| id.as_str() == "b-w1"),
        "a second key for a held endpoint refreshes health only"
    );

    ns.delete("worker:b-w1");
    assert!(
        wait_for(|| registry
            .get_id_by_url(url)
            .is_some_and(|id| id.as_str() == "c-w1"))
        .await,
        "the endpoint is refilled from the other live key in the same step: {:?}",
        registry.get_id_by_url(url)
    );
}

fn local_worker_of(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .build(),
    )
}

#[tokio::test]
async fn a_claim_after_a_restart_publishes_above_the_earlier_lifes_version() {
    let mesh = MeshKV::new("node-p".into());
    let ns = worker_namespace(&mesh);
    let url = "http://engine:8080";
    let first_registry = Arc::new(WorkerRegistry::new());
    let first_life = adapter_as(ns.clone(), first_registry.clone(), "node-p");
    let first_id = first_registry
        .register(local_worker_of(url, "model-a"))
        .unwrap();
    assert_eq!(
        first_registry.register_or_replace(local_worker_of(url, "model-a")),
        first_id
    );
    first_life.resync_local(&mut HashMap::new());
    let first_key = format!("worker:{}", first_id.as_str());
    let first_version = version_of(&ns, &first_key).expect("the first life's key");
    assert!(
        first_version >= 1,
        "the first life published at {first_version}"
    );
    drop(first_life);
    drop(first_registry);

    let peer_registry = Arc::new(WorkerRegistry::new());
    let peer = adapter_as(ns.clone(), peer_registry.clone(), "node-s");
    peer.start();
    assert!(
        wait_for(|| peer_registry.get_id_by_url(url).as_ref() == Some(&first_id)).await,
        "the peer imported the worker under the owner's first id"
    );
    assert_eq!(
        peer_registry
            .get_by_url(url)
            .map(|worker| worker.model_id().to_string()),
        Some("model-a".to_string())
    );

    let second_registry = Arc::new(WorkerRegistry::new());
    let second_life = adapter_as(ns.clone(), second_registry.clone(), "node-p");
    second_life.start();
    assert!(
        wait_for(|| second_registry.get_id_by_url(url).as_ref() == Some(&first_id)).await,
        "the new life imports the key of its earlier life"
    );
    assert_eq!(
        second_registry.register_or_replace(local_worker_of(url, "model-b")),
        first_id,
        "the claim keeps the id"
    );
    assert!(
        wait_for(|| version_of(&ns, &first_key).is_some_and(|v| v > first_version)).await,
        "the claim publishes above the earlier life's version {first_version}: {:?}",
        version_of(&ns, &first_key)
    );
    assert!(
        wait_for(|| {
            peer_registry
                .get_by_url(url)
                .is_some_and(|worker| worker.model_id() == "model-b")
        })
        .await,
        "the peer's import follows the claim's specification: {:?}",
        peer_registry
            .get_by_url(url)
            .map(|worker| worker.model_id().to_string())
    );
}

#[tokio::test]
async fn a_later_publication_of_the_earlier_life_is_outranked_after_the_claim() {
    let mesh = MeshKV::new("node-p".into());
    let ns = worker_namespace(&mesh);
    let url = "http://engine:8080";
    let first_registry = Arc::new(WorkerRegistry::new());
    let first_life = adapter_as(ns.clone(), first_registry.clone(), "node-p");
    let first_id = first_registry
        .register(local_worker_of(url, "model-a"))
        .unwrap();
    assert_eq!(
        first_registry.register_or_replace(local_worker_of(url, "model-a")),
        first_id
    );
    first_life.resync_local(&mut HashMap::new());
    let first_key = format!("worker:{}", first_id.as_str());
    let earlier = ns
        .get(&first_key)
        .and_then(|bytes| decode_worker_state(&bytes).ok())
        .expect("the first life's key");
    drop(first_life);
    drop(first_registry);

    let peer_registry = Arc::new(WorkerRegistry::new());
    let peer = adapter_as(ns.clone(), peer_registry.clone(), "node-s");
    peer.start();
    assert!(
        wait_for(|| peer_registry.get_id_by_url(url).as_ref() == Some(&first_id)).await,
        "the peer imported the worker under the owner's first id"
    );

    let second_registry = Arc::new(WorkerRegistry::new());
    let second_life = adapter_as(ns.clone(), second_registry.clone(), "node-p");
    second_life.start();
    assert!(
        wait_for(|| second_registry.get_id_by_url(url).as_ref() == Some(&first_id)).await,
        "the new life imports the key of its earlier life"
    );
    assert_eq!(
        second_registry.register_or_replace(local_worker_of(url, "model-b")),
        first_id
    );
    assert!(
        wait_for(|| version_of(&ns, &first_key).is_some_and(|v| v > earlier.version)).await,
        "the claim publishes above the version this node saw"
    );
    let claimed = version_of(&ns, &first_key).expect("the claim's key");

    let late_version = claimed + 1;
    let late = WorkerState {
        version: late_version,
        ..earlier
    };
    ns.put(&first_key, bincode::serialize(&late).unwrap());

    let stored = || {
        ns.get(&first_key)
            .and_then(|bytes| decode_worker_state(&bytes).ok())
            .map(|state| (state.version, state.model_id))
    };
    assert!(
        wait_for(|| stored()
            .is_some_and(|(version, model)| version > late_version && model == "model-b"))
        .await,
        "the owner publishes the claimed worker above the late state: {:?}",
        stored()
    );
    assert!(
        wait_for(|| {
            peer_registry
                .get_by_url(url)
                .is_some_and(|worker| worker.model_id() == "model-b")
        })
        .await,
        "the peer's import follows the claim: {:?}",
        peer_registry
            .get_by_url(url)
            .map(|worker| worker.model_id().to_string())
    );
}

#[tokio::test]
async fn a_peer_keeps_the_provider_declared_for_a_proxy_whose_models_were_discovered() {
    use smg_worker::identity::basic::RuntimeType;

    let card = |id: &str, provider| ModelCard::new(id).with_provider(provider);
    let declared = WorkerModels::from(vec![card("claude-x", ProviderType::Anthropic)]);
    let found = vec![
        card("claude-x", ProviderType::Anthropic),
        card("gpt-4o", ProviderType::OpenAI),
    ];
    let proxy: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://proxy:8080")
            .runtime_type(RuntimeType::External)
            .models(found)
            .discovered_models(true)
            .declared_models(&declared)
            .build(),
    );
    let id = WorkerId::from_string("proxy-w1".to_string());
    let sent = bincode::serialize(&worker_state_of(&id, &proxy, "node-a")).expect("encoded");
    let peer = WorkerRegistry::new();
    peer.on_remote_worker_state(&remote_worker_state(
        decode_worker_state(&sent).expect("decoded"),
    ));

    let imported = peer.get_by_url("http://proxy:8080").expect("imported");
    let anthropic = Some(&ProviderType::Anthropic);
    assert_eq!(proxy.registered_provider(), anthropic);
    assert_eq!(imported.registered_provider(), anthropic);
}

#[tokio::test]
async fn a_health_only_difference_at_the_same_version_leaves_the_revision_alone() {
    let (ns, registry, adapter) = setup();
    let worker = local_worker("http://local:8080");
    let id = registry.register(worker.clone()).unwrap();
    worker.set_status(WorkerStatus::Ready);
    adapter.resync_local(&mut HashMap::new());
    let key = format!("worker:{}", id.as_str());
    let published = worker_state_of(&id, &worker, "node-a");
    let revision = worker.revision();
    assert!(
        published.health,
        "the key is published with the worker healthy"
    );
    assert_eq!(version_of(&ns, &key), Some(revision));

    worker.set_status(WorkerStatus::NotReady);
    adapter.apply_state(id.as_str(), published.clone());
    assert_eq!(
        worker.revision(),
        revision,
        "the stale health at the same version is this node's own state"
    );
    assert_eq!(version_of(&ns, &key), Some(revision));

    let foreign = WorkerState {
        model_id: "other-model".to_string(),
        ..published
    };
    adapter.apply_state(id.as_str(), foreign);
    assert_eq!(
        worker.revision(),
        revision + 1,
        "another specification at the same version is outranked"
    );
    assert_eq!(version_of(&ns, &key), Some(revision + 1));
}

fn discovered_worker(url: &str, instance: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("llama-3"))
            .label(DISCOVERY_ID_LABEL, instance)
            .build(),
    )
}

fn peer_state(worker_id: &str, url: &str, instance: &str) -> WorkerState {
    let mut spec = openai_protocol::worker::WorkerSpec::new(url);
    spec.labels
        .insert(DISCOVERY_ID_LABEL.to_string(), instance.to_string());
    WorkerState {
        spec: serde_json::to_vec(&spec).unwrap(),
        ..sample_state(worker_id, url)
    }
}

#[tokio::test]
async fn an_endpoint_this_gateway_removed_is_not_re_imported_from_a_peer() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let url = "http://10.0.0.5:8000";
    let id = registry.register(discovered_worker(url, "u1")).unwrap();
    let key = format!("worker:{}", id.as_str());
    assert!(wait_for(|| ns.get(&key).is_some()).await, "publish landed");
    registry.remove(&id);
    assert!(
        wait_for(|| ns.get(&key).is_none()).await,
        "removal tombstoned"
    );
    assert!(
        wait_for(|| adapter.holds_back(&peer_state("peer-w1", url, "u1"))).await,
        "the local removal retired the endpoint for that instance"
    );

    ns.put(
        "worker:peer-w1",
        bincode::serialize(&peer_state("peer-w1", url, "u1")).unwrap(),
    );
    adapter.reconcile_once();
    sleep(Duration::from_millis(50)).await;
    assert!(
        registry.get_by_url(url).is_none(),
        "the removed instance is not re-imported from a peer"
    );

    ns.put(
        "worker:peer-w2",
        bincode::serialize(&peer_state("peer-w2", url, "u2")).unwrap(),
    );
    assert!(
        wait_for(|| registry.get_by_url(url).is_some()).await,
        "a new instance at the reused address imports"
    );
    ns.delete("worker:peer-w2");
    assert!(wait_for(|| registry.get_by_url(url).is_none()).await);

    let id = registry.register(discovered_worker(url, "u1")).unwrap();
    assert!(
        wait_for(|| !adapter.holds_back(&peer_state("peer-w1", url, "u1"))).await,
        "a local registration re-admits the endpoint"
    );
    registry.remove(&id);
}

#[tokio::test]
async fn a_peer_state_without_an_instance_is_held_back_at_a_removed_endpoint() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let url = "http://10.0.0.6:8000";
    let id = registry.register(discovered_worker(url, "u1")).unwrap();
    let key = format!("worker:{}", id.as_str());
    assert!(wait_for(|| ns.get(&key).is_some()).await, "publish landed");
    registry.remove(&id);
    assert!(
        wait_for(|| adapter.holds_back(&sample_state("peer-w1", url))).await,
        "a state without a spec is held back"
    );
    let undecodable = WorkerState {
        spec: b"not json".to_vec(),
        ..sample_state("peer-w1", url)
    };
    assert!(
        adapter.holds_back(&undecodable),
        "a state whose spec does not decode is held back"
    );
    assert!(
        !adapter.holds_back(&peer_state("peer-w2", url, "u2")),
        "a decodable spec naming another instance is not"
    );
}

#[tokio::test]
async fn a_removed_worker_without_an_instance_holds_back_every_peer_state() {
    let (ns, registry, adapter) = setup();
    adapter.start();

    let url = "http://10.0.0.7:8000";
    let id = registry.register(local_worker(url)).unwrap();
    let key = format!("worker:{}", id.as_str());
    assert!(wait_for(|| ns.get(&key).is_some()).await, "publish landed");
    registry.remove(&id);
    assert!(
        wait_for(|| adapter.holds_back(&peer_state("peer-w9", url, "u9"))).await,
        "every peer state for the endpoint is held back"
    );
}

#[tokio::test(start_paused = true)]
async fn a_router_that_starts_after_an_owner_died_never_imports_its_keys() {
    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let registry = Arc::new(WorkerRegistry::new());
    let cluster = cluster_with(&[("node-a", NodeStatus::Alive), ("node-c", NodeStatus::Down)]);
    ns.put(
        "worker:c-w1",
        bincode::serialize(&owned_state("c-w1", "http://gone-c:8080", "node-c")).unwrap(),
    );
    let adapter = adapter_in(ns.clone(), registry.clone(), cluster.clone());
    adapter.start();
    sleep(Duration::from_millis(50)).await;
    assert!(
        registry.get_by_url("http://gone-c:8080").is_none(),
        "a key whose owner is gone creates no import inside the grace"
    );

    ns.put(
        "worker:c-w2",
        bincode::serialize(&owned_state("c-w2", "http://gone-c:8081", "node-c")).unwrap(),
    );
    sleep(Duration::from_millis(50)).await;
    assert!(
        registry.get_by_url("http://gone-c:8081").is_none(),
        "nor does one that arrives inside the grace"
    );

    tokio::time::advance(DEAD_OWNER_GRACE).await;
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://gone-c:8080").is_none()
            && registry.get_by_url("http://gone-c:8081").is_none(),
        "nor after it"
    );

    set_status(&cluster, "node-c", NodeStatus::Alive);
    adapter.reconcile_once();
    assert!(
        registry.get_by_url("http://gone-c:8080").is_some()
            && registry.get_by_url("http://gone-c:8081").is_some(),
        "the owner's return imports its keys"
    );
}

#[tokio::test]
async fn an_import_that_landed_before_the_retirement_was_recorded_is_removed() {
    let (ns, registry, adapter) = setup();

    let url = "http://10.0.0.8:8000";
    ns.put(
        "worker:peer-w1",
        bincode::serialize(&peer_state("peer-w1", url, "u1")).unwrap(),
    );
    adapter.reconcile_once();
    assert!(
        registry.get_by_url(url).is_some(),
        "imported before the retirement was recorded"
    );

    adapter.retire(url, Some("u1".into()));
    adapter.reconcile_once();
    assert!(
        registry.get_by_url(url).is_none(),
        "the hold removes the import it could not prevent"
    );
    assert!(
        ns.get("worker:peer-w1").is_some(),
        "the peer's key is the peer's to tombstone"
    );

    ns.put(
        "worker:peer-w2",
        bincode::serialize(&peer_state("peer-w2", url, "u2")).unwrap(),
    );
    adapter.reconcile_once();
    assert_eq!(
        registry
            .get_id_by_url(url)
            .map(|id| id.as_str().to_string())
            .as_deref(),
        Some("peer-w2"),
        "another instance at the address imports"
    );
    adapter.reconcile_once();
    assert!(
        registry.get_by_url(url).is_some(),
        "and the held-back key does not remove it"
    );
}

#[tokio::test]
async fn round_trips_inference_pool_label_and_isolates_pools() {
    use openai_protocol::worker::WorkerSpec;
    use smg_worker::inference_pool::{
        inference_pool_key_of, model_workers_in_inference_pool, model_workers_scoped,
        InferencePoolKey, INFERENCE_POOL_LABEL,
    };

    use crate::mesh::adapters::pool_scope::scoped_tree_model_key;

    fn pooled_worker(
        url: &str,
        model_id: &str,
        pool: Option<&InferencePoolKey>,
    ) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url).model(ModelCard::new(model_id));
        if let Some(pool) = pool {
            builder = builder.label(INFERENCE_POOL_LABEL, pool.to_string());
        }
        Arc::new(builder.build())
    }

    fn sorted_urls(workers: &[Arc<dyn Worker>]) -> Vec<String> {
        let mut urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();
        urls.sort();
        urls
    }

    let model_id = "meta-llama/Llama-3.1-8B:lora";
    let stable = InferencePoolKey::new("ml-serving", "llama3-stable").unwrap();
    let canary = InferencePoolKey::new("ml-serving", "llama3-canary").unwrap();

    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);

    let pub_reg = Arc::new(WorkerRegistry::new());
    adapter_as(ns.clone(), pub_reg.clone(), "node-a").start();
    let sub_reg = Arc::new(WorkerRegistry::new());
    adapter_as(ns.clone(), sub_reg.clone(), "node-b").start();

    let cases = [
        ("http://10.0.0.1:8000", Some(stable.clone())),
        ("http://10.0.0.2:8000", Some(canary.clone())),
        ("http://10.0.0.3:8000", None),
    ];
    let ids: Vec<_> = cases
        .iter()
        .map(|(url, pool)| {
            pub_reg
                .register(pooled_worker(url, model_id, pool.as_ref()))
                .unwrap()
        })
        .collect();

    assert!(
        wait_for(|| cases
            .iter()
            .all(|(url, _)| sub_reg.get_by_url(url).is_some()))
        .await,
        "all three workers must sync across worker_sync into the peer registry"
    );

    let mut tree_keys = Vec::with_capacity(cases.len());
    for (id, (url, expected_pool)) in ids.iter().zip(&cases) {
        let raw = ns.get(&format!("{PREFIX}{}", id.as_str())).unwrap();
        let wire: WorkerState = bincode::deserialize(&raw).unwrap();
        let spec: WorkerSpec = serde_json::from_slice(&wire.spec).unwrap();
        assert_eq!(
            spec.labels.get(INFERENCE_POOL_LABEL).cloned(),
            expected_pool.as_ref().map(ToString::to_string)
        );

        assert_eq!(sub_reg.origin_of(id), Some(WorkerOrigin::Mesh));
        let imported = sub_reg.get_by_url(url).unwrap();
        let synced_pool = inference_pool_key_of(imported.as_ref());
        assert_eq!(&synced_pool, expected_pool);
        tree_keys
            .push(scoped_tree_model_key(synced_pool.as_ref(), imported.model_id()).into_owned());
    }

    assert_eq!(
        sorted_urls(&model_workers_in_inference_pool(
            &sub_reg, model_id, &stable
        )),
        ["http://10.0.0.1:8000"]
    );
    assert_eq!(
        sorted_urls(&model_workers_in_inference_pool(
            &sub_reg, model_id, &canary
        )),
        ["http://10.0.0.2:8000"]
    );
    assert_eq!(
        sorted_urls(&model_workers_scoped(&sub_reg, model_id, None)),
        [
            "http://10.0.0.1:8000",
            "http://10.0.0.2:8000",
            "http://10.0.0.3:8000"
        ]
    );

    assert_ne!(tree_keys[0], tree_keys[1]);
    assert_ne!(tree_keys[0], tree_keys[2]);
    assert_ne!(tree_keys[1], tree_keys[2]);
    assert_eq!(tree_keys[2], model_id);
}

#[test]
fn mesh_sync_preserves_grouped_dp_running_window_scale_and_operator_overrides() {
    use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType, WorkerType},
        load::capacity::effective_running_window,
    };

    let build = |url, runtime, labels: &[(&str, &str)], discovered: &[(&str, &str)]| {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .labels(
                    labels
                        .iter()
                        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                        .collect(),
                )
                .discovered_labels(
                    discovered
                        .iter()
                        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                        .collect(),
                )
                .build(),
        ) as Arc<dyn Worker>
    };
    let sync = |peer: &WorkerRegistry, id: &str, worker: &Arc<dyn Worker>, version: u64| {
        let mut state = worker_state_of(&WorkerId::from_string(id.to_string()), worker, "node-a");
        state.version = version;
        let wire = bincode::serialize(&state).expect("encode");
        peer.on_remote_worker_state(&remote_worker_state(
            decode_worker_state(&wire).expect("decode"),
        ));
    };
    let full_dp4_load = || WorkerLoadResponse {
        dp_rank_count: 4,
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: 64,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let peer = WorkerRegistry::new();
    let sglang_dp4 = build(
        "grpc://sglang-dp4:50051",
        RuntimeType::Sglang,
        &[("dp_size", "4"), ("max_running_requests", "64")],
        &[("dp_size", "4"), ("max_running_requests", "64")],
    );
    sync(&peer, "w-sglang", &sglang_dp4, 1);
    let imported_sglang = peer
        .get_by_url("grpc://sglang-dp4:50051")
        .expect("imported sglang dp4");
    assert_eq!(
        effective_running_window(imported_sglang.as_ref()),
        Some(256)
    );
    let carried: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&imported_sglang).build());
    assert_eq!(effective_running_window(carried.as_ref()), Some(256));

    let dp4 = build(
        "grpc://dp4:50051",
        RuntimeType::Vllm,
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
    );
    sync(&peer, "w-dp4", &dp4, 1);
    let imported_dp4 = peer.get_by_url("grpc://dp4:50051").expect("imported dp4");
    assert_eq!(effective_running_window(imported_dp4.as_ref()), Some(64));
    imported_dp4.record_running_window(&full_dp4_load());
    assert_eq!(effective_running_window(imported_dp4.as_ref()), Some(256));

    let dp4_override = build(
        "grpc://dp4:50051",
        RuntimeType::Vllm,
        &[("dp_size", "4"), ("max_running_requests", "80")],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
    );
    sync(&peer, "w-dp4", &dp4_override, 2);
    let updated_dp4 = peer.get_by_url("grpc://dp4:50051").expect("updated dp4");
    assert_eq!(effective_running_window(updated_dp4.as_ref()), Some(80));

    let multi_fe = build(
        "grpc://fe:50051",
        RuntimeType::Vllm,
        &[
            ("dp_size", "4"),
            ("dp_size_local", "2"),
            ("max_num_seqs", "64"),
        ],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
    );
    sync(&peer, "w-fe", &multi_fe, 1);
    let imported_fe = peer.get_by_url("grpc://fe:50051").expect("imported fe");
    assert_eq!(effective_running_window(imported_fe.as_ref()), Some(128));
    let carried_fe: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&imported_fe).build());
    assert_eq!(effective_running_window(carried_fe.as_ref()), Some(128));

    let mut legacy = worker_state_of(
        &WorkerId::from_string("w-legacy".to_string()),
        &dp4,
        "node-a",
    );
    legacy.url = "grpc://legacy:50051".to_string();
    let mut raw_spec = (*dp4.metadata().spec).clone();
    raw_spec.url = "grpc://legacy:50051".to_string();
    legacy.spec = serde_json::to_vec(&raw_spec).expect("legacy spec");
    peer.on_remote_worker_state(&remote_worker_state(legacy));
    let imported_legacy = peer
        .get_by_url("grpc://legacy:50051")
        .expect("imported legacy");
    imported_legacy.record_running_window(&full_dp4_load());
    assert_eq!(effective_running_window(imported_legacy.as_ref()), Some(64));
}

#[test]
fn mesh_sync_preserves_classifier_id2label_for_unscaled_and_grouped_dp_workers() {
    use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType, WorkerType},
        load::capacity::effective_running_window,
    };

    let id2label = HashMap::from([
        (0u32, "NEGATIVE".to_string()),
        (1u32, "POSITIVE".to_string()),
    ]);
    let mut card = ModelCard::new("cls-model");
    card.id2label = id2label.clone();
    card.num_labels = 2;

    let build = |url, labels: &[(&str, &str)], discovered: &[(&str, &str)]| {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(card.clone())
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .labels(
                    labels
                        .iter()
                        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                        .collect(),
                )
                .discovered_labels(
                    discovered
                        .iter()
                        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                        .collect(),
                )
                .build(),
        ) as Arc<dyn Worker>
    };
    let sync = |peer: &WorkerRegistry, id: &str, worker: &Arc<dyn Worker>| {
        let state = worker_state_of(&WorkerId::from_string(id.to_string()), worker, "node-a");
        let wire = bincode::serialize(&state).expect("encode");
        peer.on_remote_worker_state(&remote_worker_state(
            decode_worker_state(&wire).expect("decode"),
        ));
    };

    let peer = WorkerRegistry::new();
    let plain_cls = build(
        "grpc://cls-plain:50051",
        &[("custom", "yes"), ("max_num_seqs", "64")],
        &[("max_num_seqs", "64")],
    );
    sync(&peer, "w-cls-plain", &plain_cls);
    let imported_plain = peer
        .get_by_url("grpc://cls-plain:50051")
        .expect("imported plain classifier");
    assert_eq!(imported_plain.connection_mode(), &ConnectionMode::Grpc);
    assert_eq!(
        imported_plain.metadata().spec.runtime_type,
        RuntimeType::Vllm
    );
    assert_eq!(imported_plain.worker_type(), &WorkerType::Decode);
    assert_eq!(
        imported_plain
            .metadata()
            .spec
            .labels
            .get("custom")
            .map(String::as_str),
        Some("yes")
    );
    assert_eq!(imported_plain.models()[0].id2label, id2label);
    assert_eq!(effective_running_window(imported_plain.as_ref()), Some(64));

    let dp4_cls = build(
        "grpc://cls-dp4:50051",
        &[("custom", "dp4"), ("dp_size", "4"), ("max_num_seqs", "64")],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
    );
    sync(&peer, "w-cls-dp4", &dp4_cls);
    let imported_dp4 = peer
        .get_by_url("grpc://cls-dp4:50051")
        .expect("imported dp4 classifier");
    assert_eq!(imported_dp4.connection_mode(), &ConnectionMode::Grpc);
    assert_eq!(imported_dp4.metadata().spec.runtime_type, RuntimeType::Vllm);
    assert_eq!(imported_dp4.models()[0].id2label, id2label);
    assert_eq!(effective_running_window(imported_dp4.as_ref()), Some(64));
    imported_dp4.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 4,
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: 64,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    });
    assert_eq!(effective_running_window(imported_dp4.as_ref()), Some(256));
}
