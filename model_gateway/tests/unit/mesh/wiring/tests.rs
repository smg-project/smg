use std::{collections::BTreeMap, time::Duration};

use openai_protocol::UNKNOWN_MODEL_ID;
use parking_lot::RwLock;
use smg_mesh::{gossip::NodeState, WorkerState};
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    test_support::no_health_check,
};
use tokio::time::sleep;

use super::*;
use crate::{
    config::types::PolicyConfig, policies::SelectWorkerInfo,
    routers::grpc::backend_client::BasicWorkerBuilder,
};

fn empty_cluster_state() -> ClusterState {
    Arc::new(RwLock::new(BTreeMap::new()))
}

fn started(mesh: &MeshKV) -> Arc<MeshAdapters> {
    MeshAdapters::start(
        mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        empty_cluster_state(),
        Arc::new(PolicyRegistry::new(PolicyConfig::Random)),
    )
}

#[tokio::test]
async fn start_wires_worker_inbound_end_to_end() {
    let mesh = MeshKV::new("node-a".into());
    let registry = Arc::new(WorkerRegistry::new());
    let adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        registry.clone(),
        empty_cluster_state(),
        Arc::new(PolicyRegistry::new(PolicyConfig::Random)),
    );

    let state = WorkerState {
        worker_id: "w1".into(),
        model_id: "llama-3".into(),
        url: "http://remote:8080".into(),
        health: true,
        load: 0.0,
        version: 1,
        spec: vec![],
        owner: "node-b".into(),
    };
    adapters.worker().on_worker_changed("w1", &state);

    for _ in 0..100 {
        if registry.get_by_url("http://remote:8080").is_some() {
            return;
        }
        sleep(Duration::from_millis(10)).await;
    }
    panic!("inbound worker sync loop is not running");
}

#[tokio::test]
async fn tree_adapter_registers_and_flips_populate_flag() {
    let mesh = MeshKV::new("node-a".into());
    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let _adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        empty_cluster_state(),
        policy_registry.clone(),
    );

    let policy = policy_registry.get_policy_or_default("llama-3");
    let cache_aware = as_cache_aware(policy.as_ref()).expect("cache_aware default policy");
    assert!(
        cache_aware.mesh_attached_for_test(),
        "wiring must raise the mesh flag when the adapter is attached",
    );
}

#[tokio::test]
async fn peer_list_reports_alive_only() {
    let state: ClusterState = Arc::new(RwLock::new(BTreeMap::from([
        (
            "node-a".to_string(),
            NodeState {
                name: "node-a".into(),
                address: "127.0.0.1:9000".into(),
                status: NodeStatus::Alive as i32,
                version: 1,
                metadata: Default::default(),
            },
        ),
        (
            "node-b".to_string(),
            NodeState {
                name: "node-b".into(),
                address: "127.0.0.1:9001".into(),
                status: NodeStatus::Alive as i32,
                version: 1,
                metadata: Default::default(),
            },
        ),
        (
            "node-c".to_string(),
            NodeState {
                name: "node-c".into(),
                address: "127.0.0.1:9002".into(),
                status: NodeStatus::Down as i32,
                version: 1,
                metadata: Default::default(),
            },
        ),
    ])));
    let members = smg_mesh::MemberTable::new(Arc::clone(&state), "node-a");
    let peers = ClusterStatePeerList::new(state, "node-a".into());
    for (pod, socket) in [("router-0", "127.0.0.1:9001"), ("node-d", "127.0.0.1:9003")] {
        let (_, discovery) = members.pod_ready(pod, socket.into()).expect("probe target");
        assert_eq!(discovery.status(), NodeStatus::Alive);
        assert_eq!(peers.alive_peers(), ["node-b"], "{pod}");
    }
}

#[tokio::test]
#[should_panic(expected = "already configured")]
async fn start_panics_on_second_call() {
    let mesh = MeshKV::new("node-a".into());
    let _adapters = started(&mesh);
    let _again = started(&mesh);
}

fn cache_aware_policy_config() -> PolicyConfig {
    PolicyConfig::cache_aware(0.5, 32, 1.5, 60, 128)
}

#[tokio::test]
async fn start_propagates_to_preexisting_model_policies() {
    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let preexisting = policy_registry.get_policy_or_default("qwen2");
    let cache_aware = as_cache_aware(preexisting.as_ref()).expect("cache_aware model policy");
    assert!(
        !cache_aware.mesh_attached_for_test(),
        "the mesh flag defaults off before wiring",
    );

    let mesh = MeshKV::new("node-a".into());
    let _adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        empty_cluster_state(),
        policy_registry.clone(),
    );

    assert!(
        cache_aware.mesh_attached_for_test(),
        "wiring must propagate the adapter to already-existing model policies",
    );
}

#[tokio::test]
async fn detach_clears_populate_flag() {
    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let mesh = MeshKV::new("node-a".into());
    let _adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        empty_cluster_state(),
        policy_registry.clone(),
    );
    let policy = policy_registry.get_policy_or_default("llama-3");
    let cache_aware = as_cache_aware(policy.as_ref()).expect("cache_aware default policy");
    assert!(cache_aware.mesh_attached_for_test());

    policy_registry.set_mesh_tree_sync(None);
    assert!(
        !cache_aware.mesh_attached_for_test(),
        "detach must lower the mesh flag",
    );
}

#[tokio::test]
async fn producer_hook_publishes_delta_on_select_worker() {
    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let mesh = MeshKV::new("node-a".into());
    let adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        empty_cluster_state(),
        policy_registry.clone(),
    );

    // Workers with no model_id make select_worker derive UNKNOWN_MODEL_ID; assert on the same
    // bucket the delta lands under.
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .build(),
        ),
        Arc::new(
            BasicWorkerBuilder::new("http://w2:8000")
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .build(),
        ),
    ];

    let policy = policy_registry.get_policy_or_default(UNKNOWN_MODEL_ID);
    let cache_aware = as_cache_aware(policy.as_ref()).expect("cache_aware policy");
    cache_aware.init_workers(&workers);
    assert_eq!(
        adapters
            .tree()
            .pending_delta_count_for_test(UNKNOWN_MODEL_ID),
        0,
        "no delta should be pending before any request",
    );

    let _ = policy.select_worker(
        &workers,
        &SelectWorkerInfo {
            request_text: Some("the quick brown fox jumps over the lazy dog"),
            ..Default::default()
        },
    );
    let after_string = adapters
        .tree()
        .pending_delta_count_for_test(UNKNOWN_MODEL_ID);
    assert!(
        after_string >= 1,
        "string select_worker must publish at least one TreeDelta (got {after_string})",
    );

    let tokens: Vec<u32> = (0..32).collect();
    let _ = policy.select_worker(
        &workers,
        &SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        },
    );
    let after_token = adapters
        .tree()
        .pending_delta_count_for_test(UNKNOWN_MODEL_ID);
    assert!(
        after_token > after_string,
        "token select_worker must publish an additional TreeDelta \
             (before {after_string}, after {after_token})",
    );
}

/// The `TreeHandle` bridge must return the documented fallback
/// values (`false` / `None` / `0`) when the model has no
/// cache-aware policy in the chain — otherwise the tree adapter
/// cannot distinguish "delta legitimately unknown" from "no
/// policy on this node" and drives spurious repair traffic.
#[tokio::test]
async fn bridge_returns_fallbacks_when_no_cache_aware_policy() {
    use crate::mesh::adapters::tree_sync::TreeRepairPage;

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let handle = PolicyRegistryTreeHandle::new(policy_registry);

    assert!(
        !handle.apply_known_remote_insert("no-such-model", TreeKind::String, 42, "http://w"),
        "apply_known_remote_insert must return false when no cache-aware policy is reachable",
    );
    assert!(
        handle
            .open_repair_stream("no-such-model", TreeKind::String)
            .is_none(),
        "open_repair_stream must return None when no cache-aware policy is reachable",
    );
    let page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "no-such-model".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: Vec::new(),
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(
        handle.apply_repair_page(&page),
        0,
        "apply_repair_page must return 0 when no cache-aware policy is reachable",
    );
}

#[tokio::test]
async fn bridge_dispatches_through_default_policy() {
    use kv_index::hash_node_path;

    use crate::mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage};

    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    // Do NOT call `get_policy_or_default(UNKNOWN_MODEL_ID)`: the test needs the default policy
    // path, not a per-model entry.
    let default_policy = policy_registry.get_default_policy();
    let cache_aware =
        as_cache_aware(default_policy.as_ref()).expect("default policy is cache-aware");
    let text = "hello world";
    let path_hash = hash_node_path(text);
    let seed = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: UNKNOWN_MODEL_ID.into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![RepairEntry::String {
            path: text.to_string(),
            tenants: vec![(Arc::from("http://w0:8000"), 1)],
        }],
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(cache_aware.apply_repair_page(&seed), 1);

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    assert!(
        handle.apply_known_remote_insert(
            UNKNOWN_MODEL_ID,
            TreeKind::String,
            path_hash,
            "http://w1:8000",
        ),
        "bridge must reach default_policy for models without a per-model entry",
    );

    let page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: UNKNOWN_MODEL_ID.into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: Vec::new(),
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(handle.apply_repair_page(&page), 0);
}

#[tokio::test]
async fn flush_and_model_removal_publish_durable_tree_clear_crdt_watermarks() {
    use std::collections::HashSet;

    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let mesh = MeshKV::new("node-a".into());
    let _adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        empty_cluster_state(),
        policy_registry.clone(),
    );
    assert!(
        mesh.is_prefix_configured("tree:clear:"),
        "MeshAdapters::start must register the durable tree:clear: CRDT namespace"
    );

    policy_registry.clear_cache_for_workers(&["http://w1:8000".to_string()]);
    let round1 = mesh.collect_round_batch();
    let is_worker_key = |k: &str| k.starts_with("tree:clear:w:") && k.ends_with(":http://w1:8000");
    assert!(
        round1
            .crdt_ops
            .operations()
            .iter()
            .any(|op| is_worker_key(op.key())),
        "flush_cache must publish durable worker clear watermark"
    );
    let round2 = mesh.collect_round_batch();
    assert!(
        round2
            .crdt_ops
            .operations()
            .iter()
            .any(|op| is_worker_key(op.key())),
        "CRDT clear watermark must persist across rounds"
    );

    policy_registry.remove_workers_from_cache_aware(
        "retired-model",
        &HashSet::from(["http://w2:8000".to_string()]),
    );
    let round3 = mesh.collect_round_batch();
    assert!(
        round3.crdt_ops.operations().iter().any(|op| {
            op.key().starts_with("tree:clear:m:")
                && op.key().ends_with(":retired-model\x1fhttp://w2:8000")
        }),
        "production worker removal must publish model-scoped clear watermark"
    );

    let _ = policy_registry.on_worker_added("unlabeled-new-model", None);
}

#[tokio::test]
async fn two_gateways_sync_model_removal_whole_flush_self_attach_and_restart_seeding() {
    use std::collections::HashSet;

    let setup = |name: &str| {
        let registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
        let mesh = MeshKV::new(name.into());
        let adapters = MeshAdapters::start(
            &mesh,
            name.into(),
            Arc::new(WorkerRegistry::new()),
            empty_cluster_state(),
            registry.clone(),
        );
        (mesh, registry, adapters)
    };
    let (mesh_a, reg_a, adapters_a) = setup("node-a");
    let (mesh_b, reg_b, adapters_b) = setup("node-b");

    let pol_a = reg_a.get_default_policy();
    let pol_b = reg_b.get_default_policy();
    let ca_a = as_cache_aware(pol_a.as_ref()).unwrap();
    let ca_b = as_cache_aware(pol_b.as_ref()).unwrap();
    adapters_a.tree().note_tree_update();
    adapters_b.tree().note_tree_update();
    let tokens: Vec<u32> = (0..32).collect();
    for ca in [ca_a, ca_b] {
        for model in ["retired-model", "active-model"] {
            let page_s = TreeRepairPage {
                session_id: uuid::Uuid::now_v7(),
                model_id: model.into(),
                tree_kind: TreeKind::String,
                page_index: 0,
                entries: vec![RepairEntry::String {
                    path: "shared prefix".into(),
                    tenants: vec![
                        (Arc::from("http://w1:8000"), 1),
                        (Arc::from("http://w2:8000"), 1),
                    ],
                }],
                next_cursor: None,
                is_last: true,
            };
            let page_t = TreeRepairPage {
                session_id: uuid::Uuid::now_v7(),
                model_id: model.into(),
                tree_kind: TreeKind::Token,
                page_index: 0,
                entries: vec![RepairEntry::Token {
                    tokens: tokens.clone(),
                    tenants: vec![
                        (Arc::from("http://w1:8000"), 1),
                        (Arc::from("http://w2:8000"), 1),
                    ],
                }],
                next_cursor: None,
                is_last: true,
            };
            ca.apply_repair_page(&page_s);
            ca.apply_repair_page(&page_t);
        }
    }

    let sync_clears = |src: &MeshKV, dst: &MeshKV| {
        dst.merge_crdt_log(&src.collect_round_batch().crdt_ops);
    };

    reg_a.remove_workers_from_cache_aware(
        "retired-model",
        &HashSet::from(["http://w1:8000".to_string()]),
    );
    sync_clears(&mesh_a, &mesh_b);
    for _ in 0..100 {
        if ca_b.tree_tenants_for_test("retired-model") == vec!["http://w2:8000"] {
            break;
        }
        sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        ca_b.tree_tenants_for_test("retired-model"),
        vec!["http://w2:8000"]
    );
    assert_eq!(
        ca_b.tree_tenants_for_test("active-model"),
        vec!["http://w1:8000", "http://w2:8000"],
        "model-scoped removal must not clear other models on the same URL"
    );

    reg_a.clear_cache_for_workers(&["http://w1:8000".to_string()]);
    sync_clears(&mesh_a, &mesh_b);
    for _ in 0..100 {
        if ca_b.tree_tenants_for_test("active-model") == vec!["http://w2:8000"] {
            break;
        }
        sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        ca_b.tree_tenants_for_test("active-model"),
        vec!["http://w2:8000"]
    );

    let _ = reg_a.on_worker_added("unlabeled-after-flush", None);
    let _ = reg_b.on_worker_added("unlabeled-after-flush", None);

    let (mesh_c, _reg_c, adapters_c) = setup("node-c-restarted");
    sync_clears(&mesh_a, &mesh_c);
    let expected = adapters_a
        .tree()
        .epochs
        .lookup(None, "http://w1:8000", false);
    assert!(expected > 0);
    for _ in 0..100 {
        if adapters_c
            .tree()
            .epochs
            .lookup(None, "http://w1:8000", false)
            == expected
        {
            break;
        }
        sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        adapters_c
            .tree()
            .epochs
            .lookup(None, "http://w1:8000", false),
        expected,
        "restarted gateway must seed TenantEpochs from synced tree:clear: CRDT watermarks"
    );
}

#[tokio::test]
async fn local_routing_does_not_block_while_clear_purge_runs() {
    let registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let mesh = MeshKV::new("node-a".into());
    let adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        empty_cluster_state(),
        registry.clone(),
    );
    let policy = registry.get_default_policy();
    let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
        BasicWorkerBuilder::new("http://w2:8000")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    )];

    use std::sync::mpsc;

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let tree_adapter = Arc::clone(adapters.tree());
    let clear_thread = std::thread::spawn(move || {
        tree_adapter.clear_local_batch(None, &["http://w1:8000"], || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
    });
    entered_rx.recv().unwrap();

    let (done_tx, done_rx) = mpsc::channel();
    let route_thread = std::thread::spawn(move || {
        let picked = policy.select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some("concurrent routing during clear purge"),
                ..Default::default()
            },
        );
        let _ = done_tx.send(picked);
    });
    let result = done_rx.recv_timeout(Duration::from_millis(250));
    let _ = release_tx.send(());
    clear_thread.join().unwrap();
    route_thread.join().unwrap();
    assert!(
        result.is_ok(),
        "request routing must not stall behind a running clear purge"
    );
}
