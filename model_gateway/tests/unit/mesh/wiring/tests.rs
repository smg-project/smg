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

    // A put through the adapter echoes back through the namespace
    // subscription, exercising the registered prefix and the live
    // inbound loop end to end.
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

    // A fresh model → policy created on demand should inherit the
    // adapter + populate flag from the registry.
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
    let peers = ClusterStatePeerList::new(state, "node-a".into());
    assert_eq!(peers.alive_peers(), vec!["node-b".to_string()]);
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

/// The atomic setter must reach model policies that already exist
/// before wiring runs — not just future-created ones. Regression
/// guard for the propagation path in `set_mesh_tree_sync`.
#[tokio::test]
async fn start_propagates_to_preexisting_model_policies() {
    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    // Create a per-model cache-aware policy BEFORE wiring runs, so
    // it lives in `model_policies` at attach time.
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

/// `set_mesh_tree_sync(None)` must undo both flips atomically so
/// the hot path stops emitting deltas and stops populating the
/// index — otherwise we'd keep growing an index nothing reads.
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

/// Every producer-side hash-index write must publish a matching
/// `TreeDelta` — this is what closes #1578. Deleting either
/// `sync_local_insert` call at the two `select_worker_*` sites
/// makes this test fail (the pending buffer stays empty on the
/// exercised branch), which is the regression guard we lacked.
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

    // Workers with no model_id → select_worker derives
    // UNKNOWN_MODEL_ID; assert on the same bucket the delta
    // lands under.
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

    // Drive a string request — populates the string tree and
    // must call `sync_local_insert`.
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

    // Drive a token request — populates the token tree and
    // must call `sync_local_insert` on the other branch.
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
    use crate::{mesh::adapters::tree_sync::TreeRepairPage, policies::TreeSeedState};

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let handle = PolicyRegistryTreeHandle::new(policy_registry);

    assert_eq!(
        handle.tree_seed_state("no-such-model", TreeKind::String),
        TreeSeedState::NoPolicy,
    );
    assert!(!handle.supports_hash_lookup("no-such-model"));
    assert!(handle
        .lookup_repair_entry("no-such-model", TreeKind::String, 42)
        .is_none());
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

/// A cache-aware default policy (no per-model entry, no PD roles)
/// must be reachable through the bridge — that's the shape a
/// single-model non-PD deployment has, and the fallback CodeRabbit
/// flagged as missing.
#[tokio::test]
async fn bridge_dispatches_through_default_policy() {
    use kv_index::hash_node_path;

    use crate::mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage};

    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    // Do NOT touch `get_policy_or_default("m")` — we want the
    // default policy path, not a per-model entry. Seed the default
    // policy's string tree through a repair page (the path with its
    // hash) so `apply_known_remote_insert` has something to resolve.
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

    // apply_repair_page over the same model should reach the
    // default policy too — empty page trivially returns 0
    // entries applied, but the fact that it does not panic
    // proves the chain walked.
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

fn repair_page(model_id: &str, tree_kind: TreeKind, entries: Vec<RepairEntry>) -> TreeRepairPage {
    TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: model_id.into(),
        tree_kind,
        page_index: 0,
        entries,
        next_cursor: None,
        is_last: true,
    }
}

fn tok_entry(tokens: Vec<u32>, tenants: &[(&str, u64)]) -> RepairEntry {
    RepairEntry::Token {
        tokens,
        tenants: tenants.iter().map(|&(u, e)| (Arc::from(u), e)).collect(),
    }
}

fn str_entry(path: &str, tenants: &[(&str, u64)]) -> RepairEntry {
    RepairEntry::String {
        path: path.into(),
        tenants: tenants.iter().map(|&(u, e)| (Arc::from(u), e)).collect(),
    }
}

fn pd_handle(
    prefill_block: usize,
    decode_block: usize,
) -> (
    PolicyRegistryTreeHandle,
    Arc<CacheAwarePolicy>,
    Arc<CacheAwarePolicy>,
) {
    use crate::policies::CacheAwareConfig;

    let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: prefill_block,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: decode_block,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    registry.set_prefill_policy(prefill.clone());
    registry.set_decode_policy(decode.clone());
    (PolicyRegistryTreeHandle::new(registry), prefill, decode)
}

fn test_worker(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .model(openai_protocol::model_card::ModelCard::new("glm-5"))
            .health_config(no_health_check())
            .build(),
    )
}

fn entry_urls(entry: &RepairEntry) -> Vec<String> {
    let tenants = match entry {
        RepairEntry::String { tenants, .. } | RepairEntry::Token { tenants, .. } => tenants,
    };
    tenants.iter().map(|(t, _)| t.to_string()).collect()
}

#[tokio::test]
async fn bridge_lookup_repair_entry_resolves_hashed_path() {
    use kv_index::hash_token_path;

    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let default_policy = policy_registry.get_default_policy();
    let cache_aware =
        as_cache_aware(default_policy.as_ref()).expect("default policy is cache-aware");
    let tokens: Vec<u32> = (0..32).collect();
    let path_hash = hash_token_path(&tokens);
    let seed = repair_page(
        "glm-5",
        TreeKind::Token,
        vec![tok_entry(tokens.clone(), &[("http://p0:8000", 1)])],
    );
    assert_eq!(cache_aware.apply_repair_page(&seed), 1);

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    let entry = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, path_hash)
        .expect("hashed path resolves through bridge");
    assert!(matches!(
        entry,
        RepairEntry::Token { tokens: found, tenants }
            if found == tokens && tenants.len() == 1 && tenants[0].0.as_ref() == "http://p0:8000"
    ));
    assert!(handle
        .lookup_repair_entry("glm-5", TreeKind::Token, 12345)
        .is_none());
}

#[tokio::test]
async fn bridge_lookup_repair_entry_merges_tenants_across_policies() {
    use kv_index::hash_token_path;

    let (handle, prefill, decode) = pd_handle(16, 16);
    let tokens: Vec<u32> = (0..32).collect();
    let path_hash = hash_token_path(&tokens);
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(tokens.clone(), &[("http://p0:8000", 1)])],
        )),
        1
    );
    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(tokens.clone(), &[("http://d0:8000", 2)])],
        )),
        1
    );

    let entry = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, path_hash)
        .expect("merged entry across prefill and decode policies");
    assert!(matches!(&entry, RepairEntry::Token { tokens: found, .. } if *found == tokens));
    assert_eq!(entry_urls(&entry), vec!["http://d0:8000", "http://p0:8000"]);
}

#[tokio::test]
async fn bridge_seeded_state_clears_when_policy_is_replaced() {
    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let handle = PolicyRegistryTreeHandle::new(policy_registry.clone());

    assert_eq!(
        handle.tree_seed_state("llama-3", TreeKind::Token),
        TreeSeedState::NoPolicy
    );
    handle.mark_tree_seeded("llama-3", TreeKind::Token, 1);
    assert_eq!(
        handle.tree_seed_state("llama-3", TreeKind::Token),
        TreeSeedState::NoPolicy
    );

    policy_registry.on_worker_added("llama-3", Some("cache_aware"));
    let gen1 = match handle.tree_seed_state("llama-3", TreeKind::Token) {
        TreeSeedState::Unseeded(g) => g,
        other => panic!("expected Unseeded, got {other:?}"),
    };
    handle.mark_tree_seeded("llama-3", TreeKind::Token, gen1);
    assert_eq!(
        handle.tree_seed_state("llama-3", TreeKind::Token),
        TreeSeedState::Seeded(gen1)
    );

    policy_registry.on_model_unserved("llama-3");
    policy_registry.on_worker_added("llama-3", Some("cache_aware"));
    let gen2 = match handle.tree_seed_state("llama-3", TreeKind::Token) {
        TreeSeedState::Unseeded(g) => g,
        other => panic!("replacement policy instance must start Unseeded, got {other:?}"),
    };
    assert_ne!(gen1, gen2);
    handle.mark_tree_seeded("llama-3", TreeKind::Token, gen1);
    assert_eq!(
        handle.tree_seed_state("llama-3", TreeKind::Token),
        TreeSeedState::Unseeded(gen2),
        "stale generation from replaced policy must not mark replacement seeded"
    );
}

#[tokio::test]
async fn bridge_propagates_deltas_and_repairs_across_prefill_and_decode_policies() {
    use kv_index::hash_token_path;

    let (handle, prefill, decode) = pd_handle(16, 16);
    let prefill_tokens: Vec<u32> = (0..32).collect();
    let decode_only_tokens: Vec<u32> = (100..132).collect();
    let decode_only_hash = hash_token_path(&decode_only_tokens);
    let decode_page = repair_page(
        "glm-5",
        TreeKind::Token,
        vec![tok_entry(
            decode_only_tokens.clone(),
            &[("http://d0:8000", 2)],
        )],
    );
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(prefill_tokens.clone(), &[("http://p0:8000", 1)])],
        )),
        1
    );
    assert_eq!(decode.apply_repair_page(&decode_page), 1);

    assert!(handle
        .lookup_repair_entry("glm-5", TreeKind::Token, decode_only_hash)
        .is_some());
    let streamed: Vec<Vec<u32>> = handle
        .open_repair_stream("glm-5", TreeKind::Token)
        .expect("primary tree policy stream")
        .filter_map(|e| match e {
            RepairEntry::Token { tokens, .. } => Some(tokens),
            RepairEntry::String { .. } => None,
        })
        .collect();
    assert!(
        streamed.contains(&prefill_tokens),
        "open_repair_stream must include primary tree policy entries"
    );

    assert_eq!(handle.apply_repair_page(&decode_page), 2);
    assert!(handle.apply_known_remote_insert(
        "glm-5",
        TreeKind::Token,
        decode_only_hash,
        "http://d1:8000",
    ));
    let decode_entry = decode
        .lookup_repair_entry("glm-5", TreeKind::Token, decode_only_hash)
        .expect("decode policy retains decode-only path");
    assert!(
        entry_urls(&decode_entry).contains(&"http://d1:8000".to_string()),
        "decode policy must receive remote delta even when prefill also knows the hash"
    );
}

#[tokio::test]
async fn bridge_lookup_repair_entry_merges_unhashed_split_nodes() {
    use kv_index::{hash_node_path, hash_token_path};

    let (handle, prefill, decode) = pd_handle(16, 16);

    let shared_str = "abc";
    let str_hash = hash_node_path(shared_str);
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![str_entry(shared_str, &[("http://p0:8000", 1)])],
        )),
        1
    );
    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![
                str_entry("abcX", &[("http://d0:8000", 1)]),
                str_entry("abcY", &[("http://d1:8000", 2)]),
            ],
        )),
        2
    );
    assert!(decode
        .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
        .is_none());

    let shared_tok: Vec<u32> = (0..32).collect();
    let tok_hash = hash_token_path(&shared_tok);
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(shared_tok.clone(), &[("http://p0:8000", 1)])],
        )),
        1
    );
    let ext_a: Vec<u32> = (0..32).chain(100..116).collect();
    let ext_b: Vec<u32> = (0..32).chain(200..216).collect();
    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![
                tok_entry(ext_a, &[("http://d0:8000", 1)]),
                tok_entry(ext_b, &[("http://d1:8000", 2)]),
            ],
        )),
        2
    );
    assert!(decode
        .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
        .is_none());

    let expected = vec!["http://d0:8000", "http://d1:8000", "http://p0:8000"];
    let str_merged = handle
        .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
        .expect("merged string entry");
    assert!(matches!(&str_merged, RepairEntry::String { path, .. } if path == shared_str));
    assert_eq!(entry_urls(&str_merged), expected);

    let tok_merged = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
        .expect("merged token entry");
    assert!(matches!(&tok_merged, RepairEntry::Token { tokens, .. } if *tokens == shared_tok));
    assert_eq!(entry_urls(&tok_merged), expected);
}

#[tokio::test]
async fn bridge_lookup_repair_entry_respects_different_block_sizes() {
    use kv_index::hash_token_path;

    let (handle, prefill_32, _decode_16) = pd_handle(32, 16);
    let tokens_48: Vec<u32> = (0..48).collect();
    let hash_48 = hash_token_path(&tokens_48);
    let hash_32 = hash_token_path(&tokens_48[..32]);
    assert_eq!(
        handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(tokens_48.clone(), &[("http://w0:8000", 1)])],
        )),
        2
    );

    assert!(
        prefill_32
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
            .is_none(),
        "32-token-block policy must not index 48-token hash on truncated 32-token node"
    );
    let entry_48 = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
        .expect("48-token hash resolves via 16-token-block policy");
    assert!(matches!(&entry_48, RepairEntry::Token { tokens, .. } if *tokens == tokens_48));
    assert_eq!(entry_urls(&entry_48), vec!["http://w0:8000"]);

    let entry_32 = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_32)
        .expect("32-token hash resolves via 32-token-block policy");
    assert!(matches!(&entry_32, RepairEntry::Token { tokens, .. } if *tokens == tokens_48[..32]));
    assert_eq!(entry_urls(&entry_32), vec!["http://w0:8000"]);
}

#[tokio::test]
async fn bridge_excludes_hash_mode_policies_from_mesh_trees() {
    use kv_index::hash_node_path;

    use crate::{config::CacheIndexKind, policies::CacheAwareConfig};

    let mut hash_policy_cfg = cache_aware_policy_config();
    if let PolicyConfig::CacheAware { cache_index, .. } = &mut hash_policy_cfg {
        *cache_index = CacheIndexKind::Hash;
    }
    let hash_handle =
        PolicyRegistryTreeHandle::new(Arc::new(PolicyRegistry::new(hash_policy_cfg.clone())));

    let text = "hash-mode-prefix";
    let text_hash = hash_node_path(text);
    let page = repair_page(
        "glm-5",
        TreeKind::String,
        vec![str_entry(text, &[("http://w0:8000", 1)])],
    );

    assert_eq!(
        hash_handle.tree_seed_state("glm-5", TreeKind::String),
        TreeSeedState::NoPolicy
    );
    assert!(!hash_handle.supports_hash_lookup("glm-5"));
    assert_eq!(hash_handle.apply_repair_page(&page), 0);
    assert!(hash_handle
        .open_repair_stream("glm-5", TreeKind::String)
        .is_none());
    assert!(hash_handle
        .lookup_repair_entry("glm-5", TreeKind::String, text_hash)
        .is_none());
    assert!(!hash_handle.apply_known_remote_insert(
        "glm-5",
        TreeKind::String,
        text_hash,
        "http://w1:8000"
    ));

    let mixed_registry = Arc::new(PolicyRegistry::new(hash_policy_cfg));
    let default_policy = mixed_registry.get_default_policy();
    let default_hash = as_cache_aware(default_policy.as_ref()).expect("hash-mode default");
    let prefill_tree = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    mixed_registry.set_prefill_policy(prefill_tree.clone());

    let mixed_handle = PolicyRegistryTreeHandle::new(mixed_registry);
    assert!(mixed_handle.supports_hash_lookup("glm-5"));
    let gen = match mixed_handle.tree_seed_state("glm-5", TreeKind::String) {
        TreeSeedState::Unseeded(g) => g,
        other => panic!("expected Unseeded for tree-mode prefill, got {other:?}"),
    };
    assert_eq!(mixed_handle.apply_repair_page(&page), 1);
    assert!(default_hash
        .open_repair_stream("glm-5", TreeKind::String)
        .is_none());
    assert!(prefill_tree
        .open_repair_stream("glm-5", TreeKind::String)
        .is_some());
    mixed_handle.mark_tree_seeded("glm-5", TreeKind::String, gen);
    assert_eq!(
        mixed_handle.tree_seed_state("glm-5", TreeKind::String),
        TreeSeedState::Seeded(gen)
    );
}

#[tokio::test]
async fn bridge_lookup_repair_entry_merges_over_eight_tenants_on_unhashed_split_nodes() {
    use kv_index::{hash_node_path, hash_token_path};

    let (handle, prefill, decode) = pd_handle(16, 16);

    let shared_str = "abc";
    let str_hash = hash_node_path(shared_str);
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![str_entry(shared_str, &[("http://p0:8000", 1)])],
        )),
        1
    );
    let eight_tenants: Vec<(Arc<str>, u64)> = (0..8)
        .map(|i| (Arc::from(format!("http://d{i}:8000")), (i + 1) as u64))
        .collect();
    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![
                RepairEntry::String {
                    path: "abcX".into(),
                    tenants: eight_tenants.clone(),
                },
                str_entry("abcY", &[("http://d8:8000", 9)]),
            ],
        )),
        2
    );
    assert!(decode
        .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
        .is_none());

    let shared_tok: Vec<u32> = (0..32).collect();
    let tok_hash = hash_token_path(&shared_tok);
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(shared_tok.clone(), &[("http://p0:8000", 1)])],
        )),
        1
    );
    let ext_a: Vec<u32> = (0..32).chain(100..116).collect();
    let ext_b: Vec<u32> = (0..32).chain(200..216).collect();
    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![
                RepairEntry::Token {
                    tokens: ext_a,
                    tenants: eight_tenants,
                },
                tok_entry(ext_b, &[("http://d8:8000", 9)]),
            ],
        )),
        2
    );
    assert!(decode
        .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
        .is_none());

    let mut expected: Vec<String> = (0..9).map(|i| format!("http://d{i}:8000")).collect();
    expected.push("http://p0:8000".to_string());
    expected.sort();

    let str_merged = handle
        .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
        .expect("merged uncapped string entry");
    assert!(matches!(&str_merged, RepairEntry::String { path, .. } if path == shared_str));
    assert_eq!(entry_urls(&str_merged), expected);

    let tok_merged = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
        .expect("merged uncapped token entry");
    assert!(matches!(&tok_merged, RepairEntry::Token { tokens, .. } if *tokens == shared_tok));
    assert_eq!(entry_urls(&tok_merged), expected);
}

#[tokio::test]
async fn bridge_open_repair_stream_skips_empty_prefill_tree_to_serve_decode() {
    let (handle, prefill, decode) = pd_handle(16, 16);

    // Registering a prefill worker initializes an empty token tree and a
    // root-only string tree.
    let prefill_worker = test_worker("http://p0:8000", WorkerType::Prefill);
    prefill.add_worker(prefill_worker.as_ref());
    assert_eq!(
        prefill
            .open_repair_stream("glm-5", TreeKind::Token)
            .expect("empty token tree")
            .count(),
        0
    );
    assert_eq!(
        handle
            .open_repair_stream("glm-5", TreeKind::Token)
            .expect("empty initialized tree returns empty stream")
            .count(),
        0
    );
    assert!(handle
        .open_repair_stream("unknown-model", TreeKind::Token)
        .is_none());

    let tokens_a: Vec<u32> = (0..32).collect();
    let tokens_b: Vec<u32> = (100..132).collect();
    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![
                tok_entry(tokens_a.clone(), &[("http://d0:8000", 1)]),
                tok_entry(tokens_b.clone(), &[("http://d1:8000", 2)]),
            ],
        )),
        2
    );

    let streamed: Vec<Vec<u32>> = handle
        .open_repair_stream("glm-5", TreeKind::Token)
        .expect("bridge skips empty prefill tree and serves decode stream")
        .filter_map(|entry| match entry {
            RepairEntry::Token { tokens, .. } => Some(tokens),
            RepairEntry::String { .. } => None,
        })
        .collect();
    assert_eq!(streamed.first(), Some(&Vec::<u32>::new()));
    let non_empty: Vec<&Vec<u32>> = streamed.iter().filter(|t| !t.is_empty()).collect();
    assert_eq!(non_empty.len(), 2);
    assert!(non_empty.contains(&&tokens_a));
    assert!(non_empty.contains(&&tokens_b));

    let prefill_str_paths: Vec<String> = prefill
        .open_repair_stream("glm-5", TreeKind::String)
        .expect("root-only string tree")
        .filter_map(|e| match e {
            RepairEntry::String { path, .. } => Some(path),
            RepairEntry::Token { .. } => None,
        })
        .collect();
    assert_eq!(prefill_str_paths, vec![String::new()]);

    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![
                str_entry("decode-prefix-a", &[("http://d0:8000", 1)]),
                str_entry("decode-prefix-b", &[("http://d1:8000", 2)]),
            ],
        )),
        2
    );

    let (bound_policy_id, str_stream) = handle
        .open_repair_stream_bound("glm-5", TreeKind::String, None, None)
        .expect("bridge skips root-only prefill string tree and serves decode");
    assert_eq!(bound_policy_id, decode.instance_id());
    let str_paths: Vec<String> = str_stream
        .filter_map(|e| match e {
            RepairEntry::String { path, .. } => Some(path),
            RepairEntry::Token { .. } => None,
        })
        .collect();
    assert_eq!(str_paths.first(), Some(&String::new()));
    assert!(str_paths.contains(&"decode-prefix-a".to_string()));
    assert!(str_paths.contains(&"decode-prefix-b".to_string()));

    // Once prefill receives a prompt, bound retry still reopens decode cleanly.
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![str_entry("prefill-first-prompt", &[("http://p0:8000", 3)])],
        )),
        1
    );
    let (reopened_id, reopened_stream) = handle
        .open_repair_stream_bound("glm-5", TreeKind::String, Some(bound_policy_id), None)
        .expect("bound retry must keep reopening decode policy");
    assert_eq!(reopened_id, decode.instance_id());
    let reopened_paths: Vec<String> = reopened_stream
        .filter_map(|e| match e {
            RepairEntry::String { path, .. } => Some(path),
            RepairEntry::Token { .. } => None,
        })
        .collect();
    assert!(reopened_paths.contains(&"decode-prefix-a".to_string()));
    assert!(reopened_paths.contains(&"decode-prefix-b".to_string()));
    assert!(!reopened_paths.contains(&"prefill-first-prompt".to_string()));
    assert!(handle
        .open_repair_stream_bound("glm-5", TreeKind::String, Some(u64::MAX), None)
        .is_none());

    // A pinned policy that becomes root-only returns None so the responder
    // restarts from entry 0 against a populated sibling policy.
    let (pinned_handle, prefill_populated, decode_root_only) = pd_handle(16, 16);
    let decode_worker = test_worker("http://d0:8000", WorkerType::Decode);
    decode_root_only.add_worker(decode_worker.as_ref());
    assert_eq!(
        prefill_populated.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![str_entry("prefill-live-prefix", &[("http://p0:8000", 1)])],
        )),
        1
    );
    assert!(
        pinned_handle
            .open_repair_stream_bound(
                "glm-5",
                TreeKind::String,
                Some(decode_root_only.instance_id()),
                None,
            )
            .is_none(),
        "pinned root-only policy must return None so responder restarts from 0 on populated sibling"
    );
    let (fallback_id, fallback_stream) = pinned_handle
        .open_repair_stream_bound("glm-5", TreeKind::String, None, None)
        .expect("restart-from-0 fallback opens populated prefill stream");
    assert_eq!(fallback_id, prefill_populated.instance_id());
    let fallback_paths: Vec<String> = fallback_stream
        .filter_map(|e| match e {
            RepairEntry::String { path, .. } => Some(path),
            RepairEntry::Token { .. } => None,
        })
        .collect();
    assert!(fallback_paths.contains(&"prefill-live-prefix".to_string()));
}

#[tokio::test]
async fn decode_selection_finds_cached_worker_past_eight_prefill_deltas() {
    use kv_index::{hash_node_path, hash_token_path};

    use crate::policies::LoadBalancingPolicy;

    let (handle, _prefill, decode) = pd_handle(16, 16);
    let shared_tokens: Vec<u32> = (100..132).collect();
    let token_hash = hash_token_path(&shared_tokens);
    let shared_text = "shared-pd-prompt-prefix-for-decode-selection";
    let text_hash = hash_node_path(shared_text);
    let cached_url = "http://d-cached:8000";

    assert_eq!(
        handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(shared_tokens.clone(), &[(cached_url, 1)])],
        )),
        2
    );
    assert_eq!(
        handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::String,
            vec![str_entry(shared_text, &[(cached_url, 1)])],
        )),
        2
    );
    for idx in 0..24 {
        let prefill_url = format!("http://p{idx}:8000");
        assert!(handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            token_hash,
            &prefill_url,
        ));
        assert!(handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::String,
            text_hash,
            &prefill_url,
        ));
    }

    let small_workers = vec![
        test_worker("http://d-cold:8000", WorkerType::Decode),
        test_worker(cached_url, WorkerType::Decode),
    ];
    let picked_tok = decode
        .select_worker(
            &small_workers,
            &SelectWorkerInfo {
                tokens: Some(&shared_tokens),
                ..Default::default()
            },
        )
        .expect("token decode selection");
    assert_eq!(small_workers[picked_tok].url(), cached_url);
    let picked_text = decode
        .select_worker(
            &small_workers,
            &SelectWorkerInfo {
                request_text: Some(shared_text),
                ..Default::default()
            },
        )
        .expect("string decode selection");
    assert_eq!(small_workers[picked_text].url(), cached_url);

    let mut large_workers: Vec<Arc<dyn Worker>> = (0..35)
        .map(|i| test_worker(&format!("http://d-cold-{i}:8000"), WorkerType::Decode))
        .collect();
    large_workers.push(test_worker(cached_url, WorkerType::Decode));
    let picked_large = decode
        .select_worker(
            &large_workers,
            &SelectWorkerInfo {
                tokens: Some(&shared_tokens),
                ..Default::default()
            },
        )
        .expect("large-pool token decode selection");
    assert_eq!(large_workers[picked_large].url(), cached_url);
}

#[tokio::test]
async fn heterogeneous_block_size_peer_applies_subsequent_deltas_without_repeated_repair() {
    use kv_index::hash_token_path;

    use crate::policies::CacheAwareConfig;

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let policy_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    policy_registry.set_prefill_policy(policy_32.clone());
    let handle = PolicyRegistryTreeHandle::new(policy_registry);

    let tokens_48: Vec<u32> = (1..=48).collect();
    let hash_48 = hash_token_path(&tokens_48);
    let hash_32 = hash_token_path(&tokens_48[..32]);

    assert_eq!(
        handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(tokens_48.clone(), &[("http://w0:8000", 1)])],
        )),
        1
    );
    assert!(
        handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://w1:8000"),
        "32-token policy must accept subsequent 48-token deltas via eviction-aware alias"
    );
    assert!(handle
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
        .is_none());
    let entry_32 = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_32)
        .expect("32-token canonical entry");
    assert!(matches!(&entry_32, RepairEntry::Token { tokens, .. } if *tokens == tokens_48[..32]));
    assert_eq!(
        entry_urls(&entry_32),
        vec!["http://w0:8000", "http://w1:8000"]
    );

    policy_32.evict_cache(0);
    assert!(!handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://w2:8000"));
}

#[tokio::test]
async fn truncated_prefill_alias_does_not_suppress_repair_for_evicted_finer_decode_policy() {
    use kv_index::hash_token_path;

    let (handle, _prefill_32, decode_16) = pd_handle(32, 16);
    let tokens_48: Vec<u32> = (1..=48).collect();
    let hash_48 = hash_token_path(&tokens_48);
    let page = repair_page(
        "glm-5",
        TreeKind::Token,
        vec![tok_entry(tokens_48.clone(), &[("http://d0:8000", 1)])],
    );
    assert_eq!(handle.apply_repair_page(&page), 2);
    assert!(handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://d1:8000"));

    decode_16.evict_cache(0);
    assert!(
        !handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://d2:8000"),
        "truncated prefill alias must not suppress repair when a finer decode policy missed"
    );
    assert!(decode_16
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
        .is_none());

    assert_eq!(handle.apply_repair_page(&page), 2);
    assert!(handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://d3:8000"));
    let restored = decode_16
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
        .expect("repaired 16-token decode policy restores exact 48-token entry");
    assert!(matches!(&restored, RepairEntry::Token { tokens, .. } if *tokens == tokens_48));
    let urls = entry_urls(&restored);
    assert!(urls.contains(&"http://d0:8000".to_string()));
    assert!(urls.contains(&"http://d3:8000".to_string()));

    // Equal-granularity sibling (32 + 32): if decode_32 evicts while prefill_32
    // keeps its 48-token alias, repair still runs; a 64-token sibling (> 48)
    // that cannot store 48 tokens does not trigger a futile repair loop.
    let (eq_handle, _eq_prefill_32, eq_decode_32) = pd_handle(32, 32);
    assert_eq!(eq_handle.apply_repair_page(&page), 2);
    eq_decode_32.evict_cache(0);
    assert!(
        !eq_handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://d4:8000"),
        "alias hit on prefill_32 must not suppress repair when equal-block decode_32 missed"
    );
    let (coarse_handle, _coarse_prefill_32, _coarse_decode_64) = pd_handle(32, 64);
    assert_eq!(coarse_handle.apply_repair_page(&page), 2);
    assert!(
        coarse_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            hash_48,
            "http://d5:8000"
        ),
        "a 64-token sibling incapable of storing a 48-token prefix must not loop repairs"
    );
}

#[tokio::test]
async fn exact_decode_hit_updates_live_aligned_prefill_prefix_after_alias_eviction() {
    use kv_index::hash_token_path;

    let (handle, prefill_32, _decode_16) = pd_handle(32, 16);
    let shared_32: Vec<u32> = (1..=32).collect();
    let hash_32 = hash_token_path(&shared_32);

    // Seed 260 distinct suffixes sharing `shared_32` in one bulk repair page;
    // `prefill_32`'s per-node alias table caps at 256 so the 260th suffix
    // (`target_48`) is not aliased on `prefill_32`, while `decode_16` holds
    // all 260 exact 48-token nodes.
    let mut entries = Vec::with_capacity(260);
    let mut target_48 = Vec::new();
    for idx in 0..260u32 {
        let mut suffix_48 = shared_32.clone();
        let base = 20_000 + idx * 16;
        suffix_48.extend(base..base + 16);
        if idx == 259 {
            target_48 = suffix_48.clone();
        }
        entries.push(tok_entry(suffix_48, &[("http://p0:8000", 1)]));
    }
    let target_hash_48 = hash_token_path(&target_48);
    assert_eq!(
        handle.apply_repair_page(&repair_page("glm-5", TreeKind::Token, entries)),
        260 * 2
    );
    assert!(
        !prefill_32.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            target_hash_48,
            "http://p-check:8000",
        ),
        "prefill_32 must not hold the 260th suffix alias beyond its 256 per-node cap"
    );

    assert!(handle.apply_known_remote_insert(
        "glm-5",
        TreeKind::Token,
        target_hash_48,
        "http://p-new:8000",
    ));
    let prefill_entry = prefill_32
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_32)
        .expect("prefill_32 still holds live aligned 32-token node");
    assert!(matches!(&prefill_entry, RepairEntry::Token { tokens, .. } if *tokens == shared_32));
    assert!(
        entry_urls(&prefill_entry).contains(&"http://p-new:8000".to_string()),
        "new prefill worker must be propagated to prefill_32's live aligned prefix"
    );

    // Coarser sibling (block_size = 64 > 48) that cannot store any page of a
    // 48-token exact hit must be skipped without creating an empty tree.
    let (skip_handle, skip_16, skip_64) = pd_handle(16, 64);
    assert_eq!(
        skip_16.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(target_48, &[("http://p0:8000", 1)])],
        )),
        1
    );
    assert!(skip_handle.apply_known_remote_insert(
        "glm-5",
        TreeKind::Token,
        target_hash_48,
        "http://p1:8000",
    ));
    assert!(
        skip_64
            .open_repair_stream("glm-5", TreeKind::Token)
            .is_none(),
        "incapable 64-token sibling must not have an empty tree created on 48-token exact hit"
    );
}

#[tokio::test]
async fn decode_selection_uses_deepest_ancestor_when_prefill_extends_suffix() {
    use kv_index::hash_token_path;

    use crate::policies::LoadBalancingPolicy;

    let (handle, prefill, decode) = pd_handle(16, 16);
    let prefix_32: Vec<u32> = (1..=32).collect();
    let mut extended_48 = prefix_32.clone();
    extended_48.extend(500..516);
    let hash_48 = hash_token_path(&extended_48);
    let cached_decode = "http://d-cached:8000";

    // Decode holds 32 tokens on `cached_decode`; prefill holds all 48 tokens.
    assert_eq!(
        decode.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(prefix_32, &[(cached_decode, 1)])],
        )),
        1
    );
    assert_eq!(
        prefill.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(extended_48.clone(), &[("http://p0:8000", 1)])],
        )),
        1
    );

    // Propagating a prefill delta for the 48-token suffix creates a 48-token
    // prefill-only child in `decode`. A subsequent decode request for all 48
    // tokens must walk up to the 32-token ancestor and pick `cached_decode`.
    assert!(handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://p1:8000"));
    let workers = vec![
        test_worker("http://d-cold:8000", WorkerType::Decode),
        test_worker(cached_decode, WorkerType::Decode),
    ];
    let picked = decode
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                tokens: Some(&extended_48),
                ..Default::default()
            },
        )
        .expect("decode selection");
    assert_eq!(
        workers[picked].url(),
        cached_decode,
        "prefill-only 48-token child must not hide cached decode worker at 32-token ancestor"
    );
}

#[tokio::test]
async fn heterogeneous_namespaced_tokens_realign_marker_padding() {
    use kv_index::hash_token_path;
    use openai_protocol::common::CachePartition;

    use crate::policies::{CacheAwareConfig, CacheNamespace, LoadBalancingPolicy};

    let (handle, prefill_16, decode_32) = pd_handle(16, 32);
    let partition = CachePartition {
        cache_salt: Some("tenant-a"),
        extra_key: None,
        lora_path: None,
    };
    let ns = CacheNamespace::derive(&partition).expect("non-empty partition");
    let prompt_32: Vec<u32> = (100..132).collect();
    let keyed_16 = ns.prefixed_tokens(&prompt_32, 16); // 16 marker + 32 prompt = 48
    let keyed_32 = ns.prefixed_tokens(&prompt_32, 32); // 32 marker + 32 prompt = 64
    let hash_16 = hash_token_path(&keyed_16);
    let hash_32 = hash_token_path(&keyed_32);
    let cached_decode = "http://d-cached:8000";

    // Seed 16-block key via repair page: `decode_32` must rebuild the marker
    // to 32 tokens before aligning the 32-token prompt so lookups and selection
    // probe the exact key `decode_32` generates for the same namespace.
    assert_eq!(
        handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(keyed_16, &[(cached_decode, 1)])],
        )),
        2
    );
    assert!(
        decode_32
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_32)
            .is_some(),
        "32-block policy must store rebuilt 32-padded namespace marker + prompt"
    );
    assert!(prefill_16
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_16)
        .is_some());

    let workers = vec![
        test_worker("http://d-cold:8000", WorkerType::Decode),
        test_worker(cached_decode, WorkerType::Decode),
    ];
    let picked = decode_32
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                tokens: Some(&prompt_32),
                cache_namespace: Some(ns),
                ..Default::default()
            },
        )
        .expect("namespaced decode selection");
    assert_eq!(
        workers[picked].url(),
        cached_decode,
        "rebuilt namespace marker must match decode_32 selection probes"
    );

    // Reverse direction (32 -> 16) plus incapable 64-block sibling: a 32-block
    // namespaced 32-token prompt (64 keyed tokens total, 32 prompt tokens) must
    // alias on `decode_16` with `prompt_len = 32` so an incapable `prefill_64`
    // sibling never triggers an infinite repair loop.
    let (mixed_handle, prefill_64, decode_16) = pd_handle(64, 16);
    assert_eq!(
        mixed_handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(keyed_32.clone(), &[("http://w0:8000", 1)])],
        )),
        2
    );
    assert!(
        decode_16
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_16)
            .is_some(),
        "16-block policy must store rebuilt 16-padded marker + 32-token prompt"
    );
    assert!(
        prefill_64
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_32)
            .is_none(),
        "64-block policy cannot store a 32-token prompt"
    );
    assert!(
        mixed_handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_32, "http://w1:8000"),
        "alias prompt_len (32 < 64) must not trigger repair for incapable 64-block sibling"
    );
    let updated_16 = decode_16
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_16)
        .expect("updated 16-block entry");
    assert_eq!(
        entry_urls(&updated_16),
        vec!["http://w0:8000", "http://w1:8000"]
    );

    // Marker-only namespaced key from a legacy/rolling-upgrade peer must still
    // be accepted across homogeneous and heterogeneous policies without repair
    // looping.
    let marker_only_16 = ns.prefixed_tokens(&[], 16);
    let marker_only_hash_16 = hash_token_path(&marker_only_16);
    let (legacy_handle, _legacy_16, _legacy_32) = pd_handle(16, 32);
    assert_eq!(
        legacy_handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(marker_only_16, &[("http://w0:8000", 1)])],
        )),
        2
    );
    assert!(
        legacy_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            marker_only_hash_16,
            "http://w1:8000",
        ),
        "marker-only namespaced delta must resolve cleanly without looping"
    );

    // 32-token-only receiver receiving a short 16-block namespaced prompt
    // (16 marker + 16 prompt = 32 keyed tokens, 16 prompt tokens): after one
    // repair confirms the key is unrepresentable under current policies,
    // subsequent deltas return `true` without repair looping and credit zero
    // prompt overlap. Installing a finer 16-block policy invalidates the
    // generation-scoped cache so the next delta repairs the new policy.
    let short_prompt_16: Vec<u32> = (700..716).collect();
    let short_keyed_16 = ns.prefixed_tokens(&short_prompt_16, 16);
    let short_hash_16 = hash_token_path(&short_keyed_16);
    let coarse_only_reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let coarse_only_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    coarse_only_reg.set_prefill_policy(coarse_only_32.clone());
    let coarse_only_handle = PolicyRegistryTreeHandle::new(coarse_only_reg.clone());

    assert!(!coarse_only_handle.apply_known_remote_insert(
        "glm-5",
        TreeKind::Token,
        short_hash_16,
        "http://w0:8000",
    ));
    assert_eq!(
        coarse_only_handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(short_keyed_16.clone(), &[("http://w0:8000", 1)])],
        )),
        1
    );
    assert!(
        coarse_only_32
            .lookup_repair_entry("glm-5", TreeKind::Token, short_hash_16)
            .is_none(),
        "32-token policy must not insert or credit overlap for 16-token namespaced prompt"
    );
    assert!(
        coarse_only_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            short_hash_16,
            "http://w1:8000",
        ),
        "confirmed unrepresentable namespaced key must not trigger repeated full-tree repair"
    );

    let new_decode_16 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    coarse_only_reg.set_decode_policy(new_decode_16.clone());
    assert!(
        !coarse_only_handle.apply_known_remote_insert(
            "glm-5",
            TreeKind::Token,
            short_hash_16,
            "http://w2:8000",
        ),
        "installing a 16-block policy must invalidate the generation-scoped unrepresentable cache"
    );
    assert_eq!(
        coarse_only_handle.apply_repair_page(&repair_page(
            "glm-5",
            TreeKind::Token,
            vec![tok_entry(short_keyed_16, &[("http://w2:8000", 1)])],
        )),
        2
    );
    assert!(new_decode_16
        .lookup_repair_entry("glm-5", TreeKind::Token, short_hash_16)
        .is_some());
}
