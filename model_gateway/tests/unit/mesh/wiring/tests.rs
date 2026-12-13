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

#[tokio::test]
async fn bridge_lookup_repair_entry_resolves_hashed_path() {
    use kv_index::hash_token_path;

    use crate::mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage};

    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let default_policy = policy_registry.get_default_policy();
    let cache_aware =
        as_cache_aware(default_policy.as_ref()).expect("default policy is cache-aware");
    let tokens: Vec<u32> = (0..32).collect();
    let path_hash = hash_token_path(&tokens);
    let seed = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: tokens.clone(),
            tenants: vec![(Arc::from("http://p0:8000"), 1)],
        }],
        next_cursor: None,
        is_last: true,
    };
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

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    policy_registry.set_prefill_policy(prefill.clone());
    policy_registry.set_decode_policy(decode.clone());

    let tokens: Vec<u32> = (0..32).collect();
    let path_hash = hash_token_path(&tokens);
    let prefill_page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: tokens.clone(),
            tenants: vec![(Arc::from("http://p0:8000"), 1)],
        }],
        next_cursor: None,
        is_last: true,
    };
    let decode_page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: tokens.clone(),
            tenants: vec![(Arc::from("http://d0:8000"), 2)],
        }],
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(prefill.apply_repair_page(&prefill_page), 1);
    assert_eq!(decode.apply_repair_page(&decode_page), 1);

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    let entry = handle
        .lookup_repair_entry("glm-5", TreeKind::Token, path_hash)
        .expect("merged entry across prefill and decode policies");
    match entry {
        RepairEntry::Token {
            tokens: found,
            tenants,
        } => {
            assert_eq!(found, tokens);
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert_eq!(urls, vec!["http://d0:8000", "http://p0:8000"]);
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }
}

#[tokio::test]
async fn bridge_seeded_state_clears_when_policy_is_replaced() {
    use crate::policies::TreeSeedState;

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let handle = PolicyRegistryTreeHandle::new(policy_registry.clone());

    // No cache-aware policy yet: must report NoPolicy so repairs are skipped.
    assert_eq!(
        handle.tree_seed_state("llama-3", TreeKind::Token),
        TreeSeedState::NoPolicy
    );
    handle.mark_tree_seeded("llama-3", TreeKind::Token, 1);
    assert_eq!(
        handle.tree_seed_state("llama-3", TreeKind::Token),
        TreeSeedState::NoPolicy
    );

    // Register a per-model cache-aware policy and mark it seeded using its
    // generation token.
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

    // Removing and re-registering the model policy creates a fresh tree
    // instance with a new generation token; stale generation marks must be
    // ignored and the replacement must start unseeded.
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

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    policy_registry.set_prefill_policy(prefill.clone());
    policy_registry.set_decode_policy(decode.clone());

    let prefill_tokens: Vec<u32> = (0..32).collect();
    let decode_only_tokens: Vec<u32> = (100..132).collect();
    let decode_only_hash = hash_token_path(&decode_only_tokens);
    assert_eq!(
        prefill.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: prefill_tokens.clone(),
                tenants: vec![(Arc::from("http://p0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );
    assert_eq!(
        decode.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: decode_only_tokens.clone(),
                tenants: vec![(Arc::from("http://d0:8000"), 2)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    // Targeted lookup hits decode-only entry; single-stream full repair walks
    // the primary tree policy without failing on Random default.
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

    // After full repair populates both policies with decode-only tokens, a
    // subsequent remote delta for another decode worker must update BOTH
    // policies that know the hash, not stop after prefill accepts it.
    let repair_page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: decode_only_tokens.clone(),
            tenants: vec![(Arc::from("http://d0:8000"), 2)],
        }],
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(handle.apply_repair_page(&repair_page), 2);
    assert!(handle.apply_known_remote_insert(
        "glm-5",
        TreeKind::Token,
        decode_only_hash,
        "http://d1:8000",
    ));
    let decode_entry = decode
        .lookup_repair_entry("glm-5", TreeKind::Token, decode_only_hash)
        .expect("decode policy retains decode-only path");
    match decode_entry {
        RepairEntry::Token { tenants, .. } => {
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert!(
                urls.contains(&"http://d1:8000"),
                "decode policy must receive remote delta even when prefill also knows the hash: {urls:?}"
            );
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }
}

#[tokio::test]
async fn bridge_lookup_repair_entry_merges_unhashed_split_nodes() {
    use kv_index::{hash_node_path, hash_token_path};

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    policy_registry.set_prefill_policy(prefill.clone());
    policy_registry.set_decode_policy(decode.clone());

    // StringTree: prefill hashes "abc" directly, while decode splits "abc"
    // via "abcX" and "abcY" so decode's "abc" node has path_hash == 0.
    let shared_str = "abc";
    let str_hash = hash_node_path(shared_str);
    assert_eq!(
        prefill.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![RepairEntry::String {
                path: shared_str.into(),
                tenants: vec![(Arc::from("http://p0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );
    for (suffix, url, epoch) in [("abcX", "http://d0:8000", 1), ("abcY", "http://d1:8000", 2)] {
        assert_eq!(
            decode.apply_repair_page(&TreeRepairPage {
                session_id: uuid::Uuid::nil(),
                model_id: "glm-5".into(),
                tree_kind: TreeKind::String,
                page_index: 0,
                entries: vec![RepairEntry::String {
                    path: suffix.into(),
                    tenants: vec![(Arc::from(url), epoch)],
                }],
                next_cursor: None,
                is_last: true,
            }),
            1
        );
    }
    assert!(
        decode
            .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
            .is_none(),
        "split prefix node in decode must not carry a hash"
    );

    // TokenTree: prefill hashes [0..32], while decode splits [0..32] via two
    // longer continuations so decode's [0..32] node has path_hash == 0.
    let shared_tok: Vec<u32> = (0..32).collect();
    let tok_hash = hash_token_path(&shared_tok);
    assert_eq!(
        prefill.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: shared_tok.clone(),
                tenants: vec![(Arc::from("http://p0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );
    let ext_a: Vec<u32> = (0..32).chain(100..116).collect();
    let ext_b: Vec<u32> = (0..32).chain(200..216).collect();
    for (ext, url, epoch) in [(ext_a, "http://d0:8000", 1), (ext_b, "http://d1:8000", 2)] {
        assert_eq!(
            decode.apply_repair_page(&TreeRepairPage {
                session_id: uuid::Uuid::nil(),
                model_id: "glm-5".into(),
                tree_kind: TreeKind::Token,
                page_index: 0,
                entries: vec![RepairEntry::Token {
                    tokens: ext,
                    tenants: vec![(Arc::from(url), epoch)],
                }],
                next_cursor: None,
                is_last: true,
            }),
            1
        );
    }
    assert!(
        decode
            .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
            .is_none(),
        "split token prefix node in decode must not carry a hash"
    );

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    match handle
        .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
        .expect("merged string entry")
    {
        RepairEntry::String { path, tenants } => {
            assert_eq!(path, shared_str);
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert_eq!(
                urls,
                vec!["http://d0:8000", "http://d1:8000", "http://p0:8000"]
            );
        }
        other @ RepairEntry::Token { .. } => panic!("expected String entry, got {other:?}"),
    }
    match handle
        .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
        .expect("merged token entry")
    {
        RepairEntry::Token { tokens, tenants } => {
            assert_eq!(tokens, shared_tok);
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert_eq!(
                urls,
                vec!["http://d0:8000", "http://d1:8000", "http://p0:8000"]
            );
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }
}

#[tokio::test]
async fn bridge_lookup_repair_entry_respects_different_block_sizes() {
    use kv_index::hash_token_path;

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    let decode_16 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    policy_registry.set_prefill_policy(prefill_32.clone());
    policy_registry.set_decode_policy(decode_16.clone());

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    let tokens_48: Vec<u32> = (0..48).collect();
    let hash_48 = hash_token_path(&tokens_48);
    let hash_32 = hash_token_path(&tokens_48[..32]);
    let page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: tokens_48.clone(),
            tenants: vec![(Arc::from("http://w0:8000"), 1)],
        }],
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(handle.apply_repair_page(&page), 2);

    assert!(
        prefill_32
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
            .is_none(),
        "32-token-block policy must not index 48-token hash on truncated 32-token node"
    );
    match handle
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
        .expect("48-token hash resolves via 16-token-block policy")
    {
        RepairEntry::Token { tokens, tenants } => {
            assert_eq!(tokens, tokens_48);
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert_eq!(urls, vec!["http://w0:8000"]);
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }
    match handle
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_32)
        .expect("32-token hash resolves via 32-token-block policy")
    {
        RepairEntry::Token { tokens, tenants } => {
            assert_eq!(tokens, tokens_48[..32]);
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert_eq!(urls, vec!["http://w0:8000"]);
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }
}

#[tokio::test]
async fn bridge_excludes_hash_mode_policies_from_mesh_trees() {
    use kv_index::hash_node_path;

    use crate::{
        config::CacheIndexKind,
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy, TreeSeedState},
    };

    let mut hash_policy_cfg = cache_aware_policy_config();
    if let PolicyConfig::CacheAware { cache_index, .. } = &mut hash_policy_cfg {
        *cache_index = CacheIndexKind::Hash;
    }
    let hash_only_registry = Arc::new(PolicyRegistry::new(hash_policy_cfg.clone()));
    let hash_handle = PolicyRegistryTreeHandle::new(hash_only_registry);

    let text = "hash-mode-prefix";
    let text_hash = hash_node_path(text);
    let page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![RepairEntry::String {
            path: text.into(),
            tenants: vec![(Arc::from("http://w0:8000"), 1)],
        }],
        next_cursor: None,
        is_last: true,
    };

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

    // Mixed deployment: hash-mode default + tree-mode prefill routes mesh
    // reads, writes, and seed tracking strictly through the tree-mode policy.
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

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    policy_registry.set_prefill_policy(prefill.clone());
    policy_registry.set_decode_policy(decode.clone());

    let shared_str = "abc";
    let str_hash = hash_node_path(shared_str);
    assert_eq!(
        prefill.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![RepairEntry::String {
                path: shared_str.into(),
                tenants: vec![(Arc::from("http://p0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );
    let decode_tenants_x: Vec<(Arc<str>, u64)> = (0..8)
        .map(|i| (Arc::from(format!("http://d{i}:8000")), (i + 1) as u64))
        .collect();
    assert_eq!(
        decode.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![
                RepairEntry::String {
                    path: "abcX".into(),
                    tenants: decode_tenants_x,
                },
                RepairEntry::String {
                    path: "abcY".into(),
                    tenants: vec![(Arc::from("http://d8:8000"), 9)],
                },
            ],
            next_cursor: None,
            is_last: true,
        }),
        2
    );
    assert!(
        decode
            .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
            .is_none(),
        "split string node in decode must miss direct hash lookup"
    );

    let shared_tok: Vec<u32> = (0..32).collect();
    let tok_hash = hash_token_path(&shared_tok);
    assert_eq!(
        prefill.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: shared_tok.clone(),
                tenants: vec![(Arc::from("http://p0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );
    let ext_a: Vec<u32> = (0..32).chain(100..116).collect();
    let ext_b: Vec<u32> = (0..32).chain(200..216).collect();
    let decode_tok_tenants_a: Vec<(Arc<str>, u64)> = (0..8)
        .map(|i| (Arc::from(format!("http://d{i}:8000")), (i + 1) as u64))
        .collect();
    assert_eq!(
        decode.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![
                RepairEntry::Token {
                    tokens: ext_a,
                    tenants: decode_tok_tenants_a,
                },
                RepairEntry::Token {
                    tokens: ext_b,
                    tenants: vec![(Arc::from("http://d8:8000"), 9)],
                },
            ],
            next_cursor: None,
            is_last: true,
        }),
        2
    );
    assert!(
        decode
            .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
            .is_none(),
        "split token node in decode must miss direct hash lookup"
    );

    let mut expected: Vec<String> = (0..9).map(|i| format!("http://d{i}:8000")).collect();
    expected.push("http://p0:8000".to_string());
    expected.sort();

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    match handle
        .lookup_repair_entry("glm-5", TreeKind::String, str_hash)
        .expect("merged uncapped string entry")
    {
        RepairEntry::String { path, tenants } => {
            assert_eq!(path, shared_str);
            let urls: Vec<String> = tenants.iter().map(|(t, _)| t.to_string()).collect();
            assert_eq!(urls, expected);
        }
        other @ RepairEntry::Token { .. } => panic!("expected String entry, got {other:?}"),
    }
    match handle
        .lookup_repair_entry("glm-5", TreeKind::Token, tok_hash)
        .expect("merged uncapped token entry")
    {
        RepairEntry::Token { tokens, tenants } => {
            assert_eq!(tokens, shared_tok);
            let urls: Vec<String> = tenants.iter().map(|(t, _)| t.to_string()).collect();
            assert_eq!(urls, expected);
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }
}

#[tokio::test]
async fn bridge_open_repair_stream_skips_empty_prefill_tree_to_serve_decode() {
    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    policy_registry.set_prefill_policy(prefill.clone());
    policy_registry.set_decode_policy(decode.clone());

    // Registering a prefill worker initializes an empty token tree whose
    // `open_repair_stream` returns `Some` with zero entries.
    let prefill_worker = BasicWorkerBuilder::new("http://p0:8000")
        .worker_type(WorkerType::Prefill)
        .model(openai_protocol::model_card::ModelCard::new("glm-5"))
        .health_config(no_health_check())
        .build();
    prefill.add_worker(&prefill_worker);
    let prefill_stream = prefill
        .open_repair_stream("glm-5", TreeKind::Token)
        .expect("registered prefill worker creates an empty token tree");
    assert_eq!(prefill_stream.count(), 0);

    // Before decode is populated, the bridge still returns `Some(empty)` for
    // the initialized model and `None` for an unknown model.
    let handle = PolicyRegistryTreeHandle::new(policy_registry);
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

    // Once decode holds entries, `open_repair_stream` must skip the empty
    // prefill tree and yield every decode entry including the peeked first one.
    let tokens_a: Vec<u32> = (0..32).collect();
    let tokens_b: Vec<u32> = (100..132).collect();
    assert_eq!(
        decode.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![
                RepairEntry::Token {
                    tokens: tokens_a.clone(),
                    tenants: vec![(Arc::from("http://d0:8000"), 1)],
                },
                RepairEntry::Token {
                    tokens: tokens_b.clone(),
                    tenants: vec![(Arc::from("http://d1:8000"), 2)],
                },
            ],
            next_cursor: None,
            is_last: true,
        }),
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
    // `TokenTree::iter_entries` yields the root entry (`[]`) first followed by
    // each non-empty path; verifying all three proves the peeked first entry
    // was preserved and neither decode path was dropped.
    assert_eq!(streamed.first(), Some(&Vec::<u32>::new()));
    let non_empty: Vec<&Vec<u32>> = streamed.iter().filter(|t| !t.is_empty()).collect();
    assert_eq!(non_empty.len(), 2);
    assert!(non_empty.contains(&&tokens_a));
    assert!(non_empty.contains(&&tokens_b));

    // String trees: `add_worker` populates a root-only `""` entry on prefill;
    // `open_repair_stream` must peek past the root-only entry to serve decode's
    // populated string tree, and pin the stream to decode's policy id so a
    // retry still reopens decode even after prefill receives its first prompt.
    let prefill_str_stream = prefill
        .open_repair_stream("glm-5", TreeKind::String)
        .expect("registered prefill worker creates a root-only string tree");
    let prefill_str_paths: Vec<String> = prefill_str_stream
        .filter_map(|e| match e {
            RepairEntry::String { path, .. } => Some(path),
            RepairEntry::Token { .. } => None,
        })
        .collect();
    assert_eq!(prefill_str_paths, vec![String::new()]);

    assert_eq!(
        decode.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![
                RepairEntry::String {
                    path: "decode-prefix-a".into(),
                    tenants: vec![(Arc::from("http://d0:8000"), 1)],
                },
                RepairEntry::String {
                    path: "decode-prefix-b".into(),
                    tenants: vec![(Arc::from("http://d1:8000"), 2)],
                },
            ],
            next_cursor: None,
            is_last: true,
        }),
        2
    );

    let (bound_policy_id, str_stream) = handle
        .open_repair_stream_bound("glm-5", TreeKind::String, None)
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

    // Once prefill receives a prompt, an unbound open picks prefill, while a
    // bound retry with `decode.instance_id()` still reopens decode cleanly.
    assert_eq!(
        prefill.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![RepairEntry::String {
                path: "prefill-first-prompt".into(),
                tenants: vec![(Arc::from("http://p0:8000"), 3)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );
    let (reopened_id, reopened_stream) = handle
        .open_repair_stream_bound("glm-5", TreeKind::String, Some(bound_policy_id))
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
    assert!(
        handle
            .open_repair_stream_bound("glm-5", TreeKind::String, Some(u64::MAX))
            .is_none(),
        "unknown or replaced policy id must return None rather than switching trees"
    );

    // If a pinned policy loses all cached prefixes and becomes root-only,
    // `open_repair_stream_bound(Some(id))` must return `None` so the responder
    // restarts from entry 0 against a populated sibling policy instead of
    // skipping past the root and emitting an empty terminal page.
    let prefill_only_root_id = {
        let decode_only_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
        let prefill_populated =
            Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
        let decode_root_only = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
        decode_only_registry.set_prefill_policy(prefill_populated.clone());
        decode_only_registry.set_decode_policy(decode_root_only.clone());

        let decode_worker = BasicWorkerBuilder::new("http://d0:8000")
            .worker_type(WorkerType::Decode)
            .model(openai_protocol::model_card::ModelCard::new("glm-5"))
            .health_config(no_health_check())
            .build();
        decode_root_only.add_worker(&decode_worker);
        assert_eq!(
            prefill_populated.apply_repair_page(&TreeRepairPage {
                session_id: uuid::Uuid::nil(),
                model_id: "glm-5".into(),
                tree_kind: TreeKind::String,
                page_index: 0,
                entries: vec![RepairEntry::String {
                    path: "prefill-live-prefix".into(),
                    tenants: vec![(Arc::from("http://p0:8000"), 1)],
                }],
                next_cursor: None,
                is_last: true,
            }),
            1
        );

        let pinned_handle = PolicyRegistryTreeHandle::new(decode_only_registry);
        assert!(
            pinned_handle
                .open_repair_stream_bound("glm-5", TreeKind::String, Some(decode_root_only.instance_id()))
                .is_none(),
            "pinned root-only policy must return None so responder restarts from 0 on populated sibling"
        );
        let (fallback_id, fallback_stream) = pinned_handle
            .open_repair_stream_bound("glm-5", TreeKind::String, None)
            .expect("restart-from-0 fallback opens populated prefill stream");
        assert_eq!(fallback_id, prefill_populated.instance_id());
        let fallback_paths: Vec<String> = fallback_stream
            .filter_map(|e| match e {
                RepairEntry::String { path, .. } => Some(path),
                RepairEntry::Token { .. } => None,
            })
            .collect();
        assert!(fallback_paths.contains(&"prefill-live-prefix".to_string()));
        fallback_id
    };
    assert_ne!(prefill_only_root_id, 0);
}

#[tokio::test]
async fn decode_selection_finds_cached_worker_past_eight_prefill_deltas() {
    use kv_index::{hash_node_path, hash_token_path};

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    policy_registry.set_prefill_policy(prefill.clone());
    policy_registry.set_decode_policy(decode.clone());

    let handle = PolicyRegistryTreeHandle::new(policy_registry);

    // Seed both policies with a shared token prefix and string prefix owned by
    // the cached decode worker, then fan out 24 prefill worker deltas (> 8 cap)
    // through the bridge so both trees accumulate all 24 prefill URLs.
    let shared_tokens: Vec<u32> = (100..132).collect();
    let token_hash = hash_token_path(&shared_tokens);
    let shared_text = "shared-pd-prompt-prefix-for-decode-selection";
    let text_hash = hash_node_path(shared_text);
    let cached_url = "http://d-cached:8000";

    assert_eq!(
        handle.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: shared_tokens.clone(),
                tenants: vec![(Arc::from(cached_url), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        2
    );
    assert_eq!(
        handle.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::String,
            page_index: 0,
            entries: vec![RepairEntry::String {
                path: shared_text.into(),
                tenants: vec![(Arc::from(cached_url), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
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

    // Small pool (<= 32 healthy decode workers): cold decode worker is first so
    // any missed cache lookup falls back to index 0 instead of `cached_url`.
    let make_decode_worker = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Decode)
                .model(openai_protocol::model_card::ModelCard::new("glm-5"))
                .health_config(no_health_check())
                .build(),
        )
    };
    let small_workers = vec![
        make_decode_worker("http://d-cold:8000"),
        make_decode_worker(cached_url),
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
    assert_eq!(
        small_workers[picked_tok].url(),
        cached_url,
        "decode token selection must pick cached decode worker despite 24 prefill deltas"
    );
    let picked_text = decode
        .select_worker(
            &small_workers,
            &SelectWorkerInfo {
                request_text: Some(shared_text),
                ..Default::default()
            },
        )
        .expect("string decode selection");
    assert_eq!(
        small_workers[picked_text].url(),
        cached_url,
        "decode string selection must pick cached decode worker despite 24 prefill deltas"
    );

    // Large pool (> 32 healthy decode workers) exercises the HashSet eligibility path.
    let mut large_workers: Vec<Arc<dyn Worker>> = (0..35)
        .map(|i| make_decode_worker(&format!("http://d-cold-{i}:8000")))
        .collect();
    large_workers.push(make_decode_worker(cached_url));
    let picked_large = decode
        .select_worker(
            &large_workers,
            &SelectWorkerInfo {
                tokens: Some(&shared_tokens),
                ..Default::default()
            },
        )
        .expect("large-pool token decode selection");
    assert_eq!(
        large_workers[picked_large].url(),
        cached_url,
        "large-pool decode selection must also find cached decode worker past 24 prefill deltas"
    );
}

#[tokio::test]
async fn heterogeneous_block_size_peer_applies_subsequent_deltas_without_repeated_repair() {
    use kv_index::hash_token_path;

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    // Peer with only a 32-token-block policy receives a 48-token repair entry
    // produced by a 16-token-block peer.
    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let policy_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    }));
    policy_registry.set_prefill_policy(policy_32.clone());
    let handle = PolicyRegistryTreeHandle::new(policy_registry);

    let tokens_48: Vec<u32> = (1..=48).collect();
    let hash_48 = hash_token_path(&tokens_48);
    let hash_32 = hash_token_path(&tokens_48[..32]);

    assert_eq!(
        handle.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries: vec![RepairEntry::Token {
                tokens: tokens_48.clone(),
                tenants: vec![(Arc::from("http://w0:8000"), 1)],
            }],
            next_cursor: None,
            is_last: true,
        }),
        1
    );

    // Subsequent deltas carrying the 48-token hash must hit locally instead of
    // returning false and re-triggering a full tree repair.
    assert!(
        handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://w1:8000"),
        "32-token policy must accept subsequent 48-token deltas via eviction-aware alias"
    );
    // Exact-path lookup stays strictly keyed by the aligned 32-token hash.
    assert!(
        handle
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
            .is_none(),
        "32-token policy must not serve a truncated 32-token entry for a 48-token lookup"
    );
    match handle
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_32)
        .expect("32-token canonical entry still resolves with both repaired and delta tenants")
    {
        RepairEntry::Token { tokens, tenants } => {
            assert_eq!(tokens, tokens_48[..32]);
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert_eq!(urls, vec!["http://w0:8000", "http://w1:8000"]);
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }

    // Evicting the aligned 32-token node invalidates the 48-token alias too.
    policy_32.evict_cache(0);
    assert!(
        !handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://w2:8000"),
        "evicting the aligned node must invalidate its remote hash alias"
    );
}

#[tokio::test]
async fn truncated_prefill_alias_does_not_suppress_repair_for_evicted_finer_decode_policy() {
    use kv_index::hash_token_path;

    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill_32 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 32,
        ..CacheAwareConfig::default()
    }));
    let decode_16 = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 16,
        ..CacheAwareConfig::default()
    }));
    policy_registry.set_prefill_policy(prefill_32.clone());
    policy_registry.set_decode_policy(decode_16.clone());
    let handle = PolicyRegistryTreeHandle::new(policy_registry);

    let tokens_48: Vec<u32> = (1..=48).collect();
    let hash_48 = hash_token_path(&tokens_48);
    let page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: tokens_48.clone(),
            tenants: vec![(Arc::from("http://d0:8000"), 1)],
        }],
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(handle.apply_repair_page(&page), 2);

    // While decode holds the exact 48-token node, deltas hit canonically and
    // do not trigger repair.
    assert!(handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://d1:8000"));

    // Once the 16-token decode tree evicts the 48-token path while the 32-token
    // prefill tree still holds its truncated alias, the next delta must return
    // `false` so TreeSyncAdapter requests repair to restore decode's full path.
    decode_16.evict_cache(0);
    assert!(
        !handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://d2:8000"),
        "truncated prefill alias must not suppress repair when a finer decode policy missed"
    );
    assert!(
        decode_16
            .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
            .is_none(),
        "decode tree still lacks the evicted 48-token path before repair"
    );

    // After repair repopulates decode, subsequent deltas hit canonically again.
    assert_eq!(handle.apply_repair_page(&page), 2);
    assert!(handle.apply_known_remote_insert("glm-5", TreeKind::Token, hash_48, "http://d3:8000"));
    match decode_16
        .lookup_repair_entry("glm-5", TreeKind::Token, hash_48)
        .expect("repaired 16-token decode policy restores exact 48-token entry")
    {
        RepairEntry::Token { tokens, tenants } => {
            assert_eq!(tokens, tokens_48);
            let urls: Vec<&str> = tenants.iter().map(|(t, _)| t.as_ref()).collect();
            assert!(urls.contains(&"http://d0:8000"));
            assert!(urls.contains(&"http://d3:8000"));
        }
        other @ RepairEntry::String { .. } => panic!("expected Token entry, got {other:?}"),
    }
}
