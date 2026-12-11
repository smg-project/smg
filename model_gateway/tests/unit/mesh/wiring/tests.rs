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
async fn bridge_open_repair_stream_walks_both_prefill_and_decode_policies() {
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
    // Targeted lookup hits decode-only entry; full fallback stream must also
    // include entries from both prefill and decode policies.
    assert!(handle
        .lookup_repair_entry("glm-5", TreeKind::Token, decode_only_hash)
        .is_some());
    let streamed: Vec<Vec<u32>> = handle
        .open_repair_stream("glm-5", TreeKind::Token)
        .expect("chained stream across prefill and decode policies")
        .filter_map(|e| match e {
            RepairEntry::Token { tokens, .. } => Some(tokens),
            RepairEntry::String { .. } => None,
        })
        .collect();
    assert!(
        streamed.contains(&prefill_tokens),
        "open_repair_stream must include prefill policy entries"
    );
    assert!(
        streamed.contains(&decode_only_tokens),
        "open_repair_stream must include decode-only policy entries"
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
async fn bridge_open_repair_stream_deduplicates_shared_paths_across_policies() {
    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let policy_registry = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let default_policy = policy_registry.get_default_policy();
    let default_ca =
        as_cache_aware(default_policy.as_ref()).expect("default policy is cache-aware");
    let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
    policy_registry.set_prefill_policy(prefill.clone());
    policy_registry.set_decode_policy(decode.clone());

    let shared_tokens: Vec<u32> = (0..32).collect();
    let decode_only_tokens: Vec<u32> = (64..96).collect();
    let page_for = |tokens: Vec<u32>, tenant: &str, epoch: u64| TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens,
            tenants: vec![(Arc::from(tenant), epoch)],
        }],
        next_cursor: None,
        is_last: true,
    };

    assert_eq!(
        default_ca.apply_repair_page(&page_for(shared_tokens.clone(), "http://shared:8000", 1)),
        1
    );
    assert_eq!(
        prefill.apply_repair_page(&page_for(shared_tokens.clone(), "http://p0:8000", 2)),
        1
    );
    assert_eq!(
        decode.apply_repair_page(&page_for(shared_tokens.clone(), "http://d0:8000", 3)),
        1
    );
    assert_eq!(
        decode.apply_repair_page(&page_for(decode_only_tokens.clone(), "http://d0:8000", 4)),
        1
    );

    let handle = PolicyRegistryTreeHandle::new(policy_registry);
    let entries: Vec<RepairEntry> = handle
        .open_repair_stream("glm-5", TreeKind::Token)
        .expect("deduplicated stream across default, prefill, and decode policies")
        .collect();

    let shared_entries: Vec<&Vec<(Arc<str>, u64)>> = entries
        .iter()
        .filter_map(|e| match e {
            RepairEntry::Token { tokens, tenants } if *tokens == shared_tokens => Some(tenants),
            _ => None,
        })
        .collect();
    assert_eq!(
        shared_entries.len(),
        1,
        "shared path across three cache-aware policies must be emitted once, not repeated"
    );
    let shared_urls: Vec<&str> = shared_entries[0].iter().map(|(t, _)| t.as_ref()).collect();
    assert_eq!(
        shared_urls,
        vec!["http://d0:8000", "http://p0:8000", "http://shared:8000"]
    );

    let decode_only_count = entries
        .iter()
        .filter(|e| matches!(e, RepairEntry::Token { tokens, .. } if *tokens == decode_only_tokens))
        .count();
    assert_eq!(
        decode_only_count, 1,
        "decode-only path must still be streamed once"
    );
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
async fn bridge_open_repair_stream_order_is_independent_of_policy_assignment() {
    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let build_peer =
        |prefill_entries: Vec<RepairEntry>, decode_entries: Vec<RepairEntry>, kind: TreeKind| {
            let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
            let prefill = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
            let decode = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig::default()));
            registry.set_prefill_policy(prefill.clone());
            registry.set_decode_policy(decode.clone());
            assert_eq!(
                prefill.apply_repair_page(&TreeRepairPage {
                    session_id: uuid::Uuid::nil(),
                    model_id: "glm-5".into(),
                    tree_kind: kind,
                    page_index: 0,
                    entries: prefill_entries,
                    next_cursor: None,
                    is_last: true,
                }),
                2
            );
            assert_eq!(
                decode.apply_repair_page(&TreeRepairPage {
                    session_id: uuid::Uuid::nil(),
                    model_id: "glm-5".into(),
                    tree_kind: kind,
                    page_index: 0,
                    entries: decode_entries,
                    next_cursor: None,
                    is_last: true,
                }),
                2
            );
            PolicyRegistryTreeHandle::new(registry)
                .open_repair_stream("glm-5", kind)
                .expect("merged stream")
                .collect::<Vec<_>>()
        };

    let normalize = |entries: Vec<RepairEntry>| -> Vec<(Vec<u8>, Vec<String>)> {
        entries
            .into_iter()
            .map(|e| match e {
                RepairEntry::String { path, tenants } => (
                    path.into_bytes(),
                    tenants.into_iter().map(|(t, _)| t.to_string()).collect(),
                ),
                RepairEntry::Token { tokens, tenants } => (
                    tokens.into_iter().flat_map(u32::to_le_bytes).collect(),
                    tenants.into_iter().map(|(t, _)| t.to_string()).collect(),
                ),
            })
            .collect()
    };

    let str_a = RepairEntry::String {
        path: "alpha/prefix".into(),
        tenants: vec![(Arc::from("http://w1:8000"), 1)],
    };
    let str_b = RepairEntry::String {
        path: "zeta/prefix".into(),
        tenants: vec![(Arc::from("http://w2:8000"), 2)],
    };
    let str_shared_1 = RepairEntry::String {
        path: "middle/shared".into(),
        tenants: vec![(Arc::from("http://w3:8000"), 3)],
    };
    let str_shared_2 = RepairEntry::String {
        path: "middle/shared".into(),
        tenants: vec![(Arc::from("http://w4:8000"), 4)],
    };
    let peer1_str = normalize(build_peer(
        vec![str_a.clone(), str_shared_1.clone()],
        vec![str_b.clone(), str_shared_2.clone()],
        TreeKind::String,
    ));
    let peer2_str = normalize(build_peer(
        vec![str_b, str_shared_2],
        vec![str_a, str_shared_1],
        TreeKind::String,
    ));
    assert_eq!(peer1_str, peer2_str);

    let tok_a = RepairEntry::Token {
        tokens: (0..32).collect(),
        tenants: vec![(Arc::from("http://w1:8000"), 1)],
    };
    let tok_b = RepairEntry::Token {
        tokens: (100..132).collect(),
        tenants: vec![(Arc::from("http://w2:8000"), 2)],
    };
    let tok_shared_1 = RepairEntry::Token {
        tokens: (50..82).collect(),
        tenants: vec![(Arc::from("http://w3:8000"), 3)],
    };
    let tok_shared_2 = RepairEntry::Token {
        tokens: (50..82).collect(),
        tenants: vec![(Arc::from("http://w4:8000"), 4)],
    };
    let peer1_tok = normalize(build_peer(
        vec![tok_a.clone(), tok_shared_1.clone()],
        vec![tok_b.clone(), tok_shared_2.clone()],
        TreeKind::Token,
    ));
    let peer2_tok = normalize(build_peer(
        vec![tok_b, tok_shared_2],
        vec![tok_a, tok_shared_1],
        TreeKind::Token,
    ));
    assert_eq!(peer1_tok, peer2_tok);
}

#[tokio::test]
async fn bridge_merge_repair_stream_matches_token_tree_traversal_order() {
    use crate::{
        mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage},
        policies::{CacheAwareConfig, CacheAwarePolicy},
    };

    let block_size = 16usize;
    let policy = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size,
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    let mut entries = Vec::new();
    for i in 0u32..40 {
        let base = i * 100;
        let path1: Vec<u32> = (base..base + 16).collect();
        let path2: Vec<u32> = (base..base + 32).collect();
        let path3: Vec<u32> = (base..base + 16).chain(base + 50..base + 66).collect();
        for tokens in [path1, path2, path3] {
            entries.push(RepairEntry::Token {
                tokens,
                tenants: vec![(Arc::from("http://w0:8000"), 1)],
            });
        }
    }
    assert_eq!(
        policy.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::nil(),
            model_id: "glm-5".into(),
            tree_kind: TreeKind::Token,
            page_index: 0,
            entries,
            next_cursor: None,
            is_last: true,
        }),
        120
    );

    let streamed: Vec<Vec<u32>> = policy
        .open_repair_stream("glm-5", TreeKind::Token)
        .expect("token stream")
        .filter_map(|e| match e {
            RepairEntry::Token { tokens, .. } => Some(tokens),
            RepairEntry::String { .. } => None,
        })
        .collect();
    assert!(streamed.len() >= 120);
    for pair in streamed.windows(2) {
        assert_eq!(
            cmp_token_entry_order(&pair[0], &pair[1], block_size),
            Ordering::Less,
            "TokenTree::iter_entries order must strictly match cmp_token_entry_order"
        );
    }
}
