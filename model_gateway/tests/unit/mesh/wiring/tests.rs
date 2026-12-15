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

#[tokio::test]
async fn bridge_returns_fallbacks_and_dispatches_default_policy() {
    use kv_index::hash_node_path;

    use crate::{mesh::adapters::tree_sync::TreeRepairPage, policies::TreeSeedState};

    let eh = PolicyRegistryTreeHandle::new(Arc::new(PolicyRegistry::new(PolicyConfig::Random)));
    assert_eq!(
        eh.tree_seed_state("m", TreeKind::String),
        TreeSeedState::NoPolicy
    );
    assert!(!eh.supports_hash_lookup("m"));
    assert!(eh.lookup_repair_entry("m", TreeKind::String, 42).is_none());
    assert!(!eh.apply_known_remote_insert("m", TreeKind::String, 42, "http://w"));
    assert!(eh.open_repair_stream("m", TreeKind::String).is_none());
    let empty_page = TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: UNKNOWN_MODEL_ID.into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: Vec::new(),
        next_cursor: None,
        is_last: true,
    };
    assert_eq!(eh.apply_repair_page(&empty_page), 0);

    let reg = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let def_pol = reg.get_default_policy();
    let ca = as_cache_aware(def_pol.as_ref()).expect("default policy is cache-aware");
    let text = "hello world";
    let seeded = TreeRepairPage {
        entries: vec![str_entry(text, &[("http://w0:8000", 1)])],
        ..empty_page.clone()
    };
    assert_eq!(ca.apply_repair_page(&seeded), 1);
    let handle = PolicyRegistryTreeHandle::new(reg);
    assert!(handle.apply_known_remote_insert(
        UNKNOWN_MODEL_ID,
        TreeKind::String,
        hash_node_path(text),
        "http://w1:8000"
    ));
    assert_eq!(handle.apply_repair_page(&empty_page), 0);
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
fn seed(h: &dyn TreeHandle, kind: TreeKind, entries: Vec<RepairEntry>) -> usize {
    h.apply_repair_page(&TreeRepairPage {
        session_id: uuid::Uuid::nil(),
        model_id: "glm-5".into(),
        tree_kind: kind,
        page_index: 0,
        entries,
        next_cursor: None,
        is_last: true,
    })
}
fn seed1_t(h: &dyn TreeHandle, tokens: &[u32], url: &str) -> usize {
    seed(
        h,
        TreeKind::Token,
        vec![tok_entry(tokens.to_vec(), &[(url, 1)])],
    )
}
fn seed1_s(h: &dyn TreeHandle, path: &str, url: &str) -> usize {
    seed(h, TreeKind::String, vec![str_entry(path, &[(url, 1)])])
}
fn ins_t(h: &dyn TreeHandle, hash: u64, url: &str) -> bool {
    h.apply_known_remote_insert("glm-5", TreeKind::Token, hash, url)
}
fn l_tok(h: &dyn TreeHandle, hash: u64) -> Option<RepairEntry> {
    h.lookup_repair_entry("glm-5", TreeKind::Token, hash)
}
fn mk_ca(bs: usize) -> Arc<CacheAwarePolicy> {
    use crate::policies::CacheAwareConfig;
    Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: bs,
        eviction_interval_secs: 0,
        ..Default::default()
    }))
}
type Ca = Arc<CacheAwarePolicy>;
fn pd_handle(p_blk: usize, d_blk: usize) -> (PolicyRegistryTreeHandle, Ca, Ca) {
    let reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let (p, d) = (mk_ca(p_blk), mk_ca(d_blk));
    reg.set_prefill_policy(p.clone());
    reg.set_decode_policy(d.clone());
    (PolicyRegistryTreeHandle::new(reg), p, d)
}
fn single_handle(bs: usize) -> (Arc<PolicyRegistry>, Ca, PolicyRegistryTreeHandle) {
    let (reg, p) = (
        Arc::new(PolicyRegistry::new(PolicyConfig::Random)),
        mk_ca(bs),
    );
    reg.set_prefill_policy(p.clone());
    (reg.clone(), p, PolicyRegistryTreeHandle::new(reg))
}
fn dw(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Decode)
            .model(openai_protocol::model_card::ModelCard::new("glm-5"))
            .health_config(no_health_check())
            .build(),
    )
}
fn pick<'a>(
    p: &CacheAwarePolicy,
    w: &'a [Arc<dyn Worker>],
    tokens: Option<&[u32]>,
    request_text: Option<&str>,
) -> &'a str {
    use crate::policies::LoadBalancingPolicy;
    let info = SelectWorkerInfo {
        request_text,
        tokens,
        ..Default::default()
    };
    w[p.select_worker(w, &info).unwrap()].url()
}
fn entry_urls(e: &RepairEntry) -> Vec<String> {
    let ts = match e {
        RepairEntry::String { tenants, .. } | RepairEntry::Token { tenants, .. } => tenants,
    };
    ts.iter().map(|(t, _)| t.to_string()).collect()
}
fn urls_tok(h: &dyn TreeHandle, hash: u64) -> Vec<String> {
    entry_urls(&l_tok(h, hash).unwrap())
}
fn stream_strs(s: Box<dyn Iterator<Item = RepairEntry> + Send>) -> Vec<String> {
    s.filter_map(|e| match e {
        RepairEntry::String { path, .. } => Some(path),
        RepairEntry::Token { .. } => None,
    })
    .collect()
}

#[tokio::test]
async fn bridge_lookup_and_merge_across_policies_and_block_sizes() {
    use kv_index::{hash_node_path, hash_token_path};

    let def_reg = Arc::new(PolicyRegistry::new(cache_aware_policy_config()));
    let def_pol = def_reg.get_default_policy();
    let toks: Vec<u32> = (0..32).collect();
    let h_tok = hash_token_path(&toks);
    let def = as_cache_aware(def_pol.as_ref()).unwrap();
    assert_eq!(seed1_t(def, &toks, "http://p0:8000"), 1);
    let def_h = PolicyRegistryTreeHandle::new(def_reg);
    assert_eq!(urls_tok(&def_h, h_tok), ["http://p0:8000"]);
    assert!(l_tok(&def_h, 12345).is_none());

    // Split nodes (>8 tenants) still merge across prefill and decode by prefix.
    let (pd_s, pre_s, dec_s) = pd_handle(16, 16);
    assert_eq!(seed1_t(pre_s.as_ref(), &toks, "http://p0:8000"), 1);
    assert_eq!(seed1_t(dec_s.as_ref(), &toks, "http://d0:8000"), 1);
    assert_eq!(
        urls_tok(&pd_s, h_tok),
        vec!["http://d0:8000", "http://p0:8000"]
    );

    let s_hash = hash_node_path("abc");
    let eight: Vec<(Arc<str>, u64)> = (0..8)
        .map(|i| (Arc::from(format!("http://d{i}:8000")), (i + 1) as u64))
        .collect();
    assert_eq!(seed1_s(pre_s.as_ref(), "abc", "http://p0:8000"), 1);
    let e_s = vec![
        RepairEntry::String {
            path: "abcX".into(),
            tenants: eight.clone(),
        },
        str_entry("abcY", &[("http://d8:8000", 9)]),
    ];
    let d = dec_s.as_ref();
    assert_eq!(seed(d, TreeKind::String, e_s), 2);
    assert!(d
        .lookup_repair_entry("glm-5", TreeKind::String, s_hash)
        .is_none());

    let s_toks: Vec<u32> = (1000..1032).collect();
    let s_th = hash_token_path(&s_toks);
    assert_eq!(seed1_t(pre_s.as_ref(), &s_toks, "http://p0:8000"), 1);
    let mut ea = s_toks.clone();
    ea.extend(100..116);
    let mut eb = s_toks;
    eb.extend(200..216);
    let e_t = vec![
        RepairEntry::Token {
            tokens: ea,
            tenants: eight,
        },
        tok_entry(eb, &[("http://d8:8000", 9)]),
    ];
    assert_eq!(seed(d, TreeKind::Token, e_t), 2);
    assert!(l_tok(d, s_th).is_none());

    let mut expected: Vec<String> = (0..9).map(|i| format!("http://d{i}:8000")).collect();
    expected.push("http://p0:8000".into());
    expected.sort();
    let s_entry = pd_s
        .lookup_repair_entry("glm-5", TreeKind::String, s_hash)
        .unwrap();
    assert_eq!(entry_urls(&s_entry), expected);
    assert_eq!(urls_tok(&pd_s, s_th), expected);

    let (bs_h, p32, _) = pd_handle(32, 16);
    let t48: Vec<u32> = (0..48).collect();
    let (h48, h32) = (hash_token_path(&t48), hash_token_path(&t48[..32]));
    assert_eq!(seed1_t(&bs_h, &t48, "http://w0:8000"), 2);
    assert!(l_tok(p32.as_ref(), h48).is_none());
    assert!(
        matches!(l_tok(&bs_h, h48).unwrap(), RepairEntry::Token { tokens, .. } if tokens == t48)
    );
    assert!(
        matches!(l_tok(&bs_h, h32).unwrap(), RepairEntry::Token { tokens, .. } if tokens == t48[..32])
    );
}

#[tokio::test]
async fn bridge_seed_lifecycle_and_hash_mode_isolation() {
    use kv_index::hash_node_path;

    use crate::config::CacheIndexKind;

    let st = |h: &dyn TreeHandle, m, k| h.tree_seed_state(m, k);
    let reg = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let handle = PolicyRegistryTreeHandle::new(reg.clone());
    assert_eq!(
        st(&handle, "llama-3", TreeKind::Token),
        TreeSeedState::NoPolicy
    );
    handle.mark_tree_seeded("llama-3", TreeKind::Token, 1);
    assert_eq!(
        st(&handle, "llama-3", TreeKind::Token),
        TreeSeedState::NoPolicy
    );

    reg.on_worker_added("llama-3", Some("cache_aware"));
    let TreeSeedState::Unseeded(gen1) = st(&handle, "llama-3", TreeKind::Token) else {
        panic!()
    };
    handle.mark_tree_seeded("llama-3", TreeKind::Token, gen1);
    assert_eq!(
        st(&handle, "llama-3", TreeKind::Token),
        TreeSeedState::Seeded(gen1)
    );

    reg.on_model_unserved("llama-3");
    reg.on_worker_added("llama-3", Some("cache_aware"));
    let TreeSeedState::Unseeded(gen2) = st(&handle, "llama-3", TreeKind::Token) else {
        panic!()
    };
    assert_ne!(gen1, gen2);
    handle.mark_tree_seeded("llama-3", TreeKind::Token, gen1);
    assert_eq!(
        st(&handle, "llama-3", TreeKind::Token),
        TreeSeedState::Unseeded(gen2)
    );

    let mut hash_cfg = cache_aware_policy_config();
    if let PolicyConfig::CacheAware { cache_index, .. } = &mut hash_cfg {
        *cache_index = CacheIndexKind::Hash;
    }
    let hh = PolicyRegistryTreeHandle::new(Arc::new(PolicyRegistry::new(hash_cfg.clone())));
    let th = hash_node_path("hash-mode-prefix");
    assert_eq!(st(&hh, "glm-5", TreeKind::String), TreeSeedState::NoPolicy);
    assert!(!hh.supports_hash_lookup("glm-5"));
    assert_eq!(seed1_s(&hh, "hash-mode-prefix", "http://w0:8000"), 0);
    assert!(hh.open_repair_stream("glm-5", TreeKind::String).is_none());
    assert!(hh
        .lookup_repair_entry("glm-5", TreeKind::String, th)
        .is_none());
    assert!(!hh.apply_known_remote_insert("glm-5", TreeKind::String, th, "http://w1:8000"));

    let mixed_reg = Arc::new(PolicyRegistry::new(hash_cfg));
    let def_pol = mixed_reg.get_default_policy();
    let p_tree = mk_ca(16);
    mixed_reg.set_prefill_policy(p_tree.clone());
    let mh = PolicyRegistryTreeHandle::new(mixed_reg);
    assert!(mh.supports_hash_lookup("glm-5"));
    let TreeSeedState::Unseeded(g) = st(&mh, "glm-5", TreeKind::String) else {
        panic!()
    };
    assert_eq!(seed1_s(&mh, "hash-mode-prefix", "http://w0:8000"), 1);
    assert!(as_cache_aware(def_pol.as_ref())
        .unwrap()
        .open_repair_stream("glm-5", TreeKind::String)
        .is_none());
    assert!(p_tree
        .open_repair_stream("glm-5", TreeKind::String)
        .is_some());
    mh.mark_tree_seeded("glm-5", TreeKind::String, g);
    assert_eq!(st(&mh, "glm-5", TreeKind::String), TreeSeedState::Seeded(g));
}

#[tokio::test]
async fn bridge_open_repair_stream_bound_and_decode_selection_past_prefill_cap() {
    use kv_index::{hash_node_path, hash_token_path};

    let cnt = |h: &dyn TreeHandle, m| h.open_repair_stream(m, TreeKind::Token).map(|s| s.count());
    let bound =
        |h: &dyn TreeHandle, id| h.open_repair_stream_bound("glm-5", TreeKind::String, id, None);
    let (handle, prefill, decode) = pd_handle(16, 16);
    prefill.add_worker(
        &BasicWorkerBuilder::new("http://p0:8000")
            .worker_type(WorkerType::Prefill)
            .model(openai_protocol::model_card::ModelCard::new("glm-5"))
            .health_config(no_health_check())
            .build(),
    );
    assert_eq!(cnt(prefill.as_ref(), "glm-5"), Some(0));
    assert_eq!(cnt(&handle, "glm-5"), Some(0));
    assert!(cnt(&handle, "unknown-model").is_none());

    let (ta, tb): (Vec<u32>, Vec<u32>) = ((0..32).collect(), (100..132).collect());
    let te = vec![
        tok_entry(ta.clone(), &[("http://d0:8000", 1)]),
        tok_entry(tb.clone(), &[("http://d1:8000", 2)]),
    ];
    assert_eq!(seed(decode.as_ref(), TreeKind::Token, te), 2);
    let s = handle.open_repair_stream("glm-5", TreeKind::Token).unwrap();
    let streamed: Vec<_> = s
        .filter_map(|e| match e {
            RepairEntry::Token { tokens, .. } => Some(tokens),
            RepairEntry::String { .. } => None,
        })
        .collect();
    assert!(
        streamed.first() == Some(&Vec::new()) && streamed.contains(&ta) && streamed.contains(&tb)
    );

    let pstr = prefill
        .open_repair_stream("glm-5", TreeKind::String)
        .unwrap();
    assert_eq!(stream_strs(pstr), vec![String::new()]);
    let se = vec![
        str_entry("decode-a", &[("http://d0:8000", 1)]),
        str_entry("decode-b", &[("http://d1:8000", 2)]),
    ];
    assert_eq!(seed(decode.as_ref(), TreeKind::String, se), 2);
    let (bound_id, s) = bound(&handle, None).unwrap();
    assert_eq!(bound_id, decode.instance_id());
    assert!(stream_strs(s).contains(&"decode-a".to_string()));

    assert_eq!(
        seed1_s(prefill.as_ref(), "prefill-first", "http://p0:8000"),
        1
    );
    let (rid, rs) = bound(&handle, Some(bound_id)).unwrap();
    let rpaths = stream_strs(rs);
    assert_eq!(rid, decode.instance_id());
    assert!(rpaths.contains(&"decode-a".into()) && !rpaths.contains(&"prefill-first".into()));
    assert!(bound(&handle, Some(u64::MAX)).is_none());

    let (ph, p_pop, d_root) = pd_handle(16, 16);
    d_root.add_worker(dw("http://d0:8000").as_ref());
    assert_eq!(seed1_s(p_pop.as_ref(), "prefill-live", "http://p0:8000"), 1);
    assert!(bound(&ph, Some(d_root.instance_id())).is_none());
    let (fb_id, fb_s) = bound(&ph, None).unwrap();
    assert_eq!(fb_id, p_pop.instance_id());
    assert!(stream_strs(fb_s).contains(&"prefill-live".to_string()));

    let (dh, _, d_sel) = pd_handle(16, 16);
    let (stoks, stext) = ((100..132).collect::<Vec<_>>(), "shared-pd-prefix");
    let (htok, htxt, cached) = (
        hash_token_path(&stoks),
        hash_node_path(stext),
        "http://d-cached:8000",
    );
    assert_eq!(
        (seed1_t(&dh, &stoks, cached), seed1_s(&dh, stext, cached)),
        (2, 2)
    );
    for i in 0..24 {
        let u = format!("http://p{i}:8000");
        assert!(
            ins_t(&dh, htok, &u)
                && dh.apply_known_remote_insert("glm-5", TreeKind::String, htxt, &u)
        );
    }
    let small = vec![dw("http://d-cold:8000"), dw(cached)];
    assert_eq!(pick(&d_sel, &small, None, Some(stext)), cached);
    let mut big: Vec<_> = (0..35)
        .map(|i| dw(&format!("http://dc-{i}:8000")))
        .collect();
    big.push(dw(cached));
    assert_eq!(pick(&d_sel, &big, Some(&stoks), None), cached);
}

#[tokio::test]
async fn heterogeneous_block_sizes_aliases_and_propagation() {
    use kv_index::hash_token_path;

    let (_, p32, h32) = single_handle(32);
    let t48: Vec<u32> = (1..=48).collect();
    let (h48, k32) = (hash_token_path(&t48), hash_token_path(&t48[..32]));
    assert_eq!(seed1_t(&h32, &t48, "http://w0:8000"), 1);
    assert!(ins_t(&h32, h48, "http://w1:8000") && l_tok(&h32, h48).is_none());
    assert_eq!(
        urls_tok(&h32, k32),
        vec!["http://w0:8000", "http://w1:8000"]
    );
    p32.evict_cache(0);
    assert!(!ins_t(&h32, h48, "http://w2:8000"));

    // Coarse prefill alias never suppresses repair for evicted finer/equal decode; >len skips.
    for (p_blk, d_blk, expect_hit) in [(32, 16, false), (32, 32, false), (32, 64, true)] {
        let (pd, _, dec) = pd_handle(p_blk, d_blk);
        assert_eq!(seed1_t(&pd, &t48, "http://d0:8000"), 2);
        assert!(ins_t(&pd, h48, "http://d1:8000"));
        dec.evict_cache(0);
        assert_eq!(ins_t(&pd, h48, "http://d2:8000"), expect_hit);
        if p_blk == 32 && d_blk == 16 {
            assert_eq!(seed1_t(&pd, &t48, "http://d0:8000"), 2);
            assert!(ins_t(&pd, h48, "http://d3:8000"));
            let urls = urls_tok(dec.as_ref(), h48);
            assert!(
                urls.contains(&"http://d0:8000".into()) && urls.contains(&"http://d3:8000".into())
            );
        }
    }

    let (eh, ep32, _) = pd_handle(32, 16);
    let shared_32: Vec<u32> = (1..=32).collect();
    let hash_32 = hash_token_path(&shared_32);
    let entries: Vec<_> = (0..260u32)
        .map(|i| {
            let mut v = shared_32.clone();
            v.extend(20_000 + i * 16..20_016 + i * 16);
            tok_entry(v, &[("http://p0:8000", 1)])
        })
        .collect();
    let mut target_48 = shared_32.clone();
    target_48.extend(20_000 + 259 * 16..20_016 + 259 * 16);
    let target_h48 = hash_token_path(&target_48);
    assert_eq!(seed(&eh, TreeKind::Token, entries), 260 * 2);
    assert!(!ins_t(ep32.as_ref(), target_h48, "http://p-check:8000"));
    assert!(ins_t(&eh, target_h48, "http://p-new:8000"));
    assert!(urls_tok(ep32.as_ref(), hash_32).contains(&"http://p-new:8000".into()));

    let (sh, s16, s64) = pd_handle(16, 64);
    assert_eq!(seed1_t(s16.as_ref(), &target_48, "http://p0:8000"), 1);
    assert!(
        ins_t(&sh, target_h48, "http://p1:8000")
            && s64.open_repair_stream("glm-5", TreeKind::Token).is_none()
    );

    let (ah, ap, ad) = pd_handle(16, 16);
    let mut ext_48 = shared_32.clone();
    ext_48.extend(500..516);
    assert_eq!(seed1_t(ad.as_ref(), &shared_32, "http://d-cached:8000"), 1);
    assert_eq!(seed1_t(ap.as_ref(), &ext_48, "http://p0:8000"), 1);
    assert!(ins_t(&ah, hash_token_path(&ext_48), "http://p1:8000"));
    let workers = vec![dw("http://d-cold:8000"), dw("http://d-cached:8000")];
    assert_eq!(
        pick(&ad, &workers, Some(&ext_48), None),
        "http://d-cached:8000"
    );
}

#[tokio::test]
async fn heterogeneous_namespaced_tokens_and_short_prompt_cache() {
    use kv_index::hash_token_path;
    use openai_protocol::common::CachePartition;

    use crate::policies::{CacheNamespace, LoadBalancingPolicy};

    let (handle, p16, d32) = pd_handle(16, 32);
    let ns = CacheNamespace::derive(&CachePartition {
        cache_salt: Some("tenant-a"),
        extra_key: None,
        lora_path: None,
    })
    .unwrap();
    let prompt_32: Vec<u32> = (100..132).collect();
    let (keyed_16, keyed_32) = (
        ns.prefixed_tokens(&prompt_32, 16),
        ns.prefixed_tokens(&prompt_32, 32),
    );
    let (h16, h32) = (hash_token_path(&keyed_16), hash_token_path(&keyed_32));
    assert_eq!(seed1_t(&handle, &keyed_16, "http://d-cached:8000"), 2);
    assert!(l_tok(d32.as_ref(), h32).is_some() && l_tok(p16.as_ref(), h16).is_some());
    let workers = vec![dw("http://d-cold:8000"), dw("http://d-cached:8000")];
    let info = SelectWorkerInfo {
        tokens: Some(&prompt_32),
        cache_namespace: Some(ns),
        ..Default::default()
    };
    assert_eq!(
        workers[d32.select_worker(&workers, &info).unwrap()].url(),
        "http://d-cached:8000"
    );

    let (mh, mp64, md16) = pd_handle(64, 16);
    assert_eq!(seed1_t(&mh, &keyed_32, "http://w0:8000"), 2);
    assert!(l_tok(md16.as_ref(), h16).is_some() && l_tok(mp64.as_ref(), h32).is_none());
    assert!(ins_t(&mh, h32, "http://w1:8000"));
    assert_eq!(
        urls_tok(md16.as_ref(), h16),
        vec!["http://w0:8000", "http://w1:8000"]
    );

    let marker_only = ns.prefixed_tokens(&[], 16);
    let (lh, _, _) = pd_handle(16, 32);
    assert_eq!(seed1_t(&lh, &marker_only, "http://w0:8000"), 2);
    assert!(ins_t(&lh, hash_token_path(&marker_only), "http://w1:8000"));

    let short_keyed = ns.prefixed_tokens(&(700..716).collect::<Vec<_>>(), 16);
    let short_h = hash_token_path(&short_keyed);
    let (reg, _, ch) = single_handle(32);
    let chk = |u, expect_n| {
        assert!(!ins_t(&ch, short_h, u));
        assert_eq!(seed1_t(&ch, &short_keyed, u), expect_n);
    };
    chk("http://w0:8000", 1);
    assert!(ins_t(&ch, short_h, "http://w1:8000"));
    let new_d16 = mk_ca(16);
    reg.set_decode_policy(new_d16.clone());
    chk("http://w2:8000", 2);
    assert!(l_tok(new_d16.as_ref(), short_h).is_some());

    let (_, _, sh) = single_handle(32);
    let cap = MAX_CACHED_TOKEN_PROMPT_LENS;
    let prompt = |i| (10_000 + (i as u32) * 16..10_016 + (i as u32) * 16).collect::<Vec<_>>();
    let bulk: Vec<_> = (0..=cap)
        .map(|i| tok_entry(prompt(i), &[("http://w0:8000", 1)]))
        .collect();
    let (p0, p_last) = (prompt(0), prompt(cap));
    let (h0, h_last) = (hash_token_path(&p0), hash_token_path(&p_last));
    let prom = |m: &str, p: &[u32], h| sh.promote_remote_alias(m, TreeKind::Token, p, h);
    assert_eq!(seed(&sh, TreeKind::Token, vec![bulk[0].clone()]), 1);
    prom("glm-5", &p0, h0);
    assert_eq!(seed(&sh, TreeKind::Token, bulk[1..].to_vec()), cap);
    assert!(ins_t(&sh, h0, "http://w1:8000"));
    prom("glm-5", &p_last, h_last);
    assert!(ins_t(&sh, h_last, "http://w2:8000"));

    for i in 0..(cap + 16) {
        prom(&format!("churn-{i}"), &p0, h0);
    }
    let cache = sh.prompt_lens.lock();
    assert!(cache.entries.len() <= cap && cache.entries.len() == cache.order.len());
}
