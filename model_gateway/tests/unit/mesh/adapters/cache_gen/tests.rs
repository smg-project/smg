use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use parking_lot::Mutex;
use smg_mesh::{MergeStrategy, MeshKV};
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    test_support::no_health_check,
};
use tokio::{sync::Notify, time::timeout};

use super::*;
use crate::{
    config::types::PolicyConfig,
    mesh::MeshAdapters,
    policies::{as_cache_aware, PolicyRegistry, TreeHandle, TreeKind},
    routers::grpc::backend_client::BasicWorkerBuilder,
};

fn ns(mesh: &MeshKV) -> Arc<CrdtNamespace> {
    mesh.configure_crdt_prefix(CACHE_GEN_PREFIX, MergeStrategy::LastWriterWins)
}

fn encode(g: CacheGen) -> Vec<u8> {
    ((u128::from(g.0) << 64) | u128::from(g.1))
        .to_be_bytes()
        .to_vec()
}

fn gen_of(cg: &WorkerCacheGen, url: &str) -> CacheGen {
    cg.state.lock().gens.get(url).map_or((0, 0), |(g, _)| *g)
}

fn noop_purge() -> PurgeFn {
    Arc::new(|_| {})
}

#[tokio::test]
async fn local_flush_publishes_crdt_and_remote_update_purges_peer_without_echo_loop() {
    let mesh_a = MeshKV::new("node-a".into());
    let mesh_b = MeshKV::new("node-b".into());
    let purges_a = Arc::new(AtomicUsize::new(0));
    let purges_b = Arc::new(Mutex::new(Vec::<String>::new()));
    let notify_b = Arc::new(Notify::new());

    let pa = Arc::clone(&purges_a);
    let cg_a = WorkerCacheGen::new(
        ns(&mesh_a),
        "node-a",
        Arc::new(WorkerRegistry::new()),
        Arc::new(move |_| {
            pa.fetch_add(1, Ordering::SeqCst);
        }),
    );
    let ns_b = ns(&mesh_b);
    let pb = Arc::clone(&purges_b);
    let nb = Arc::clone(&notify_b);
    let cg_b = WorkerCacheGen::new(
        Arc::clone(&ns_b),
        "node-b",
        Arc::new(WorkerRegistry::new()),
        Arc::new(move |urls| {
            pb.lock().extend(urls.iter().cloned());
            nb.notify_one();
        }),
    );
    cg_a.start();
    cg_b.start();

    let url = "http://w1:8000".to_owned();
    cg_a.flush(std::slice::from_ref(&url));
    assert_eq!(purges_a.load(Ordering::SeqCst), 1);
    let g1 = gen_of(&cg_a, &url);
    assert_eq!(g1.0, 1);

    let raw = cg_a
        .ns
        .get(&format!("{CACHE_GEN_PREFIX}{url}"))
        .expect("published to CRDT");
    assert_eq!(decode(&raw), Some(g1));

    ns_b.put(&format!("{CACHE_GEN_PREFIX}{url}"), raw);
    timeout(Duration::from_secs(2), notify_b.notified())
        .await
        .expect("peer purge notified");
    assert_eq!(*purges_b.lock(), vec![url.clone()]);
    assert_eq!(gen_of(&cg_b, &url), g1);

    // Echoing the identical generation back to node-a triggers no second purge.
    assert!(!cg_a.apply_remote(&url, g1));
    assert_eq!(purges_a.load(Ordering::SeqCst), 1);
}

#[test]
fn concurrent_flushes_and_partition_skew_converge_with_lww_and_purge_both_nodes() {
    let url = "http://w1:8000".to_owned();
    let key = format!("{CACHE_GEN_PREFIX}{url}");
    let purges_a = Arc::new(AtomicUsize::new(0));
    let purges_b = Arc::new(AtomicUsize::new(0));
    let purges_c = Arc::new(AtomicUsize::new(0));

    let mesh_a = MeshKV::new("node-a".into());
    let mesh_b = MeshKV::new("node-b".into());
    let mesh_c = MeshKV::new("node-c".into());
    let (pa, pb, pc) = (
        Arc::clone(&purges_a),
        Arc::clone(&purges_b),
        Arc::clone(&purges_c),
    );
    let cg_a = WorkerCacheGen::new(
        ns(&mesh_a),
        "node-a",
        Arc::new(WorkerRegistry::new()),
        Arc::new(move |_| {
            pa.fetch_add(1, Ordering::SeqCst);
        }),
    );
    let cg_b = WorkerCacheGen::new(
        ns(&mesh_b),
        "node-b",
        Arc::new(WorkerRegistry::new()),
        Arc::new(move |_| {
            pb.fetch_add(1, Ordering::SeqCst);
        }),
    );
    let cg_c = WorkerCacheGen::new(
        ns(&mesh_c),
        "node-c",
        Arc::new(WorkerRegistry::new()),
        Arc::new(move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
        }),
    );

    // Simultaneous flushes on node-a and node-b at epoch 1; node-b wins LWW so node-a and
    // bystander node-c observe node-b's (1, B).
    cg_a.flush(std::slice::from_ref(&url));
    cg_b.flush(std::slice::from_ref(&url));
    let (g_a, g_b) = (gen_of(&cg_a, &url), gen_of(&cg_b, &url));
    assert_eq!((g_a.0, g_b.0), (1, 1));
    assert_ne!(g_a.1, g_b.1);
    purges_a.store(0, Ordering::SeqCst);
    purges_b.store(0, Ordering::SeqCst);

    // Bystander node-c saw (1, A) then (1, B): purges and adopts without rebumping.
    assert!(cg_c.apply_remote(&url, g_a));
    assert!(cg_c.apply_remote(&url, g_b));
    assert_eq!(gen_of(&cg_c, &url), g_b);
    assert!(cg_c.ns.get(&key).is_none(), "bystander must not republish");

    // LWW loser node-a sees (1, B): purges, bumps to (2, A), and republishes to CRDT.
    assert!(cg_a.apply_remote(&url, g_b));
    let g_a2 = gen_of(&cg_a, &url);
    assert_eq!(g_a2, (2, cg_a.writer));
    assert_eq!(cg_a.ns.get(&key).as_deref().and_then(decode), Some(g_a2));
    assert_eq!(purges_a.load(Ordering::SeqCst), 1);

    // LWW winner node-b and bystander node-c receive (2, A): both purge and converge with no bump.
    assert!(cg_b.apply_remote(&url, g_a2));
    assert!(cg_c.apply_remote(&url, g_a2));
    assert_eq!(gen_of(&cg_b, &url), g_a2);
    assert_eq!(gen_of(&cg_c, &url), g_a2);
    assert_eq!(purges_b.load(Ordering::SeqCst), 1);
    assert!(!cg_a.apply_remote(&url, g_a2));

    // Partition skew: node-a at epoch 4 receives lower-epoch (3, B) that won LWW -> purges,
    // bumps to (5, A), republishes; node-b adopts (5, A) and purges.
    cg_a.flush(std::slice::from_ref(&url));
    cg_a.flush(std::slice::from_ref(&url));
    assert_eq!(gen_of(&cg_a, &url).0, 4);
    cg_b.flush(std::slice::from_ref(&url));
    let g_b3 = gen_of(&cg_b, &url);
    assert_eq!(g_b3.0, 3);
    purges_a.store(0, Ordering::SeqCst);
    purges_b.store(0, Ordering::SeqCst);

    assert!(cg_a.apply_remote(&url, g_b3));
    let g_a5 = gen_of(&cg_a, &url);
    assert_eq!(g_a5, (5, cg_a.writer));
    assert_eq!(cg_a.ns.get(&key).as_deref().and_then(decode), Some(g_a5));
    assert!(cg_b.apply_remote(&url, g_a5));
    assert_eq!(gen_of(&cg_b, &url), g_a5);
    assert_eq!(purges_a.load(Ordering::SeqCst), 1);
    assert_eq!(purges_b.load(Ordering::SeqCst), 1);
}

#[test]
fn worker_removal_and_remote_churn_bound_retired_fifo_without_evicting_active() {
    let mesh = MeshKV::new("node-a".into());
    let workers = Arc::new(WorkerRegistry::new());
    let active = "http://live:8000".to_owned();
    let cg = WorkerCacheGen::new(ns(&mesh), "node-a", Arc::clone(&workers), noop_purge());

    // Retire active once before re-registering it, then churn past RETIRED_CAP.
    cg.bump(std::slice::from_ref(&active), true);
    let live_gen = gen_of(&cg, &active);
    let live_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&active)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    workers.register(live_worker);

    for i in 0..(RETIRED_CAP / 2 + 25) {
        let u = format!("http://local-dead-{i}:8000");
        cg.bump(&[u], true);
    }
    for i in 0..(RETIRED_CAP / 2 + 25) {
        let u = format!("http://remote-dead-{i}:8000");
        assert!(cg.apply_remote(&u, (1, 77)));
    }

    let st = cg.state.lock();
    assert!(st.retired.len() <= RETIRED_CAP, "retired FIFO bounded");
    assert!(
        st.gens.len() <= RETIRED_CAP + 1,
        "gens map bounded: {}",
        st.gens.len()
    );
    assert_eq!(
        st.gens.get(&active).map(|(g, _)| *g),
        Some(live_gen),
        "re-registered active worker must never be evicted from gens"
    );
}

#[tokio::test]
async fn startup_backfill_applies_preexisting_keys_and_worker_removal_publishes_bump() {
    let mesh = MeshKV::new("node-a".into());
    let cache_ns = ns(&mesh);
    let pre_url = "http://pre:8000";
    cache_ns.put(&format!("{CACHE_GEN_PREFIX}{pre_url}"), encode((4, 99)));

    let workers = Arc::new(WorkerRegistry::new());
    let w_url = "http://gone:8000";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(w_url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let wid = workers.register(worker).expect("worker registered");

    let purged = Arc::new(Mutex::new(Vec::<String>::new()));
    let notify = Arc::new(Notify::new());
    let p = Arc::clone(&purged);
    let n = Arc::clone(&notify);
    let cg = WorkerCacheGen::new(
        Arc::clone(&cache_ns),
        "node-a",
        Arc::clone(&workers),
        Arc::new(move |urls| {
            p.lock().extend(urls.iter().cloned());
            n.notify_one();
        }),
    );
    cg.start();

    assert_eq!(gen_of(&cg, pre_url), (4, 99));
    assert!(purged.lock().iter().any(|u| u == pre_url));

    workers.remove(&wid);
    timeout(Duration::from_secs(2), async {
        loop {
            if purged.lock().iter().any(|u| u == w_url) {
                return;
            }
            notify.notified().await;
        }
    })
    .await
    .expect("removal purge fired");
    assert_eq!(gen_of(&cg, w_url).0, 1);
    let published = cache_ns
        .get(&format!("{CACHE_GEN_PREFIX}{w_url}"))
        .and_then(|b| decode(&b));
    assert_eq!(published, Some(gen_of(&cg, w_url)));
}

#[tokio::test]
async fn mesh_adapters_wiring_propagates_clear_cache_for_workers_to_peer_policy() {
    use std::collections::BTreeMap;

    use parking_lot::RwLock;

    use crate::mesh::adapters::tree_sync::{RepairEntry, TreeRepairPage};

    let mesh_a = MeshKV::new("node-a".into());
    let mesh_b = MeshKV::new("node-b".into());
    let cfg = PolicyConfig::CacheAware {
        cache_threshold: 0.5,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
        eviction_interval_secs: 0,
        max_tree_size: 1000,
        block_size: 16,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index: Default::default(),
        cache_ttl_secs: None,
        cache_boundaries: Vec::new(),
        selection_policy: None,
        selection_accounting_ttl_ms: 0,
    };
    let pol_a = Arc::new(PolicyRegistry::new(cfg.clone()));
    let pol_b = Arc::new(PolicyRegistry::new(cfg));
    let adapters_a = MeshAdapters::start(
        &mesh_a,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        Arc::new(RwLock::new(BTreeMap::new())),
        Arc::clone(&pol_a),
    );
    let adapters_b = MeshAdapters::start(
        &mesh_b,
        "node-b".into(),
        Arc::new(WorkerRegistry::new()),
        Arc::new(RwLock::new(BTreeMap::new())),
        Arc::clone(&pol_b),
    );

    let url = "http://w1:8000";
    let default_b = pol_b.get_default_policy();
    let cache_b = as_cache_aware(default_b.as_ref()).expect("cache_aware");
    let seed = TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: "m".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![RepairEntry::String {
            path: "hello cached prefix".into(),
            tenants: vec![(Arc::from(url), 1)],
        }],
        next_cursor: None,
        is_last: true,
        idle_secs: Vec::new(),
    };
    assert_eq!(cache_b.apply_repair_page(&seed), 1);

    pol_a.clear_cache_for_workers(&[url.to_owned()]);
    let raw = adapters_a
        .cache_gen()
        .ns
        .get(&format!("{CACHE_GEN_PREFIX}{url}"))
        .expect("flush published cache_gen");

    adapters_b
        .cache_gen()
        .ns
        .put(&format!("{CACHE_GEN_PREFIX}{url}"), raw);

    timeout(Duration::from_secs(2), async {
        loop {
            let remaining: usize =
                cache_b
                    .open_repair_stream("m", TreeKind::String)
                    .map_or(0, |s| {
                        s.filter(|(e, _)| match e {
                            RepairEntry::String { path, tenants } => {
                                !path.is_empty() && tenants.iter().any(|(w, _)| w.as_ref() == url)
                            }
                            RepairEntry::Token { .. } => false,
                        })
                        .count()
                    });
            if remaining == 0 {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("peer policy cache cleared via cache_gen CRDT");
}
